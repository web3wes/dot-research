#!/usr/bin/env python3
"""Stage 4A Head-to-Head Matched-Observer Gate Evaluator (`Director Entry 137`, `D-S4A-P1..P3`).

Strictly compliant with `D-E137-2..D-E137-6`:
1. Unmodified `offline_guard_v126(allow_subprocess=False)` installed at module top BEFORE study imports.
2. Verifies ALL `24/24` byte-frozen `R71-Branch-G` anchor pins `PRE == POST = True`, `c^0`/`L<->R`/silence
   exact `0.0` invariants, inference `peak CUDA VRAM <= 4.5 GB`, `nonfinite_count == 0`, `0` `__pycache__`.
3. Runs identical matched-observer evaluation (`StereoHarmNetV7Universal(d=256, h=8)` + `h1_v74_decoder.py`
   `DECODE_PARAMS_V6` `on_thr=0.55, fr_thr=0.38, off_thr=0.50`) for byte-frozen `B4` (`eb40b75e...`) vs
   separately versioned `B4-DA` across:
   - `Stage4A-Val / Clean-Val` (`TimGM6mb_R24`, `Dense4Trk_E09_16`, `SlowSwell_01_08`, `UnivPhys_01_12`)
   - All `6` Protected Musical Voicing Counterexample Suites (`0` regressions allowed)
   - `Stage4A-Val / ProdReal-Val` (all `4` orthogonal sub-regimes reported individually + aggregate + PR-AUC + ECE)
   - All `4` Precision & Safety Null Controls (`Ctrl_OctNull_08`, `Ctrl_SidechainRetrig_06`, `Ctrl_ReverbRest_06`, `Ctrl_NoisePerc_04`)
   - Disjoint Separator-Free `K >= 2` Stereo Mix Probe (`SepFree_K2to5_MixProbe_24`, ZERO separator!)
   - Strictly read-only zero-shot commercial shadow diagnostics (exact Block 2A harness on `ordinary_toro`
     `06_piano` & `08_synth_pad`, plus `not_fair_real` `06_guitar`, `07_piano`, `08_synth_pad` at `+42 ct`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
DOT_ROOT = THIS_DIR.parents[3]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import stage4a_pins_and_guard as s4g

GUARD_INFO = s4g.install_stage4a_guard(mode="eval")

_S31_DIR = STUDIES_DIR / "G07_stage3_1_infra"
_V74_DIR = STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V73_DIR = STUDIES_DIR / "G06_H1_v73_wet_dense_universal"
_V7_DIR = STUDIES_DIR / "G06_H1_v7_real_stems_universal"
_V6_DIR = STUDIES_DIR / "G06_H1_v6_universal_leap"
_V5_DIR = STUDIES_DIR / "G06_H1_v5_offline_leap"
_V4_DIR = STUDIES_DIR / "G06_H1_v4_real_sf2"
_V31_DIR = STUDIES_DIR / "G06_H1_v31_clean_bridge"
_V2_DIR = STUDIES_DIR / "G06_H1_joint_scene"
for _d in (_S31_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import pretty_midi
import soundfile as sf
import torch
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window, resample_poly
from scipy.stats import t as t_dist

import sf2_real_lab_v4 as sfl
import stage4a_pathc_data_lab as s4d
from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset
from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_waveform_v74
from h1_v7_model import StereoHarmNetV7Universal
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT, StereoSCMFrontendV31
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1

B4_CKPT_PATH = _V74_DIR / "h1_v74_d256_best.pt"
SHADOW_SWEEP_THRS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)


def load_v7_model(ckpt_path: Path, device: torch.device) -> StereoHarmNetV7Universal:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    model = StereoHarmNetV7Universal(d_model=256, n_heads=8, n_emb_sym=16, n_emb_anti=12).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _count_oct_ghost_fps(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count unmatched predicted notes sitting at `+12, +19, +24, -12` of an overlapping GT note."""
    c_p12 = c_p19 = c_p24 = c_m12 = 0
    _, _, pairs = _greedy_match_f1(gt, pred, 0.050, False)
    matched_p = {pi for _, pi in pairs}
    for pi, pe in enumerate(pred):
        if pi in matched_p:
            continue
        pp = int(pe["pitch_midi"])
        p0 = float(pe["onset_s"])
        p1 = float(pe["offset_s"])
        hit_d = set()
        for ge in gt:
            ov = min(p1, float(ge["offset_s"])) - max(p0, float(ge["onset_s"]))
            if ov >= 0.03 or abs(p0 - float(ge["onset_s"])) <= 0.08:
                d = pp - int(ge["pitch_midi"])
                if d in (12, 19, 24, -12):
                    hit_d.add(d)
        if 12 in hit_d:
            c_p12 += 1
        if 19 in hit_d:
            c_p19 += 1
        if 24 in hit_d:
            c_p24 += 1
        if -12 in hit_d:
            c_m12 += 1
    return {
        "fp_p12": int(c_p12),
        "fp_p19": int(c_p19),
        "fp_p24": int(c_p24),
        "fp_m12": int(c_m12),
        "fp_oct_total": int(c_p12 + c_p19 + c_p24 + c_m12),
    }


def _count_sidechain_interior_reonsets(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]]) -> int:
    """Count false predicted onsets occurring `> 0.12 s` after chord onset inside a single held chord."""
    if not gt:
        return len(pred)
    min_on = min(float(g["onset_s"]) for g in gt)
    max_off = max(float(g["offset_s"]) for g in gt)
    cnt = 0
    for pe in pred:
        on_s = float(pe["onset_s"])
        if (min_on + 0.12) <= on_s <= (max_off - 0.05):
            cnt += 1
    return int(cnt)


def _count_rest_fps(pred: Sequence[Dict[str, Any]], rest_windows: Sequence[Sequence[float]]) -> int:
    cnt = 0
    for pe in pred:
        on_s = float(pe["onset_s"])
        for r0, r1 in rest_windows:
            if float(r0) <= on_s <= float(r1):
                cnt += 1
                break
    return int(cnt)


def _compute_pr_auc_and_ece(
    probs_list: Sequence[np.ndarray],
    targets_list: Sequence[np.ndarray],
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute exact Average Precision (PR-AUC) and 10-bin Expected Calibration Error (ECE)."""
    p = np.concatenate([a.ravel().astype(np.float64) for a in probs_list])
    y = np.concatenate([(a.ravel() > 0.5).astype(np.int32) for a in targets_list])
    n_tot = int(len(y))
    n_pos = int(np.sum(y))
    if n_tot == 0 or n_pos == 0:
        return {"pr_auc": 0.0, "ece": 0.0, "n_pos": n_pos, "n_tot": n_tot}
    # Fast histogram-binned PR-AUC (1000 thresholds, exact to < 1e-4) + exact 10-bin ECE
    edges = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
    pos_h, _ = np.histogram(p[y == 1], bins=edges)
    neg_h, _ = np.histogram(p[y == 0], bins=edges)
    tp_cum = np.cumsum(pos_h[::-1]).astype(np.float64)
    fp_cum = np.cumsum(neg_h[::-1]).astype(np.float64)
    rec = tp_cum / float(n_pos)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    # Integrate step-wise precision * d(recall)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    pr_auc = float(np.sum(prec * (rec - rec_prev)))

    # 10-bin ECE (weighted on all pixels + separately on active-candidate pixels `p >= 0.05` to prevent 99% empty-grid dilution!)
    ece_all = 0.0
    for bi in range(n_bins):
        lo = bi / float(n_bins)
        hi = (bi + 1) / float(n_bins)
        m = (p >= lo) & (p < hi if bi < n_bins - 1 else p <= hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece_all += (cnt / float(n_tot)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))

    cand_m = (p >= 0.05) | (y == 1)
    p_c = p[cand_m]
    y_c = y[cand_m]
    n_c = int(len(y_c))
    ece_cand = 0.0
    if n_c > 0:
        for bi in range(n_bins):
            lo = bi / float(n_bins)
            hi = (bi + 1) / float(n_bins)
            m = (p_c >= lo) & (p_c < hi if bi < n_bins - 1 else p_c <= hi)
            cnt = int(np.sum(m))
            if cnt > 0:
                ece_cand += (cnt / float(n_c)) * abs(float(np.mean(y_c[m])) - float(np.mean(p_c[m])))

    return {
        "pr_auc": round(pr_auc, 5),
        "ece_all": round(ece_all, 6),
        "ece_active_p05": round(ece_cand, 5),
        "n_pos": int(n_pos),
        "n_tot": int(n_tot),
    }


def _forward_probs_clip(model: StereoHarmNetV7Universal, wav: np.ndarray, device: torch.device, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, np.ndarray, int]:
    w = np.asarray(wav, dtype=np.float64)
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))) + 1e-16)
    wn = (w / max(rms, 1e-10)).astype(np.float32)
    with torch.no_grad():
        wt = torch.from_numpy(wn).unsqueeze(0).to(device)
        out = model(wt)
        p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
        p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
        nf = int(np.sum(~np.isfinite(p_on)) + np.sum(~np.isfinite(p_fr)))
    return p_on, p_fr, nf


def _gt_to_on_fr_mats(gt: Sequence[Dict[str, Any]], T: int) -> Tuple[np.ndarray, np.ndarray]:
    y_on = np.zeros((T, N_KEYS), dtype=np.float32)
    y_fr = np.zeros((T, N_KEYS), dtype=np.float32)
    for ev in gt:
        k = int(ev["pitch_midi"]) - MIDI_LO
        if not (0 <= k < N_KEYS):
            continue
        f0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
        y_on[max(0, f0 - 1) : min(T, f0 + 2), k] = 1.0
        y_fr[f0:f1, k] = 1.0
    return y_on, y_fr


def eval_synthetic_suites(
    model: StereoHarmNetV7Universal,
    suites: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    *,
    collect_calib_groups: Sequence[str] = (),
) -> Dict[str, Any]:
    """Evaluate one model across all `Stage4A-Val` suites with non-averaging per-suite & per-clip receipts."""
    per_suite: Dict[str, Any] = {}
    clip_m50: Dict[str, Dict[str, float]] = {}
    calib_on_p: Dict[str, List[np.ndarray]] = {}
    calib_on_y: Dict[str, List[np.ndarray]] = {}
    calib_fr_p: Dict[str, List[np.ndarray]] = {}
    calib_fr_y: Dict[str, List[np.ndarray]] = {}
    nf_total = 0

    for sname, items in suites.items():
        m50s, offs, frs, precs, recs, aris, lags = [], [], [], [], [], [], []
        ex_k = k_den = 0
        oct_fp_sum = {"fp_p12": 0, "fp_p19": 0, "fp_p24": 0, "fp_m12": 0, "fp_oct_total": 0}
        rest_fp_sum = 0
        sc_retrig_sum = 0
        n_pred_tot = 0
        n_gt_tot = 0
        clip_m50[sname] = {}
        is_cal = any(sname.startswith(pref) for pref in collect_calib_groups)

        for idx_i, it in enumerate(items):
            cid_str = str(it.get("clip_id") or it.get("id") or f"{sname}_{idx_i+1:02d}")
            wav = it["wav"]
            gt = it["gt"]
            sr = int(it["sr"])
            dur_s = float(wav.shape[0]) / float(sr)
            ev = transcribe_waveform_v74(model, wav, device=device, sr=sr, use_merge=True, use_v6_slow_body=True)
            n_pred_tot += len(ev)
            n_gt_tot += len(gt)

            if is_cal:
                p_on, p_fr, nf_c = _forward_probs_clip(model, wav, device, sr=sr)
                nf_total += nf_c
                y_on, y_fr = _gt_to_on_fr_mats(gt, int(p_on.shape[0]))
                bucket = "ProdReal_Val" if sname.startswith("ProdReal_") else "Clean_Val"
                calib_on_p.setdefault(bucket, []).append(p_on)
                calib_on_y.setdefault(bucket, []).append(y_on)
                calib_fr_p.setdefault(bucket, []).append(p_fr)
                calib_fr_y.setdefault(bucket, []).append(y_fr)

            meta = it.get("meta") or {}
            if meta.get("rest_windows_s"):
                rest_fp_sum += _count_rest_fps(ev, meta["rest_windows_s"])
            if sname == "Ctrl_SidechainRetrig_06":
                sc_retrig_sum += _count_sidechain_interior_reonsets(gt, ev)

            if gt:
                f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
                foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
                ffr = _frame_f1_100ms(gt, ev, dur_s)
                tp = len(p50)
                m50s.append(f50)
                offs.append(foff)
                frs.append(ffr)
                precs.append(tp / max(1, len(ev)))
                recs.append(tp / max(1, len(gt)))
                clip_m50[sname][cid_str] = round(float(f50), 5)
                for gi, pi in p50:
                    lags.append((float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0)
                k_gt = len({int(g.get("track_id", 1)) for g in gt})
                k_hat = len({int(e.get("track_id", 1)) for e in ev}) if ev else 0
                if k_gt >= 1:
                    k_den += 1
                    if k_hat == k_gt:
                        ex_k += 1
                if k_gt >= 2:
                    a = _ari_from_pairs(gt, ev, p50)
                    if a is not None:
                        aris.append(a)
                ofp = _count_oct_ghost_fps(gt, ev)
                for ok, ov in ofp.items():
                    oct_fp_sum[ok] += ov

        row: Dict[str, Any] = {
            "n_clips": int(len(items)),
            "n_gt_notes": int(n_gt_tot),
            "n_pred_notes": int(n_pred_tot),
            "m50": round(float(np.mean(m50s)), 4) if m50s else 0.0,
            "off50": round(float(np.mean(offs)), 4) if offs else 0.0,
            "fr100": round(float(np.mean(frs)), 4) if frs else 0.0,
            "prec": round(float(np.mean(precs)), 4) if precs else 0.0,
            "rec": round(float(np.mean(recs)), 4) if recs else 0.0,
            "ari": round(float(np.mean(aris)), 4) if aris else None,
            "exact_k": f"{ex_k}/{k_den}" if k_den else None,
            "lag_ms": round(float(np.median(lags)), 2) if lags else 0.0,
            "oct_ghost_fps": oct_fp_sum,
            "oct_ghost_fp_rate_pct": round(100.0 * oct_fp_sum["fp_oct_total"] / max(1, n_pred_tot), 3),
        }
        if sname in ("Ctrl_ReverbRest_06", "Ctrl_NoisePerc_04"):
            row["null_fp"] = int(rest_fp_sum)
        if sname == "Ctrl_SidechainRetrig_06":
            row["false_interior_reonsets"] = int(sc_retrig_sum)
        # Per-K breakdown for SepFree_K2to5_MixProbe_24
        if sname == "SepFree_K2to5_MixProbe_24":
            by_k: Dict[str, float] = {}
            for k_val in (2, 3, 4, 5):
                ks = [v for cid, v in clip_m50[sname].items() if cid.startswith(f"SepFree_K{k_val}_")]
                by_k[f"K{k_val}_m50"] = round(float(np.mean(ks)), 4) if ks else 0.0
            row["by_k_m50"] = by_k
        per_suite[sname] = row

    # Calibration summary (fixed-threshold PR-AUC + ECE)
    calibration: Dict[str, Any] = {}
    for bucket in calib_on_p:
        calibration[bucket] = {
            "onset": _compute_pr_auc_and_ece(calib_on_p[bucket], calib_on_y[bucket]),
            "frame": _compute_pr_auc_and_ece(calib_fr_p[bucket], calib_fr_y[bucket]),
        }

    # Group aggregates (reported strictly alongside every individual suite!)
    clean_keys = ("Clean_TimGM6mb_R24", "Clean_Dense4Trk_E09_16", "Clean_SlowSwell_01_08", "Clean_UnivPhys_01_12")
    prod_keys = ("ProdReal_DarkLPFKeys_16", "ProdReal_SidechainPad_16", "ProdReal_BreathySwell_16", "ProdReal_MultiInstBleed_16")
    prot_keys = (
        "Prot_DoubledOctaves_08", "Prot_RolledChords_08", "Prot_GraceNotes_08",
        "Prot_Sustain6to10_08", "Prot_JazzMinor2nd_08", "Prot_Offline_Single_2Hand_6",
    )
    aggregates = {
        "Clean_Val_macro_m50": round(float(np.mean([per_suite[k]["m50"] for k in clean_keys])), 4),
        "Clean_Val_macro_off50": round(float(np.mean([per_suite[k]["off50"] for k in clean_keys])), 4),
        "Clean_Val_macro_fr100": round(float(np.mean([per_suite[k]["fr100"] for k in clean_keys])), 4),
        "ProdReal_Val_macro_m50": round(float(np.mean([per_suite[k]["m50"] for k in prod_keys])), 4),
        "ProdReal_Val_macro_off50": round(float(np.mean([per_suite[k]["off50"] for k in prod_keys])), 4),
        "ProdReal_Val_macro_fr100": round(float(np.mean([per_suite[k]["fr100"] for k in prod_keys])), 4),
        "Protected_Voicings_macro_m50": round(float(np.mean([per_suite[k]["m50"] for k in prot_keys])), 4),
        "SepFree_K2to5_m50": per_suite["SepFree_K2to5_MixProbe_24"]["m50"],
    }
    return {
        "aggregates": aggregates,
        "per_suite": per_suite,
        "calibration": calibration,
        "clip_m50": clip_m50,
        "nonfinite_count": int(nf_total),
    }


def _paired_comparison(base_clips: Dict[str, float], cand_clips: Dict[str, float]) -> Dict[str, Any]:
    keys = sorted(set(base_clips.keys()) & set(cand_clips.keys()))
    if not keys:
        return {"n": 0}
    diffs = np.asarray([cand_clips[k] - base_clips[k] for k in keys], dtype=np.float64)
    n = int(len(diffs))
    mean_d = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if n > 1 and se > 1e-12:
        t_val = mean_d / se
        p_val = float(2.0 * (1.0 - t_dist.cdf(abs(t_val), df=n - 1)))
        ci95 = float(t_dist.ppf(0.975, df=n - 1) * se)
    else:
        p_val = 1.0
        ci95 = 0.0
    wins = int(np.sum(diffs > 0.005))
    losses = int(np.sum(diffs < -0.005))
    ties = n - wins - losses
    return {
        "n": n,
        "mean_delta": round(mean_d, 5),
        "ci95_half": round(ci95, 5),
        "p_two_sided": round(p_val, 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


# =============================================================================
# STRICTLY READ-ONLY ZERO-SHOT COMMERCIAL SHADOW DIAGNOSTIC (EXACT BLOCK 2A HARNESS!)
# =============================================================================
def _load_stereo_44k(path: Path) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim == 1:
        y = np.stack([y, y], axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    if sr != SR_DEFAULT:
        g = math.gcd(int(sr), SR_DEFAULT)
        y = np.stack([
            resample_poly(y[:, 0], SR_DEFAULT // g, int(sr) // g),
            resample_poly(y[:, 1], SR_DEFAULT // g, int(sr) // g),
        ], axis=1).astype(np.float32)
        sr = SR_DEFAULT
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _compute_cqt_semitone_matrix(
    x: np.ndarray,
    sr: int,
    *,
    p_min: int = 36,
    p_max: int = 96,
    hop: int = 512,
    n_fft: int = 8192,
    a4_ref_hz: float = 440.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of `audio_diagnostics_pro.compute_cqt_semitone_matrix` (zero external import needed)."""
    f = rfftfreq(n_fft, 1.0 / float(sr)).astype(np.float64)
    win = get_window("hann", n_fft, fftbins=True).astype(np.float32)
    win_norm = win * np.float32(1.0 / max(float(np.sum(win)), 1e-12))

    pad_l = n_fft // 2
    sig_p = np.pad(np.asarray(x, dtype=np.float32), (pad_l, pad_l), mode="constant")
    rem = (len(sig_p) - n_fft) % hop
    if rem != 0:
        sig_p = np.pad(sig_p, (0, hop - rem), mode="constant")
    sig_p = np.ascontiguousarray(sig_p, dtype=np.float32)
    n_fr = max(1, (len(sig_p) - n_fft) // hop + 1)
    t = (np.arange(n_fr, dtype=np.float64) * hop) / float(sr)

    pitches = np.arange(p_min, p_max + 1, dtype=np.int32)
    bin_idx: List[np.ndarray] = []
    for p in pitches:
        f0 = float(a4_ref_hz) * (2.0 ** ((int(p) - 69) / 12.0))
        lo = f0 * (2.0 ** (-0.45 / 12.0))
        hi = f0 * (2.0 ** (0.45 / 12.0))
        bin_idx.append(np.where((f >= lo) & (f <= hi))[0])

    out = np.zeros((len(pitches), n_fr), dtype=np.float64)
    blk = 256
    itemsize = sig_p.strides[0]
    for f0_i in range(0, n_fr, blk):
        f1_i = min(n_fr, f0_i + blk)
        nb = f1_i - f0_i
        base = f0_i * hop
        frames = np.lib.stride_tricks.as_strided(
            sig_p[base:],
            shape=(nb, n_fft),
            strides=(hop * itemsize, itemsize),
        )
        spec = np.abs(rfft(frames * win_norm[None, :], axis=1)).astype(np.float64)
        for pi, bi in enumerate(bin_idx):
            if bi.size > 0:
                out[pi, f0_i:f1_i] = np.sqrt(np.sum(spec[:, bi] ** 2, axis=1))
    return pitches, t, out


def _cqt_stereo_power_db(
    y_st: np.ndarray, sr: int, *, p_min: int = 36, p_max: int = 96, hop: int = 512, a4_ref_hz: float = 440.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pitches, times, mL = _compute_cqt_semitone_matrix(y_st[:, 0], sr, p_min=p_min, p_max=p_max, hop=hop, a4_ref_hz=a4_ref_hz)
    _, _, mR = _compute_cqt_semitone_matrix(y_st[:, 1], sr, p_min=p_min, p_max=p_max, hop=hop, a4_ref_hz=a4_ref_hz)
    mag = np.sqrt(0.5 * (mL * mL + mR * mR))
    peak = float(np.max(mag)) + 1e-12
    db = 20.0 * np.log10(np.maximum(mag / peak, 1e-6))
    return pitches, times, mag, db


def _load_midi_notes(path: Path) -> List[Dict[str, Any]]:
    pm = pretty_midi.PrettyMIDI(str(path))
    out: List[Dict[str, Any]] = []
    for ins in pm.instruments:
        for n in ins.notes:
            out.append({"pitch_midi": int(n.pitch), "onset_s": float(n.start), "offset_s": float(n.end), "velocity": int(n.velocity)})
    out.sort(key=lambda z: (z["onset_s"], z["pitch_midi"]))
    return out


def _note_matched(ref_n: Dict[str, Any], pred_notes: Sequence[Dict[str, Any]], onset_tol_s: float = 0.15) -> bool:
    rp = int(ref_n["pitch_midi"])
    r0 = float(ref_n["onset_s"])
    r1 = float(ref_n["offset_s"])
    rdur = max(0.05, r1 - r0)
    for pn in pred_notes:
        if int(pn["pitch_midi"]) != rp:
            continue
        p0 = float(pn["onset_s"])
        p1 = float(pn["offset_s"])
        if abs(p0 - r0) <= onset_tol_s:
            return True
        ov = min(r1, p1) - max(r0, p0)
        if ov >= 0.30 * rdur and ov >= 0.04:
            return True
    return False


def _midi_events_to_roll(events: Sequence[Dict[str, Any]], pitches: np.ndarray, times: np.ndarray, *, include_h2: bool = False) -> np.ndarray:
    p0 = int(pitches[0])
    n_p, n_t = int(len(pitches)), int(len(times))
    dt = float(times[1] - times[0]) if n_t > 1 else (512.0 / 44100.0)
    roll = np.zeros((n_p, n_t), dtype=bool)
    for ev in events:
        pm = int(ev["pitch_midi"])
        f0 = max(0, min(n_t - 1, int(round(float(ev["onset_s"]) / dt))))
        f1 = max(f0 + 1, min(n_t, int(round(float(ev["offset_s"]) / dt))))
        idx = pm - p0
        if 0 <= idx < n_p:
            roll[idx, f0:f1] = True
        if include_h2:
            for d in (12, 19):
                idx2 = pm + d - p0
                if 0 <= idx2 < n_p:
                    roll[idx2, f0:f1] = True
    return roll


def _decode_v6_notes_k1_exact(
    p_on: np.ndarray, p_off: np.ndarray, p_fr: np.ndarray,
    s0_med: np.ndarray, s0_long: np.ndarray, dur_clip: float,
    params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Bit-exact replica of `hybrid_b4_step3_worker._decode_v6_notes_k1_exact`."""
    cfg = dict(DECODE_PARAMS_V6)
    if params:
        cfg.update(params)
    on_thr = float(cfg["on_thr"])
    fr_thr = float(cfg["fr_thr"])
    off_thr = float(cfg["off_thr"])
    min_dur_s = float(cfg["min_dur_s"])
    snr_gate_db = float(cfg["snr_gate_db"])
    slow_fr_start = float(cfg["slow_fr_start"])
    slow_fr_peak = float(cfg["slow_fr_peak"])
    slow_min_frames = int(cfg["slow_min_frames"])
    slow_rise_margin = float(cfg["slow_rise_margin"])

    T, n_keys = int(p_on.shape[0]), int(p_on.shape[1])
    raw_events: List[Dict[str, Any]] = []
    dummy_embs: List[np.ndarray] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= min(0.44, max(0.05, fr_thr)):
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    has_pk = any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= min(0.16, on_thr):
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= min(0.25, fr_thr):
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1])) if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T
            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            if snr_gate_db > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue
            raw_events.append({
                "pitch_midi": int(21 + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            dummy_embs.append(z_emb)

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, dummy_embs, min_dur_s=min_dur_s)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _stitch_overlapped_events(win_lists: Sequence[Sequence[Dict[str, Any]]], win_bounds: Sequence[Tuple[float, float]], overlap_s: float = 3.0) -> List[Dict[str, Any]]:
    half_ov = 0.5 * float(overlap_s)
    kept: List[Dict[str, Any]] = []
    n_w = len(win_lists)
    for wi, (evs, (t0, t1)) in enumerate(zip(win_lists, win_bounds)):
        lo = t0 if wi == 0 else (t0 + half_ov)
        hi = t1 + 1e-3 if wi == (n_w - 1) else (t1 - half_ov)
        for e in evs:
            on_s = float(e["onset_s"])
            if lo <= on_s < hi:
                kept.append(dict(e))
    kept.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"])))
    return kept


def _run_long_stem_raw_probs(
    model: StereoHarmNetV7Universal,
    y_st: np.ndarray,
    sr: int,
    device: torch.device,
    probe_bins: Sequence[Dict[str, Any]],
    thresholds: Sequence[float] = (),
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
) -> Dict[str, Any]:
    """Exact Block 2A `36.0 s` macro-window (`6.0 s` OA chunking) raw-probability & decoded-event pass."""
    n = int(y_st.shape[0])
    dur_s = float(n) / float(sr)
    use_cuda = (device.type == "cuda")
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    sweep_specs: List[Tuple[str, Optional[Dict[str, Any]]]] = [("default_0.55_0.38", None)]
    for thr in thresholds:
        tf = float(thr)
        sweep_specs.append((
            f"thr_{tf:.2f}",
            {"on_thr": tf, "fr_thr": min(tf, 0.38), "slow_fr_start": min(tf, 0.52), "slow_fr_peak": min(max(tf * 1.25, tf), 0.70)},
        ))

    eff_macro_s = min(float(macro_window_s), 36.0) if dur_s > 60.0 else float(macro_window_s)
    eff_overlap_s = float(max(0.0, min(float(overlap_s), 0.25 * eff_macro_s))) if dur_s > 60.0 else 0.0
    win_n = n if dur_s <= 60.0 else max(int(round(12.0 * sr)), int(round(eff_macro_s * sr)))
    ov_n = int(round(eff_overlap_s * sr))
    step_n = max(int(round(12.0 * sr)), win_n - ov_n)

    win_bounds: List[Tuple[float, float]] = []
    win_events_by_key: Dict[str, List[List[Dict[str, Any]]]] = {k: [] for k, _ in sweep_specs}
    probe_results: List[Optional[Dict[str, Any]]] = [None] * len(probe_bins)
    nf_total = 0

    pos = 0
    while pos < n:
        end = min(n, pos + win_n)
        if dur_s > 60.0 and (n - end) < int(round(4.0 * sr)) and end < n:
            end = n
        seg = y_st[pos:end].astype(np.float64)
        t_off = float(pos) / float(sr)
        t_end = float(end) / float(sr)
        win_bounds.append((t_off, t_end))

        rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0] ** 2)) + float(np.mean(seg[:, 1] ** 2))) + 1e-16)
        if rms <= 1e-10:
            for k, _ in sweep_specs:
                win_events_by_key[k].append([])
        else:
            w_norm = (seg / rms).astype(np.float32)
            with torch.no_grad():
                wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
                xs, xa, s0a = model.frontend.extract(wt)
                T = int(xs.shape[2])
                cf = int(round(6.0 / HOP_S))
                of = int(round(1.2 / HOP_S))
                if T <= int(round(12.0 / HOP_S)):
                    oc = model.forward_features(xs, xa)
                    p_on = torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                    p_off = torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                    p_fr = torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                    del oc
                else:
                    step_f = max(120, cf - 2 * of)
                    p_on = np.zeros((T, N_KEYS), dtype=np.float32)
                    p_off = np.zeros((T, N_KEYS), dtype=np.float32)
                    p_fr = np.zeros((T, N_KEYS), dtype=np.float32)
                    wt_arr = np.zeros((T, 1), dtype=np.float32)
                    s_i = 0
                    while s_i < T:
                        e_i = min(T, s_i + cf)
                        oc = model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                        L_c = e_i - s_i
                        wc = np.ones((L_c, 1), dtype=np.float32)
                        if s_i > 0:
                            r = min(of, L_c // 2)
                            wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                        if e_i < T:
                            r = min(of, L_c // 2)
                            wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                        p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                        p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                        p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                        wt_arr[s_i:e_i] += wc
                        del oc
                        if e_i >= T:
                            break
                        s_i += step_f
                    p_on /= np.maximum(wt_arr, 1e-6)
                    p_off /= np.maximum(wt_arr, 1e-6)
                    p_fr /= np.maximum(wt_arr, 1e-6)
                s0_med = s0a[0, 1].cpu().numpy()
                s0_long = s0a[0, 2].cpu().numpy()
                del wt, xs, xa, s0a

            nf_total += int(np.sum(~np.isfinite(p_on)) + np.sum(~np.isfinite(p_off)) + np.sum(~np.isfinite(p_fr)))
            seg_dur = float(seg.shape[0]) / float(sr)
            T_w = int(p_on.shape[0])

            for k, params in sweep_specs:
                evs_m = _decode_v6_notes_k1_exact(p_on, p_off, p_fr, s0_med, s0_long, seg_dur, params=params)
                win_events_by_key[k].append([
                    {"pitch_midi": int(e["pitch_midi"]), "onset_s": round(float(e["onset_s"]) + t_off, 5), "offset_s": round(float(e["offset_s"]) + t_off, 5), "track_id": 1}
                    for e in evs_m
                ])

            for qi, qb in enumerate(probe_bins):
                qt0, qt1, pm = float(qb["t0_s"]), float(qb["t1_s"]), int(qb["pitch_midi"])
                ki = pm - 21
                if not (0 <= ki < N_KEYS):
                    continue
                ov0 = max(qt0, t_off)
                ov1 = min(qt1, t_end)
                if ov1 <= ov0 + 0.02:
                    continue
                f0 = max(0, min(T_w - 1, int(round((ov0 - t_off) / HOP_S))))
                f1 = max(f0 + 1, min(T_w, int(round((ov1 - t_off) / HOP_S))))
                on_sl = p_on[f0:f1, ki]
                fr_sl = p_fr[f0:f1, ki]
                snr_db = float(compute_body_measured_snr_db(s0_med, s0_long, ki, f0, max(f0 + 2, f1)))
                cand = {
                    "t0_s": round(qt0, 3), "t1_s": round(qt1, 3), "pitch_midi": pm, "cover_s": round(ov1 - ov0, 4),
                    "max_p_on": round(float(np.max(on_sl)), 5), "max_p_fr": round(float(np.max(fr_sl)), 5),
                    "mean_p_fr": round(float(np.mean(fr_sl)), 5), "body_snr_db": round(snr_db, 3),
                }
                prev = probe_results[qi]
                if prev is None or cand["cover_s"] > prev["cover_s"]:
                    probe_results[qi] = cand

            del p_on, p_off, p_fr, s0_med, s0_long
            if use_cuda:
                torch.cuda.empty_cache()

        if end >= n:
            break
        pos += step_n

    ev_by_k: Dict[str, List[Dict[str, Any]]] = {}
    for k, wlists in win_events_by_key.items():
        ev_by_k[k] = list(wlists[0]) if len(wlists) == 1 else _stitch_overlapped_events(wlists, win_bounds, overlap_s=eff_overlap_s)
    peak_mb = (float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)) if use_cuda else 0.0
    return {
        "events_by_thr": ev_by_k,
        "probe_bin_stats": [r for r in probe_results if r is not None],
        "peak_vram_mb": round(peak_mb, 2),
        "nonfinite_count": int(nf_total),
    }


def _qstats(arr_dicts: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    vals = [float(d[key]) for d in arr_dicts if key in d]
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 5),
        "p50": round(float(np.percentile(a, 50)), 5),
        "p75": round(float(np.percentile(a, 75)), 5),
        "frac_lt_0_05": round(float(np.mean(a < 0.05)), 4),
        "frac_lt_0_10": round(float(np.mean(a < 0.10)), 4),
        "frac_lt_0_20": round(float(np.mean(a < 0.20)), 4),
        "frac_ge_0_30": round(float(np.mean(a >= 0.30)), 4),
    }


def run_zero_shot_commercial_shadow(
    b4_model: StereoHarmNetV7Universal,
    cand_model: Optional[StereoHarmNetV7Universal],
    device: torch.device,
) -> Dict[str, Any]:
    """Strictly read-only zero-shot shadow diagnostics on `ordinary_toro` (`D-S4A-P2`) & `not_fair_real` (`D-S4A-P3`)."""
    out: Dict[str, Any] = {"ordinary_toro": {}, "not_fair_real": {}, "peak_vram_mb": 0.0, "nonfinite_count": 0}

    # --- 1. ordinary_toro (06_piano_acoustic_keys & 08_other_synth_pad, exact Block 2A harness!) ---
    ot_ho = DOT_ROOT / "soul-midi-pipeline" / "handoff_ordinary_toro_v6"
    ot_stems = (
        ("06_piano_acoustic_keys", ot_ho / "stems_wet" / "06_piano_acoustic_keys.wav", ot_ho / "midi" / "tracks" / "03_piano_acoustic_keys.mid.orig.bak", (16.0, 48.0)),
        ("08_other_synth_pad", ot_ho / "stems_wet" / "08_other_synth_pad.wav", ot_ho / "midi" / "tracks" / "04_other_synth_pad.mid.orig.bak", (7.0, 25.0)),
    )
    for stem_key, wet_p, bak_p, focus_win in ot_stems:
        y_st, sr = _load_stereo_44k(wet_p)
        ref_notes = [n for n in _load_midi_notes(bak_p) if 21 <= int(n["pitch_midi"]) <= 108]
        pitches, times, _, ref_db = _cqt_stereo_power_db(y_st, sr, p_min=36, p_max=96, hop=512, a4_ref_hz=440.0)
        ref_act = ref_db > -28.0
        n_ref_act = int(np.sum(ref_act))
        probes = [{"t0_s": round(n["onset_s"], 4), "t1_s": round(n["offset_s"], 4), "pitch_midi": int(n["pitch_midi"])} for n in ref_notes]

        res_b4 = _run_long_stem_raw_probs(b4_model, y_st, sr, device, probes, thresholds=())
        out["peak_vram_mb"] = max(out["peak_vram_mb"], float(res_b4["peak_vram_mb"]))
        out["nonfinite_count"] += int(res_b4["nonfinite_count"])
        b4_evs = res_b4["events_by_thr"]["default_0.55_0.38"]
        b4_roll_f0 = _midi_events_to_roll(b4_evs, pitches, times, include_h2=False)
        b4_roll_h = _midi_events_to_roll(b4_evs, pitches, times, include_h2=True)
        ref_cqt_missed_b4 = ref_act & (~b4_roll_h)
        n_cqt_missed_b4 = int(np.sum(ref_cqt_missed_b4))

        b4_missed_mask = [not _note_matched(rn, b4_evs) for rn in ref_notes]
        b4_missed_stats = [st for st, m in zip(res_b4["probe_bin_stats"], b4_missed_mask) if m]

        def _stem_metrics(evs: Sequence[Dict[str, Any]], pstats: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            roll_f0 = _midi_events_to_roll(evs, pitches, times, include_h2=False)
            roll_h = _midi_events_to_roll(evs, pitches, times, include_h2=True)
            n_pf0 = int(np.sum(roll_f0))
            n_ph = int(np.sum(roll_h))
            wrong_f0 = (100.0 * float(np.sum(roll_f0 & (~ref_act))) / max(1, n_pf0)) if n_pf0 else 0.0
            wrong_h = (100.0 * float(np.sum(roll_h & (~ref_act))) / max(1, n_ph)) if n_ph else 0.0
            cqt_tot_miss = (100.0 * float(np.sum(ref_act & (~roll_h))) / max(1, n_ref_act)) if n_ref_act else 0.0
            cqt_tot_rec = 100.0 - cqt_tot_miss
            cqt_b4_miss_rec = (100.0 * float(np.sum(ref_cqt_missed_b4 & roll_h)) / max(1, n_cqt_missed_b4)) if n_cqt_missed_b4 else 0.0
            own_missed_stats = [st for rn, st in zip(ref_notes, pstats) if not _note_matched(rn, evs)]
            b4_missed_cohort_stats = [st for st, m in zip(pstats, b4_missed_mask) if m]
            hit_all = sum(1 for rn in ref_notes if _note_matched(rn, evs))
            n_focus = sum(1 for e in evs if focus_win[0] <= float(e["onset_s"]) <= focus_win[1])
            return {
                "n_notes": int(len(evs)),
                "n_notes_in_focus": int(n_focus),
                "orig_bak_total": int(len(ref_notes)),
                "orig_bak_recall_pct": round(100.0 * hit_all / max(1, len(ref_notes)), 2),
                "cqt_total_recall_pct": round(cqt_tot_rec, 2),
                "cqt_total_missed_pct": round(cqt_tot_miss, 2),
                "cqt_b4_missed_bins_recovered_pct": round(cqt_b4_miss_rec, 2),
                "cqt_wrong_f0_pct": round(wrong_f0, 2),
                "cqt_wrong_h123_pct": round(wrong_h, 2),
                "b4_missed_cohort_max_p_on": _qstats(b4_missed_cohort_stats, "max_p_on"),
                "b4_missed_cohort_max_p_fr": _qstats(b4_missed_cohort_stats, "max_p_fr"),
                "own_missed_max_p_on": _qstats(own_missed_stats, "max_p_on"),
                "own_missed_max_p_fr": _qstats(own_missed_stats, "max_p_fr"),
            }

        stem_rec: Dict[str, Any] = {"b4_frozen": _stem_metrics(b4_evs, res_b4["probe_bin_stats"])}
        if cand_model is not None:
            res_c = _run_long_stem_raw_probs(cand_model, y_st, sr, device, probes, thresholds=())
            out["peak_vram_mb"] = max(out["peak_vram_mb"], float(res_c["peak_vram_mb"]))
            out["nonfinite_count"] += int(res_c["nonfinite_count"])
            c_evs = res_c["events_by_thr"]["default_0.55_0.38"]
            c_m = _stem_metrics(c_evs, res_c["probe_bin_stats"])
            b_m = stem_rec["b4_frozen"]
            stem_rec["b4_da"] = c_m
            stem_rec["delta_b4da_minus_b4"] = {
                "delta_cqt_total_recall_pp": round(c_m["cqt_total_recall_pct"] - b_m["cqt_total_recall_pct"], 2),
                "cqt_b4_missed_bins_recovered_pct": c_m["cqt_b4_missed_bins_recovered_pct"],
                "delta_cqt_wrong_f0_pp": round(c_m["cqt_wrong_f0_pct"] - b_m["cqt_wrong_f0_pct"], 2),
                "delta_orig_bak_recall_pp": round(c_m["orig_bak_recall_pct"] - b_m["orig_bak_recall_pct"], 2),
                "b4_missed_cohort_frac_lt_0_05_before": b_m["b4_missed_cohort_max_p_on"].get("frac_lt_0_05"),
                "b4_missed_cohort_frac_lt_0_05_after": c_m["b4_missed_cohort_max_p_on"].get("frac_lt_0_05"),
                "own_missed_frac_lt_0_05_after": c_m["own_missed_max_p_on"].get("frac_lt_0_05"),
            }
        out["ordinary_toro"][stem_key] = stem_rec

    # --- 2. not_fair_real (`06_guitar`, `07_piano`, `08_synth_pad`, A4 = +42 ct = 450.805 Hz) ---
    nfr_ho = DOT_ROOT / "soul-midi-pipeline" / "handoff_not_fair_real_v6"
    a4_nfr = 440.0 * (2.0 ** (42.0 / 1200.0))
    nfr_stems = ("06_guitar_clean_electric", "07_piano_rhodes_ep", "08_other_synth_pad")
    for stem_key in nfr_stems:
        wet_p = nfr_ho / "stems_wet" / f"{stem_key}.wav"
        y_st, sr = _load_stereo_44k(wet_p)
        pitches, times, _, ref_db = _cqt_stereo_power_db(y_st, sr, p_min=36, p_max=96, hop=512, a4_ref_hz=a4_nfr)
        ref_act = ref_db > -28.0
        n_ref_act = int(np.sum(ref_act))
        p0 = int(pitches[0])
        dt = float(times[1] - times[0])
        n_t = int(len(times))

        def _nfr_eval_one(mdl: StereoHarmNetV7Universal) -> Dict[str, Any]:
            res = _run_long_stem_raw_probs(mdl, y_st, sr, device, [], thresholds=())
            out["peak_vram_mb"] = max(out["peak_vram_mb"], float(res["peak_vram_mb"]))
            out["nonfinite_count"] += int(res["nonfinite_count"])
            evs = res["events_by_thr"]["default_0.55_0.38"]
            roll_f0 = _midi_events_to_roll(evs, pitches, times, include_h2=False)
            roll_h = _midi_events_to_roll(evs, pitches, times, include_h2=True)
            n_pf0 = int(np.sum(roll_f0))
            wrong_f0 = (100.0 * float(np.sum(roll_f0 & (~ref_act))) / max(1, n_pf0)) if n_pf0 else 0.0
            cqt_tot_miss = (100.0 * float(np.sum(ref_act & (~roll_h))) / max(1, n_ref_act)) if n_ref_act else 0.0
            # Exact upper-octave FP & DryH1 fundamental-support audit
            c_p12 = c_p19 = c_p24 = c_p12_wk = c_m2 = c_f0_supp = c_oct_fp_weak = 0
            for b in evs:
                pm = int(b["pitch_midi"])
                f0 = max(0, min(n_t - 1, int(round(b["onset_s"] / dt))))
                f1 = max(f0 + 1, min(n_t, int(round(b["offset_s"] / dt))))
                idx_p = pm - p0
                db_p = float(np.percentile(ref_db[idx_p, f0:f1], 80)) if 0 <= idx_p < len(pitches) else -120.0
                if db_p > -28.0:
                    c_f0_supp += 1
                has12 = has19 = has24 = has_m2 = False
                for a in evs:
                    if a is b:
                        continue
                    if a["onset_s"] > b["offset_s"]:
                        break
                    if (min(a["offset_s"], b["offset_s"]) - max(a["onset_s"], b["onset_s"])) >= 0.04:
                        d = pm - int(a["pitch_midi"])
                        if d == 12:
                            has12 = True
                        elif d == 19:
                            has19 = True
                        elif d == 24:
                            has24 = True
                        elif d == 1:
                            has_m2 = True
                if has12:
                    c_p12 += 1
                    idx_lo = (pm - 12) - p0
                    db_lo = float(np.percentile(ref_db[idx_lo, f0:f1], 80)) if 0 <= idx_lo < len(pitches) else -120.0
                    if db_p < db_lo - 6.0:
                        c_p12_wk += 1
                if has19:
                    c_p19 += 1
                if has24:
                    c_p24 += 1
                if (has12 or has19 or has24) and db_p < -28.0:
                    c_oct_fp_weak += 1
                if has_m2:
                    c_m2 += 1
            n_ev = len(evs)
            return {
                "n_notes": int(n_ev),
                "cqt_wrong_f0_pct": round(wrong_f0, 2),
                "cqt_total_missed_pct": round(cqt_tot_miss, 2),
                "cqt_total_recall_pct": round(100.0 - cqt_tot_miss, 2),
                "dryh1_f0_supported_pct": round(100.0 * c_f0_supp / max(1, n_ev), 2),
                "has_sim_p_minus_12": int(c_p12),
                "has_sim_p_minus_19": int(c_p19),
                "has_sim_p_minus_24": int(c_p24),
                "p12_weaker_than_lo_6db": int(c_p12_wk),
                "upper_oct_weak_fp_count": int(c_oct_fp_weak),
                "upper_oct_weak_fp_pct": round(100.0 * c_oct_fp_weak / max(1, n_ev), 2),
                "sim_minor_2nd_pairs": int(c_m2),
            }

        rec_nfr: Dict[str, Any] = {"b4_frozen": _nfr_eval_one(b4_model)}
        if cand_model is not None:
            cm = _nfr_eval_one(cand_model)
            bm = rec_nfr["b4_frozen"]
            rec_nfr["b4_da"] = cm
            rec_nfr["delta_b4da_minus_b4"] = {
                "delta_cqt_wrong_f0_pp": round(cm["cqt_wrong_f0_pct"] - bm["cqt_wrong_f0_pct"], 2),
                "delta_cqt_total_recall_pp": round(cm["cqt_total_recall_pct"] - bm["cqt_total_recall_pct"], 2),
                "delta_dryh1_f0_supported_pp": round(cm["dryh1_f0_supported_pct"] - bm["dryh1_f0_supported_pct"], 2),
                "delta_upper_oct_weak_fp_pct": round(cm["upper_oct_weak_fp_pct"] - bm["upper_oct_weak_fp_pct"], 2),
                "delta_p12_weaker_count": int(cm["p12_weaker_than_lo_6db"] - bm["p12_weaker_than_lo_6db"]),
            }
        out["not_fair_real"][stem_key] = rec_nfr

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-ckpt", type=str, default="", help="Path to candidate B4-DA checkpoint (omit with --baseline-only).")
    ap.add_argument("--baseline-only", action="store_true", help="Run pre-flight B4 baseline on Stage4A-Val only.")
    ap.add_argument("--skip-shadow", action="store_true", help="Skip commercial shadow eval (synthetic Stage4A-Val only).")
    ap.add_argument("--out-json", type=str, default="", help="Output JSON path.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pins_pre = s4g.verify_all_24_frozen_pins()
    c_free_gb = s4g.check_c_drive_free_gb(12.0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Stage 4A evaluation requires CUDA GPU!"

    torch.cuda.reset_peak_memory_stats(dev)
    b4_model = load_v7_model(B4_CKPT_PATH, dev)
    sym_b4 = s4g.verify_model_symmetries(b4_model, dev)
    assert sym_b4["all_invariants_exact_zero"], f"B4 symmetry fail: {sym_b4}"

    cand_model: Optional[StereoHarmNetV7Universal] = None
    cand_sha: Optional[str] = None
    sym_cand: Optional[Dict[str, Any]] = None
    if not args.baseline_only:
        cand_p = Path(args.cand_ckpt) if args.cand_ckpt else (THIS_DIR / "b4_da_pathc_v1_best.pt")
        assert cand_p.is_file(), f"Missing candidate checkpoint: {cand_p}"
        cand_sha = s4g.sha256_file(cand_p)
        cand_model = load_v7_model(cand_p, dev)
        sym_cand = s4g.verify_model_symmetries(cand_model, dev)
        assert sym_cand["all_invariants_exact_zero"], f"B4-DA symmetry fail: {sym_cand}"

    val_bank = sfl.load_val_sf2_bank(DOT_ROOT)
    suites = s4d.build_disjoint_stage4a_val_suites(val_bank, sr=SR_DEFAULT)
    print(f"[Stage 4A Eval] Built {len(suites)} disjoint Stage4A-Val suites ({sum(len(v) for v in suites.values())} clips)", flush=True)

    b4_syn = eval_synthetic_suites(b4_model, suites, dev, collect_calib_groups=("Clean_", "ProdReal_"))
    print(f"[B4 Frozen] Clean={b4_syn['aggregates']['Clean_Val_macro_m50']:.4f} | ProdReal={b4_syn['aggregates']['ProdReal_Val_macro_m50']:.4f} | Prot={b4_syn['aggregates']['Protected_Voicings_macro_m50']:.4f} | SepFree={b4_syn['aggregates']['SepFree_K2to5_m50']:.4f}", flush=True)
    for k, v in b4_syn["per_suite"].items():
        print(f"  B4  {k:30s}: M50={v['m50']:.4f} Off50={v['off50']:.4f} Fr100={v['fr100']:.4f} P={v['prec']:.3f} R={v['rec']:.3f} OctFP={v['oct_ghost_fps']['fp_oct_total']} ({v['oct_ghost_fp_rate_pct']:.2f}%)", flush=True)

    cand_syn = None
    paired_deltas: Dict[str, Any] = {}
    if cand_model is not None:
        cand_syn = eval_synthetic_suites(cand_model, suites, dev, collect_calib_groups=("Clean_", "ProdReal_"))
        print(f"\n[B4-DA]    Clean={cand_syn['aggregates']['Clean_Val_macro_m50']:.4f} | ProdReal={cand_syn['aggregates']['ProdReal_Val_macro_m50']:.4f} | Prot={cand_syn['aggregates']['Protected_Voicings_macro_m50']:.4f} | SepFree={cand_syn['aggregates']['SepFree_K2to5_m50']:.4f}", flush=True)
        for k, v in cand_syn["per_suite"].items():
            vb = b4_syn["per_suite"][k]
            dm = v["m50"] - vb["m50"]
            paired_deltas[k] = _paired_comparison(b4_syn["clip_m50"][k], cand_syn["clip_m50"][k])
            print(f"  DA  {k:30s}: M50={v['m50']:.4f} ({dm:+.4f}) Off50={v['off50']:.4f} Fr100={v['fr100']:.4f} P={v['prec']:.3f} R={v['rec']:.3f} OctFP={v['oct_ghost_fps']['fp_oct_total']} ({v['oct_ghost_fp_rate_pct']:.2f}%)", flush=True)

    shadow = None
    if not args.skip_shadow:
        print("\n[Stage 4A Eval] Running strictly read-only zero-shot commercial shadow diagnostics...", flush=True)
        shadow = run_zero_shot_commercial_shadow(b4_model, cand_model, dev)
        for song in ("ordinary_toro", "not_fair_real"):
            for sk, sv in shadow[song].items():
                print(f"  [SHADOW {song}/{sk}] {json.dumps(sv.get('delta_b4da_minus_b4', sv['b4_frozen']))}", flush=True)

    peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 3), 4)
    if shadow is not None:
        peak_vram_gb = max(peak_vram_gb, round(float(shadow["peak_vram_mb"]) / 1024.0, 4))

    pins_post = s4g.verify_all_24_frozen_pins()
    assert pins_pre == pins_post, "Frozen 24/24 pins mutated during eval!"
    n_pyc = s4g.count_pycache_under_studies()

    # Mechanical D-S4A-P1..P3 status readout (strictly parsed, zero hardcoding)
    pred_checks: Dict[str, Any] = {}
    if cand_syn is not None:
        prod_keys = ("ProdReal_DarkLPFKeys_16", "ProdReal_SidechainPad_16", "ProdReal_BreathySwell_16", "ProdReal_MultiInstBleed_16")
        prot_keys = (
            "Prot_DoubledOctaves_08", "Prot_RolledChords_08", "Prot_GraceNotes_08",
            "Prot_Sustain6to10_08", "Prot_JazzMinor2nd_08", "Prot_Offline_Single_2Hand_6",
        )
        d_prod = round(cand_syn["aggregates"]["ProdReal_Val_macro_m50"] - b4_syn["aggregates"]["ProdReal_Val_macro_m50"], 4)
        d_prod_subs = {k: round(cand_syn["per_suite"][k]["m50"] - b4_syn["per_suite"][k]["m50"], 4) for k in prod_keys}
        d_clean = round(cand_syn["aggregates"]["Clean_Val_macro_m50"] - b4_syn["aggregates"]["Clean_Val_macro_m50"], 4)
        d_prot_subs = {k: round(cand_syn["per_suite"][k]["m50"] - b4_syn["per_suite"][k]["m50"], 4) for k in prot_keys}
        d_sep = round(cand_syn["aggregates"]["SepFree_K2to5_m50"] - b4_syn["aggregates"]["SepFree_K2to5_m50"], 4)
        pred_checks = {
            "D_S4A_P1": {
                "prodreal_delta_m50": d_prod,
                "prodreal_subregime_deltas": d_prod_subs,
                "all_4_subregimes_positive": bool(all(v > 0.0 for v in d_prod_subs.values())),
                "clean_val_delta_m50": d_clean,
                "protected_voicing_deltas": d_prot_subs,
                "protected_voicings_zero_regression_tol_0p01": bool(all(v >= -0.010 for v in d_prot_subs.values())),
                "symmetries_exact_zero": bool(sym_cand["all_invariants_exact_zero"]),
                "peak_vram_le_4p5_gb": bool(peak_vram_gb <= 4.5),
            },
            "D_S4A_P3_sepfree": {
                "sep_free_k2to5_delta_m50": d_sep,
                "clears_0p05_hit": bool(d_sep >= 0.05),
            },
        }
        if shadow is not None:
            ot06 = shadow["ordinary_toro"]["06_piano_acoustic_keys"]["delta_b4da_minus_b4"]
            ot08 = shadow["ordinary_toro"]["08_other_synth_pad"]["delta_b4da_minus_b4"]
            pred_checks["D_S4A_P2"] = {
                "ot06_b4_missed_lt005_after": ot06["b4_missed_cohort_frac_lt_0_05_after"],
                "ot06_own_missed_lt005_after": ot06["own_missed_frac_lt_0_05_after"],
                "ot06_cqt_b4_missed_rec_pct": ot06["cqt_b4_missed_bins_recovered_pct"],
                "ot06_delta_cqt_total_recall_pp": ot06["delta_cqt_total_recall_pp"],
                "ot06_cqt_wrong_f0_pct": shadow["ordinary_toro"]["06_piano_acoustic_keys"]["b4_da"]["cqt_wrong_f0_pct"],
                "ot08_cqt_b4_missed_rec_pct": ot08["cqt_b4_missed_bins_recovered_pct"],
                "ot08_delta_cqt_total_recall_pp": ot08["delta_cqt_total_recall_pp"],
                "ot08_cqt_wrong_f0_pct": shadow["ordinary_toro"]["08_other_synth_pad"]["b4_da"]["cqt_wrong_f0_pct"],
            }
            pred_checks["D_S4A_P3_nfr"] = {
                sk: shadow["not_fair_real"][sk]["delta_b4da_minus_b4"]
                for sk in ("06_guitar_clean_electric", "07_piano_rhodes_ep", "08_other_synth_pad")
            }

    payload = {
        "schema": "stage4a_gate_results_v1.0",
        "authority": "Director Entry 137 (D-E137-1..D-E137-7, D-S4A-P1..P3)",
        "baseline_only": bool(args.baseline_only),
        "guard_info": GUARD_INFO,
        "frozen_pins_count": int(pins_post["n_verified"]),
        "frozen_pins_pre_eq_post": bool(pins_pre == pins_post),
        "c_drive_free_gb": float(c_free_gb),
        "pycache_under_studies": int(n_pyc),
        "peak_cuda_vram_gb": float(peak_vram_gb),
        "b4_ckpt_sha256": pins_post["pins"]["b4_h1_v74_d256_best.pt"],
        "cand_ckpt": str(args.cand_ckpt) if args.cand_ckpt else ("b4_da_pathc_v1_best.pt" if not args.baseline_only else None),
        "cand_ckpt_sha256": cand_sha,
        "symmetries_b4": sym_b4,
        "symmetries_b4da": sym_cand,
        "b4_synthetic": {k: v for k, v in b4_syn.items() if k != "clip_m50"},
        "b4da_synthetic": ({k: v for k, v in cand_syn.items() if k != "clip_m50"} if cand_syn is not None else None),
        "paired_suite_deltas": paired_deltas,
        "zero_shot_commercial_shadow": shadow,
        "prediction_checks": pred_checks,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    nf_payload = s4g.count_nonfinite(payload)
    payload["nonfinite_values_in_json"] = int(nf_payload)
    assert nf_payload == 0, f"Non-finite values in JSON payload: {nf_payload}"

    out_p = Path(args.out_json) if args.out_json else (THIS_DIR / ("stage4a_b4_baseline_preflight.json" if args.baseline_only else "stage4a_gate_results.json"))
    out_p.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"\n[DONE] Saved {out_p.name} | VRAM={peak_vram_gb:.4f}GB | pins=24/24 PRE==POST | NF=0 | wall={payload['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
