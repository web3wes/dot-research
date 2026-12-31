#!/usr/bin/env python3
"""Track 4 — Automated 6-Class Causal Fault Attribution, Competing-Note Ownership Verifier,
and Path A/B Identifiability Reporter (`fault_attribution.py`).

Replaces opaque `UPSTREAM_DEFECT_SKIP` stops with deterministic, signal-verified root-cause
attribution across all six inverse-production failure modes:
  1. `MIDI_NOTE_ERROR`             — wrong pitch, missing/extra notes, timing lag, minor-2nd clash
  2. `CROSS_TRACK_NOTE_COLLISION`  — duplicate <=50 ms onsets across tracks (verified via
                                     competing-hypothesis projection `H_both` vs `H_A_only` vs `H_B_only`)
  3. `FUSED_OR_MISSING_LAYER`      — unsplit dual-layer stem or tonal unexplained residual layer
  4. `WRONG_VST_PATCH_OR_SYNTH`    — dry-vs-ref harmonic/spectral-centroid/envelope timbre mismatch
  5. `ARTICULATION_ENVELOPE_MISMATCH` — attack sharpness, decay slope, modulation depth, velocity arc
  6. `FX_SPACE_OR_SHARED_BUS_MISMATCH` — reverb/delay tail, stereo width/phase, EQ/sat, bus pumping

Also checks held-out section generalization (odd vs even tiles) and reports explicit
Path A (Forensic Historical Confidence) vs Path B (Functional/Behavioral Equivalence) uncertainty.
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
from scipy.optimize import nnls
from scipy.signal import stft

ASS_ROOT = Path(__file__).resolve().parent
WORKSPACE = ASS_ROOT.parent
SMP_ROOT = WORKSPACE / "soul-midi-pipeline"
GEN_DIR = SMP_ROOT / "general_separator"
RATE = 44100


def _rms_db(x: np.ndarray) -> float:
    return float(10.0 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12))


def _ensure_stereo(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return np.stack([a, a], axis=1)
    if a.shape[1] == 1:
        return np.repeat(a, 2, axis=1)
    return a[:, :2]


def _stereo_stats(x: np.ndarray) -> Tuple[float, float]:
    """Return `(stereo_width_sm, lr_corr)`."""
    s = _ensure_stereo(x).astype(np.float64)
    l, r = s[:, 0], s[:, 1]
    m = 0.5 * (l + r)
    sd = 0.5 * (l - r)
    width = math.sqrt(float(np.mean(sd * sd)) / (float(np.mean(m * m)) + 1e-12))
    corr = float(np.mean(l * r) / math.sqrt((float(np.mean(l * l)) + 1e-12) * (float(np.mean(r * r)) + 1e-12)))
    return float(width), float(corr)


def _spectral_profile(x: np.ndarray, sr: int = RATE) -> Dict[str, float]:
    """Compute spectral centroid (Hz), low/mid/high energy shares, and fast 25 ms modulation std (dB)."""
    m = _ensure_stereo(x).mean(axis=1).astype(np.float64)
    if len(m) < 2048 or float(np.mean(m * m)) < 1e-11:
        return {"centroid_hz": 0.0, "low_pct": 0.0, "mid_pct": 0.0, "high_pct": 0.0, "mod_std_db": 0.0, "decay_db_s": 0.0}
    freqs, _, Z = stft(m, fs=sr, nperseg=2048, noverlap=1536, boundary="zeros")
    pwr = np.abs(Z) ** 2
    psd = np.mean(pwr, axis=1) + 1e-18
    tot = float(np.sum(psd))
    cent = float(np.sum(freqs * psd) / tot)
    low = 100.0 * float(np.sum(psd[(freqs >= 20) & (freqs < 250)])) / tot
    mid = 100.0 * float(np.sum(psd[(freqs >= 250) & (freqs < 2500)])) / tot
    high = 100.0 * float(np.sum(psd[(freqs >= 2500) & (freqs <= 16000)])) / tot
    # 25 ms RMS envelope modulation & decay slope
    hop = max(1, int(round(0.025 * sr)))
    n_f = len(m) // hop
    if n_f >= 8:
        rms_f = np.sqrt(np.mean(m[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        db_f = 20.0 * np.log10(rms_f)
        act = db_f > (float(np.percentile(db_f, 92)) - 24.0)
        mod_std = float(np.std(db_f[act])) if np.sum(act) >= 4 else 0.0
        drops = np.diff(db_f) / 0.025
        neg = drops[drops < -3.0]
        decay = float(np.median(neg)) if len(neg) >= 4 else 0.0
    else:
        mod_std, decay = 0.0, 0.0
    return {
        "centroid_hz": round(cent, 1),
        "low_pct": round(low, 2),
        "mid_pct": round(mid, 2),
        "high_pct": round(high, 2),
        "mod_std_db": round(mod_std, 2),
        "decay_db_s": round(decay, 1),
    }


def _compute_residual_layer_evidence(ref_st: np.ndarray, rend_st: np.ndarray, sr: int = RATE) -> Dict[str, Any]:
    """Project `rend` out of `ref` in BOTH waveform and phase-invariant magnitude-STFT space to test for a missing layer."""
    n = min(len(ref_st), len(rend_st))
    ref = _ensure_stereo(ref_st[:n]).astype(np.float64)
    rnd = _ensure_stereo(rend_st[:n]).astype(np.float64)
    er = float(np.sum(ref * ref))
    en = float(np.sum(rnd * rnd))
    if er < 1e-11:
        return {
            "unexplained_energy_pct": 0.0,
            "unexplained_mag_energy_pct": 0.0,
            "effective_unexplained_pct": 0.0,
            "residual_tonality": 0.0,
            "ref_dual_layer": False,
            "ref_dual_reason": "",
        }
    alpha = float(np.clip(np.sum(ref * rnd) / max(en, 1e-12), 0.0, 2.5))
    resid = (ref - alpha * rnd).astype(np.float32)
    unexp_pct = 100.0 * float(np.sum(resid.astype(np.float64) ** 2)) / er
    # Phase-invariant magnitude-STFT projection: guards against free-running VST3 oscillator/LFO/chorus phase variance!
    nper = min(2048, max(256, n))
    _, _, Z_ref = stft(ref.mean(axis=1), fs=sr, nperseg=nper, noverlap=nper * 3 // 4, boundary="zeros")
    _, _, Z_rnd = stft(rnd.mean(axis=1), fs=sr, nperseg=nper, noverlap=nper * 3 // 4, boundary="zeros")
    M_ref = np.abs(Z_ref)
    M_rnd = np.abs(Z_rnd)
    m_ref_e = float(np.sum(M_ref * M_ref)) + 1e-18
    m_rnd_e = float(np.sum(M_rnd * M_rnd)) + 1e-18
    alpha_m = float(np.clip(np.sum(M_ref * M_rnd) / m_rnd_e, 0.0, 2.5))
    M_pos_res = np.maximum(0.0, M_ref - alpha_m * M_rnd)
    unexp_mag_pct = 100.0 * float(np.sum(M_pos_res * M_pos_res)) / m_ref_e
    eff_unexp_pct = min(unexp_pct, unexp_mag_pct)

    # Spectral peakedness (tonality) of unexplained magnitude residual: real missing instrument has sharp harmonic peaks
    psd = np.mean(M_pos_res ** 2, axis=1) + 1e-18
    geo = float(np.exp(np.mean(np.log(psd))))
    flatness = geo / (float(np.mean(psd)) + 1e-18)
    tonality = float(np.clip(1.0 - flatness, 0.0, 1.0))

    # Optional dual-layer physics on ref itself
    ref_dual = False
    ref_dual_reason = ""
    try:
        if str(GEN_DIR) not in sys.path:
            sys.path.insert(0, str(GEN_DIR))
        from dual_layer_physics import analyze_dual_layer_physics
        # Check highest-energy 6s window of reference stem
        w6 = min(n, 6 * sr)
        best_s, best_e = 0, -1.0
        for st in range(0, max(1, n - w6 + 1), max(1, 3 * sr)):
            e = float(np.sum(ref[st : st + w6] ** 2))
            if e > best_e:
                best_e, best_s = e, st
        dl = analyze_dual_layer_physics(ref[best_s : best_s + w6].astype(np.float32), sr=sr, dominant_slot=False)
        ref_dual = bool(dl.get("is_dual_layer", False))
        ref_dual_reason = str(dl.get("dual_reason", ""))
    except Exception:
        pass

    return {
        "unexplained_energy_pct": round(min(100.0, unexp_pct), 2),
        "unexplained_mag_energy_pct": round(min(100.0, unexp_mag_pct), 2),
        "effective_unexplained_pct": round(min(100.0, eff_unexp_pct), 2),
        "residual_tonality": round(tonality, 3),
        "ref_dual_layer": ref_dual,
        "ref_dual_reason": ref_dual_reason,
    }


def resolve_cross_track_note_collisions(
    midi_notes_by_track: Dict[str, List[Tuple[float, float, int, int]]],
    rendered_audio_by_track: Optional[Dict[str, np.ndarray]] = None,
    ref_audio_by_track: Optional[Dict[str, np.ndarray]] = None,
    *,
    onset_tol_s: float = 0.050,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Detect <=50 ms cross-track note onset collisions and test competing hypotheses (`H_both`, `H_A`, `H_B`).

    Each entry in `midi_notes_by_track[tk]` is `(start_s, end_s, pitch, velocity)`.
    When rendered & reference stems are provided, projects competing note hypotheses directly
    onto the original reference pair `(ref_A + ref_B)` in `[t0, t1]` to distinguish intentional
    musical doubling (`H_both`) from separation-bleed duplicate notes (`H_A_only` / `H_B_only`).
    """
    tkeys = sorted(midi_notes_by_track.keys())
    pair_reports: Dict[str, Any] = {}
    prune_recommendations: Dict[str, List[Dict[str, Any]]] = {}

    for i in range(len(tkeys)):
        for j in range(i + 1, len(tkeys)):
            ka, kb = tkeys[i], tkeys[j]
            na = midi_notes_by_track[ka]
            nb = midi_notes_by_track[kb]
            if not na or not nb:
                continue
            collisions: List[Tuple[Tuple[float, float, int, int], Tuple[float, float, int, int], str]] = []
            for ev_a in na:
                for ev_b in nb:
                    if abs(ev_a[0] - ev_b[0]) <= onset_tol_s + 1e-9:
                        pdiff = abs(ev_a[2] - ev_b[2])
                        if pdiff == 0:
                            collisions.append((ev_a, ev_b, "exact_unison"))
                            break
                        elif pdiff == 12:
                            collisions.append((ev_a, ev_b, "octave_match"))
                            break
            if not collisions:
                continue

            verdicts = {
                "H_both_keep": 0,
                "H_A_only_prune_B": 0,
                "H_B_only_prune_A": 0,
                "H_ambiguous_keep": 0,
                "unverified_no_audio": 0,
            }
            sample_decisions: List[Dict[str, Any]] = []

            has_audio = (
                rendered_audio_by_track is not None
                and ref_audio_by_track is not None
                and ka in rendered_audio_by_track
                and kb in rendered_audio_by_track
                and ka in ref_audio_by_track
                and kb in ref_audio_by_track
            )

            for ev_a, ev_b, ctype in collisions:
                if not has_audio:
                    verdicts["unverified_no_audio"] += 1
                    continue
                t0 = max(0.0, min(ev_a[0], ev_b[0]) - 0.015)
                t1 = max(ev_a[1], ev_b[1]) + 0.04
                s0 = int(round(t0 * sr))
                s1 = int(round(t1 * sr))
                ra = _ensure_stereo(ref_audio_by_track[ka])
                rb = _ensure_stereo(ref_audio_by_track[kb])
                xa = _ensure_stereo(rendered_audio_by_track[ka])
                xb = _ensure_stereo(rendered_audio_by_track[kb])
                s1 = min(s1, len(ra), len(rb), len(xa), len(xb))
                if s1 - s0 < 256:
                    continue

                # Competing-hypothesis evaluation in BOTH waveform AND phase-invariant magnitude-STFT space,
                # anchored to each note's OWN reference stem evidence (never pruning a real quiet -24 dB unison!).
                ya = ra[s0:s1].mean(axis=1).astype(np.float64)
                yb = rb[s0:s1].mean(axis=1).astype(np.float64)
                y_comb = ya + yb
                ha = xa[s0:s1].mean(axis=1).astype(np.float64)
                hb = xb[s0:s1].mean(axis=1).astype(np.float64)

                def _fit_err(basis: np.ndarray, target: np.ndarray) -> float:
                    if basis.shape[1] == 0:
                        return float(np.sum(target * target))
                    norms = np.linalg.norm(basis, axis=0)
                    keep = norms > 1e-12
                    if not np.any(keep):
                        return float(np.sum(target * target))
                    B = basis[:, keep] / norms[keep]
                    _, rnorm = nnls(B, target)
                    return float(rnorm * rnorm)

                e_tot = float(np.sum(y_comb * y_comb)) + 1e-12
                err_both = _fit_err(np.stack([ha, hb], axis=1), y_comb) / e_tot
                err_a = _fit_err(ha[:, None], y_comb) / e_tot
                err_b = _fit_err(hb[:, None], y_comb) / e_tot
                rel_gain_b = (err_a - err_both) / max(err_a, 1e-12) if err_a > 1e-6 else 0.0
                rel_gain_a = (err_b - err_both) / max(err_b, 1e-12) if err_b > 1e-6 else 0.0

                # Phase-invariant magnitude-STFT representations (robust to free-running VST3 oscillator/LFO phase!)
                nper = min(1024, max(256, len(ya)))
                nover = (nper * 3) // 4
                va = np.abs(stft(ya, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")[2]).ravel()
                vb = np.abs(stft(yb, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")[2]).ravel()
                vcomb = np.abs(stft(y_comb, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")[2]).ravel()
                vha = np.abs(stft(ha, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")[2]).ravel()
                vhb = np.abs(stft(hb, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")[2]).ravel()

                es_tot = float(np.sum(vcomb * vcomb)) + 1e-12
                spec_err_both = _fit_err(np.stack([vha, vhb], axis=1), vcomb) / es_tot
                spec_err_a = _fit_err(vha[:, None], vcomb) / es_tot
                spec_err_b = _fit_err(vhb[:, None], vcomb) / es_tot
                spec_rel_gain_b = (spec_err_a - spec_err_both) / max(spec_err_a, 1e-12) if spec_err_a > 1e-6 else 0.0
                spec_rel_gain_a = (spec_err_b - spec_err_both) / max(spec_err_b, 1e-12) if spec_err_b > 1e-6 else 0.0

                # Own-stem evidence relative to each track's OWN rendered note (not relative to the louder partner!)
                rms_ya = math.sqrt(float(np.mean(ya * ya)))
                rms_yb = math.sqrt(float(np.mean(yb * yb)))
                rms_ha = math.sqrt(float(np.mean(ha * ha)))
                rms_hb = math.sqrt(float(np.mean(hb * hb)))
                own_lvl_a_db = 20.0 * math.log10((rms_ya + 1e-9) / (rms_ha + 1e-9))
                own_lvl_b_db = 20.0 * math.log10((rms_yb + 1e-9) / (rms_hb + 1e-9))
                ratio_ab_db = 20.0 * math.log10((rms_ya + 1e-9) / (rms_yb + 1e-9))

                eya = float(np.sum(ya * ya)) + 1e-12
                eyb = float(np.sum(yb * yb)) + 1e-12
                eva = float(np.sum(va * va)) + 1e-12
                evb = float(np.sum(vb * vb)) + 1e-12

                own_wav_err_a = _fit_err(ha[:, None], ya) / eya if rms_ya >= 1e-5 else 1.0
                own_wav_err_b = _fit_err(hb[:, None], yb) / eyb if rms_yb >= 1e-5 else 1.0
                own_spec_err_a = _fit_err(vha[:, None], va) / eva if rms_ya >= 1e-5 else 1.0
                own_spec_err_b = _fit_err(vhb[:, None], vb) / evb if rms_yb >= 1e-5 else 1.0

                bleed_wav_b = _fit_err(ya[:, None], yb) / eyb if (rms_ya >= 1e-5 and rms_yb >= 1e-5) else 1.0
                bleed_spec_b = _fit_err(va[:, None], vb) / evb if (rms_ya >= 1e-5 and rms_yb >= 1e-5) else 1.0
                bleed_wav_a = _fit_err(yb[:, None], ya) / eya if (rms_ya >= 1e-5 and rms_yb >= 1e-5) else 1.0
                bleed_spec_a = _fit_err(vb[:, None], va) / eva if (rms_ya >= 1e-5 and rms_yb >= 1e-5) else 1.0

                # 1. Absent in own reference stem (silent or >=24 dB below its own render)
                absent_a = (rms_ya < 1e-5) or (rms_ha >= 1e-5 and own_lvl_a_db <= -24.0)
                absent_b = (rms_yb < 1e-5) or (rms_hb >= 1e-5 and own_lvl_b_db <= -24.0)

                # 2. Pure cross-track separation bleed (partner >=9 dB louder, own ref explained much better
                #    as scaled partner bleed than by own render, AND keeping it fails to reduce combined residual)
                bleed_b = (
                    (not absent_b)
                    and (ratio_ab_db >= 9.0)
                    and (bleed_spec_b + 0.12 < own_spec_err_b)
                    and (bleed_wav_b + 0.12 < own_wav_err_b)
                    and (rel_gain_b < 0.15)
                    and (spec_rel_gain_b < 0.15)
                )
                bleed_a = (
                    (not absent_a)
                    and (ratio_ab_db <= -9.0)
                    and (bleed_spec_a + 0.12 < own_spec_err_a)
                    and (bleed_wav_a + 0.12 < own_wav_err_a)
                    and (rel_gain_a < 0.15)
                    and (spec_rel_gain_a < 0.15)
                )

                # 3. Positive independent evidence in own reference stem (works down to -24 dB & free-running phase!)
                present_a = (
                    (not absent_a)
                    and (not bleed_a)
                    and (own_lvl_a_db > -18.0)
                    and (min(own_spec_err_a, own_wav_err_a) <= 0.45 or max(rel_gain_a, spec_rel_gain_a) >= 0.35)
                )
                present_b = (
                    (not absent_b)
                    and (not bleed_b)
                    and (own_lvl_b_db > -18.0)
                    and (min(own_spec_err_b, own_wav_err_b) <= 0.45 or max(rel_gain_b, spec_rel_gain_b) >= 0.35)
                )

                # 4. Identifiability abstention guard: if quiet track is spectrally indistinguishable from partner
                #    bleed AND adds negligible combined-mix explanation, abstain rather than falsely pruning!
                ident_ambig_b = (
                    (not absent_b)
                    and (ratio_ab_db >= 9.0)
                    and (bleed_spec_b <= 0.10)
                    and (own_spec_err_b <= 0.15)
                    and (max(rel_gain_b, spec_rel_gain_b) < 0.10)
                )
                ident_ambig_a = (
                    (not absent_a)
                    and (ratio_ab_db <= -9.0)
                    and (bleed_spec_a <= 0.10)
                    and (own_spec_err_a <= 0.15)
                    and (max(rel_gain_a, spec_rel_gain_a) < 0.10)
                )

                a_prune_cand = absent_a or bleed_a
                b_prune_cand = absent_b or bleed_b
                if b_prune_cand and (not a_prune_cand) and (present_a or err_a <= err_both + 0.05 or spec_err_a <= spec_err_both + 0.05):
                    verdict = "H_A_only_prune_B"
                    prune_recommendations.setdefault(kb, []).append({
                        "start_s": round(ev_b[0], 3),
                        "pitch": ev_b[2],
                        "owner": ka,
                        "collision_type": ctype,
                        "ref_dominance_db": round(ratio_ab_db, 1),
                        "own_level_db": round(own_lvl_b_db, 1),
                        "reason": "absent_in_own_ref" if absent_b else "bleed_from_partner",
                    })
                elif a_prune_cand and (not b_prune_cand) and (present_b or err_b <= err_both + 0.05 or spec_err_b <= spec_err_both + 0.05):
                    verdict = "H_B_only_prune_A"
                    prune_recommendations.setdefault(ka, []).append({
                        "start_s": round(ev_a[0], 3),
                        "pitch": ev_a[2],
                        "owner": kb,
                        "collision_type": ctype,
                        "ref_dominance_db": round(-ratio_ab_db, 1),
                        "own_level_db": round(own_lvl_a_db, 1),
                        "reason": "absent_in_own_ref" if absent_a else "bleed_from_partner",
                    })
                elif present_a and present_b and (not ident_ambig_a) and (not ident_ambig_b):
                    verdict = "H_both_keep"
                else:
                    verdict = "H_ambiguous_keep"
                verdicts[verdict] += 1
                if len(sample_decisions) < 8:
                    sample_decisions.append({
                        "t_s": round(ev_a[0], 3),
                        "pitch_a": ev_a[2],
                        "pitch_b": ev_b[2],
                        "type": ctype,
                        "verdict": verdict,
                        "err_both": round(err_both, 4),
                        "err_a": round(err_a, 4),
                        "err_b": round(err_b, 4),
                        "spec_err_both": round(spec_err_both, 4),
                        "own_lvl_a_db": round(own_lvl_a_db, 1),
                        "own_lvl_b_db": round(own_lvl_b_db, 1),
                        "own_spec_err_a": round(own_spec_err_a, 3),
                        "own_spec_err_b": round(own_spec_err_b, 3),
                        "rel_gain_a": round(rel_gain_a, 3),
                        "rel_gain_b": round(rel_gain_b, 3),
                        "ref_ab_db": round(ratio_ab_db, 1),
                    })

            pair_reports[f"{ka} vs {kb}"] = {
                "total_collisions_le50ms": len(collisions),
                "exact_unison_count": sum(1 for _, _, t in collisions if t == "exact_unison"),
                "octave_match_count": sum(1 for _, _, t in collisions if t == "octave_match"),
                "verdicts": verdicts,
                "sample_decisions": sample_decisions,
            }

    return {
        "onset_tol_ms": round(onset_tol_s * 1000.0, 1),
        "pairs": pair_reports,
        "prune_recommendations": prune_recommendations,
    }


def attribute_stem_faults(
    stem_key: str,
    tile_reports: List[Dict[str, Any]],
    ref_wet: np.ndarray,
    rend_wet: np.ndarray,
    *,
    dry_vst: Optional[np.ndarray] = None,
    ref_dry: Optional[np.ndarray] = None,
    cross_track_prunes: Optional[List[Dict[str, Any]]] = None,
    memory_record: Optional[Dict[str, Any]] = None,
    repeat_render_null_db: Optional[float] = None,
    repeat_render_spec_err: Optional[float] = None,
    patch_velocity_range_db: Optional[float] = None,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Rank all 6 causal fault classes + held-out generalization + Path A/B identifiability for one stem."""
    active_tiles = [t for t in tile_reports if t.get("status") != "SILENT_OK"]
    failing_tiles = [t for t in active_tiles if not bool(t.get("passed_hard", True))]

    # Collect structured gate failures across odd & even tiles (held-out section consistency check!)
    odd_fails, even_fails = 0, 0
    midi_ev, bark_ev, env_ev, pitch_ev, stereo_ev = [], [], [], [], []
    wrong_pitch_vals: List[float] = []
    bark_excess_vals: List[float] = []
    rms_deltas: List[float] = []

    for idx, t in enumerate(active_tiles):
        is_fail = not bool(t.get("passed_hard", True))
        if is_fail:
            if idx % 2 == 0:
                even_fails += 1
            else:
                odd_fails += 1
        tf = t.get("timbre_flatness") or {}
        bk = t.get("modality_21_bark_perceptual") or {}
        rms_deltas.append(float(tf.get("rms_delta_db", 0.0) or 0.0))
        bark_excess_vals.append(float(bk.get("audible_right_excess_pct", 0.0) or 0.0))
        for g in (t.get("gates") or []):
            if (
                str(g.get("status", "PASS")).upper() == "PASS"
                and bool(g.get("passed", True))
                and bool(g.get("pass", True))
            ):
                continue
            gn = str(g.get("gate") or "").lower()
            detail = str(g.get("detail") or g.get("measured") or g.get("value") or "")
            if any(k in gn for k in ("gate14", "minor-2nd", "polyphony", "voicing", "cqt", "wrong_pitch", "phantom", "onset", "timing")):
                midi_ev.append(f"{gn}: {detail}")
            if any(k in gn for k in ("bark", "upper", "hf", "excess", "flatness", "spectral", "mud", "harsh")):
                bark_ev.append(f"{gn}: {detail}")
            if any(k in gn for k in ("envelope", "attack", "decay", "pocket", "transient", "crest", "sustain")):
                env_ev.append(f"{gn}: {detail}")
            if any(k in gn for k in ("tuning", "cents", "pitch")):
                pitch_ev.append(f"{gn}: {detail}")
            if any(k in gn for k in ("stereo", "width", "phase", "mono", "l/r", "corr")):
                stereo_ev.append(f"{gn}: {detail}")
        g12 = t.get("gate_12_voicing") or t.get("cqt_voicing") or {}
        if "wrong_pitch_bins_pct" in g12:
            wrong_pitch_vals.append(float(g12["wrong_pitch_bins_pct"]))

    # Acoustic comparison: Wet vs Ref AND Dry vs Ref-Dry (crucial to separate wrong VST from wrong FX!)
    ref_prof = _spectral_profile(ref_wet, sr=sr)
    rnd_prof = _spectral_profile(rend_wet, sr=sr)
    ref_w, ref_corr = _stereo_stats(ref_wet)
    rnd_w, rnd_corr = _stereo_stats(rend_wet)
    resid_info = _compute_residual_layer_evidence(ref_wet, rend_wet, sr=sr)

    # Tier-1 7-Fiber JTFS + Complete 4-Vector Stokes (S1, S2, S3) non-averaged residual evidence
    jtfs_wet_rep: Dict[str, Any] = {}
    jtfs_dry_rep: Dict[str, Any] = {}
    try:
        import acoustic_fiber_jtfs as _jtfs_fa
        if len(ref_wet) >= int(0.25 * sr) and len(rend_wet) >= int(0.25 * sr):
            jtfs_wet_rep = _jtfs_fa.compute_7fiber_residual(
                ref_wet, rend_wet, sr=sr, use_gpu=False, compute_timing_and_tuning=True,
            )
        if dry_vst is not None and len(dry_vst) >= int(0.25 * sr):
            _d_ref_jt = ref_dry if (ref_dry is not None and len(ref_dry) >= int(0.25 * sr)) else ref_wet
            jtfs_dry_rep = _jtfs_fa.compute_7fiber_residual(
                _d_ref_jt, dry_vst, sr=sr, use_gpu=False, compute_timing_and_tuning=True,
            )
    except Exception:
        jtfs_wet_rep = {}
        jtfs_dry_rep = {}

    dry_cent_oct_err = 0.0
    dry_mod_err = 0.0
    if dry_vst is not None and len(dry_vst) >= 2048:
        dry_ref_sig = ref_dry if (ref_dry is not None and len(ref_dry) >= 2048) else ref_wet
        dp = _spectral_profile(dry_vst, sr=sr)
        drp = _spectral_profile(dry_ref_sig, sr=sr)
        dry_cent_oct_err = abs(math.log2(max(50.0, dp["centroid_hz"]) / max(50.0, drp["centroid_hz"])))
        dry_mod_err = abs(dp["mod_std_db"] - drp["mod_std_db"])

    wet_cent_oct_err = abs(math.log2(max(50.0, rnd_prof["centroid_hz"]) / max(50.0, ref_prof["centroid_hz"])))
    decay_err = abs(rnd_prof["decay_db_s"] - ref_prof["decay_db_s"])
    mod_err = abs(rnd_prof["mod_std_db"] - ref_prof["mod_std_db"])
    width_err = abs(rnd_w - ref_w)
    corr_err = abs(rnd_corr - ref_corr)
    stokes_s1_err = abs(float(jtfs_wet_rep.get("f6_cand_stokes_s1", 0.0)) - float(jtfs_wet_rep.get("f6_ref_stokes_s1", 0.0))) if jtfs_wet_rep.get("valid") else 0.0
    stokes_s3_err = abs(float(jtfs_wet_rep.get("f6_cand_stokes_s3", 0.0)) - float(jtfs_wet_rep.get("f6_ref_stokes_s3", 0.0))) if jtfs_wet_rep.get("valid") else 0.0

    # Score all 6 causal fault classes in [0.0, 1.0] with explicit evidence!
    scores: Dict[str, Dict[str, Any]] = {}

    # 1. MIDI_NOTE_ERROR
    s_midi = 0.0
    ev_m: List[str] = []
    if midi_ev:
        s_midi += min(0.65, 0.25 * len(set(midi_ev)))
        ev_m.extend(sorted(set(midi_ev))[:4])
    if wrong_pitch_vals and float(np.mean(wrong_pitch_vals)) > 28.0:
        wp_m = float(np.mean(wrong_pitch_vals))
        s_midi += min(0.45, (wp_m - 22.0) / 35.0)
        ev_m.append(f"mean wrong_pitch_bins={wp_m:.1f}%")
    if pitch_ev:
        s_midi += 0.20
        ev_m.extend(sorted(set(pitch_ev))[:2])
    if jtfs_wet_rep.get("valid"):
        _ftun = abs(float(jtfs_wet_rep.get("f5_tun_err_ct", 0.0) or 0.0))
        _ftun_r = float(jtfs_wet_rep.get("f5_tun_r", 0.0) or 0.0)
        _fsh = abs(float(jtfs_wet_rep.get("f5_sh55_ms", 0.0) or 0.0))
        if _ftun >= 18.0 and _ftun_r >= 0.45:
            s_midi += min(0.35, (_ftun - 12.0) / 40.0)
            ev_m.append(f"Fiber5b tuning offset={_ftun:.1f}ct (r={_ftun_r:.2f})")
        if _fsh >= 22.0:
            s_midi += min(0.25, (_fsh - 16.0) / 60.0)
            ev_m.append(f"Fiber5a stem timing lag={_fsh:.1f}ms")
    scores["MIDI_NOTE_ERROR"] = {
        "confidence": round(min(1.0, s_midi), 3),
        "evidence": ev_m,
        "recommended_action": "Re-run polyphonic MIDI refinement / competing-note verification against original stem before VST rendering.",
    }

    # 2. CROSS_TRACK_NOTE_COLLISION
    n_prunes = len(cross_track_prunes or [])
    s_coll = min(1.0, 0.25 + 0.04 * n_prunes) if n_prunes > 0 else 0.0
    scores["CROSS_TRACK_NOTE_COLLISION"] = {
        "confidence": round(s_coll, 3),
        "evidence": [f"{n_prunes} proven <=50ms cross-track bleed notes recommended for pruning"] if n_prunes else [],
        "recommended_action": "Apply competing-hypothesis note pruning from `cross_track_collisions` and re-render only affected tracks.",
    }

    # 3. FUSED_OR_MISSING_LAYER
    s_layer = 0.0
    ev_l: List[str] = []
    if resid_info["ref_dual_layer"]:
        s_layer += 0.55
        ev_l.append(f"ref stem flagged dual-layer ({resid_info['ref_dual_reason']})")
    eff_unexp = float(resid_info.get("effective_unexplained_pct", resid_info["unexplained_energy_pct"]))
    if eff_unexp >= 35.0 and resid_info["residual_tonality"] >= 0.45:
        s_layer += min(0.50, (eff_unexp - 25.0) / 80.0 + 0.25 * resid_info["residual_tonality"])
        ev_l.append(
            f"tonal unexplained residual (eff={eff_unexp:.1f}%, mag={resid_info.get('unexplained_mag_energy_pct', eff_unexp):.1f}%, "
            f"wav={resid_info['unexplained_energy_pct']:.1f}%, tonality={resid_info['residual_tonality']:.2f})"
        )
    if memory_record and memory_record.get("identifiability_level") == "LOW":
        s_layer += 0.20
        ev_l.append("instrument_memory identifiability=LOW (overlapping anchor)")
    scores["FUSED_OR_MISSING_LAYER"] = {
        "confidence": round(min(1.0, s_layer), 3),
        "evidence": ev_l,
        "recommended_action": "Feed unexplained residual back to Stage-2 separator / multi-layer patch stack before re-transcribing.",
    }

    # 4. WRONG_VST_PATCH_OR_SYNTH
    s_vst = 0.0
    ev_v: List[str] = []
    if dry_cent_oct_err >= 0.45:
        s_vst += min(0.65, 0.45 * dry_cent_oct_err)
        ev_v.append(f"dry_vst vs ref centroid gap = {dry_cent_oct_err:.2f} oct")
    elif wet_cent_oct_err >= 0.55 and not stereo_ev:
        s_vst += min(0.50, 0.35 * wet_cent_oct_err)
        ev_v.append(f"wet vs ref centroid gap = {wet_cent_oct_err:.2f} oct")
    if bark_ev and dry_cent_oct_err >= 0.35:
        s_vst += 0.25
        ev_v.append("Bark excess tracks dry VST spectral mismatch")
    _jt_v_src = jtfs_dry_rep if jtfs_dry_rep.get("valid") else jtfs_wet_rep
    if _jt_v_src.get("valid"):
        _f1_gap = max(0.0, 1.0 - float(_jt_v_src.get("f1_s1_cos", 1.0)))
        _f3_gap = max(0.0, 1.0 - float(_jt_v_src.get("f3_s2_freq_cos", 1.0)))
        if _f1_gap >= 0.28 or _f3_gap >= 0.28:
            s_vst += min(0.35, 0.55 * max(_f1_gap, _f3_gap))
            ev_v.append(f"7-Fiber dry formant/quefrency mismatch (1-F1={_f1_gap:.2f}, 1-F3={_f3_gap:.2f})")
    scores["WRONG_VST_PATCH_OR_SYNTH"] = {
        "confidence": round(min(1.0, s_vst), 3),
        "evidence": ev_v,
        "recommended_action": "Re-query 7-Fiber JTFS + Step 3 Patch Index / `inverse_synth_surge.py` for closer dry harmonic match.",
    }

    # 5. ARTICULATION_ENVELOPE_MISMATCH
    s_art = 0.0
    ev_a: List[str] = []
    if env_ev:
        s_art += min(0.55, 0.25 * len(set(env_ev)))
        ev_a.extend(sorted(set(env_ev))[:3])
    if mod_err >= 2.5 or dry_mod_err >= 2.5:
        s_art += min(0.45, 0.10 * max(mod_err, dry_mod_err))
        ev_a.append(f"25ms envelope modulation delta={mod_err:.1f} dB (dry={dry_mod_err:.1f} dB)")
    if decay_err >= 12.0:
        s_art += min(0.35, (decay_err - 8.0) / 40.0)
        ev_a.append(f"release/decay slope delta={decay_err:.1f} dB/s")
    _jt_a_src = jtfs_dry_rep if jtfs_dry_rep.get("valid") else jtfs_wet_rep
    if _jt_a_src.get("valid"):
        _atk_lag = float(_jt_a_src.get("f5_causal_atk_lag_ms", 0.0) or 0.0)
        _atk_gain = float(_jt_a_src.get("f5_causal_atk_gain", 0.0) or 0.0)
        _atk_r = float(_jt_a_src.get("f2_atk_sharp_ratio", 1.0) or 1.0)
        _ft_del = abs(float(_jt_a_src.get("f2_fast_tilt_delta_db", 0.0) or 0.0))
        _f4_gap = max(0.0, 1.0 - float(_jt_a_src.get("f4_s2_joint_cos", 1.0)))
        if _atk_lag >= 55.0 and _atk_gain >= 0.08:
            s_art += min(0.45, (_atk_lag - 35.0) / 140.0)
            ev_a.append(f"Fiber5a causal slow-attack lag={_atk_lag:+.1f}ms (gain={_atk_gain:.2f})")
        if (_atk_r <= 0.50 or _atk_r >= 2.0) and _ft_del >= 4.0:
            s_art += min(0.35, _ft_del / 16.0)
            ev_a.append(f"Fiber2 causal attack-slope mismatch (sharpRatio={_atk_r:.2f}, dFastTilt={_ft_del:.1f}dB)")
        if _f4_gap >= 0.25:
            s_art += min(0.25, 0.50 * _f4_gap)
            ev_a.append(f"Fiber4 2D joint spin vibrato/sweep mismatch (1-F4={_f4_gap:.2f})")
    scores["ARTICULATION_ENVELOPE_MISMATCH"] = {
        "confidence": round(min(1.0, s_art), 3),
        "evidence": ev_a,
        "recommended_action": "Re-solve VST amp/filter ADSR (`a_amp_eg_attack`, `decay`, `release`) and MIDI note durations/velocities.",
    }

    # 6. FX_SPACE_OR_SHARED_BUS_MISMATCH
    s_fx = 0.0
    ev_f: List[str] = []
    if stereo_ev or width_err >= 0.18 or corr_err >= 0.20 or stokes_s1_err >= 0.15 or stokes_s3_err >= 0.18:
        s_fx += min(0.60, 0.20 * len(set(stereo_ev)) + 0.8 * width_err + 0.6 * corr_err + 0.7 * stokes_s1_err + 0.9 * stokes_s3_err)
        ev_f.append(
            f"stereo/Stokes mismatch: width_err={width_err:.2f}, lr_corr_err={corr_err:.2f}, "
            f"dS1={stokes_s1_err:.2f}, dS3_quad={stokes_s3_err:.2f}"
        )
    if bark_ev and dry_cent_oct_err < 0.35:
        s_fx += min(0.45, 0.20 * len(set(bark_ev)))
        ev_f.append("Bark/tonal error appears post-dry -> FX/EQ/reverb chain mismatch")
    if decay_err >= 10.0 and dry_mod_err < 2.0:
        s_fx += 0.30
        ev_f.append("tail decay diverges after dry stage -> reverb/delay send or release FX mismatch")
    scores["FX_SPACE_OR_SHARED_BUS_MISMATCH"] = {
        "confidence": round(min(1.0, s_fx), 3),
        "evidence": ev_f,
        "recommended_action": "Re-run `fx_chain_inverter.py` + `ddsp_joint_optimizer.py` with held-out tile validation & shared plate send check.",
    }

    ranked = sorted(
        [{"fault_class": k, **v} for k, v in scores.items()],
        key=lambda r: -float(r["confidence"]),
    )
    top = ranked[0]
    verdict = top["fault_class"] if float(top["confidence"]) >= 0.35 else "EVIDENCE_INSUFFICIENT"

    # Explicit Identifiability & Uncertainty Report (Path A forensic vs Path B functional)
    ambiguities: List[str] = []
    if decay_err >= 10.0:
        ambiguities.append("long synth release vs room/plate reverb decay ambiguity (blind deconvolution)")
    if width_err >= 0.15:
        ambiguities.append("stereo chorus/widener vs layered detuned oscillators ambiguity")
    if repeat_render_null_db is not None and repeat_render_null_db > -15.0:
        ambiguities.append(
            f"non-deterministic VST3 oscillator/LFO phase variance (repeat_null={repeat_render_null_db:+.1f} dB"
            + (f", spec_err={repeat_render_spec_err:.3f}" if repeat_render_spec_err is not None else "")
            + ") — rely on phase-invariant spectral/envelope residuals rather than raw waveform null"
        )
    if patch_velocity_range_db is not None and patch_velocity_range_db < 1.5:
        ambiguities.append(
            f"historical MIDI velocity unidentifiable on this patch (velocity dynamic range={patch_velocity_range_db:.2f} dB < 1.5 dB)"
        )
    if memory_record and memory_record.get("competing_slots"):
        ambiguities.append(f"competing spectral/timbre slots: {[c['slot'] for c in memory_record['competing_slots'][:3]]}")

    passing_ratio = 1.0 - (len(failing_tiles) / max(1, len(active_tiles)))
    eff_unexp_grade = float(resid_info.get("effective_unexplained_pct", resid_info["unexplained_energy_pct"]))
    path_b_grade = "HIGH" if passing_ratio >= 0.90 and eff_unexp_grade < 25.0 else (
        "MEDIUM" if passing_ratio >= 0.65 else "LOW"
    )
    path_a_grade = "MEDIUM" if (memory_record and memory_record.get("identifiability_level") == "HIGH" and not ambiguities) else "UNRESOLVED_HISTORICAL_VST"

    return {
        "stem": stem_key,
        "active_tiles": len(active_tiles),
        "failing_tiles": len(failing_tiles),
        "heldout_split_fails": {"even_tiles": even_fails, "odd_tiles": odd_fails, "generalizes_across_song": bool(even_fails > 0 and odd_fails > 0)},
        "primary_fault": verdict,
        "primary_confidence": top["confidence"],
        "ranked_causes": ranked,
        "acoustic_delta": {
            "ref_profile": ref_prof,
            "rend_profile": rnd_prof,
            "ref_stereo": {
                "width": round(ref_w, 3),
                "lr_corr": round(ref_corr, 3),
                "stokes_s1": float(jtfs_wet_rep.get("f6_ref_stokes_s1", 0.0)) if jtfs_wet_rep.get("valid") else 0.0,
                "stokes_s3": float(jtfs_wet_rep.get("f6_ref_stokes_s3", 0.0)) if jtfs_wet_rep.get("valid") else 0.0,
            },
            "rend_stereo": {
                "width": round(rnd_w, 3),
                "lr_corr": round(rnd_corr, 3),
                "stokes_s1": float(jtfs_wet_rep.get("f6_cand_stokes_s1", 0.0)) if jtfs_wet_rep.get("valid") else 0.0,
                "stokes_s3": float(jtfs_wet_rep.get("f6_cand_stokes_s3", 0.0)) if jtfs_wet_rep.get("valid") else 0.0,
            },
            "dry_centroid_oct_err": round(dry_cent_oct_err, 3),
            "residual_layer": resid_info,
            "jtfs_7fiber_wet": jtfs_wet_rep,
            "jtfs_7fiber_dry": jtfs_dry_rep,
        },
        "identifiability": {
            "path_a_forensic": path_a_grade,
            "path_b_functional": path_b_grade,
            "passing_tile_ratio": round(passing_ratio, 3),
            "remaining_ambiguities": ambiguities,
        },
    }


def classify_dry_pre_escalation_fault(
    dry_vst: np.ndarray,
    ref_audio: np.ndarray,
    *,
    sr: int = RATE,
    dry_fastgate_rep: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fast (< 0.25 s) 7-Fiber pre-escalation fault gate separating MIDI/Timing/Tuning vs. Dry Patch vs. FX.

    Prevents `AutoEscalate` from wasting VST patch bounces when the incumbent dry audio already matches
    the reference's formant/attack physics and the sole failure is MIDI notes, tuning offset, or FX space!
    """
    import acoustic_fiber_jtfs as _jtfs_pre
    rep = _jtfs_pre.compute_7fiber_residual(
        ref_audio, dry_vst, sr=sr, use_gpu=False, compute_timing_and_tuning=True,
    )
    fg = dry_fastgate_rep if isinstance(dry_fastgate_rep, dict) else {}
    h1_miss = int(fg.get("h1_missing_tones", 0) or 0)
    h1_wrong = int(fg.get("h1_wrong_tones", 0) or 0)
    h1_m2x = int(fg.get("h1_m2x", 0) or 0)
    d2_b17 = float(fg.get("d2_worst_b17_23_db", 0.0) or 0.0)
    tun_ct = abs(float(rep.get("f5_tun_err_ct", 0.0) or 0.0))
    tun_r = float(rep.get("f5_tun_r", 0.0) or 0.0)
    atk_lag = float(rep.get("f5_causal_atk_lag_ms", 0.0) or 0.0)
    atk_gain = float(rep.get("f5_causal_atk_gain", 0.0) or 0.0)
    f1_cos = float(rep.get("f1_s1_cos", 1.0) or 1.0)
    f3_cos = float(rep.get("f3_s2_freq_cos", 1.0) or 1.0)
    atk_ratio = float(rep.get("f2_atk_sharp_ratio", 1.0) or 1.0)
    ft_delta = float(rep.get("f2_fast_tilt_delta_db", 0.0) or 0.0)
    is_slow_swell = bool(
        (atk_lag >= 55.0 and atk_gain >= 0.08)
        or (atk_ratio <= 0.58 and ft_delta <= -3.0)
        or (ft_delta <= -5.0)
    )
    # Inharmonic mallet/bell/organ patches can look smooth in coarse Mel/JTFS (`F1/F3`) while
    # injecting massive wrong pitch-class chroma tones (`h1_wrong >= 12` or `h1_wrong >= 8 & m2x >= 2`).
    # Never let PreGate veto patch escalation on heavy wrong-tone patches!
    heavy_wrong_tones = bool(h1_wrong >= 12 or (h1_wrong >= 8 and h1_m2x >= 2))

    # Check if dry timbre & attack physics are ALREADY healthy
    dry_physics_clean = bool(
        rep.get("valid", False)
        and f1_cos >= 0.80
        and f3_cos >= 0.78
        and (0.58 <= atk_ratio <= 2.2)
        and (not is_slow_swell)
        and d2_b17 <= 20.0
    )
    if (tun_ct >= 20.0 and tun_r >= 0.45) and dry_physics_clean:
        fault = "TUNING_OFFSET_ONLY"
        allow_patch_escalate = False
    elif heavy_wrong_tones:
        fault = "WRONG_TONE_PATCH_OR_MIDI_CHECK"
        allow_patch_escalate = True
    elif (h1_miss > 0 or h1_wrong > 0) and dry_physics_clean:
        fault = "MIDI_NOTE_ERROR"
        allow_patch_escalate = False
    elif is_slow_swell:
        fault = "ARTICULATION_SLOW_ATTACK"
        allow_patch_escalate = True
    elif f1_cos < 0.72 or f3_cos < 0.70 or d2_b17 > 20.5:
        fault = "WRONG_VST_PATCH_OR_SYNTH"
        allow_patch_escalate = True
    elif dry_physics_clean:
        fault = "FX_SPACE_OR_MIX_ONLY"
        allow_patch_escalate = False
    else:
        fault = "MIXED_NEEDS_CHECK"
        allow_patch_escalate = True

    return {
        "fault": fault,
        "allow_patch_escalate": bool(allow_patch_escalate),
        "dry_physics_clean": bool(dry_physics_clean),
        "dominant_broken_fiber": rep.get("dominant_broken_fiber", "none"),
        "f1_s1_cos": round(f1_cos, 4),
        "f3_s2_freq_cos": round(f3_cos, 4),
        "f2_atk_sharp_ratio": round(atk_ratio, 3),
        "f5_causal_atk_lag_ms": round(atk_lag, 1),
        "f5_tun_err_ct": round(tun_ct, 1),
    }


def measure_repeat_render_variance(
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Compare two identical-input consecutive VST3 renders for non-deterministic oscillator/LFO phase variance.

    Returns both raw waveform relative null (dB) and phase-invariant magnitude-STFT relative spectral error,
    so free-running oscillator/LFO patches (which give high waveform null despite tiny spectral error) are
    automatically distinguished from real MIDI/patch/FX faults.
    """
    a = _ensure_stereo(wav_a).mean(axis=1).astype(np.float64)
    b = _ensure_stereo(wav_b).mean(axis=1).astype(np.float64)
    n = min(len(a), len(b))
    if n < 512:
        return {"repeat_render_null_db": -120.0, "repeat_render_spec_err": 0.0, "non_deterministic_phase": False}
    a, b = a[:n], b[:n]
    ref_e = float(np.sum(a * a))
    diff_e = float(np.sum((a - b) ** 2))
    null_db = 10.0 * math.log10(max(diff_e, 1e-24) / max(ref_e, 1e-24))

    n_fft = min(2048, max(256, n))
    hop = max(64, n_fft // 4)
    win = np.hanning(n_fft).astype(np.float64)
    n_fr = max(1, 1 + (n - n_fft) // hop)
    spec_num = 0.0
    spec_den = 0.0
    for fi in range(n_fr):
        s = fi * hop
        ma = np.abs(np.fft.rfft(a[s : s + n_fft] * win))
        mb = np.abs(np.fft.rfft(b[s : s + n_fft] * win))
        spec_num += float(np.sum((ma - mb) ** 2))
        spec_den += float(np.sum(ma * ma))
    spec_err = math.sqrt(spec_num / max(spec_den, 1e-24))
    return {
        "repeat_render_null_db": round(float(null_db), 2),
        "repeat_render_spec_err": round(float(spec_err), 4),
        "non_deterministic_phase": bool(null_db > -15.0),
    }


def measure_velocity_dynamic_range_db(
    wav_low_vel: np.ndarray,
    wav_high_vel: np.ndarray,
) -> float:
    """Measure active RMS dynamic range (dB) between low-velocity (e.g. 48) and high-velocity (e.g. 120) renders."""
    lo = _ensure_stereo(wav_low_vel).mean(axis=1).astype(np.float64)
    hi = _ensure_stereo(wav_high_vel).mean(axis=1).astype(np.float64)
    rms_lo = float(np.sqrt(np.mean(lo * lo)) + 1e-12)
    rms_hi = float(np.sqrt(np.mean(hi * hi)) + 1e-12)
    return round(abs(20.0 * math.log10(rms_hi / rms_lo)), 2)


def run_song_fault_attribution(
    *,
    out_dir: Path,
    stems_rendered: Dict[str, np.ndarray],
    stems_ref: Dict[str, np.ndarray],
    stage_snapshots: Dict[str, Dict[str, Any]],
    batch_tile_reports: Dict[str, List[Dict[str, Any]]],
    midi_notes_by_track: Optional[Dict[str, List[Tuple[float, float, int, int]]]] = None,
    instrument_memory_path: Optional[Path] = None,
    repeat_render_by_stem: Optional[Dict[str, Dict[str, Any]]] = None,
    velocity_range_by_stem: Optional[Dict[str, float]] = None,
    recipe: Optional[Dict[str, Any]] = None,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Run full cross-track collision verification + per-stem 6-class fault attribution & save JSON."""
    mem_by_slot: Dict[str, Dict[str, Any]] = {}
    if instrument_memory_path and instrument_memory_path.is_file():
        try:
            mem_raw = json.loads(instrument_memory_path.read_text(encoding="utf-8"))
            mem_by_slot = mem_raw.get("instruments", {})
        except Exception:
            pass

    # Merge any cached repeat-render / velocity-identifiability probes from recipe or sidecar JSON
    rr_map: Dict[str, Dict[str, Any]] = dict(repeat_render_by_stem or {})
    vel_map: Dict[str, float] = dict(velocity_range_by_stem or {})
    probe_sidecar = out_dir / "vst_identifiability_probes.json"
    if probe_sidecar.is_file():
        try:
            p_raw = json.loads(probe_sidecar.read_text(encoding="utf-8"))
            for sk_p, rec_p in (p_raw.get("stems") or p_raw).items():
                if not isinstance(rec_p, dict):
                    continue
                if sk_p not in rr_map and "repeat_render_null_db" in rec_p:
                    rr_map[sk_p] = rec_p
                if sk_p not in vel_map and rec_p.get("patch_velocity_range_db") is not None:
                    vel_map[sk_p] = float(rec_p["patch_velocity_range_db"])
        except Exception:
            pass
    if isinstance(recipe, dict):
        for tr in (recipe.get("tracks") or []):
            sk_r = tr.get("key")
            if not sk_r:
                continue
            if sk_r not in rr_map and tr.get("repeat_render_null_db") is not None:
                rr_map[sk_r] = {
                    "repeat_render_null_db": float(tr["repeat_render_null_db"]),
                    "repeat_render_spec_err": float(tr["repeat_render_spec_err"]) if tr.get("repeat_render_spec_err") is not None else None,
                }
            if sk_r not in vel_map and tr.get("patch_velocity_range_db") is not None:
                vel_map[sk_r] = float(tr["patch_velocity_range_db"])

    collisions = {"onset_tol_ms": 50.0, "pairs": {}, "prune_recommendations": {}}
    if midi_notes_by_track and len(midi_notes_by_track) >= 2:
        collisions = resolve_cross_track_note_collisions(
            midi_notes_by_track,
            rendered_audio_by_track=stems_rendered,
            ref_audio_by_track=stems_ref,
            onset_tol_s=0.050,
            sr=sr,
        )

    per_stem: Dict[str, Any] = {}
    for sk, tiles in batch_tile_reports.items():
        if sk not in stems_rendered or sk not in stems_ref:
            continue
        snaps = stage_snapshots.get(sk) or {}
        dry_v = snaps.get("01_dry_vst")
        dry_v_rep = snaps.get("01_dry_vst_repeat")
        rr_info = dict(rr_map.get(sk) or {})
        if not rr_info and dry_v is not None and dry_v_rep is not None:
            rr_info = measure_repeat_render_variance(dry_v, dry_v_rep, sr=sr)
        mem_rec = mem_by_slot.get(sk)
        per_stem[sk] = attribute_stem_faults(
            sk,
            tiles,
            stems_ref[sk],
            stems_rendered[sk],
            dry_vst=dry_v,
            cross_track_prunes=collisions["prune_recommendations"].get(sk),
            memory_record=mem_rec,
            repeat_render_null_db=rr_info.get("repeat_render_null_db"),
            repeat_render_spec_err=rr_info.get("repeat_render_spec_err"),
            patch_velocity_range_db=vel_map.get(sk),
            sr=sr,
        )
        if rr_info:
            per_stem[sk]["acoustic_delta"]["repeat_render"] = rr_info
        if sk in vel_map:
            per_stem[sk]["acoustic_delta"]["patch_velocity_range_db"] = vel_map[sk]

    report = {
        "n_stems_audited": len(per_stem),
        "cross_track_collisions": collisions,
        "stems": per_stem,
    }
    rep_path = out_dir / "fault_attribution_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _read_midi_notes_mido(midi_path: Path) -> List[Tuple[float, float, int, int]]:
    """Parse `(start_s, end_s, pitch, velocity)` from a `.mid` file using `mido` (works in both venvs)."""
    import mido

    mf = mido.MidiFile(str(midi_path))
    tpb = max(1, int(mf.ticks_per_beat))
    tempo = 500000
    merged = mido.merge_tracks(mf.tracks)
    cur_s = 0.0
    active: Dict[Tuple[int, int], Tuple[float, int]] = {}
    notes: List[Tuple[float, float, int, int]] = []
    for msg in merged:
        if msg.time:
            cur_s += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = int(msg.tempo)
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (int(getattr(msg, "channel", 0)), int(msg.note))
            if key in active:
                st0, vel0 = active.pop(key)
                if cur_s > st0 + 0.01:
                    notes.append((st0, cur_s, int(msg.note), vel0))
            active[key] = (cur_s, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (int(getattr(msg, "channel", 0)), int(msg.note))
            if key in active:
                st0, vel0 = active.pop(key)
                notes.append((st0, max(st0 + 0.03, cur_s), int(msg.note), vel0))
    for (_, pitch), (st0, vel0) in active.items():
        notes.append((st0, st0 + 0.25, pitch, vel0))
    notes.sort(key=lambda x: (x[0], x[2]))
    return notes


def _audit_handoff_cli(handoff_dir: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Standalone read-only audit of a handoff's manifest-selected MIDI tracks for <=50 ms cross-track collisions."""
    if str(SMP_ROOT) not in sys.path:
        sys.path.insert(0, str(SMP_ROOT))
    from track_selection import ardour_midis

    midi_dir = handoff_dir / "midi" / "tracks"
    selected = ardour_midis(midi_dir) if midi_dir.is_dir() else []

    notes_map: Dict[str, List[Tuple[float, float, int, int]]] = {}
    for mp in selected:
        if "drum" in mp.stem.lower() or "vocal" in mp.stem.lower():
            continue
        try:
            evs = _read_midi_notes_mido(mp)
            if evs:
                notes_map[mp.stem] = evs
        except Exception:
            continue

    coll = resolve_cross_track_note_collisions(notes_map)
    print(f"[FaultAttribution CLI] Manifest-selected melodic MIDIs={len(notes_map)} in {handoff_dir.name}")
    for pair_k, pdata in coll["pairs"].items():
        print(
            f"  {pair_k:46s} | <=50ms={pdata['total_collisions_le50ms']:3d} "
            f"(unison={pdata['exact_unison_count']:3d}, oct={pdata['octave_match_count']:3d})"
        )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cross_track_collision_audit.json").write_text(json.dumps(coll, indent=2), encoding="utf-8")
    return coll


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Track 4 Automated 6-Class Fault Attribution & Collision Verifier")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit-handoff", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        # Synthetic deterministic proof: (A) wrong stereo width -> FX_SPACE, (B) duplicate bleed note -> H_A_only_prune_B
        t = np.arange(4 * RATE, dtype=np.float32) / RATE
        sig_a = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.18 * np.sin(2 * np.pi * 440 * t + 0.9)], axis=1)
        sig_a_mono = np.stack([sig_a.mean(axis=1), sig_a.mean(axis=1)], axis=1)
        fa = attribute_stem_faults(
            "test_pad",
            [{"status": "ACTIVE", "passed_hard": False, "gates": [{"gate": "Stereo Width", "pass": False, "detail": "mono"}], "timbre_flatness": {}, "modality_21_bark_perceptual": {}}],
            sig_a,
            sig_a_mono,
            dry_vst=sig_a_mono,
        )
        assert fa["primary_fault"] == "FX_SPACE_OR_SHARED_BUS_MISMATCH", f"Unexpected fault: {fa['primary_fault']}"
        coll = resolve_cross_track_note_collisions(
            {"pluck": [(1.0, 1.3, 69, 100)], "brass": [(1.01, 1.3, 69, 90)]},
            rendered_audio_by_track={"pluck": sig_a, "brass": sig_a * 0.5},
            ref_audio_by_track={"pluck": sig_a, "brass": np.zeros_like(sig_a)},
        )
        assert coll["pairs"]["brass vs pluck"]["verdicts"]["H_B_only_prune_A"] == 1
        print(f"[FaultAttribution Self-Test PASS] primary={fa['primary_fault']} ({fa['primary_confidence']}) | collision_prune_ok=True")
    elif args.audit_handoff is not None:
        _audit_handoff_cli(args.audit_handoff, args.out_dir)
    else:
        ap.print_help()
