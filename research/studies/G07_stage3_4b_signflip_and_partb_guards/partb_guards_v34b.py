#!/usr/bin/env python3
"""`Stage 3.4B` Physical-Consistency Drive Guard & Deterministic Acoustic Crest/PSR/PLR Bus-Comp Sidecar.

Strictly zero-training, read-only additive module layered atop byte-frozen `Stage 3.4A`
(`studies/G07_stage3_4a_b4_step3_compat/b4_step3_bridge.py`, SHA-256 `4bcc0e5f...`) per
Director Entry 133 (`D-E133-1..D-E133-4`, `D-S34B-P3`):
- Fixes the `Stage 3.4A` `b4_step3_bridge.py:L327` bare `OR` physical bug where `delta_mid_db >= 1.50`
  fired false overdrive even when `delta_tilt_odd_db` collapsed to `-7.9..-21.4 dB` under `B4` pitch /
  octave / transpose errors on bright dry VST3 stems (`56.25%` VST3 null FP!).
- Cleans the cosmetic `L214` docstring mismatch (exact window half-bandwidth `max(0.03 * fc, 1.5 * df)`).
- Adds explicit `abstain_pitch_mismatch` reporting (zero hidden drops!) using note-synchronous
  fundamental energy alignment (`h1_rel_db`) + physical odd-harmonic non-collapse (`d_odd >= -0.5 dB`
  for mid-only triggers; `d_odd < -2.5 dB` or `< 50%` notes within `|h1_rel_q - h1_rel_r| <= 7.5 dB`
  triggers explicit pitch-mismatch abstention).
- Uses per-channel active RMS normalization (`r_ch >= 0.15 * r_loc`, `-16.5 dB` quiet-channel bleed
  rejection) for exact `c^0`, `L<->R` swap, and stereo pan invariance across normal stereo pans
  (`|pan| <= 0.78`; hard pans `|pan| > 0.78` cleanly drop the muted/bleed channel).
- Implements a zero-training, exact `c^0` scale-invariant and `L<->R` swap-invariant deterministic
  acoustic Crest / PSR / PLR / Active-RMS-Envelope bus-compression sidecar supporting:
    1. Standalone reference-free acoustic mode (`plr_minus_psr`, `p98_p50`, `p99_p85`, `active_rms_skew`),
    2. Reference-free acoustic + calibrated neural `bus_comp_prob` fusion mode, and
    3. Counterfactual matched-note dry-delta mode (`dry_ref_wav` provided: `d_plr_minus_psr >= 0.90 dB`
       or `d_p98_p50 >= 1.50 dB`, calibrated strictly on `GeneralUser-GS` training SF2 bank).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S34A_DIR = _STUDIES / "G07_stage3_4a_b4_step3_compat"
if str(_S34A_DIR) not in sys.path:
    sys.path.insert(0, str(_S34A_DIR))

import numpy as np

SR_DEFAULT = 44100


def compute_note_synchronous_harmonic_cues_v34b(
    wav_stereo: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    sr: int = SR_DEFAULT,
    nfft: int = 16384,
) -> Dict[str, Any]:
    """Compute exact `c^0`-invariant, `L<->R`-invariant `16384`-pt note-synchronous harmonic & H1-alignment cues.

    Each note window (`<= 4096` samples clamped inside `[onset_s, offset_s]`) is locally RMS-normalized
    prior to Hanning-windowed zero-padded `16384`-pt rFFT (`df = 2.6917 Hz/bin` at `44.1 kHz`),
    taking peak spectral power inside `max(0.03 * fc, 1.5 * df)` (`0/88` empty bins across `MIDI 21..108`)
    with full-band reference `25..18000 Hz`. Also tracks per-note `h1_rel_db = 10*log10(H1 / E_tot)` so
    the drive guard can explicitly detect pitch/octave/transpose misalignment between query and dry ref!
    """
    x = np.asarray(wav_stereo, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    n_tot = x.shape[0]
    freqs = np.fft.rfftfreq(int(nfft), d=1.0 / float(sr))
    df = float(sr) / float(nfft)
    m_mid = (freqs >= 600.0) & (freqs <= 3500.0)
    m_hf = (freqs >= 3500.0) & (freqs <= 12000.0)
    m_tot = (freqs >= 25.0) & (freqs <= 18000.0)

    def _band_peak(spec: np.ndarray, fc: float) -> float:
        if fc >= 0.48 * float(sr) or fc <= 0.0:
            return 0.0
        half_bw = max(0.03 * fc, 1.5 * df)
        m = (freqs >= (fc - half_bw)) & (freqs <= (fc + half_bw))
        if not np.any(m):
            idx = int(np.argmin(np.abs(freqs - fc)))
            return float(spec[idx])
        return float(np.max(spec[m]))

    tilt_odd: List[float] = []
    tilt_25: List[float] = []
    mid_r: List[float] = []
    hf_r: List[float] = []
    h1_rel: List[float] = []
    note_keys: List[int] = []

    for idx_n, nt in enumerate(notes):
        pm = int(nt.get("pitch_midi", -1))
        if pm < 21 or pm > 108:
            continue
        on_s = float(nt.get("onset_s", 0.0))
        off_s = float(nt.get("offset_s", on_s + 0.12))
        s_on = max(0, int(round(on_s * sr)))
        s_off = min(n_tot, max(s_on + 256, int(round(off_s * sr))))
        avail = s_off - s_on
        if avail < 512:
            continue
        skip = min(int(round(0.025 * sr)), max(0, (avail - 512) // 2))
        i0 = s_on + skip
        win_len = min(4096, s_off - i0)
        if win_len < 512:
            continue
        i1 = i0 + win_len
        sL = x[i0:i1, 0]
        sR = x[i0:i1, 1]
        rL = math.sqrt(float(np.mean(sL * sL)))
        rR = math.sqrt(float(np.mean(sR * sR)))
        r_loc = math.sqrt(0.5 * (rL * rL + rR * rR))
        if r_loc <= 1e-10:
            continue
        win = np.hanning(win_len)
        # Per-channel active RMS normalization (`>= 0.15 * r_loc`, -16.5 dB) ensures exact `c^0`, `L<->R` swap,
        # and constant-power stereo pan invariance (`|pan| <= 0.78`) while rejecting `-28..-30 dB` quiet-channel bleed!
        specs = []
        if rL >= 0.15 * r_loc:
            specs.append(np.abs(np.fft.rfft((sL / rL) * win, n=int(nfft))) ** 2)
        if rR >= 0.15 * r_loc:
            specs.append(np.abs(np.fft.rfft((sR / rR) * win, n=int(nfft))) ** 2)
        if not specs:
            continue
        spec = specs[0] if len(specs) == 1 else 0.5 * (specs[0] + specs[1])
        e_tot = float(np.sum(spec[m_tot]))
        if e_tot <= 1e-12:
            continue
        f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
        eps_rel = 1e-12 * e_tot
        h1 = _band_peak(spec, f0)
        h2 = _band_peak(spec, 2.0 * f0)
        h3 = _band_peak(spec, 3.0 * f0)
        h4 = _band_peak(spec, 4.0 * f0)
        h5 = _band_peak(spec, 5.0 * f0)
        tilt_odd.append(10.0 * math.log10((h3 + h5 + eps_rel) / (h1 + eps_rel)))
        tilt_25.append(10.0 * math.log10((h2 + h3 + h4 + h5 + eps_rel) / (h1 + eps_rel)))
        mid_r.append(10.0 * math.log10((float(np.sum(spec[m_mid])) + eps_rel) / (e_tot + eps_rel)))
        hf_r.append(10.0 * math.log10((float(np.sum(spec[m_hf])) + eps_rel) / (e_tot + eps_rel)))
        h1_rel.append(10.0 * math.log10((h1 + eps_rel) / (e_tot + eps_rel)))
        note_keys.append(idx_n)

    if not tilt_odd:
        return {
            "n_used": 0,
            "tilt_odd_db": 0.0,
            "tilt_25_db": 0.0,
            "mid_db": 0.0,
            "hf_db": 0.0,
            "h1_rel_db": -60.0,
            "per_note_h1_rel_db": {},
        }
    return {
        "n_used": len(tilt_odd),
        "tilt_odd_db": float(np.median(tilt_odd)),
        "tilt_25_db": float(np.median(tilt_25)),
        "mid_db": float(np.median(mid_r)),
        "hf_db": float(np.median(hf_r)),
        "h1_rel_db": float(np.median(h1_rel)),
        "per_note_h1_rel_db": {int(k): float(v) for k, v in zip(note_keys, h1_rel)},
    }


def evaluate_drive_matched_note_delta_v34b(
    query_wav: np.ndarray,
    dry_ref_wav: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = SR_DEFAULT,
    min_delta_odd_db: float = 1.50,
    min_delta_mid_db: float = 1.50,
    min_delta_odd_for_mid_db: float = -0.50,
    max_neg_delta_odd_abstain_db: float = -2.50,
    max_h1_rel_mismatch_db: float = 7.50,
    min_aligned_note_frac: float = 0.50,
) -> Dict[str, Any]:
    """Physically-consistent matched-note counterfactual drive guard (`D-S34B-P3`, fixes `Stage 3.4A` `L327` bug).

    Physical invariants:
    1. Exact `c^0` scale invariance and `L<->R` swap invariance.
    2. Explicit pitch-alignment consistency check between `query_wav` and `dry_ref_wav`:
       - Measures per-note `|h1_rel_q - h1_rel_r|` across common valid notes (`aligned_note_frac` =
         fraction within `max_h1_rel_mismatch_db`) AND severe odd-harmonic collapse (`d_odd < -2.5 dB`).
       - Notice: soft/hard clipping overdrive generates odd harmonics (`d_odd > 0`) and mid energy;
         it NEVER collapses `H3+H5 / H1` by `-7..-21 dB`! A severe negative `d_odd` or low `aligned_note_frac`
         (when `d_odd < min_delta_odd_db`) signals pitch/octave/transpose mismatch in `dry_ref_wav`, so
         the guard explicitly returns `abstain_pitch_mismatch = True, overdrive_detected = False`!
    3. Physical odd-harmonic consistency gate on `d_mid`-only triggers:
       `detected = (d_odd >= min_delta_odd_db) OR (d_mid >= min_delta_mid_db AND d_odd >= min_delta_odd_for_mid_db)`.
    """
    cq = compute_note_synchronous_harmonic_cues_v34b(query_wav, notes, sr=sr)
    cr = compute_note_synchronous_harmonic_cues_v34b(dry_ref_wav, notes, sr=sr)
    if cq["n_used"] == 0 or cr["n_used"] == 0:
        return {
            "status": "abstain_insufficient_notes",
            "overdrive_detected": False,
            "abstain_pitch_mismatch": True,
            "delta_tilt_odd_db": 0.0,
            "delta_tilt_25_db": 0.0,
            "delta_mid_db": 0.0,
            "delta_hf_db": 0.0,
            "median_abs_h1_rel_diff_db": None,
            "aligned_note_frac": 0.0,
            "n_notes_used": 0,
            "reason": "insufficient_notes",
        }

    d_odd = float(cq["tilt_odd_db"] - cr["tilt_odd_db"])
    d_25 = float(cq["tilt_25_db"] - cr["tilt_25_db"])
    d_mid = float(cq["mid_db"] - cr["mid_db"])
    d_hf = float(cq["hf_db"] - cr["hf_db"])

    common_keys = sorted(set(cq["per_note_h1_rel_db"].keys()) & set(cr["per_note_h1_rel_db"].keys()))
    if common_keys:
        # Note: true overdrive slightly reduces H1/E_tot (negative h1_q - h1_r by 1..5 dB) while raising d_odd > +1.5 dB!
        # A pitch/octave mismatch either collapses d_odd (< -2.5 dB) OR makes query lack H1 where dry has H1 (or vice versa)
        # without generating excess odd harmonics.
        h1_diffs = [abs(cq["per_note_h1_rel_db"][k] - cr["per_note_h1_rel_db"][k]) for k in common_keys]
        med_abs_h1_diff = float(np.median(h1_diffs))
        aligned_frac = float(sum(1 for d in h1_diffs if d <= float(max_h1_rel_mismatch_db))) / float(len(common_keys))
    else:
        med_abs_h1_diff = math.nan
        aligned_frac = 0.0

    # Severe negative odd-harmonic collapse is ALWAYS a pitch/register/preset mismatch (never overdrive!)
    severe_odd_collapse = bool(d_odd < float(max_neg_delta_odd_abstain_db))
    # Fundamental H1 alignment check: real overdrive keeps H1 aligned (`GeneralUser-GS` train OD min aligned_frac = 1.00,
    # max median |dH1| = 3.21 dB), whereas octave-down errors (`f0_pr < f0_gt`) erase H1_q and create spurious d_odd >> +1.5 dB!
    low_h1_alignment = bool(aligned_frac < float(min_aligned_note_frac))
    abstain_mismatch = bool(severe_odd_collapse or low_h1_alignment)

    if abstain_mismatch:
        detected = False
        status = "abstain_pitch_mismatch"
        if severe_odd_collapse:
            reason = "abstain_severe_negative_delta_odd_pitch_or_preset_mismatch"
        else:
            reason = "abstain_low_h1_fundamental_alignment_pitch_or_octave_mismatch"
    else:
        odd_trig = bool(d_odd >= float(min_delta_odd_db))
        mid_trig = bool((d_mid >= float(min_delta_mid_db)) and (d_odd >= float(min_delta_odd_for_mid_db)))
        detected = bool(odd_trig or mid_trig)
        status = "overdrive_detected" if detected else "clean_dry"
        if odd_trig and mid_trig:
            reason = "confirmed_excess_odd_harmonics_and_mid_density"
        elif odd_trig:
            reason = "confirmed_excess_odd_harmonics_above_matched_dry"
        elif mid_trig:
            reason = "confirmed_excess_mid_density_with_nonnegative_odd_consistency"
        else:
            reason = "matches_intrinsic_dry_harmonic_profile"

    return {
        "status": status,
        "overdrive_detected": detected,
        "abstain_pitch_mismatch": abstain_mismatch,
        "delta_tilt_odd_db": round(d_odd, 4),
        "delta_tilt_25_db": round(d_25, 4),
        "delta_mid_db": round(d_mid, 4),
        "delta_hf_db": round(d_hf, 4),
        "median_abs_h1_rel_diff_db": round(med_abs_h1_diff, 4) if math.isfinite(med_abs_h1_diff) else None,
        "aligned_note_frac": round(aligned_frac, 4),
        "n_notes_used": int(len(common_keys)),
        "reason": reason,
    }


def compute_acoustic_dynamics_features(
    wav_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
) -> Dict[str, float]:
    """Compute exact `c^0` scale-invariant & `L<->R` swap-invariant deterministic Crest / PSR / PLR / Envelope features.

    Physical invariant under bus compression (`attack ~5-20 ms`, `release ~55-165 ms`, `ratio 3:1..6:1`):
    - Instantaneous peaks (`P99.9` sample magnitude) partially slip past `10 ms` attack while `300 ms` sustained
      short-term max RMS (`max_300ms_rms`) is clamped down toward integrated active RMS (`active_rms`),
      collapsing `plr_minus_psr = PLR - PSR = 20*log10(max_300ms_rms / active_rms)`.
    - Simultaneously, `20 ms` active-frame loudness spread `p98_p50_db`, upper ceiling `p99_p85_db`, and
      `p95_p20_db` compress sharply, while active `dB`-RMS skewness (`active_rms_skew`) shifts more negative
      (flat compressed top ceiling with longer low-level tails).
    - Critically, reverb (`bus_reverb`) leaves `plr_minus_psr` and `p98_p50_db` nearly invariant (`< 0.25 dB` shift).
    """
    x = np.asarray(wav_stereo, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    n = x.shape[0]
    rms_all = math.sqrt(0.5 * (float(np.mean(x[:, 0] ** 2)) + float(np.mean(x[:, 1] ** 2))))
    if n < int(0.05 * sr) or rms_all <= 1e-10:
        return {
            "active_ok": 0.0,
            "plr_db": 0.0,
            "psr_db": 0.0,
            "plr_minus_psr_db": 0.0,
            "p98_p50_db": 0.0,
            "p99_p85_db": 0.0,
            "p95_p20_db": 0.0,
            "active_rms_skew": 0.0,
            "crest_p90_db": 0.0,
        }
    # Normalize strictly by stereo RMS for exact floating-point `c^0` scale invariance (0.0 dB drift)
    xn = x / rms_all
    hop = max(1, int(round(0.010 * sr)))
    win = max(16, int(round(0.020 * sr)))
    n_f = max(1, (n - win) // hop + 1)
    rms_f = np.empty(n_f, dtype=np.float64)
    pk_f = np.empty(n_f, dtype=np.float64)
    for i in range(n_f):
        seg = xn[i * hop : i * hop + win]
        rms_f[i] = math.sqrt(0.5 * (float(np.mean(seg[:, 0] ** 2)) + float(np.mean(seg[:, 1] ** 2))) + 1e-24)
        pk_f[i] = max(float(np.max(np.abs(seg[:, 0]))), float(np.max(np.abs(seg[:, 1])))) + 1e-24

    p99_rms = float(np.percentile(rms_f, 99))
    act = rms_f >= (p99_rms * 0.05)
    if int(np.sum(act)) < 6:
        act = np.ones(n_f, dtype=bool)
    rdb = 20.0 * np.log10(rms_f[act])
    pkdb = 20.0 * np.log10(pk_f[act])
    act_rms = math.sqrt(float(np.mean(rms_f[act] ** 2)) + 1e-24)
    # Channel-symmetric P99.9 absolute peak (exact L<->R swap invariance!)
    abs_both = np.concatenate([np.abs(xn[:, 0]), np.abs(xn[:, 1])])
    pk999 = float(np.percentile(abs_both, 99.9)) + 1e-24
    plr = 20.0 * math.log10(pk999 / act_rms)

    win3 = min(n, max(win, int(round(0.300 * sr))))
    hop3 = max(1, int(round(0.050 * sr)))
    n3 = max(1, (n - win3) // hop3 + 1)
    st_rms = np.empty(n3, dtype=np.float64)
    for i in range(n3):
        seg3 = xn[i * hop3 : i * hop3 + win3]
        st_rms[i] = math.sqrt(0.5 * (float(np.mean(seg3[:, 0] ** 2)) + float(np.mean(seg3[:, 1] ** 2))) + 1e-24)
    psr = 20.0 * math.log10(pk999 / (float(np.max(st_rms)) + 1e-24))

    mu = float(np.mean(rdb))
    sd = float(np.std(rdb))
    skew = float(np.mean(((rdb - mu) / max(sd, 1e-6)) ** 3))
    return {
        "active_ok": 1.0,
        "plr_db": round(plr, 4),
        "psr_db": round(psr, 4),
        "plr_minus_psr_db": round(plr - psr, 4),
        "p98_p50_db": round(float(np.percentile(rdb, 98) - np.percentile(rdb, 50)), 4),
        "p99_p85_db": round(float(np.percentile(rdb, 99) - np.percentile(rdb, 85)), 4),
        "p95_p20_db": round(float(np.percentile(rdb, 95) - np.percentile(rdb, 20)), 4),
        "active_rms_skew": round(skew, 4),
        "crest_p90_db": round(float(np.percentile(pkdb - rdb, 90)), 4),
    }


def compute_note_attack_overshoot_delta_v34b(
    query_wav: np.ndarray,
    dry_ref_wav: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Within-note attack-overshoot-to-body ratio delta (`exact c^0`, `L<->R` swap, AND stereo pan invariant).

    Physical invariant under VCA/bus compression (`attack ~5-20 ms`, `release ~55-165 ms`, `ratio 3..6:1`):
    - The onset attack transient (`[-10..+20 ms]` around note onset, tolerant to `B4` onset jitter) slips
      partially past the compressor attack window, while the immediately following note body (`[+25..+95 ms]`)
      is clamped down by gain reduction (`-3..-8 dB`).
    - Therefore `20*log10(P98(|x_atk|) / RMS(x_body))` increases cleanly under `bus_comp` / `bus_reverb_comp`,
      remains invariant to note-to-note MIDI velocity variance (constant `vel = 96` dry re-synthesis!), and
      remains unaffected by `bus_reverb` (`GeneralUser-GS` train SF2 `n=20`: `bus_dry = +0.01 dB`,
      `bus_reverb = +0.12 dB`, `bus_comp = +1.45..+1.80 dB`, `bus_reverb_comp = +1.48..+1.65 dB`).
    """
    xq = np.asarray(query_wav, dtype=np.float64)
    xr = np.asarray(dry_ref_wav, dtype=np.float64)
    if xq.ndim == 1:
        xq = np.stack([xq, xq], axis=-1)
    if xr.ndim == 1:
        xr = np.stack([xr, xr], axis=-1)
    rms_q = math.sqrt(0.5 * (float(np.mean(xq[:, 0] ** 2)) + float(np.mean(xq[:, 1] ** 2))))
    rms_r = math.sqrt(0.5 * (float(np.mean(xr[:, 0] ** 2)) + float(np.mean(xr[:, 1] ** 2))))
    if rms_q <= 1e-10 or rms_r <= 1e-10:
        return {"valid": False, "n_notes_used": 0, "delta_atk_overshoot_db": None}
    # Normalize both clips to unit stereo RMS for exact floating-point `c^0` invariance down to `1e-8`!
    xq = xq / rms_q
    xr = xr / rms_r
    nq, nr = xq.shape[0], xr.shape[0]
    deltas: List[float] = []

    def _chan_atk_ratio_db(seg_a: np.ndarray, seg_b: np.ndarray) -> Optional[float]:
        rL = math.sqrt(float(np.mean(seg_b[:, 0] ** 2)))
        rR = math.sqrt(float(np.mean(seg_b[:, 1] ** 2)))
        r_loc = math.sqrt(0.5 * (rL * rL + rR * rR))
        if r_loc <= 1e-4:
            return None
        vals: List[float] = []
        if rL >= 0.15 * r_loc:
            pkL = float(np.percentile(np.abs(seg_a[:, 0]), 98)) + 1e-12 * rL
            vals.append(20.0 * math.log10(pkL / rL))
        if rR >= 0.15 * r_loc:
            pkR = float(np.percentile(np.abs(seg_a[:, 1]), 98)) + 1e-12 * rR
            vals.append(20.0 * math.log10(pkR / rR))
        return float(np.mean(vals)) if vals else None

    for nt in notes:
        s0 = int(round(float(nt.get("onset_s", 0.0)) * sr))
        s1 = int(round(float(nt.get("offset_s", float(nt.get("onset_s", 0.0)) + 0.15)) * sr))
        if s1 - s0 < int(0.11 * sr):
            continue
        a0 = max(0, s0 - int(0.010 * sr))
        a1 = min(nq, nr, s0 + int(0.020 * sr))
        b0 = max(0, s0 + int(0.025 * sr))
        b1 = min(nq, nr, s1, s0 + int(0.095 * sr))
        if a1 - a0 < 128 or b1 - b0 < 256:
            continue
        rq = _chan_atk_ratio_db(xq[a0:a1], xq[b0:b1])
        rr = _chan_atk_ratio_db(xr[a0:a1], xr[b0:b1])
        if rq is None or rr is None:
            continue
        deltas.append(rq - rr)

    if len(deltas) < 2:
        return {"valid": False, "n_notes_used": len(deltas), "delta_atk_overshoot_db": None}
    return {
        "valid": True,
        "n_notes_used": len(deltas),
        "delta_atk_overshoot_db": round(float(np.median(deltas)), 4),
    }


def detect_bus_comp_acoustic_sidecar(
    query_wav: np.ndarray,
    *,
    dry_ref_wav: Optional[np.ndarray] = None,
    notes: Optional[Sequence[Dict[str, Any]]] = None,
    bus_comp_prob_neural: Optional[float] = None,
    sr: int = SR_DEFAULT,
    standalone_score_thr: float = 0.58,
    neural_cal_thr: float = 0.30,
    delta_plr_minus_psr_thr_db: float = 0.90,
    delta_p98_p50_thr_db: float = 1.50,
    delta_atk_overshoot_thr_db: float = 0.90,
) -> Dict[str, Any]:
    """Zero-training deterministic Crest/PSR/PLR & Attack-Overshoot bus-compression sidecar (`D-S34B-P3`).

    Thresholds calibrated strictly on out-of-sample `GeneralUser-GS` training SF2 bank (zero `Offline-Val` fit):
    - `standalone_flag`: pure waveform physics (`plr_minus_psr`, `p98_p50`, `active_rms_skew`, `p99_p85` -> `[0, 1]`).
    - `hybrid_ref_free_flag`: `standalone_flag` OR calibrated neural-plus-acoustic confirmation
      (`bus_comp_prob_neural >= neural_cal_thr` AND `standalone_score >= 0.38`) — zero dry reference required!
    - `counterfactual_clip_flag` (mix-level `dry_ref_wav` supplied): sign-consistent clip delta
      `(d_plr_minus_psr_db >= 0.90 and d_p98_p50_db >= 0.0) OR (d_p98_p50_db >= 1.50 and d_plr_minus_psr_db >= 0.0)`.
    - `counterfactual_note_atk_flag` (when `notes` + `dry_ref_wav` supplied, e.g. Part B `B4` constant-velocity
      solo stem re-synthesis): within-note attack-overshoot delta `delta_atk_overshoot_db >= 0.90 dB` (exact
      `c^0`, `L<->R`, pan, and between-note velocity-variance invariant!).
    """
    fq = compute_acoustic_dynamics_features(query_wav, sr=sr)
    if fq["active_ok"] < 0.5:
        return {
            "active_ok": False,
            "features_query": fq,
            "standalone_score": 0.0,
            "standalone_comp_flag": False,
            "hybrid_ref_free_comp_flag": False,
            "counterfactual_available": False,
            "counterfactual_comp_flag": None,
            "counterfactual_clip_comp_flag": None,
            "counterfactual_note_atk_flag": None,
            "delta_plr_minus_psr_db": None,
            "delta_p98_p50_db": None,
            "delta_p95_p20_db": None,
            "delta_plr_db": None,
            "delta_atk_overshoot_db": None,
            "recommended_bus_comp_caution": False,
            "mode_used": "inactive",
        }

    # Normalized physical compression evidence in [0, 1] (zero training, GeneralUser-GS physics calibration)
    v1 = max(0.0, min(1.0, (4.0 - fq["plr_minus_psr_db"]) / 2.2))
    v2 = max(0.0, min(1.0, (6.5 - fq["p98_p50_db"]) / 3.5))
    v3 = max(0.0, min(1.0, (-0.8 - fq["active_rms_skew"]) / 1.2))
    v4 = max(0.0, min(1.0, (3.4 - fq["p99_p85_db"]) / 1.6))
    sa_score = float(0.35 * v1 + 0.30 * v2 + 0.20 * v3 + 0.15 * v4)
    sa_flag = bool(sa_score >= float(standalone_score_thr))

    if bus_comp_prob_neural is not None:
        hyb_flag = bool(sa_flag or (float(bus_comp_prob_neural) >= float(neural_cal_thr) and sa_score >= 0.38))
    else:
        hyb_flag = sa_flag

    cf_avail = False
    cf_clip_flag: Optional[bool] = None
    cf_atk_flag: Optional[bool] = None
    cf_flag: Optional[bool] = None
    d_pm: Optional[float] = None
    d_p98: Optional[float] = None
    d_p95: Optional[float] = None
    d_plr: Optional[float] = None
    d_atk: Optional[float] = None
    if dry_ref_wav is not None:
        fr = compute_acoustic_dynamics_features(dry_ref_wav, sr=sr)
        if fr["active_ok"] >= 0.5:
            cf_avail = True
            d_pm = round(float(fr["plr_minus_psr_db"] - fq["plr_minus_psr_db"]), 4)
            d_p98 = round(float(fr["p98_p50_db"] - fq["p98_p50_db"]), 4)
            d_p95 = round(float(fr["p95_p20_db"] - fq["p95_p20_db"]), 4)
            d_plr = round(float(fr["plr_db"] - fq["plr_db"]), 4)
            # Physical sign consistency: bus compression never shrinks PLR-PSR while expanding P98-P50 (or vice versa)
            cf_clip_flag = bool(
                ((d_pm >= float(delta_plr_minus_psr_thr_db)) and (d_p98 >= 0.0))
                or ((d_p98 >= float(delta_p98_p50_thr_db)) and (d_pm >= 0.0))
            )
            cf_flag = cf_clip_flag
        if notes is not None:
            atk_res = compute_note_attack_overshoot_delta_v34b(query_wav, dry_ref_wav, notes, sr=sr)
            if atk_res["valid"] and atk_res["delta_atk_overshoot_db"] is not None:
                cf_avail = True
                d_atk = float(atk_res["delta_atk_overshoot_db"])
                cf_atk_flag = bool(d_atk >= float(delta_atk_overshoot_thr_db))
                cf_flag = cf_atk_flag

    rec_flag = bool(cf_flag) if cf_avail and cf_flag is not None else hyb_flag
    if cf_atk_flag is not None:
        mode_used = "counterfactual_note_attack_overshoot"
    elif cf_clip_flag is not None:
        mode_used = "counterfactual_dry_delta"
    elif bus_comp_prob_neural is not None:
        mode_used = "hybrid_ref_free"
    else:
        mode_used = "standalone_acoustic"
    return {
        "active_ok": True,
        "features_query": fq,
        "standalone_score": round(sa_score, 4),
        "standalone_comp_flag": sa_flag,
        "hybrid_ref_free_comp_flag": hyb_flag,
        "counterfactual_available": cf_avail,
        "counterfactual_comp_flag": cf_flag,
        "counterfactual_clip_comp_flag": cf_clip_flag,
        "counterfactual_note_atk_flag": cf_atk_flag,
        "delta_plr_minus_psr_db": d_pm,
        "delta_p98_p50_db": d_p98,
        "delta_p95_p20_db": d_p95,
        "delta_plr_db": d_plr,
        "delta_atk_overshoot_db": d_atk,
        "recommended_bus_comp_caution": rec_flag,
        "mode_used": mode_used,
    }
