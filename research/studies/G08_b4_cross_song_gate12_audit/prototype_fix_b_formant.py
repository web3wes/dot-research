#!/usr/bin/env python3
"""CPU-only prototype & negative-control test for Fix B:
Physics-Gated Matched-Note Resonant Formant / Mute-Notch LTI Filter.
Tests:
  1. Synthetic harmon-muted horn (-24 dB at 440-750 Hz, +4 dB formant at 1300 Hz) vs bright saw dry synth
  2. Synthetic unmuted piano/pad negative control -> MUST bypass (0.0 dB)
  3. Synthetic WRONG-PITCH control (1 semitone shifted) -> MUST abstain (0.0 dB)
  4. Real stems (09_other_lead_hook, 10_other_warm_pad, 06_piano_acoustic_keys, 07_piano_rhodes_ep)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import numpy as np
import soundfile as sf
from scipy.signal import oaconvolve

import audio_midi_pro as amp


def _build_minphase_lti_fir(
    freqs_grid: np.ndarray,
    gain_db_grid: np.ndarray,
    sr: int,
    n_fft: int = 2048,
) -> np.ndarray:
    """Convert a smooth log-frequency gain curve `gain_db_grid` into a causal minimum-phase FIR kernel."""
    f_rfft = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    f_safe = np.maximum(f_rfft, float(freqs_grid[0]))
    g_db = np.interp(np.log2(f_safe), np.log2(freqs_grid), gain_db_grid, left=float(gain_db_grid[0]), right=float(gain_db_grid[-1]))
    g_db[0] = 0.0
    mag = 10.0 ** (g_db / 20.0)
    log_mag = np.log(np.maximum(mag, 1e-6))
    # Cepstral minimum-phase construction (exact causal LTI filter, zero pre-ringing!)
    cep = np.fft.irfft(log_mag, n=n_fft)
    w_min = np.zeros(n_fft, dtype=np.float64)
    w_min[0] = 1.0
    w_min[1 : n_fft // 2] = 2.0
    w_min[n_fft // 2] = 1.0
    h_spec = np.exp(np.fft.rfft(cep * w_min))
    ir = np.fft.irfft(h_spec, n=n_fft)
    # Truncate cleanly to 512 taps (~11.6 ms) with smooth half-Hann fadeout
    n_taps = 512
    ir_t = ir[:n_taps].copy()
    fade = np.hanning(128)[64:]
    ir_t[-64:] *= fade
    return ir_t.astype(np.float32)


def detect_and_apply_matched_note_formant_filter(
    dry_stereo: np.ndarray,
    ref_stereo: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = 44100,
    a4_ref_hz: float = 440.0,
    min_aligned_notes: int = 6,
    min_aligned_frac: float = 0.45,
    min_formant_contrast_db: float = 14.0,
    min_ref_harmonic_inversion_db: float = 10.0,
    max_cut_db: float = 24.0,
    max_boost_db: float = 14.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Measure matched-note harmonic transfer residual `ΔH(f)` strictly on pitch-and-time-aligned notes.

    If and only if aligned notes prove a deep fixed-frequency acoustic mute / resonant formant inversion
    (low/mid band `<= 900 Hz` suppressed `>= 14 dB` below an upper harmonic formant band `> f_lo`),
    applies a smooth broad-Q (`>= 0.5 oct`) causal minimum-phase LTI formant filter before `FX-Invert`/`DDSP-Strip`.
    """
    t0_w = time.perf_counter()
    dry = np.asarray(dry_stereo, dtype=np.float32)
    ref = np.asarray(ref_stereo, dtype=np.float32)
    if dry.ndim == 1:
        dry = np.column_stack([dry, dry]).astype(np.float32)
    if ref.ndim == 1:
        ref = np.column_stack([ref, ref]).astype(np.float32)
    n_s = min(len(dry), len(ref))
    if (not notes) or n_s < 4096:
        return dry_stereo, {"engaged": False, "reason": "empty_input"}

    sr_i = int(sr)
    n_fft, win_len, hop = 4096, 4096, 1024
    # Stereo power STFT (`0.5*(P_L + P_R)`) up to 7500 Hz
    freqs, _, m_dl = amp._stft_mag_band_f32(dry[:n_s, 0], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_dr = amp._stft_mag_band_f32(dry[:n_s, 1], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_rl = amp._stft_mag_band_f32(ref[:n_s, 0], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    _, _, m_rr = amp._stft_mag_band_f32(ref[:n_s, 1], sr_i, win_len=win_len, hop=hop, n_fft=n_fft, f_max_hz=7500.0)
    p_dry = 0.5 * (m_dl * m_dl + m_dr * m_dr)
    p_ref = 0.5 * (m_rl * m_rl + m_rr * m_rr)
    n_fr = min(p_dry.shape[1], p_ref.shape[1])
    if n_fr < 4:
        return dry_stereo, {"engaged": False, "reason": "too_short"}
    df = float(freqs[1] - freqs[0])
    dt = float(hop) / float(sr_i)
    n_bins = len(freqs)

    # 21 log-spaced 1/3-octave anchor bands from 125 Hz to 6400 Hz
    band_centers = np.array([125.0 * (2.0 ** (k / 3.0)) for k in range(18)], dtype=np.float64)
    band_deltas: List[List[float]] = [[] for _ in range(len(band_centers))]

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
        """Verify `fk` is a genuine local spectral peak (not a Hann sidelobe of a ±1 st wrong pitch!)."""
        if pk_v <= 1e-18 or fk < 80.0 or fk * (2.0 ** (2.5 / 12.0)) >= float(freqs[-1]):
            return False
        b0 = max(1, int(math.floor((fk * c_lo) / df)))
        b1 = min(n_bins - 2, int(math.ceil((fk * c_hi) / df)))
        if b1 < b0:
            return False
        # Time-aggregated 75th-percentile local spectrum across `[b0-1 .. b1+1]` to test interior local max
        spec_loc = np.percentile(pmat[b0 - 1 : b1 + 2, fa:fb], 75, axis=1)
        rel_i = int(np.argmax(spec_loc[1:-1])) + 1
        pk_loc = float(spec_loc[rel_i])
        if pk_loc <= 1e-18:
            return False
        # Reject monotonic slope climbing into an off-pitch neighbor
        if not (pk_loc >= float(spec_loc[rel_i - 1]) * 0.999 and pk_loc >= float(spec_loc[rel_i + 1]) * 0.999):
            return False
        # Reject Hann sidelobe next to a much stronger ±1 semitone peak
        pk_m1 = _band_pk(pmat, fa, fb, fk * (2.0 ** (-1.0 / 12.0)))
        pk_p1 = _band_pk(pmat, fa, fb, fk * (2.0 ** (+1.0 / 12.0)))
        adj_tol_db = 12.0 if has_adj_m2 else 6.0
        if pk_v < max(pk_m1, pk_p1) * (10.0 ** (-adj_tol_db / 10.0)):
            return False
        # Local tonal SNR against ±0.9..±2.4 st background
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

    # Pre-index active pitches per note for minor-2nd jazz-chord awareness
    note_tuples = [(int(nt["pitch"]), float(nt["start"]), max(float(nt["start"]) + 0.05, float(nt["end"]))) for nt in notes]
    ref_h_inv_vals: List[float] = []

    # Measure harmonic transfer strictly on pitch-and-time-aligned notes!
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
        # Require BOTH dry and ref to show true local-peak tonal alignment at H1 or {H2 & H3}
        al_d = _is_aligned_partial(p_dry, fa, fb, f0, d_h1, 6.0, has_m2) or _is_aligned_partial(p_dry, fa, fb, 2.0 * f0, d_h2, 6.0, has_m2)
        al_r = _is_aligned_partial(p_ref, fa, fb, f0, r_h1, 6.5, has_m2) or (
            _is_aligned_partial(p_ref, fa, fb, 2.0 * f0, r_h2, 7.0, has_m2)
            and _is_aligned_partial(p_ref, fa, fb, 3.0 * f0, r_h3, 6.5, has_m2)
        )
        if not (al_d and al_r):
            continue
        n_aligned += 1
        if f0 <= 950.0 and max(r_h2, r_h3) > 1e-14:
            r_h1_fl = max(r_h1, max(r_h2, r_h3) * (10.0 ** (-32.0 / 10.0)))
            ref_h_inv_vals.append(10.0 * math.log10(max(r_h2, r_h3) / r_h1_fl))
        # Collect matched-partial log-power ratio `ref / dry` for k=1..4 where dry actually has harmonic energy
        ref_pk_note = max(r_h1, r_h2, r_h3, 1e-18)
        dry_pk_note = max(d_h1, d_h2, 1e-18)
        for k in (1, 2, 3, 4):
            fk = float(k) * f0
            if fk < 110.0 or fk > 6600.0:
                continue
            dk = _band_pk(p_dry, fa, fb, fk)
            rk = _band_pk(p_ref, fa, fb, fk)
            # Only trust partials where dry is within 28 dB of dry note peak (never divide by dry noise floor!)
            if dk < dry_pk_note * (10.0 ** (-28.0 / 10.0)):
                continue
            # Floor rk at -32 dB below ref note peak so muted fundamentals report true ~-24..-30 dB suppression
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
        }

    # Summarize populated bands (`>= 4` aligned partial observations per 1/3-oct band)
    pop_idx = [bi for bi, vs in enumerate(band_deltas) if len(vs) >= 4]
    if len(pop_idx) < 3:
        return dry_stereo, {"engaged": False, "reason": "too_few_populated_bands", "n_aligned": n_aligned, "aligned_frac": round(aln_frac, 3)}

    raw_b = np.full(len(band_centers), np.nan, dtype=np.float64)
    for bi in pop_idx:
        # REDUCTION_OK: axis=aligned_partials_within_1_3_oct_band | risk=per_note_timbre_variation | preserved=strict_aligned_note_gate_and_broad_LTI_formant_only
        raw_b[bi] = float(np.median(band_deltas[bi]))

    # Zero-center by median across populated bands
    # REDUCTION_OK: axis=band_gain_offset_centering | risk=overall_gain_shift | preserved=relative_spectral_transfer_shape_preserved_1to1
    g_dc = float(np.median(raw_b[pop_idx]))
    rel_b = raw_b - g_dc

    # Check for deep resonant mute / missing-fundamental formant inversion:
    # A populated band `<= 900 Hz` suppressed `>= min_formant_contrast_db` below a higher populated formant peak!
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

    # REDUCTION_OK: axis=aligned_notes_harmonic_inversion | risk=note_register_variance | preserved=measured_solely_on_aligned_f0_le_950hz_notes
    ref_h_inv_db = float(np.median(ref_h_inv_vals)) if len(ref_h_inv_vals) >= 4 else 0.0

    stats: Dict[str, Any] = {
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
        stats["elapsed_s"] = round(time.perf_counter() - t0_w, 3)
        return dry_stereo, stats

    if ref_h_inv_db < min_ref_harmonic_inversion_db:
        stats["engaged"] = False
        stats["reason"] = "below_ref_harmonic_inversion_gate"
        stats["elapsed_s"] = round(time.perf_counter() - t0_w, 3)
        return dry_stereo, stats

    # Interpolate unpopulated bands smoothly (decaying gently toward 0 dB outside populated span)
    # and apply broad-Q Gaussian smoothing (`sigma = 0.75` 1/3-oct bins = `~0.25 oct`, >= 0.5 oct FWHM)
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

    # Recenter smoothed curve so peak band sits near 0..+6 dB and apply causal minimum-phase FIR
    ir = _build_minphase_lti_fir(band_centers, sm, sr_i, n_fft=2048)
    out = np.zeros_like(dry)
    for ch in range(dry.shape[1]):
        out[:, ch] = oaconvolve(dry[:, ch].astype(np.float64), ir.astype(np.float64), mode="full")[: len(dry)].astype(np.float32)

    # Preserve exact input RMS level so downstream FX-Invert / DDSP-Strip gain staging stays 100% invariant
    r_in = math.sqrt(float(np.sum(dry.astype(np.float64) ** 2)) / float(max(1, dry.size)) + 1e-20)
    r_out = math.sqrt(float(np.sum(out.astype(np.float64) ** 2)) / float(max(1, out.size)) + 1e-20)
    if r_out > 1e-10 and r_in > 1e-10:
        out = (out * np.float32(r_in / r_out)).astype(np.float32)

    stats["engaged"] = True
    stats["applied_curve"] = {f"{int(round(band_centers[bi]))}Hz": round(float(sm[bi]), 1) for bi in pop_idx}
    stats["elapsed_s"] = round(time.perf_counter() - t0_w, 3)
    return out, stats


def main() -> None:
    SR = 44100
    print("=== SYNTHETIC CONTROLS (FIX B) ===", flush=True)
    n_s = int(4.0 * SR)
    t = np.arange(n_s, dtype=np.float64) / float(SR)
    pitches = [69, 70, 69, 70, 69, 70, 67, 69]
    notes_syn = [{"pitch": p, "start": 0.1 + 0.45 * i, "end": 0.48 + 0.45 * i, "vel": 96} for i, p in enumerate(pitches)]

    def _synth_horn(h_weights: Tuple[float, float, float, float], shift_st: int = 0) -> np.ndarray:
        y = np.zeros(n_s, dtype=np.float64)
        for nt in notes_syn:
            i0, i1 = int(nt["start"] * SR), int(nt["end"] * SR)
            tt = t[i0:i1] - nt["start"]
            env = np.minimum(1.0, tt / 0.015) * np.minimum(1.0, (nt["end"] - nt["start"] - tt) / 0.025)
            f0 = 440.0 * (2.0 ** ((nt["pitch"] + shift_st - 69.0) / 12.0))
            for k, w in enumerate(h_weights, start=1):
                y[i0:i1] += w * env * np.sin(2.0 * math.pi * k * f0 * tt)
        return np.column_stack([y, y]).astype(np.float32)

    dry_saw = _synth_horn((0.40, 0.25, 0.15, 0.10))
    ref_muted = _synth_horn((0.025, 0.30, 0.32, 0.14))  # -22 dB H1 mute!
    ref_unmuted = _synth_horn((0.36, 0.24, 0.16, 0.09))
    ref_dark_pad = _synth_horn((0.45, 0.10, 0.03, 0.01))  # dark warm pad!
    dry_dull = _synth_horn((0.45, 0.12, 0.04, 0.015))
    ref_wrong_pitch = _synth_horn((0.025, 0.30, 0.32, 0.14), shift_st=+1)  # shifted +1 st!

    out_m, st_m = detect_and_apply_matched_note_formant_filter(dry_saw, ref_muted, notes_syn, sr=SR)
    out_u, st_u = detect_and_apply_matched_note_formant_filter(dry_saw, ref_unmuted, notes_syn, sr=SR)
    out_dk, st_dk = detect_and_apply_matched_note_formant_filter(dry_saw, ref_dark_pad, notes_syn, sr=SR)
    out_dl, st_dl = detect_and_apply_matched_note_formant_filter(dry_dull, ref_unmuted, notes_syn, sr=SR)
    out_w, st_w = detect_and_apply_matched_note_formant_filter(dry_saw, ref_wrong_pitch, notes_syn, sr=SR)

    # Check post-filter contrast on muted horn!
    _, st_m_after = detect_and_apply_matched_note_formant_filter(out_m, ref_muted, notes_syn, sr=SR)
    print(f"  SYNTH_MUTED_HORN       : engaged={st_m['engaged']} contrast={st_m['formant_contrast_db']}dB refHInv={st_m['ref_h_inv_db']}dB -> AFTER={st_m_after['formant_contrast_db']}dB | curve={st_m.get('applied_curve')}", flush=True)
    print(f"  SYNTH_UNMUTED_CTRL     : engaged={st_u['engaged']} contrast={st_u['formant_contrast_db']}dB refHInv={st_u['ref_h_inv_db']}dB reason={st_u.get('reason')}", flush=True)
    print(f"  SYNTH_DARK_WARM_PAD    : engaged={st_dk['engaged']} contrast={st_dk['formant_contrast_db']}dB refHInv={st_dk['ref_h_inv_db']}dB reason={st_dk.get('reason')}", flush=True)
    print(f"  SYNTH_DULL_DRY_BRT_REF : engaged={st_dl['engaged']} contrast={st_dl['formant_contrast_db']}dB refHInv={st_dl['ref_h_inv_db']}dB reason={st_dl.get('reason')}", flush=True)
    print(f"  SYNTH_WRONG_PITCH      : engaged={st_w['engaged']} aln={st_w.get('aligned_frac')} n_aln={st_w.get('n_aligned')}/{st_w.get('n_active')} reason={st_w.get('reason')}", flush=True)

    print("\n=== REAL CACHED STEMS AUDIT (5 SONGS) ===", flush=True)
    import json

    def _find_mid(handoff_dir: Path, stem_key: str) -> Path | None:
        man_p = handoff_dir / "manifest.json"
        if man_p.is_file():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            for st_e in man.get("stems") or []:
                if str(st_e.get("name", "")) == stem_key and st_e.get("midi_track"):
                    p = handoff_dir / str(st_e["midi_track"])
                    if p.is_file():
                        return p
        # Fallback: match suffix after leading NN_
        suf = stem_key.split("_", 1)[1] if "_" in stem_key else stem_key
        cands = sorted((handoff_dir / "midi" / "tracks").glob(f"*_{suf}.mid"))
        return cands[0] if cands else None

    real_cases = [
        ("GIRL_09_lead_hook (saw-dry)", None, SMP_ROOT / "handoff_the_internet_girl_macro4", "09_other_lead_hook", 0.0),
        ("GIRL_09_intro_motif", ASS_ROOT / "auditions_the_internet_girl_nonagg_v73" / "stems_dry_vst" / "09_other_intro_motif.wav", SMP_ROOT / "handoff_the_internet_girl_macro4", "09_other_lead_hook", 0.0),
        ("GIRL_10_warm_pad", ASS_ROOT / "auditions_the_internet_girl_nonagg_v73" / "stems_dry_vst" / "10_other_synth_pad.wav", SMP_ROOT / "handoff_the_internet_girl_macro4", "10_other_warm_pad", 0.0),
        ("ORD_TORO_06_piano", ASS_ROOT / "auditions_ordinary_toro_stage6a_arm2" / "stems_dry_vst" / "06_piano_acoustic_keys.wav", SMP_ROOT / "handoff_ordinary_toro_v6", "06_piano_acoustic_keys", 0.0),
        ("ORD_TORO_08_pad", ASS_ROOT / "auditions_ordinary_toro_stage6a_arm2" / "stems_dry_vst" / "08_other_synth_pad.wav", SMP_ROOT / "handoff_ordinary_toro_v6", "08_other_synth_pad", 0.0),
        ("NOT_FAIR_06_guitar", ASS_ROOT / "auditions_not_fair_real_stage6b_arm3" / "stems_dry_vst" / "06_guitar_clean_electric.wav", SMP_ROOT / "handoff_not_fair_real_v6", "06_guitar_clean_electric", +41.6),
        ("NOT_FAIR_07_rhodes", ASS_ROOT / "auditions_not_fair_real_stage6b_arm3" / "stems_dry_vst" / "07_piano_rhodes_ep.wav", SMP_ROOT / "handoff_not_fair_real_v6", "07_piano_rhodes_ep", +41.6),
        ("NOT_FAIR_08_pad", ASS_ROOT / "auditions_not_fair_real_stage6b_arm3" / "stems_dry_vst" / "08_other_synth_pad.wav", SMP_ROOT / "handoff_not_fair_real_v6", "08_other_synth_pad", +41.6),
        ("DANGELO_06_rhodes", ASS_ROOT / "auditions_d_angelo_lady_stage6a_arm2" / "stems_dry_vst" / "06_piano_rhodes_ep.wav", SMP_ROOT / "handoff_d_angelo_lady_v6", "06_piano_rhodes_ep", 0.0),
        ("DANGELO_07_pluck", ASS_ROOT / "auditions_d_angelo_lady_stage6a_arm2" / "stems_dry_vst" / "07_other_synth_pluck_riff.wav", SMP_ROOT / "handoff_d_angelo_lady_v6", "07_other_synth_pluck_riff", 0.0),
        ("DANGELO_08_gtr_stac", ASS_ROOT / "auditions_d_angelo_lady_stage6a_arm2" / "stems_dry_vst" / "08_guitar_staccato_pluck.wav", SMP_ROOT / "handoff_d_angelo_lady_v6", "08_guitar_staccato_pluck", 0.0),
        ("DANGELO_09_gtr_chd", ASS_ROOT / "auditions_d_angelo_lady_stage6a_arm2" / "stems_dry_vst" / "09_guitar_sustained_chords.wav", SMP_ROOT / "handoff_d_angelo_lady_v6", "09_guitar_sustained_chords", 0.0),
        ("STILL_07_guitar", ASS_ROOT / "auditions_toro_y_moi_still_sound_stage6b_arm3" / "stems_dry_vst" / "07_guitar_clean_electric.wav", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "07_guitar_clean_electric", 0.0),
        ("STILL_08_rhodes", ASS_ROOT / "auditions_toro_y_moi_still_sound_stage6b_arm3" / "stems_dry_vst" / "08_piano_rhodes_ep.wav", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "08_piano_rhodes_ep", 0.0),
        ("STILL_10_lead", ASS_ROOT / "auditions_toro_y_moi_still_sound_stage6b_arm3" / "stems_dry_vst" / "10_other_melodic_lead.wav", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "10_other_melodic_lead", 0.0),
        ("STILL_14_brass", ASS_ROOT / "auditions_toro_y_moi_still_sound_stage6b_arm3" / "stems_dry_vst" / "14_other_brass_horns.wav", SMP_ROOT / "handoff_toro_y_moi_still_sound_v6", "14_other_brass_horns", 0.0),
    ]
    for label, dry_p, hoff_d, stem_k, tun_ct in real_cases:
        ref_p = hoff_d / "stems_wet" / f"{stem_k}.wav"
        mid_p = _find_mid(hoff_d, stem_k)
        if not ref_p.is_file() or (mid_p is None) or (not mid_p.is_file()):
            print(f"  {label:28s}: SKIP (missing ref={ref_p.is_file()} mid={mid_p})", flush=True)
            continue
        ref_a, sr_r = sf.read(str(ref_p), dtype="float32")
        if ref_a.ndim == 1:
            ref_a = np.column_stack([ref_a, ref_a])
        parsed = amp.parse_midi_notes(mid_p)
        ns = parsed[0] if isinstance(parsed, tuple) else parsed
        a4_hz = 440.0 * (2.0 ** (tun_ct / 1200.0))
        if dry_p is None:
            # Synthesize bright unmuted sawtooth on exact MIDI notes to emulate unmuted VST brass!
            n_tot = len(ref_a)
            y = np.zeros(n_tot, dtype=np.float64)
            for nt in ns:
                i0 = max(0, int(float(nt["start"]) * sr_r))
                i1 = min(n_tot, int(float(nt["end"]) * sr_r))
                if i1 <= i0 + 16:
                    continue
                tt = np.arange(i1 - i0, dtype=np.float64) / float(sr_r)
                f0 = a4_hz * (2.0 ** ((int(nt["pitch"]) - 69.0) / 12.0))
                for k, w in ((1, 0.40), (2, 0.28), (3, 0.18), (4, 0.10)):
                    y[i0:i1] += w * np.sin(2.0 * math.pi * k * f0 * tt)
            dry_a = np.column_stack([y, y]).astype(np.float32)
        else:
            if not dry_p.is_file():
                print(f"  {label:28s}: SKIP (missing dry)", flush=True)
                continue
            dry_a, _ = sf.read(str(dry_p), dtype="float32")
            if dry_a.ndim == 1:
                dry_a = np.column_stack([dry_a, dry_a])
        _, st = detect_and_apply_matched_note_formant_filter(dry_a, ref_a, ns, sr=int(sr_r), a4_ref_hz=a4_hz)
        print(
            f"  {label:28s}: eng={str(st['engaged']):5s} aln={st.get('aligned_frac', 0.0):.2f}({st.get('n_aligned',0)}/{st.get('n_active',0)}) "
            f"ctr={st.get('formant_contrast_db', 0.0):5.1f}dB refHInv={st.get('ref_h_inv_db', 0.0):+5.1f}dB "
            f"dip={st.get('dip_hz',0):.0f}Hz pk={st.get('peak_hz',0):.0f}Hz reason={st.get('reason','ENGAGED')} ({st.get('elapsed_s',0):.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
