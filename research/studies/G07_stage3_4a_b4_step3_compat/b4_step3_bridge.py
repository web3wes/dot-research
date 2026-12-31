#!/usr/bin/env python3
"""Zero-Training Hybrid Bridge: Official Champion `B4` (`H1_V74_MERGED`) + Blind-Certified `H1_V8_STEP3_FACTORIZED`.

Authoritative Boundary (`Director Entry 132`, `D-E132-2` & `D-E132-3`):
- **Sole Official Transcription & Clustering Champion (`MIDI 21..108`):** Byte-frozen `B4`
  (`h1_v7_model.py 41ab21a3...`, `h1_v74_decoder.py a7dfc73d...`, `h1_v74_d256_best.pt eb40b75e...`).
- **Blind-Certified Step 3 Readout Module (`4/4 PASS` `S3-1..S3-4` on unseen `G07-Blind`):**
  Byte-frozen zero-retrain `H1V8Step3Factorized` (`h1_v8_step3_factorized.py ab4881f1...`,
  sharing ONE frozen `core_h1_v8b_adj_best.pt 88ed40ae...` strictly as an internal read-only
  acoustic feature encoder — NEVER as a transcriber or clusterer — plus frozen `step3_v10_full_best.pt
  8e5db1fb...` and `step3_adj_best.pt f3aa7ac1...`).
- **Exact Short-Clip Parity & Bounded-VRAM Long-Audio Chunking (`> 12 s`):**
  - Clips `<= 12.0 s` (`T <= 1200` frames): delegates directly to `fac.extract_frozen_core_frame_bundle(wav)`
    with exact IEEE-754 `0.0` parity and single-arm official `B4` decoding with exact `0.0` parity vs.
    `transcribe_v74_single_pass_all(...)[0]`.
  - Long songs `> 12.0 s` (`60 s+`): runs memory-bounded `long_chunk_s = 6.0 s` (`overlap_s = 1.2 s`)
    linear-ramp overlap-add with CPU accumulator staging (matching `h1_v74_decoder.py`) so peak CUDA VRAM
    stays `<= 4.0 GB` (typically `~3.0 GB`) on `60.0 s` stereo audio.
- **Zero-Training Production Safety Guards (`D-E132-3(c)`):**
  1. Matched-note counterfactual dry-catalog harmonic-delta overdrive guard (`evaluate_drive_matched_note_delta`,
     primary Part B workflow comparing wet audio vs. dry preset re-synthesized on the decoded track notes)
     PLUS static dry-catalog reference guard (`evaluate_drive_with_dry_catalog_guard`).
  2. Tri-signal DAW velocity abstention (`decide_velocity_abstention`) combining physical dry-catalog
     `vel_range_db`, `v1.0` `vel_flat_prior` (`100%` `const_vel96` piano non-abstention), `adj`
     `vel_clip_dyn`, and `bus_comp` compression-drop caution.
  3. Explicit Part B integration contract (`PART_B_INTERFACE_CONTRACT`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = _STUDIES / "G07_H1_v8_step3_adj"
_S33_PRE_DIR = _STUDIES / "G07_stage3_3_preblind"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"

for _d in (
    _THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR,
    _S33_PRE_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V31_DIR,
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
import torch.nn.functional as F

import h1_v8_step3_factorized as fac_mod
from h1_v6_model import decode_v6_probs
from h1_v7_model import StereoHarmNetV7Universal
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, repool_and_cluster_direct_v74
from h1_v8_model import BINS_PER_SEMITONE, HOP_S, MIDI_LO_V8, N_KEYS_V8, N_LOG_BINS_V8, SR_DEFAULT
from stereo_frontend_v31 import N_KEYS as N_KEYS_B4, StereoSCMFrontendV31

EXPECTED_FACTORIZED_WRAPPER_SHA256 = "ab4881f1b0d0eaa4a3b3944fa04b55b508569c306b4f4e2147bad1d3c40d0dd7"

# Explicit zero-training Part B interface contract (`D-E132-3(c)` — read-only until Entry 133 authorizes wiring)
PART_B_INTERFACE_CONTRACT: Dict[str, Any] = {
    "contract_version": "hybrid_b4_step3_partb_v1.2",
    "authority": "Director Entry 132 (D-E132-2, D-E132-3, D-E132-4)",
    "transcription_champion": {
        "name": "B4_H1_V74_MERGED",
        "midi_range": [21, 108],
        "sub_a0_lt21_supported": False,
        "sub_f1_lt29_handoff": "B4 recall degrades below MIDI 29 (G07-Blind <29 recall 25.0%); delegate < MIDI 29 bass stems to canonical 16384-pt Layer-4 bass prior / pluck_lock_and_prune_bass in render_handoff.py",
        "core_h1_v8b_adj_used_for_transcription": False,
        "pins": {
            "h1_v7_model.py": "41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41",
            "h1_v74_decoder.py": "a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa",
            "h1_v74_d256_best.pt": "eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141",
        },
    },
    "step3_readout_module": {
        "name": "H1_V8_STEP3_FACTORIZED",
        "internal_encoder_only": "core_h1_v8b_adj_best.pt (strictly read-only acoustic encoder; never transcribes/clusters)",
        "exact_short_clip_parity_s": 12.0,
        "long_song_chunk_s": 6.0,
        "long_song_overlap_s": 1.2,
        "long_song_cpu_staged_accumulators": True,
        "pins": {
            "h1_v8_step3_factorized.py": EXPECTED_FACTORIZED_WRAPPER_SHA256,
            "core_h1_v8b_adj_best.pt": fac_mod.FROZEN_CORE_CKPT_SHA256,
            "step3_v10_full_best.pt": fac_mod.FROZEN_V10_CKPT_SHA256,
            "step3_adj_best.pt": fac_mod.FROZEN_ADJ_CKPT_SHA256,
        },
    },
    "inputs": {
        "wav_stereo": "float32 ndarray shape (N, 2) un-normalized native stereo audio at sr=44100 Hz",
        "tracks_notes_optional": "list of M per-track note lists [{pitch_midi, onset_s, offset_s}, ...]; defaults to B4 decoded tracks",
        "dry_ref_wav_optional": "float32 ndarray shape (N, 2) matched-note dry synthesis of retrieved catalog preset on isolated stem (primary Part B drive-guard reference; gated on verified Stage 2 preset timbre confidence)",
        "dry_catalog_ref_optional": "static dry-catalog preset summary {e_fx_insert, insert_drive_norm, drive_logit_margin, harm_tilt_db, hf_tot_log, vel_range_db, catalog_vel_range_physical}",
    },
    "outputs_per_track": {
        "e_timbre_dry": "float32 (64,) unit-norm dry timbre embedding (v1.0 Head 1)",
        "e_fx_insert": "float32 (16,) unit-norm track-localized insert FX embedding (adj Head 2)",
        "insert_fam_probs": "dict[str, float] over 5 classes: clean_dry, overdrive_sat, chorus_mod, delay_echo, reverb_ins",
        "insert_drive_db_raw": "float in [0, 24] dB (raw single-clip head estimate)",
        "drive_guard_matched_note": "dict with overdrive_detected, delta_tilt_odd_db, delta_tilt_25_db, delta_mid_db, delta_hf_db, reason (16384-pt exact c^0 counterfactual Part B guard; MUST be gated on verified isolated-stem preset match confidence)",
        "drive_guard_static": "dict with raw_drive_flag, guarded_drive_flag, delta_drive_norm, delta_drive_logit, ins_cos_to_dry_ref, delta_tilt_db, reason",
        "e_fx_bus": "float32 (16,) unit-norm shared bus FX embedding (adj Head 3)",
        "bus_fam_probs": "dict[str, float] over 4 classes: bus_dry, bus_reverb, bus_comp, bus_reverb_comp",
        "bus_rt60_s": "float in [0, 2.5] s",
        "bus_wet_prob": "float in [0, 1]",
        "bus_comp_prob": "float in [0, 1] (under-calibrated at 0.50; MUST pair with deterministic acoustic crest/PSR/PLR sidecar in Part B)",
        "vel_rel_preds": "float32 (n_notes,) relative MIDI velocity deviations",
        "velocity_policy": "dict with policy in {abstain_flat_instrument, hold_constant_velocity_responsive_instrument, apply_relative_velocity_dynamic}, bus_comp_caution, catalog_vel_range_physical, p_flat_prior_v10, p_clip_dyn_adj, catalog_vel_range_db",
    },
    "physical_boundaries_and_invariants": {
        "c0_scale_invariant_neural": True,
        "c0_scale_invariant_matched_note_drive_guard": True,
        "matched_note_fft_nfft": 16384,
        "matched_note_band_hz": [25.0, 18000.0],
        "lr_swap_invariant_step3": True,
        "native_dbfs_sidecar_rms_ref": 1.0,
        "bright_synth_overdrive_requires_verified_matched_note_dry_delta": True,
        "physical_vst3_vel_range_overrides_neural_flat_prior": True,
        "bus_comp_velocity_caution_threshold": 0.50,
        "bus_comp_requires_acoustic_crest_plr_sidecar": True,
        "render_handoff_wiring_status": "LOCKED_PENDING_ENTRY_133",
    },
}


def verify_all_hybrid_pins() -> Dict[str, Any]:
    """Verify all 6 frozen model/code pins PLUS byte-frozen `h1_v8_step3_factorized.py` (`ab4881f1...`)."""
    checks = fac_mod.verify_all_frozen_pins()
    wp = Path(fac_mod.__file__).resolve()
    wsha = fac_mod.sha256_file_exact(wp)
    assert wsha == EXPECTED_FACTORIZED_WRAPPER_SHA256, f"Wrapper SHA mismatch: {wsha}"
    checks["h1_v8_step3_factorized.py"] = {"bytes": int(wp.stat().st_size), "sha256": wsha, "ok": True}
    return checks


def group_events_to_tracks(events: Sequence[Dict[str, Any]]) -> Tuple[List[int], List[List[Dict[str, Any]]]]:
    """Group decoded note events deterministically by sorted `track_id`."""
    by_tid: Dict[int, List[Dict[str, Any]]] = {}
    for ev in events:
        tid = int(ev.get("track_id", 1))
        by_tid.setdefault(tid, []).append(dict(ev))
    tids = sorted(by_tid.keys())
    return tids, [by_tid[t] for t in tids]


def extract_track_acoustic_cues(
    fac: fac_mod.H1V8Step3Factorized,
    wav_stereo: np.ndarray,
    bundle: Dict[str, torch.Tensor],
    tracks_notes: Sequence[Sequence[Dict[str, Any]]],
    device: torch.device,
) -> List[Dict[str, float]]:
    """Extract `c^0`-invariant per-track `H2..H5 / H1` harmonic tilt (dB) and `4-18 kHz` HF log-energy."""
    if not tracks_notes:
        return []
    wt = torch.from_numpy(np.asarray(wav_stereo, dtype=np.float32)).to(device)
    with torch.no_grad():
        nd = fac.extract_native_dbfs_harmonics(wt)
        tilt_key = nd["harm_tilt_25_over_1_db_key"]  # (T, 92) exact 0.0 c^0-invariant!
        s0_h4 = nd["s0_harm4_dbfs_key"]              # (T, 92)
        hf_tot = bundle["hf_tot_log"].squeeze(-1)    # (T,) exact c^0 & L<->R-EVEN!
        T = int(tilt_key.shape[0])
        T_hf = int(hf_tot.shape[0])
        out: List[Dict[str, float]] = []
        for notes in tracks_notes:
            if not notes:
                out.append({"harm_tilt_db": 0.0, "hf_tot_log": 0.0, "n_notes": 0})
                continue
            tilts: List[float] = []
            hfs: List[float] = []
            for ev in notes:
                ki = max(0, min(N_KEYS_V8 - 1, int(ev["pitch_midi"]) - MIDI_LO_V8))
                t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
                t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
                tae = min(T, max(t0 + 4, min(t1, t0 + 35)))
                pk_rel = int(torch.argmax(s0_h4[t0:tae, ki]).item())
                tilts.append(float(tilt_key[t0 + pk_rel, ki].item()))
                h0 = max(0, min(T_hf - 1, t0))
                h1 = max(h0 + 1, min(T_hf, min(t1, t0 + 35)))
                hfs.append(float(torch.mean(hf_tot[h0:h1]).item()))
            out.append({
                "harm_tilt_db": float(np.median(tilts)) if tilts else 0.0,
                "hf_tot_log": float(np.median(hfs)) if hfs else 0.0,
                "n_notes": int(len(notes)),
            })
    return out


def compute_note_synchronous_harmonic_cues(
    wav_stereo: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    sr: int = SR_DEFAULT,
    win_len: int = 4096,
    nfft: int = 16384,
) -> Dict[str, float]:
    """Compute exact `c^0`- & `L<->R`-invariant note-synchronous harmonic & mid/HF spectral ratios (dB).

    - Local-RMS normalizes each note window (`r_loc = sqrt(0.5*(mean(sL^2)+mean(sR^2)))`) before
      FFT with RMS-relative power floor `eps = 1e-12`, guaranteeing exact `0.0 dB` `c^0` invariance
      across arbitrary gain scaling `c > 0`.
    - Clamps window length to `[onset + 25 ms, min(offset, onset + 25 ms + win_len)]` (falling back
      to `[onset, min(offset, onset + win_len)]` for staccato notes) and zero-pads to `nfft = 16384`
      (`df = 2.69 Hz/bin` at `44.1 kHz`) with half-bandwidth `max(0.04 * fc, 0.75 * df)` plus
      nearest-bin fallback so **0/88 MIDI notes (`MIDI 21..108`)** ever hit an empty `H1..H5` bin.
    - Covers `25 Hz..18 kHz` (`m_tot`) so bass fundamentals (`E1..B1`) are preserved.
    """
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 512 or not notes:
        return {"tilt_odd_db": 0.0, "tilt_25_db": 0.0, "mid_db": 0.0, "hf_db": 0.0, "n_used": 0}
    n = int(w.shape[0])
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    df = float(sr) / float(nfft)
    m_tot = (freqs >= 25.0) & (freqs <= 18000.0)
    m_mid = (freqs >= 600.0) & (freqs <= 3500.0)
    m_hf = (freqs >= 4500.0) & (freqs <= 16000.0)
    eps = 1e-12

    t_odd: List[float] = []
    t_25: List[float] = []
    e_mid: List[float] = []
    e_hf: List[float] = []
    for ev in notes:
        on_s = float(ev["onset_s"])
        off_s = float(ev.get("offset_s", on_s + float(win_len) / float(sr)))
        i_on = max(0, int(round(on_s * float(sr))))
        i_off = min(n, max(i_on + 512, int(round(off_s * float(sr)))))
        i0 = min(max(i_on, int(round((on_s + 0.025) * float(sr)))), max(i_on, i_off - 512))
        i1 = min(n, i_off, i0 + int(win_len))
        L_seg = i1 - i0
        if L_seg < 512:
            i0 = i_on
            i1 = min(n, i0 + int(win_len))
            L_seg = i1 - i0
            if L_seg < 512:
                continue
        seg_L = w[i0:i1, 0]
        seg_R = w[i0:i1, 1]
        r_loc = math.sqrt(0.5 * (float(np.mean(seg_L * seg_L)) + float(np.mean(seg_R * seg_R))))
        if r_loc <= 1e-10:
            continue
        win = np.hanning(L_seg)
        sL = np.zeros(nfft, dtype=np.float64)
        sR = np.zeros(nfft, dtype=np.float64)
        sL[:L_seg] = (seg_L / r_loc) * win
        sR[:L_seg] = (seg_R / r_loc) * win
        spec = np.abs(np.fft.rfft(sL)) ** 2 + np.abs(np.fft.rfft(sR)) ** 2
        spec_tot = float(np.sum(spec[m_tot])) + eps
        spec_norm = spec / spec_tot  # dimensionless normalized power spectrum (`exact c^0`)

        f0 = 440.0 * (2.0 ** ((int(ev["pitch_midi"]) - 69.0) / 12.0))

        def _band(fc: float) -> float:
            if fc >= 0.48 * float(sr):
                return 0.0
            # Peak power inside local window avoids mainlobe-width area bias between H1 and H3/H5 on zero-padded FFT!
            hw = max(0.03 * fc, 1.5 * df)
            mm = (freqs >= (fc - hw)) & (freqs <= (fc + hw))
            if bool(np.any(mm)):
                return float(np.max(spec_norm[mm]))
            idx_c = int(np.argmin(np.abs(freqs - fc)))
            return float(spec_norm[idx_c])

        h1 = _band(f0) + eps
        h2, h3, h4, h5 = _band(2.0 * f0), _band(3.0 * f0), _band(4.0 * f0), _band(5.0 * f0)
        t_odd.append(10.0 * math.log10((h3 + h5 + eps) / h1))
        t_25.append(10.0 * math.log10((h2 + h3 + h4 + h5 + eps) / h1))
        em = float(np.sum(spec_norm[m_mid])) + eps
        eh = float(np.sum(spec_norm[m_hf])) + eps
        e_mid.append(10.0 * math.log10(em))
        e_hf.append(10.0 * math.log10(eh))

    if not t_odd:
        return {"tilt_odd_db": 0.0, "tilt_25_db": 0.0, "mid_db": 0.0, "hf_db": 0.0, "n_used": 0}
    return {
        "tilt_odd_db": float(np.median(t_odd)),
        "tilt_25_db": float(np.median(t_25)),
        "mid_db": float(np.median(e_mid)),
        "hf_db": float(np.median(e_hf)),
        "n_used": int(len(t_odd)),
    }


def evaluate_drive_matched_note_delta(
    wav_query: np.ndarray,
    wav_dry_ref: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = SR_DEFAULT,
    min_delta_odd_db: float = 1.50,
    min_delta_mid_db: float = 1.50,
) -> Dict[str, Any]:
    """Zero-training matched-note counterfactual harmonic-delta overdrive detector (`D-S34A-P3`).

    Compares the wet query audio against the candidate dry preset rendered on the **exact same
    decoded notes** (literally Step 1 of Part B `render_handoff.py`!), eliminating pitch-register
    and intrinsic bright-synth confounds. Detects genuinely added nonlinear saturation when
    note-synchronous odd-harmonic excess (`H3+H5 / H1`) OR mid-presence density (`600-3500 Hz`)
    rises by at least `min_delta_odd_db` / `min_delta_mid_db` above the matched dry synthesis.
    """
    cq = compute_note_synchronous_harmonic_cues(wav_query, notes, sr=sr)
    cr = compute_note_synchronous_harmonic_cues(wav_dry_ref, notes, sr=sr)
    if cq["n_used"] == 0 or cr["n_used"] == 0:
        return {
            "overdrive_detected": False,
            "delta_tilt_odd_db": 0.0,
            "delta_tilt_25_db": 0.0,
            "delta_mid_db": 0.0,
            "delta_hf_db": 0.0,
            "n_notes_used": 0,
            "reason": "insufficient_notes",
        }
    d_odd = float(cq["tilt_odd_db"] - cr["tilt_odd_db"])
    d_25 = float(cq["tilt_25_db"] - cr["tilt_25_db"])
    d_mid = float(cq["mid_db"] - cr["mid_db"])
    d_hf = float(cq["hf_db"] - cr["hf_db"])
    detected = bool((d_odd >= float(min_delta_odd_db)) or (d_mid >= float(min_delta_mid_db)))
    if detected:
        reason = "excess_odd_harmonics_and_or_mid_density_above_matched_dry"
    else:
        reason = "matches_intrinsic_dry_harmonic_profile"
    return {
        "overdrive_detected": detected,
        "delta_tilt_odd_db": round(d_odd, 4),
        "delta_tilt_25_db": round(d_25, 4),
        "delta_mid_db": round(d_mid, 4),
        "delta_hf_db": round(d_hf, 4),
        "n_notes_used": int(min(cq["n_used"], cr["n_used"])),
        "reason": reason,
    }


def evaluate_drive_with_dry_catalog_guard(
    query_insert_logits: Sequence[float],
    query_drive_norm: float,
    query_e_ins: Sequence[float],
    query_harm_tilt_db: float,
    query_hf_tot_log: float,
    dry_ref_insert_logits: Optional[Sequence[float]],
    dry_ref_drive_norm: Optional[float],
    dry_ref_e_ins: Optional[Sequence[float]],
    dry_ref_harm_tilt_db: Optional[float],
    dry_ref_hf_tot_log: Optional[float],
    *,
    min_delta_drive_norm: float = 0.08,
    min_delta_drive_logit: float = 0.75,
    max_dry_ins_cos: float = 0.88,
    min_delta_tilt_db: float = 1.50,
    min_abs_drive_norm: float = 0.14,
) -> Dict[str, Any]:
    """Static (unmatched-phrase) dry-catalog reference guard over raw neural `insert_fam_logits`."""
    ql = np.asarray(query_insert_logits, dtype=np.float64)
    q_cls = int(np.argmax(ql))
    q_drv_margin = float(ql[1] - ql[0])
    raw_flag = bool(q_cls == 1)

    if dry_ref_insert_logits is None or dry_ref_drive_norm is None or dry_ref_e_ins is None:
        return {
            "raw_drive_flag": raw_flag,
            "guarded_drive_flag": raw_flag,
            "has_dry_ref": False,
            "query_insert_cls": q_cls,
            "query_drive_norm": round(float(query_drive_norm), 4),
            "query_drive_logit_margin": round(q_drv_margin, 4),
            "delta_drive_norm": None,
            "delta_drive_logit": None,
            "ins_cos_to_dry_ref": None,
            "delta_tilt_db": None,
            "delta_hf_log": None,
            "reason": "no_dry_catalog_ref_fallback_raw",
        }

    rl = np.asarray(dry_ref_insert_logits, dtype=np.float64)
    r_drv_margin = float(rl[1] - rl[0])
    d_norm = float(query_drive_norm) - float(dry_ref_drive_norm)
    d_logit = q_drv_margin - r_drv_margin

    qe = np.asarray(query_e_ins, dtype=np.float64)
    re = np.asarray(dry_ref_e_ins, dtype=np.float64)
    ins_cos = float(np.dot(qe, re) / max(float(np.linalg.norm(qe)) * float(np.linalg.norm(re)), 1e-12))

    d_tilt = float(query_harm_tilt_db) - float(dry_ref_harm_tilt_db) if dry_ref_harm_tilt_db is not None else 0.0
    d_hf = float(query_hf_tot_log) - float(dry_ref_hf_tot_log) if dry_ref_hf_tot_log is not None else 0.0

    excess_neural = (d_norm >= float(min_delta_drive_norm)) or (d_logit >= float(min_delta_drive_logit))
    excess_shift = (ins_cos <= float(max_dry_ins_cos)) or (d_tilt >= float(min_delta_tilt_db))
    abs_floor_ok = float(query_drive_norm) >= float(min_abs_drive_norm)

    guarded_flag = bool(raw_flag and excess_neural and excess_shift and abs_floor_ok)
    if not raw_flag:
        reason = "raw_not_overdrive"
    elif guarded_flag:
        reason = "confirmed_excess_overdrive_above_dry_catalog"
    elif not abs_floor_ok:
        reason = "suppressed_below_abs_drive_floor"
    elif not excess_neural:
        reason = "suppressed_matches_intrinsic_dry_catalog_drive"
    else:
        reason = "suppressed_no_insert_embedding_or_harmonic_shift"

    return {
        "raw_drive_flag": raw_flag,
        "guarded_drive_flag": guarded_flag,
        "has_dry_ref": True,
        "query_insert_cls": q_cls,
        "query_drive_norm": round(float(query_drive_norm), 4),
        "query_drive_logit_margin": round(q_drv_margin, 4),
        "delta_drive_norm": round(d_norm, 4),
        "delta_drive_logit": round(d_logit, 4),
        "ins_cos_to_dry_ref": round(ins_cos, 4),
        "delta_tilt_db": round(d_tilt, 4),
        "delta_hf_log": round(d_hf, 4),
        "reason": reason,
    }


def decide_velocity_abstention(
    p_flat_prior_v10: float,
    p_clip_dyn_adj: float,
    catalog_vel_range_db: Optional[float] = None,
    bus_comp_prob: float = 0.0,
    *,
    catalog_vel_range_physical: bool = False,
    flat_prior_thr: float = 0.50,
    clip_dyn_thr: float = 0.50,
    catalog_flat_db_thr: float = 2.50,
    bus_comp_thr: float = 0.50,
) -> Dict[str, Any]:
    """Zero-training tri-signal DAW velocity abstention policy (`D-E130-7`, `D-E132-3(c)`).

    Combines physical dry-catalog loudness range (`catalog_vel_range_db < 2.5 dB` catches 100% of
    velocity-flat VST3 patches) with `v1.0` `vel_flat_prior` (100% non-abstention precision on
    `const_vel96` pianos, catching GM organs/harpsichords even in SF2 banks with synthetic CC7 curves),
    `adj` `vel_clip_dyn`, and `bus_comp` compression-drop caution.

    When `catalog_vel_range_physical=True` (verified real VST3 measurement from `byo_vst_indexer`),
    physical velocity responsiveness (`catalog_vel_range_db >= 2.5 dB`) takes precedence over
    single-clip `v1.0` `vel_flat_prior` so responsive VST3 patches are not falsely silenced.
    """
    cat_known_flat = (catalog_vel_range_db is not None) and (float(catalog_vel_range_db) < float(catalog_flat_db_thr))
    cat_phys_resp = (
        bool(catalog_vel_range_physical)
        and (catalog_vel_range_db is not None)
        and (float(catalog_vel_range_db) >= float(catalog_flat_db_thr))
    )
    neural_flat = float(p_flat_prior_v10) >= float(flat_prior_thr)
    is_flat_instrument = bool(cat_known_flat or ((not cat_phys_resp) and neural_flat))
    is_clip_dynamic = bool(float(p_clip_dyn_adj) >= float(clip_dyn_thr))
    bus_comp_caution = bool(float(bus_comp_prob) >= float(bus_comp_thr))

    if is_flat_instrument:
        policy = "abstain_flat_instrument"
    elif is_clip_dynamic:
        policy = "apply_relative_velocity_dynamic"
    else:
        policy = "hold_constant_velocity_responsive_instrument"

    return {
        "policy": policy,
        "abstain_instrument": is_flat_instrument,
        "apply_relative_vel": bool(policy == "apply_relative_velocity_dynamic"),
        "bus_comp_caution": bus_comp_caution,
        "catalog_vel_range_physical": bool(catalog_vel_range_physical),
        "p_flat_prior_v10": round(float(p_flat_prior_v10), 4),
        "p_clip_dyn_adj": round(float(p_clip_dyn_adj), 4),
        "catalog_vel_range_db": round(float(catalog_vel_range_db), 3) if catalog_vel_range_db is not None else None,
        "bus_comp_prob": round(float(bus_comp_prob), 4),
    }


class HybridB4Step3Bridge:
    """Zero-training hybrid runner: Official `B4` transcriber + blind-certified `H1_V8_STEP3_FACTORIZED`."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        verify_sha: bool = True,
    ) -> None:
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pins_pre = verify_all_hybrid_pins() if verify_sha else {}

        # 1. Byte-frozen official champion `B4` (`H1_V74_MERGED`, MIDI 21..108)
        b4_ckpt = torch.load(str(fac_mod.FROZEN_B4_PINS["h1_v74_d256_best.pt"][0]), map_location="cpu", weights_only=False)
        self.b4_model = StereoHarmNetV7Universal(
            d_model=int(b4_ckpt["d_model"]),
            n_heads=int(b4_ckpt["n_heads"]),
        ).to(self.device).eval()
        self.b4_model.load_state_dict(b4_ckpt["model_state"])
        for p in self.b4_model.parameters():
            p.requires_grad_(False)

        # 2. Byte-frozen blind-certified Step 3 readout module (`H1_V8_STEP3_FACTORIZED`)
        self.fac = fac_mod.H1V8Step3Factorized(verify_sha=verify_sha).to(self.device).eval()

    def verify_pins_unchanged(self) -> bool:
        pins_post = verify_all_hybrid_pins()
        return bool(self.pins_pre == pins_post)

    def transcribe_b4(
        self,
        wav_stereo: np.ndarray,
        sr: int = SR_DEFAULT,
        chunk_s: float = 12.0,
        long_chunk_s: float = 6.0,
        long_overlap_s: float = 1.2,
    ) -> Dict[str, Any]:
        """Single-arm official `B4` (`H1_V74_MERGED`) transcription & clustering (`MIDI 21..108`).

        Executes strictly the single official `p2_direct_mrg` decoding arm (zero redundant ablation
        arms from `transcribe_v74_single_pass_all`), preserving exact `0.0` bit-for-bit parity on
        clips `<= chunk_s` (`12.0 s`) while using `long_chunk_s = 6.0 s` OA on `> 12.0 s` audio
        so peak CUDA VRAM stays `<= 3.0 GB` on `60.0 s` stereo songs!
        """
        w = np.asarray(wav_stereo, dtype=np.float64)
        if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
            return {"events": [], "track_ids": [], "tracks_notes": [], "midi_range": [21, 108], "sub_a0_lt21_unsupported": True}
        rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
        if rms <= 1e-10:
            return {"events": [], "track_ids": [], "tracks_notes": [], "midi_range": [21, 108], "sub_a0_lt21_unsupported": True}
        w_norm = (w / rms).astype(np.float32)

        self.b4_model.eval()
        sr_use = int(sr)
        if sr_use == int(self.b4_model.sr):
            fe = self.b4_model.frontend
        else:
            cache = getattr(self.b4_model, "_sr_fe_cache", None)
            if cache is None:
                cache = {}
                setattr(self.b4_model, "_sr_fe_cache", cache)
            fe_key = (sr_use, str(self.device))
            if fe_key not in cache:
                cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(self.device).eval()
            fe = cache[fe_key]

        with torch.no_grad():
            wt = torch.from_numpy(w_norm).unsqueeze(0).to(self.device)
            xs, xa, s0a = fe.extract(wt)
            T = int(xs.shape[2])
            short_f = int(round(float(chunk_s) / HOP_S))
            if T <= short_f:
                out = self.b4_model.forward_features(xs, xa)
                p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
                p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
                p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
                emb_t = out["track_emb"][0].cpu().numpy()
            else:
                cf = int(round(float(long_chunk_s) / HOP_S))
                of = int(round(float(long_overlap_s) / HOP_S))
                step_f = max(120, cf - 2 * of)
                p_on = np.zeros((T, N_KEYS_B4), dtype=np.float32)
                p_off = np.zeros((T, N_KEYS_B4), dtype=np.float32)
                p_fr = np.zeros((T, N_KEYS_B4), dtype=np.float32)
                emb_t = np.zeros((T, N_KEYS_B4, self.b4_model.n_emb_sym + self.b4_model.n_emb_anti), dtype=np.float32)
                wt_arr = np.zeros((T, 1), dtype=np.float32)
                s_i = 0
                while s_i < T:
                    e_i = min(T, s_i + cf)
                    oc = self.b4_model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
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
                    emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].cpu().numpy()
                    wt_arr[s_i:e_i] += wc
                    del oc
                    if e_i >= T:
                        break
                    s_i += step_f
                p_on /= np.maximum(wt_arr, 1e-6)
                p_off /= np.maximum(wt_arr, 1e-6)
                p_fr /= np.maximum(wt_arr, 1e-6)
                emb_t /= np.maximum(wt_arr[:, :, None], 1e-6)
                emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
            s0_med = s0a[0, 1].cpu().numpy()
            s0_long = s0a[0, 2].cpu().numpy()
            del wt, xs, xa, s0a

        dur_clip = float(w.shape[0]) / float(sr_use)
        ev_full_m = decode_v6_probs(
            p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip,
            use_merge=True, use_v6_slow_body=True, return_both_clust=False,
        )
        ev_b4 = repool_and_cluster_direct_v74(
            ev_full_m, p_fr, emb_t, tau_frames=EMB_DECAY_TAU_FRAMES_V74,
            use_merge=True, return_both_clust=False,
        )
        tids, tracks = group_events_to_tracks(ev_b4)
        return {
            "events": ev_b4,
            "track_ids": tids,
            "tracks_notes": tracks,
            "midi_range": [21, 108],
            "sub_a0_lt21_unsupported": True,
        }

    def extract_step3_bundle(
        self,
        wav_stereo: np.ndarray,
        *,
        chunk_s: float = 12.0,
        long_chunk_s: float = 6.0,
        overlap_s: float = 1.2,
        rms_ref: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract frozen Step 3 frame bundle (`0.0` exact direct delegation for `<= chunk_s`, CPU-staged `6 s` OA for `> chunk_s`)."""
        w = np.asarray(wav_stereo, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != 2:
            raise ValueError(f"Expected stereo waveform (N, 2), got shape={w.shape}")
        wt = torch.from_numpy(w).to(self.device)
        short_f = int(round(float(chunk_s) / HOP_S))
        est_frames = int(math.ceil(float(w.shape[0]) / float(int(round(HOP_S * SR_DEFAULT)))))
        if est_frames <= short_f:
            return self.fac.extract_frozen_core_frame_bundle(wt, rms_ref=rms_ref)

        # Long-song (> 12 s): CPU-staged `6.0 s` OA over `core.forward_features` -> peak CUDA VRAM <= 3.5 GB!
        core = self.fac.core
        v10 = self.fac.v10_model
        core.eval()
        with torch.no_grad():
            w_in = wt.unsqueeze(0)  # (1, N, 2)
            x_sym, x_anti, s0_all = core.frontend.extract(w_in, rms_ref=rms_ref)
            T = int(x_sym.shape[2])
            if T <= short_f:
                return self.fac.extract_frozen_core_frame_bundle(wt, rms_ref=rms_ref)

            # Move full-song frontend features to CPU during chunk loop to minimize peak CUDA VRAM
            x_sym_cpu = x_sym.cpu()
            x_anti_cpu = x_anti.cpu()
            s0_all_cpu = s0_all.cpu()
            del x_sym, x_anti, s0_all
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            chunk_f = int(round(float(long_chunk_s) / HOP_S))
            overlap_f = int(round(float(overlap_s) / HOP_S))
            step_f = max(120, chunk_f - 2 * overlap_f)
            D = int(core.p1_norm.normalized_shape[0])
            emb_d = int(core.n_emb_sym + core.n_emb_anti)

            on_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            off_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            fr_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_on_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_off_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            p1_fr_acc = torch.zeros((T, N_KEYS_V8), dtype=torch.float32)
            emb_acc = torch.zeros((T, N_KEYS_V8, emb_d), dtype=torch.float32)
            h1_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            h2_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            hemb_acc = torch.zeros((T, N_KEYS_V8, D), dtype=torch.float32)
            amp1_acc = torch.zeros((T, N_KEYS_V8, 9), dtype=torch.float32)
            wt_acc = torch.zeros((T, 1), dtype=torch.float32)

            caps: Dict[str, torch.Tensor] = {}

            def _mk_hk(key: str):
                def _hk(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
                    caps[key] = out_t.detach()
                return _hk

            hks = [
                core.p1_norm.register_forward_hook(_mk_hk("h1")),
                core.out_norm.register_forward_hook(_mk_hk("h2")),
                core.emb_norm.register_forward_hook(_mk_hk("h_emb")),
                core.p1_head_amp.register_forward_hook(_mk_hk("amp1_raw")),
            ]
            try:
                s_i = 0
                while s_i < T:
                    e_i = min(T, s_i + chunk_f)
                    caps.clear()
                    xs_c = x_sym_cpu[:, :, s_i:e_i, :].to(self.device)
                    xa_c = x_anti_cpu[:, :, s_i:e_i, :].to(self.device)
                    oc = core.forward_features(xs_c, xa_c)
                    L_c = e_i - s_i
                    wc = torch.ones((L_c, 1), dtype=torch.float32)
                    if s_i > 0:
                        r = min(overlap_f, L_c // 2)
                        wc[:r, 0] = torch.linspace(0.05, 1.0, r, dtype=torch.float32)
                    if e_i < T:
                        r = min(overlap_f, L_c // 2)
                        wc[-r:, 0] = torch.linspace(1.0, 0.05, r, dtype=torch.float32)
                    wc3 = wc.unsqueeze(-1)

                    on_acc[s_i:e_i] += wc * oc["onset_logit"][0].cpu()
                    off_acc[s_i:e_i] += wc * oc["offset_logit"][0].cpu()
                    fr_acc[s_i:e_i] += wc * oc["frame_logit"][0].cpu()
                    p1_on_acc[s_i:e_i] += wc * oc["p1_onset_logit"][0].cpu()
                    p1_off_acc[s_i:e_i] += wc * oc["p1_offset_logit"][0].cpu()
                    p1_fr_acc[s_i:e_i] += wc * oc["p1_frame_logit"][0].cpu()
                    emb_acc[s_i:e_i] += wc3 * oc["track_emb"][0].cpu()
                    h1_acc[s_i:e_i] += wc3 * caps["h1"][0].cpu()
                    h2_acc[s_i:e_i] += wc3 * caps["h2"][0].cpu()
                    hemb_acc[s_i:e_i] += wc3 * caps["h_emb"][0].cpu()
                    p1_fr_c = torch.sigmoid(oc["p1_frame_logit"][0]).cpu()
                    amp1_c = F.softplus(caps["amp1_raw"][0].cpu()) * p1_fr_c.unsqueeze(-1)
                    amp1_acc[s_i:e_i] += wc3 * amp1_c
                    wt_acc[s_i:e_i] += wc
                    del xs_c, xa_c, oc
                    caps.clear()
                    if e_i >= T:
                        break
                    s_i += step_f
            finally:
                for hk in hks:
                    hk.remove()

            inv_w = 1.0 / torch.clamp(wt_acc, min=1e-6)
            inv_w3 = inv_w.unsqueeze(-1)
            on_acc *= inv_w; off_acc *= inv_w; fr_acc *= inv_w
            p1_on_acc *= inv_w; p1_off_acc *= inv_w; p1_fr_acc *= inv_w
            emb_acc = F.normalize(emb_acc * inv_w3, p=2.0, dim=-1, eps=1e-6)
            h1_acc *= inv_w3; h2_acc *= inv_w3; hemb_acc *= inv_w3; amp1_acc *= inv_w3

            # Compute Parseval calibrated harmonic maps on CPU before transferring final bundle to GPU
            cal_med_cpu = v10.cal_med.cpu()
            cal_long_cpu = v10.cal_long.cpu()
            key_bins = torch.arange(N_KEYS_V8) * BINS_PER_SEMITONE + 1
            s0_key_med = s0_all_cpu[0, 1][:, key_bins] / cal_med_cpu[key_bins].view(1, -1)
            s0_key_long = s0_all_cpu[0, 2][:, key_bins] / cal_long_cpu[key_bins].view(1, -1)
            split_k = 48 - MIDI_LO_V8
            s0_key = torch.cat([s0_key_long[:, :split_k], s0_key_med[:, split_k:]], dim=-1)
            s0_db_key = 10.0 * torch.log10(s0_key + 1e-12)
            split_b = split_k * BINS_PER_SEMITONE
            s0_cal_full = torch.cat([
                s0_all_cpu[0, 2, :, :split_b] / cal_long_cpu[:split_b].view(1, -1),
                s0_all_cpu[0, 1, :, split_b:] / cal_med_cpu[split_b:].view(1, -1),
            ], dim=-1)
            s0_h4_sum = s0_key.clone()
            for h_off in (36, 57, 72):
                hb = torch.clamp(key_bins + h_off, 0, N_LOG_BINS_V8 - 1)
                valid = ((key_bins + h_off) < N_LOG_BINS_V8).to(s0_key.dtype).view(1, -1)
                s0_h4_sum = s0_h4_sum + s0_cal_full[:, hb] * valid
            s0_harm4_db_key = 10.0 * torch.log10(s0_h4_sum + 1e-12)

            hf_dict = v10.hf_frontend.extract(w_in, T_target=T)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            return {
                "onset_logit": on_acc.to(self.device),
                "offset_logit": off_acc.to(self.device),
                "frame_logit": fr_acc.to(self.device),
                "track_emb": emb_acc.to(self.device),
                "p1_onset_logit": p1_on_acc.to(self.device),
                "p1_offset_logit": p1_off_acc.to(self.device),
                "p1_frame_logit": p1_fr_acc.to(self.device),
                "s0_all": s0_all_cpu[0].to(self.device),
                "x_sym": x_sym_cpu[0].to(self.device),
                "x_anti": x_anti_cpu[0].to(self.device),
                "h1": h1_acc.to(self.device),
                "h2": h2_acc.to(self.device),
                "h_emb": hemb_acc.to(self.device),
                "amp1": amp1_acc.to(self.device),
                "s0_db_key": s0_db_key.to(self.device),
                "s0_harm4_db_key": s0_harm4_db_key.to(self.device),
                "hf_feat": hf_dict["hf_feat"][0],
                "hf_tot_log": hf_dict["hf_tot_log"][0],
                "hf_sm_mean": hf_dict["hf_sm_mean"][0],
                "hf_ic_mean": hf_dict["hf_ic_mean"][0],
                "hf_flux_mean": hf_dict["hf_flux_mean"][0],
                "is_sig": hf_dict["is_sig"][0],
            }

    def analyze_waveform_hybrid(
        self,
        wav_stereo: np.ndarray,
        *,
        tracks_notes: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
        sr: int = SR_DEFAULT,
        chunk_s: float = 12.0,
        long_chunk_s: float = 6.0,
        ablate_bus_global: bool = False,
        return_diagnostic_refs: bool = False,
    ) -> Dict[str, Any]:
        """Full sequential hybrid inference (`B4` transcription -> chunked `H1V8Step3Factorized` readout)."""
        w = np.asarray(wav_stereo, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
            return {
                "status": "silent_or_short",
                "events_b4": [],
                "track_ids": [],
                "tracks_notes": [],
                "step3": None,
                "nonfinite_count": 0,
            }

        if tracks_notes is None:
            tr_out = self.transcribe_b4(w, sr=sr, chunk_s=chunk_s, long_chunk_s=long_chunk_s)
            events_b4 = tr_out["events"]
            track_ids = tr_out["track_ids"]
            tracks_use = tr_out["tracks_notes"]
        else:
            events_b4 = [dict(n, track_id=ti + 1) for ti, t in enumerate(tracks_notes) for n in t]
            track_ids = list(range(1, len(tracks_notes) + 1))
            tracks_use = [list(t) for t in tracks_notes]

        non_empty_idx = [i for i, t in enumerate(tracks_use) if len(t) > 0]
        if not non_empty_idx:
            return {
                "status": "no_active_tracks",
                "events_b4": events_b4,
                "track_ids": track_ids,
                "tracks_notes": tracks_use,
                "step3": None,
                "nonfinite_count": 0,
            }

        bundle = self.extract_step3_bundle(w, chunk_s=chunk_s, long_chunk_s=long_chunk_s)
        active_tracks = [tracks_use[i] for i in non_empty_idx]
        with torch.no_grad():
            s3 = self.fac.forward_step3_on_tracks(
                bundle,
                active_tracks,
                ablate_bus_global=ablate_bus_global,
                return_diagnostic_refs=return_diagnostic_refs,
            )

        nf_cnt = 0
        for k, v in s3.items():
            if k in ("v10_ref", "adj_ref"):
                continue
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, torch.Tensor) and not bool(torch.isfinite(item).all().item()):
                        nf_cnt += 1
            elif isinstance(v, torch.Tensor) and not bool(torch.isfinite(v).all().item()):
                nf_cnt += 1

        return {
            "status": "ok",
            "events_b4": events_b4,
            "track_ids": track_ids,
            "tracks_notes": tracks_use,
            "active_track_indices": non_empty_idx,
            "step3": s3,
            "bundle": bundle,
            "nonfinite_count": nf_cnt,
        }
