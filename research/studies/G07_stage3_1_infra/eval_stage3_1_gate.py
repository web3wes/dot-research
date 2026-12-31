#!/usr/bin/env python3
"""Stage 3.1 Complete Verification & `D-E126-4` Two-Arm Closed-Loop Go/No-Go Runner.

Hard Custody & `D-E126-7` Compliance:
- Installs `offline_guard_v126.install_guard_v126()` at module top strictly BEFORE any study imports.
- Verifies byte-frozen champion `B4` pins (`41ab21a3...`, `a7dfc73d...`, `eb40b75e...`) BOTH pre- and post-run.
- Zero `G01..G06` dev/blind reads, zero `agent-sound-search/` or `stem-desk-host/` edits, zero GPU training.

Verification Blocks Emitted to `stage3_1_gate_results.json`:
  1. Frontend & Calibration Unit Invariants:
     - `rms_ref=None` bit-exact parity vs frozen `StereoSCMFrontendV31.extract` (`max_abs_diff == 0.0`).
     - Zero `MIDI 48` FFT-window step (`|s0_db(47) - s0_db(48)| < 0.25 dB` on equal-amplitude sines).
     - Exact `L <-> R` swap invariance (`max_note_diff == 0.0`, `min_swap_ari == 1.0`).
  2. `D-E126-5` Missing Offline Suites Baselines on Frozen `B4`:
     - `Offline_Undamped_CL_01_12` (verifies true positive late `+60..+120 ms` tail bias on frozen `B4`).
     - `Offline_M909_QuietBass_01_08` (verifies real Pass-0 quiet-bass misses on frozen `B4`).
     - `Offline_CoPan_SingleTrk_01_12` (`B4_default` vs `A1_m60` vs fixed `dual_pan_v126(use_merge=False)`).
     - `Offline_LongSong60s_01_04` (`4` full `60.0 s` multi-section songs through `TrackSceneBundle v1` stitcher).
     - Exact non-GT pitch-matched `bloom_null` counter (`count_bloom_null_exact`).
  3. Active-Range `byo_vst_indexer` Verification (`D-E126-3`):
     - `100` `TimGM6mb.sf2` patches (`>= 95%` deterministic cataloging) + `byo_patch_index_v3.npz` round-trip.
     - `5/5` physical control backends (`Ctrl_FlatVel`, `Ctrl_CC1_Orchestral`, `Ctrl_FreeRunPhase`,
       `Ctrl_BassOnly_Transpose`, `Ctrl_LongRelease_Undamped`).
     - Tier-1 local priority + Tier-2 advisory OOD trigger unit verification + sanitized OS `.vst3` discovery count.
  4. `D-E126-4` Two-Arm Closed-Loop External-Sensor Go/No-Go Gate:
     - **Arm A (Controlled Neighbor-Patch Mechanics)** on all `12` `Exp B3` clips (`OOQ_05..08` + `OOQ_01..04`
       + `R08..R11`) + `Offline_M909_QuietBass_01_08` (`8` real quiet-bass clips) + `22` safety nulls.
     - **Arm B (Adversarial Wrong-Family Patch + Mismatched Velocity Control)** on all `12` `Exp B3` clips.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import offline_guard_v126 as og126

og126.install_guard_v126()

_STUDIES = _THIS_DIR.parent
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V73_DIR = _STUDIES / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
_HYB_DIR = _STUDIES / "G06_B4_staged_hybrid"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (_V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR, _HYB_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.optimize import nnls
from scipy.signal import istft, stft
import torch

import byo_vst_indexer as bvi
import offline_suites_v8 as os8
import probe_b4_offline_hybrid as hyb
import sf2_real_lab_v4 as sfl
import track_scene_bundle as tsb
import v5_data_lab as v5d
import v6_data_lab as v6d
import v73_data_lab as v73d
from h1_v7_model import StereoHarmNetV7Universal
from stereo_frontend_v31 import HOP_S, MIDI_LO, SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


# =============================================================================
# 1. `D-E126-4` PHYSICS-GUARDED CLOSED-LOOP EXTERNAL-SENSOR SUBTRACTION ENGINE
# =============================================================================
def _stft_power_stereo(x: np.ndarray, sr: int = SR_DEFAULT, nperseg: int = 2048) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(freqs, Z_L, Z_R, P_tot)` for stereo audio `x`."""
    nov = (nperseg * 3) // 4
    freqs, _, ZL = stft(x[:, 0].astype(np.float64), fs=sr, nperseg=nperseg, noverlap=nov)
    _, _, ZR = stft(x[:, 1].astype(np.float64), fs=sr, nperseg=nperseg, noverlap=nov)
    P_tot = (np.abs(ZL) ** 2) + (np.abs(ZR) ** 2)
    return freqs, ZL, ZR, P_tot


def _smear_power_reverb(P: np.ndarray, dt_frame_s: float, tau_s: float = 0.28) -> np.ndarray:
    """Causal exponential power-domain reverb smear (approximates room/hall decay tails)."""
    alpha = math.exp(-dt_frame_s / max(0.04, float(tau_s)))
    out = np.zeros_like(P)
    # 1-pole causal IIR across time axis (axis=1)
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for t in range(P.shape[1]):
        acc = alpha * acc + (1.0 - alpha) * P[:, t]
        out[:, t] = acc
    return out


def _estimate_per_note_velocities(raw0: Dict[str, Any], ev0: Sequence[Dict[str, Any]], wav_mix: np.ndarray) -> List[int]:
    """Estimate per-note MIDI velocity from calibrated within-track `s0_db` (`F2` fix for flat `vel=88`)."""
    by_tid: Dict[int, List[float]] = {}
    note_dbs: List[float] = []
    for e in ev0:
        ac = tsb.compute_calibrated_note_acoustics(raw0, e, wav_mix, ev0)
        db = float(ac["acoustic_level_db"])
        note_dbs.append(db)
        by_tid.setdefault(int(e["track_id"]), []).append(db)
    med_by_tid = {tid: float(np.median(vals)) for tid, vals in by_tid.items()}
    vels: List[int] = []
    for e, db in zip(ev0, note_dbs):
        rel_db = db - med_by_tid[int(e["track_id"])]
        v = int(round(float(np.clip(88.0 + 2.4 * rel_db, 42.0, 118.0))))
        vels.append(v)
    return vels


def _build_smooth_tilt_bands(freqs: np.ndarray, edges_hz: Sequence[float]) -> List[np.ndarray]:
    """Smooth partition-of-unity cosine crossover bands (`sum_b w_b(f) == 1.0` everywhere)."""
    log_f = np.log2(np.maximum(freqs, 10.0))
    log_e = [math.log2(float(e)) for e in edges_hz]
    half_w = 0.28  # ~1/3 octave smooth cosine transition
    # Cumulative sigmoid-like cosine ramps from 0 -> 1 across each edge
    ramps = []
    for le in log_e:
        u = np.clip((log_f - (le - half_w)) / (2.0 * half_w), 0.0, 1.0)
        ramps.append(0.5 * (1.0 - np.cos(math.pi * u)))
    bands = [1.0 - ramps[0]]
    for i in range(len(ramps) - 1):
        bands.append(np.maximum(0.0, ramps[i] - ramps[i + 1]))
    bands.append(ramps[-1])
    return [b.astype(np.float64)[:, None] for b in bands]


def _principle8_local_energy_drop(
    M_res: np.ndarray,
    freqs: np.ndarray,
    dt_frame_s: float,
    cand_wav: np.ndarray,
    pitch_midi: int,
    onset_s: float,
    offset_s: float,
    sr: int = SR_DEFAULT,
    nperseg: int = 2048,
) -> float:
    """True two-sided Principle-8 Cut-Out: exact L2 residual energy reduction `cos^2(r_loc, c_loc)` across `H1..H4`.

    Unlike one-sided `max(0, r - alpha*c)`, true two-sided L2 penalizes candidate templates that
    over-predict absent harmonics (`H2..H4`) or mismatched envelopes (`D-E126-4`).
    """
    _, _, _, P_c = _stft_power_stereo(cand_wav, sr=sr, nperseg=nperseg)
    M_c = np.sqrt(np.maximum(P_c, 0.0))
    n_t = min(M_res.shape[1], M_c.shape[1])
    t0 = max(0, int(round(onset_s / dt_frame_s)))
    t1 = min(n_t, max(t0 + 2, int(round(min(offset_s, onset_s + 0.30) / dt_frame_s))))
    f0 = 440.0 * (2.0 ** ((float(pitch_midi) - 69.0) / 12.0))
    f_mask = np.zeros(len(freqs), dtype=bool)
    for h in (1, 2, 3, 4):
        fh = f0 * h
        if fh < 0.45 * sr:
            f_mask |= (freqs >= fh * 0.94) & (freqs <= fh * 1.06)
    if not np.any(f_mask) or t1 <= t0:
        return 0.0
    r_loc = M_res[f_mask, t0:t1]
    c_loc = M_c[f_mask, t0:t1]
    e_r = float(np.sum(r_loc * r_loc))
    e_c = float(np.sum(c_loc * c_loc))
    if e_r < 1e-12 or e_c < 1e-12:
        return 0.0
    dot_rc = float(np.sum(r_loc * c_loc))
    if dot_rc <= 0.0:
        return 0.0
    alpha = dot_rc / e_c
    err_after = float(np.sum((r_loc - alpha * c_loc) ** 2))
    return float((e_r - err_after) / e_r)


def run_closed_loop_d126_on_clip(
    model: StereoHarmNetV7Universal,
    val_bank: sfl.SF2Bank,
    wav_mix: np.ndarray,
    ev0: List[Dict[str, Any]],
    raw0: Dict[str, Any],
    track_patch_map: Dict[int, Tuple[int, float]],
    device: torch.device,
    *,
    sr: int = SR_DEFAULT,
    vel_corrupt_offset: int = 0,
    floor_pow: float = 0.0025,
    min_rms_ratio: float = 0.15,
    min_tonality: float = 0.42,
    min_pres_pm_ratio: float = 0.42,
    min_p8_drop: float = 0.34,
    min_res_conf: float = 0.78,
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Execute full `D-E126-4` physics-guarded closed-loop external-sensor recovery on one clip.

    Enforces ALL `D-E126-4` mathematical invariants + orphaned-overtone protection:
    1. Per-note Parseval `s0_db`-estimated velocity (plus optional adversarial `vel_corrupt_offset` for Arm B).
    2. Joint stereo `[PmL; PmR]` 4-band spectral-tilt-matched dry + 2-scale wet-tail (`tau=0.28 s` directional
       room + `tau=1.10 s` diffuse stereo hall, `[A-S31-N4]`) NNLS power fitting per stem
       (`min_{g>=0} || [PmL; PmR] - sum g_j [B_{j,L}; B_{j,R}] ||_F^2`), preventing both dimmer neighbor
       patches from leaving orphaned `H2..H4` overtones and Left-panned stems from stealing Right-channel power.
    3. Common-gain (Mid-Side / ILD-preserving) stereo mag-STFT subtraction with coupled
       `floor_pow = 0.0025 (-26 dB) < min_rms_ratio^2 (0.0225)`.
    4. Read-only `rms_ref = rms(x_mix)` external-reference frontend bypass (frozen `B4` weights).
    5. Global `rms_res / rms_mix >= min_rms_ratio` + `residual_tonality >= min_tonality` gate.
    6. Active-note body-overlap dedup (`[onset_s - 0.065, offset_s + 0.050]` on same pitch).
    7. Joint unaltered-mix (`raw0` Pass-2) + residual orphaned-overtone consistency guard (`EVIDENCE_PRESERVATION.md`):
       whenever `p_cand` sits on an upper harmonic (`+12, +19, +24, +28, +31`) of a subtracted active `ev0`
       note, requires calibrated Pass-2 unaltered-mix support (`p0_on2 >= 0.15` and `p0_fr2 >= 0.05`; and
       `p0_on2 >= 0.12` on non-upper-harmonic `p >= 48`) so orphaned harmonics of `ev0` are never hallucinated.
    8. Local harmonic-bin `Pres / Pm >= min_pres_pm_ratio` gate (`F1`) + true two-sided
       Principle-8 Energy-Reduction Verification Cut-Out (`rel_drop_2sided >= min_p8_drop`).
    """
    n_s = int(wav_mix.shape[0])
    dur_s = float(n_s) / float(sr)
    if not ev0 or raw0 is None:
        return list(ev0), {"triggered": False, "reason": "empty_pass0", "added": 0}

    rms_mix = float(raw0["rms_self"])
    if rms_mix <= 1e-10:
        return list(ev0), {"triggered": False, "reason": "zero_rms", "added": 0}

    # Step 1: Render per-track stereo stems with estimated per-note velocities
    vels0 = _estimate_per_note_velocities(raw0, ev0, wav_mix)
    pred_by_tid: Dict[int, List[Tuple[Dict[str, Any], int]]] = {}
    for e, v in zip(ev0, vels0):
        pred_by_tid.setdefault(int(e["track_id"]), []).append((e, v))

    nperseg = 2048
    hop_stft = nperseg // 4
    dt_frame_s = float(hop_stft) / float(sr)
    freqs, ZmL, ZmR, Pm = _stft_power_stereo(wav_mix, sr=sr, nperseg=nperseg)
    PmL = np.abs(ZmL) ** 2
    PmR = np.abs(ZmR) ** 2
    dry_bands = _build_smooth_tilt_bands(freqs, (300.0, 900.0, 2800.0))
    wet_bands = _build_smooth_tilt_bands(freqs, (1200.0,))

    stem_bases_L: List[np.ndarray] = []
    stem_bases_R: List[np.ndarray] = []
    for p_tid, ev_vel_list in sorted(pred_by_tid.items()):
        prog_u, pan_u = track_patch_map.get(p_tid, (val_bank.all_clean_progs[0], 0.0))
        nts = []
        for idx_n, (e, v_est) in enumerate(ev_vel_list):
            v_use = v_est
            if vel_corrupt_offset != 0:
                sign_c = 1 if (idx_n % 2 == 0) else -1
                v_use = int(np.clip(v_est + sign_c * vel_corrupt_offset, 25, 125))
            nts.append((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), v_use))
        st_w, _ = val_bank.render_track(
            prog=int(prog_u), notes=nts, dur_s=dur_s, sr=sr,
            track_pan=float(pan_u), key_pan_slope=0.0, detune_cents=0.0,
            gain_db=0.0, trem_hz=0.0, trem_depth=0.0, rng=rng,
        )
        _, ZkL, ZkR, _ = _stft_power_stereo(st_w[:n_s], sr=sr, nperseg=nperseg)
        nt_c = min(Pm.shape[1], ZkL.shape[1])
        PkL_al = np.zeros_like(PmL)
        PkR_al = np.zeros_like(PmR)
        PkL_al[:, :nt_c] = np.abs(ZkL[:, :nt_c]) ** 2
        PkR_al[:, :nt_c] = np.abs(ZkR[:, :nt_c]) ** 2
        # 4 smooth spectral-tilt dry bands + 2-scale wet tails (`tau=0.28s` directional room + `tau=1.10s` diffuse hall)
        for wb in dry_bands:
            stem_bases_L.append(PkL_al * wb)
            stem_bases_R.append(PkR_al * wb)
        PkL_early = _smear_power_reverb(PkL_al, dt_frame_s=dt_frame_s, tau_s=0.28)
        PkR_early = _smear_power_reverb(PkR_al, dt_frame_s=dt_frame_s, tau_s=0.28)
        for wb in wet_bands:
            stem_bases_L.append(PkL_early * wb)
            stem_bases_R.append(PkR_early * wb)
        Pk_diff_hall = _smear_power_reverb(0.5 * (PkL_al + PkR_al), dt_frame_s=dt_frame_s, tau_s=1.10)
        for wb in wet_bands:
            stem_bases_L.append(Pk_diff_hall * wb)
            stem_bases_R.append(Pk_diff_hall * wb)

    if not stem_bases_L:
        return list(ev0), {"triggered": False, "reason": "no_stems", "added": 0}

    # Step 2: Joint stereo `[PmL; PmR]` multi-band tilt + 2-scale wet-tail NNLS power fitting
    # (`min_{g>=0} || [PmL; PmR] - sum g_j [B_{j,L}; B_{j,R}] ||_F^2`): prevents cross-channel power stealing!
    f_fit = (freqs >= 25.0) & (freqs <= 12000.0)
    A_mat = np.stack(
        [np.concatenate([BL[f_fit].reshape(-1), BR[f_fit].reshape(-1)]) for BL, BR in zip(stem_bases_L, stem_bases_R)],
        axis=1,
    )
    y_vec = np.concatenate([PmL[f_fit].reshape(-1), PmR[f_fit].reshape(-1)])
    sc_y = float(np.max(y_vec)) + 1e-18
    gains_nnls, _ = nnls(A_mat / sc_y, y_vec / sc_y)
    P_rend = np.zeros_like(Pm)
    for g_j, BL, BR in zip(gains_nnls, stem_bases_L, stem_bases_R):
        if g_j > 0.0:
            P_rend += float(g_j) * (BL + BR)

    # Step 3: Common-gain (Mid-Side / ILD-preserving) stereo mag-STFT subtraction (`floor_pow < min_rms_ratio^2`)
    assert floor_pow < (min_rms_ratio ** 2), "Coupled floor_pow < min_rms_ratio^2 violated!"
    P_res = np.maximum(Pm - 0.92 * P_rend, floor_pow * Pm)
    gain_common = np.sqrt(P_res / np.maximum(Pm, 1e-18))
    _, yL = istft(ZmL * gain_common, fs=sr, nperseg=nperseg, noverlap=nperseg - hop_stft)
    _, yR = istft(ZmR * gain_common, fs=sr, nperseg=nperseg, noverlap=nperseg - hop_stft)
    n_out = min(n_s, len(yL), len(yR))
    x_res = np.zeros((n_s, 2), dtype=np.float32)
    x_res[:n_out, 0] = yL[:n_out].astype(np.float32)
    x_res[:n_out, 1] = yR[:n_out].astype(np.float32)

    rms_res = math.sqrt(0.5 * (float(np.mean(x_res[:, 0].astype(np.float64) ** 2)) + float(np.mean(x_res[:, 1].astype(np.float64) ** 2))))
    rms_ratio = rms_res / max(rms_mix, 1e-10)

    # Residual tonality (1 - spectral flatness on 40..8000 Hz)
    f_ton = (freqs >= 40.0) & (freqs <= 8000.0)
    psd_r = np.mean(P_res[f_ton], axis=1) + 1e-18
    tonality = float(np.clip(1.0 - math.exp(float(np.mean(np.log(psd_r)))) / float(np.mean(psd_r)), 0.0, 1.0))

    diag: Dict[str, Any] = {
        "rms_ratio": round(rms_ratio, 4),
        "tonality": round(tonality, 4),
        "n_raw_res_ev": 0,
        "rej_conf": 0,
        "rej_body_dedup": 0,
        "rej_orphan_overtone": 0,
        "rej_pres_pm": 0,
        "rej_harm_energy": 0,
        "rej_p8_cutout": 0,
        "added": 0,
    }
    if rms_ratio < min_rms_ratio or tonality < min_tonality:
        diag["triggered"] = False
        diag["reason"] = "rms_or_tonality_gate"
        return list(ev0), diag

    # Step 4: Frozen B4 inference on `x_res` with true external-reference `rms_ref = rms_mix` bypass!
    raw_res = tsb.extract_b4_chunk_tensors(model, x_res, device=device, sr=sr, rms_ref=rms_mix)
    ev_res, _ = tsb.decode_chunk_events_b4(raw_res)
    diag["triggered"] = True
    diag["n_raw_res_ev"] = len(ev_res)

    M_res = np.sqrt(np.maximum(P_res, 0.0))
    mean_pm_frame = float(np.mean(np.sum(Pm[f_fit], axis=0))) + 1e-18
    on0_p2 = 1.0 / (1.0 + np.exp(-np.clip(raw0["on2_logit"], -30.0, 30.0)))
    fr0_p2 = 1.0 / (1.0 + np.exp(-np.clip(raw0["fr2_logit"], -30.0, 30.0)))
    T0_f = int(on0_p2.shape[0])

    ev_merged = list(ev0)
    p8_prog = int(val_bank.role_to_progs["piano_keys"][0])
    p8_bass_prog = int(val_bank.role_to_progs["bass"][0])

    for er in ev_res:
        conf_c = float(er.get("conf", 0.0))
        p_cand = int(er["pitch_midi"])
        on_c = float(er["onset_s"])
        off_c = float(er["offset_s"])
        dur_c = off_c - on_c

        if conf_c < min_res_conf or (dur_c < 0.14 and conf_c < 0.85):
            diag["rej_conf"] += 1
            continue

        # Guard A: Active-Note Body-Overlap Dedup (`F1`: blocks mid-note re-triggers on sustained notes!)
        body_dup = any(
            int(e0["pitch_midi"]) == p_cand
            and (float(e0["onset_s"]) - 0.065) <= on_c <= (float(e0["offset_s"]) + 0.050)
            for e0 in ev0
        )
        if body_dup:
            diag["rej_body_dedup"] += 1
            continue

        # Guard B: Joint Unaltered-Mix (`raw0` Pass-2) + Residual Orphaned-Overtone Consistency Guard!
        # When subtraction removes a lower `ev0` note's fundamental using a mismatched patch, its
        # unsubtracted upper harmonics (`+12, +19, +24, +28`) look orphaned in `x_res` even though
        # unaltered-mix `B4` Pass-2 (`H_cast_other`-aware) explicitly suppressed them (`p0_on2 < 0.15`
        # or `p0_fr2 < 0.05`). Using Pass-2 (NOT raw Pass-1) preserves `B4`'s harmonic-ghost rejection!
        f_on = max(0, min(T0_f - 1, int(round(on_c / HOP_S))))
        ki = max(0, min(on0_p2.shape[1] - 1, p_cand - MIDI_LO))
        w0_f = max(0, f_on - 3)
        w1_f = min(T0_f, f_on + 4)
        p0_on2 = float(np.max(on0_p2[w0_f:w1_f, ki]))
        p0_fr2 = float(np.max(fr0_p2[f_on : min(T0_f, f_on + 10), ki]))
        p0_support = p0_on2

        is_upper_harm_of_ev0 = any(
            (p_cand - int(e0["pitch_midi"])) in (12, 19, 24, 28, 31)
            and (float(e0["onset_s"]) - 0.08) <= on_c <= (float(e0["offset_s"]) + 0.15)
            for e0 in ev0
        )
        if is_upper_harm_of_ev0 and (p0_on2 < 0.15 or p0_fr2 < 0.05):
            diag["rej_orphan_overtone"] += 1
            continue
        if (not is_upper_harm_of_ev0) and p_cand >= 48 and p0_on2 < 0.12:
            diag["rej_orphan_overtone"] += 1
            continue

        # Guard C: Local Harmonic-Bin `Pres / Pm` Survival Ratio (`F1`: blocks -26 dB -> log_s0=0.354 floor ghosts!)
        t0_f = max(0, int(round(on_c / dt_frame_s)))
        t1_f = min(Pm.shape[1], max(t0_f + 2, int(round(min(off_c, on_c + 0.18) / dt_frame_s))))
        f0_hz = 440.0 * (2.0 ** ((float(p_cand) - 69.0) / 12.0))
        h_mask = np.zeros(len(freqs), dtype=bool)
        for h in (1, 2):
            fh = f0_hz * h
            if fh < 0.45 * sr:
                h_mask |= (freqs >= fh * 0.95) & (freqs <= fh * 1.05)
        if not np.any(h_mask) or t1_f <= t0_f:
            diag["rej_pres_pm"] += 1
            continue
        p_res_h = float(np.sum(P_res[h_mask, t0_f:t1_f]))
        p_mix_h = float(np.sum(Pm[h_mask, t0_f:t1_f]))
        pres_pm_ratio = p_res_h / max(p_mix_h, 1e-18)
        if pres_pm_ratio < min_pres_pm_ratio:
            diag["rej_pres_pm"] += 1
            continue
        mean_h_pow = p_res_h / max(1, t1_f - t0_f)
        if (mean_h_pow / mean_pm_frame) < 1.5e-3:
            diag["rej_harm_energy"] += 1
            continue

        # Guard D: True Two-Sided Principle-8 Energy-Reduction Verification Cut-Out (`D-E126-4`)
        prog_ver = p8_bass_prog if p_cand < 48 else p8_prog
        cand_w, _ = val_bank.render_track(
            prog=prog_ver,
            notes=[(p_cand, on_c, max(on_c + 0.08, off_c), 84)],
            dur_s=dur_s, sr=sr, track_pan=0.0, key_pan_slope=0.0,
            detune_cents=0.0, gain_db=0.0, trem_hz=0.0, trem_depth=0.0, rng=rng,
        )
        rel_drop = _principle8_local_energy_drop(M_res, freqs, dt_frame_s, cand_w[:n_s], p_cand, on_c, off_c, sr=sr, nperseg=nperseg)
        if rel_drop < min_p8_drop:
            diag["rej_p8_cutout"] += 1
            continue

        ev_add = dict(
            er,
            provenance="external_residual_recovered",
            p8_rel_drop=round(rel_drop, 4),
            pres_pm=round(pres_pm_ratio, 4),
            p0_support=round(p0_support, 4),
        )
        ev_merged.append(ev_add)
        diag["added"] += 1

    ev_merged.sort(key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"])))
    return ev_merged, diag


# =============================================================================
# 2. MAIN STAGE 3.1 VERIFICATION RUNNER
# =============================================================================
def _score_list(items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    m50s, offs, aris, k_hats = [], [], [], []
    off_abs, off_sgn = [], []
    ex_k = k_den = 0
    qb_tp = qb_gt = 0
    for it, ev in zip(items, preds):
        gt = it["gt"]
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        m50s.append(f50); offs.append(foff)
        m_gt = {gi for gi, _ in p50}
        for gi, pi in p50:
            err_ms = (float(ev[pi]["offset_s"]) - float(gt[gi]["offset_s"])) * 1000.0
            off_abs.append(abs(err_ms)); off_sgn.append(err_ms)
        for gi, g in enumerate(gt):
            if g.get("is_quiet_bass", False):
                qb_gt += 1
                if gi in m_gt:
                    qb_tp += 1
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        k_hats.append(k_hat)
        if k_gt >= 1:
            k_den += 1
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev, p50)
            if a is not None:
                aris.append(a)
    return {
        "n": len(items),
        "m50": round(float(np.mean(m50s)), 4) if m50s else 0.0,
        "off50": round(float(np.mean(offs)), 4) if offs else 0.0,
        "off_abs_ms": round(float(np.median(off_abs)), 2) if off_abs else 0.0,
        "off_sgn_ms": round(float(np.median(off_sgn)), 2) if off_sgn else 0.0,
        "ari": round(float(np.mean(aris)), 4) if aris else None,
        "mean_k_hat": round(float(np.mean(k_hats)), 3) if k_hats else 0.0,
        "exact_k": f"{ex_k}/{k_den}",
        "quiet_bass_rec": round(qb_tp / max(1, qb_gt), 4) if qb_gt > 0 else None,
        "quiet_bass_tp_gt": f"{qb_tp}/{qb_gt}" if qb_gt > 0 else None,
    }


def main() -> int:
    t0 = time.perf_counter()
    pre_shas = og126.verify_frozen_b4()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STAGE 3.1] Device={dev} | Frozen B4 PRE verified: { {k: v[:8] for k, v in pre_shas.items()} }", flush=True)

    ck74 = torch.load(str(_V74_DIR / "h1_v74_d256_best.pt"), map_location=dev, weights_only=False)
    m74 = StereoHarmNetV7Universal(d_model=int(ck74["d_model"]), n_heads=int(ck74["n_heads"])).to(dev).eval()
    m74.load_state_dict(ck74["model_state"])
    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)

    # --- BLOCK 1: FRONTEND BIT-EXACT PARITY & ZERO `MIDI 48` FFT STEP ---
    print("\n=== BLOCK 1: FRONTEND BIT-EXACT PARITY & MIDI-48 CALIBRATION INVARIANTS ===", flush=True)
    rng_u = np.random.default_rng(3101)
    test_w = (0.15 * rng_u.standard_normal((SR_DEFAULT * 2, 2))).astype(np.float32)
    with torch.no_grad():
        wt = torch.from_numpy(test_w).unsqueeze(0).to(dev)
        xs_ref, xa_ref, s0_ref = m74.frontend.extract(wt)
        xs_new, xa_new, s0_new = tsb.extract_frontend_with_rms_ref(m74.frontend, wt, rms_ref=None)
        max_diff_xs = float(torch.max(torch.abs(xs_ref - xs_new)).item())
        max_diff_xa = float(torch.max(torch.abs(xa_ref - xa_new)).item())
        max_diff_s0 = float(torch.max(torch.abs(s0_ref - s0_new)).item())

    # Equal-amplitude (`A = 0.20`, true `A^2 = -13.98 dB`) sine sweep across full MIDI 21..96 (`[M-S31-B2]`)
    t_sin = np.arange(SR_DEFAULT * 2, dtype=np.float64) / float(SR_DEFAULT)
    true_sin_db = 10.0 * math.log10(0.20 ** 2)  # -13.9794 dB
    sine_dbs: Dict[int, float] = {}
    for mp in (21, 28, 36, 46, 47, 48, 49, 60, 72, 84, 96):
        f_mp = 440.0 * (2.0 ** ((float(mp) - 69.0) / 12.0))
        sig = (0.20 * np.sin(2.0 * math.pi * f_mp * t_sin)).astype(np.float32)
        st_s = np.stack([sig, sig], axis=1)
        r_s = tsb.extract_b4_chunk_tensors(m74, st_s, device=dev, sr=SR_DEFAULT)
        ev_fake = {"pitch_midi": mp, "onset_s": 0.40, "offset_s": 1.20, "track_id": 1}
        ac_s = tsb.compute_calibrated_note_acoustics(r_s, ev_fake, st_s, [ev_fake])
        sine_dbs[mp] = ac_s["acoustic_level_db"]
    midi48_step_db = round(abs(sine_dbs[48] - sine_dbs[47]), 3)
    full_range_max_err_db = round(max(abs(v - true_sin_db) for v in sine_dbs.values()), 3)

    # Synthetic `+-65 ct` (6 Hz vibrato) pitch-bend extraction unit test (`[Mu-S31-B4]`)
    f_vib_0 = 440.0  # MIDI 69 (A4)
    inst_f = f_vib_0 * (2.0 ** ((65.0 * np.sin(2.0 * math.pi * 6.0 * t_sin)) / 1200.0))
    phi_vib = 2.0 * math.pi * np.cumsum(inst_f) / float(SR_DEFAULT)
    sig_vib = (0.20 * np.sin(phi_vib)).astype(np.float32)
    st_vib = np.stack([sig_vib, sig_vib], axis=1)
    r_vib = tsb.extract_b4_chunk_tensors(m74, st_vib, device=dev, sr=SR_DEFAULT)
    ev_vib = {"pitch_midi": 69, "onset_s": 0.30, "offset_s": 1.50, "track_id": 1}
    ac_vib = tsb.compute_calibrated_note_acoustics(r_vib, ev_vib, st_vib, [ev_vib])
    vib_curve = ac_vib["f0_bend_cents_curve"]
    vib_peak_ct = round(max((abs(c) for _, c in vib_curve), default=0.0), 2)
    vib_pass = bool(len(vib_curve) >= 8 and 50.0 <= vib_peak_ct <= 80.0)

    block1 = {
        "rms_ref_none_max_abs_diff": {"xs": max_diff_xs, "xa": max_diff_xa, "s0": max_diff_s0},
        "bit_exact_parity_pass": bool(max_diff_xs == 0.0 and max_diff_xa == 0.0 and max_diff_s0 == 0.0),
        "true_sine_db": round(true_sin_db, 2),
        "sine_s0_db_21_96": sine_dbs,
        "midi48_step_abs_db": midi48_step_db,
        "full_range_max_err_db": full_range_max_err_db,
        "midi48_step_pass": bool(midi48_step_db < 0.25 and full_range_max_err_db < 0.25),
        "f0_vibrato_65ct_unit_test": {
            "n_points": len(vib_curve),
            "peak_abs_cents": vib_peak_ct,
            "pass": vib_pass,
        },
    }
    print(f"  Block 1: {json.dumps(block1)}", flush=True)

    # --- BLOCK 2: `D-E126-5` MISSING OFFLINE SUITES & 60s CROSS-CHUNK STITCHING ---
    print("\n=== BLOCK 2: D-E126-5 MISSING OFFLINE SUITES & 60s CROSS-CHUNK STITCHING ===", flush=True)
    s_ucl = os8.build_offline_undamped_cl_suite(val_bank)
    s_m909 = os8.build_offline_m909_quiet_bass_suite(val_bank)
    s_cpst = os8.build_offline_copan_singletrk_suite(val_bank)
    s_ls60 = os8.build_offline_long_song_60s_suite(val_bank)

    # Frozen B4 baseline on Undamped C_L (12) & M9_09 QuietBass (8)
    ucl_preds = [tsb.decode_chunk_events_b4(tsb.extract_b4_chunk_tensors(m74, it["wav"], dev))[0] for it in s_ucl]
    ucl_sc = _score_list(s_ucl, ucl_preds)
    m909_raws = [tsb.extract_b4_chunk_tensors(m74, it["wav"], dev) for it in s_m909]
    m909_preds = [tsb.decode_chunk_events_b4(r)[0] for r in m909_raws]
    m909_sc = _score_list(s_m909, m909_preds)

    # Co-panned (6) vs Single-Track 2-Hand (6): compare B4_default vs A1_m60 vs fixed dual_pan_v126(use_merge=False)
    cpst_raws = [tsb.extract_b4_chunk_tensors(m74, it["wav"], dev) for it in s_cpst]
    cp_items, st_items = s_cpst[:6], s_cpst[6:]
    cp_raws, st_raws = cpst_raws[:6], cpst_raws[6:]
    cpst_comp: Dict[str, Any] = {}
    for lbl, kw in (
        ("B4_default", {"clust_mode": "standard", "merge_cos_thr": 0.72}),
        ("A1_m60", {"clust_mode": "standard", "merge_cos_thr": 0.60}),
        ("dual_pan_v126_m65", {"clust_mode": "dual_pan_v126", "merge_cos_thr": 0.65}),
    ):
        cp_pr = [tsb.decode_chunk_events_b4(r, **kw)[0] for r in cp_raws]
        st_pr = [tsb.decode_chunk_events_b4(r, **kw)[0] for r in st_raws]
        cpst_comp[lbl] = {"copan_2trk": _score_list(cp_items, cp_pr), "single_2hand": _score_list(st_items, st_pr)}

    # Exact L<->R swap invariance check on fixed `dual_pan_v126` (2 clips)
    swap_max_dt, swap_min_ari = 0.0, 1.0
    for it in cp_items[:2]:
        ev_o, _ = tsb.decode_chunk_events_b4(tsb.extract_b4_chunk_tensors(m74, it["wav"], dev), clust_mode="dual_pan_v126", merge_cos_thr=0.65)
        ev_s, _ = tsb.decode_chunk_events_b4(tsb.extract_b4_chunk_tensors(m74, it["wav"][:, ::-1].copy(), dev), clust_mode="dual_pan_v126", merge_cos_thr=0.65)
        assert len(ev_o) == len(ev_s)
        for a, b in zip(ev_o, ev_s):
            assert a["pitch_midi"] == b["pitch_midi"]
            swap_max_dt = max(swap_max_dt, abs(a["onset_s"] - b["onset_s"]), abs(a["offset_s"] - b["offset_s"]))
        a_sw = _ari_from_pairs(ev_o, ev_s, [(i, i) for i in range(len(ev_o))])
        if a_sw is not None:
            swap_min_ari = min(swap_min_ari, float(a_sw))

    # Full `60.0 s` Cross-Chunk Track Stitching via `emit_track_scene_bundle`
    ls60_preds = []
    ls60_reentry_ok = 0
    ls60_bundles_meta = []
    for it in s_ls60:
        bundle, ev_st = tsb.emit_track_scene_bundle(m74, it["wav"], dev, audio_path=it["clip_id"], sr=SR_DEFAULT, b4_shas=pre_shas)
        ls60_preds.append(ev_st)
        # Check bass (GT track_id=1) re-entry consistency between S0-S1 [0..30s] and S3 [45..60s]!
        _, _, p50 = _greedy_match_f1(it["gt"], ev_st, 0.050, False)
        early_tids = [int(ev_st[pi]["track_id"]) for gi, pi in p50 if int(it["gt"][gi]["track_id"]) == 1 and float(it["gt"][gi]["onset_s"]) < 30.0]
        late_tids = [int(ev_st[pi]["track_id"]) for gi, pi in p50 if int(it["gt"][gi]["track_id"]) == 1 and float(it["gt"][gi]["onset_s"]) >= 45.0]
        same_reentry = False
        if early_tids and late_tids:
            maj_e = max(set(early_tids), key=early_tids.count)
            maj_l = max(set(late_tids), key=late_tids.count)
            same_reentry = bool(maj_e == maj_l)
            if same_reentry:
                ls60_reentry_ok += 1
        ls60_bundles_meta.append({
            "clip_id": it["clip_id"],
            "n_chunks": bundle["n_chunks"],
            "k_hat": len(bundle["tracks"]),
            "k_gt": it["k_gt"],
            "n_notes": len(ev_st),
            "bass_reentry_same_tid": same_reentry,
        })
    ls60_sc = _score_list(s_ls60, ls60_preds)

    # Exact non-GT pitch-matched bloom_null verification (`D-E126-5(d)`)
    v73_extra = v73d.build_v73_extra_unseen_suites(val_bank, sr=SR_DEFAULT)
    bloom_exact_fp = sum(
        os8.count_bloom_null_exact(tsb.decode_chunk_events_b4(tsb.extract_b4_chunk_tensors(m74, it["wav"], dev))[0], it["gt"])
        for it in v73_extra["bloom_null"]
    )
    block2 = {
        "offline_undamped_cl": ucl_sc,
        "offline_m909_quiet_bass": m909_sc,
        "offline_copan_singletrk": cpst_comp,
        "dual_pan_v126_swap": {"max_note_diff": swap_max_dt, "min_swap_ari": swap_min_ari},
        "offline_long_song_60s": {"summary": ls60_sc, "bass_reentry_preserved": f"{ls60_reentry_ok}/{len(s_ls60)}", "per_song": ls60_bundles_meta},
        "bloom_null_exact_non_gt_fp": int(bloom_exact_fp),
    }
    print(f"  Undamped C_L: Off50={ucl_sc['off50']} OffAbs={ucl_sc['off_abs_ms']}ms OffSgn={ucl_sc['off_sgn_ms']:+.1f}ms", flush=True)
    print(f"  M909 QuietBass: M50={m909_sc['m50']} QB_Rec={m909_sc['quiet_bass_rec']} ({m909_sc['quiet_bass_tp_gt']})", flush=True)
    print(f"  LongSong60s: M50={ls60_sc['m50']} ARI={ls60_sc['ari']} ExK={ls60_sc['exact_k']} Reentry={ls60_reentry_ok}/{len(s_ls60)}", flush=True)
    print(f"  CoPan/SingleTrk: {json.dumps(cpst_comp)}", flush=True)
    print(f"  Exact BloomNull FP: {bloom_exact_fp}", flush=True)

    # --- BLOCK 3: ACTIVE-RANGE USER-FIRST `byo_vst_indexer` VERIFICATION ---
    print("\n=== BLOCK 3: ACTIVE-RANGE USER-FIRST BYO-VST INDEXER VERIFICATION ===", flush=True)
    indexer = bvi.BYOInstrumentIndexer()
    sf2_be = bvi.SF2InstrumentBackend(val_bank, label="timgm6mb_local")
    cat_sf2 = indexer.build_catalog(sf2_be, tier="user_local")
    ctrl_be = bvi.SyntheticControlBackend()
    cat_ctrl = indexer.build_catalog(ctrl_be, tier="shared_ref")

    # Save & verify round-trip serialization (`byo_patch_index_v3.npz` + `_meta.json`)
    npz_p = _THIS_DIR / "byo_patch_index_v3_timgm.npz"
    meta_p = _THIS_DIR / "byo_patch_index_v3_timgm_meta.json"
    indexer.save_catalog(cat_sf2, npz_p, meta_p)
    rt_npz = np.load(str(npz_p))
    rt_ok = bool(
        rt_npz["vec_acoustic_36"].shape == cat_sf2["vectors"].shape
        and rt_npz["mean_36"].shape == (36,)
        and rt_npz["std_36"].shape == (36,)
    )

    # Real-bank `TimGM6mb` non-vacuous physics assertions (`[Mu-S31-B1..B2]`, `[M-S31-B1, B3]`, `[A-S31-B1..B2]`)
    sf2_by_id = {m["preset_id"]: m for m in cat_sf2["metas"]}
    n_vel_id = sum(1 for m in cat_sf2["metas"] if m["vel_identifiable"])
    n_poly = sum(1 for m in cat_sf2["metas"] if not m["is_monophonic"])
    n_transp_nz = sum(1 for m in cat_sf2["metas"] if m["transpose_st"] != 0)
    concert_ids = ("0", "7", "27", "56", "60", "66", "68")
    concert_all_zero = all(sf2_by_id[cid]["transpose_st"] == 0 for cid in concert_ids if cid in sf2_by_id)
    p0 = sf2_by_id["0"]
    # Standardized pairwise off-diagonal cosine spread (`[M-S31-B3]`)
    V1 = cat_sf2["vectors"]
    G1 = np.matmul(V1, V1.T)
    triu_cos = G1[np.triu_indices(V1.shape[0], k=1)]
    cos_q = [round(float(x), 4) for x in np.percentile(triu_cos, [0, 25, 50, 75, 95, 100])]
    timgm_physics_checks = {
        "prog0_polyphonic_and_vel_ge_8db": bool((not p0["is_monophonic"]) and p0["vel_identifiable"] and p0["vel_range_db"] >= 8.0),
        "bank_vel_identifiable_ge_80": bool(n_vel_id >= 80),
        "bank_polyphonic_ge_80": bool(n_poly >= 80),
        "concert_pitch_progs_zero_transpose": bool(concert_all_zero),
        "standardized_cos_spread_ok": bool(abs(cos_q[2]) < 0.25 and cos_q[0] < -0.50),
    }

    # Verify all 5/5 physical controls!
    ctrl_by_id = {m["preset_id"]: m for m in cat_ctrl["metas"]}
    ctrl_checks = {
        "flat_vel_flagged": bool(ctrl_by_id["Ctrl_FlatVel"]["vel_identifiable"] is False and ctrl_by_id["Ctrl_FlatVel"]["vel_range_db"] < 1.5),
        "cc1_orchestral_flagged": bool(ctrl_by_id["Ctrl_CC1_Orchestral"]["vel_identifiable"] is False and ctrl_by_id["Ctrl_CC1_Orchestral"]["cc1_responsive"] is True),
        "free_run_phase_flagged": bool(ctrl_by_id["Ctrl_FreeRunPhase"]["phase_locked"] is False and ctrl_by_id["Ctrl_FreeRunPhase"]["repeat_spec_err"] < 0.05),
        "bass_only_range_and_transpose": bool(ctrl_by_id["Ctrl_BassOnly_Transpose"]["active_pitch_range"][1] <= 52 and ctrl_by_id["Ctrl_BassOnly_Transpose"]["transpose_st"] == -12),
        "long_release_rt30": bool(ctrl_by_id["Ctrl_LongRelease_Undamped"]["adsr"]["release_rt30_ms"] >= 400.0),
    }

    # Verify Tier-1 Priority 1 vs Tier-2 Advisory OOD trigger under DOCUMENTED DEFAULTS (`ood_cos_thr=0.85, advisory_margin=0.06`!)
    q_in = cat_sf2["raw_vectors"][0]
    r_in = indexer.retrieve_tier1_first(q_in, cat_sf2, cat_ctrl)
    q_ood = cat_ctrl["raw_vectors"][4]
    r_ood = indexer.retrieve_tier1_first(q_ood, cat_sf2, cat_ctrl)
    tier_checks = {
        "in_domain_uses_tier1_no_advisory": bool(r_in["selected_tier"] == "user_local" and r_in["tier2_advisory"] is None),
        "ood_keeps_tier1_primary_adds_advisory_default_thr": bool(
            r_ood["selected_tier"] == "user_local"
            and r_ood["ood_triggered"] is True
            and r_ood["tier2_advisory"] is not None
            and r_ood["tier2_advisory"]["never_supersedes_tier1"] is True
        ),
        "ood_primary_cos": r_ood["primary_match"]["cos"],
        "ood_advisory_cos": r_ood["tier2_advisory"]["cos"] if r_ood["tier2_advisory"] else None,
    }
    vst3_disc = bvi.GenericVST3Discovery.discover_sanitized_summary()
    block3 = {
        "timgm_catalog": {
            "n_attempted": cat_sf2["n_attempted"],
            "n_cataloged": cat_sf2["n_cataloged"],
            "n_failed": cat_sf2["n_failed"],
            "coverage_pct": round(100.0 * cat_sf2["n_cataloged"] / max(1, cat_sf2["n_attempted"]), 2),
            "roundtrip_ok": rt_ok,
            "n_vel_identifiable": n_vel_id,
            "n_polyphonic": n_poly,
            "n_transpose_nonzero": n_transp_nz,
            "prog0_vel_range_db": p0["vel_range_db"],
            "prog0_is_monophonic": p0["is_monophonic"],
            "pairwise_cos_quantiles_0_25_50_75_95_100": cos_q,
        },
        "timgm_physics_checks": timgm_physics_checks,
        "timgm_physics_all_pass": bool(all(timgm_physics_checks.values())),
        "physical_controls_5_of_5": ctrl_checks,
        "physical_controls_all_pass": bool(all(ctrl_checks.values())),
        "physical_controls_metrics": ctrl_by_id,
        "tier1_priority_checks": tier_checks,
        "os_vst3_discovery_sanitized": vst3_disc,
    }
    print(
        f"  BYO Indexer: {cat_sf2['n_cataloged']}/{cat_sf2['n_attempted']} cataloged | "
        f"vel_id={n_vel_id}/100 poly={n_poly}/100 transp_nz={n_transp_nz}/100 p0_vr={p0['vel_range_db']}dB | "
        f"timgm_phys={block3['timgm_physics_all_pass']} ({timgm_physics_checks}) | "
        f"5/5 controls={block3['physical_controls_all_pass']} | Tier1={tier_checks} | OS VST3={vst3_disc['n_vst3_bundles_discovered']}",
        flush=True,
    )

    # --- BLOCK 4: `D-E126-4` TWO-ARM CLOSED-LOOP GO/NO-GO PROBE ---
    print("\n=== BLOCK 4: D-E126-4 TWO-ARM CLOSED-LOOP EXTERNAL-SENSOR GO/NO-GO ===", flush=True)
    # Build exact 12 Exp B3 clips (`OOQ_01..08` + `R08..R11`) + 8 new `M909_QuietBass` + 22 safety nulls
    s_ooq = hyb.build_offline_oct_quiet_suite(val_bank)
    s_r24 = sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R")
    b3_12_clips = list(s_ooq) + [it for it in s_r24 if it.get("k_gt", 0) >= 3][:4]

    e24 = v5d.build_unseen_e_suite(val_bank, sr=SR_DEFAULT)
    v6_suites = v6d.build_v6_unseen_stress_suites(val_bank, sr=SR_DEFAULT)
    nulls_raw = {
        "rest": [it for it in e24 if it["group"] == "rest_ctrl"],
        "noise": v6_suites["noise_null"],
        "bloom": v73_extra["bloom_null"],
        "oct": v73_extra["oct_null"],
    }

    rng_cl = np.random.default_rng(12604)
    all_roles = list(val_bank.role_to_progs.keys())

    def _eval_cl_arm(clips: Sequence[Dict[str, Any]], mode: str) -> Dict[str, Any]:
        """mode in {'arm_a_neighbor', 'arm_b_adversarial'}."""
        base_m50, cl_m50 = [], []
        tp0_tot = fp0_tot = tp1_tot = fp1_tot = gt_tot = 0
        qb_tp0 = qb_tp1 = qb_gt = 0
        per_clip = []
        for it in clips:
            wav, gt = it["wav"], it["gt"]
            raw0 = tsb.extract_b4_chunk_tensors(m74, wav, dev)
            ev0, _ = tsb.decode_chunk_events_b4(raw0)
            f0, _, p0 = _greedy_match_f1(gt, ev0, 0.050, False)
            tp0 = len(p0); fp0 = len(ev0) - tp0
            m_gt0 = {gi for gi, _ in p0}
            qb_idx = {gi for gi, g in enumerate(gt) if g.get("is_quiet_bass", False)}
            qb_tp0 += len(qb_idx & m_gt0); qb_gt += len(qb_idx)

            # Build track_patch_map for Arm A (same-role neighbor) vs Arm B (WRONG-family patch!)
            trks = it["meta"]["tracks"]
            tid_to_tr = {int(t["track_id"]): t for t in trks}
            pi_to_gt_tid = {pi: int(gt[gi]["track_id"]) for gi, pi in p0}
            t_map: Dict[int, Tuple[int, float]] = {}
            for p_tid in sorted({int(e["track_id"]) for e in ev0}):
                votes = [pi_to_gt_tid[i] for i, e in enumerate(ev0) if int(e["track_id"]) == p_tid and i in pi_to_gt_tid]
                tm = tid_to_tr.get(max(set(votes), key=votes.count), trks[0]) if votes else trks[0]
                true_prog = int(tm["prog"])
                true_role = str(tm["role"])
                if mode == "arm_a_neighbor":
                    pool = [p for p in val_bank.role_to_progs.get(true_role, val_bank.all_clean_progs) if p != true_prog]
                    prog_use = int(pool[0]) if pool else true_prog
                    pan_use = float(tm.get("pan", 0.0))
                else:
                    # Adversarial WRONG-family patch + perturbed pan!
                    other_roles = [r for r in all_roles if r != true_role and r != "bass"]
                    adv_role = other_roles[p_tid % len(other_roles)]
                    prog_use = int(val_bank.role_to_progs[adv_role][0])
                    pan_use = float(np.clip(float(tm.get("pan", 0.0)) + 0.25, -0.85, 0.85))
                t_map[p_tid] = (prog_use, pan_use)

            clip_rng = np.random.default_rng(12604 + (zlib.crc32((mode + ":" + it["clip_id"]).encode("utf-8")) & 0xFFFFFFFF))
            ev1, diag = run_closed_loop_d126_on_clip(
                m74, val_bank, wav, ev0, raw0, t_map, dev,
                sr=SR_DEFAULT,
                vel_corrupt_offset=(28 if mode == "arm_b_adversarial" else 0),
                rng=clip_rng,
            )
            f1, _, p1 = _greedy_match_f1(gt, ev1, 0.050, False)
            tp1 = len(p1); fp1 = len(ev1) - tp1
            m_gt1 = {gi for gi, _ in p1}
            qb_tp1 += len(qb_idx & m_gt1)

            base_m50.append(f0); cl_m50.append(f1)
            tp0_tot += tp0; fp0_tot += fp0; tp1_tot += tp1; fp1_tot += fp1; gt_tot += len(gt)
            per_clip.append({
                "clip_id": it["clip_id"],
                "b4_m50": round(f0, 4),
                "cl_m50": round(f1, 4),
                "d_m50": round(f1 - f0, 4),
                "d_tp": int(tp1 - tp0),
                "d_fp": int(fp1 - fp0),
                "diag": diag,
            })

        return {
            "n_clips": len(clips),
            "b4_mean_m50": round(float(np.mean(base_m50)), 4),
            "cl_mean_m50": round(float(np.mean(cl_m50)), 4),
            "d_mean_m50": round(float(np.mean(cl_m50) - np.mean(base_m50)), 4),
            "net_new_tp": int(tp1_tot - tp0_tot),
            "net_new_fp": int(fp1_tot - fp0_tot),
            "b4_tp_fp": f"{tp0_tot}/{fp0_tot}",
            "cl_tp_fp": f"{tp1_tot}/{fp1_tot}",
            "total_gt": int(gt_tot),
            "quiet_bass_b4": f"{qb_tp0}/{qb_gt}" if qb_gt > 0 else None,
            "quiet_bass_cl": f"{qb_tp1}/{qb_gt}" if qb_gt > 0 else None,
            "paired_stats": os8.paired_stats_summary(cl_m50, base_m50),
            "per_clip": per_clip,
        }

    arm_a_12 = _eval_cl_arm(b3_12_clips, "arm_a_neighbor")
    arm_b_12 = _eval_cl_arm(b3_12_clips, "arm_b_adversarial")
    arm_a_m909 = _eval_cl_arm(s_m909, "arm_a_neighbor")
    # Untouched out-of-sample control set: 12 remaining TimGM6mb_R24 clips disjoint from R08..R11 & OOQ!
    used_b3_ids = {c["clip_id"] for c in b3_12_clips}
    untouched_r12 = [it for it in s_r24 if it["clip_id"] not in used_b3_ids and len(it["gt"]) >= 4][:12]
    arm_a_untouched_12 = _eval_cl_arm(untouched_r12, "arm_a_neighbor")
    arm_b_untouched_12 = _eval_cl_arm(untouched_r12, "arm_b_adversarial")

    # Safety nulls under Arm A closed-loop (per-clip deterministic RNG)!
    null_fp_cl = {"reverb_rest_fp": 0, "noise_null_fp": 0, "bloom_null_fp": 0, "oct_null_fp": 0}
    for ntype, nlist in nulls_raw.items():
        for n_i, it in enumerate(nlist):
            raw_n = tsb.extract_b4_chunk_tensors(m74, it["wav"], dev)
            ev0_n, _ = tsb.decode_chunk_events_b4(raw_n)
            t_map_n = {int(e["track_id"]): (int(val_bank.all_clean_progs[0]), 0.0) for e in ev0_n}
            n_rng = np.random.default_rng(12604 + (zlib.crc32((ntype + ":" + str(it.get("clip_id", n_i))).encode("utf-8")) & 0xFFFFFFFF))
            ev1_n, _ = run_closed_loop_d126_on_clip(m74, val_bank, it["wav"], ev0_n, raw_n, t_map_n, dev, rng=n_rng) if ev0_n else (ev0_n, {})
            if ntype == "rest":
                null_fp_cl["reverb_rest_fp"] += int(v5d.count_rest_fp_97(ev1_n, it["meta"].get("rest_windows_s", []), it["wav"].shape[0] / float(it["sr"])))
            elif ntype == "noise":
                null_fp_cl["noise_null_fp"] += len(ev1_n)
            elif ntype == "bloom":
                null_fp_cl["bloom_null_fp"] += os8.count_bloom_null_exact(ev1_n, it["gt"])
            elif ntype == "oct":
                null_fp_cl["oct_null_fp"] += int(v73d.count_octave_null_fp(ev1_n, it["gt"]))
    null_fp_cl["total_fp"] = sum(null_fp_cl.values())

    # Evaluate exact `D-E126-4` Go/No-Go criteria!
    ooq58 = [c for c in arm_a_12["per_clip"] if c["clip_id"].startswith(("OOQ_05", "OOQ_06", "OOQ_07", "OOQ_08"))]
    ctrl8 = [c for c in arm_a_12["per_clip"] if not c["clip_id"].startswith(("OOQ_05", "OOQ_06", "OOQ_07", "OOQ_08"))]
    r10_rec = next(c for c in arm_a_12["per_clip"] if c["clip_id"] == "R10_3trk_tight_pan")
    ooq58_lifts = sum(1 for c in ooq58 if c["d_m50"] > 0.0)
    ctrl8_d_m50 = round(float(np.mean([c["d_m50"] for c in ctrl8])), 4)
    ctrl8_losses = sum(1 for c in ctrl8 if c["d_m50"] < -1e-6)
    arm_a_gates = {
        "ooq58_ge_3_of_4": bool(ooq58_lifts >= 3),
        "ooq58_lifts": f"{ooq58_lifts}/4",
        "ctrl8_zero_net_regression": bool(ctrl8_d_m50 >= 0.0),
        "ctrl8_mean_d_m50": ctrl8_d_m50,
        "ctrl8_n_losses": int(ctrl8_losses),
        "global_m50_ge_pass0": bool(arm_a_12["cl_mean_m50"] >= arm_a_12["b4_mean_m50"]),
        "r10_fp_le_2": bool(r10_rec["d_fp"] <= 2),
        "r10_d_fp": int(r10_rec["d_fp"]),
        "null_fp_zero": bool(null_fp_cl["total_fp"] == 0),
    }
    arm_b_gates = {
        "no_fp_blowup_max_clip_fp_le_3": bool(max(c["d_fp"] for c in arm_b_12["per_clip"]) <= 3),
        "max_clip_d_fp": int(max(c["d_fp"] for c in arm_b_12["per_clip"])),
        "global_m50_protected": bool(arm_b_12["d_mean_m50"] >= -0.0050),
        "d_mean_m50": arm_b_12["d_mean_m50"],
    }
    block4 = {
        "arm_a_12": arm_a_12,
        "arm_b_12_adversarial": arm_b_12,
        "arm_a_m909_quiet_bass": arm_a_m909,
        "arm_a_untouched_r12_oos": arm_a_untouched_12,
        "arm_b_untouched_r12_oos_adv": arm_b_untouched_12,
        "safety_nulls_cl": null_fp_cl,
        "arm_a_gates": arm_a_gates,
        "arm_b_gates": arm_b_gates,
        "oos_untouched_12_non_regression": bool(
            arm_a_untouched_12["d_mean_m50"] >= -0.0020
            and arm_b_untouched_12["d_mean_m50"] >= -0.0050
        ),
        "d_e126_4_two_arm_pass": bool(
            arm_a_gates["ooq58_ge_3_of_4"]
            and arm_a_gates["ctrl8_zero_net_regression"]
            and arm_a_gates["global_m50_ge_pass0"]
            and arm_a_gates["r10_fp_le_2"]
            and arm_a_gates["null_fp_zero"]
            and arm_b_gates["no_fp_blowup_max_clip_fp_le_3"]
            and arm_b_gates["global_m50_protected"]
        ),
    }
    print(f"  Arm A (12 clips): B4={arm_a_12['b4_mean_m50']} -> CL={arm_a_12['cl_mean_m50']} ({arm_a_12['d_mean_m50']:+.4f}) | +{arm_a_12['net_new_tp']} TP / +{arm_a_12['net_new_fp']} FP | OOQ58={ooq58_lifts}/4 | Ctrl8_dM50={ctrl8_d_m50:+.4f} (losses={ctrl8_losses}) | R10_dFP={r10_rec['d_fp']} | NullFP={null_fp_cl['total_fp']}", flush=True)
    print(f"  Arm B (12 adv):   B4={arm_b_12['b4_mean_m50']} -> CL={arm_b_12['cl_mean_m50']} ({arm_b_12['d_mean_m50']:+.4f}) | +{arm_b_12['net_new_tp']} TP / +{arm_b_12['net_new_fp']} FP | max_clip_dFP={arm_b_gates['max_clip_d_fp']}", flush=True)
    print(f"  Arm A (M909 QB):  B4={arm_a_m909['b4_mean_m50']} -> CL={arm_a_m909['cl_mean_m50']} ({arm_a_m909['d_mean_m50']:+.4f}) | QB {arm_a_m909['quiet_bass_b4']} -> {arm_a_m909['quiet_bass_cl']} | +{arm_a_m909['net_new_tp']} TP / +{arm_a_m909['net_new_fp']} FP", flush=True)
    print(f"  OOS Untouched 12: ArmA={arm_a_untouched_12['b4_mean_m50']}->{arm_a_untouched_12['cl_mean_m50']} ({arm_a_untouched_12['d_mean_m50']:+.4f}, +{arm_a_untouched_12['net_new_tp']}/+{arm_a_untouched_12['net_new_fp']}) | ArmB={arm_b_untouched_12['b4_mean_m50']}->{arm_b_untouched_12['cl_mean_m50']} ({arm_b_untouched_12['d_mean_m50']:+.4f}, +{arm_b_untouched_12['net_new_tp']}/+{arm_b_untouched_12['net_new_fp']})", flush=True)
    print(f"  D-E126-4 TWO-ARM PASS = {block4['d_e126_4_two_arm_pass']} | OOS_NON_REG = {block4['oos_untouched_12_non_regression']}", flush=True)

    # Post-run self-certifying frozen B4 pin verification (`D-E126-7`!)
    post_shas = og126.verify_frozen_b4()
    assert post_shas == pre_shas, "Post-run frozen B4 SHA drift!"

    out_obj = {
        "schema": "stage3_1_gate_results_v1.1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
        "frozen_b4_pre_eq_post": True,
        "frozen_b4_shas": post_shas,
        "block1_frontend_calibration": block1,
        "block2_d_e126_5_suites_and_60s": block2,
        "block3_byo_vst_indexer": block3,
        "block4_d_e126_4_two_arm_closed_loop": block4,
    }
    out_p = _THIS_DIR / "stage3_1_gate_results.json"
    out_b = (json.dumps(out_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_p.write_bytes(out_b)
    print(f"\n[DONE] Wrote {out_p} ({len(out_b)} B, SHA={hashlib.sha256(out_b).hexdigest()}, wall={out_obj['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
