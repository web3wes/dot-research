#!/usr/bin/env python3
"""Option 3 (Staged Hybrid) Strictly Offline Zero-Retrain B4 Calibration & Step 3 Feasibility Probe.

Strict v10 & Entry 125 Custody Boundaries:
- Byte-frozen B4 weights (`h1_v74_d256_best.pt` `eb40b75e...`), model (`h1_v7_model.py` `41ab21a3...`),
  and decoder (`h1_v74_decoder.py` `a7dfc73d...`) are strictly verified READ-ONLY and NEVER modified.
- Hard `sys.addaudithook` blocks ANY access to `G01..G06` dev or blind splits (`6/6` lockout per D-E125-4),
  private directories, external banks, `AB-Lab/`, and `immutable_export/`.
- Evaluates strictly on disjoint offline suites (`D-E121-G1` 7 core + 2 diag + 4 safety nulls + 2 fresh
  offline TimGM6mb stress suites) across 6 decoupled experiments:
    A1: Clustering / K-selection calibration on `exp35` 28-D embeddings (`0.0` note drift + exact L<->R swap)
    A2: Pass-2 vs Pass-1 onset/offset/frame logit decoupling & asymmetric blending (checking 4/4 safety nulls == 0)
    A3: Free-ringing offset gate (`off_vf_cap`, `off_thr`, `fr_thr`) sweep targeting `env_C_L` release tails
    B1: Zero-retrain per-note velocity correlation from frozen B4 `p1_head_amp` & unaltered `s0_med` power
    B2: Zero-retrain cross-mix polyphonic wet->dry patch retrieval (`e_sym [16-D]`, `e_full [28-D]`, `amp1 [9-D]`)
    B3: Closed-loop external-sensor render-and-subtract proof-of-concept (oracle wav, oracle mag-STFT, neighbor mag-STFT)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V73_DIR = _STUDIES / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]

for _d in (_V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import istft, stft
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F

import eval_v51_pitched_elec_audit as ep_aud
import eval_v7_offline_suite as ev7o
import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
import v73_data_lab as v73d
import v74_data_lab as v74d
from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset, cluster_embeddings_v31
from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db
from h1_v7_model import StereoHarmNetV7Universal
from stereo_frontend_v31 import BINS_PER_SEMITONE, HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT, StereoSCMFrontendV31
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


EXPECTED_B4_SHAS = {
    "h1_v7_model.py": (_V7_DIR / "h1_v7_model.py", "41ab21a3"),
    "h1_v74_decoder.py": (_V74_DIR / "h1_v74_decoder.py", "a7dfc73d"),
    "h1_v74_d256_best.pt": (_V74_DIR / "h1_v74_d256_best.pt", "eb40b75e"),
}


def install_strict_offline_guard() -> None:
    """Install strict D-E125-4 6/6 retired-blind + zero-G06-dev audit hook."""
    ev7o.install_eval_v7_guard()
    extra_blocks = (
        "blind_eval_g0",
        "blind_test",
        "g06_f010",
        "g05_f009",
    )

    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in extra_blocks:
                    if tok in s:
                        raise PermissionError(f"[B4-OFFLINE-GUARD] blocked forbidden access: {args[0]}")

    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_frozen_b4() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, (path, pref) in EXPECTED_B4_SHAS.items():
        dig = sha256_file(path)
        assert dig.startswith(pref), f"Frozen B4 pin mismatch on {name}: got {dig[:8]} expected {pref}"
        out[name] = dig
    return out


# =============================================================================
# 1. TARGETED STRICTLY-OFFLINE STRESS SUITES (TimGM6mb ONLY, ZERO G06 FILES)
# =============================================================================
def build_offline_2trk_wide_suite(bank: sfl.SF2Bank, base_seed: int = 98101) -> List[Dict[str, Any]]:
    """12 wide-pan 2-track real SF2 mixes spanning crisp, free-ringing C_L, and slow-swell Sl_L."""
    # Pick roles cleanly from val_bank (`TimGM6mb.sf2`)
    configs = [
        # (clip_id, role_a, role_b, fx_mode, dur_scale, env_tag)
        ("O2W_01_piano_bass_dry", "piano_keys", "bass", "dry", 0.75, "C_S"),
        ("O2W_02_guitar_bass_dry", "guitar", "bass", "dry", 0.75, "C_S"),
        ("O2W_03_mallet_bass_room", "mallet_bell", "bass", "room", 0.70, "C_S"),
        ("O2W_04_brass_piano_room", "brass_wind", "piano_keys", "room", 0.75, "C_S"),
        ("O2W_05_piano_guitar_wet", "piano_keys", "guitar", "wet", 1.25, "C_L"),
        ("O2W_06_mallet_piano_wet", "mallet_bell", "piano_keys", "wet", 1.25, "C_L"),
        ("O2W_07_guitar_organ_wet", "guitar", "organ", "wet", 1.25, "C_L"),
        ("O2W_08_piano_bass_wet", "piano_keys", "bass", "wet", 1.30, "C_L"),
        ("O2W_09_strings_bass_wet", "strings_choir", "bass", "wet", 1.35, "Sl_L"),
        ("O2W_10_pad_guitar_wet", "synth_lead_pad", "guitar", "wet", 1.35, "Sl_L"),
        ("O2W_11_strings_piano_room", "strings_choir", "piano_keys", "room", 1.30, "Sl_L"),
        ("O2W_12_pad_brass_wet", "synth_lead_pad", "brass_wind", "wet", 1.35, "Sl_L"),
    ]
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))
    scales = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10))
    for i, (cid, r_a, r_b, fx_m, d_sc, etag) in enumerate(configs):
        rng = np.random.default_rng(base_seed + i * 29)
        root_pc = int(rng.integers(0, 12))
        sc = scales[i % len(scales)]
        pans = [-0.72, +0.72] if (i % 2 == 0) else [+0.68, -0.68]
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        used: set[int] = set()
        for ti, role in enumerate((r_a, r_b)):
            pool = bank.role_to_progs.get(role, bank.all_clean_progs)
            cands = [p for p in pool if p not in used] or pool
            prog = int(cands[int(rng.integers(0, len(cands)))])
            used.add(prog)
            notes = sfl._sample_musical_notes_for_role(rng, role, dur_s, root_pc, sc, dur_s + 5.0, dur_s + 6.0)
            if d_sc != 1.0:
                scaled_notes = []
                for p_n, on_n, off_n, v_n in notes:
                    nd = max(0.06, min(dur_s - 0.12 - on_n, (off_n - on_n) * d_sc))
                    if on_n + nd < dur_s - 0.05:
                        scaled_notes.append((int(p_n), float(on_n), round(on_n + nd, 4), int(v_n)))
                notes = scaled_notes
            gain_db = float(rng.uniform(-4.0, +2.0))
            stem, gt_t = bank.render_track(
                prog=prog, notes=notes, dur_s=dur_s, sr=sr,
                track_pan=pans[ti], key_pan_slope=0.0,
                detune_cents=float(rng.uniform(-5.0, 5.0)),
                gain_db=gain_db, trem_hz=0.0, trem_depth=0.0, rng=rng,
            )
            mix += stem
            for idx_e, e in enumerate(gt_t):
                e["track_id"] = int(ti + 1)
                e["prog"] = int(prog)
                e["role"] = role
                if idx_e < len(notes):
                    e["vel"] = int(notes[idx_e][3])
                gt_all.append(e)
            trks.append({"track_id": ti + 1, "role": role, "prog": prog, "pan": pans[ti], "gain_db": round(gain_db, 2)})
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": cid, "wav": wav, "gt": gt_all, "sr": sr, "k_gt": 2,
            "meta": {"env_tag": etag, "fx_mode": fx_m, "tracks": trks, "n_tracks": 2},
        })
    return items


def build_offline_oct_quiet_suite(bank: sfl.SF2Bank, base_seed: int = 98201) -> List[Dict[str, Any]]:
    """8 offline stress mixes: 4 octave-doubled tight-pan + 4 quiet bass (-10..-13 dB) under loud 3-note chords."""
    items: List[Dict[str, Any]] = []
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))
    for i in range(8):
        rng = np.random.default_rng(base_seed + i * 31)
        is_qb = i >= 4
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt_all: List[Dict[str, Any]] = []
        trks: List[Dict[str, Any]] = []
        stems_clean: List[np.ndarray] = []
        root_pc = int(rng.integers(0, 12))
        prog_bass = int(bank.role_to_progs["bass"][i % len(bank.role_to_progs["bass"])])
        prog_keys = int(bank.role_to_progs["piano_keys"][(i * 2) % len(bank.role_to_progs["piano_keys"])])
        prog_lead = int(bank.role_to_progs["brass_wind"][i % len(bank.role_to_progs["brass_wind"])])

        if not is_qb:
            # Octave-doubled tight-pan 3-track mix (mirrors non_faithful +12/-12 collision!)
            t_cur = 0.20
            notes_lo, notes_hi, notes_ch = [], [], []
            chords = ((0, 4, 7), (0, 3, 7), (0, 4, 7, 11), (0, 5, 7))
            while t_cur < dur_s - 0.75:
                r_p = 44 + root_pc + int(rng.choice([0, 2, 4, 5, 7, 9]))
                nd = float(rng.uniform(0.35, 0.75))
                v_lo = int(rng.integers(72, 108))
                v_hi = int(rng.integers(64, 102))
                notes_lo.append((int(r_p), round(t_cur, 4), round(t_cur + nd, 4), int(v_lo)))
                # Intentional octave doubling (+12) with slight micro-stagger (0..20 ms)
                st_hi = float(rng.uniform(0.0, 0.018))
                notes_hi.append((int(r_p + 12), round(t_cur + st_hi, 4), round(t_cur + nd, 4), int(v_hi)))
                ch = chords[int(rng.integers(0, len(chords)))]
                for iv in ch:
                    notes_ch.append((int(r_p + 12 + iv), round(t_cur + 0.15, 4), round(min(dur_s - 0.1, t_cur + nd + 0.15), 4), int(rng.integers(60, 96))))
                t_cur += nd + float(rng.uniform(0.10, 0.25))
            specs_t = [
                (1, "bass", prog_bass, notes_lo, -0.10, 0.0),
                (2, "brass_wind", prog_lead, notes_hi, +0.10, -2.0),
                (3, "piano_keys", prog_keys, notes_ch, +0.05, -3.5),
            ]
            cid = f"OOQ_{i+1:02d}_oct_doubled_tight"
        else:
            # Quiet bass (-11 dB) under loud 3-note chordal piano + sustained strings (mirrors M9_09 + 4trk!)
            prog_str = int(bank.role_to_progs["strings_choir"][i % len(bank.role_to_progs["strings_choir"])])
            t_cur = 0.20
            notes_b, notes_k, notes_s = [], [], []
            while t_cur < dur_s - 0.85:
                r_p = 36 + root_pc + int(rng.choice([0, 2, 4, 5, 7]))
                nd = float(rng.uniform(0.50, 0.95))
                notes_b.append((int(r_p), round(t_cur, 4), round(t_cur + nd, 4), int(rng.integers(50, 72))))
                for iv in (12, 16, 19, 24):
                    notes_k.append((int(r_p + iv), round(t_cur, 4), round(t_cur + nd * 0.85, 4), int(rng.integers(95, 118))))
                for iv in (19, 23):
                    notes_s.append((int(r_p + iv), round(t_cur + 0.05, 4), round(min(dur_s - 0.1, t_cur + nd + 0.10), 4), int(rng.integers(76, 98))))
                t_cur += nd + 0.15
            specs_t = [
                (1, "bass", prog_bass, notes_b, 0.0, -11.5),
                (2, "piano_keys", prog_keys, notes_k, -0.45, +2.0),
                (3, "strings_choir", prog_str, notes_s, +0.45, -1.0),
            ]
            cid = f"OOQ_{i+1:02d}_quiet_bass_chord"

        for tid, role, prog, nts, pan_v, g_db in specs_t:
            stem, gt_t = bank.render_track(
                prog=prog, notes=nts, dur_s=dur_s, sr=sr,
                track_pan=pan_v, key_pan_slope=0.0, detune_cents=0.0,
                gain_db=g_db, trem_hz=0.0, trem_depth=0.0, rng=rng,
            )
            mix += stem
            stems_clean.append(stem)
            for idx_e, e in enumerate(gt_t):
                e["track_id"] = int(tid)
                e["prog"] = int(prog)
                e["role"] = role
                e["is_quiet_bass"] = bool(is_qb and tid == 1)
                if idx_e < len(nts):
                    e["vel"] = int(nts[idx_e][3])
                gt_all.append(e)
            trks.append({"track_id": tid, "role": role, "prog": prog, "pan": pan_v, "gain_db": g_db})
        fx_m = "room" if (i % 2 == 0) else "dry"
        wav = sfl._apply_studio_fx_v4(mix, rng, sr=sr, fx_mode=fx_m)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        items.append({
            "clip_id": cid, "wav": wav, "gt": gt_all, "sr": sr, "k_gt": 3,
            "meta": {"is_quiet_bass": is_qb, "fx_mode": fx_m, "tracks": trks, "n_tracks": 3},
        })
    return items


# =============================================================================
# 2. SINGLE FROZEN B4 FORWARD PASS EXTRACTOR (READ-ONLY HOOK FOR `amp1`)
# =============================================================================
def extract_b4_raw_tensors(
    model: StereoHarmNetV7Universal,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: int = SR_DEFAULT,
    chunk_s: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Run byte-frozen B4 once and capture raw logits, embeddings, `amp1`, and `s0_med/long`."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return None
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return None
    w_norm = (w / rms).astype(np.float32)

    sr_use = int(sr)
    if sr_use == int(model.sr):
        fe = model.frontend
    else:
        cache = getattr(model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(model, "_sr_fe_cache", cache)
        fe_key = (sr_use, str(device))
        if fe_key not in cache:
            cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    amp_capture: List[torch.Tensor] = []

    def _amp_hook(_mod: Any, _inp: Any, out_t: torch.Tensor) -> None:
        amp_capture.append(out_t.detach())

    hk = model.p1_head_amp.register_forward_hook(_amp_hook)
    try:
        with torch.no_grad():
            wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
            xs, xa, s0a = fe.extract(wt)
            T = int(xs.shape[2])
            chunk_f = int(round(chunk_s / HOP_S))
            assert T <= chunk_f, f"Unexpected clip > 12s ({T} frames) in offline probe"
            out = model.forward_features(xs, xa)
            amp_raw = amp_capture[-1]  # (1, T, 88, 9)
            p1_fr = torch.sigmoid(out["p1_frame_logit"][0])
            amp1 = (F.softplus(amp_raw[0]) * p1_fr.unsqueeze(-1)).cpu().numpy().astype(np.float32)
            res = {
                "dur_clip": float(w.shape[0]) / float(sr_use),
                "sr": sr_use,
                "rms": float(rms),
                "on2_logit": out["onset_logit"][0].cpu().numpy().astype(np.float32),
                "off2_logit": out["offset_logit"][0].cpu().numpy().astype(np.float32),
                "fr2_logit": out["frame_logit"][0].cpu().numpy().astype(np.float32),
                "on1_logit": out["p1_onset_logit"][0].cpu().numpy().astype(np.float32),
                "off1_logit": out["p1_offset_logit"][0].cpu().numpy().astype(np.float32),
                "fr1_logit": out["p1_frame_logit"][0].cpu().numpy().astype(np.float32),
                "emb_t": out["track_emb"][0].cpu().numpy().astype(np.float32),
                "amp1": amp1,
                "s0_med": s0a[0, 1].cpu().numpy().astype(np.float32),
                "s0_long": s0a[0, 2].cpu().numpy().astype(np.float32),
            }
    finally:
        hk.remove()
    return res


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x_c))).astype(np.float32)


# =============================================================================
# 3. GENERALIZED DECODER & CLUSTERING VARIANTS (EXACT B4 PARITY AT DEFAULTS)
# =============================================================================
def decode_from_cached(
    raw: Optional[Dict[str, Any]],
    *,
    alpha_on: float = 1.0,
    beta_on_del: Optional[float] = None,
    alpha_off: float = 1.0,
    alpha_fr: float = 1.0,
    on_thr: float = float(DECODE_PARAMS_V6["on_thr"]),
    fr_thr: float = float(DECODE_PARAMS_V6["fr_thr"]),
    off_thr: float = float(DECODE_PARAMS_V6["off_thr"]),
    off_vf_cap: float = 0.65,
    min_dur_s: float = float(DECODE_PARAMS_V6["min_dur_s"]),
    snr_gate_db: float = float(DECODE_PARAMS_V6["snr_gate_db"]),
    tau_frames: Optional[float] = 35.0,
    adaptive_tau: bool = False,
    dist_thr: float = float(DECODE_PARAMS_V6["dist_thr"]),
    merge_cos_thr: float = float(DECODE_PARAMS_V6["merge_cos_thr"]),
    clust_mode: str = "standard",
    cached_notes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Decode & cluster from cached frozen B4 tensors; exact B4 parity when called with defaults."""
    if raw is None:
        return [], np.zeros((0, 28), dtype=np.float32)

    fr_l = raw["fr1_logit"] + float(alpha_fr) * (raw["fr2_logit"] - raw["fr1_logit"])
    p_fr = _sigmoid_np(fr_l)
    emb_t = raw["emb_t"]
    T = int(p_fr.shape[0])

    if cached_notes is not None:
        clean_ev = [dict(e) for e in cached_notes]
        if not clean_ev:
            return [], np.zeros((0, 28), dtype=np.float32)
    else:
        d_on = raw["on2_logit"] - raw["on1_logit"]
        if beta_on_del is not None:
            on_l = raw["on1_logit"] + np.maximum(d_on, 0.0) - float(beta_on_del) * np.maximum(-d_on, 0.0)
        else:
            on_l = raw["on1_logit"] + float(alpha_on) * d_on
        off_l = raw["off1_logit"] + float(alpha_off) * (raw["off2_logit"] - raw["off1_logit"])

        p_on = _sigmoid_np(on_l)
        p_off = _sigmoid_np(off_l)
        s0_med = raw["s0_med"]
        s0_long = raw["s0_long"]
        dur_clip = float(raw["dur_clip"])

        slow_fr_start = float(DECODE_PARAMS_V6["slow_fr_start"])
        slow_fr_peak = float(DECODE_PARAMS_V6["slow_fr_peak"])
        slow_min_frames = int(DECODE_PARAMS_V6["slow_min_frames"])
        slow_rise_margin = float(DECODE_PARAMS_V6["slow_rise_margin"])

        raw_events: List[Dict[str, Any]] = []
        ev_embs: List[np.ndarray] = []

        for ki in range(N_KEYS):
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
                    while t_end < T and float(fr_k[t_end]) >= 0.44:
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
                                if float(on_k[pk_sub]) >= 0.16:
                                    pk_pick = pk_sub
                                else:
                                    bt = t_scan
                                    while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                        bt -= 1
                                    pk_pick = bt
                                peaks.append(pk_pick)
                    t_scan = max(t_scan + 1, t_end)
                else:
                    t_scan += 1
            peaks.sort()

            for pi, t_on in enumerate(peaks):
                dt_on = (
                    _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                    if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
                )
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
                    if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < off_vf_cap:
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
                    "pitch_midi": int(MIDI_LO + ki),
                    "onset_s": float(on_s),
                    "offset_s": float(off_s),
                    "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                    "track_id": 1,
                })
                ev_embs.append(np.zeros(28, dtype=np.float32))

        if not raw_events:
            return [], np.zeros((0, 28), dtype=np.float32)

        clean_ev, _ = _enforce_structural_invariants_r1(raw_events, ev_embs, min_dur_s=min_dur_s)
        if not clean_ev:
            return [], np.zeros((0, 28), dtype=np.float32)
        clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))

    # Direct-sound exponential pooling (identical to h1_v74_decoder.repool_and_cluster_direct_v74)
    embs: List[np.ndarray] = []
    for e in clean_ev:
        ki = max(0, min(N_KEYS - 1, int(e["pitch_midi"]) - MIDI_LO))
        f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
        w_fr = np.maximum(p_fr[f0:f1, ki], 0.05)
        tau_use = float(np.clip(0.45 * (f1 - f0), 18.0, 65.0)) if adaptive_tau else tau_frames
        if tau_use is not None and float(tau_use) > 0.0:
            dt = np.arange(f1 - f0, dtype=np.float32)
            w_e = (w_fr * np.exp(-dt / float(tau_use))).astype(np.float32)[:, None]
        else:
            w_e = w_fr.astype(np.float32)[:, None]
        v = np.sum(emb_t[f0:f1, ki, :] * w_e, axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        embs.append(v)

    emb_mat = np.stack(embs, axis=0)
    on_arr = np.asarray([float(e["onset_s"]) for e in clean_ev], dtype=np.float64)
    off_arr = np.asarray([float(e["offset_s"]) for e in clean_ev], dtype=np.float64)

    if clust_mode == "standard":
        tids = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
    elif clust_mode == "dual_pan_gate":
        tids = cluster_dual_pan_gated(emb_mat, on_arr, max_k=6, dist_thr=dist_thr, merge_cos_thr=merge_cos_thr)
    elif clust_mode == "silhouette_k":
        tids = cluster_silhouette_k(emb_mat, on_arr, max_k=6)
    else:
        raise ValueError(clust_mode)

    ev_out = [dict(e, track_id=int(tid)) for e, tid in zip(clean_ev, tids)]
    return ev_out, emb_mat


def cluster_dual_pan_gated(
    embs: np.ndarray,
    onsets: np.ndarray,
    max_k: int = 6,
    dist_thr: float = 0.45,
    merge_cos_thr: float = 0.72,
    same_pan_anti_thr: float = 0.85,
    same_pan_sym_thr: float = 0.48,
    diff_pan_anti_veto: float = 0.45,
    min_anti_norm: float = 0.25,
) -> List[int]:
    """L<->R-exact two-axis (e_sym[0:16], e_anti[16:28]) pan-gated post-merge clustering."""
    n = len(embs)
    if n <= 1:
        return [1] * n
    # Start from standard agglomerative + minor absorption
    tids0 = cluster_embeddings_v31(embs, onsets, onsets, max_k=max_k, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
    cl_map: Dict[int, List[int]] = {}
    for idx, t in enumerate(tids0):
        cl_map.setdefault(int(t), []).append(idx)
    clusters = [sorted(v) for v in cl_map.values()]

    def _split_cent(cl: List[int]) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        c = np.mean(embs[cl], axis=0)
        c_full = c / max(float(np.linalg.norm(c)), 1e-8)
        cs = c[:16]
        ca = c[16:]
        na = float(np.linalg.norm(ca))
        cs_u = cs / max(float(np.linalg.norm(cs)), 1e-8)
        ca_u = ca / max(na, 1e-8)
        return cs_u, ca_u, na, c_full

    while len(clusters) > 1:
        info = [_split_cent(cl) for cl in clusters]
        best_score = -1e9
        best_pair: Optional[Tuple[int, int]] = None
        for i in range(len(clusters)):
            s_i, a_i, na_i, f_i = info[i]
            for j in range(i + 1, len(clusters)):
                s_j, a_j, na_j, f_j = info[j]
                cos_f = float(np.dot(f_i, f_j))
                cos_s = float(np.dot(s_i, s_j))
                cos_a = float(np.dot(a_i, a_j))
                both_panned = (na_i >= min_anti_norm) and (na_j >= min_anti_norm)
                # NEVER merge two clearly distinct stereo pan locations!
                if both_panned and cos_a < diff_pan_anti_veto:
                    continue
                # Merge register-split halves of the SAME stereo instrument!
                eligible = (cos_f >= merge_cos_thr) or (both_panned and cos_a >= same_pan_anti_thr and cos_s >= same_pan_sym_thr)
                if eligible and cos_f > best_score + 1e-12:
                    best_score = cos_f
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)

    clusters.sort(key=lambda cl: (min(float(onsets[idx]) for idx in cl), min(cl)))
    out_ids = [1] * n
    for tid, cl in enumerate(clusters, 1):
        for idx in cl:
            out_ids[idx] = tid
    return out_ids


def cluster_silhouette_k(embs: np.ndarray, onsets: np.ndarray, max_k: int = 6) -> List[int]:
    """L<->R-exact average-linkage hierarchy with cosine Silhouette K-selection (k=1..max_k)."""
    n = len(embs)
    if n <= 2:
        return [1] * n
    sim = np.clip(np.matmul(embs, embs.T), -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - sim).astype(np.float64)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    if float(np.percentile(dist[np.triu_indices(n, 1)], 90)) < 0.35:
        return [1] * n

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    k_upper = min(max_k, n - 1)
    snapshots: Dict[int, List[List[int]]] = {1: [list(range(n))]}
    for k in range(2, k_upper + 1):
        lbls = fcluster(Z, k, criterion="maxclust")
        grp: Dict[int, List[int]] = {}
        for idx, lb in enumerate(lbls):
            grp.setdefault(int(lb), []).append(idx)
        part = [sorted(v) for v in grp.values()]
        if len(part) == k:
            snapshots[k] = part

    best_k = 1
    best_sil = 0.22
    for k in sorted(snapshots):
        if k < 2:
            continue
        part = snapshots[k]
        if n >= 12 and min(len(c) for c in part) < 3:
            continue
        sils = []
        for ci_idx, ci in enumerate(part):
            sub_a = dist[np.ix_(ci, ci)]
            for loc_u, u in enumerate(ci):
                a_u = float(np.sum(sub_a[loc_u]) / (len(ci) - 1)) if len(ci) > 1 else 0.0
                b_u = min(float(np.mean(dist[u, cj])) for cj_idx, cj in enumerate(part) if cj_idx != ci_idx)
                sils.append((b_u - a_u) / max(a_u, b_u, 1e-8))
        mean_sil = float(np.mean(sils))
        if mean_sil > best_sil + 1e-12:
            best_sil = mean_sil
            best_k = k

    chosen = [sorted(c) for c in snapshots.get(best_k, [list(range(n))])]
    chosen.sort(key=lambda cl: (min(float(onsets[idx]) for idx in cl), min(cl)))
    out_ids = [1] * n
    for tid, cl in enumerate(chosen, 1):
        for idx in cl:
            out_ids[idx] = tid
    return out_ids


# =============================================================================
# 4. METRICS & SCORERS
# =============================================================================
def score_suite_rich(name: str, items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    m50s, offs, frs, aris, precs, recs = [], [], [], [], [], []
    off_errs_abs, off_errs_sgn = [], []
    on_tp_tot = off_tp_tot = ex_k = k_cnt = k_hat_sum = k_gt_sum = 0
    chord_ex_hits = chord_ex_tot = 0
    for it, ev in zip(items, preds):
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, poff = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        tp = len(p50)
        on_tp_tot += tp
        off_tp_tot += len(poff)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        precs.append(tp / max(1, len(ev))); recs.append(tp / max(1, len(gt)))
        for gi, pi in p50:
            err_ms = (float(ev[pi]["offset_s"]) - float(gt[gi]["offset_s"])) * 1000.0
            off_errs_abs.append(abs(err_ms))
            off_errs_sgn.append(err_ms)
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        if k_gt >= 1:
            k_cnt += 1
            k_hat_sum += k_hat
            k_gt_sum += k_gt
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev, p50)
            if a is not None:
                aris.append(a)
        # Exact octave-aware chord frame rate at 100 ms grid
        n_f = max(1, int(dur_s / 0.10))
        for fi in range(n_f):
            t_c = (fi + 0.5) * 0.10
            g_set = {int(g["pitch_midi"]) for g in gt if float(g["onset_s"]) <= t_c <= float(g["offset_s"])}
            if not g_set:
                continue
            chord_ex_tot += 1
            p_set = {int(e["pitch_midi"]) for e in ev if float(e["onset_s"]) <= t_c <= float(e["offset_s"])}
            if p_set == g_set:
                chord_ex_hits += 1
    return {
        "suite": name, "n": len(items),
        "m50": round(float(np.mean(m50s)), 4),
        "off50": round(float(np.mean(offs)), 4),
        "off_given_on": round(float(off_tp_tot / max(1, on_tp_tot)), 4),
        "off_abs_ms": round(float(np.median(off_errs_abs)), 2) if off_errs_abs else 0.0,
        "off_sgn_ms": round(float(np.median(off_errs_sgn)), 2) if off_errs_sgn else 0.0,
        "fr100": round(float(np.mean(frs)), 4),
        "prec": round(float(np.mean(precs)), 4),
        "rec": round(float(np.mean(recs)), 4),
        "ari": round(float(np.mean(aris)), 4) if aris else 0.0,
        "exact_k": f"{ex_k}/{k_cnt}",
        "exact_k_n": int(ex_k),
        "exact_k_den": int(k_cnt),
        "mean_k_hat": round(float(k_hat_sum / max(1, k_cnt)), 2),
        "mean_k_gt": round(float(k_gt_sum / max(1, k_cnt)), 2),
        "exact_chord": round(float(chord_ex_hits / max(1, chord_ex_tot)), 4),
    }


def eval_safety_nulls(
    null_caches: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]],
    dec_kwargs: Dict[str, Any],
) -> Dict[str, int]:
    sw = sum(v5d.count_rest_fp_97(decode_from_cached(raw, **dec_kwargs)[0], it["meta"].get("rest_windows_s", []), it["wav"].shape[0] / float(it["sr"])) for it, raw in null_caches["rest"])
    nz = sum(len(decode_from_cached(raw, **dec_kwargs)[0]) for _, raw in null_caches["noise"])
    bl = sum(max(0, len(decode_from_cached(raw, **dec_kwargs)[0]) - len(it["gt"])) for it, raw in null_caches["bloom"])
    oc = sum(v73d.count_octave_null_fp(decode_from_cached(raw, **dec_kwargs)[0], it["gt"]) for it, raw in null_caches["oct"])
    return {"reverb_rest_fp": int(sw), "noise_null_fp": int(nz), "bloom_null_fp": int(bl), "oct_null_fp": int(oc), "total_fp": int(sw + nz + bl + oc)}


# =============================================================================
# 5. EXP B1 (VELOCITY), B2 (PATCH RETRIEVAL), B3 (CLOSED-LOOP SUBTRACTION)
# =============================================================================
def run_exp_b1_velocity(
    suite_map: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]],
) -> Dict[str, Any]:
    """Measure zero-retrain velocity correlation from B4's existing `amp1` & unaltered `s0_med` power."""
    all_gt_v: List[float] = []
    all_amp_sum: List[float] = []
    all_s0_db: List[float] = []
    within_r_amp: List[float] = []
    within_r_s0: List[float] = []
    per_suite: Dict[str, Any] = {}

    for sname in ("TimGM6mb_R24", "Offline_2TrkWide_01_12", "Offline_OctDoubled_01_08"):
        s_gt, s_amp, s_s0 = [], [], []
        for it, raw in suite_map[sname]:
            if raw is None or not it["gt"]:
                continue
            ev, _ = decode_from_cached(raw)
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            amp1 = raw["amp1"]  # (T, 88, 9)
            s0_med = raw["s0_med"]
            s0_long = raw["s0_long"]
            T, F_b = s0_med.shape
            m_gt, m_amp, m_s0 = [], [], []
            for gi, pi in p50:
                g = it["gt"][gi]
                if "vel" not in g:
                    continue
                e = ev[pi]
                ki = max(0, min(N_KEYS - 1, int(e["pitch_midi"]) - MIDI_LO))
                f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
                f1 = max(f0 + 1, min(T, min(f0 + 10, int(round(float(e["offset_s"]) / HOP_S)))))
                # 1) B4 p1_head_amp onset/body peak energy (sum over 9 harmonics)
                a_val = float(np.max(np.sum(amp1[f0:f1, ki, :], axis=-1)))
                # 2) Unaltered s0 fundamental+h2+h3 log-power in clip's native scale (restore RMS!)
                s0 = s0_long if (MIDI_LO + ki) < 48 else s0_med
                seg = np.mean(s0[f0:f1], axis=0)
                p_h = 0.0
                for h in (1, 2, 3):
                    b = int(round((ki + 12.0 * math.log2(h)) * BINS_PER_SEMITONE)) + 1
                    if 1 <= b < F_b - 1:
                        p_h += float(np.max(seg[b - 1 : b + 2]))
                s0_db = 10.0 * math.log10(p_h * (raw["rms"] ** 2) + 1e-12)
                gv = float(g["vel"])
                m_gt.append(gv); m_amp.append(a_val); m_s0.append(s0_db)
                s_gt.append(gv); s_amp.append(a_val); s_s0.append(s0_db)
                all_gt_v.append(gv); all_amp_sum.append(a_val); all_s0_db.append(s0_db)
            if len(m_gt) >= 8 and np.std(m_gt) > 1.0:
                within_r_amp.append(float(pearsonr(m_gt, m_amp)[0]))
                within_r_s0.append(float(pearsonr(m_gt, m_s0)[0]))
        if len(s_gt) >= 10:
            # Simple OLS affine fit on log(1+amp) & s0_db to report velocity MAE
            X_s0 = np.column_stack([np.ones(len(s_gt)), s_s0, np.log1p(np.maximum(s_amp, 0.0))])
            coef, _, _, _ = np.linalg.lstsq(X_s0, np.asarray(s_gt), rcond=None)
            pred_v = np.clip(np.matmul(X_s0, coef), 1.0, 127.0)
            mae = float(np.mean(np.abs(pred_v - np.asarray(s_gt))))
            per_suite[sname] = {
                "n_matched_vel_notes": len(s_gt),
                "pearson_amp1": round(float(pearsonr(s_gt, s_amp)[0]), 4),
                "spearman_amp1": round(float(spearmanr(s_gt, s_amp)[0]), 4),
                "pearson_s0_db": round(float(pearsonr(s_gt, s_s0)[0]), 4),
                "spearman_s0_db": round(float(spearmanr(s_gt, s_s0)[0]), 4),
                "joint_vel_mae_127": round(mae, 2),
            }

    return {
        "n_total_vel_notes": len(all_gt_v),
        "global_pearson_amp1": round(float(pearsonr(all_gt_v, all_amp_sum)[0]), 4) if len(all_gt_v) > 5 else 0.0,
        "global_pearson_s0_db": round(float(pearsonr(all_gt_v, all_s0_db)[0]), 4) if len(all_gt_v) > 5 else 0.0,
        "mean_within_mix_pearson_amp1": round(float(np.mean(within_r_amp)), 4) if within_r_amp else 0.0,
        "mean_within_mix_pearson_s0_db": round(float(np.mean(within_r_s0)), 4) if within_r_s0 else 0.0,
        "per_suite": per_suite,
    }


def run_exp_b2_patch_retrieval(
    model: StereoHarmNetV7Universal,
    val_bank: sfl.SF2Bank,
    suite_map: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]],
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-retrain cross-mix polyphonic wet->dry BYO-patch retrieval using frozen B4 `e_sym` & `amp1`."""
    # Step 1: Index all clean TimGM6mb programs via a fast 1.5s dry 3-pitch probe (`C3, C4, G4`, center pan)
    progs = list(val_bank.all_clean_progs)
    prog_to_role = {}
    for role, plist in val_bank.role_to_progs.items():
        for p in plist:
            prog_to_role[int(p)] = role
    rng_p = np.random.default_rng(777)
    probe_notes = [
        (48, 0.10, 0.65, 92),
        (60, 0.85, 1.40, 92),
        (67, 1.60, 2.15, 92),
    ]
    idx_esym = []
    idx_amp9 = []
    idx_progs = []
    for prog in progs:
        stem, _ = val_bank.render_track(
            prog=int(prog), notes=probe_notes, dur_s=2.6, sr=SR_DEFAULT,
            track_pan=0.0, key_pan_slope=0.0, detune_cents=0.0, gain_db=0.0,
            trem_hz=0.0, trem_depth=0.0, rng=rng_p,
        )
        raw = extract_b4_raw_tensors(model, stem, device=device, sr=SR_DEFAULT)
        if raw is None:
            continue
        es_list, a9_list = [], []
        T = raw["emb_t"].shape[0]
        for p_m, on_p, off_p, _ in probe_notes:
            ki = int(p_m) - MIDI_LO
            f0 = max(0, min(T - 1, int(round(on_p / HOP_S))))
            f1 = max(f0 + 1, min(T, int(round(off_p / HOP_S))))
            dt = np.arange(f1 - f0, dtype=np.float32)
            w = np.exp(-dt / 35.0)[:, None]
            es = np.sum(raw["emb_t"][f0:f1, ki, :16] * w, axis=0)
            es /= max(float(np.linalg.norm(es)), 1e-8)
            a9 = np.mean(raw["amp1"][f0:f1, ki, :], axis=0)
            a9 /= max(float(np.linalg.norm(a9)), 1e-8)
            es_list.append(es); a9_list.append(a9)
        v_es = np.mean(es_list, axis=0); v_es /= max(float(np.linalg.norm(v_es)), 1e-8)
        v_a9 = np.mean(a9_list, axis=0); v_a9 /= max(float(np.linalg.norm(v_a9)), 1e-8)
        idx_esym.append(v_es); idx_amp9.append(v_a9); idx_progs.append(int(prog))

    M_esym = np.stack(idx_esym, axis=0)  # (N_p, 16)
    M_amp9 = np.stack(idx_amp9, axis=0)  # (N_p, 9)
    M_both = np.concatenate([M_esym, M_amp9], axis=1)
    M_both /= np.maximum(np.linalg.norm(M_both, axis=1, keepdims=True), 1e-8)

    # Step 2: Query from polyphonic wet mixes (`Offline_2TrkWide_01_12` + `Offline_OctDoubled_01_08` + `TimGM6mb_R24`)
    # Extract track-averaged `e_sym` & `amp1` directly from the WET STEREO MIX (zero stem separation!)
    stats = {k: {"n": 0, "top1": 0, "top5": 0, "top10": 0, "role_top1": 0, "mrr": []} for k in ("esym_16", "amp1_9", "esym_plus_amp1")}
    for sname in ("TimGM6mb_R24", "Offline_2TrkWide_01_12", "Offline_OctDoubled_01_08"):
        for it, raw in suite_map[sname]:
            if raw is None or not it.get("meta") or "tracks" not in it["meta"]:
                continue
            ev, emb_mat = decode_from_cached(raw)
            if not ev:
                continue
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            # Group matched predicted notes by GT track_id (tests embedding quality independent of clustering errors)
            by_gt_tid: Dict[int, List[int]] = {}
            for gi, pi in p50:
                by_gt_tid.setdefault(int(it["gt"][gi]["track_id"]), []).append(pi)
            tid_to_meta = {int(t["track_id"]): t for t in it["meta"]["tracks"]}
            T = raw["emb_t"].shape[0]
            for gt_tid, pis in by_gt_tid.items():
                if len(pis) < 3 or gt_tid not in tid_to_meta:
                    continue
                true_prog = int(tid_to_meta[gt_tid]["prog"])
                if true_prog not in idx_progs:
                    continue
                true_role = prog_to_role.get(true_prog, tid_to_meta[gt_tid]["role"])
                q_es = np.mean(emb_mat[pis, :16], axis=0)
                q_es /= max(float(np.linalg.norm(q_es)), 1e-8)
                a9s = []
                for pi in pis:
                    e = ev[pi]
                    ki = max(0, min(N_KEYS - 1, int(e["pitch_midi"]) - MIDI_LO))
                    f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
                    f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
                    a9 = np.mean(raw["amp1"][f0:f1, ki, :], axis=0)
                    a9 /= max(float(np.linalg.norm(a9)), 1e-8)
                    a9s.append(a9)
                q_a9 = np.mean(a9s, axis=0); q_a9 /= max(float(np.linalg.norm(q_a9)), 1e-8)
                q_both = np.concatenate([q_es, q_a9]); q_both /= max(float(np.linalg.norm(q_both)), 1e-8)
                for key, qv, mat in (("esym_16", q_es, M_esym), ("amp1_9", q_a9, M_amp9), ("esym_plus_amp1", q_both, M_both)):
                    scores = np.matmul(mat, qv)
                    order = np.argsort(-scores)
                    ranked_progs = [idx_progs[int(j)] for j in order]
                    rank = ranked_progs.index(true_prog) + 1
                    st = stats[key]
                    st["n"] += 1
                    if rank == 1: st["top1"] += 1
                    if rank <= 5: st["top5"] += 1
                    if rank <= 10: st["top10"] += 1
                    if prog_to_role.get(ranked_progs[0], "") == true_role:
                        st["role_top1"] += 1
                    st["mrr"].append(1.0 / rank)

    out: Dict[str, Any] = {"n_catalog_patches": len(idx_progs), "chance_top1": round(1.0 / max(1, len(idx_progs)), 4), "methods": {}}
    for key, st in stats.items():
        n = max(1, st["n"])
        out["methods"][key] = {
            "n_query_tracks": st["n"],
            "top1": round(st["top1"] / n, 4),
            "top5": round(st["top5"] / n, 4),
            "top10": round(st["top10"] / n, 4),
            "role_family_top1": round(st["role_top1"] / n, 4),
            "mrr": round(float(np.mean(st["mrr"])), 4) if st["mrr"] else 0.0,
        }
    return out


def _mag_stft_subtract_stereo(mix: np.ndarray, rend: np.ndarray, sr: int = SR_DEFAULT, beta: float = 0.85) -> np.ndarray:
    """Phase-invariant stereo magnitude-STFT residual subtraction (realistic non-phase-locked VST control)."""
    n_s = min(len(mix), len(rend))
    out = np.zeros((n_s, 2), dtype=np.float32)
    for ch in range(2):
        _, _, Zm = stft(mix[:n_s, ch].astype(np.float64), fs=sr, nperseg=2048, noverlap=1536)
        _, _, Zr = stft(rend[:n_s, ch].astype(np.float64), fs=sr, nperseg=2048, noverlap=1536)
        Pm = np.abs(Zm) ** 2
        Pr = np.abs(Zr) ** 2
        # Soft spectral floor (0.04) avoids musical-noise clicks
        Pres = np.maximum(Pm - beta * Pr, 0.04 * Pm)
        gain = np.sqrt(Pres / np.maximum(Pm, 1e-18))
        Zres = Zm * gain
        _, y = istft(Zres, fs=sr, nperseg=2048, noverlap=1536)
        out[: min(n_s, len(y)), ch] = y[: min(n_s, len(y))].astype(np.float32)
    return out


def run_exp_b3_closed_loop_subtraction(
    model: StereoHarmNetV7Universal,
    val_bank: sfl.SF2Bank,
    suite_map: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]],
    device: torch.device,
) -> Dict[str, Any]:
    """External-sensor closed-loop render-and-subtract proof-of-concept on offline multi-track mixes."""
    # Select all 8 `Offline_OctDoubled_01_08` (4 oct-doubled + 4 quiet-bass) + 4 dense 3-4trk mixes from `TimGM6mb_R24`
    test_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for it, raw in suite_map["Offline_OctDoubled_01_08"]:
        if raw is not None:
            test_items.append((it, raw))
    for it, raw in suite_map["TimGM6mb_R24"]:
        if raw is not None and it.get("k_gt", 0) >= 3 and len(test_items) < 12:
            test_items.append((it, raw))

    conds = ("CL_oracle_wav", "CL_oracle_mag_stft", "CL_neighbor_mag_stft")
    agg: Dict[str, Dict[str, Any]] = {
        "B4_initial": {"m50s": [], "tp": 0, "fp": 0, "gt": 0, "qb_tp": 0, "qb_gt": 0},
    }
    for c in conds:
        agg[c] = {"m50s": [], "tp": 0, "fp": 0, "gt": 0, "new_tp": 0, "new_fp": 0, "qb_tp": 0, "qb_gt": 0}

    rng_r = np.random.default_rng(2026)
    per_clip_log = []

    for it, raw in test_items:
        wav = it["wav"]
        gt = it["gt"]
        sr = int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev0, _ = decode_from_cached(raw)
        f50_0, _, p50_0 = _greedy_match_f1(gt, ev0, 0.050, False)
        tp0 = len(p50_0)
        fp0 = len(ev0) - tp0
        matched_gt0 = {gi for gi, _ in p50_0}
        qb_gt_idx = {gi for gi, g in enumerate(gt) if g.get("is_quiet_bass", False)}
        qb_tp0 = len(qb_gt_idx & matched_gt0)

        agg["B4_initial"]["m50s"].append(f50_0)
        agg["B4_initial"]["tp"] += tp0
        agg["B4_initial"]["fp"] += fp0
        agg["B4_initial"]["gt"] += len(gt)
        agg["B4_initial"]["qb_tp"] += qb_tp0
        agg["B4_initial"]["qb_gt"] += len(qb_gt_idx)

        # Map each predicted track_id to its majority GT track metadata (to simulate oracle vs neighbor patch render)
        trks = it["meta"]["tracks"]
        pred_by_tid: Dict[int, List[Dict[str, Any]]] = {}
        for e in ev0:
            pred_by_tid.setdefault(int(e["track_id"]), []).append(e)
        # Match predicted events to GT tracks to get true track meta for oracle render
        pi_to_gt_tid = {pi: int(gt[gi]["track_id"]) for gi, pi in p50_0}
        tid_to_tr = {int(t["track_id"]): t for t in trks}

        clip_rec = {"clip_id": it["clip_id"], "b4_m50": round(f50_0, 4), "b4_tp": tp0, "n_gt": len(gt)}

        for cond in conds:
            # Render each predicted track using oracle or same-role neighbor SF2 patch
            rend_stems = []
            for p_tid, ev_list in pred_by_tid.items():
                votes = [pi_to_gt_tid[i] for i, e in enumerate(ev0) if int(e["track_id"]) == p_tid and i in pi_to_gt_tid]
                if votes:
                    gt_tid_maj = max(set(votes), key=votes.count)
                    t_meta = tid_to_tr.get(gt_tid_maj, trks[0])
                else:
                    t_meta = trks[0]
                prog_use = int(t_meta["prog"])
                if cond == "CL_neighbor_mag_stft":
                    role_pool = [p for p in val_bank.role_to_progs.get(t_meta["role"], val_bank.all_clean_progs) if p != prog_use]
                    if role_pool:
                        prog_use = int(role_pool[0])
                nts = [(int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), 88) for e in ev_list]
                st, _ = val_bank.render_track(
                    prog=prog_use, notes=nts, dur_s=dur_s, sr=sr,
                    track_pan=float(t_meta.get("pan", 0.0)), key_pan_slope=0.0,
                    detune_cents=0.0, gain_db=0.0, trem_hz=0.0, trem_depth=0.0, rng=rng_r,
                )
                rend_stems.append(st)

            if not rend_stems:
                continue
            # Fit optimal non-negative per-stem scalar gain against `wav` via least squares (energy-matched)
            n_s = wav.shape[0]
            S_mat = np.stack([s[:n_s].reshape(-1).astype(np.float64) for s in rend_stems], axis=1)
            y_vec = wav[:n_s].reshape(-1).astype(np.float64)
            gains, _, _, _ = np.linalg.lstsq(S_mat, y_vec, rcond=None)
            if cond == "CL_oracle_wav":
                gains = np.clip(gains, 0.0, 2.5)
                x_rend = np.sum([float(g) * s[:n_s] for g, s in zip(gains, rend_stems)], axis=0).astype(np.float32)
                x_res = (wav[:n_s] - x_rend).astype(np.float32)
            else:
                # For phase-invariant mag-STFT, calibrate scale by RMS projection (no phase cancellation assumed!)
                x_sum = np.sum(rend_stems, axis=0)[:n_s].astype(np.float32)
                # Optimal magnitude-STFT scale factor via power ratio on active bins
                rms_m = float(np.sqrt(np.mean(wav[:n_s].astype(np.float64) ** 2))) + 1e-8
                rms_r = float(np.sqrt(np.mean(x_sum.astype(np.float64) ** 2))) + 1e-8
                x_rend = (x_sum * (0.80 * rms_m / rms_r)).astype(np.float32)
                x_res = _mag_stft_subtract_stereo(wav[:n_s], x_rend, sr=sr, beta=0.85)

            # Run frozen B4 on the external-sensor residual `x_res`!
            raw_res = extract_b4_raw_tensors(model, x_res, device=device, sr=sr)
            ev_res, _ = decode_from_cached(raw_res)

            # Merge strictly NEW non-duplicate notes (`pitch_midi` not within 60 ms of an already-detected Pass-1 note, conf >= 0.62)
            ev_merged = list(ev0)
            added_ev = []
            for er in ev_res:
                if float(er.get("conf", 0.0)) < 0.62:
                    continue
                dup = any(
                    int(e0["pitch_midi"]) == int(er["pitch_midi"]) and abs(float(e0["onset_s"]) - float(er["onset_s"])) <= 0.060
                    for e0 in ev0
                )
                if not dup:
                    added_ev.append(er)
                    ev_merged.append(er)

            f50_m, _, p50_m = _greedy_match_f1(gt, ev_merged, 0.050, False)
            tp_m = len(p50_m)
            fp_m = len(ev_merged) - tp_m
            matched_gtm = {gi for gi, _ in p50_m}
            qb_tpm = len(qb_gt_idx & matched_gtm)

            agg[cond]["m50s"].append(f50_m)
            agg[cond]["tp"] += tp_m
            agg[cond]["fp"] += fp_m
            agg[cond]["gt"] += len(gt)
            agg[cond]["new_tp"] += (tp_m - tp0)
            agg[cond]["new_fp"] += (fp_m - fp0)
            agg[cond]["qb_tp"] += qb_tpm
            agg[cond]["qb_gt"] += len(qb_gt_idx)
            clip_rec[cond] = {"m50": round(f50_m, 4), "d_tp": tp_m - tp0, "d_fp": fp_m - fp0, "added": len(added_ev)}
        per_clip_log.append(clip_rec)

    summary = {}
    for k, d in agg.items():
        tp, fp, gt_n = d["tp"], d["fp"], max(1, d["gt"])
        rec = tp / gt_n
        prec = tp / max(1, tp + fp)
        summary[k] = {
            "mean_m50": round(float(np.mean(d["m50s"])), 4),
            "micro_rec": round(rec, 4),
            "micro_prec": round(prec, 4),
            "total_tp": int(tp),
            "total_fp": int(fp),
            "total_gt": int(d["gt"]),
            "net_new_tp": int(d.get("new_tp", 0)),
            "net_new_fp": int(d.get("new_fp", 0)),
            "quiet_bass_rec": round(d["qb_tp"] / max(1, d["qb_gt"]), 4) if d["qb_gt"] > 0 else 0.0,
            "quiet_bass_tp_gt": f"{d['qb_tp']}/{d['qb_gt']}",
        }
    return {"n_clips": len(test_items), "summary": summary, "per_clip": per_clip_log}


# =============================================================================
# 6. MAIN RUNNER
# =============================================================================
def main() -> int:
    install_strict_offline_guard()
    t0 = time.perf_counter()
    frozen_shas = verify_frozen_b4()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PROBE] Device={dev} | Frozen B4 SHAs verified: { {k: v[:8] for k, v in frozen_shas.items()} }", flush=True)

    # Load frozen B4 checkpoint strictly READ-ONLY
    ck74 = torch.load(str(_V74_DIR / "h1_v74_d256_best.pt"), map_location=dev, weights_only=False)
    m74 = StereoHarmNetV7Universal(d_model=int(ck74["d_model"]), n_heads=int(ck74["n_heads"])).to(dev).eval()
    m74.load_state_dict(ck74["model_state"])

    # Build ALL strictly offline suites (ZERO G06 dev, ZERO blind_v6)
    t_b = time.perf_counter()
    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    real_cat = v7r.RealCorpusCatalog(include_musicnet_train=False)
    e24 = v5d.build_unseen_e_suite(val_bank, sr=SR_DEFAULT)
    pitched_profs = ep_aud.audit_unseen_synth_profiles(sr=SR_DEFAULT)["passed"]
    epitched_items = []
    for i in range(12):
        w_ep, gt_ep, m_ep = v5d.generate_v5_mix(
            val_bank, pitched_profs, seed=97001 + i, dur_s=6.0, sr=SR_DEFAULT,
            mode="electronic", n_tracks_override=(3 if i < 6 else 4), force_rest_tail=False, dense_poly=True,
        )
        epitched_items.append({"clip_id": f"E_pitched_{i+1:02d}", "wav": w_ep, "gt": gt_ep, "sr": SR_DEFAULT, "meta": m_ep})
    v6_suites = v6d.build_v6_unseen_stress_suites(val_bank, sr=SR_DEFAULT)
    v73_extra = v73d.build_v73_extra_unseen_suites(val_bank, sr=SR_DEFAULT)
    v74_diag = v74d.build_v74_diagnostic_suites(val_bank, sr=SR_DEFAULT)

    suites_raw: Dict[str, List[Dict[str, Any]]] = {
        "TimGM6mb_R24": sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R"),
        "Dense4Trk_E09_16": [it for it in e24 if it["group"] == "dense_4trk"],
        "E_pitched_01_12": epitched_items,
        "SlowSwell_01_08": v6_suites["slow_swell"],
        "UnivPhys_01_12": v6_suites["univ_phys"],
        "RealHuman_01_16": v7d.build_real_human_heldout_suite(real_cat, sr=SR_DEFAULT),
        "WetDense7Plus_01_12": v73_extra["wet_dense_7p"],
        "StaccatoWet_01_08": v74_diag["staccato_wet"],
        "TightEl_01_08": v74_diag["tight_el"],
        "Offline_2TrkWide_01_12": build_offline_2trk_wide_suite(val_bank),
        "Offline_OctDoubled_01_08": build_offline_oct_quiet_suite(val_bank),
    }
    nulls_raw = {
        "rest": [it for it in e24 if it["group"] == "rest_ctrl"],
        "noise": v6_suites["noise_null"],
        "bloom": v73_extra["bloom_null"],
        "oct": v73_extra["oct_null"],
    }
    print(f"[PROBE] Built {sum(len(v) for v in suites_raw.values())} offline mixes + {sum(len(v) for v in nulls_raw.values())} nulls in {time.perf_counter()-t_b:.1f}s", flush=True)

    # Single forward pass cache across all offline clips
    t_f = time.perf_counter()
    suite_map: Dict[str, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]] = {}
    for sname, items in suites_raw.items():
        suite_map[sname] = [(it, extract_b4_raw_tensors(m74, it["wav"], device=dev, sr=int(it["sr"]))) for it in items]
    null_caches = {
        k: [(it, extract_b4_raw_tensors(m74, it["wav"], device=dev, sr=int(it["sr"]))) for it in items]
        for k, items in nulls_raw.items()
    }
    print(f"[PROBE] Cached all frozen B4 forward tensors in {time.perf_counter()-t_f:.1f}s", flush=True)

    # Cache default B4 decoded notes once so Exp A1 (clustering-only, 0.0 note drift) runs in seconds!
    default_notes_map: Dict[str, List[List[Dict[str, Any]]]] = {
        sname: [decode_from_cached(raw)[0] for _, raw in pairs]
        for sname, pairs in suite_map.items()
    }
    default_nulls = eval_safety_nulls(null_caches, {})

    def _run_cfg(label: str, *, use_default_notes: bool = False, **kw: Any) -> Dict[str, Any]:
        s_out = {}
        o2_preds: List[List[Dict[str, Any]]] = []
        for sname, pairs in suite_map.items():
            if use_default_notes:
                preds = [decode_from_cached(raw, cached_notes=cn, **kw)[0] for (_, raw), cn in zip(pairs, default_notes_map[sname])]
            else:
                preds = [decode_from_cached(raw, **kw)[0] for _, raw in pairs]
            if sname == "Offline_2TrkWide_01_12":
                o2_preds = preds
            s_out[sname] = score_suite_rich(sname, [it for it, _ in pairs], preds)
        # Sub-breakdown of Offline_2TrkWide by env_tag (C_S, C_L, Sl_L)
        o2_pairs = suite_map["Offline_2TrkWide_01_12"]
        env_sub = {}
        for et in ("C_S", "C_L", "Sl_L"):
            sub_it = [it for (it, _), _ in zip(o2_pairs, o2_preds) if it["meta"]["env_tag"] == et]
            sub_pr = [pr for (it, _), pr in zip(o2_pairs, o2_preds) if it["meta"]["env_tag"] == et]
            env_sub[et] = score_suite_rich(f"O2W_{et}", sub_it, sub_pr)
        nulls = dict(default_nulls) if use_default_notes else eval_safety_nulls(null_caches, kw)
        exk_tot = sum(s["exact_k_n"] for s in s_out.values())
        exk_den = sum(s["exact_k_den"] for s in s_out.values())
        mean_ari = round(float(np.mean([s["ari"] for s in s_out.values()])), 4)
        mean_m50 = round(float(np.mean([s["m50"] for s in s_out.values()])), 4)
        mean_off = round(float(np.mean([s["off50"] for s in s_out.values()])), 4)
        print(
            f"  [{label:22s}] meanM50={mean_m50:.4f} meanOff={mean_off:.4f} meanARI={mean_ari:.4f} ExK={exk_tot}/{exk_den} "
            f"| O2W_ARI={s_out['Offline_2TrkWide_01_12']['ari']:.4f}({s_out['Offline_2TrkWide_01_12']['exact_k']},k={s_out['Offline_2TrkWide_01_12']['mean_k_hat']:.2f}) "
            f"O2W_CL_Off={env_sub['C_L']['off50']:.4f}(sgn={env_sub['C_L']['off_sgn_ms']:+.0f}ms) "
            f"TightEl_ARI={s_out['TightEl_01_08']['ari']:.4f} D4_ARI={s_out['Dense4Trk_E09_16']['ari']:.4f} "
            f"WD7_ARI={s_out['WetDense7Plus_01_12']['ari']:.4f} OctQ_M50={s_out['Offline_OctDoubled_01_08']['m50']:.4f} "
            f"NullFP={nulls['total_fp']}",
            flush=True,
        )
        return {
            "label": label, "kwargs": kw, "mean_m50": mean_m50, "mean_off50": mean_off, "mean_ari": mean_ari,
            "total_exk": f"{exk_tot}/{exk_den}", "total_exk_n": exk_tot, "total_exk_den": exk_den,
            "suites": s_out, "o2w_by_env": env_sub, "safety_nulls": nulls,
        }

    # --- EXP A1: CLUSTERING / K-SELECTION (0.0 NOTE DRIFT) ---
    print("\n=== EXP A1: CLUSTERING & K-SELECTION CALIBRATION (0.0 NOTE DRIFT) ===", flush=True)
    exp_a1 = {}
    a1_cfgs = [
        ("B4_default", {}),
        ("A1_fullpool", {"tau_frames": None}),
        ("A1_tau60", {"tau_frames": 60.0}),
        ("A1_adaptive_tau", {"adaptive_tau": True}),
        ("A1_m65", {"merge_cos_thr": 0.65}),
        ("A1_m60", {"merge_cos_thr": 0.60}),
        ("A1_m55", {"merge_cos_thr": 0.55}),
        ("A1_d52_m62", {"dist_thr": 0.52, "merge_cos_thr": 0.62}),
        ("A1_d55_m60", {"dist_thr": 0.55, "merge_cos_thr": 0.60}),
        ("A1_dual_pan_m65", {"clust_mode": "dual_pan_gate", "merge_cos_thr": 0.65}),
        ("A1_dual_pan_m72", {"clust_mode": "dual_pan_gate", "merge_cos_thr": 0.72}),
        ("A1_silhouette_k", {"clust_mode": "silhouette_k"}),
    ]
    for lbl, kw in a1_cfgs:
        exp_a1[lbl] = _run_cfg(lbl, use_default_notes=True, **kw)

    # Verify exact L<->R swap invariance on `dual_pan_gate` & `silhouette_k` (4 clips)
    swap_checks = {}
    for lbl, kw in (("B4_default", {}), ("A1_dual_pan_m65", {"clust_mode": "dual_pan_gate", "merge_cos_thr": 0.65}), ("A1_silhouette_k", {"clust_mode": "silhouette_k"})):
        max_dt = 0.0
        min_ari = 1.0
        for it, raw in suite_map["Offline_2TrkWide_01_12"][:4]:
            ev_o, _ = decode_from_cached(raw, **kw)
            raw_sw = extract_b4_raw_tensors(m74, it["wav"][:, ::-1].copy(), device=dev, sr=int(it["sr"]))
            ev_s, _ = decode_from_cached(raw_sw, **kw)
            assert len(ev_o) == len(ev_s), f"swap len mismatch {lbl}"
            for a, b in zip(ev_o, ev_s):
                assert a["pitch_midi"] == b["pitch_midi"]
                max_dt = max(max_dt, abs(a["onset_s"] - b["onset_s"]), abs(a["offset_s"] - b["offset_s"]))
            pairs_id = [(i, i) for i in range(len(ev_o))]
            ari_sw = _ari_from_pairs(ev_o, ev_s, pairs_id)
            if ari_sw is not None:
                min_ari = min(min_ari, float(ari_sw))
        swap_checks[lbl] = {"max_note_diff": max_dt, "min_swap_ari": min_ari}
    print(f"  Swap invariance checks: {swap_checks}", flush=True)

    # --- EXP A2: PASS-2 vs PASS-1 DECOUPLING / ASYMMETRIC BLENDING ---
    print("\n=== EXP A2: PASS-2 vs PASS-1 LOGIT DECOUPLING ===", flush=True)
    exp_a2 = {}
    a2_cfgs = [
        ("A2_p1_only", {"alpha_on": 0.0, "alpha_off": 0.0, "alpha_fr": 0.0}),
        ("A2_p1on_p2offfr", {"alpha_on": 0.0, "alpha_off": 1.0, "alpha_fr": 1.0}),
        ("A2_on_blend_05", {"alpha_on": 0.5, "alpha_off": 1.0, "alpha_fr": 1.0}),
        ("A2_on_asym_05", {"beta_on_del": 0.50, "alpha_off": 1.0, "alpha_fr": 1.0}),
        ("A2_on_asym_025", {"beta_on_del": 0.25, "alpha_off": 1.0, "alpha_fr": 1.0}),
    ]
    for lbl, kw in a2_cfgs:
        exp_a2[lbl] = _run_cfg(lbl, **kw)

    # --- EXP A3: OFFSET GATE (`vf < 0.65` CAP) SWEEP ---
    print("\n=== EXP A3: ENV_C_L FREE-RINGING OFFSET GATE SWEEP ===", flush=True)
    exp_a3 = {}
    a3_cfgs = [
        ("A3_vfcap_080", {"off_vf_cap": 0.80}),
        ("A3_vfcap_092", {"off_vf_cap": 0.92}),
        ("A3_vfcap_101", {"off_vf_cap": 1.01}),
        ("A3_off038_vf085", {"off_thr": 0.38, "off_vf_cap": 0.85}),
        ("A3_off038_vf101", {"off_thr": 0.38, "off_vf_cap": 1.01}),
        ("A3_fr045_vf085", {"fr_thr": 0.45, "off_vf_cap": 0.85}),
        ("A3_fr050_vf085", {"fr_thr": 0.50, "off_vf_cap": 0.85}),
    ]
    for lbl, kw in a3_cfgs:
        exp_a3[lbl] = _run_cfg(lbl, **kw)

    # --- EXP B1: ZERO-RETRAIN VELOCITY READOUT ---
    print("\n=== EXP B1: STEP 3 ZERO-RETRAIN VELOCITY READOUT FEASIBILITY ===", flush=True)
    exp_b1 = run_exp_b1_velocity(suite_map)
    print(f"  B1 summary: {json.dumps(exp_b1, indent=2)}", flush=True)

    # --- EXP B2: ZERO-RETRAIN CROSS-MIX PATCH RETRIEVAL ---
    print("\n=== EXP B2: STEP 3 ZERO-RETRAIN CROSS-MIX WET->DRY PATCH RETRIEVAL ===", flush=True)
    exp_b2 = run_exp_b2_patch_retrieval(m74, val_bank, suite_map, device=dev)
    print(f"  B2 summary: {json.dumps(exp_b2, indent=2)}", flush=True)

    # --- EXP B3: CLOSED-LOOP EXTERNAL-SENSOR RENDER-AND-SUBTRACT ---
    print("\n=== EXP B3: STEP 3 CLOSED-LOOP RENDER-AND-SUBTRACT EXTERNAL SENSOR ===", flush=True)
    exp_b3 = run_exp_b3_closed_loop_subtraction(m74, val_bank, suite_map, device=dev)
    print(f"  B3 summary: {json.dumps(exp_b3['summary'], indent=2)}", flush=True)

    out_obj = {
        "schema": "b4_staged_hybrid_offline_probe_v1.0",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(dev),
        "wall_s": round(time.perf_counter() - t0, 2),
        "frozen_b4_shas": frozen_shas,
        "offline_guard": "STRICT_ZERO_G06_DEV_ZERO_6_OF_6_RETIRED_BLINDS",
        "exp_a1_clustering": exp_a1,
        "exp_a1_swap_invariance": swap_checks,
        "exp_a2_pass2_decoupling": exp_a2,
        "exp_a3_offset_gate": exp_a3,
        "exp_b1_velocity": exp_b1,
        "exp_b2_patch_retrieval": exp_b2,
        "exp_b3_closed_loop_subtraction": exp_b3,
    }
    out_p = _THIS_DIR / "b4_offline_hybrid_probe_results.json"
    out_bytes = (json.dumps(out_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_p.write_bytes(out_bytes)
    print(f"\n[DONE] Wrote {out_p} ({len(out_bytes)} B, SHA={hashlib.sha256(out_bytes).hexdigest()}, wall={out_obj['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
