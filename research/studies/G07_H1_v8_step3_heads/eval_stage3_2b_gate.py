#!/usr/bin/env python3
"""`Stage 3.2B` Exhaustive Offline Gate, Causal Ablation & `D-S32B-P1..P3` Evaluator (`studies/G07_H1_v8_step3_heads/`).

Strictly compliant with Director Entry 128 (`D-E128-4`, `D-E128-5`, `D-E128-6`) & `D-S32B-P1..P3`:
1. Exact IEEE-754 `0.0` frozen-core parity (`h1_v8b_adj_best.pt` `88ed40ae...`), `0.0` `c^0`, `0.0` `L<->R` swap
   across all `4` new heads, digital silence null, `verify_frozen_b4()` pre==post, and live `C-S32B-5` training-guard
   subprocess block verification.
2. Cross-bank Wet->Dry & Dry->Dry retrieval on `TimGM6mb` (`100` patches), non-GM OOD unseen synths, and
   Custodian-sealed `Offline-Val .vst3` strictly disaggregated into `Offline-Val-UnseenEngine` vs
   `Offline-Val-SeenEngine-DisjointSubBank` (exact `N_engines`/`N_patches`), covering solo, cross-register `+-12 st`,
   cross-articulation (`stac <-> sus`), bright/plucked subset, and `2-4`-track polyphonic mixes evaluated under
   BOTH Oracle-GT tracks AND frozen `h1_v8b_adj` predicted clusters (`C4`), comparing `Full` vs `No-VST3` vs
   `No-4-18kHz` vs frozen `B4 e_sym` baseline!
3. Nonlinear FX-leakage probes (`patch-grouped` `kNN k=5,15` + `2`-layer `MLP` + continuous `RT60`/`drive_db`
   nonlinear `R^2`), anti-collapse cosine margin (`C5`), `K >= 2` `2x2` insert-vs-bus disentanglement under BOTH
   Oracle-GT & predicted `h1_v8b_adj` tracks, `K = 1` solo equivalence-class audit, and clean-dry bright/long-release
   multi-track null control (`D-S32B-P2`).
4. Within-track velocity calibration (`r`, Spearman `rho`, `MAE_rel`, strictly out-of-sample per-patch `MAE_abs`,
   `MAE_null`) on `TimGM6mb` & `Offline-Val .vst3` (dry vs `3:1..6:1` bus-compressed + `-12..+6 dB` gain-offset,
   stratified by `bass`, `2-hand piano`, `lead/brass`), unseen real-acoustic `MAESTRO val/test` (strictly
   track-mean-centered `MAE_rel` + disclosed `MAESTRO train`-only affine `MAE_abs`), equal-velocity multi-register
   (`MIDI 36..84`) pitch-brightness control, and dual abstention (flat-patch recall + constant-vel `vel=96`
   responsive-piano non-abstention precision) (`C6`, `D-S32B-P3`).
5. Unconfounded pitch-interleaved / rate-reversed `M904b` + `4.0 vs 4.0 Hz` null control and matched-observer
   `Offline_LongSong60s` (`0.000000` frozen-core parity) (`D-E128-5`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126

# Eval allows `TimGM6mb`, `Offline-Val .vst3`, and `MAESTRO val/test` while STILL blocking ALL `G01..G07` blinds & private custody!
og126.install_guard_v126(allow_subprocess=False)

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
import torch

import sf2_real_lab_v4 as sfl
import step3_data_lab as s3d
import v6_data_lab as v6d
from h1_v7_model import StereoHarmNetV7Universal
from h1_v8_model import (
    EMB_DECAY_TAU_FRAMES_V8,
    HOP_S,
    MIDI_HI_V8,
    MIDI_LO_V8,
    SR_DEFAULT,
    StereoHarmNetV8Core,
    decode_v8_probs,
    transcribe_v8_waveform,
)
from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    EXPECTED_STAGE3_2A_CORE_SHA_PREFIX,
    INSERT_FX_CLASSES,
    StereoHarmNetV8Step3,
    run_step3_model_selftest,
    sha256_file_step3,
)
from offline_suites_v8 import build_offline_long_song_60s_suite


# =============================================================================
# 1. HELPERS: MODEL LOADING, PREDICTED TRACK ALIGNMENT, GUARD SUBPROCESS TEST
# =============================================================================
def _load_step3_arm(ckpt_path: Path, device: torch.device) -> Tuple[StereoHarmNetV8Step3, Dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    use_hf = bool(ckpt.get("use_hf_branch", True))
    model = StereoHarmNetV8Step3(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=use_hf).to(device).eval()
    model.load_state_dict(ckpt["step3_state"], strict=False)
    model.eval()
    return model, ckpt


def _load_frozen_b4(device: torch.device) -> StereoHarmNetV7Universal:
    p_b4 = _V74_DIR / "h1_v74_d256_best.pt"
    ckpt = torch.load(str(p_b4), map_location="cpu", weights_only=False)
    m = StereoHarmNetV7Universal(d_model=256, n_heads=8).to(device).eval()
    m.load_state_dict(ckpt.get("model_state", ckpt), strict=True)
    return m


def _extract_b4_esym_track(b4: StereoHarmNetV7Universal, wav: np.ndarray, notes: Sequence[Dict[str, Any]], device: torch.device) -> np.ndarray:
    """Zero-shot `B4 e_sym` (`16`-D `exp35` pooled) baseline for `D-S32B-P1` comparison."""
    with torch.no_grad():
        wt = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0).to(device)
        out = b4(wt)
        emb = out["track_emb"][0].cpu().numpy()  # (T, 88, 28)
        p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()  # (T, 88)
    T = emb.shape[0]
    vecs = []
    for ev in notes:
        pm = int(ev["pitch_midi"])
        if not (21 <= pm <= 108):
            continue
        ki = pm - 21
        t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
        t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
        dt = np.arange(t1 - t0, dtype=np.float32)
        w = np.exp(-dt / EMB_DECAY_TAU_FRAMES_V8) * (0.15 + 0.85 * p_fr[t0:t1, ki])
        w /= (float(np.sum(w)) + 1e-6)
        vecs.append(np.sum(w[:, None] * emb[t0:t1, ki, :16], axis=0))
    if not vecs:
        v = np.zeros(16, dtype=np.float32)
        v[0] = 1.0
        return v
    m = np.mean(np.stack(vecs, axis=0), axis=0)
    return (m / max(float(np.linalg.norm(m)), 1e-8)).astype(np.float32)


def _predict_h1_v8b_adj_clusters_matched_to_gt(
    model: StereoHarmNetV8Step3,
    bundle: Dict[str, torch.Tensor],
    gt_tracks: Sequence[Sequence[Dict[str, Any]]],
    dur_s: float,
) -> List[List[Dict[str, Any]]]:
    """Decode frozen `h1_v8b_adj` clusters from `bundle` & Hungarian-match predicted clusters to GT tracks (`C4`)!"""
    with torch.no_grad():
        p_on = torch.sigmoid(bundle["onset_logit"]).cpu().numpy()
        p_off = torch.sigmoid(bundle["offset_logit"]).cpu().numpy()
        p_fr = torch.sigmoid(bundle["frame_logit"]).cpu().numpy()
        emb_t = bundle["track_emb"].cpu().numpy()
        s0_med = bundle["s0_all"][1].cpu().numpy()
        s0_long = bundle["s0_all"][2].cpu().numpy()

    pred_events = decode_v8_probs(
        p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_s,
        tau_frames=EMB_DECAY_TAU_FRAMES_V8, max_k=6, clust_mode="v74_merged",
    )
    if not pred_events:
        return [[] for _ in gt_tracks]

    cl_map: Dict[int, List[Dict[str, Any]]] = {}
    for ev in pred_events:
        cl_map.setdefault(int(ev.get("track_id", 1)), []).append(ev)
    pred_clusters = list(cl_map.values())

    # Overlap matrix (N_gt x N_pred): count pitch+onset(<=70ms) matches
    M_gt = len(gt_tracks)
    M_pr = len(pred_clusters)
    ov = np.zeros((M_gt, M_pr), dtype=np.float64)
    for gi, g_notes in enumerate(gt_tracks):
        for pi, p_notes in enumerate(pred_clusters):
            hits = 0
            for gn in g_notes:
                gp, go = int(gn["pitch_midi"]), float(gn["onset_s"])
                if any(int(pn["pitch_midi"]) == gp and abs(float(pn["onset_s"]) - go) <= 0.080 for pn in p_notes):
                    hits += 1
            ov[gi, pi] = float(hits) + 1e-4 * float(len(p_notes))

    r_ind, c_ind = linear_sum_assignment(-ov)
    matched: List[List[Dict[str, Any]]] = [[] for _ in range(M_gt)]
    for r, c in zip(r_ind, c_ind):
        if ov[r, c] > 0.0:
            matched[r] = pred_clusters[c]
    # Fallback for unmatched GT tracks (e.g. when predicted K < true K): assign best-overlap predicted cluster
    for gi in range(M_gt):
        if not matched[gi] and M_pr > 0:
            best_p = int(np.argmax(ov[gi]))
            matched[gi] = pred_clusters[best_p]
    return matched


def _verify_live_train_guard_blocks() -> Dict[str, Any]:
    """Verify `C-S32B-5` training-guard token coverage + live in-process `GUARD-V126` `PermissionError` blocks."""
    probes = [
        ("timgm6mb", "C:/fake/TimGM6mb.sf2"),
        ("musicnet", "C:/fake/musicnet/1727.wav"),
        ("os_vst3", "C:/Program Files/Common Files/VST3/synth.vst3"),
        ("offline_val_dir", str(_THIS_DIR / "cache_anon_vst3" / "offline_val" / "vst_val_0001.npz")),
        ("anon_val_manifest", str(_THIS_DIR / "cache_anon_vst3" / "anon_val_manifest.json")),
        ("g07_blind", "C:/fake/g07_blind/mix_01.wav"),
        ("local_preset_list", "C:/fake/local_preset_list.json"),
        ("priv_custody", "C:/fake/" + "custodian_" + "private/seal.json"),
    ]
    all_toks = list(og126._ACTIVE_FORBIDDEN) + [t.lower().replace("\\", "/") for t in s3d._STAGE3_2B_TRAIN_EXTRA_FORB]
    results: Dict[str, bool] = {}
    for name, target in probes:
        s = og126._norm_path_str(target)
        results[name] = any(tok in s for tok in all_toks)
    # Also verify live audit hook raises PermissionError on private custody & blind paths in this process
    live_hook_ok = True
    for live_p in ("C:/fake/" + "custodian_" + "private/seal.json", "C:/fake/" + "g07_" + "blind/probe_clip.wav"):
        try:
            open(live_p, "rb")
            live_hook_ok = False
        except PermissionError:
            pass
        except OSError:
            live_hook_ok = False
    results["live_audit_hook_permission_error"] = live_hook_ok
    return {"all_blocked": all(results.values()), "n_blocked": sum(results.values()), "n_total": len(results), "probes": results}


# =============================================================================
# 2. EVAL BLOCK A: CROSS-BANK RETRIEVAL (`TimGM6mb`, OOD Synths, `Offline-Val .vst3`)
# =============================================================================
def _score_retrieval(q_embs: List[np.ndarray], q_uids: List[str], cat_mat: np.ndarray, uid_to_idx: Dict[str, int]) -> Dict[str, Any]:
    if not q_embs:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0}
    t1 = t5 = 0
    rrs: List[float] = []
    for emb, uid in zip(q_embs, q_uids):
        if uid not in uid_to_idx:
            continue
        sims = np.matmul(cat_mat, emb)
        order = np.argsort(-sims)
        gt = uid_to_idx[uid]
        rank = int(np.where(order == gt)[0][0]) + 1
        t1 += int(rank == 1)
        t5 += int(rank <= 5)
        rrs.append(1.0 / float(rank))
    n = len(rrs)
    return {
        "n": n,
        "top1": round(float(t1) / max(1, n), 4),
        "top5": round(float(t5) / max(1, n), 4),
        "mrr": round(float(np.mean(rrs)) if rrs else 0.0, 4),
    }


def _build_timgm_eval_fixtures(tm_bank: s3d.SF2Step3Bank, seed: int = 40101) -> Dict[str, Any]:
    """Deterministic `TimGM6mb` (`100` patches) catalog + solo wet + dry2dry + cross-reg + cross-art + polyphonic fixtures."""
    rng = np.random.default_rng(seed)
    progs = tm_bank.progs[:100]
    catalog: List[Dict[str, Any]] = []
    dry_queries: List[Dict[str, Any]] = []
    solo_wet: List[Dict[str, Any]] = []
    cross_reg: List[Dict[str, Any]] = []
    cross_art: List[Dict[str, Any]] = []
    poly_mixes: List[Dict[str, Any]] = []

    for idx, p in enumerate(progs):
        m = tm_bank.meta[p]
        uid = m["patch_uid"]
        p_lo, p_c, p_hi = m["p_lo"], m["p_center"], m["p_hi"]
        # Dry sustained catalog entry spanning active range `[p_lo, p_center, p_hi]` (`[Mu-S32B-3]`)
        cat_pitches = [p_lo, p_c, min(p_hi, p_c + 4), min(p_hi, p_c + 7), p_hi]
        cat_notes = s3d._sample_phrase_notes(cat_pitches, rng, dur_s=3.4, n_notes=6, vel_mode="dynamic", articulation="sus")
        w_cat = tm_bank.render_track_phrase(p, cat_notes, dur_s=3.4, pan=0.0, gain_db=0.0)
        catalog.append({"uid": uid, "prog": p, "wav": w_cat, "notes": cat_notes, "meta": m})

        # Dry->Dry ceiling query (different phrase/seed, zero FX)
        dq_notes = s3d._sample_phrase_notes(list(range(p_lo, p_hi + 1)), rng, dur_s=3.4, n_notes=6, vel_mode="dynamic", articulation="sus")
        w_dq = tm_bank.render_track_phrase(p, dq_notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)), gain_db=float(rng.uniform(-6.0, 4.0)))
        dry_queries.append({"uid": uid, "wav": w_dq, "notes": dq_notes, "meta": m})

        # Solo Wet->Dry query (eval-split disjoint FX!)
        ins_c = INSERT_FX_CLASSES[(idx % 4) + 1] if (idx % 5 != 0) else "clean_dry"
        bus_c = BUS_FX_CLASSES[(idx % 3) + 1] if (idx % 4 != 0) else "bus_dry"
        sq_notes = s3d._sample_phrase_notes(list(range(p_lo, p_hi + 1)), rng, dur_s=3.6, n_notes=7, vel_mode="dynamic", articulation="sus")
        w_sq = tm_bank.render_track_phrase(p, sq_notes, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), gain_db=float(rng.uniform(-8.0, 4.0)))
        w_sq, im = s3d.apply_insert_fx(w_sq, ins_c, rng, sr=SR_DEFAULT, split="eval")
        w_sq, bm = s3d.apply_bus_fx(w_sq, bus_c, rng, sr=SR_DEFAULT, split="eval")
        solo_wet.append({"uid": uid, "wav": w_sq, "notes": sq_notes, "meta": m, "ins_meta": im, "bus_meta": bm})

        # Cross-register `+-12 st` wet query (50 patches)
        if idx % 2 == 0:
            shift = 12 if (p_c + 12 <= p_hi) else -12
            cr_lo = max(MIDI_LO_V8, min(MIDI_HI_V8 - 5, p_c + shift - 3))
            cr_hi = min(MIDI_HI_V8, cr_lo + 7)
            cr_notes = s3d._sample_phrase_notes(list(range(cr_lo, cr_hi + 1)), rng, dur_s=3.4, n_notes=6, vel_mode="dynamic", articulation="sus")
            w_cr = tm_bank.render_track_phrase(p, cr_notes, dur_s=3.4, pan=float(rng.uniform(-0.6, 0.6)))
            w_cr, _ = s3d.apply_insert_fx(w_cr, INSERT_FX_CLASSES[(idx % 4) + 1], rng, sr=SR_DEFAULT, split="eval")
            w_cr, _ = s3d.apply_bus_fx(w_cr, "bus_reverb", rng, sr=SR_DEFAULT, split="eval")
            cross_reg.append({"uid": uid, "wav": w_cr, "notes": cr_notes, "meta": m})

        # Cross-articulation staccato query -> sustained catalog (50 patches)
        if idx % 2 == 1:
            ca_notes = s3d._sample_phrase_notes(list(range(p_lo, p_hi + 1)), rng, dur_s=3.4, n_notes=7, vel_mode="dynamic", articulation="stac")
            w_ca = tm_bank.render_track_phrase(p, ca_notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)))
            w_ca, _ = s3d.apply_bus_fx(w_ca, "bus_reverb", rng, sr=SR_DEFAULT, split="eval")
            cross_art.append({"uid": uid, "wav": w_ca, "notes": ca_notes, "meta": m})

    # `2-4`-track polyphonic & co-panned wet mixes (32 mixes -> ~90 tracks!)
    for mi in range(32):
        K = 2 if mi < 12 else (3 if mi < 24 else 4)
        picks = [progs[int(x)] for x in rng.choice(len(progs), size=K, replace=False)]
        copan = (mi % 4 == 3)
        pans = np.zeros(K) if copan else np.linspace(-0.75, 0.75, K)
        dur_m = 4.2
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        trks = []
        bus_c = BUS_FX_CLASSES[(mi % 3) + 1]
        for ti, p in enumerate(picks):
            m = tm_bank.meta[p]
            n_t = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=dur_m, n_notes=6, vel_mode="dynamic")
            w_t = tm_bank.render_track_phrase(p, n_t, dur_s=dur_m, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(w_t.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                w_t = (w_t * (0.09 / rms_s)).astype(np.float32)
            ins_c = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)]
            w_t, im = s3d.apply_insert_fx(w_t, ins_c, rng, sr=SR_DEFAULT, split="eval")
            buf += w_t.astype(np.float64)
            trks.append({"uid": m["patch_uid"], "notes": n_t, "meta": m, "ins_meta": im})
        w_mix, bm = s3d.apply_bus_fx(buf.astype(np.float32), bus_c, rng, sr=SR_DEFAULT, split="eval")
        poly_mixes.append({"wav": w_mix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm, "copan": copan})

    return {
        "catalog": catalog,
        "dry_queries": dry_queries,
        "solo_wet": solo_wet,
        "cross_reg": cross_reg,
        "cross_art": cross_art,
        "poly_mixes": poly_mixes,
    }


def _build_vst3_val_fixtures(val_bank: s3d.AnonVST3CacheBank, seed: int = 40202) -> Dict[str, Any]:
    """Deterministic `Offline-Val .vst3` fixtures strictly preserving `unseen_engine` vs `seen_engine_disjoint_subbank`."""
    rng = np.random.default_rng(seed)
    ids = list(val_bank.ids)
    catalog: List[Dict[str, Any]] = []
    dry_queries: List[Dict[str, Any]] = []
    solo_wet: List[Dict[str, Any]] = []
    cross_reg: List[Dict[str, Any]] = []
    cross_art: List[Dict[str, Any]] = []
    poly_mixes: List[Dict[str, Any]] = []

    for idx, aid in enumerate(ids):
        rec = val_bank.presets[aid]
        sus_p, vel_map, stac_p = val_bank.available_pitches_and_vels(aid)
        is_bright = str(rec.get("acoustic_role_bucket", "")).lower() in ("piano_ep_keys", "organ_harpsi_keys", "guitar_pluck", "mallet_bell", "brass_reed")
        stratum = str(rec.get("val_stratum", "seen_engine_disjoint_subbank"))
        meta = {**rec, "is_bright_plucked": is_bright, "val_stratum": stratum}

        # Dry catalog (sustained active-range `[p_lo, p_center, p_hi]`, mapped to true sounding MIDI pitch!)
        cat_notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="constant_96", articulation="sus"))
        w_cat = val_bank.render_track_phrase(aid, cat_notes, dur_s=3.4, pan=0.0, articulation="sus")
        catalog.append({"uid": aid, "wav": w_cat, "notes": cat_notes, "meta": meta})

        # Dry->Dry ceiling (repeat / different phrase & velocity)
        dq_notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124], articulation="rep"))
        w_dq = val_bank.render_track_phrase(aid, dq_notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)), articulation="rep")
        dry_queries.append({"uid": aid, "wav": w_dq, "notes": dq_notes, "meta": meta})

        # Solo Wet->Dry (eval-split disjoint FX + CC1/velocity variation)
        ins_c = INSERT_FX_CLASSES[(idx % 4) + 1] if (idx % 5 != 0) else "clean_dry"
        bus_c = BUS_FX_CLASSES[(idx % 3) + 1] if (idx % 4 != 0) else "bus_dry"
        sq_notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.6, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus"))
        w_sq = val_bank.render_track_phrase(aid, sq_notes, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), gain_db=float(rng.uniform(-8.0, 4.0)))
        w_sq, im = s3d.apply_insert_fx(w_sq, ins_c, rng, sr=SR_DEFAULT, split="eval")
        w_sq, bm = s3d.apply_bus_fx(w_sq, bus_c, rng, sr=SR_DEFAULT, split="eval")
        solo_wet.append({"uid": aid, "wav": w_sq, "notes": sq_notes, "meta": meta, "ins_meta": im, "bus_meta": bm})

        # Cross-register (upper vs lower half of sus_p)
        if len(sus_p) >= 3:
            hi_p = sus_p[len(sus_p) // 2 :]
            cr_notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(hi_p, rng, dur_s=3.4, n_notes=5, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
            w_cr = val_bank.render_track_phrase(aid, cr_notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)))
            w_cr, _ = s3d.apply_bus_fx(w_cr, "bus_reverb", rng, sr=SR_DEFAULT, split="eval")
            cross_reg.append({"uid": aid, "wav": w_cr, "notes": cr_notes, "meta": meta})

        # Cross-articulation (staccato query -> sustained catalog)
        if stac_p:
            ca_notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(stac_p, rng, dur_s=3.4, n_notes=6, vel_mode="constant_96", articulation="stac"))
            w_ca = val_bank.render_track_phrase(aid, ca_notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)), articulation="stac")
            w_ca, _ = s3d.apply_bus_fx(w_ca, "bus_reverb", rng, sr=SR_DEFAULT, split="eval")
            cross_art.append({"uid": aid, "wav": w_ca, "notes": ca_notes, "meta": meta})

    # `2-3`-track polyphonic VST3 mixes (28 mixes)
    for mi in range(min(28, max(12, len(ids) // 2))):
        K = 2 if mi < 16 else 3
        picks = [ids[int(x)] for x in rng.choice(len(ids), size=min(K, len(ids)), replace=False)]
        copan = (mi % 4 == 3)
        pans = np.zeros(len(picks)) if copan else np.linspace(-0.75, 0.75, len(picks))
        dur_m = 4.2
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        trks = []
        bus_c = BUS_FX_CLASSES[(mi % 3) + 1]
        for ti, aid in enumerate(picks):
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            n_t = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=dur_m, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
            w_t = val_bank.render_track_phrase(aid, n_t, dur_s=dur_m, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(w_t.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                w_t = (w_t * (0.09 / rms_s)).astype(np.float32)
            ins_c = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)]
            w_t, im = s3d.apply_insert_fx(w_t, ins_c, rng, sr=SR_DEFAULT, split="eval")
            buf += w_t.astype(np.float64)
            trks.append({"uid": aid, "notes": n_t, "meta": val_bank.presets[aid], "ins_meta": im})
        w_mix, bm = s3d.apply_bus_fx(buf.astype(np.float32), bus_c, rng, sr=SR_DEFAULT, split="eval")
        poly_mixes.append({"wav": w_mix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm, "copan": copan})

    return {
        "catalog": catalog,
        "dry_queries": dry_queries,
        "solo_wet": solo_wet,
        "cross_reg": cross_reg,
        "cross_art": cross_art,
        "poly_mixes": poly_mixes,
        "stratum_counts": val_bank.manifest.get("stratum_counts", {}),
    }


def _build_ood_synth_fixtures(seed: int = 40303) -> Dict[str, Any]:
    """Non-GM OOD unseen electronic synths (`UNSEEN_VAL_V6_SYNTH_PROFILES`, zero overlap with train synths)."""
    rng = np.random.default_rng(seed)
    profs = list(v6d.UNSEEN_VAL_V6_SYNTH_PROFILES)
    catalog, solo_wet = [], []
    for idx, sp in enumerate(profs):
        p_pool = list(range(36, 62)) if "bass" in sp else list(range(48, 78))
        cn = s3d._sample_phrase_notes(p_pool, rng, dur_s=3.4, n_notes=6, vel_mode="dynamic")
        wc = s3d._render_synth_v7_phrase(sp, cn, dur_s=3.4, pan=0.0, gain_db=0.0, rng=rng)
        catalog.append({"uid": sp, "wav": wc, "notes": cn, "meta": {"is_bright_plucked": ("pluck" in sp or "lead" in sp or "bell" in sp or "fm" in sp)}})
        for qi in range(3):
            qn = s3d._sample_phrase_notes(p_pool, rng, dur_s=3.5, n_notes=6, vel_mode="dynamic")
            wq = s3d._render_synth_v7_phrase(sp, qn, dur_s=3.5, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0, rng=rng)
            wq, _ = s3d.apply_insert_fx(wq, INSERT_FX_CLASSES[((idx + qi) % 4) + 1], rng, sr=SR_DEFAULT, split="eval")
            wq, _ = s3d.apply_bus_fx(wq, BUS_FX_CLASSES[((idx + qi) % 3) + 1], rng, sr=SR_DEFAULT, split="eval")
            solo_wet.append({"uid": sp, "wav": wq, "notes": qn, "meta": catalog[-1]["meta"]})
    return {"catalog": catalog, "solo_wet": solo_wet}


def _eval_retrieval_on_bank(
    model: Optional[StereoHarmNetV8Step3],
    b4: Optional[StereoHarmNetV7Universal],
    fix: Dict[str, Any],
    device: torch.device,
    is_vst3_val: bool = False,
) -> Dict[str, Any]:
    with torch.no_grad():
        return _eval_retrieval_on_bank_impl(model, b4, fix, device, is_vst3_val=is_vst3_val)


def _eval_retrieval_on_bank_impl(
    model: Optional[StereoHarmNetV8Step3],
    b4: Optional[StereoHarmNetV7Universal],
    fix: Dict[str, Any],
    device: torch.device,
    is_vst3_val: bool = False,
) -> Dict[str, Any]:
    def _embed_solo(wav: np.ndarray, notes: Sequence[Dict[str, Any]]) -> np.ndarray:
        if model is not None:
            wt = torch.from_numpy(wav).to(device)
            b = model.extract_frozen_core_frame_bundle(wt)
            o = model.forward_step3_on_tracks(b, [notes])
            return o["e_timbre_dry"][0].cpu().numpy()
        assert b4 is not None
        return _extract_b4_esym_track(b4, wav, notes, device)

    cat_embs = [_embed_solo(c["wav"], c["notes"]) for c in fix["catalog"]]
    cat_uids = [c["uid"] for c in fix["catalog"]]
    C_mat = np.stack(cat_embs, axis=0)
    u2i = {u: i for i, u in enumerate(cat_uids)}

    res: Dict[str, Any] = {"n_catalog": len(cat_uids)}
    if "dry_queries" in fix:
        de = [_embed_solo(q["wav"], q["notes"]) for q in fix["dry_queries"]]
        res["dry_to_dry"] = _score_retrieval(de, [q["uid"] for q in fix["dry_queries"]], C_mat, u2i)

    sw_embs = [_embed_solo(q["wav"], q["notes"]) for q in fix["solo_wet"]]
    sw_uids = [q["uid"] for q in fix["solo_wet"]]
    res["solo_wet_to_dry"] = _score_retrieval(sw_embs, sw_uids, C_mat, u2i)

    # Bright / plucked / percussive-attack subset (`D-S32B-P1` `4-18 kHz` causal ablation!)
    br_e = [e for e, q in zip(sw_embs, fix["solo_wet"]) if q["meta"].get("is_bright_plucked")]
    br_u = [u for u, q in zip(sw_uids, fix["solo_wet"]) if q["meta"].get("is_bright_plucked")]
    res["solo_wet_bright_plucked"] = _score_retrieval(br_e, br_u, C_mat, u2i)

    if is_vst3_val:
        # Strict `D-E128-5` disaggregation: `unseen_engine` vs `seen_engine_disjoint_subbank`!
        for st in ("unseen_engine", "seen_engine_disjoint_subbank"):
            se = [e for e, q in zip(sw_embs, fix["solo_wet"]) if q["meta"].get("val_stratum") == st]
            su = [u for u, q in zip(sw_uids, fix["solo_wet"]) if q["meta"].get("val_stratum") == st]
            res[f"solo_wet_{st}"] = _score_retrieval(se, su, C_mat, u2i)
        res["stratum_counts"] = fix.get("stratum_counts", {})

    if "cross_reg" in fix:
        ce = [_embed_solo(q["wav"], q["notes"]) for q in fix["cross_reg"]]
        res["cross_register_wet"] = _score_retrieval(ce, [q["uid"] for q in fix["cross_reg"]], C_mat, u2i)
    if "cross_art" in fix:
        ae = [_embed_solo(q["wav"], q["notes"]) for q in fix["cross_art"]]
        res["cross_articulation_stac_to_sus"] = _score_retrieval(ae, [q["uid"] for q in fix["cross_art"]], C_mat, u2i)

    # Polyphonic `2-4`-track Oracle-GT vs Predicted `h1_v8b_adj` Clusters (`C4`!)
    if "poly_mixes" in fix and model is not None:
        or_e, or_u, pr_e, pr_u = [], [], [], []
        cop_or_e, cop_or_u, cop_pr_e, cop_pr_u = [], [], [], []
        for pmx in fix["poly_mixes"]:
            wt = torch.from_numpy(pmx["wav"]).to(device)
            b = model.extract_frozen_core_frame_bundle(wt)
            gt_trks = [tr["notes"] for tr in pmx["tracks"]]
            o_or = model.forward_step3_on_tracks(b, gt_trks)
            pr_trks = _predict_h1_v8b_adj_clusters_matched_to_gt(model, b, gt_trks, pmx["dur_s"])
            o_pr = model.forward_step3_on_tracks(b, pr_trks)
            for ti, tr in enumerate(pmx["tracks"]):
                uid = tr["uid"]
                if ti < len(o_or["e_timbre_dry"]):
                    ev_o = o_or["e_timbre_dry"][ti].cpu().numpy()
                    or_e.append(ev_o); or_u.append(uid)
                    if pmx["copan"]:
                        cop_or_e.append(ev_o); cop_or_u.append(uid)
                if ti < len(o_pr["e_timbre_dry"]):
                    ev_p = o_pr["e_timbre_dry"][ti].cpu().numpy()
                    pr_e.append(ev_p); pr_u.append(uid)
                    if pmx["copan"]:
                        cop_pr_e.append(ev_p); cop_pr_u.append(uid)
        res["poly_oracle_gt"] = _score_retrieval(or_e, or_u, C_mat, u2i)
        res["poly_pred_h1_v8b_adj"] = _score_retrieval(pr_e, pr_u, C_mat, u2i)
        res["poly_oracle_minus_pred_top1_pts"] = round(100.0 * (res["poly_oracle_gt"]["top1"] - res["poly_pred_h1_v8b_adj"]["top1"]), 2)
        res["poly_copan_oracle_gt"] = _score_retrieval(cop_or_e, cop_or_u, C_mat, u2i)
        res["poly_copan_pred_h1_v8b_adj"] = _score_retrieval(cop_pr_e, cop_pr_u, C_mat, u2i)
    return res


# =============================================================================
# 3. EVAL BLOCK B: FX INVARIANCE, `2x2` DISENTANGLEMENT & CLEAN-DRY NULL (`D-S32B-P2`)
# =============================================================================
def _eval_fx_suite(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: Optional[s3d.AnonVST3CacheBank],
    device: torch.device,
    seed: int = 40404,
) -> Dict[str, Any]:
    with torch.no_grad():
        return _eval_fx_suite_impl(model, tm_bank, val_bank, device, seed=seed)


def _eval_fx_suite_impl(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: Optional[s3d.AnonVST3CacheBank],
    device: torch.device,
    seed: int = 40404,
) -> Dict[str, Any]:
    """Evaluate nonlinear FX-leakage probes (`kNN/MLP/R^2`), anti-collapse cosine margin, `K >= 2` `2x2` matrix
    (Oracle-GT + Predicted), `K = 1` equivalence class, and clean-dry bright/long-release multi-track null (`D-S32B-P2`)."""
    rng = np.random.default_rng(seed)

    # 1. Balanced unseen `intrinsic_dry == True` patch x FX grid for nonlinear leakage probes & anti-collapse margin!
    dry_sources: List[Tuple[str, str, Any]] = []
    for p in tm_bank.progs[:30]:
        dry_sources.append((tm_bank.meta[p]["patch_uid"], "sf2", p))
    if val_bank is not None:
        dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))][:20]
        for aid in dry_vids:
            dry_sources.append((aid, "vst3", aid))

    X_tim: List[np.ndarray] = []
    y_ins: List[int] = []
    y_bus: List[int] = []
    y_rt60: List[float] = []
    y_drv: List[float] = []
    groups: List[str] = []
    fx_keys: List[Tuple[int, int]] = []

    # 4 balanced FX modes per patch (clean_dry/bus_dry, overdrive/bus_dry, chorus/bus_reverb, delay/bus_reverb_comp)
    fx_modes = [
        ("clean_dry", "bus_dry"),
        ("overdrive_sat", "bus_dry"),
        ("chorus_mod", "bus_reverb"),
        ("delay_echo", "bus_reverb_comp"),
    ]
    y_mode: List[int] = []
    k1_solo_logs: List[Dict[str, Any]] = []

    for uid, src, key in dry_sources:
        for mi, (ic, bc) in enumerate(fx_modes):
            if src == "sf2":
                m = tm_bank.meta[key]
                notes = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=3.6, n_notes=6, vel_mode="dynamic")
                w0 = tm_bank.render_track_phrase(key, notes, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)))
            else:
                assert val_bank is not None
                sus_p, _, _ = val_bank.available_pitches_and_vels(key)
                notes = val_bank.to_sounding_notes(key, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.6, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
                w0 = val_bank.render_track_phrase(key, notes, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)))
            wi, im = s3d.apply_insert_fx(w0, ic, rng, sr=SR_DEFAULT, split="eval")
            wb, bm = s3d.apply_bus_fx(wi, bc, rng, sr=SR_DEFAULT, split="eval")
            wt = torch.from_numpy(wb).to(device)
            b = model.extract_frozen_core_frame_bundle(wt)
            o = model.forward_step3_on_tracks(b, [notes])
            if not o["e_timbre_dry"]:
                continue
            X_tim.append(o["e_timbre_dry"][0].cpu().numpy())
            y_mode.append(mi)
            y_ins.append(int(im["insert_idx"]))
            y_bus.append(int(bm["bus_idx"]))
            y_rt60.append(float(bm["bus_rt60_s"]))
            y_drv.append(float(im["drive_db"]))
            groups.append(uid)
            fx_keys.append((int(im["insert_idx"]), int(bm["bus_idx"])))
            if len(k1_solo_logs) < 20 and mi in (0, 2):
                k1_solo_logs.append({
                    "uid": uid, "gt_insert": ic, "gt_bus": bc,
                    "pred_insert": INSERT_FX_CLASSES[int(torch.argmax(o["insert_fam_logits"][0]).item())],
                    "pred_bus": BUS_FX_CLASSES[int(torch.argmax(o["bus_fam_logits"][0]).item())],
                    "pred_rt60_s": round(float(o["bus_rt60_norm"][0].item()) * 2.5, 3),
                    "pred_wet_prob": round(float(torch.sigmoid(o["bus_wet_logit"][0]).item()), 3),
                })

    X_arr = np.stack(X_tim, axis=0)
    ym_arr = np.array(y_mode, dtype=np.int64)
    yrt_arr = np.array(y_rt60, dtype=np.float64)
    ydrv_arr = np.array(y_drv, dtype=np.float64)
    g_arr = np.array(groups)
    chance = 1.0 / float(len(fx_modes))

    # Patch-grouped 5-fold nonlinear FX leakage probes (`kNN k=5,15` + `2`-layer `MLP` + continuous `MLP R^2`)
    gkf = GroupKFold(n_splits=5)
    knn5_accs, knn15_accs, mlp_accs = [], [], []
    rt60_r2s, drv_r2s = [], []
    for tr_i, te_i in gkf.split(X_arr, ym_arr, g_arr):
        sc = StandardScaler().fit(X_arr[tr_i])
        Xtr, Xte = sc.transform(X_arr[tr_i]), sc.transform(X_arr[te_i])
        for k_nn, acc_lst in ((5, knn5_accs), (15, knn15_accs)):
            clf = KNeighborsClassifier(n_neighbors=min(k_nn, len(tr_i)))
            clf.fit(Xtr, ym_arr[tr_i])
            acc_lst.append(float(np.mean(clf.predict(Xte) == ym_arr[te_i])))
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42, early_stopping=False)
        mlp.fit(Xtr, ym_arr[tr_i])
        mlp_accs.append(float(np.mean(mlp.predict(Xte) == ym_arr[te_i])))
        reg_rt = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42).fit(Xtr, yrt_arr[tr_i])
        reg_dr = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=42).fit(Xtr, ydrv_arr[tr_i])
        rt60_r2s.append(float(r2_score(yrt_arr[te_i], reg_rt.predict(Xte))))
        drv_r2s.append(float(r2_score(ydrv_arr[te_i], reg_dr.predict(Xte))))

    # Anti-collapse cosine margin (`C5`): mean_cos(same_patch, diff_FX) - mean_cos(diff_patch, same_FX)
    S_mat = np.matmul(X_arr, X_arr.T)
    same_p_diff_fx, diff_p_same_fx = [], []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if groups[i] == groups[j] and fx_keys[i] != fx_keys[j]:
                same_p_diff_fx.append(float(S_mat[i, j]))
            elif groups[i] != groups[j] and fx_keys[i] == fx_keys[j]:
                diff_p_same_fx.append(float(S_mat[i, j]))
    cos_same_p = float(np.mean(same_p_diff_fx)) if same_p_diff_fx else 0.0
    cos_same_fx = float(np.mean(diff_p_same_fx)) if diff_p_same_fx else 0.0
    anti_collapse_margin = cos_same_p - cos_same_fx

    # 2. `K >= 2` Heterogeneous-Insert / Shared-Bus Disentanglement (`Oracle-GT` + `Predicted h1_v8b_adj`!)
    def _eval_k2_mode(use_pred_clusters: bool) -> Dict[str, Any]:
        rng_k = np.random.default_rng(seed + 505)
        ins_ok = ins_tot = bus_ok = bus_tot = 0
        rt_gt, rt_pr, drv_gt, drv_pr = [], [], [], []
        bus_same_mix_cos, bus_diff_mix_cos = [], []
        ins_same_fx_cos, ins_diff_fx_same_mix_cos = [], []
        all_bus_recs: List[Tuple[int, np.ndarray]] = []
        all_ins_recs: List[Tuple[int, np.ndarray]] = []

        for mi in range(36):
            p1, p2 = [dry_sources[int(x)] for x in rng_k.choice(len(dry_sources), size=2, replace=False)]
            ins1 = INSERT_FX_CLASSES[mi % len(INSERT_FX_CLASSES)]
            ins2 = INSERT_FX_CLASSES[(mi + 1 + (mi % 4)) % len(INSERT_FX_CLASSES)]
            if ins2 == ins1:
                ins2 = INSERT_FX_CLASSES[(INSERT_FX_CLASSES.index(ins1) + 1) % len(INSERT_FX_CLASSES)]
            bus_c = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
            dur_m = 4.2
            pans = [-0.65, 0.65] if (mi % 4 != 3) else [0.0, 0.0]
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            gt_trks, ins_metas = [], []
            for ti, (uid, src, key, ic) in enumerate(((p1[0], p1[1], p1[2], ins1), (p2[0], p2[1], p2[2], ins2))):
                if src == "sf2":
                    m = tm_bank.meta[key]
                    nt = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng_k, dur_s=dur_m, n_notes=6, vel_mode="dynamic")
                    wt_s = tm_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
                else:
                    assert val_bank is not None
                    sus_p, _, _ = val_bank.available_pitches_and_vels(key)
                    nt = val_bank.to_sounding_notes(key, s3d._sample_phrase_notes(sus_p, rng_k, dur_s=dur_m, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
                    wt_s = val_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
                rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
                if rms_s > 1e-6:
                    wt_s = (wt_s * (0.095 / rms_s)).astype(np.float32)
                wf, im = s3d.apply_insert_fx(wt_s, ic, rng_k, sr=SR_DEFAULT, split="eval")
                buf += wf.astype(np.float64)
                gt_trks.append(nt)
                ins_metas.append(im)
            wmix, bm = s3d.apply_bus_fx(buf.astype(np.float32), bus_c, rng_k, sr=SR_DEFAULT, split="eval")
            wt = torch.from_numpy(wmix).to(device)
            b = model.extract_frozen_core_frame_bundle(wt)
            trks_use = _predict_h1_v8b_adj_clusters_matched_to_gt(model, b, gt_trks, dur_m) if use_pred_clusters else gt_trks
            o = model.forward_step3_on_tracks(b, trks_use)
            if len(o["e_fx_bus"]) < 2:
                continue
            eb0, eb1 = o["e_fx_bus"][0].cpu().numpy(), o["e_fx_bus"][1].cpu().numpy()
            ei0, ei1 = o["e_fx_insert"][0].cpu().numpy(), o["e_fx_insert"][1].cpu().numpy()
            bus_same_mix_cos.append(float(np.dot(eb0, eb1)))
            ins_diff_fx_same_mix_cos.append(float(np.dot(ei0, ei1)))
            all_bus_recs.append((int(bm["bus_idx"]), eb0))
            all_ins_recs.append((int(ins_metas[0]["insert_idx"]), ei0))
            all_ins_recs.append((int(ins_metas[1]["insert_idx"]), ei1))
            for ti in (0, 1):
                ins_ok += int(int(torch.argmax(o["insert_fam_logits"][ti]).item()) == int(ins_metas[ti]["insert_idx"]))
                ins_tot += 1
                bus_ok += int(int(torch.argmax(o["bus_fam_logits"][ti]).item()) == int(bm["bus_idx"]))
                bus_tot += 1
                rt_gt.append(float(bm["bus_rt60_s"]))
                rt_pr.append(float(o["bus_rt60_norm"][ti].item()) * 2.5)
                drv_gt.append(float(ins_metas[ti]["drive_db"]))
                drv_pr.append(float(o["insert_drive_norm"][ti].item()) * 24.0)

        for i in range(len(all_bus_recs)):
            for j in range(i + 1, len(all_bus_recs)):
                if all_bus_recs[i][0] != all_bus_recs[j][0]:
                    bus_diff_mix_cos.append(float(np.dot(all_bus_recs[i][1], all_bus_recs[j][1])))
        for i in range(len(all_ins_recs)):
            for j in range(i + 1, len(all_ins_recs)):
                if all_ins_recs[i][0] == all_ins_recs[j][0]:
                    ins_same_fx_cos.append(float(np.dot(all_ins_recs[i][1], all_ins_recs[j][1])))

        r_rt = float(np.corrcoef(rt_gt, rt_pr)[0, 1]) if np.std(rt_pr) > 1e-6 else 0.0
        r_dr = float(np.corrcoef(drv_gt, drv_pr)[0, 1]) if np.std(drv_pr) > 1e-6 else 0.0
        b_same = float(np.mean(bus_same_mix_cos)) if bus_same_mix_cos else 0.0
        b_diff = float(np.mean(bus_diff_mix_cos)) if bus_diff_mix_cos else 0.0
        i_same = float(np.mean(ins_same_fx_cos)) if ins_same_fx_cos else 0.0
        i_diff = float(np.mean(ins_diff_fx_same_mix_cos)) if ins_diff_fx_same_mix_cos else 0.0
        # 2x2 diagonal-vs-off-diagonal margin (both bus consistency vs diff-bus AND same-insert vs diff-insert-same-mix)
        margin_2x2 = 0.5 * ((b_same - b_diff) + (i_same - i_diff))
        return {
            "insert_fam_acc": round(float(ins_ok) / max(1, ins_tot), 4),
            "bus_fam_acc": round(float(bus_ok) / max(1, bus_tot), 4),
            "rt60_pearson_r": round(r_rt, 4),
            "drive_pearson_r": round(r_dr, 4),
            "bus_cross_track_cos": round(b_same, 4),
            "bus_diff_fx_cos": round(b_diff, 4),
            "insert_same_fx_cos": round(i_same, 4),
            "insert_diff_fx_same_mix_cos": round(i_diff, 4),
            "disentangle_2x2_margin": round(margin_2x2, 4),
        }

    k2_oracle = _eval_k2_mode(use_pred_clusters=False)
    k2_pred = _eval_k2_mode(use_pred_clusters=True)

    # 3. Clean-Dry Bright/Long-Release Multi-Track Null Control (`harpsichord, brass, harp, bells, acoustic guitar`)
    rng_null = np.random.default_rng(seed + 808)
    null_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
    if len(null_progs) < 4:
        null_progs = tm_bank.progs[:8]
    false_drive = false_reverb = null_tot = 0
    for ni in range(16):
        p1, p2 = [null_progs[int(x)] for x in rng_null.choice(len(null_progs), size=2, replace=False)]
        dur_m = 4.0
        m1, m2 = tm_bank.meta[p1], tm_bank.meta[p2]
        n1 = s3d._sample_phrase_notes(list(range(m1["p_lo"], m1["p_hi"] + 1)), rng_null, dur_s=dur_m, n_notes=6, vel_mode="dynamic")
        n2 = s3d._sample_phrase_notes(list(range(m2["p_lo"], m2["p_hi"] + 1)), rng_null, dur_s=dur_m, n_notes=6, vel_mode="dynamic")
        w1 = tm_bank.render_track_phrase(p1, n1, dur_s=dur_m, pan=-0.6)
        w2 = tm_bank.render_track_phrase(p2, n2, dur_s=dur_m, pan=+0.6)
        wmix = (w1 + w2).astype(np.float32)
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(wmix).to(device))
        o = model.forward_step3_on_tracks(b, [n1, n2])
        for ti in range(len(o["insert_fam_logits"])):
            pi = int(torch.argmax(o["insert_fam_logits"][ti]).item())
            pb = int(torch.argmax(o["bus_fam_logits"][ti]).item())
            pwet = float(torch.sigmoid(o["bus_wet_logit"][ti]).item())
            false_drive += int(pi == 1)
            false_reverb += int((pb in (1, 3)) or (pi == 4) or (pwet >= 0.5))
            null_tot += 1

    return {
        "n_probe_samples": len(groups),
        "fx_mode_chance": round(chance, 4),
        "timbre_fx_leakage_knn5": round(float(np.mean(knn5_accs)), 4),
        "timbre_fx_leakage_knn15": round(float(np.mean(knn15_accs)), 4),
        "timbre_fx_leakage_mlp": round(float(np.mean(mlp_accs)), 4),
        "timbre_rt60_nonlinear_r2": round(float(np.mean(rt60_r2s)), 4),
        "timbre_drive_nonlinear_r2": round(float(np.mean(drv_r2s)), 4),
        "anti_collapse_cos_same_patch_diff_fx": round(cos_same_p, 4),
        "anti_collapse_cos_diff_patch_same_fx": round(cos_same_fx, 4),
        "anti_collapse_margin": round(anti_collapse_margin, 4),
        "k2_oracle_gt": k2_oracle,
        "k2_pred_h1_v8b_adj": k2_pred,
        "clean_dry_bright_long_null": {
            "n_tracks": null_tot,
            "false_drive_rate": round(float(false_drive) / max(1, null_tot), 4),
            "false_reverb_rate": round(float(false_reverb) / max(1, null_tot), 4),
            "max_false_fx_rate": round(float(max(false_drive, false_reverb)) / max(1, null_tot), 4),
        },
        "k1_solo_equivalence_sample": k1_solo_logs[:8],
    }


# =============================================================================
# 4. EVAL BLOCK C: WITHIN-TRACK VELOCITY, COMPRESSION, `MAESTRO` & ABSTENTION (`D-S32B-P3`)
# =============================================================================
def _eval_velocity_suite(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: Optional[s3d.AnonVST3CacheBank],
    device: torch.device,
    seed: int = 40505,
) -> Dict[str, Any]:
    with torch.no_grad():
        return _eval_velocity_suite_impl(model, tm_bank, val_bank, device, seed=seed)


def _eval_velocity_suite_impl(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: Optional[s3d.AnonVST3CacheBank],
    device: torch.device,
    seed: int = 40505,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    def _eval_track_vel(wav: np.ndarray, notes: Sequence[Dict[str, Any]], oos_offset: Optional[float] = None) -> Optional[Dict[str, float]]:
        if len(notes) < 4:
            return None
        v_gt = np.array([float(n["vel"]) for n in notes], dtype=np.float64)
        if float(np.std(v_gt)) < 5.0:
            return None
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(wav).to(device))
        o = model.forward_step3_on_tracks(b, [notes])
        if not o["vel_rel_preds"] or len(o["vel_rel_preds"][0]) != len(notes):
            return None
        v_pr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
        v_abs = o["vel_abs_preds"][0].cpu().numpy().astype(np.float64)
        vc = v_gt - np.mean(v_gt)
        r = float(np.corrcoef(v_pr, vc)[0, 1]) if np.std(v_pr) > 1e-6 else 0.0
        rho = float(spearmanr(v_pr, vc).statistic) if np.std(v_pr) > 1e-6 else 0.0
        if not math.isfinite(rho):
            rho = 0.0
        mae_rel = float(np.mean(np.abs(v_pr - vc)))
        mae_null = float(np.mean(np.abs(vc)))  # constant-mean null baseline
        # Strictly out-of-sample calibrated MAE_abs (`v_rel_pred + patch_offset_oos`, NEVER fit on target track!)
        mae_abs = float(np.mean(np.abs((v_pr + oos_offset) - v_gt))) if oos_offset is not None else float(np.mean(np.abs(v_abs - v_gt)))
        return {"r": r, "rho": rho, "mae_rel": mae_rel, "mae_abs": mae_abs, "mae_null": mae_null}

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "r": 0.0, "rho": 0.0, "mae_rel": 99.0, "mae_abs": 99.0, "mae_null": 0.0}
        return {
            "n": len(rows),
            "r": round(float(np.mean([x["r"] for x in rows])), 4),
            "rho": round(float(np.mean([x["rho"] for x in rows])), 4),
            "mae_rel": round(float(np.mean([x["mae_rel"] for x in rows])), 3),
            "mae_abs": round(float(np.mean([x["mae_abs"] for x in rows])), 3),
            "mae_null": round(float(np.mean([x["mae_null"] for x in rows])), 3),
        }

    # 1. `TimGM6mb` Dry vs Bus-Compressed (`3:1..6:1`) + Gain-Offset (`-12..+6 dB`), stratified by register/role
    tm_dry_rows, tm_comp_rows = [], []
    tm_by_role: Dict[str, List[Dict[str, float]]] = {"bass": [], "piano_keys": [], "lead_brass_other": []}
    resp_tm_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["vel_identifiable"]]
    for p in resp_tm_progs[:36]:
        m = tm_bank.meta[p]
        # Separate OOS calibration clip to compute patch-mean offset (never uses target clip!)
        cal_notes = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=3.6, n_notes=8, vel_mode="dynamic")
        oos_off = float(np.mean([n["vel"] for n in cal_notes]))

        notes = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=4.0, n_notes=8, vel_mode="dynamic")
        w_dry = tm_bank.render_track_phrase(p, notes, dur_s=4.0, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0)
        rd = _eval_track_vel(w_dry, notes, oos_offset=oos_off)
        if rd:
            tm_dry_rows.append(rd)
            rk = "bass" if (32 <= p <= 39 or p == 43) else ("piano_keys" if p <= 7 else "lead_brass_other")
            tm_by_role[rk].append(rd)
        # Bus-compressed (`3:1..6:1`) + random track gain offset (`-12..+6 dB`)
        g_off = float(rng.uniform(-12.0, 6.0))
        w_go = (w_dry * float(10.0 ** (g_off / 20.0))).astype(np.float32)
        w_comp = s3d.apply_bus_compressor(w_go, ratio=float(rng.uniform(3.0, 6.0)), thresh_db=float(rng.uniform(-19.0, -13.0)), sr=SR_DEFAULT, split="eval")
        rc = _eval_track_vel(w_comp, notes, oos_offset=oos_off)
        if rc:
            tm_comp_rows.append(rc)

    # 2. `Offline-Val .vst3` Dry vs Bus-Compressed + Gain-Offset
    vst_dry_rows, vst_comp_rows = [], []
    if val_bank is not None:
        resp_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("vel_identifiable", False))]
        for aid in resp_vids[:36]:
            sus_p, vel_map, _ = val_bank.available_pitches_and_vels(aid)
            vp = sorted(vel_map.keys()) if vel_map else sus_p[:2]
            notes = s3d._sample_phrase_notes(vp, rng, dur_s=4.0, n_notes=8, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124])
            for ev in notes:
                av = vel_map.get(ev["pitch_midi"])
                if av:
                    ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
            notes = val_bank.to_sounding_notes(aid, notes)
            oos_off = 78.0  # fixed prior OOS mean of [32..124]
            w_dry = val_bank.render_track_phrase(aid, notes, dur_s=4.0, pan=float(rng.uniform(-0.6, 0.6)))
            rd = _eval_track_vel(w_dry, notes, oos_offset=oos_off)
            if rd:
                vst_dry_rows.append(rd)
            g_off = float(rng.uniform(-12.0, 6.0))
            w_comp = s3d.apply_bus_compressor((w_dry * float(10.0 ** (g_off / 20.0))).astype(np.float32), ratio=float(rng.uniform(3.0, 6.0)), thresh_db=-16.0, sr=SR_DEFAULT, split="eval")
            rc = _eval_track_vel(w_comp, notes, oos_offset=oos_off)
            if rc:
                vst_comp_rows.append(rc)

    # 3. Unseen Real-Acoustic `MAESTRO` (`validation` & `test` ONLY! `C6`!)
    m_eval_cat = s3d.MaestroVelocityCatalog(split_mode="eval_val_test")
    # Fit single scalar affine offset strictly on `MAESTRO train` ONLY (disclosed per `D-E128-6`)
    m_tr_cat = s3d.MaestroVelocityCatalog(split_mode="train")
    m_tr_means = []
    for rec in m_tr_cat.records[:10]:
        sw = m_tr_cat.sample_window(rec, rng, dur_s=4.5, sr=SR_DEFAULT)
        if sw:
            m_tr_means.append(float(np.mean([n["vel"] for n in sw[1]])))
    maestro_train_mean_vel = float(np.mean(m_tr_means)) if m_tr_means else 68.0

    maestro_rows = []
    for rec in m_eval_cat.records:
        for _ in range(3):
            sw = m_eval_cat.sample_window(rec, rng, dur_s=5.0, sr=SR_DEFAULT)
            if sw:
                rm = _eval_track_vel(sw[0], sw[1], oos_offset=maestro_train_mean_vel)
                if rm:
                    maestro_rows.append(rm)

    # 4. Equal-Velocity Multi-Register (`MIDI 36..84` fixed `vel = 80`) Pitch-Brightness Control (`D-S32B-P3`)
    eq_biases, eq_slopes = [], []
    multi_reg_tm = [p for p in resp_tm_progs if tm_bank.meta[p]["p_lo"] <= 48 and tm_bank.meta[p]["p_hi"] >= 72]
    if len(multi_reg_tm) < 16:
        multi_reg_tm = resp_tm_progs
    for p in multi_reg_tm[:16]:
        eq_pitches = [36, 43, 48, 55, 60, 67, 72, 79, 84]
        eq_notes = [
            {"pitch_midi": pm, "onset_s": round(0.10 + 0.42 * i, 4), "offset_s": round(0.42 + 0.42 * i, 4), "vel": 80}
            for i, pm in enumerate(eq_pitches)
        ]
        w_eq = tm_bank.render_track_phrase(p, eq_notes, dur_s=4.3, pan=0.0)
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
        o = model.forward_step3_on_tracks(b, [eq_notes])
        if o["vel_rel_preds"]:
            vp_arr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
            eq_biases.append(float(np.mean(np.abs(vp_arr))))
            sl = float(np.polyfit(np.array(eq_pitches, dtype=np.float64), vp_arr, 1)[0])
            eq_slopes.append(abs(sl))

    # 5. Dual Abstention Control (`C6`!):
    # (a) Flat-velocity patches (`vel_range_db < 1.5 dB` with varied MIDI velocities `[32..124]`) -> abstention recall (`>= 0.85`)
    flat_abst = flat_tot = 0
    flat_tm = [p for p in tm_bank.progs if not tm_bank.meta[p]["vel_identifiable"]]
    for p in flat_tm[:12]:
        m = tm_bank.meta[p]
        notes = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=3.6, n_notes=7, vel_mode="dynamic")
        w = tm_bank.render_track_phrase(p, notes, dur_s=3.6, pan=0.0, flat_vel_override=80)
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
        o = model.forward_step3_on_tracks(b, [notes])
        if o["vel_id_logits"]:
            flat_abst += int(float(torch.sigmoid(o["vel_id_logits"][0]).item()) < 0.5)
            flat_tot += 1
    if val_bank is not None:
        flat_v = [aid for aid in val_bank.ids if not bool(val_bank.presets[aid].get("vel_identifiable", True))]
        for aid in flat_v[:16]:
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            notes = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.6, n_notes=7, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
            w = val_bank.render_track_phrase(aid, notes, dur_s=3.6, pan=0.0)
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
            o = model.forward_step3_on_tracks(b, [notes])
            if o["vel_id_logits"]:
                flat_abst += int(float(torch.sigmoid(o["vel_id_logits"][0]).item()) < 0.5)
                flat_tot += 1

    # (b) Constant-velocity (`vel = 96` constant!) responsive pianos -> non-abstention precision (`>= 0.80`)
    cp_non_abst = cp_tot = 0
    piano_tm = [p for p in tm_bank.progs if p <= 7 and tm_bank.meta[p]["vel_identifiable"]]
    for p in piano_tm:
        m = tm_bank.meta[p]
        for _ in range(3):
            notes = s3d._sample_phrase_notes(list(range(45, 78)), rng, dur_s=3.6, n_notes=8, vel_mode="constant_96")
            w = tm_bank.render_track_phrase(p, notes, dur_s=3.6, pan=float(rng.uniform(-0.4, 0.4)))
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
            o = model.forward_step3_on_tracks(b, [notes])
            if o["vel_id_logits"]:
                cp_non_abst += int(float(torch.sigmoid(o["vel_id_logits"][0]).item()) >= 0.5)
                cp_tot += 1

    tm_dry_agg = _agg(tm_dry_rows)
    tm_comp_agg = _agg(tm_comp_rows)
    vst_dry_agg = _agg(vst_dry_rows)
    vst_comp_agg = _agg(vst_comp_rows)
    return {
        "timgm_dry": tm_dry_agg,
        "timgm_bus_compressed": tm_comp_agg,
        "timgm_comp_r_drop": round(tm_dry_agg["r"] - tm_comp_agg["r"], 4),
        "timgm_by_role": {k: _agg(v) for k, v in tm_by_role.items()},
        "offline_val_vst3_dry": vst_dry_agg,
        "offline_val_vst3_bus_compressed": vst_comp_agg,
        "offline_val_vst3_comp_r_drop": round(vst_dry_agg["r"] - vst_comp_agg["r"], 4),
        "maestro_val_test": _agg(maestro_rows),
        "maestro_train_only_mean_vel_prior": round(maestro_train_mean_vel, 3),
        "equal_vel_multiregister_ctrl": {
            "n_patches": len(eq_biases),
            "mean_abs_bias_vel": round(float(np.mean(eq_biases)) if eq_biases else 99.0, 3),
            "mean_abs_slope_vel_per_st": round(float(np.mean(eq_slopes)) if eq_slopes else 99.0, 4),
        },
        "flat_patch_abstention": {
            "n": flat_tot,
            "recall": round(float(flat_abst) / max(1, flat_tot), 4),
        },
        "const_vel96_responsive_piano": {
            "n": cp_tot,
            "non_abstention_precision": round(float(cp_non_abst) / max(1, cp_tot), 4),
            "false_abstention_rate": round(1.0 - float(cp_non_abst) / max(1, cp_tot), 4),
        },
    }


# =============================================================================
# 5. EVAL BLOCK D: UNCONFOUNDED `M904b` + `4.0 vs 4.0 Hz` NULL & MATCHED `LS60` (`D-E128-5`)
# =============================================================================
def _eval_m904b_and_ls60_parity(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    device: torch.device,
) -> Dict[str, Any]:
    """Unconfounded pitch-interleaved / rate-reversed `M904b` + `4.0 vs 4.0 Hz` null + `LS60` frozen parity."""
    from eval_v8_offline_gate import _score_suite_v8
    sr = SR_DEFAULT
    dur_s = 6.0
    n_tot = int(round(dur_s * sr))

    def _synth_amfm_track(notes: Sequence[Tuple[int, float, float]], rate_hz: float, phase0: float) -> np.ndarray:
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        for pm, on_s, off_s in notes:
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
            n_h = int(round((off_s - on_s) * sr))
            t = np.arange(n_h, dtype=np.float64) / float(sr)
            # Identical saw-warm harmonic envelope across both tracks -> ZERO timbre-family confound!
            inst_f = f0 * (1.0 + 0.008 * np.sin(2.0 * math.pi * rate_hz * t + phase0))
            ph = 2.0 * math.pi * np.cumsum(inst_f) / float(sr)
            wv = (0.85 * np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.25 * np.sin(3.0 * ph) + 0.14 * np.sin(4.0 * ph))
            am = 0.72 + 0.28 * np.sin(2.0 * math.pi * rate_hz * t + phase0)
            env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, np.maximum(0.0, (off_s - on_s) - t) / 0.025)
            sig = 0.16 * wv * am * env
            i0 = int(round(on_s * sr))
            i1 = min(n_tot, i0 + n_h)
            if i1 > i0:
                buf[i0:i1, 0] += sig[: i1 - i0]
                buf[i0:i1, 1] += sig[: i1 - i0]
        return buf.astype(np.float32)

    # Identical register (interleaved pitches within C4..C5!), identical timbre, zero onset stagger!
    t1_notes = [(60, 0.25, 1.45), (64, 1.75, 2.95), (67, 3.25, 4.45), (62, 4.75, 5.75)]
    t2_notes = [(62, 0.25, 1.45), (67, 1.75, 2.95), (64, 3.25, 4.45), (60, 4.75, 5.75)]
    m904b_items = []
    # 2 forward (4.0 vs 6.7 Hz) + 2 rate-reversed (6.7 vs 4.0 Hz)
    for ci, (r1, r2) in enumerate(((4.0, 6.7), (4.0, 6.7), (6.7, 4.0), (6.7, 4.0))):
        w = _synth_amfm_track(t1_notes, r1, 0.2 * ci) + _synth_amfm_track(t2_notes, r2, 1.1 + 0.3 * ci)
        gt = [{"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 1} for p, o, f in t1_notes] + [
            {"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 2} for p, o, f in t2_notes
        ]
        m904b_items.append({"item_id": f"M904b_{ci+1:02d}", "wav": w, "sr": sr, "dur_s": dur_s, "gt": gt, "true_k": 2})

    null_items = []
    for ci in range(4):
        w = _synth_amfm_track(t1_notes, 4.0, 0.1 * ci) + _synth_amfm_track(t2_notes, 4.0, 0.1 * ci + 0.05)
        gt = [{"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 1} for p, o, f in t1_notes + t2_notes]
        null_items.append({"item_id": f"M904b_null_{ci+1:02d}", "wav": w, "sr": sr, "dur_s": dur_s, "gt": gt, "true_k": 1})

    m904b_preds = [transcribe_v8_waveform(model.core, it["wav"], device, sr=int(it["sr"]), max_k=6, clust_mode="v74_merged") for it in m904b_items]
    null_preds = [transcribe_v8_waveform(model.core, it["wav"], device, sr=int(it["sr"]), max_k=6, clust_mode="v74_merged") for it in null_items]
    m904b_res = _score_suite_v8("M904b_unconfounded", m904b_items, m904b_preds)
    null_res = _score_suite_v8("M904b_null_4vs4hz", null_items, null_preds)

    # Matched-observer `Offline_LongSong60s` (`OA` via `transcribe_v8_waveform`, verifying `0.000000` frozen core parity!)
    ls_items = build_offline_long_song_60s_suite(tm_bank.bank)
    ls_preds = [transcribe_v8_waveform(model.core, it["wav"], device, sr=int(it["sr"]), max_k=6, clust_mode="v74_merged") for it in ls_items]
    ls_res = _score_suite_v8("Offline_LongSong60s_OA", ls_items, ls_preds)
    return {
        "m904b_unconfounded": {
            "m50": m904b_res["m50"], "ari": m904b_res["ari"],
            "exact_k": m904b_res["exact_k"], "n": m904b_res["n"], "mean_k": m904b_res["mean_k_hat"],
        },
        "m904b_null_4vs4hz": {
            "m50": null_res["m50"], "exact_k_1": null_res["exact_k"], "n": null_res["n"], "mean_k": null_res["mean_k_hat"],
        },
        "longsong60s_oa_frozen_parity": {
            "m50": ls_res["m50"], "off50": ls_res["off50"], "ari": ls_res["ari"],
            "exact_k": ls_res["exact_k"], "n": ls_res["n"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.2B Exhaustive Offline Gate & Ablation Evaluator")
    ap.add_argument("--full-ckpt", type=str, required=True)
    ap.add_argument("--novst3-ckpt", type=str, default="")
    ap.add_argument("--nohf-ckpt", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    b4_pre = og126.verify_frozen_b4()
    core_sha_pre = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert core_sha_pre.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact symmetry/parity selftest + live training-guard subprocess blocks
    print("[S32B-EVAL] Running symmetry/parity selftest + C-S32B-5 live guard probes...", flush=True)
    selftest = run_step3_model_selftest(device=device)
    guard_blocks = _verify_live_train_guard_blocks()
    assert guard_blocks["all_blocked"], f"Live train guard probe FAILED: {guard_blocks}"

    # 2. Load eval banks & deterministic fixtures ONCE (RAM-cached reuse across all arms!)
    print("[S32B-EVAL] Loading TimGM6mb, OOD synths, and Custodian Offline-Val .vst3...", flush=True)
    tm_path = sfl._ROOT_DIR / sfl.VAL_SF2_REL
    tm_bank = s3d.SF2Step3Bank(tm_path, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)
    val_bank = s3d.AnonVST3CacheBank(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)

    tm_fix = _build_timgm_eval_fixtures(tm_bank, seed=40101)
    vst_fix = _build_vst3_val_fixtures(val_bank, seed=40202)
    ood_fix = _build_ood_synth_fixtures(seed=40303)

    # 3. Frozen B4 e_sym zero-shot baseline on TimGM6mb & Offline-Val .vst3
    print("[S32B-EVAL] Scoring frozen B4 e_sym zero-shot retrieval baseline...", flush=True)
    b4_model = _load_frozen_b4(device)
    b4_ret_tm = _eval_retrieval_on_bank(None, b4_model, tm_fix, device, is_vst3_val=False)
    b4_ret_vst = _eval_retrieval_on_bank(None, b4_model, vst_fix, device, is_vst3_val=True)
    del b4_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Evaluate primary Full arm + optional causal ablation arms (`No-VST3`, `No-4-18kHz`)
    arm_specs = [("full", args.full_ckpt)]
    if args.novst3_ckpt:
        arm_specs.append(("no_vst3", args.novst3_ckpt))
    if args.nohf_ckpt:
        arm_specs.append(("no_hf", args.nohf_ckpt))

    arm_results: Dict[str, Any] = {}
    full_model_ref: Optional[StereoHarmNetV8Step3] = None

    for arm_name, ckpt_str in arm_specs:
        p_ck = Path(ckpt_str)
        print(f"[S32B-EVAL] Evaluating arm `{arm_name}` ({p_ck.name})...", flush=True)
        model, ckpt_meta = _load_step3_arm(p_ck, device)
        ret_tm = _eval_retrieval_on_bank(model, None, tm_fix, device, is_vst3_val=False)
        ret_vst = _eval_retrieval_on_bank(model, None, vst_fix, device, is_vst3_val=True)
        ret_ood = _eval_retrieval_on_bank(model, None, ood_fix, device, is_vst3_val=False)

        arm_rec: Dict[str, Any] = {
            "ckpt_name": p_ck.name,
            "ckpt_sha256": sha256_file_step3(p_ck),
            "use_vst3": bool(ckpt_meta.get("use_vst3", True)),
            "use_hf_branch": bool(ckpt_meta.get("use_hf_branch", True)),
            "best_step": int(ckpt_meta.get("step", -1)),
            "retrieval_timgm6mb": ret_tm,
            "retrieval_offline_val_vst3": ret_vst,
            "retrieval_ood_synths": ret_ood,
        }
        print(f"[S32B-EVAL] [{arm_name}] Running FX disentanglement + nonlinear leakage + clean-dry null...", flush=True)
        arm_rec["fx_suite"] = _eval_fx_suite(model, tm_bank, val_bank, device, seed=40404)
        print(f"[S32B-EVAL] [{arm_name}] Running within-track velocity + compression + MAESTRO + abstention...", flush=True)
        arm_rec["velocity_suite"] = _eval_velocity_suite(model, tm_bank, val_bank, device, seed=40505)
        if arm_name == "full":
            print("[S32B-EVAL] Running unconfounded M904b + 4.0vs4.0Hz null + matched LS60 parity...", flush=True)
            arm_rec["m904b_and_ls60"] = _eval_m904b_and_ls60_parity(model, tm_bank, device)
            full_model_ref = model
        else:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        arm_results[arm_name] = arm_rec

    # Compute exact causal ablation deltas (`D-S32B-P1..P3`)
    ablation_deltas: Dict[str, Any] = {}
    full_r = arm_results["full"]
    ablation_deltas["full_minus_b4_timgm_top1_pts"] = round(
        100.0 * (full_r["retrieval_timgm6mb"]["solo_wet_to_dry"]["top1"] - b4_ret_tm["solo_wet_to_dry"]["top1"]), 2
    )
    if "no_vst3" in arm_results:
        nv_r = arm_results["no_vst3"]
        ablation_deltas["with_vst3_minus_no_vst3_val_top1_pts"] = round(
            100.0 * (full_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["top1"] - nv_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["top1"]), 2
        )
        ablation_deltas["with_vst3_minus_no_vst3_val_mrr"] = round(
            full_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["mrr"] - nv_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["mrr"], 4
        )
        ablation_deltas["with_vst3_minus_no_vst3_val_vel_r"] = round(
            full_r["velocity_suite"]["offline_val_vst3_dry"]["r"] - nv_r["velocity_suite"]["offline_val_vst3_dry"]["r"], 4
        )
    if "no_hf" in arm_results:
        nh_r = arm_results["no_hf"]
        ablation_deltas["with_hf_minus_no_hf_timgm_bright_top1_pts"] = round(
            100.0 * (full_r["retrieval_timgm6mb"]["solo_wet_bright_plucked"]["top1"] - nh_r["retrieval_timgm6mb"]["solo_wet_bright_plucked"]["top1"]), 2
        )
        ablation_deltas["with_hf_minus_no_hf_vst3_bright_top1_pts"] = round(
            100.0 * (full_r["retrieval_offline_val_vst3"]["solo_wet_bright_plucked"]["top1"] - nh_r["retrieval_offline_val_vst3"]["solo_wet_bright_plucked"]["top1"]), 2
        )
        ablation_deltas["with_hf_minus_no_hf_k2_ins_acc_pts"] = round(
            100.0 * (full_r["fx_suite"]["k2_oracle_gt"]["insert_fam_acc"] - nh_r["fx_suite"]["k2_oracle_gt"]["insert_fam_acc"]), 2
        )
        ablation_deltas["with_hf_minus_no_hf_k2_bus_acc_pts"] = round(
            100.0 * (full_r["fx_suite"]["k2_oracle_gt"]["bus_fam_acc"] - nh_r["fx_suite"]["k2_oracle_gt"]["bus_fam_acc"]), 2
        )

    b4_post = og126.verify_frozen_b4()
    core_sha_post = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert b4_pre == b4_post and core_sha_pre == core_sha_post

    out_obj = {
        "schema": "stage3_2b_offline_gate_eval_v1",
        "wall_s": round(time.time() - t0, 2),
        "frozen_b4_pre_eq_post": True,
        "core_ckpt_sha256_pre_eq_post": True,
        "core_ckpt_sha256": core_sha_pre,
        "offline_val_manifest_sha256": val_bank.manifest_sha256,
        "offline_val_private_seal_sha256": val_bank.manifest.get("private_seal_sha256"),
        "selftest_invariants": selftest,
        "live_train_guard_blocks": guard_blocks,
        "b4_esym_baseline": {
            "retrieval_timgm6mb": b4_ret_tm,
            "retrieval_offline_val_vst3": b4_ret_vst,
        },
        "arms": arm_results,
        "causal_ablation_deltas": ablation_deltas,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[S32B-EVAL] DONE wall={out_obj['wall_s']:.1f}s -> {out_p}", flush=True)
    print(json.dumps(ablation_deltas, indent=2), flush=True)


if __name__ == "__main__":
    main()
