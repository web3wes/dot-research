#!/usr/bin/env python3
"""`Stage 3.4A` Zero-Training Hybrid `B4 -> H1_V8_STEP3_FACTORIZED` Compatibility, `e_sym` Forensics & Drive-Guard Gate.

Strictly compliant with Director Entry 132 (`D-E132-1..D-E132-7`, `D-S34A-P1..P3`):
- Installs unmodified `offline_guard_v126.install_guard_v126(allow_subprocess=False)` at module top
  strictly BEFORE any study/torch imports (`0` `G07-Blind` reads, `0` `G01..G06` reads, `0` private reads).
- Verifies all `7/7` frozen pins (`B4` `3/3`, `core`, `v1.0`, `adj`, `h1_v8_step3_factorized.py`) `PRE == POST`.
- Zero training, zero weight modification, zero edits to `agent-sound-search/`, `stem-desk-host/`, or `soul-midi-pipeline/`.
- Evaluates strictly on non-blind `Offline-Val` (`69` VST3 + `100` `TimGM6mb` + `URMP 38..44`) and non-blind controls:
  * **Block 1 (`D-S34A-P1`):** `B4`-decoded tracks -> `extract_frozen_core_frame_bundle -> forward_step3_on_tracks`
    polyphonic retrieval, `K = 2` FX disentanglement, `off_abs_ms` tail-pooling sensitivity, velocity parity,
    edge-case robustness (`0` NaN/crash), and `60 s` stereo CUDA VRAM & wall-time latency profiling.
  * **Block 2 (`D-S34A-P2`):** Zero-training read-only `e_sym` clustering forensic localization (`B4` vs.
    `core_h1_v8b_adj` `2 x 3` `pan x fx` within/between cosine cohesion + `K = 1` single-stream oversplitting
    controls + scalar `dist_thr` / `merge_cos_thr` sweep control).
  * **Block 3 (`D-S34A-P3`):** Zero-training dry-catalog harmonic-delta overdrive guard on exact `Offline-Val`
    `clean_dry_bright_null` (`16` SF2 + `16` VST3) vs. `Offline-Val` wet-overdrive tracks (both oracle-matched
    and top-1 retrieved dry catalog!) + tri-signal DAW velocity abstention verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
if str(_S31_DIR) not in sys.path:
    sys.path.insert(0, str(_S31_DIR))

# 100% UNMODIFIED `offline_guard_v126` installed strictly BEFORE any study/torch import!
import offline_guard_v126 as og126

og126.install_guard_v126(allow_subprocess=False)

_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = _STUDIES / "G07_H1_v8_step3_adj"
_S33_PRE_DIR = _STUDIES / "G07_stage3_3_preblind"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"

for _d in (
    _THIS_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR, _S33_PRE_DIR,
    _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR,
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import b4_step3_bridge as bridge_mod
import eval_stage3_2b_adj as eval_adj
import eval_stage3_2b_companion as comp_v10
import eval_stage3_2b_gate as gate_v10
import sf2_real_lab_v4 as sfl
import step3_adj_data_lab as s3d
import v8_data_lab as v8d
from h1_v31_model import cluster_embeddings_v31
from h1_v6_model import DECODE_PARAMS_V6
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74
from h1_v8_model import EMB_DECAY_TAU_FRAMES_V8, HOP_S, MIDI_LO_V8, N_KEYS_V8, SR_DEFAULT, decode_v8_probs
from h1_v8_step3_heads import BUS_FX_CLASSES, INSERT_FX_CLASSES
from stereo_frontend_v31 import MIDI_LO as MIDI_LO_B4, N_KEYS as N_KEYS_B4
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


# =============================================================================
# 0. LIVE CUSTODY GUARD PROBE & SHARED HELPER UTILITIES
# =============================================================================
def _verify_live_og126_blocks() -> Dict[str, bool]:
    """Live proof that unmodified `offline_guard_v126` blocks private vaults, retired blinds & subprocess."""
    probes = {
        "priv_g07_manifest": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/g07_mixes_manifest.json",
        "priv_g07_seal": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/private_g07_" + "blind_seal.json",
        "g07_blind_dir": "C:/fake/studies/G07_stage3_3_blind_eval/g07_" + "blind_results.json",
        "g06_blind": "C:/fake/" + "blind_" + "eval_g06_v6/results.json",
        "ab_lab": "C:/fake/" + "ab-" + "lab/EVIDENCE_PRESERVATION.md",
        "immutable_export": "C:/fake/" + "immutable_" + "export/readme.txt",
        "slakh": "C:/fake/" + "sl" + "akh2100/test.wav",
    }
    res: Dict[str, bool] = {}
    for k, p in probes.items():
        blocked = False
        try:
            open(p, "rb")
        except PermissionError:
            blocked = True
        except OSError:
            blocked = False
        res[k] = blocked
    import subprocess
    sub_blocked = False
    try:
        subprocess.Popen([sys.executable, "-c", "pass"])
    except PermissionError:
        sub_blocked = True
    except Exception:
        sub_blocked = False
    res["subprocess_blocked"] = sub_blocked
    return res


def _check_all_finite(obj: Any) -> int:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return 0
    if isinstance(obj, (int, float)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_check_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_all_finite(v) for v in obj)
    return 0


def _vst3_hf_ratio(rec: Dict[str, Any]) -> float:
    fxm = rec.get("intrinsic_fx_metrics") or {}
    return float(fxm.get("hf_4_18k_ratio", rec.get("hf_4_18k_ratio", 0.0)) or 0.0)


def _vst3_stac_rt60(rec: Dict[str, Any]) -> float:
    fxm = rec.get("intrinsic_fx_metrics") or {}
    return float(fxm.get("stac_rt60", rec.get("stac_rt60", 0.0)) or 0.0)


def _idiomatic_sf2_range(prog: int, m: Dict[str, Any]) -> Tuple[int, int]:
    lo = int(m.get("p_lo", 36))
    hi = int(m.get("p_hi", 84))
    span = hi - lo
    if span <= 24:
        return lo, hi
    c = int(m.get("p_center", (lo + hi) // 2))
    lo2 = max(lo, c - 12)
    hi2 = min(hi, lo2 + 24)
    return lo2, hi2


def _stratified_round_robin(items: Sequence[Any], key_fn: Any) -> List[Any]:
    buckets: Dict[Any, List[Any]] = {}
    for x in items:
        buckets.setdefault(key_fn(x), []).append(x)
    keys = sorted(buckets.keys())
    out: List[Any] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                out.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _match_pred_events_to_gt_tracks(
    pred_events: Sequence[Dict[str, Any]],
    gt_tracks: Sequence[Sequence[Dict[str, Any]]],
) -> List[List[Dict[str, Any]]]:
    """Match predicted track clusters cleanly 1-to-1 to GT tracks via Hungarian note-overlap."""
    if not pred_events:
        return [[] for _ in gt_tracks]
    cl_map: Dict[int, List[Dict[str, Any]]] = {}
    for ev in pred_events:
        cl_map.setdefault(int(ev.get("track_id", 1)), []).append(dict(ev))
    pred_clusters = list(cl_map.values())
    M_gt, M_pr = len(gt_tracks), len(pred_clusters)
    ov = np.zeros((M_gt, M_pr), dtype=np.float64)
    for gi, g_notes in enumerate(gt_tracks):
        for pi, p_notes in enumerate(pred_clusters):
            hits = sum(
                1 for gn in g_notes
                if any(
                    int(pn["pitch_midi"]) == int(gn["pitch_midi"])
                    and abs(float(pn["onset_s"]) - float(gn["onset_s"])) <= 0.080
                    for pn in p_notes
                )
            )
            ov[gi, pi] = float(hits) + 1e-4 * float(len(p_notes))
    r_ind, c_ind = linear_sum_assignment(-ov)
    matched: List[List[Dict[str, Any]]] = [[] for _ in range(M_gt)]
    for r, c in zip(r_ind, c_ind):
        if ov[r, c] > 0.0:
            matched[r] = pred_clusters[c]
    for gi in range(M_gt):
        if not matched[gi] and M_pr > 0:
            matched[gi] = pred_clusters[int(np.argmax(ov[gi]))]
    return matched


def _decode_v8_from_bundle(bundle: Dict[str, torch.Tensor], dur_s: float) -> List[Dict[str, Any]]:
    with torch.no_grad():
        p_on = torch.sigmoid(bundle["onset_logit"]).cpu().numpy()
        p_off = torch.sigmoid(bundle["offset_logit"]).cpu().numpy()
        p_fr = torch.sigmoid(bundle["frame_logit"]).cpu().numpy()
        emb_t = bundle["track_emb"].cpu().numpy()
        s0_med = bundle["s0_all"][1].cpu().numpy()
        s0_long = bundle["s0_all"][2].cpu().numpy()
    return decode_v8_probs(
        p_on, p_off, p_fr, emb_t, s0_med, s0_long, float(dur_s),
        tau_frames=EMB_DECAY_TAU_FRAMES_V8, max_k=6, clust_mode="v74_merged",
    )


def _score_trans_mix(gt_flat: Sequence[Dict[str, Any]], pred_ev: Sequence[Dict[str, Any]], dur_s: float) -> Dict[str, Any]:
    f50, _, p50 = _greedy_match_f1(gt_flat, pred_ev, 0.050, False)
    foff, _, _ = _greedy_match_f1(gt_flat, pred_ev, 0.050, True)
    ffr = _frame_f1_100ms(gt_flat, pred_ev, dur_s)
    off_abs = [abs((float(pred_ev[pi]["offset_s"]) - float(gt_flat[gi]["offset_s"])) * 1000.0) for gi, pi in p50]
    off_sgn = [(float(pred_ev[pi]["offset_s"]) - float(gt_flat[gi]["offset_s"])) * 1000.0 for gi, pi in p50]

    # Hungarian Track-F1 and ID switches
    k_gt = len({int(g["track_id"]) for g in gt_flat})
    k_hat = len({int(e["track_id"]) for e in pred_ev}) if pred_ev else 0
    ari = _ari_from_pairs(gt_flat, pred_ev, p50) if (k_gt >= 2 and len(p50) >= 2) else None
    gt_tids = sorted({int(g["track_id"]) for g in gt_flat})
    pr_tids = sorted({int(e["track_id"]) for e in pred_ev}) if pred_ev else []
    tf1 = 0.0
    id_sw = 0
    if gt_tids and pr_tids and p50:
        mat = np.zeros((len(gt_tids), len(pr_tids)), dtype=np.float64)
        g2i = {t: i for i, t in enumerate(gt_tids)}
        p2i = {t: i for i, t in enumerate(pr_tids)}
        for gi, pi in p50:
            mat[g2i[int(gt_flat[gi]["track_id"])], p2i[int(pred_ev[pi]["track_id"])]] += 1.0
        ri, ci = linear_sum_assignment(-mat)
        tp_tr = float(sum(mat[r, c] for r, c in zip(ri, ci)))
        tf1 = (2.0 * tp_tr) / float(max(1, len(gt_flat) + len(pred_ev)))
        # Count chronological track-ID switches per GT track
        by_gt_t: Dict[int, List[Tuple[float, int]]] = {}
        for gi, pi in p50:
            by_gt_t.setdefault(int(gt_flat[gi]["track_id"]), []).append((float(gt_flat[gi]["onset_s"]), int(pred_ev[pi]["track_id"])))
        for seq in by_gt_t.values():
            seq.sort()
            for a, b in zip(seq[:-1], seq[1:]):
                if a[1] != b[1]:
                    id_sw += 1
    deg_ari = ari if (ari is not None and k_hat >= 2) else (0.0 if (k_gt >= 2 and k_hat < 2) else ari)
    return {
        "m50": float(f50),
        "off50": float(foff),
        "fr100": float(ffr),
        "track_f1": float(tf1),
        "ari": float(ari) if ari is not None else None,
        "deg_ari_excl": float(ari) if (ari is not None and k_hat >= 2) else None,
        "k_gt": int(k_gt),
        "k_hat": int(k_hat),
        "exact_k": int(k_hat == k_gt),
        "id_switches": int(id_sw),
        "off_abs_ms": float(np.median(off_abs)) if off_abs else None,
        "off_sgn_ms": float(np.median(off_sgn)) if off_sgn else None,
        "n_gt": int(len(gt_flat)),
        "n_pred": int(len(pred_ev)),
    }


# =============================================================================
# BLOCK 1 (`D-S34A-P1`): B4 -> H1_V8_STEP3_FACTORIZED COMPATIBILITY + TAIL POOLING + 60s VRAM/LATENCY
# =============================================================================
def _run_block1_b4_step3_compat(
    bridge: bridge_mod.HybridB4Step3Bridge,
    tm_bank: s3d.SF2Step3BankAdj,
    val_bank: s3d.AnonVST3CacheBankAdj,
    device: torch.device,
) -> Dict[str, Any]:
    print("[STAGE3.4A-B1] Building canonical Offline-Val fixtures (TimGM6mb, Offline-Val VST3, URMP 38..44, K=2 FX)...", flush=True)
    tm_fix = eval_adj._build_timgm_fixtures_adj(tm_bank, seed=41101)
    vst_fix = eval_adj._build_vst3_val_fixtures_adj(val_bank, seed=41202)
    urmp_raw = comp_v10._build_urmp_38_44_fixtures(seed=40909)
    urmp_fix = {"catalog": urmp_raw["catalog"], "dry_q": urmp_raw["dry_queries"], "wet_q": urmp_raw["solo_wet"], "poly_q": []}

    # --- 1a. Polyphonic Retrieval (`Oracle-GT` vs `pred_v8` vs `pred_b4`) ---
    def _eval_poly_retrieval(fix: Dict[str, Any], label: str) -> Dict[str, Any]:
        with torch.no_grad():
            cat_embs, cat_uids = [], []
            for c in fix["catalog"]:
                b = bridge.extract_step3_bundle(c["wav"])
                o = bridge.fac.forward_step3_on_tracks(b, [c["notes"]])
                cat_embs.append(o["e_timbre_dry"][0].cpu().numpy() if o["e_timbre_dry"] else np.zeros(64, dtype=np.float32))
                cat_uids.append(c["uid"])
            C_mat = np.stack(cat_embs, axis=0)
            u2i = {u: i for i, u in enumerate(cat_uids)}

            o_embs, o_uids = [], []
            v8_embs, v8_uids = [], []
            b4_embs, b4_uids = [], []
            v8_m50s, b4_m50s, v8_offs, b4_offs, v8_aris, b4_aris = [], [], [], [], [], []
            b4_empty_trks = v8_empty_trks = 0
            track_diag_rows: List[Dict[str, Any]] = []

            for mi, pmix in enumerate(fix["poly_q"]):
                wav = pmix["wav"]
                dur_s = float(pmix["dur_s"])
                gt_trks = [t["notes"] for t in pmix["tracks"]]
                gt_flat = [dict(n, track_id=ti + 1) for ti, t in enumerate(gt_trks) for n in t]

                b = bridge.extract_step3_bundle(wav)
                oo = bridge.fac.forward_step3_on_tracks(b, gt_trks)
                for ti, t in enumerate(pmix["tracks"]):
                    if ti < len(oo["e_timbre_dry"]):
                        o_embs.append(oo["e_timbre_dry"][ti].cpu().numpy())
                        o_uids.append(t["uid"])

                ev_v8 = _decode_v8_from_bundle(b, dur_s)
                ev_b4 = bridge.transcribe_b4(wav, sr=SR_DEFAULT)["events"]

                sc_v8 = _score_trans_mix(gt_flat, ev_v8, dur_s)
                sc_b4 = _score_trans_mix(gt_flat, ev_b4, dur_s)
                v8_m50s.append(sc_v8["m50"]); b4_m50s.append(sc_b4["m50"])
                if sc_v8["off_abs_ms"] is not None: v8_offs.append(sc_v8["off_abs_ms"])
                if sc_b4["off_abs_ms"] is not None: b4_offs.append(sc_b4["off_abs_ms"])
                if sc_v8["ari"] is not None: v8_aris.append(sc_v8["ari"])
                if sc_b4["ari"] is not None: b4_aris.append(sc_b4["ari"])

                pr_v8 = _match_pred_events_to_gt_tracks(ev_v8, gt_trks)
                pr_b4 = _match_pred_events_to_gt_tracks(ev_b4, gt_trks)

                op_v8 = bridge.fac.forward_step3_on_tracks(b, pr_v8)
                op_b4 = bridge.fac.forward_step3_on_tracks(b, pr_b4)
                mix_pitch_ranges = [
                    [min(int(n["pitch_midi"]) for n in tt["notes"]), max(int(n["pitch_midi"]) for n in tt["notes"])]
                    if tt["notes"] else [0, 0]
                    for tt in pmix["tracks"]
                ]
                for ti, t in enumerate(pmix["tracks"]):
                    gi = u2i[t["uid"]]
                    e_ora = oo["e_timbre_dry"][ti].cpu().numpy() if ti < len(oo["e_timbre_dry"]) else None
                    ho = int(np.argmax(np.matmul(C_mat, e_ora)) == gi) if e_ora is not None else 0
                    hv = 0
                    hb = 0
                    if ti < len(op_v8["e_timbre_dry"]) and pr_v8[ti]:
                        ev8_t = op_v8["e_timbre_dry"][ti].cpu().numpy()
                        v8_embs.append(ev8_t)
                        v8_uids.append(t["uid"])
                        hv = int(np.argmax(np.matmul(C_mat, ev8_t)) == gi)
                    else:
                        v8_empty_trks += 1
                    if ti < len(op_b4["e_timbre_dry"]) and pr_b4[ti]:
                        eb4_t = op_b4["e_timbre_dry"][ti].cpu().numpy()
                        b4_embs.append(eb4_t)
                        b4_uids.append(t["uid"])
                        hb = int(np.argmax(np.matmul(C_mat, eb4_t)) == gi)
                    else:
                        b4_empty_trks += 1
                    f_v8_t, _, _ = _greedy_match_f1(t["notes"], pr_v8[ti], 0.050, False)
                    f_b4_t, _, _ = _greedy_match_f1(t["notes"], pr_b4[ti], 0.050, False)
                    comp_ranges = [mix_pitch_ranges[tj] for tj in range(len(pmix["tracks"])) if tj != ti]
                    track_diag_rows.append({
                        "mix_idx": int(mi), "track_idx": int(ti), "uid": str(t["uid"]),
                        "target_pitch_range": mix_pitch_ranges[ti],
                        "companion_pitch_ranges": comp_ranges,
                        "ora_top1": ho, "v8_top1": hv, "b4_top1": hb,
                        "f50_v8": round(float(f_v8_t), 4), "f50_b4": round(float(f_b4_t), 4),
                        "mix_v8_ari": round(float(sc_v8["ari"]), 4) if sc_v8["ari"] is not None else None,
                        "mix_b4_ari": round(float(sc_b4["ari"]), 4) if sc_b4["ari"] is not None else None,
                    })

            b4_wins = sum(1 for r in track_diag_rows if r["b4_top1"] == 1 and r["v8_top1"] == 0)
            v8_wins = sum(1 for r in track_diag_rows if r["v8_top1"] == 1 and r["b4_top1"] == 0)
            ties_cnt = len(track_diag_rows) - b4_wins - v8_wins
            n_disc = b4_wins + v8_wins
            if n_disc > 0:
                k_min = min(b4_wins, v8_wins)
                p_mcn = min(1.0, 2.0 * sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc))
            else:
                p_mcn = 1.0
            flipped = [r for r in track_diag_rows if r["b4_top1"] != r["v8_top1"]]

            sc_o = gate_v10._score_retrieval(o_embs, o_uids, C_mat, u2i)
            sc_v = gate_v10._score_retrieval(v8_embs, v8_uids, C_mat, u2i)
            sc_b = gate_v10._score_retrieval(b4_embs, b4_uids, C_mat, u2i)
            return {
                "bank": label,
                "n_catalog": len(cat_uids),
                "n_poly_mixes": len(fix["poly_q"]),
                "poly_oracle_gt": sc_o,
                "poly_pred_v8": sc_v,
                "poly_pred_b4": sc_b,
                "b4_minus_v8_top1": round(sc_b["top1"] - sc_v["top1"], 4),
                "b4_minus_v8_top5": round(sc_b["top5"] - sc_v["top5"], 4),
                "b4_minus_v8_mrr": round(sc_b["mrr"] - sc_v["mrr"], 4),
                "mcnemar_b4_vs_v8": {
                    "b4_wins": int(b4_wins), "ties": int(ties_cnt), "v8_wins": int(v8_wins),
                    "p_exact_2sided": round(float(p_mcn), 4),
                },
                "flipped_tracks_b4_vs_v8": flipped,
                "b4_empty_tracks": int(b4_empty_trks),
                "v8_empty_tracks": int(v8_empty_trks),
                "mix_transcription_diag": {
                    "v8_m50": round(float(np.mean(v8_m50s)), 4),
                    "b4_m50": round(float(np.mean(b4_m50s)), 4),
                    "v8_ari": round(float(np.mean(v8_aris)), 4) if v8_aris else None,
                    "b4_ari": round(float(np.mean(b4_aris)), 4) if b4_aris else None,
                    "v8_med_off_abs_ms": round(float(np.median(v8_offs)), 2) if v8_offs else None,
                    "b4_med_off_abs_ms": round(float(np.median(b4_offs)), 2) if b4_offs else None,
                },
            }

    ret_tm = _eval_poly_retrieval(tm_fix, "TimGM6mb_100")
    ret_vst = _eval_poly_retrieval(vst_fix, "OfflineVal_VST3_69")

    # Document exact sub-A0 (<21) and <29 composition of unfiltered canonical `eval_adj` VST3 poly fixture
    n_vst_tot = sum(len(m["tracks"]) for m in vst_fix["poly_q"])
    n_vst_sub21 = sum(1 for m in vst_fix["poly_q"] for t in m["tracks"] if min(int(n["pitch_midi"]) for n in t["notes"]) < 21)
    n_vst_sub29 = sum(1 for m in vst_fix["poly_q"] for t in m["tracks"] if min(int(n["pitch_midi"]) for n in t["notes"]) < 29)
    n_mix_sub21 = sum(1 for m in vst_fix["poly_q"] if any(min(int(n["pitch_midi"]) for n in t["notes"]) < 21 for t in m["tracks"]))
    n_mix_sub29 = sum(1 for m in vst_fix["poly_q"] if any(min(int(n["pitch_midi"]) for n in t["notes"]) < 29 for t in m["tracks"]))
    ret_vst["pitch_domain_composition"] = {
        "n_tracks_total": int(n_vst_tot),
        "n_tracks_with_sub_a0_lt21": int(n_vst_sub21),
        "n_tracks_with_lt29": int(n_vst_sub29),
        "n_mixes_total": int(len(vst_fix["poly_q"])),
        "n_mixes_with_any_lt21": int(n_mix_sub21),
        "n_mixes_with_any_lt29": int(n_mix_sub29),
    }

    # True 1-factor paired ablation of `eval_adj._build_vst3_val_fixtures_adj(val_bank, seed=41202)`:
    # Exact same `28` mixes, preset picks, shuffled pans, `-4..+3 dB` track gain jitter, `intrinsic_dry`
    # insert-FX gate, and bus FX — changing STRICTLY ONE FACTOR: restricting `sus_p` to sounding `MIDI 21..108`!
    def _build_paired_vst3_poly_midi21_108(seed: int = 41202) -> List[Dict[str, Any]]:
        rng_p = np.random.default_rng(seed)
        # Advance RNG identically through catalog/dry_q/wet_q so poly_q mix picks & pans match `seed=41202`!
        for idx, aid in enumerate(val_bank.ids):
            rec = val_bank.presets[aid]
            sus_p, _, stac_p = val_bank.available_pitches_and_vels(aid)
            _ = s3d._sample_phrase_notes_adj(sus_p, rng_p, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
            _ = s3d._sample_phrase_notes_adj(sus_p, rng_p, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
            _ = float(rng_p.uniform(-0.6, 0.6)); _ = float(rng_p.uniform(-8.0, 4.0))
            w_pool = sus_p[len(sus_p) // 2 :] if (len(sus_p) >= 2 and idx % 2 == 0) else (sus_p[: max(1, len(sus_p) // 2)] if len(sus_p) >= 2 else sus_p)
            art = "stac" if (stac_p and idx % 3 == 1) else "sus"
            if art == "stac": w_pool = stac_p
            n_wq = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(w_pool, rng_p, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation=art))
            _ = float(rng_p.uniform(-0.7, 0.7)); _ = float(rng_p.uniform(-6.0, 4.0))
            if bool(rec["intrinsic_dry"]):
                ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
                bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
            else:
                ins_c = "clean_dry"; bus_c = "bus_comp" if (idx % 2 == 0) else "bus_reverb"
            z_dummy = np.zeros((256, 2), dtype=np.float32)
            _, _ = s3d.apply_insert_fx_adj(z_dummy, ins_c, rng_p, sr=SR_DEFAULT, split="eval")
            _, _ = s3d.apply_bus_fx_adj(z_dummy, bus_c, rng_p, sr=SR_DEFAULT, split="eval")
        poly_out: List[Dict[str, Any]] = []
        for mi in range(28):
            k_n = 2 if (mi % 3 != 2) else 3
            chosen = [val_bank.ids[int(x)] for x in rng_p.choice(len(val_bank.ids), size=k_n, replace=False)]
            dur_m = 4.2
            pans = np.linspace(-0.7, 0.7, k_n)
            rng_p.shuffle(pans)
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            trks = []
            for ti, aid in enumerate(chosen):
                rec = val_bank.presets[aid]
                sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
                ok_p = [
                    int(rp) for rp in sus_p
                    if 21 <= int(val_bank.to_sounding_notes(aid, [{"pitch_midi": int(rp), "onset_s": 0.0, "offset_s": 0.5, "vel": 96}])[0]["pitch_midi"]) <= 108
                ]
                if not ok_p:
                    ok_p = list(sus_p)
                nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok_p, rng_p, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
                rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                gain_j = float(rng_p.uniform(-4.0, 3.0))
                if rms_s > 1e-6:
                    ws = (ws * (0.11 / rms_s) * float(10.0 ** (gain_j / 20.0))).astype(np.float32)
                ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)] if bool(rec["intrinsic_dry"]) else "clean_dry"
                wf, im = s3d.apply_insert_fx_adj(ws, ic, rng_p, sr=SR_DEFAULT, split="eval")
                buf += wf.astype(np.float64)
                trks.append({"uid": aid, "notes": nt, "meta": rec, "ins_meta": im})
            bc = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
            wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bc, rng_p, sr=SR_DEFAULT, split="eval")
            poly_out.append({"wav": wmix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm})
        return poly_out

    vst21_poly = _build_paired_vst3_poly_midi21_108(seed=41202)
    # Verify exact 28-mix preset pairing with unfiltered `vst_fix["poly_q"]`!
    paired_preset_matches = sum(
        1 for m1, m2 in zip(vst_fix["poly_q"], vst21_poly)
        if [t["uid"] for t in m1["tracks"]] == [t["uid"] for t in m2["tracks"]]
    )
    vst21_fix = {"catalog": vst_fix["catalog"], "poly_q": vst21_poly}
    ret_vst21 = _eval_poly_retrieval(vst21_fix, "OfflineVal_VST3_69_Paired_MIDI21_108")
    ret_vst21["paired_mix_preset_identity"] = f"{paired_preset_matches}/{len(vst21_poly)}"
    ret_vst21["pitch_domain_composition"] = {
        "n_tracks_total": sum(len(m["tracks"]) for m in vst21_poly),
        "n_tracks_with_sub_a0_lt21": sum(1 for m in vst21_poly for t in m["tracks"] if min(int(n["pitch_midi"]) for n in t["notes"]) < 21),
        "n_tracks_with_lt29": sum(1 for m in vst21_poly for t in m["tracks"] if min(int(n["pitch_midi"]) for n in t["notes"]) < 29),
    }

    # URMP 38..44 solo anchor parity check through `HybridB4Step3Bridge`
    with torch.no_grad():
        uc_embs, uc_uids = [], []
        for c in urmp_fix["catalog"]:
            b = bridge.extract_step3_bundle(c["wav"])
            o = bridge.fac.forward_step3_on_tracks(b, [c["notes"]])
            uc_embs.append(o["e_timbre_dry"][0].cpu().numpy())
            uc_uids.append(c["uid"])
        UC = np.stack(uc_embs, axis=0)
        uu2i = {u: i for i, u in enumerate(uc_uids)}
        uw_embs, uw_uids = [], []
        for q in urmp_fix["wet_q"]:
            b = bridge.extract_step3_bundle(q["wav"])
            o = bridge.fac.forward_step3_on_tracks(b, [q["notes"]])
            uw_embs.append(o["e_timbre_dry"][0].cpu().numpy())
            uw_uids.append(q["uid"])
        urmp_wet = gate_v10._score_retrieval(uw_embs, uw_uids, UC, uu2i)

    # --- 1b. `K = 2` FX Disentanglement (`Oracle-GT` vs `pred_v8` vs `pred_b4` vs `pred_b4_tail_capped`) ---
    print("[STAGE3.4A-B1] Scoring K=2 FX disentanglement + B4 off_abs_ms tail-pooling sensitivity...", flush=True)
    rng_fx = np.random.default_rng(41404)
    sf2_progs_rr = _stratified_round_robin(tm_bank.progs, lambda p: comp_v10._gm_family_name(p))
    sf2_dry = [(tm_bank.meta[p]["patch_uid"], "sf2", p) for p in sf2_progs_rr[:30]]
    dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
    by_strat: Dict[str, List[str]] = {}
    for aid in dry_vids:
        by_strat.setdefault(str(val_bank.presets[aid].get("val_stratum", "unknown")), []).append(aid)
    for sk in list(by_strat.keys()):
        by_strat[sk] = _stratified_round_robin(by_strat[sk], lambda a: str(val_bank.presets[a].get("acoustic_role_bucket", "unknown")))
    dry_vids_rr: List[str] = []
    s_idx = 0
    while True:
        added = False
        for sk in sorted(by_strat.keys()):
            if s_idx < len(by_strat[sk]):
                dry_vids_rr.append(by_strat[sk][s_idx]); added = True
        if not added:
            break
        s_idx += 1
    vst_dry = [(aid, "vst3", aid) for aid in dry_vids_rr]
    all_dry_sources = sf2_dry + vst_dry[:20]

    rng_k = np.random.default_rng(41404 + 505)
    k2_mixes = []
    for mi in range(36):
        p1, p2 = [all_dry_sources[int(x)] for x in rng_k.choice(len(all_dry_sources), size=2, replace=False)]
        ins1 = INSERT_FX_CLASSES[mi % len(INSERT_FX_CLASSES)]
        ins2 = INSERT_FX_CLASSES[(mi + 1 + (mi % 4)) % len(INSERT_FX_CLASSES)]
        if ins2 == ins1:
            ins2 = INSERT_FX_CLASSES[(INSERT_FX_CLASSES.index(ins1) + 1) % len(INSERT_FX_CLASSES)]
        bus_c = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
        dur_m = 4.2
        pans = [-0.65, 0.65] if (mi % 4 != 3) else [0.0, 0.0]
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        gt_trks, ins_metas, src_info = [], [], []
        for ti, (uid, src, key, ic) in enumerate(((p1[0], p1[1], p1[2], ins1), (p2[0], p2[1], p2[2], ins2))):
            if src == "sf2":
                lo, hi = _idiomatic_sf2_range(key, tm_bank.meta[key])
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_k, dur_s=dur_m, n_notes=6, vel_mode="realistic")
                wt_s = tm_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            else:
                sus_p, _, _ = val_bank.available_pitches_and_vels(key)
                nt = val_bank.to_sounding_notes(key, s3d._sample_phrase_notes_adj(sus_p, rng_k, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                wt_s = val_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                wt_s = (wt_s * (0.11 / rms_s)).astype(np.float32)
            wf, im = s3d.apply_insert_fx_adj(wt_s, ic, rng_k, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            gt_trks.append(nt)
            ins_metas.append(im)
            src_info.append({"uid": uid, "src": src, "key": key})
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bus_c, rng_k, sr=SR_DEFAULT, split="eval")
        k2_mixes.append({"wav": wmix, "dur_s": dur_m, "gt_trks": gt_trks, "ins_metas": ins_metas, "bus_meta": bm, "src_info": src_info})

    def _empty_k2_acc() -> Dict[str, Any]:
        return {
            "bus_embs": [], "ins_embs": [], "mix_ids": [], "ins_ids": [], "bus_ids": [],
            "ins_c": 0, "ins_n": 0, "bus_c": 0, "bus_n": 0,
            "rt_gt": [], "rt_pr": [], "dr_gt": [], "dr_pr": [],
            "per_mix_rt_err": [], "per_mix_bus_cos": [],
        }

    k2_arms = ("oracle_gt", "pred_v8", "pred_b4", "pred_b4_tail_capped")
    k2_acc = {a: _empty_k2_acc() for a in k2_arms}
    b4_k2_offs, v8_k2_offs = [], []
    b4_k2_per_mix_off, b4_k2_per_mix_rterr, b4_k2_per_mix_bcos = [], [], []

    def _cap_b4_tails(trks: Sequence[Sequence[Dict[str, Any]]], max_dur_s: float = 0.55) -> List[List[Dict[str, Any]]]:
        out_t: List[List[Dict[str, Any]]] = []
        for t in trks:
            nt = []
            for e in t:
                e2 = dict(e)
                e2["offset_s"] = min(float(e["offset_s"]), float(e["onset_s"]) + float(max_dur_s))
                nt.append(e2)
            out_t.append(nt)
        return out_t

    def _rec_k2(st: Dict[str, Any], o_view: Dict[str, Any], mi: int, ins_metas: List[Dict[str, Any]], bus_meta: Dict[str, Any], active_trks: Sequence[Sequence[Dict[str, Any]]]) -> Tuple[Optional[float], Optional[float]]:
        mix_errs, mix_eb = [], []
        for ti in range(min(2, len(o_view["e_fx_insert"]))):
            if not active_trks[ti]:
                continue
            eb = o_view["e_fx_bus"][ti].cpu().numpy()
            ei = o_view["e_fx_insert"][ti].cpu().numpy()
            mix_eb.append(eb)
            st["bus_embs"].append(eb)
            st["ins_embs"].append(ei)
            st["mix_ids"].append(mi)
            gt_i = int(ins_metas[ti]["insert_idx"])
            gt_b = int(bus_meta["bus_idx"])
            st["ins_ids"].append(gt_i)
            st["bus_ids"].append(gt_b)
            pr_i = int(torch.argmax(o_view["insert_fam_logits"][ti]).item())
            pr_b = int(torch.argmax(o_view["bus_fam_logits"][ti]).item())
            st["ins_c"] += int(pr_i == gt_i); st["ins_n"] += 1
            st["bus_c"] += int(pr_b == gt_b); st["bus_n"] += 1
            rt_g = float(bus_meta["bus_rt60_s"])
            rt_p = float(o_view["bus_rt60_norm"][ti].item()) * 2.5
            st["rt_gt"].append(rt_g); st["rt_pr"].append(rt_p)
            mix_errs.append(abs(rt_p - rt_g))
            st["dr_gt"].append(float(ins_metas[ti]["drive_db"]))
            st["dr_pr"].append(float(o_view["insert_drive_norm"][ti].item()) * 24.0)
        bcos = float(np.dot(mix_eb[0], mix_eb[1])) if len(mix_eb) == 2 else None
        rterr = float(np.mean(mix_errs)) if mix_errs else None
        return rterr, bcos

    with torch.no_grad():
        for mi, mrec in enumerate(k2_mixes):
            wav = mrec["wav"]
            dur_s = float(mrec["dur_s"])
            gt_trks = mrec["gt_trks"]
            gt_flat = [dict(n, track_id=ti + 1) for ti, t in enumerate(gt_trks) for n in t]
            b = bridge.extract_step3_bundle(wav)
            ev_v8 = _decode_v8_from_bundle(b, dur_s)
            ev_b4 = bridge.transcribe_b4(wav, sr=SR_DEFAULT)["events"]

            sc_v8 = _score_trans_mix(gt_flat, ev_v8, dur_s)
            sc_b4 = _score_trans_mix(gt_flat, ev_b4, dur_s)
            if sc_v8["off_abs_ms"] is not None: v8_k2_offs.append(sc_v8["off_abs_ms"])
            if sc_b4["off_abs_ms"] is not None: b4_k2_offs.append(sc_b4["off_abs_ms"])

            pr_v8 = _match_pred_events_to_gt_tracks(ev_v8, gt_trks)
            pr_b4 = _match_pred_events_to_gt_tracks(ev_b4, gt_trks)
            pr_b4_cap = _cap_b4_tails(pr_b4, max_dur_s=0.55)

            for anm, trks in (
                ("oracle_gt", gt_trks),
                ("pred_v8", pr_v8),
                ("pred_b4", pr_b4),
                ("pred_b4_tail_capped", pr_b4_cap),
            ):
                o = bridge.fac.forward_step3_on_tracks(b, trks)
                rterr, bcos = _rec_k2(k2_acc[anm], o, mi, mrec["ins_metas"], mrec["bus_meta"], trks)
                if anm == "pred_b4" and sc_b4["off_abs_ms"] is not None and rterr is not None and bcos is not None:
                    b4_k2_per_mix_off.append(sc_b4["off_abs_ms"])
                    b4_k2_per_mix_rterr.append(rterr)
                    b4_k2_per_mix_bcos.append(bcos)

    def _fin_k2(st: Dict[str, Any]) -> Dict[str, Any]:
        B_m = np.stack(st["bus_embs"], axis=0)
        I_m = np.stack(st["ins_embs"], axis=0)
        SB = np.matmul(B_m, B_m.T)
        SI = np.matmul(I_m, I_m.T)
        b_same, b_diff, i_same_dm, i_diff_sm = [], [], [], []
        for u in range(len(st["mix_ids"])):
            for v in range(u + 1, len(st["mix_ids"])):
                if st["mix_ids"][u] == st["mix_ids"][v]:
                    b_same.append(float(SB[u, v]))
                    if st["ins_ids"][u] != st["ins_ids"][v]:
                        i_diff_sm.append(float(SI[u, v]))
                else:
                    if st["bus_ids"][u] != st["bus_ids"][v]:
                        b_diff.append(float(SB[u, v]))
                    if st["ins_ids"][u] == st["ins_ids"][v]:
                        i_same_dm.append(float(SI[u, v]))
        bs_m = float(np.mean(b_same)) if b_same else 0.0
        bd_m = float(np.mean(b_diff)) if b_diff else 0.0
        is_m = float(np.mean(i_same_dm)) if i_same_dm else 0.0
        id_m = float(np.mean(i_diff_sm)) if i_diff_sm else 0.0
        rt_g, rt_p = np.array(st["rt_gt"]), np.array(st["rt_pr"])
        dr_g, dr_p = np.array(st["dr_gt"]), np.array(st["dr_pr"])
        rt_r = float(np.corrcoef(rt_g, rt_p)[0, 1]) if np.std(rt_g) > 1e-6 and np.std(rt_p) > 1e-6 else 0.0
        dr_r = float(np.corrcoef(dr_g, dr_p)[0, 1]) if np.std(dr_g) > 1e-6 and np.std(dr_p) > 1e-6 else 0.0
        return {
            "n_tracks": int(st["ins_n"]),
            "bus_same_mix_cos": round(bs_m, 4),
            "bus_diff_mix_cos": round(bd_m, 4),
            "bus_axis": round(bs_m - bd_m, 4),
            "ins_same_diff_mix_cos": round(is_m, 4),
            "ins_diff_same_mix_cos": round(id_m, 4),
            "ins_axis": round(is_m - id_m, 4),
            "insert_fam_acc": round(float(st["ins_c"]) / max(1, st["ins_n"]), 4),
            "bus_fam_acc": round(float(st["bus_c"]) / max(1, st["bus_n"]), 4),
            "rt60_pearson_r": round(rt_r, 4),
            "drive_pearson_r": round(dr_r, 4),
        }

    k2_res = {a: _fin_k2(k2_acc[a]) for a in k2_arms}
    off_rt_corr = (
        float(np.corrcoef(b4_k2_per_mix_off, b4_k2_per_mix_rterr)[0, 1])
        if len(b4_k2_per_mix_off) >= 5 and np.std(b4_k2_per_mix_off) > 1e-6 else 0.0
    )
    off_bcos_corr = (
        float(np.corrcoef(b4_k2_per_mix_off, b4_k2_per_mix_bcos)[0, 1])
        if len(b4_k2_per_mix_off) >= 5 and np.std(b4_k2_per_mix_off) > 1e-6 else 0.0
    )

    # --- 1c. Unbiased Paired Velocity Parity (`vel_map` MIDI 21..108, Disaggregated SF2 vs VST3 + Paired Common Subset) ---
    print("[STAGE3.4A-B1] Checking paired velocity parity on B4-decoded notes vs v8-decoded notes (SF2 + VST3 vel_map >= 21)...", flush=True)
    rng_v = np.random.default_rng(41599)
    resp_vids_all = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("vel_identifiable", False))]
    resp_vids_rr = _stratified_round_robin(resp_vids_all, lambda a: str(val_bank.presets[a].get("acoustic_role_bucket", "unknown")))
    vel_clips: List[Tuple[str, str, np.ndarray, List[Dict[str, Any]]]] = []
    for p in sf2_progs_rr[:16]:
        m = tm_bank.meta[p]
        lo, hi = _idiomatic_sf2_range(p, m)
        c = (lo + hi) // 2
        nt = s3d._sample_phrase_notes_adj(list(range(max(lo, c - 4), min(hi, c + 4) + 1)), rng_v, dur_s=3.4, n_notes=7, vel_mode="realistic")
        w = tm_bank.render_track_phrase(p, nt, dur_s=3.4, pan=float(rng_v.uniform(-0.5, 0.5)))
        vel_clips.append(("sf2", m["patch_uid"], w, nt))
    for aid in resp_vids_rr:
        if sum(1 for c in vel_clips if c[0] == "vst3") >= 16:
            break
        _, vel_map, _ = val_bank.available_pitches_and_vels(aid)
        # Strictly multi-velocity cached pitches inside certified MIDI 21..108 domain!
        mv_p = [
            int(rp) for rp, vlist in sorted(vel_map.items())
            if len(vlist) >= 3
            and 21 <= int(val_bank.to_sounding_notes(aid, [{"pitch_midi": int(rp), "onset_s": 0.0, "offset_s": 0.5, "vel": 96}])[0]["pitch_midi"]) <= 108
        ]
        if not mv_p:
            continue
        # Sample single narrow multi-velocity pitch per clip so register bias is zero and all notes have true multi-vel layers!
        p_use = [mv_p[0]]
        avail_v = sorted(int(x) for x in vel_map[mv_p[0]])
        nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(p_use, rng_v, dur_s=3.4, n_notes=7, vel_mode="realistic", allowed_vels=avail_v))
        w = val_bank.render_track_phrase(aid, nt, dur_s=3.4, pan=float(rng_v.uniform(-0.5, 0.5)))
        vel_clips.append(("vst3", aid, w, nt))

    vel_clip_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for src, cid, w, gt_n in vel_clips:
            v_gt_all = np.array([float(n["vel"]) for n in gt_n], dtype=np.float64)
            if len(gt_n) < 4 or np.std(v_gt_all) < 5.0:
                continue
            b = bridge.extract_step3_bundle(w)
            ev_v8 = _decode_v8_from_bundle(b, 3.4)
            ev_b4 = bridge.transcribe_b4(w, sr=SR_DEFAULT)["events"]
            row: Dict[str, Any] = {"source": src, "id": cid, "oracle_gt": None, "pred_v8": None, "pred_b4": None}

            oo = bridge.fac.forward_step3_on_tracks(b, [gt_n])
            vp = oo["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
            vc = v_gt_all - np.mean(v_gt_all)
            if np.std(vp) > 1e-6:
                row["oracle_gt"] = {"r": float(np.corrcoef(vp, vc)[0, 1]), "mae_rel": float(np.mean(np.abs(vp - vc)))}

            for anm, evs in (("pred_v8", ev_v8), ("pred_b4", ev_b4)):
                _, _, pairs = _greedy_match_f1(gt_n, evs, 0.050, False)
                if len(pairs) < 4:
                    continue
                matched_ev = [evs[pi] for _, pi in pairs]
                matched_vg = np.array([float(gt_n[gi]["vel"]) for gi, _ in pairs], dtype=np.float64)
                if np.std(matched_vg) < 5.0:
                    continue
                op = bridge.fac.forward_step3_on_tracks(b, [matched_ev])
                vp2 = op["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                vc2 = matched_vg - np.mean(matched_vg)
                if np.std(vp2) > 1e-6:
                    row[anm] = {"r": float(np.corrcoef(vp2, vc2)[0, 1]), "mae_rel": float(np.mean(np.abs(vp2 - vc2)))}
            vel_clip_rows.append(row)

    def _agg_vel(rows: Sequence[Dict[str, Any]], paired_only: bool = False) -> Dict[str, Any]:
        sub = [r for r in rows if (r["oracle_gt"] is not None and r["pred_v8"] is not None and r["pred_b4"] is not None)] if paired_only else list(rows)
        out_v: Dict[str, Any] = {}
        for a in ("oracle_gt", "pred_v8", "pred_b4"):
            vals = [r[a] for r in sub if r[a] is not None]
            out_v[a] = {
                "n_clips": len(vals),
                "r": round(float(np.mean([x["r"] for x in vals])), 4) if vals else 0.0,
                "mae_rel": round(float(np.mean([x["mae_rel"] for x in vals])), 3) if vals else 0.0,
            }
        return out_v

    vel_compat = {
        "all_paired_common": _agg_vel(vel_clip_rows, paired_only=True),
        "sf2_paired_common": _agg_vel([r for r in vel_clip_rows if r["source"] == "sf2"], paired_only=True),
        "vst3_paired_common": _agg_vel([r for r in vel_clip_rows if r["source"] == "vst3"], paired_only=True),
        "all_unpaired_coverage": _agg_vel(vel_clip_rows, paired_only=False),
        "sf2_unpaired_coverage": _agg_vel([r for r in vel_clip_rows if r["source"] == "sf2"], paired_only=False),
        "vst3_unpaired_coverage": _agg_vel([r for r in vel_clip_rows if r["source"] == "vst3"], paired_only=False),
    }

    # --- 1d. Edge-Case Safety (`0` NaN/Inf/Crash) & Exact Short-Clip Parity ---
    print("[STAGE3.4A-B1] Testing edge-case robustness (empty, 1-note, dense K=4..6) & short-clip parity...", flush=True)
    w_sil = np.zeros((SR_DEFAULT * 2, 2), dtype=np.float32)
    r_sil = bridge.analyze_waveform_hybrid(w_sil)
    w_1n = tm_bank.render_track_phrase(tm_bank.progs[0], [{"pitch_midi": 60, "onset_s": 0.2, "offset_s": 0.9, "vel": 96}], dur_s=2.0, pan=0.0)
    r_empty_trks = bridge.analyze_waveform_hybrid(w_1n, tracks_notes=[])
    r_mixed_empty = bridge.analyze_waveform_hybrid(w_1n, tracks_notes=[[], [{"pitch_midi": 60, "onset_s": 0.2, "offset_s": 0.9}], []])
    r_1n = bridge.analyze_waveform_hybrid(w_1n, tracks_notes=[[{"pitch_midi": 60, "onset_s": 0.2, "offset_s": 0.9}]])

    # Verify exact 0.0 parity on <= 12 s clips between:
    # (1) bridge.extract_step3_bundle vs fac.extract_frozen_core_frame_bundle
    # (2) single-arm bridge.transcribe_b4 vs canonical transcribe_v74_single_pass_all(...)[0]
    from h1_v74_decoder import transcribe_v74_single_pass_all
    b_dir = bridge.fac.extract_frozen_core_frame_bundle(torch.from_numpy(w_1n).to(device))
    b_brg = bridge.extract_step3_bundle(w_1n, chunk_s=12.0)
    short_clip_max_diff = float(max((b_dir[k] - b_brg[k]).abs().max().item() for k in ("h1", "h2", "h_emb", "s0_harm4_db_key", "hf_feat")))
    ev_b4_ref, _, _, _, _ = transcribe_v74_single_pass_all(bridge.b4_model, w_1n, device=device, sr=SR_DEFAULT, tau_frames=EMB_DECAY_TAU_FRAMES_V74, chunk_s=12.0)
    ev_b4_sa = bridge.transcribe_b4(w_1n, sr=SR_DEFAULT, chunk_s=12.0)["events"]
    b4_single_arm_exact_parity = bool(ev_b4_ref == ev_b4_sa)

    # Verify chunk_s=6.0 OA parity against chunk_s=12.0 direct on an 11.5 s clip (timbre/insert/bus cosine >= 0.99)
    w_11 = tm_bank.render_track_phrase(
        tm_bank.progs[0],
        [{"pitch_midi": 55 + (k * 3) % 15, "onset_s": 0.3 + k * 0.9, "offset_s": 0.8 + k * 0.9, "vel": 96} for k in range(11)],
        dur_s=11.5, pan=0.0,
    )
    nt_11 = [{"pitch_midi": 55 + (k * 3) % 15, "onset_s": 0.3 + k * 0.9, "offset_s": 0.8 + k * 0.9} for k in range(11)]
    with torch.no_grad():
        b_12_full = bridge.extract_step3_bundle(w_11, chunk_s=12.0)
        b_6_oa = bridge.extract_step3_bundle(w_11, chunk_s=5.0, long_chunk_s=6.0, overlap_s=1.2)
        o_12_full = bridge.fac.forward_step3_on_tracks(b_12_full, [nt_11])
        o_6_oa = bridge.fac.forward_step3_on_tracks(b_6_oa, [nt_11])
        oa_timbre_cos = round(float((o_12_full["e_timbre_dry"][0] * o_6_oa["e_timbre_dry"][0]).sum().item()), 5)
        oa_ins_cos = round(float((o_12_full["e_fx_insert"][0] * o_6_oa["e_fx_insert"][0]).sum().item()), 5)
        oa_bus_cos = round(float((o_12_full["e_fx_bus"][0] * o_6_oa["e_fx_bus"][0]).sum().item()), 5)
        del b_12_full, b_6_oa, o_12_full, o_6_oa

    # Live synthetic verification of `compute_note_synchronous_harmonic_cues` (`[A-S34A-B1]`):
    # Test E1 (28), E2 (40), B2 (47), A3 (57) with exact H3/H1 = -20.0 dB under gain c in {0.5, 2.0, 1e-4}
    c0_max_drift_db = 0.0
    h3_max_err_db = 0.0
    t_syn = np.arange(SR_DEFAULT, dtype=np.float64) / float(SR_DEFAULT)
    for pm_t in (28, 40, 47, 57):
        f0_t = 440.0 * (2.0 ** ((pm_t - 69.0) / 12.0))
        sig_t = (np.sin(2.0 * math.pi * f0_t * t_syn) + 0.1 * np.sin(2.0 * math.pi * 3.0 * f0_t * t_syn)).astype(np.float64)
        w_t = np.stack([sig_t, sig_t], axis=-1)
        nt_t = [{"pitch_midi": pm_t, "onset_s": 0.05, "offset_s": 0.85}]
        c1 = bridge_mod.compute_note_synchronous_harmonic_cues(w_t, nt_t, sr=SR_DEFAULT)
        h3_max_err_db = max(h3_max_err_db, abs(c1["tilt_odd_db"] - (-20.0)))
        for sc_g in (0.5, 2.0, 1e-4):
            cg = bridge_mod.compute_note_synchronous_harmonic_cues(w_t * sc_g, nt_t, sr=SR_DEFAULT)
            for kk in ("tilt_odd_db", "tilt_25_db", "mid_db", "hf_db"):
                c0_max_drift_db = max(c0_max_drift_db, abs(c1[kk] - cg[kk]))
    assert h3_max_err_db < 0.5, f"Synthetic H3/H1 accuracy failed: err={h3_max_err_db:.3f} dB"
    assert c0_max_drift_db < 1e-10, f"Synthetic c^0 invariance failed: drift={c0_max_drift_db:.3e} dB"

    # Dense K = 4, 5, 6 mixes (`n = 6` mixes)
    rng_d = np.random.default_rng(41888)
    dense_ok = 0
    dense_nf = 0
    dense_k_hats = []
    for ki_idx, K_d in enumerate((4, 4, 5, 5, 6, 6)):
        picks = [tm_bank.progs[int(x)] for x in rng_d.choice(len(tm_bank.progs), size=K_d, replace=False)]
        pans = np.linspace(-0.80, 0.80, K_d)
        buf = np.zeros((int(round(4.5 * SR_DEFAULT)), 2), dtype=np.float64)
        for ti, p in enumerate(picks):
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_d, dur_s=4.5, n_notes=6, vel_mode="realistic")
            ws = tm_bank.render_track_phrase(p, nt, dur_s=4.5, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                ws = (ws * (0.09 / rms_s)).astype(np.float32)
            buf += ws.astype(np.float64)
        rd = bridge.analyze_waveform_hybrid(buf.astype(np.float32))
        if rd["status"] == "ok" and rd["nonfinite_count"] == 0:
            dense_ok += 1
        dense_nf += int(rd["nonfinite_count"])
        dense_k_hats.append(len(rd["track_ids"]))

    edge_cases = {
        "digital_silence_status": r_sil["status"],
        "empty_track_list_status": r_empty_trks["status"],
        "mixed_empty_active_status": r_mixed_empty["status"],
        "mixed_empty_active_nonfinite": int(r_mixed_empty["nonfinite_count"]),
        "single_note_status": r_1n["status"],
        "single_note_nonfinite": int(r_1n["nonfinite_count"]),
        "dense_k4_to_6_ok": f"{dense_ok}/6",
        "dense_k4_to_6_nonfinite": int(dense_nf),
        "dense_k4_to_6_k_hats": dense_k_hats,
        "short_clip_exact_parity_max_diff": short_clip_max_diff,
        "b4_single_arm_exact_parity": b4_single_arm_exact_parity,
        "long_oa_6s_vs_12s_timbre_cos": oa_timbre_cos,
        "long_oa_6s_vs_12s_insert_cos": oa_ins_cos,
        "long_oa_6s_vs_12s_bus_cos": oa_bus_cos,
        "harmonic_cues_synthetic_h3_max_err_db": round(float(h3_max_err_db), 4),
        "harmonic_cues_synthetic_c0_max_drift_db": float(f"{c0_max_drift_db:.3e}"),
        "all_edge_cases_clean": bool(
            r_sil["status"] == "silent_or_short"
            and r_empty_trks["status"] == "no_active_tracks"
            and r_mixed_empty["status"] == "ok" and r_mixed_empty["nonfinite_count"] == 0
            and r_1n["status"] == "ok" and r_1n["nonfinite_count"] == 0
            and dense_ok == 6 and dense_nf == 0
            and short_clip_max_diff == 0.0
            and b4_single_arm_exact_parity
            and h3_max_err_db < 0.5
            and c0_max_drift_db < 1e-5
        ),
    }

    # --- 1e. `60.0 s` Stereo Peak CUDA VRAM & Wall-Time Latency Profile (`D-S34A-P1(d)`) ---
    print("[STAGE3.4A-B1] Profiling 60.0 s stereo CUDA peak VRAM & wall-time latency (B4-only vs Sequential Hybrid)...", flush=True)
    rng_60 = np.random.default_rng(60601)
    dur_60 = 60.0
    n_60 = int(round(dur_60 * SR_DEFAULT))
    w_60 = np.zeros((n_60, 2), dtype=np.float64)
    progs_60 = [sf2_progs_rr[0], sf2_progs_rr[4], sf2_progs_rr[8], sf2_progs_rr[12]]
    pans_60 = [-0.70, -0.25, +0.25, +0.70]
    for ti, (p, pan) in enumerate(zip(progs_60, pans_60)):
        lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
        nts_60 = []
        t_cur = 0.25 + 0.15 * ti
        while t_cur < dur_60 - 1.2:
            pm = int(rng_60.integers(lo, hi + 1))
            d_n = float(rng_60.uniform(0.35, 0.85))
            nts_60.append({"pitch_midi": pm, "onset_s": round(t_cur, 4), "offset_s": round(t_cur + d_n, 4), "vel": int(rng_60.integers(64, 118))})
            t_cur += float(rng_60.uniform(0.55, 1.15))
        ws = tm_bank.render_track_phrase(p, nts_60, dur_s=dur_60, pan=pan)
        rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
        if rms_s > 1e-6:
            ws = (ws * (0.095 / rms_s)).astype(np.float32)
        w_60 += ws.astype(np.float64)
    w_60_f32 = w_60.astype(np.float32)

    # Warmup small clip so CUDA kernels are compiled
    _ = bridge.analyze_waveform_hybrid(w_1n, chunk_s=12.0)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _sync()
    t0 = time.perf_counter()
    b4_60 = bridge.transcribe_b4(w_60_f32, sr=SR_DEFAULT, chunk_s=12.0)
    _sync()
    t_b4_60 = time.perf_counter() - t0
    vram_b4_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    _sync()
    t1 = time.perf_counter()
    hyb_60 = bridge.analyze_waveform_hybrid(w_60_f32, sr=SR_DEFAULT, chunk_s=12.0)
    _sync()
    t_hyb_60 = time.perf_counter() - t1
    vram_hyb_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    # Drop large bundle reference right away
    hyb_60_n_trks = len(hyb_60["track_ids"])
    hyb_60_nf = int(hyb_60["nonfinite_count"])
    hyb_60_status = hyb_60["status"]
    del hyb_60
    if device.type == "cuda":
        torch.cuda.empty_cache()

    profile_60s = {
        "dur_s": dur_60,
        "short_clip_exact_parity_s": 12.0,
        "long_chunk_s": 6.0,
        "b4_only_wall_s": round(t_b4_60, 3),
        "b4_only_peak_vram_gb": round(vram_b4_gb, 4),
        "b4_n_events": int(len(b4_60["events"])),
        "b4_k_hat": int(len(b4_60["track_ids"])),
        "hybrid_seq_wall_s": round(t_hyb_60, 3),
        "hybrid_wall_ratio_vs_b4": round(t_hyb_60 / max(t_b4_60, 1e-6), 3),
        "hybrid_seq_peak_vram_gb": round(vram_hyb_gb, 4),
        "hybrid_status": hyb_60_status,
        "hybrid_n_tracks": int(hyb_60_n_trks),
        "hybrid_nonfinite": int(hyb_60_nf),
    }

    return {
        "poly_retrieval_timgm6mb": ret_tm,
        "poly_retrieval_offline_val_vst3": ret_vst,
        "poly_retrieval_offline_val_vst3_midi21_108": ret_vst21,
        "urmp_38_44_wet_anchor": urmp_wet,
        "k2_fx_disentanglement": k2_res,
        "k2_tail_pooling_diagnostics": {
            "v8_med_off_abs_ms": round(float(np.median(v8_k2_offs)), 2) if v8_k2_offs else None,
            "b4_med_off_abs_ms": round(float(np.median(b4_k2_offs)), 2) if b4_k2_offs else None,
            "b4_off_abs_vs_rt60_err_corr": round(off_rt_corr, 4),
            "b4_off_abs_vs_bus_cos_corr": round(off_bcos_corr, 4),
            "b4_raw_minus_capped_ins_axis": round(k2_res["pred_b4"]["ins_axis"] - k2_res["pred_b4_tail_capped"]["ins_axis"], 4),
            "b4_raw_minus_capped_bus_axis": round(k2_res["pred_b4"]["bus_axis"] - k2_res["pred_b4_tail_capped"]["bus_axis"], 4),
            "b4_raw_minus_capped_rt60_r": round(k2_res["pred_b4"]["rt60_pearson_r"] - k2_res["pred_b4_tail_capped"]["rt60_pearson_r"], 4),
        },
        "velocity_parity_matched_notes": vel_compat,
        "edge_cases": edge_cases,
        "profile_60s": profile_60s,
    }


# =============================================================================
# BLOCK 2 (`D-S34A-P2`): ZERO-TRAINING READ-ONLY `e_sym` CLUSTERING FORENSICS + THRESHOLD SWEEP
# =============================================================================
def _pool_model_embs_on_notes(
    emb_t: np.ndarray,
    p_fr: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    midi_lo: int,
    n_keys: int,
    tau_frames: float = 35.0,
) -> np.ndarray:
    T = int(emb_t.shape[0])
    embs = []
    for e in notes:
        ki = max(0, min(n_keys - 1, int(e["pitch_midi"]) - int(midi_lo)))
        f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
        w_fr = np.maximum(p_fr[f0:f1, ki], 0.05)
        dt = np.arange(f1 - f0, dtype=np.float32)
        w_e = (w_fr * np.exp(-dt / float(tau_frames))).astype(np.float32)[:, None]
        v = np.sum(emb_t[f0:f1, ki, :] * w_e, axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        embs.append(v)
    return np.stack(embs, axis=0) if embs else np.zeros((0, emb_t.shape[-1]), dtype=np.float32)


def _cohesion_stats(emb_mat: np.ndarray, track_ids: Sequence[int]) -> Dict[str, Optional[float]]:
    """Compute within-track & between-track cosine cohesion separately for `e_sym (:16)`, `e_anti (16:)`, and full `track_emb`."""
    if len(track_ids) < 2:
        return {"sym_within": None, "sym_between": None, "sym_margin": None, "full_within": None, "full_between": None, "full_margin": None}
    sym = emb_mat[:, :16]
    sym = sym / np.maximum(np.linalg.norm(sym, axis=-1, keepdims=True), 1e-8)
    full = emb_mat / np.maximum(np.linalg.norm(emb_mat, axis=-1, keepdims=True), 1e-8)
    S_sym = np.matmul(sym, sym.T)
    S_full = np.matmul(full, full.T)
    sw, sb, fw, fb = [], [], [], []
    N = len(track_ids)
    for i in range(N):
        for j in range(i + 1, N):
            if track_ids[i] == track_ids[j]:
                sw.append(float(S_sym[i, j])); fw.append(float(S_full[i, j]))
            else:
                sb.append(float(S_sym[i, j])); fb.append(float(S_full[i, j]))
    sw_m = float(np.mean(sw)) if sw else None
    sb_m = float(np.mean(sb)) if sb else None
    fw_m = float(np.mean(fw)) if fw else None
    fb_m = float(np.mean(fb)) if fb else None
    return {
        "sym_within": sw_m,
        "sym_between": sb_m,
        "sym_margin": (sw_m - sb_m) if (sw_m is not None and sb_m is not None) else None,
        "full_within": fw_m,
        "full_between": fb_m,
        "full_margin": (fw_m - fb_m) if (fw_m is not None and fb_m is not None) else None,
    }


def _extract_b4_raw_maps(b4_model: Any, wav_stereo: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    w = np.asarray(wav_stereo, dtype=np.float64)
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    w_norm = (w / max(rms, 1e-10)).astype(np.float32)
    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
        xs, xa, _ = b4_model.frontend.extract(wt)
        out = b4_model.forward_features(xs, xa)
        return out["track_emb"][0].cpu().numpy(), torch.sigmoid(out["frame_logit"][0]).cpu().numpy()


def _run_block2_esym_forensics(
    bridge: bridge_mod.HybridB4Step3Bridge,
    tm_bank: s3d.SF2Step3BankAdj,
    val_bank: s3d.AnonVST3CacheBankAdj,
    device: torch.device,
) -> Dict[str, Any]:
    print("[STAGE3.4A-B2] Building non-blind Offline-Val 2x3 pan x fx matrix (36 mixes) + K=1 controls...", flush=True)
    rng = np.random.default_rng(42424)
    dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
    sf2_progs_rr = _stratified_round_robin(tm_bank.progs, lambda p: comp_v10._gm_family_name(p))

    # Build 36 balanced non-blind mixes: 6 per cell of {tight, wide} x {dry, wet_bus, wet_insert_bus}, K in {2, 3, 4}
    pan_regimes = ("tight", "wide")
    fx_regimes = ("dry", "wet_bus", "wet_insert_bus")
    mixes_2x3: List[Dict[str, Any]] = []
    idx_m = 0
    for pan_r in pan_regimes:
        for fx_r in fx_regimes:
            for rep in range(6):
                K = (2, 3, 4, 2, 3, 4)[rep]
                dur_m = 4.4
                pans = np.linspace(-0.18, 0.18, K) if pan_r == "tight" else np.linspace(-0.78, 0.78, K)
                rng.shuffle(pans)
                buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
                gt_flat: List[Dict[str, Any]] = []
                # Alternate VST3-heavy and mixed VST3+SF2 sources (strictly Offline-Val!)
                chosen_v = [dry_vids[int(x)] for x in rng.choice(len(dry_vids), size=min(K, len(dry_vids)), replace=False)]
                chosen_s = [sf2_progs_rr[int(x)] for x in rng.choice(min(40, len(sf2_progs_rr)), size=K, replace=False)]
                for ti in range(K):
                    use_vst = (ti % 2 == 0) or (rep % 2 == 0)
                    if use_vst:
                        aid = chosen_v[ti]
                        sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
                        # Pre-filter candidate pool to sounding MIDI 21..108 BEFORE sampling 6 notes (`[M-S34A-N4]`)!
                        ok_p = [
                            int(rp) for rp in sus_p
                            if 21 <= int(val_bank.to_sounding_notes(aid, [{"pitch_midi": int(rp), "onset_s": 0.0, "offset_s": 0.5, "vel": 96}])[0]["pitch_midi"]) <= 108
                        ]
                        if not ok_p:
                            ok_p = list(sus_p)
                        nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok_p, rng, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                        ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
                    else:
                        p = chosen_s[ti]
                        lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
                        nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng, dur_s=dur_m, n_notes=6, vel_mode="realistic")
                        ws = tm_bank.render_track_phrase(p, nt, dur_s=dur_m, pan=float(pans[ti]))
                    rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                    if rms_s > 1e-6:
                        ws = (ws * (0.10 / rms_s)).astype(np.float32)
                    if fx_r == "wet_insert_bus":
                        ic = INSERT_FX_CLASSES[(idx_m + ti) % (len(INSERT_FX_CLASSES) - 1) + 1]
                        ws, _ = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
                    buf += ws.astype(np.float64)
                    for n in nt:
                        gt_flat.append({"pitch_midi": int(n["pitch_midi"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"]), "track_id": ti + 1})
                wmix = buf.astype(np.float32)
                if fx_r in ("wet_bus", "wet_insert_bus"):
                    bc = BUS_FX_CLASSES[(idx_m % 3) + 1]
                    wmix, _ = s3d.apply_bus_fx_adj(wmix, bc, rng, sr=SR_DEFAULT, split="eval")
                gt_flat.sort(key=lambda e: (e["onset_s"], e["pitch_midi"]))
                mixes_2x3.append({
                    "mix_id": f"s34a_m{idx_m+1:02d}_{pan_r}_{fx_r}_k{K}",
                    "pan_regime": pan_r,
                    "fx_regime": fx_r,
                    "k_gt": K,
                    "dur_s": dur_m,
                    "wav": wmix,
                    "gt": gt_flat,
                })
                idx_m += 1

    # Single-stream K=1 oversplitting controls: low_3rd_dyads (8) + M904b null (4) + M305 LinkedStack (4) + M906 RolledChord (4)
    k1_controls: List[Dict[str, Any]] = []
    # 8 genuine chromatic low_3rd_dyads on TimGM6mb bass & low-keys programs (`[M-S34A-B3 / Mu-S34A-B2]` — zero uncached pitch snapping!)
    low_chrom_progs = [p for p in tm_bank.progs if 32 <= int(p) <= 39] + [p for p in tm_bank.progs if 0 <= int(p) <= 7]
    if len(low_chrom_progs) < 8:
        low_chrom_progs = tm_bank.progs[:8]
    for i in range(8):
        dur_c = 4.0
        p = low_chrom_progs[i % len(low_chrom_progs)]
        p0 = 33 + (i % 6) * 2  # A1..G2 genuine low-register minor/major 3rd dyads
        p1 = p0 + (3 if i % 2 == 0 else 4)
        nt = []
        for k in range(3):
            on_s = 0.25 + k * 1.15; off_s = on_s + 0.80
            nt.append({"pitch_midi": p0, "onset_s": on_s, "offset_s": off_s, "vel": 96})
            nt.append({"pitch_midi": p1, "onset_s": on_s, "offset_s": off_s, "vel": 92})
        w = tm_bank.render_track_phrase(p, nt, dur_s=dur_c, pan=0.0)
        gt = [{"pitch_midi": int(n["pitch_midi"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"]), "track_id": 1} for n in nt]
        k1_controls.append({"clip_id": f"low_3rd_dyad_{i+1:02d}", "group": "low_3rd_dyads", "wav": w, "gt": gt, "dur_s": dur_c})

    # 4 non-blind M904b null (4 vs 4 Hz co-panned, K=1)
    def _synth_m904b(notes: Sequence[Tuple[int, float, float]], rate_hz: float, phase0: float, dur_s: float = 6.0) -> np.ndarray:
        n_tot = int(round(dur_s * SR_DEFAULT))
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        for pm, on_s, off_s in notes:
            f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
            n_h = int(round((off_s - on_s) * SR_DEFAULT))
            t = np.arange(n_h, dtype=np.float64) / float(SR_DEFAULT)
            inst_f = f0 * (1.0 + 0.008 * np.sin(2.0 * math.pi * rate_hz * t + phase0))
            ph = 2.0 * math.pi * np.cumsum(inst_f) / float(SR_DEFAULT)
            wv = 0.85 * np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.25 * np.sin(3.0 * ph) + 0.14 * np.sin(4.0 * ph)
            am = 0.72 + 0.28 * np.sin(2.0 * math.pi * rate_hz * t + phase0)
            env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, np.maximum(0.0, (off_s - on_s) - t) / 0.025)
            sig = 0.16 * wv * am * env
            i0 = int(round(on_s * SR_DEFAULT)); i1 = min(n_tot, i0 + n_h)
            if i1 > i0:
                buf[i0:i1, 0] += sig[: i1 - i0]; buf[i0:i1, 1] += sig[: i1 - i0]
        return buf.astype(np.float32)

    t1_n = [(60, 0.25, 1.45), (64, 1.75, 2.95), (67, 3.25, 4.45), (62, 4.75, 5.75)]
    t2_n = [(62, 0.25, 1.45), (67, 1.75, 2.95), (64, 3.25, 4.45), (60, 4.75, 5.75)]
    for ci in range(4):
        w = _synth_m904b(t1_n, 4.0, 0.1 * ci) + _synth_m904b(t2_n, 4.0, 0.1 * ci + 0.05)
        gt = [{"pitch_midi": p, "onset_s": o, "offset_s": f, "track_id": 1} for p, o, f in t1_n + t2_n]
        k1_controls.append({"clip_id": f"m904b_null_{ci+1:02d}", "group": "m904b_null", "wav": w, "gt": gt, "dur_s": 6.0})

    # 4 M305 LinkedStack + 4 M906 RolledChord using `tm_bank` (zero extra SF2 load!)
    k_progs = [p for p in tm_bank.progs if 0 <= int(p) <= 7] or tm_bank.progs[:4]
    s_progs = [p for p in tm_bank.progs if 48 <= int(p) <= 55] or tm_bank.progs[4:8]
    for ci in range(4):
        pan = float([-0.40, 0.0, 0.40, -0.20][ci])
        p1, p2 = k_progs[ci % len(k_progs)], s_progs[ci % len(s_progs)]
        nts_l = [{"pitch_midi": 52 + (k * 3) % 12, "onset_s": 0.25 + k * 0.90, "offset_s": 0.78 + k * 0.90, "vel": 96} for k in range(6)]
        s1 = tm_bank.render_track_phrase(p1, nts_l, dur_s=6.0, pan=pan)
        s2 = tm_bank.render_track_phrase(p2, nts_l, dur_s=6.0, pan=pan)
        r1 = math.sqrt(float(np.mean(s1.astype(np.float64) ** 2)) + 1e-12)
        r2 = math.sqrt(float(np.mean(s2.astype(np.float64) ** 2)) + 1e-12)
        w_l = (s1 * (0.11 / r1) + s2 * (0.08 / r2)).astype(np.float32)
        gt_l = [{"pitch_midi": n["pitch_midi"], "onset_s": n["onset_s"], "offset_s": n["offset_s"], "track_id": 1} for n in nts_l]
        k1_controls.append({"clip_id": f"m305_linked_{ci+1:02d}", "group": "m305_linked", "wav": w_l, "gt": gt_l, "dur_s": 6.0})

        nts_r = []
        stag = 0.030 + 0.012 * ci
        for blk in range(4):
            base = 48 + (ci * 2 + blk * 5) % 12
            t0 = 0.30 + blk * 1.35
            for k_i, iv in enumerate((0, 4, 7, 11, 14)):
                nts_r.append({"pitch_midi": base + iv, "onset_s": t0 + k_i * stag, "offset_s": t0 + 0.95, "vel": 94})
        w_r = tm_bank.render_track_phrase(p1, nts_r, dur_s=6.0, pan=pan)
        gt_r = [{"pitch_midi": n["pitch_midi"], "onset_s": n["onset_s"], "offset_s": n["offset_s"], "track_id": 1} for n in nts_r]
        k1_controls.append({"clip_id": f"m906_rolled_{ci+1:02d}", "group": "m906_rolled", "wav": w_r, "gt": gt_r, "dur_s": 6.0})

    # --- Evaluate all 36 `2 x 3` mixes & cache v8 embeddings for threshold sweep ---
    print("[STAGE3.4A-B2] Extracting B4 vs core_h1_v8b_adj e_sym cohesion & clustering across 36 mixes + 20 K=1 controls...", flush=True)
    mix_records: List[Dict[str, Any]] = []
    v8_sweep_cache: List[Dict[str, Any]] = []

    with torch.no_grad():
        for mx in mixes_2x3:
            w = mx["wav"]; gt = mx["gt"]; dur_s = mx["dur_s"]
            b_v8 = bridge.extract_step3_bundle(w)
            ev_v8 = _decode_v8_from_bundle(b_v8, dur_s)
            ev_b4 = bridge.transcribe_b4(w, sr=SR_DEFAULT)["events"]

            sc_b4 = _score_trans_mix(gt, ev_b4, dur_s)
            sc_v8 = _score_trans_mix(gt, ev_v8, dur_s)

            # Direct oracle-GT-span representation geometry (`e_sym` cohesion!)
            b4_emb_t, b4_pfr = _extract_b4_raw_maps(bridge.b4_model, w, device)
            v8_emb_t = b_v8["track_emb"].cpu().numpy()
            v8_pfr = torch.sigmoid(b_v8["frame_logit"]).cpu().numpy()

            gt_tids = [int(g["track_id"]) for g in gt]
            b4_gt_mat = _pool_model_embs_on_notes(b4_emb_t, b4_pfr, gt, MIDI_LO_B4, N_KEYS_B4, tau_frames=35.0)
            v8_gt_mat = _pool_model_embs_on_notes(v8_emb_t, v8_pfr, gt, MIDI_LO_V8, N_KEYS_V8, tau_frames=35.0)
            b4_coh = _cohesion_stats(b4_gt_mat, gt_tids)
            v8_coh = _cohesion_stats(v8_gt_mat, gt_tids)

            mix_records.append({
                "mix_id": mx["mix_id"],
                "pan_regime": mx["pan_regime"],
                "fx_regime": mx["fx_regime"],
                "k_gt": mx["k_gt"],
                "b4": sc_b4,
                "v8": sc_v8,
                "b4_cohesion": b4_coh,
                "v8_cohesion": v8_coh,
            })

            # Cache v8 detected events & pooled embeddings for exact threshold sweep
            v8_ev_mat = _pool_model_embs_on_notes(v8_emb_t, v8_pfr, ev_v8, MIDI_LO_V8, N_KEYS_V8, tau_frames=35.0)
            v8_sweep_cache.append({
                "mix_id": mx["mix_id"],
                "pan_regime": mx["pan_regime"],
                "fx_regime": mx["fx_regime"],
                "gt": gt,
                "dur_s": dur_s,
                "ev_base": ev_v8,
                "emb_mat": v8_ev_mat,
            })

        k1_records: List[Dict[str, Any]] = []
        k1_sweep_cache: List[Dict[str, Any]] = []
        for kc in k1_controls:
            w = kc["wav"]; gt = kc["gt"]; dur_s = kc["dur_s"]
            b_v8 = bridge.extract_step3_bundle(w)
            ev_v8 = _decode_v8_from_bundle(b_v8, dur_s)
            ev_b4 = bridge.transcribe_b4(w, sr=SR_DEFAULT)["events"]
            sc_b4 = _score_trans_mix(gt, ev_b4, dur_s)
            sc_v8 = _score_trans_mix(gt, ev_v8, dur_s)
            b4_emb_t, b4_pfr = _extract_b4_raw_maps(bridge.b4_model, w, device)
            v8_emb_t = b_v8["track_emb"].cpu().numpy()
            v8_pfr = torch.sigmoid(b_v8["frame_logit"]).cpu().numpy()
            b4_coh = _cohesion_stats(_pool_model_embs_on_notes(b4_emb_t, b4_pfr, gt, MIDI_LO_B4, N_KEYS_B4), [1] * len(gt))
            v8_coh = _cohesion_stats(_pool_model_embs_on_notes(v8_emb_t, v8_pfr, gt, MIDI_LO_V8, N_KEYS_V8), [1] * len(gt))
            k1_records.append({
                "clip_id": kc["clip_id"], "group": kc["group"],
                "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
                "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
                "b4_sym_within": round(b4_coh["sym_within"], 4) if b4_coh["sym_within"] is not None else None,
                "v8_sym_within": round(v8_coh["sym_within"], 4) if v8_coh["sym_within"] is not None else None,
            })
            v8_ev_mat = _pool_model_embs_on_notes(v8_emb_t, v8_pfr, ev_v8, MIDI_LO_V8, N_KEYS_V8)
            k1_sweep_cache.append({"group": kc["group"], "ev_base": ev_v8, "emb_mat": v8_ev_mat})

    def _agg_slice(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        b4_ari = [r["b4"]["ari"] for r in recs if r["b4"]["ari"] is not None]
        v8_ari = [r["v8"]["ari"] for r in recs if r["v8"]["ari"] is not None]
        b4_sw = [r["b4_cohesion"]["sym_within"] for r in recs if r["b4_cohesion"]["sym_within"] is not None]
        v8_sw = [r["v8_cohesion"]["sym_within"] for r in recs if r["v8_cohesion"]["sym_within"] is not None]
        b4_sm = [r["b4_cohesion"]["sym_margin"] for r in recs if r["b4_cohesion"]["sym_margin"] is not None]
        v8_sm = [r["v8_cohesion"]["sym_margin"] for r in recs if r["v8_cohesion"]["sym_margin"] is not None]
        b4_fm = [r["b4_cohesion"]["full_margin"] for r in recs if r["b4_cohesion"]["full_margin"] is not None]
        v8_fm = [r["v8_cohesion"]["full_margin"] for r in recs if r["v8_cohesion"]["full_margin"] is not None]
        b4_kex = [r["b4"]["k_hat"] - r["k_gt"] for r in recs]
        v8_kex = [r["v8"]["k_hat"] - r["k_gt"] for r in recs]
        return {
            "n": len(recs),
            "b4_m50": round(float(np.mean([r["b4"]["m50"] for r in recs])), 4),
            "v8_m50": round(float(np.mean([r["v8"]["m50"] for r in recs])), 4),
            "b4_track_f1": round(float(np.mean([r["b4"]["track_f1"] for r in recs])), 4),
            "v8_track_f1": round(float(np.mean([r["v8"]["track_f1"] for r in recs])), 4),
            "b4_ari": round(float(np.mean(b4_ari)), 4) if b4_ari else None,
            "v8_ari": round(float(np.mean(v8_ari)), 4) if v8_ari else None,
            "delta_ari_v8_minus_b4": round(float(np.mean(v8_ari) - np.mean(b4_ari)), 4) if (b4_ari and v8_ari) else None,
            "b4_exact_k": f"{sum(r['b4']['exact_k'] for r in recs)}/{len(recs)}",
            "v8_exact_k": f"{sum(r['v8']['exact_k'] for r in recs)}/{len(recs)}",
            "b4_mean_k_hat": round(float(np.mean([r["b4"]["k_hat"] for r in recs])), 3),
            "v8_mean_k_hat": round(float(np.mean([r["v8"]["k_hat"] for r in recs])), 3),
            "v8_minus_b4_mean_k_hat": round(float(np.mean([r["v8"]["k_hat"] - r["b4"]["k_hat"] for r in recs])), 3),
            "b4_mean_k_excess": round(float(np.mean(b4_kex)), 3),
            "v8_mean_k_excess": round(float(np.mean(v8_kex)), 3),
            "b4_id_switches": int(sum(r["b4"]["id_switches"] for r in recs)),
            "v8_id_switches": int(sum(r["v8"]["id_switches"] for r in recs)),
            "b4_esym_within_cos": round(float(np.mean(b4_sw)), 4) if b4_sw else None,
            "v8_esym_within_cos": round(float(np.mean(v8_sw)), 4) if v8_sw else None,
            "delta_esym_within_cos": round(float(np.mean(v8_sw) - np.mean(b4_sw)), 4) if (b4_sw and v8_sw) else None,
            "b4_esym_margin": round(float(np.mean(b4_sm)), 4) if b4_sm else None,
            "v8_esym_margin": round(float(np.mean(v8_sm)), 4) if v8_sm else None,
            "delta_esym_margin": round(float(np.mean(v8_sm) - np.mean(b4_sm)), 4) if (b4_sm and v8_sm) else None,
            "b4_full_emb_margin": round(float(np.mean(b4_fm)), 4) if b4_fm else None,
            "v8_full_emb_margin": round(float(np.mean(v8_fm)), 4) if v8_fm else None,
        }

    overall_2x3 = _agg_slice(mix_records)
    by_pan = {p: _agg_slice([r for r in mix_records if r["pan_regime"] == p]) for p in pan_regimes}
    by_fx = {f: _agg_slice([r for r in mix_records if r["fx_regime"] == f]) for f in fx_regimes}
    by_cell = {
        f"{p}__{f}": _agg_slice([r for r in mix_records if r["pan_regime"] == p and r["fx_regime"] == f])
        for p in pan_regimes for f in fx_regimes
    }
    tight_or_ins = _agg_slice([r for r in mix_records if r["pan_regime"] == "tight" or r["fx_regime"] == "wet_insert_bus"])

    k1_by_group: Dict[str, Any] = {}
    for g in ("low_3rd_dyads", "m904b_null", "m305_linked", "m906_rolled"):
        sub = [r for r in k1_records if r["group"] == g]
        k1_by_group[g] = {
            "n": len(sub),
            "b4_exact_k1": f"{sum(1 for r in sub if r['b4_k_hat'] == 1)}/{len(sub)}",
            "v8_exact_k1": f"{sum(1 for r in sub if r['v8_k_hat'] == 1)}/{len(sub)}",
            "b4_k_counts": {
                "n_k0": int(sum(1 for r in sub if r["b4_k_hat"] == 0)),
                "n_k1": int(sum(1 for r in sub if r["b4_k_hat"] == 1)),
                "n_kge2": int(sum(1 for r in sub if r["b4_k_hat"] >= 2)),
            },
            "v8_k_counts": {
                "n_k0": int(sum(1 for r in sub if r["v8_k_hat"] == 0)),
                "n_k1": int(sum(1 for r in sub if r["v8_k_hat"] == 1)),
                "n_kge2": int(sum(1 for r in sub if r["v8_k_hat"] >= 2)),
            },
            "b4_mean_k_hat": round(float(np.mean([r["b4_k_hat"] for r in sub])), 3),
            "v8_mean_k_hat": round(float(np.mean([r["v8_k_hat"] for r in sub])), 3),
            "b4_idsw": int(sum(r["b4_idsw"] for r in sub)),
            "v8_idsw": int(sum(r["v8_idsw"] for r in sub)),
            "b4_esym_within_cos": round(float(np.mean([r["b4_sym_within"] for r in sub if r["b4_sym_within"] is not None])), 4),
            "v8_esym_within_cos": round(float(np.mean([r["v8_sym_within"] for r in sub if r["v8_sym_within"] is not None])), 4),
        }

    # --- 2c. Scalar Clustering-Threshold Sweep Control on `core_h1_v8b_adj` (`D-S34A-P2`) ---
    print("[STAGE3.4A-B2] Running scalar clustering-threshold sweep on frozen core_h1_v8b_adj embeddings...", flush=True)
    default_dt = float(DECODE_PARAMS_V6["dist_thr"])       # 0.45
    default_mc = float(DECODE_PARAMS_V6["merge_cos_thr"])  # 0.72
    dist_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 0.95, 1.05]
    sweep_rows: List[Dict[str, Any]] = []
    b4_all_ari = float(overall_2x3["b4_ari"] or 0.0)
    v8_def_ari = float(overall_2x3["v8_ari"] or 0.0)
    ari_gap = b4_all_ari - v8_def_ari

    for dt in dist_grid:
        aris_s, tf1s_s, k_hats_s, exk_s, idsw_s = [], [], [], 0, 0
        for item in v8_sweep_cache:
            ev0 = item["ev_base"]
            if not ev0:
                continue
            on_a = np.asarray([float(e["onset_s"]) for e in ev0], dtype=np.float64)
            off_a = np.asarray([float(e["offset_s"]) for e in ev0], dtype=np.float64)
            tids = cluster_embeddings_v31(item["emb_mat"], on_a, off_a, max_k=6, dist_thr=float(dt), use_merge=True, merge_cos_thr=default_mc)
            ev_new = [dict(e, track_id=int(t)) for e, t in zip(ev0, tids)]
            sc = _score_trans_mix(item["gt"], ev_new, item["dur_s"])
            if sc["ari"] is not None:
                aris_s.append(sc["ari"])
            tf1s_s.append(sc["track_f1"])
            k_hats_s.append(sc["k_hat"])
            exk_s += sc["exact_k"]
            idsw_s += sc["id_switches"]
        k1_ok = 0
        for item in k1_sweep_cache:
            ev0 = item["ev_base"]
            if not ev0:
                continue
            on_a = np.asarray([float(e["onset_s"]) for e in ev0], dtype=np.float64)
            off_a = np.asarray([float(e["offset_s"]) for e in ev0], dtype=np.float64)
            tids = cluster_embeddings_v31(item["emb_mat"], on_a, off_a, max_k=6, dist_thr=float(dt), use_merge=True, merge_cos_thr=default_mc)
            if len(set(int(t) for t in tids)) == 1:
                k1_ok += 1
        mean_ari = float(np.mean(aris_s)) if aris_s else 0.0
        recov = round((mean_ari - v8_def_ari) / ari_gap, 4) if ari_gap > 1e-6 else None
        sweep_rows.append({
            "dist_thr": float(dt),
            "merge_cos_thr": default_mc,
            "v8_ari": round(mean_ari, 4),
            "delta_ari_vs_default": round(mean_ari - v8_def_ari, 4),
            "v8_track_f1": round(float(np.mean(tf1s_s)), 4),
            "v8_exact_k": f"{exk_s}/{len(v8_sweep_cache)}",
            "v8_mean_k_hat": round(float(np.mean(k_hats_s)), 3),
            "v8_id_switches": int(idsw_s),
            "k1_controls_exact_k1": f"{k1_ok}/{len(k1_sweep_cache)}",
            "ari_gap_recovered_frac": recov,
        })

    # Also check paired 2D `(dist_thr, merge_cos_thr)` ceiling so we don't miss a merge-threshold fix
    best_2d: Dict[str, Any] = {
        "dist_thr": default_dt, "merge_cos_thr": default_mc,
        "v8_ari": round(v8_def_ari, 4), "delta_ari_vs_default": 0.0,
        "ari_gap_recovered_frac": (0.0 if ari_gap > 1e-6 else None),
    }
    for dt in (0.45, 0.55, 0.65, 0.75, 0.85):
        for mc in (0.55, 0.62, 0.72, 0.80):
            aris_s = []
            for item in v8_sweep_cache:
                ev0 = item["ev_base"]
                if not ev0:
                    continue
                on_a = np.asarray([float(e["onset_s"]) for e in ev0], dtype=np.float64)
                off_a = np.asarray([float(e["offset_s"]) for e in ev0], dtype=np.float64)
                tids = cluster_embeddings_v31(item["emb_mat"], on_a, off_a, max_k=6, dist_thr=float(dt), use_merge=True, merge_cos_thr=float(mc))
                ev_new = [dict(e, track_id=int(t)) for e, t in zip(ev0, tids)]
                sc = _score_trans_mix(item["gt"], ev_new, item["dur_s"])
                if sc["ari"] is not None:
                    aris_s.append(sc["ari"])
            m_ari = float(np.mean(aris_s)) if aris_s else 0.0
            if m_ari > best_2d["v8_ari"]:
                best_2d = {
                    "dist_thr": float(dt),
                    "merge_cos_thr": float(mc),
                    "v8_ari": round(m_ari, 4),
                    "delta_ari_vs_default": round(m_ari - v8_def_ari, 4),
                    "ari_gap_recovered_frac": (round((m_ari - v8_def_ari) / ari_gap, 4) if ari_gap > 1e-6 else None),
                }

    # --- 2d. `12.0 s` Multi-Bar (`~20-30` Notes/Track) `pan x fx` Follow-Up (`16` Mixes) ---
    print("[STAGE3.4A-B2] Running 12.0 s multi-bar Offline-Val clustering check (16 mixes)...", flush=True)
    rng_12 = np.random.default_rng(77123)
    multibar_12s: Dict[str, Any] = {}
    with torch.no_grad():
        for pan_r in ("tight", "wide"):
            for fx_r in ("dry", "wet_insert_bus"):
                m12_recs: List[Dict[str, Any]] = []
                for rep in range(4):
                    K = 2 if rep < 2 else 3
                    dur_m = 12.0
                    pans = np.linspace(-0.15, 0.15, K) if pan_r == "tight" else np.linspace(-0.75, 0.75, K)
                    buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
                    gt_flat: List[Dict[str, Any]] = []
                    picks = [dry_vids[int(x)] for x in rng_12.choice(len(dry_vids), size=K, replace=False)]
                    for ti in range(K):
                        aid = picks[ti]
                        sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
                        ok_p = [p for p in sus_p if 24 <= p <= 96] or sus_p
                        nts = []
                        tc = 0.20 + 0.15 * ti
                        while tc < dur_m - 0.8:
                            pm = int(ok_p[int(rng_12.integers(0, len(ok_p)))])
                            d = float(rng_12.uniform(0.25, 0.65))
                            nts.append({"pitch_midi": pm, "onset_s": round(tc, 4), "offset_s": round(tc + d, 4), "vel": int(rng_12.choice([56, 80, 104, 124]))})
                            tc += float(rng_12.uniform(0.35, 0.55))
                        nts = val_bank.to_sounding_notes(aid, nts)
                        nts = [n for n in nts if 21 <= int(n["pitch_midi"]) <= 108]
                        ws = val_bank.render_track_phrase(aid, nts, dur_s=dur_m, pan=float(pans[ti]))
                        rm = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                        ws = (ws * (0.10 / max(rm, 1e-6))).astype(np.float32)
                        if fx_r == "wet_insert_bus":
                            ic = INSERT_FX_CLASSES[(rep + ti) % 4 + 1]
                            ws, _ = s3d.apply_insert_fx_adj(ws, ic, rng_12, sr=SR_DEFAULT, split="eval")
                        buf += ws.astype(np.float64)
                        for n in nts:
                            gt_flat.append({"pitch_midi": int(n["pitch_midi"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"]), "track_id": ti + 1})
                    wmix = buf.astype(np.float32)
                    if fx_r == "wet_insert_bus":
                        wmix, _ = s3d.apply_bus_fx_adj(wmix, "bus_reverb_comp", rng_12, sr=SR_DEFAULT, split="eval")
                    bv = bridge.extract_step3_bundle(wmix)
                    ev8 = _decode_v8_from_bundle(bv, dur_m)
                    eb4 = bridge.transcribe_b4(wmix, sr=SR_DEFAULT)["events"]
                    s4 = _score_trans_mix(gt_flat, eb4, dur_m)
                    s8 = _score_trans_mix(gt_flat, ev8, dur_m)
                    e4, f4 = _extract_b4_raw_maps(bridge.b4_model, wmix, device)
                    e8, f8 = bv["track_emb"].cpu().numpy(), torch.sigmoid(bv["frame_logit"]).cpu().numpy()
                    gt_tids = [int(g["track_id"]) for g in gt_flat]
                    c4 = _cohesion_stats(_pool_model_embs_on_notes(e4, f4, gt_flat, MIDI_LO_B4, N_KEYS_B4), gt_tids)
                    c8 = _cohesion_stats(_pool_model_embs_on_notes(e8, f8, gt_flat, MIDI_LO_V8, N_KEYS_V8), gt_tids)
                    m12_recs.append({"k_gt": K, "b4": s4, "v8": s8, "b4_cohesion": c4, "v8_cohesion": c8})
                multibar_12s[f"{pan_r}__{fx_r}"] = _agg_slice(m12_recs)

    best_1d = max(sweep_rows, key=lambda r: r["v8_ari"])
    return {
        "matrix_2x3_overall": overall_2x3,
        "matrix_2x3_tight_or_insert": tight_or_ins,
        "matrix_2x3_by_pan": by_pan,
        "matrix_2x3_by_fx": by_fx,
        "matrix_2x3_by_cell": by_cell,
        "matrix_12s_multibar_by_cell": multibar_12s,
        "k1_single_stream_controls_by_group": k1_by_group,
        "threshold_sweep_1d_dist_thr": sweep_rows,
        "threshold_sweep_1d_best": best_1d,
        "threshold_sweep_2d_best": best_2d,
        "b4_vs_v8_ari_gap": round(ari_gap, 4),
        "scalar_sweep_recovers_ge_95pct_gap": bool(
            best_1d["ari_gap_recovered_frac"] is not None and best_1d["ari_gap_recovered_frac"] >= 0.95
        ),
    }


# =============================================================================
# BLOCK 3 (`D-S34A-P3`): DRY-CATALOG HARMONIC-DELTA DRIVE GUARD + TRI-SIGNAL VELOCITY ABSTENTION
# =============================================================================
def _run_block3_drive_guard_and_abstention(
    bridge: bridge_mod.HybridB4Step3Bridge,
    tm_bank: s3d.SF2Step3BankAdj,
    val_bank: s3d.AnonVST3CacheBankAdj,
    device: torch.device,
) -> Dict[str, Any]:
    print("[STAGE3.4A-B3] Building dry-catalog reference bank (100 TimGM6mb + 69 Offline-Val VST3)...", flush=True)
    # Build dry catalog embeddings + dry insert-FX baselines + acoustic tilt baselines ONCE
    rng_cat = np.random.default_rng(43101)
    dry_cat: Dict[str, Dict[str, Any]] = {}
    sf2_uids, sf2_timbres = [], []
    vst_uids, vst_timbres = [], []

    with torch.no_grad():
        for p in tm_bank.progs:
            m = tm_bank.meta[p]
            uid = m["patch_uid"]
            lo, hi = _idiomatic_sf2_range(p, m)
            nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_cat, dur_s=3.4, n_notes=6, vel_mode="realistic")
            w = tm_bank.render_track_phrase(p, nt, dur_s=3.4, pan=0.0, gain_db=0.0)
            b = bridge.extract_step3_bundle(w)
            o = bridge.fac.forward_step3_on_tracks(b, [nt])
            cues = bridge_mod.extract_track_acoustic_cues(bridge.fac, w, b, [nt], device)[0]
            et = o["e_timbre_dry"][0].cpu().numpy()
            dry_cat[uid] = {
                "src": "sf2",
                "e_timbre_dry": et,
                "insert_fam_logits": o["insert_fam_logits"][0].cpu().numpy().tolist(),
                "insert_drive_norm": float(o["insert_drive_norm"][0].item()),
                "e_fx_insert": o["e_fx_insert"][0].cpu().numpy().tolist(),
                "harm_tilt_db": cues["harm_tilt_db"],
                "hf_tot_log": cues["hf_tot_log"],
                "vel_range_db": float(m.get("vel_range_db", 12.0)),
            }
            sf2_uids.append(uid); sf2_timbres.append(et)

        for aid in val_bank.ids:
            rec = val_bank.presets[aid]
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng_cat, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w = val_bank.render_track_phrase(aid, nt, dur_s=3.4, pan=0.0, articulation="sus")
            b = bridge.extract_step3_bundle(w)
            o = bridge.fac.forward_step3_on_tracks(b, [nt])
            cues = bridge_mod.extract_track_acoustic_cues(bridge.fac, w, b, [nt], device)[0]
            et = o["e_timbre_dry"][0].cpu().numpy()
            dry_cat[aid] = {
                "src": "vst3",
                "e_timbre_dry": et,
                "insert_fam_logits": o["insert_fam_logits"][0].cpu().numpy().tolist(),
                "insert_drive_norm": float(o["insert_drive_norm"][0].item()),
                "e_fx_insert": o["e_fx_insert"][0].cpu().numpy().tolist(),
                "harm_tilt_db": cues["harm_tilt_db"],
                "hf_tot_log": cues["hf_tot_log"],
                "vel_range_db": float(rec.get("vel_range_db", 0.0)),
            }
            vst_uids.append(aid); vst_timbres.append(et)

    C_sf2 = np.stack(sf2_timbres, axis=0)
    C_vst = np.stack(vst_timbres, axis=0)

    def _retrieve_top1_ref(src: str, q_timbre: np.ndarray) -> Tuple[str, Dict[str, Any], float]:
        if src == "sf2":
            sims = np.matmul(C_sf2, q_timbre)
            bi = int(np.argmax(sims))
            uid = sf2_uids[bi]
        else:
            sims = np.matmul(C_vst, q_timbre)
            bi = int(np.argmax(sims))
            uid = vst_uids[bi]
        return uid, dry_cat[uid], float(sims[bi])

    # --- 3a. Exact Offline-Val `clean_dry_bright_null` (exact seed `41404 + 808`, 16 SF2 + 16 VST3) ---
    print("[STAGE3.4A-B3] Evaluating dry-catalog drive guard on exact Offline-Val clean_dry_bright_null + wet-overdrive set...", flush=True)
    rng_null = np.random.default_rng(41404 + 808)
    null_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
    if len(null_progs) < 4:
        null_progs = tm_bank.progs[:8]
    dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
    dry_vst_sorted = sorted(dry_vids, key=lambda aid: -(_vst3_hf_ratio(val_bank.presets[aid]) + 0.05 * _vst3_stac_rt60(val_bank.presets[aid])))
    dry_vst_bright = dry_vst_sorted[: max(8, len(dry_vst_sorted) // 2)]

    null_clips = []
    for _ in range(8):
        p1, p2 = [null_progs[int(x)] for x in rng_null.choice(len(null_progs), size=2, replace=False)]
        lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
        lo2, hi2 = _idiomatic_sf2_range(p2, tm_bank.meta[p2])
        n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        n2 = s3d._sample_phrase_notes_adj(list(range(lo2, hi2 + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=-0.6)
        w2 = tm_bank.render_track_phrase(p2, n2, dur_s=4.0, pan=+0.6)
        null_clips.append({
            "source": "sf2", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2], "dur_s": 4.0,
            "uids": [tm_bank.meta[p1]["patch_uid"], tm_bank.meta[p2]["patch_uid"]],
            "keys": [p1, p2], "pans": [-0.6, +0.6], "mix_norm_rms": None, "solo_wavs": [w1, w2],
        })
    for _ in range(8):
        a1, a2 = [dry_vst_bright[int(x)] for x in rng_null.choice(len(dry_vst_bright), size=2, replace=False)]
        s1, _, _ = val_bank.available_pitches_and_vels(a1)
        s2, _, _ = val_bank.available_pitches_and_vels(a2)
        n1 = val_bank.to_sounding_notes(a1, s3d._sample_phrase_notes_adj(s1, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
        n2 = val_bank.to_sounding_notes(a2, s3d._sample_phrase_notes_adj(s2, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
        w1 = val_bank.render_track_phrase(a1, n1, dur_s=4.0, pan=-0.6)
        w2 = val_bank.render_track_phrase(a2, n2, dur_s=4.0, pan=+0.6)
        null_clips.append({
            "source": "vst3", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2], "dur_s": 4.0,
            "uids": [a1, a2], "keys": [a1, a2], "pans": [-0.6, +0.6], "mix_norm_rms": None, "solo_wavs": [w1, w2],
        })

    # Wet-overdrive positive recall set (`36` tracks: 12 solo VST3 + 12 solo SF2 + 12 K=2 mix overdrive tracks!)
    rng_od = np.random.default_rng(43505)
    wet_od_clips: List[Dict[str, Any]] = []
    for i in range(12):
        aid = dry_vids[i % len(dry_vids)]
        sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
        nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng_od, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
        pan_i = float(rng_od.uniform(-0.6, 0.6))
        w0 = val_bank.render_track_phrase(aid, nt, dur_s=3.6, pan=pan_i)
        rms0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6: w0 = (w0 * (0.12 / rms0)).astype(np.float32)
        wi, im = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
        bc = "bus_dry" if (i % 2 == 0) else "bus_reverb"
        wb, _ = s3d.apply_bus_fx_adj(wi, bc, rng_od, sr=SR_DEFAULT, split="eval")
        wet_od_clips.append({"source": "vst3", "mode": "solo", "wav": wb, "solo_wavs": [wb], "dur_s": 3.6, "tracks": [nt], "uids": [aid], "keys": [aid], "pans": [pan_i], "mix_norm_rms": None, "drive_db": float(im["drive_db"]), "target_ti": 0})

    sf2_rr = _stratified_round_robin(tm_bank.progs, lambda p: comp_v10._gm_family_name(p))
    for i in range(12):
        p = sf2_rr[i % len(sf2_rr)]
        lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
        nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_od, dur_s=3.6, n_notes=6, vel_mode="realistic")
        pan_i = float(rng_od.uniform(-0.6, 0.6))
        w0 = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=pan_i)
        rms0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6: w0 = (w0 * (0.12 / rms0)).astype(np.float32)
        wi, im = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
        bc = "bus_dry" if (i % 2 == 0) else "bus_reverb"
        wb, _ = s3d.apply_bus_fx_adj(wi, bc, rng_od, sr=SR_DEFAULT, split="eval")
        wet_od_clips.append({"source": "sf2", "mode": "solo", "wav": wb, "solo_wavs": [wb], "dur_s": 3.6, "tracks": [nt], "uids": [tm_bank.meta[p]["patch_uid"]], "keys": [p], "pans": [pan_i], "mix_norm_rms": None, "drive_db": float(im["drive_db"]), "target_ti": 0})

    for i in range(12):
        use_v0 = (i % 2 == 0)
        if use_v0:
            a0 = dry_vids[(i + 5) % len(dry_vids)]
            s0, _, _ = val_bank.available_pitches_and_vels(a0)
            n0 = val_bank.to_sounding_notes(a0, s3d._sample_phrase_notes_adj(s0, rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w0 = val_bank.render_track_phrase(a0, n0, dur_s=4.0, pan=-0.65)
            uid0, key0, src0 = a0, a0, "vst3"
        else:
            p0 = sf2_rr[(i + 12) % len(sf2_rr)]
            lo, hi = _idiomatic_sf2_range(p0, tm_bank.meta[p0])
            n0 = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic")
            w0 = tm_bank.render_track_phrase(p0, n0, dur_s=4.0, pan=-0.65)
            uid0, key0, src0 = tm_bank.meta[p0]["patch_uid"], p0, "sf2"
        p1 = sf2_rr[(i + 20) % len(sf2_rr)]
        lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
        n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic")
        w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=+0.65)
        for idx_w, ww in ((0, w0), (1, w1)):
            rm = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
            if rm > 1e-6:
                if idx_w == 0: w0 = (ww * (0.11 / rm)).astype(np.float32)
                else: w1 = (ww * (0.11 / rm)).astype(np.float32)
        w0_od, im0 = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
        w1_cl, _ = s3d.apply_insert_fx_adj(w1, "clean_dry" if i % 2 == 0 else "chorus_mod", rng_od, sr=SR_DEFAULT, split="eval")
        bc_k2 = "bus_dry" if i % 2 == 0 else "bus_reverb"
        wmix, _ = s3d.apply_bus_fx_adj((w0_od + w1_cl).astype(np.float32), bc_k2, rng_od, sr=SR_DEFAULT, split="eval")
        wet_od_clips.append({
            "source": src0, "mode": "k2_mix", "wav": wmix, "solo_wavs": [w0_od, w1_cl], "dur_s": 4.0, "tracks": [n0, n1],
            "uids": [uid0, tm_bank.meta[p1]["patch_uid"]], "keys": [key0, p1], "pans": [-0.65, +0.65], "mix_norm_rms": 0.11,
            "drive_db": float(im0["drive_db"]), "target_ti": 0,
        })

    sf2_uid_to_prog = {tm_bank.meta[p]["patch_uid"]: p for p in tm_bank.progs}

    def _render_dry_track_by_uid(uid: str, notes: Sequence[Dict[str, Any]], dur_s: float, pan: float = 0.0) -> np.ndarray:
        if uid in sf2_uid_to_prog:
            return tm_bank.render_track_phrase(sf2_uid_to_prog[uid], notes, dur_s=dur_s, pan=pan)
        return val_bank.render_track_phrase(uid, notes, dur_s=dur_s, pan=pan)

    def _render_dry_mix_for_uids(
        uids_list: Sequence[str],
        tracks_list: Sequence[Sequence[Dict[str, Any]]],
        dur_s: float,
        pans_list: Sequence[float],
        norm_rms: Optional[float] = None,
        gain_jit_db: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        buf = np.zeros((int(round(dur_s * SR_DEFAULT)), 2), dtype=np.float64)
        for idx_t, (u, nts, pn) in enumerate(zip(uids_list, tracks_list, pans_list)):
            w_s = _render_dry_track_by_uid(u, nts, dur_s, pan=pn)
            if norm_rms is not None:
                rm = math.sqrt(float(np.mean(w_s.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    w_s = (w_s * (float(norm_rms) / rm)).astype(np.float32)
            if gain_jit_db is not None:
                w_s = (w_s.astype(np.float64) * (10.0 ** (float(gain_jit_db[idx_t]) / 20.0))).astype(np.float32)
            buf += w_s.astype(np.float64)
        return buf.astype(np.float32)

    # Non-tautological +-3 dB balance perturbation RNG for K=2 robustness test (`[A-S34A-B3]`)
    rng_pert = np.random.default_rng(43777)
    null_track_rows: List[Dict[str, Any]] = []
    wet_track_rows: List[Dict[str, Any]] = []

    def _collect_track_eval(clip: Dict[str, Any], ti: int, is_wet_od: bool, mode: str, drive_db: float) -> Dict[str, Any]:
        wav = clip["wav"]; tracks = clip["tracks"]; uids = clip["uids"]; src = clip["source"]
        dur_s = float(clip["dur_s"]); pans = clip["pans"]; norm_rms = clip["mix_norm_rms"]
        b = bridge.extract_step3_bundle(wav)
        o = bridge.fac.forward_step3_on_tracks(b, tracks)
        cues = bridge_mod.extract_track_acoustic_cues(bridge.fac, wav, b, tracks, device)[ti]
        q_et = o["e_timbre_dry"][ti].cpu().numpy()
        q_il = o["insert_fam_logits"][ti].cpu().numpy().tolist()
        q_dn = float(o["insert_drive_norm"][ti].item())
        q_ei = o["e_fx_insert"][ti].cpu().numpy().tolist()

        ora_ref = dry_cat[uids[ti]]
        ret_uid, ret_ref, ret_sim = _retrieve_top1_ref(src, q_et)

        g_ora = bridge_mod.evaluate_drive_with_dry_catalog_guard(
            q_il, q_dn, q_ei, cues["harm_tilt_db"], cues["hf_tot_log"],
            ora_ref["insert_fam_logits"], ora_ref["insert_drive_norm"], ora_ref["e_fx_insert"], ora_ref["harm_tilt_db"], ora_ref["hf_tot_log"],
        )
        g_ret = bridge_mod.evaluate_drive_with_dry_catalog_guard(
            q_il, q_dn, q_ei, cues["harm_tilt_db"], cues["hf_tot_log"],
            ret_ref["insert_fam_logits"], ret_ref["insert_drive_norm"], ret_ref["e_fx_insert"], ret_ref["harm_tilt_db"], ret_ref["hf_tot_log"],
        )

        # (1) Exact level-matched counterfactual dry synthesis (unbiased `0.0 dB` dry-vs-dry sanity!)
        if len(tracks) == 1:
            w_dry_ora = _render_dry_track_by_uid(uids[0], tracks[0], dur_s, pan=0.0)
            w_dry_ret = _render_dry_track_by_uid(ret_uid, tracks[0], dur_s, pan=0.0)
            w_dry_ora_pert = w_dry_ora
        else:
            ret_uids_all = []
            for tj in range(len(tracks)):
                src_j = "sf2" if uids[tj] in sf2_uid_to_prog else "vst3"
                ru_j, _, _ = _retrieve_top1_ref(src_j, o["e_timbre_dry"][tj].cpu().numpy())
                ret_uids_all.append(ru_j)
            w_dry_ora = _render_dry_mix_for_uids(uids, tracks, dur_s, pans, norm_rms=norm_rms)
            w_dry_ret = _render_dry_mix_for_uids(ret_uids_all, tracks, dur_s, pans, norm_rms=norm_rms)
            # Non-tautological +-3 dB track balance & pan=0 perturbation!
            jit = [float(rng_pert.uniform(-3.0, 3.0)) for _ in tracks]
            w_dry_ora_pert = _render_dry_mix_for_uids(uids, tracks, dur_s, [0.0] * len(tracks), norm_rms=norm_rms, gain_jit_db=jit)

        mn_ora = bridge_mod.evaluate_drive_matched_note_delta(wav, w_dry_ora, tracks[ti], sr=SR_DEFAULT)
        mn_ora_pert = bridge_mod.evaluate_drive_matched_note_delta(wav, w_dry_ora_pert, tracks[ti], sr=SR_DEFAULT)
        mn_ret = bridge_mod.evaluate_drive_matched_note_delta(wav, w_dry_ret, tracks[ti], sr=SR_DEFAULT)

        # (2) Part B Isolated-Stem Counterfactual (`render_handoff.py` workflow: compare isolated stem vs B4-decoded-note dry preset!)
        w_iso = clip["solo_wavs"][ti]
        ev_b4_iso = bridge.transcribe_b4(w_iso, sr=SR_DEFAULT)["events"]
        notes_iso = ev_b4_iso if len(ev_b4_iso) >= 3 else tracks[ti]
        w_iso_dry_ora = _render_dry_track_by_uid(uids[ti], notes_iso, dur_s, pan=0.0)
        # Retrieve Top-1 from isolated stem embedding (`render_handoff.py` actual per-stem retrieval!)
        b_iso = bridge.extract_step3_bundle(w_iso)
        o_iso = bridge.fac.forward_step3_on_tracks(b_iso, [notes_iso])
        ret_iso_uid, _, ret_iso_sim = _retrieve_top1_ref(src, o_iso["e_timbre_dry"][0].cpu().numpy())
        w_iso_dry_ret = _render_dry_track_by_uid(ret_iso_uid, notes_iso, dur_s, pan=0.0)
        mn_iso_ora = bridge_mod.evaluate_drive_matched_note_delta(w_iso, w_iso_dry_ora, notes_iso, sr=SR_DEFAULT)
        mn_iso_ret = bridge_mod.evaluate_drive_matched_note_delta(w_iso, w_iso_dry_ret, notes_iso, sr=SR_DEFAULT)
        # Confidence-gated Part B guard: require preset match cosine >= 0.70 OR neural raw overdrive agreement
        mn_iso_ret_conf = bool(mn_iso_ret["overdrive_detected"] and (ret_iso_sim >= 0.70 or g_ora["raw_drive_flag"]))

        return {
            "source": src, "mode": mode, "uid": uids[ti],
            "ret_top1_match": bool(ret_uid == uids[ti]), "ret_sim": round(ret_sim, 4),
            "ret_iso_top1_match": bool(ret_iso_uid == uids[ti]), "ret_iso_sim": round(ret_iso_sim, 4),
            "used_b4_notes_iso": bool(len(ev_b4_iso) >= 3),
            "is_wet_od": is_wet_od, "drive_db": round(drive_db, 2),
            "raw_drive_flag": g_ora["raw_drive_flag"],
            "guarded_ora_flag": g_ora["guarded_drive_flag"],
            "guarded_ret_flag": g_ret["guarded_drive_flag"],
            "matched_note_ora_flag": mn_ora["overdrive_detected"],
            "matched_note_ora_pert_flag": mn_ora_pert["overdrive_detected"],
            "matched_note_ret_flag": mn_ret["overdrive_detected"],
            "partb_iso_ora_flag": mn_iso_ora["overdrive_detected"],
            "partb_iso_ret_flag": mn_iso_ret["overdrive_detected"],
            "partb_iso_ret_conf_flag": mn_iso_ret_conf,
            "mn_ora_delta_odd_db": mn_ora["delta_tilt_odd_db"],
            "mn_ora_delta_mid_db": mn_ora["delta_mid_db"],
            "mn_ora_pert_delta_odd_db": mn_ora_pert["delta_tilt_odd_db"],
            "mn_iso_ora_delta_odd_db": mn_iso_ora["delta_tilt_odd_db"],
            "mn_iso_ora_delta_mid_db": mn_iso_ora["delta_mid_db"],
            "ora_delta_drive_norm": g_ora["delta_drive_norm"],
            "ora_delta_drive_logit": g_ora["delta_drive_logit"],
            "ora_ins_cos_to_dry": g_ora["ins_cos_to_dry_ref"],
            "ora_delta_tilt_db": g_ora["delta_tilt_db"],
        }

    with torch.no_grad():
        for nc in null_clips:
            for ti in range(len(nc["tracks"])):
                null_track_rows.append(_collect_track_eval(nc, ti, False, "clean_dry_null", 0.0))
        for wc in wet_od_clips:
            wet_track_rows.append(_collect_track_eval(wc, wc["target_ti"], True, wc["mode"], wc["drive_db"]))

    def _rate(rows: Sequence[Dict[str, Any]], key: str) -> float:
        return round(float(sum(1 for r in rows if r[key])) / max(1, len(rows)), 4)

    null_sf2 = [r for r in null_track_rows if r["source"] == "sf2"]
    null_vst = [r for r in null_track_rows if r["source"] == "vst3"]
    wet_sf2 = [r for r in wet_track_rows if r["source"] == "sf2"]
    wet_vst = [r for r in wet_track_rows if r["source"] == "vst3"]
    wet_solo = [r for r in wet_track_rows if r["mode"] == "solo"]
    wet_k2 = [r for r in wet_track_rows if r["mode"] == "k2_mix"]

    drive_guard_summary = {
        "clean_dry_bright_null": {
            "sf2_n": len(null_sf2),
            "sf2_raw_false_drive_rate": _rate(null_sf2, "raw_drive_flag"),
            "sf2_static_guarded_ora_false_drive_rate": _rate(null_sf2, "guarded_ora_flag"),
            "sf2_static_guarded_ret_false_drive_rate": _rate(null_sf2, "guarded_ret_flag"),
            "sf2_matched_note_k2_ora_false_drive_rate": _rate(null_sf2, "matched_note_ora_flag"),
            "sf2_matched_note_k2_ora_pert3db_false_drive_rate": _rate(null_sf2, "matched_note_ora_pert_flag"),
            "sf2_matched_note_k2_ret_false_drive_rate": _rate(null_sf2, "matched_note_ret_flag"),
            "sf2_partb_iso_b4_ora_false_drive_rate": _rate(null_sf2, "partb_iso_ora_flag"),
            "sf2_partb_iso_b4_ret_false_drive_rate": _rate(null_sf2, "partb_iso_ret_flag"),
            "sf2_partb_iso_b4_ret_conf_false_drive_rate": _rate(null_sf2, "partb_iso_ret_conf_flag"),
            "vst3_n": len(null_vst),
            "vst3_raw_false_drive_rate": _rate(null_vst, "raw_drive_flag"),
            "vst3_static_guarded_ora_false_drive_rate": _rate(null_vst, "guarded_ora_flag"),
            "vst3_static_guarded_ret_false_drive_rate": _rate(null_vst, "guarded_ret_flag"),
            "vst3_matched_note_k2_ora_false_drive_rate": _rate(null_vst, "matched_note_ora_flag"),
            "vst3_matched_note_k2_ora_pert3db_false_drive_rate": _rate(null_vst, "matched_note_ora_pert_flag"),
            "vst3_matched_note_k2_ret_false_drive_rate": _rate(null_vst, "matched_note_ret_flag"),
            "vst3_partb_iso_b4_ora_false_drive_rate": _rate(null_vst, "partb_iso_ora_flag"),
            "vst3_partb_iso_b4_ret_false_drive_rate": _rate(null_vst, "partb_iso_ret_flag"),
            "vst3_partb_iso_b4_ret_conf_false_drive_rate": _rate(null_vst, "partb_iso_ret_conf_flag"),
            "vst3_ret_k2_top1_acc": _rate(null_vst, "ret_top1_match"),
            "vst3_ret_iso_top1_acc": _rate(null_vst, "ret_iso_top1_match"),
            "vst3_raw_fp_details": [
                {k: r[k] for k in ("uid", "ret_top1_match", "ret_iso_top1_match", "guarded_ora_flag", "matched_note_ora_flag", "matched_note_ora_pert_flag", "partb_iso_ora_flag", "partb_iso_ret_conf_flag", "mn_ora_delta_odd_db", "mn_ora_delta_mid_db", "mn_iso_ora_delta_odd_db")}
                for r in null_vst if r["raw_drive_flag"]
            ],
        },
        "wet_overdrive_recall": {
            "all_n": len(wet_track_rows),
            "all_raw_recall": _rate(wet_track_rows, "raw_drive_flag"),
            "all_static_guarded_ora_recall": _rate(wet_track_rows, "guarded_ora_flag"),
            "all_static_guarded_ret_recall": _rate(wet_track_rows, "guarded_ret_flag"),
            "all_matched_note_k2_ora_recall": _rate(wet_track_rows, "matched_note_ora_flag"),
            "all_matched_note_k2_ora_pert3db_recall": _rate(wet_track_rows, "matched_note_ora_pert_flag"),
            "all_matched_note_k2_ret_recall": _rate(wet_track_rows, "matched_note_ret_flag"),
            "all_partb_iso_b4_ora_recall": _rate(wet_track_rows, "partb_iso_ora_flag"),
            "all_partb_iso_b4_ret_recall": _rate(wet_track_rows, "partb_iso_ret_flag"),
            "all_partb_iso_b4_ret_conf_recall": _rate(wet_track_rows, "partb_iso_ret_conf_flag"),
            "vst3_n": len(wet_vst),
            "vst3_raw_recall": _rate(wet_vst, "raw_drive_flag"),
            "vst3_matched_note_k2_ora_recall": _rate(wet_vst, "matched_note_ora_flag"),
            "vst3_partb_iso_b4_ora_recall": _rate(wet_vst, "partb_iso_ora_flag"),
            "vst3_partb_iso_b4_ret_conf_recall": _rate(wet_vst, "partb_iso_ret_conf_flag"),
            "sf2_n": len(wet_sf2),
            "sf2_raw_recall": _rate(wet_sf2, "raw_drive_flag"),
            "sf2_matched_note_k2_ora_recall": _rate(wet_sf2, "matched_note_ora_flag"),
            "sf2_partb_iso_b4_ora_recall": _rate(wet_sf2, "partb_iso_ora_flag"),
            "sf2_partb_iso_b4_ret_conf_recall": _rate(wet_sf2, "partb_iso_ret_conf_flag"),
            "solo_matched_note_ora_recall": _rate(wet_solo, "matched_note_ora_flag"),
            "solo_partb_iso_b4_ora_recall": _rate(wet_solo, "partb_iso_ora_flag"),
            "k2_matched_note_ora_recall": _rate(wet_k2, "matched_note_ora_flag"),
            "k2_matched_note_ora_pert3db_recall": _rate(wet_k2, "matched_note_ora_pert_flag"),
            "k2_partb_iso_b4_ora_recall": _rate(wet_k2, "partb_iso_ora_flag"),
            "all_ret_k2_top1_acc": _rate(wet_track_rows, "ret_top1_match"),
            "all_ret_iso_top1_acc": _rate(wet_track_rows, "ret_iso_top1_match"),
            "mean_mn_ora_delta_odd_db_wet": round(float(np.mean([r["mn_ora_delta_odd_db"] for r in wet_track_rows])), 4),
            "mean_mn_ora_delta_odd_db_null_vst3": round(float(np.mean([r["mn_ora_delta_odd_db"] for r in null_vst])), 4),
            "mean_mn_ora_delta_mid_db_wet": round(float(np.mean([r["mn_ora_delta_mid_db"] for r in wet_track_rows])), 4),
            "mean_mn_ora_delta_mid_db_null_vst3": round(float(np.mean([r["mn_ora_delta_mid_db"] for r in null_vst])), 4),
            "mean_partb_iso_ora_delta_odd_db_wet": round(float(np.mean([r["mn_iso_ora_delta_odd_db"] for r in wet_track_rows])), 4),
            "mean_partb_iso_ora_delta_odd_db_null_vst3": round(float(np.mean([r["mn_iso_ora_delta_odd_db"] for r in null_vst])), 4),
        },
    }

    # --- 3b. Tri-Signal DAW Velocity Abstention Audit (`decide_velocity_abstention`) ---
    print("[STAGE3.4A-B3] Auditing tri-signal DAW velocity abstention policy + K=2 bus_comp calibration...", flush=True)
    rng_ab = np.random.default_rng(43909)
    flat_vids = [aid for aid in val_bank.ids if not bool(val_bank.presets[aid].get("vel_identifiable", False))]
    resp_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("vel_identifiable", False))]
    # Align piano & organ/harpsi program filters to canonical `eval_g07_blind.py` (`[A-S34A-N1]`)!
    piano_progs = [p for p in tm_bank.progs if 0 <= int(p) <= 7 and tm_bank.meta[p]["vel_identifiable"]]
    organ_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_organ_harpsi"]][:8]

    tri_flat_vst_hit = tri_flat_vst_tot = neural_flat_vst_hit = 0
    tri_org_hit = tri_org_tot = neural_org_hit = 0
    tri_c96_non_abst = tri_c96_hold_const = tri_c96_tot = 0
    tri_dyn_apply_phys = tri_dyn_apply_nophys = tri_dyn_tot = 0
    tri_comp_flag_hit = tri_comp_flag_tot = 0
    tri_comp_probs: List[float] = []
    k2_comp_probs: List[float] = []

    with torch.no_grad():
        for aid in flat_vids:
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng_ab, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w = val_bank.render_track_phrase(aid, nt, dur_s=3.4, pan=0.0)
            b = bridge.extract_step3_bundle(w)
            o = bridge.fac.forward_step3_on_tracks(b, [nt])
            p_fl = float(torch.sigmoid(o["vel_flat_prior_logits"][0]).item())
            p_dy = float(torch.sigmoid(o["vel_clip_dyn_logits"][0]).item())
            p_bc = float(torch.sigmoid(o["bus_comp_logit"][0]).item())
            pol_n = bridge_mod.decide_velocity_abstention(p_fl, p_dy, None, p_bc, catalog_vel_range_physical=False)
            pol_t = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[aid]["vel_range_db"], p_bc, catalog_vel_range_physical=True)
            neural_flat_vst_hit += int(pol_n["abstain_instrument"])
            tri_flat_vst_hit += int(pol_t["abstain_instrument"])
            tri_flat_vst_tot += 1

        for p in organ_progs:
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_ab, dur_s=3.4, n_notes=6, vel_mode="realistic")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.4, pan=0.0, flat_vel_override=80)
                b = bridge.extract_step3_bundle(w)
                o = bridge.fac.forward_step3_on_tracks(b, [nt])
                p_fl = float(torch.sigmoid(o["vel_flat_prior_logits"][0]).item())
                p_dy = float(torch.sigmoid(o["vel_clip_dyn_logits"][0]).item())
                p_bc = float(torch.sigmoid(o["bus_comp_logit"][0]).item())
                uid = tm_bank.meta[p]["patch_uid"]
                pol_n = bridge_mod.decide_velocity_abstention(p_fl, p_dy, None, p_bc, catalog_vel_range_physical=False)
                pol_t = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[uid]["vel_range_db"], p_bc, catalog_vel_range_physical=False)
                neural_org_hit += int(pol_n["abstain_instrument"])
                tri_org_hit += int(pol_t["abstain_instrument"])
                tri_org_tot += 1

        for p in piano_progs:
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            uid = tm_bank.meta[p]["patch_uid"]
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_ab, dur_s=3.4, n_notes=7, vel_mode="constant_96")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.4, pan=0.0)
                b = bridge.extract_step3_bundle(w)
                o = bridge.fac.forward_step3_on_tracks(b, [nt])
                p_fl = float(torch.sigmoid(o["vel_flat_prior_logits"][0]).item())
                p_dy = float(torch.sigmoid(o["vel_clip_dyn_logits"][0]).item())
                p_bc = float(torch.sigmoid(o["bus_comp_logit"][0]).item())
                pol = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[uid]["vel_range_db"], p_bc, catalog_vel_range_physical=False)
                tri_c96_non_abst += int(not pol["abstain_instrument"])
                tri_c96_hold_const += int(pol["policy"] == "hold_constant_velocity_responsive_instrument")
                tri_c96_tot += 1

        for i, aid in enumerate(resp_vids[:20]):
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng_ab, dur_s=3.4, n_notes=7, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w = val_bank.render_track_phrase(aid, nt, dur_s=3.4, pan=0.0)
            b = bridge.extract_step3_bundle(w)
            o = bridge.fac.forward_step3_on_tracks(b, [nt])
            p_fl = float(torch.sigmoid(o["vel_flat_prior_logits"][0]).item())
            p_dy = float(torch.sigmoid(o["vel_clip_dyn_logits"][0]).item())
            p_bc = float(torch.sigmoid(o["bus_comp_logit"][0]).item())
            pol_phys = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[aid]["vel_range_db"], p_bc, catalog_vel_range_physical=True)
            pol_noph = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[aid]["vel_range_db"], p_bc, catalog_vel_range_physical=False)
            tri_dyn_apply_phys += int(pol_phys["apply_relative_vel"])
            tri_dyn_apply_nophys += int(pol_noph["apply_relative_vel"])
            tri_dyn_tot += 1

            if i < 12:
                w_c, _ = s3d.apply_bus_fx_adj(w, "bus_comp", rng_ab, sr=SR_DEFAULT, split="eval")
                bc = bridge.extract_step3_bundle(w_c)
                oc = bridge.fac.forward_step3_on_tracks(bc, [nt])
                p_bc_w = float(torch.sigmoid(oc["bus_comp_logit"][0]).item())
                tri_comp_probs.append(p_bc_w)
                pol_c = bridge_mod.decide_velocity_abstention(p_fl, p_dy, dry_cat[aid]["vel_range_db"], p_bc_w, catalog_vel_range_physical=True)
                tri_comp_flag_hit += int(pol_c["bus_comp_caution"])
                tri_comp_flag_tot += 1

        # Persisted K=2 `bus_comp` probability audit (6 mixes / 12 tracks, `[M-S34A-N2]`)
        for i in range(6):
            p1, p2 = sf2_rr[i], sf2_rr[i + 10]
            lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
            lo2, hi2 = _idiomatic_sf2_range(p2, tm_bank.meta[p2])
            n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_ab, dur_s=4.0, n_notes=6, vel_mode="realistic")
            n2 = s3d._sample_phrase_notes_adj(list(range(lo2, hi2 + 1)), rng_ab, dur_s=4.0, n_notes=6, vel_mode="realistic")
            w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=-0.6)
            w2 = tm_bank.render_track_phrase(p2, n2, dur_s=4.0, pan=+0.6)
            w1 = (w1 * (0.12 / max(math.sqrt(float(np.mean(w1.astype(np.float64) ** 2))), 1e-6))).astype(np.float32)
            w2 = (w2 * (0.12 / max(math.sqrt(float(np.mean(w2.astype(np.float64) ** 2))), 1e-6))).astype(np.float32)
            wm, _ = s3d.apply_bus_fx_adj((w1 + w2).astype(np.float32), "bus_comp", rng_ab, sr=SR_DEFAULT, split="eval")
            bk = bridge.extract_step3_bundle(wm)
            ok = bridge.fac.forward_step3_on_tracks(bk, [n1, n2])
            for x in ok["bus_comp_logit"]:
                k2_comp_probs.append(float(torch.sigmoid(x).item()))

    abstention_summary = {
        "offline_val_flat_vst3_n": tri_flat_vst_tot,
        "offline_val_flat_vst3_neural_only_recall": round(neural_flat_vst_hit / max(1, tri_flat_vst_tot), 4),
        "offline_val_flat_vst3_tri_signal_recall": round(tri_flat_vst_hit / max(1, tri_flat_vst_tot), 4),
        "timgm_organ_harpsi_n": tri_org_tot,
        "timgm_organ_harpsi_neural_only_recall": round(neural_org_hit / max(1, tri_org_tot), 4),
        "timgm_organ_harpsi_tri_signal_recall": round(tri_org_hit / max(1, tri_org_tot), 4),
        "const_vel96_piano_n": tri_c96_tot,
        "const_vel96_piano_non_abstention_precision": round(tri_c96_non_abst / max(1, tri_c96_tot), 4),
        "const_vel96_piano_hold_const_rate": round(tri_c96_hold_const / max(1, tri_c96_tot), 4),
        "dynamic_vst3_n": tri_dyn_tot,
        "dynamic_vst3_apply_relative_vel_rate_physical_override": round(tri_dyn_apply_phys / max(1, tri_dyn_tot), 4),
        "dynamic_vst3_apply_relative_vel_rate_without_override": round(tri_dyn_apply_nophys / max(1, tri_dyn_tot), 4),
        "solo_bus_comp_caution_n": tri_comp_flag_tot,
        "solo_bus_comp_caution_recall": round(tri_comp_flag_hit / max(1, tri_comp_flag_tot), 4),
        "solo_bus_comp_caution_mean_prob": round(float(np.mean(tri_comp_probs)), 4) if tri_comp_probs else 0.0,
        "solo_bus_comp_caution_max_prob": round(float(np.max(tri_comp_probs)), 4) if tri_comp_probs else 0.0,
        "k2_bus_comp_n_tracks": len(k2_comp_probs),
        "k2_bus_comp_caution_recall": round(sum(1 for p in k2_comp_probs if p >= 0.50) / max(1, len(k2_comp_probs)), 4),
        "k2_bus_comp_min_prob": round(float(np.min(k2_comp_probs)), 4) if k2_comp_probs else 0.0,
        "k2_bus_comp_mean_prob": round(float(np.mean(k2_comp_probs)), 4) if k2_comp_probs else 0.0,
        "k2_bus_comp_max_prob": round(float(np.max(k2_comp_probs)), 4) if k2_comp_probs else 0.0,
    }

    return {
        "drive_guard": drive_guard_summary,
        "tri_signal_velocity_abstention": abstention_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3.4A Zero-Training Hybrid B4 -> Step 3 Compatibility & Forensics")
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "stage3_4a_results.json"))
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    guard_blocks = _verify_live_og126_blocks()
    assert og126._GUARD_INSTALLED and (not og126._ALLOW_SUBPROCESS), "og126 must be active with allow_subprocess=False"
    assert all(guard_blocks.values()), f"Live og126 block failed: {guard_blocks}"

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    bridge = bridge_mod.HybridB4Step3Bridge(device=device, verify_sha=True)

    tm_bank = s3d.SF2Step3BankAdj(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)
    val_bank = s3d.AnonVST3CacheBankAdj(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)

    b1 = _run_block1_b4_step3_compat(bridge, tm_bank, val_bank, device)
    b2 = _run_block2_esym_forensics(bridge, tm_bank, val_bank, device)
    b3 = _run_block3_drive_guard_and_abstention(bridge, tm_bank, val_bank, device)

    pins_unchanged = bridge.verify_pins_unchanged()
    assert pins_unchanged, "Frozen pin SHA changed during Stage 3.4A!"

    # Mechanical reversal & D-S34A-P1..P3 summary (informational only; official grading = Entry 133)
    reversal_unfiltered = bool(
        (b1["poly_retrieval_timgm6mb"]["b4_minus_v8_top1"] < -0.0300)
        or (b1["poly_retrieval_offline_val_vst3"]["b4_minus_v8_top1"] < -0.0300)
        or (b1["k2_fx_disentanglement"]["pred_b4"]["ins_axis"] < 0.2000)
        or (b1["k2_fx_disentanglement"]["pred_b4"]["bus_axis"] < 0.4500)
    )
    reversal_midi21_108 = bool(
        (b1["poly_retrieval_timgm6mb"]["b4_minus_v8_top1"] < -0.0300)
        or (b1["poly_retrieval_offline_val_vst3_midi21_108"]["b4_minus_v8_top1"] < -0.0300)
        or (b1["k2_fx_disentanglement"]["pred_b4"]["ins_axis"] < 0.2000)
        or (b1["k2_fx_disentanglement"]["pred_b4"]["bus_axis"] < 0.4500)
    )

    out_obj: Dict[str, Any] = {
        "schema": "stage3_4a_b4_step3_compat_v1.2",
        "device": str(device),
        "wall_s": round(time.perf_counter() - t0, 2),
        "og126_installed": bool(og126._GUARD_INSTALLED),
        "og126_allow_subprocess": bool(og126._ALLOW_SUBPROCESS),
        "og126_live_blocks": guard_blocks,
        "frozen_pins_pre_eq_post": bool(pins_unchanged),
        "frozen_pins": bridge.pins_pre,
        "offline_val_manifest_sha256": val_bank.manifest_sha256,
        "block1_b4_step3_compat": b1,
        "block2_esym_clustering_forensics": b2,
        "block3_drive_guard_and_abstention": b3,
        "part_b_interface_contract": bridge_mod.PART_B_INTERFACE_CONTRACT,
        "d_e132_4_automatic_reversal_to_option2_triggered_unfiltered": reversal_unfiltered,
        "d_e132_4_automatic_reversal_to_option2_triggered_midi21_108": reversal_midi21_108,
    }
    nf_tot = _check_all_finite(out_obj)
    assert nf_tot == 0, f"Found {nf_tot} non-finite values in Stage 3.4A output!"
    out_obj["nonfinite_values"] = 0

    out_p = Path(args.out)
    out_p.write_bytes((json.dumps(out_obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"[STAGE3.4A] DONE wall={out_obj['wall_s']:.1f}s rev_unfilt={reversal_unfiltered} rev_m21={reversal_midi21_108} -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
