#!/usr/bin/env python3
"""`Stage 3.4B` Zero-Training Clustering Sign-Flip Localization, `K = 1` Retrieval Parity & Part B Guard Gate.

Strictly compliant with Director Entry 133 (`D-E133-1..D-E133-6`, `D-S34B-P1..P3`):
- Installs unmodified `offline_guard_v126.install_guard_v126(allow_subprocess=False)` at module top
  strictly BEFORE any study/torch imports (`0` `G07-Blind` reads, `0` `G01..G06` dev/blind reads,
  `0` `benchmarks/` reads, `0` private reads, `0` subprocesses).
- Verifies all `7/7` frozen core/Step-3 pins + all `4/4` byte-frozen `Stage 3.4A` pins `PRE == POST = True`.
- Strictly zero-training, zero weight modification, zero edits to `Stage 3.4A` or production repos
  (`agent-sound-search/`, `stem-desk-host/`, `soul-midi-pipeline/`).
- Executes `3` pre-registered blocks:
  * **Block A (`D-S34B-P1`):** Localizes the `Offline-Val` vs `G07-Blind` clustering sign-flip via:
    (A1) exact root-cause forensics of `Stage 3.4A` `mix_idx 13` / `mix_idx 21` + seen-vs-unseen stratum
         disaggregation of `OfflineVal_VST3_69_Paired_MIDI21_108`;
    (A2) controlled `H-Flip-1` pure `seen_engine (49)` vs pure `unseen_engine (20)` sparse `4.4 s` `2 x 3` mixes;
    (A3) `H-Flip-2` realistic multi-bar `12.0 s` register-separated musical-voicing arrangements across
         `Offline-Val` unseen-engine, `Offline-Val` seen-engine, and `TimGM6mb` SF2 + `Offline_LongSong60s_01_04`
         + `Offline_CoPan_SingleTrk_01_12`.
  * **Block B (`D-S34B-P2`):** True Part-B `K = 1` separated-stem `solo_wet_to_dry` retrieval parity
    (`Oracle-GT` vs `pred_v8` vs `pred_b4`) on `TimGM6mb_100`, `OfflineVal_VST3_69` (unfiltered + true
    1-factor paired `MIDI 21..108`, disaggregated seen vs unseen engine), and real-acoustic `URMP 38..44`,
    PLUS direct factor dissection of `Stage 3.4A`'s `vst3_ret_iso_top1_acc = 0.1875` vs `K = 2` `0.3125`.
  * **Block C (`D-S34B-P3`):** Physical-consistency matched-note drive guard (`partb_guards_v34b.py`,
    fixing `Stage 3.4A` `L327` bare `OR` + transpose-aware dry synthesis + explicit pitch-mismatch abstention)
    AND zero-training deterministic acoustic Crest/PSR/PLR bus-comp sidecar (`solo_bus_comp`, `k2_bus_comp`,
    `bus_reverb_comp`, `bus_dry`, and `bus_reverb` controls, out-of-sample on `Offline-Val` VST3).
"""
from __future__ import annotations

import argparse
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

_S34A_DIR = _STUDIES / "G07_stage3_4a_b4_step3_compat"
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
    _THIS_DIR, _S34A_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR, _S33_PRE_DIR,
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
import offline_suites_v8 as suites_v8
import partb_guards_v34b as guards34b
import sf2_real_lab_v4 as sfl
import step3_adj_data_lab as s3d
import v8_data_lab as v8d
from h1_v31_model import cluster_embeddings_v31
from h1_v6_model import DECODE_PARAMS_V6
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74
from h1_v8_model import EMB_DECAY_TAU_FRAMES_V8, HOP_S, MIDI_LO_V8, N_KEYS_V8, SR_DEFAULT, decode_v8_probs, transcribe_v8_waveform
from h1_v8_step3_heads import BUS_FX_CLASSES, INSERT_FX_CLASSES
from stereo_frontend_v31 import MIDI_LO as MIDI_LO_B4, N_KEYS as N_KEYS_B4
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


EXPECTED_FROZEN_STAGE34A_PINS: Dict[str, Tuple[Path, str]] = {
    "stage34a_b4_step3_bridge.py": (_S34A_DIR / "b4_step3_bridge.py", "4bcc0e5f"),
    "stage34a_eval_stage3_4a_compat.py": (_S34A_DIR / "eval_stage3_4a_compat.py", "012dc04f"),
    "stage34a_results.json": (_S34A_DIR / "stage3_4a_results.json", "ac0533dc"),
    "stage34a_report.md": (_S34A_DIR / "STAGE3_4A_REPORT.md", "e5258bc3"),
}


# =============================================================================
# 0. CUSTODY GUARD PROBE, PIN VERIFICATION & SHARED UTILITIES
# =============================================================================
def _verify_live_og126_blocks() -> Dict[str, bool]:
    """Live proof that unmodified `offline_guard_v126` blocks blinds, `benchmarks/` (`G06 dev`), private & subprocess."""
    probes = {
        "priv_g07_manifest": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/g07_mixes_manifest.json",
        "priv_g07_seal": "C:/fake/" + "custodian_" + "private/G07_" + "blind_v7/private_g07_" + "blind_seal.json",
        "g07_blind_dir": "C:/fake/studies/G07_stage3_3_blind_eval/g07_" + "blind_results.json",
        "g06_blind": "C:/fake/" + "blind_" + "eval_g06_v6/results.json",
        "g06_dev_benchmarks": "C:/fake/" + "bench" + "marks/g06_dev/manifest.json",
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


def _verify_all_frozen_pins() -> Dict[str, Dict[str, Any]]:
    pins = bridge_mod.verify_all_hybrid_pins()
    for name, (path, pref) in EXPECTED_FROZEN_STAGE34A_PINS.items():
        dig = og126.sha256_file(path)
        assert dig.startswith(pref), f"Frozen Stage 3.4A pin mismatch on {name}: got {dig[:8]} expected {pref}"
        pins[name] = {"bytes": int(path.stat().st_size), "sha256": dig, "ok": True}
    return pins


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


def _mcnemar_exact(b4_wins: int, v8_wins: int, ties: int) -> Dict[str, Any]:
    n_disc = int(b4_wins) + int(v8_wins)
    if n_disc > 0:
        k_min = min(int(b4_wins), int(v8_wins))
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc))
    else:
        p_val = 1.0
    return {
        "b4_wins": int(b4_wins),
        "ties": int(ties),
        "v8_wins": int(v8_wins),
        "p_exact_2sided": round(float(p_val), 4),
    }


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


def _vst3_sounding_ok_raw_pitches(
    val_bank: s3d.AnonVST3CacheBankAdj,
    aid: str,
    lo_snd: int = 21,
    hi_snd: int = 108,
    raw_pool: Optional[Sequence[int]] = None,
) -> List[int]:
    if raw_pool is None:
        raw_pool, _, _ = val_bank.available_pitches_and_vels(aid)
    ok: List[int] = []
    for rp in raw_pool:
        snd = int(val_bank.to_sounding_notes(aid, [{"pitch_midi": int(rp), "onset_s": 0.0, "offset_s": 0.5, "vel": 96}])[0]["pitch_midi"])
        if int(lo_snd) <= snd <= int(hi_snd):
            ok.append(int(rp))
    return ok


def _to_raw_midi_for_vst3(val_bank: s3d.AnonVST3CacheBankAdj, aid: str, sounding_notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map decoded sounding MIDI pitches back to preset `raw_midi = pitch_midi - transpose_semitones_est`."""
    tr = int(val_bank.presets[aid].get("transpose_semitones_est", 0) or 0)
    out: List[Dict[str, Any]] = []
    for ev in sounding_notes:
        rec = dict(ev)
        p_snd = int(ev["pitch_midi"])
        rec["pitch_midi"] = p_snd
        rec["raw_midi"] = int(max(0, min(127, p_snd - tr)))
        out.append(rec)
    return out


def _match_pred_events_to_gt_tracks(
    pred_events: Sequence[Dict[str, Any]],
    gt_tracks: Sequence[Sequence[Dict[str, Any]]],
) -> List[List[Dict[str, Any]]]:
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
        if not matched[gi] and pred_clusters:
            best_pi = int(np.argmax(ov[gi]))
            matched[gi] = pred_clusters[best_pi]
    return matched


def _score_events_vs_gt(
    gt_events: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    k_gt: int,
) -> Dict[str, Any]:
    gt_l = list(gt_events)
    pr_l = list(pred_events)
    m50, _, pairs = _greedy_match_f1(gt_l, pr_l, 0.050, False)
    off50, _, _ = _greedy_match_f1(gt_l, pr_l, 0.050, True)
    ari_raw = _ari_from_pairs(gt_l, pr_l, pairs) if pairs else None
    k_hat = len({int(e.get("track_id", 1)) for e in pr_l}) if pr_l else 0

    gt_tids = sorted({int(e.get("track_id", 1)) for e in gt_l})
    pr_tids = sorted({int(e.get("track_id", 1)) for e in pr_l})
    track_f1 = 0.0
    id_switches = 0
    cl_confusion: Dict[str, Dict[str, int]] = {}
    if gt_tids and pr_tids:
        conf = np.zeros((len(gt_tids), len(pr_tids)), dtype=np.int64)
        g2i = {t: i for i, t in enumerate(gt_tids)}
        p2i = {t: i for i, t in enumerate(pr_tids)}
        for gi, pi in pairs:
            conf[g2i[int(gt_l[gi].get("track_id", 1))], p2i[int(pr_l[pi].get("track_id", 1))]] += 1
        for i_g, tg in enumerate(gt_tids):
            cl_confusion[f"gt_{tg}"] = {f"cl_{pr_tids[j]}": int(conf[i_g, j]) for j in range(len(pr_tids)) if conf[i_g, j] > 0}
        r_ind, c_ind = linear_sum_assignment(-conf)
        f1s: List[float] = []
        matched_pr_for_gt: Dict[int, int] = {}
        for r, c in zip(r_ind, c_ind):
            tg, tp = gt_tids[r], pr_tids[c]
            matched_pr_for_gt[tg] = tp
            g_sub = [e for e in gt_l if int(e.get("track_id", 1)) == tg]
            p_sub = [e for e in pr_l if int(e.get("track_id", 1)) == tp]
            f1_t, _, _ = _greedy_match_f1(g_sub, p_sub, 0.050, False)
            f1s.append(float(f1_t))
        while len(f1s) < len(gt_tids):
            f1s.append(0.0)
        track_f1 = float(np.mean(f1s))
        for tg in gt_tids:
            seq = sorted(
                [(float(gt_l[gi]["onset_s"]), int(pr_l[pi].get("track_id", 1)))
                 for gi, pi in pairs if int(gt_l[gi].get("track_id", 1)) == tg],
                key=lambda x: x[0],
            )
            for a, b in zip(seq[:-1], seq[1:]):
                if a[1] != b[1]:
                    id_switches += 1

    off_abs_ms: List[float] = [
        abs(float(pr_l[pi]["offset_s"]) - float(gt_l[gi]["offset_s"])) * 1000.0
        for gi, pi in pairs
    ]
    return {
        "m50": float(m50),
        "off50": float(off50),
        "ari": float(ari_raw) if ari_raw is not None else None,
        "track_f1": float(track_f1),
        "k_gt": int(k_gt),
        "k_hat": int(k_hat),
        "exact_k": bool(k_hat == k_gt),
        "id_switches": int(id_switches),
        "n_gt": len(gt_l),
        "n_pred": len(pr_l),
        "n_pairs": len(pairs),
        "med_off_abs_ms": float(np.median(off_abs_ms)) if off_abs_ms else None,
        "pairs": pairs,
        "cl_confusion": cl_confusion,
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


def _stitch_long_song_chunk_hungarian(
    wav: np.ndarray,
    kind: str,
    bridge: bridge_mod.HybridB4Step3Bridge,
    sr: int = SR_DEFAULT,
    chunk_s: float = 12.0,
    overlap_s: float = 2.0,
) -> List[Dict[str, Any]]:
    """Fast `O(C * n_chunk^3)` `12 s` discrete chunk-Hungarian stitcher for `60 s` songs (avoids `O(N^3)` global `np.ix_`)."""
    n_tot = wav.shape[0]
    dur_s = float(n_tot) / float(sr)
    step_s = chunk_s - overlap_s
    global_cents: List[np.ndarray] = []
    global_counts: List[int] = []
    stitched: List[Dict[str, Any]] = []
    t0 = 0.0
    while t0 < dur_s - 0.15:
        t1 = min(dur_s, t0 + chunk_s)
        seg = wav[int(round(t0 * sr)) : min(n_tot, int(round(t1 * sr)))]
        if seg.shape[0] < int(0.4 * sr):
            break
        seg_dur = float(seg.shape[0]) / float(sr)
        if kind == "b4":
            evs = bridge.transcribe_b4(seg, sr=sr)["events"]
            emb_m, fr_m = _extract_b4_raw_maps(bridge.b4_model, seg, bridge.device)
            _, e_full = _pool_event_embs(evs, emb_m, fr_m, MIDI_LO_B4, EMB_DECAY_TAU_FRAMES_V74)
        else:
            b_v8 = bridge.extract_step3_bundle(seg)
            evs = _decode_v8_from_bundle(b_v8, seg_dur)
            _, e_full = _pool_event_embs(
                evs, b_v8["track_emb"].cpu().numpy(), torch.sigmoid(b_v8["frame_logit"]).cpu().numpy(),
                MIDI_LO_V8, EMB_DECAY_TAU_FRAMES_V8,
            )
        # Local cluster centroids
        by_tid: Dict[int, List[int]] = {}
        for idx_e, ev in enumerate(evs):
            by_tid.setdefault(int(ev.get("track_id", 1)), []).append(idx_e)
        loc_tids = sorted(by_tid.keys())
        loc_cents: List[np.ndarray] = []
        for lt in loc_tids:
            c = np.mean(e_full[by_tid[lt]], axis=0)
            nc = float(np.linalg.norm(c))
            loc_cents.append((c / max(nc, 1e-8)).astype(np.float64))

        tid_map: Dict[int, int] = {}
        if loc_tids:
            if not global_cents:
                for lt, lc in zip(loc_tids, loc_cents):
                    global_cents.append(lc.copy())
                    global_counts.append(len(by_tid[lt]))
                    tid_map[lt] = len(global_cents)
            else:
                S = np.zeros((len(loc_cents), len(global_cents)), dtype=np.float64)
                for i_l, lc in enumerate(loc_cents):
                    for j_g, gc in enumerate(global_cents):
                        S[i_l, j_g] = float(np.dot(lc, gc))
                ri, ci = linear_sum_assignment(-S)
                for i_l, j_g in zip(ri, ci):
                    if S[i_l, j_g] >= 0.55:
                        lt = loc_tids[i_l]
                        tid_map[lt] = j_g + 1
                        w_old = float(global_counts[j_g])
                        w_new = float(len(by_tid[lt]))
                        upd = (w_old * global_cents[j_g] + w_new * loc_cents[i_l]) / max(w_old + w_new, 1.0)
                        global_cents[j_g] = upd / max(float(np.linalg.norm(upd)), 1e-8)
                        global_counts[j_g] += len(by_tid[lt])
                for i_l, lt in enumerate(loc_tids):
                    if lt not in tid_map:
                        global_cents.append(loc_cents[i_l].copy())
                        global_counts.append(len(by_tid[lt]))
                        tid_map[lt] = len(global_cents)

        keep_lo = 0.0 if t0 <= 1e-6 else (0.5 * overlap_s)
        keep_hi = seg_dur if (t1 >= dur_s - 0.05) else (chunk_s - 0.5 * overlap_s)
        for ev in evs:
            on_l = float(ev["onset_s"])
            if keep_lo <= on_l < keep_hi:
                e2 = dict(ev)
                e2["onset_s"] = round(float(t0 + on_l), 4)
                e2["offset_s"] = round(min(dur_s, float(t0 + float(ev["offset_s"]))), 4)
                e2["track_id"] = int(tid_map.get(int(ev.get("track_id", 1)), 1))
                stitched.append(e2)
        if t1 >= dur_s - 0.05:
            break
        t0 += step_s
    stitched.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
    return stitched


def _extract_event_embeddings(
    wav: np.ndarray,
    bridge: bridge_mod.HybridB4Step3Bridge,
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Run official byte-frozen `B4` & `core_h1_v8b_adj` decoders side-by-side returning events + pooled `e_sym_16`."""
    dur_s = float(wav.shape[0]) / float(sr)
    if dur_s <= 12.5:
        ev_b4 = bridge.transcribe_b4(wav, sr=sr)["events"]
        emb_b4, fr_b4 = _extract_b4_raw_maps(bridge.b4_model, wav, bridge.device)
        b4_e_sym, b4_e_full = _pool_event_embs(ev_b4, emb_b4, fr_b4, MIDI_LO_B4, EMB_DECAY_TAU_FRAMES_V74)
        b_v8 = bridge.extract_step3_bundle(wav)
        ev_v8 = _decode_v8_from_bundle(b_v8, dur_s)
        emb_v8 = b_v8["track_emb"].cpu().numpy()
        fr_v8 = torch.sigmoid(b_v8["frame_logit"]).cpu().numpy()
        v8_e_sym, v8_e_full = _pool_event_embs(ev_v8, emb_v8, fr_v8, MIDI_LO_V8, EMB_DECAY_TAU_FRAMES_V8)
        return {
            "b4_events": ev_b4, "b4_e_sym": b4_e_sym, "b4_e_full": b4_e_full,
            "v8_events": ev_v8, "v8_e_sym": v8_e_sym, "v8_e_full": v8_e_full,
        }
    else:
        ev_b4 = _stitch_long_song_chunk_hungarian(wav, "b4", bridge, sr=sr)
        ev_v8 = _stitch_long_song_chunk_hungarian(wav, "v8", bridge, sr=sr)
        return {
            "b4_events": ev_b4, "b4_e_sym": None, "b4_e_full": None,
            "v8_events": ev_v8, "v8_e_sym": None, "v8_e_full": None,
        }


def _pool_event_embs(
    events: Sequence[Dict[str, Any]],
    emb_map: np.ndarray,
    fr_probs: np.ndarray,
    midi_lo: int,
    tau_frames: float,
) -> Tuple[np.ndarray, np.ndarray]:
    T, K, D = emb_map.shape
    if not events:
        return np.zeros((0, 16), dtype=np.float32), np.zeros((0, D), dtype=np.float32)
    out_full = np.zeros((len(events), D), dtype=np.float32)
    out_sym = np.zeros((len(events), 16), dtype=np.float32)
    for i, ev in enumerate(events):
        ki = max(0, min(K - 1, int(ev["pitch_midi"]) - int(midi_lo)))
        t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
        t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S)) + 1))
        dt = np.arange(t1 - t0, dtype=np.float64)
        w = np.exp(-dt / float(tau_frames)) * np.maximum(0.05, fr_probs[t0:t1, ki].astype(np.float64))
        w = w / max(float(np.sum(w)), 1e-12)
        v = np.sum(emb_map[t0:t1, ki, :].astype(np.float64) * w[:, None], axis=0)
        es = v[:16]
        ns = float(np.linalg.norm(es))
        if ns > 1e-8:
            es = es / ns
        out_sym[i] = es.astype(np.float32)
        nf = float(np.linalg.norm(v))
        if nf > 1e-8:
            v = v / nf
        out_full[i] = v.astype(np.float32)
    return out_sym, out_full


def _esym_within_between(
    gt_events: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    e_sym: Optional[np.ndarray],
    pairs: Sequence[Tuple[int, int]],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if e_sym is None or len(pairs) < 2:
        return None, None, None
    w_cos: List[float] = []
    b_cos: List[float] = []
    for i in range(len(pairs)):
        gi1, pi1 = pairs[i]
        t1 = int(gt_events[gi1].get("track_id", 1))
        v1 = e_sym[pi1]
        for j in range(i + 1, len(pairs)):
            gi2, pi2 = pairs[j]
            t2 = int(gt_events[gi2].get("track_id", 1))
            c = float(np.dot(v1, e_sym[pi2]))
            if t1 == t2:
                w_cos.append(c)
            else:
                b_cos.append(c)
    wm = float(np.mean(w_cos)) if w_cos else None
    bm = float(np.mean(b_cos)) if b_cos else None
    mg = (wm - bm) if (wm is not None and bm is not None) else None
    return wm, bm, mg


def _agg_clustering_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    b4_aris = [r["b4_ari"] for r in rows if r["b4_ari"] is not None]
    v8_aris = [r["v8_ari"] for r in rows if r["v8_ari"] is not None]
    b4_w = [r["b4_esym_w"] for r in rows if r["b4_esym_w"] is not None]
    v8_w = [r["v8_esym_w"] for r in rows if r["v8_esym_w"] is not None]
    b4_mg = [r["b4_esym_m"] for r in rows if r["b4_esym_m"] is not None]
    v8_mg = [r["v8_esym_m"] for r in rows if r["v8_esym_m"] is not None]
    b4_ari_m = float(np.mean(b4_aris)) if b4_aris else None
    v8_ari_m = float(np.mean(v8_aris)) if v8_aris else None
    return {
        "n": len(rows),
        "b4_m50": round(float(np.mean([r["b4_m50"] for r in rows])), 4),
        "v8_m50": round(float(np.mean([r["v8_m50"] for r in rows])), 4),
        "b4_off50": round(float(np.mean([r["b4_off50"] for r in rows])), 4),
        "v8_off50": round(float(np.mean([r["v8_off50"] for r in rows])), 4),
        "b4_track_f1": round(float(np.mean([r["b4_track_f1"] for r in rows])), 4),
        "v8_track_f1": round(float(np.mean([r["v8_track_f1"] for r in rows])), 4),
        "b4_ari": round(b4_ari_m, 4) if b4_ari_m is not None else None,
        "v8_ari": round(v8_ari_m, 4) if v8_ari_m is not None else None,
        "delta_ari_v8_minus_b4": round(v8_ari_m - b4_ari_m, 4) if (b4_ari_m is not None and v8_ari_m is not None) else None,
        "b4_exact_k": f"{sum(1 for r in rows if r['b4_exact_k'])}/{len(rows)}",
        "v8_exact_k": f"{sum(1 for r in rows if r['v8_exact_k'])}/{len(rows)}",
        "b4_mean_k_hat": round(float(np.mean([r["b4_k_hat"] for r in rows])), 3),
        "v8_mean_k_hat": round(float(np.mean([r["v8_k_hat"] for r in rows])), 3),
        "b4_id_switches": int(sum(r["b4_idsw"] for r in rows)),
        "v8_id_switches": int(sum(r["v8_idsw"] for r in rows)),
        "b4_esym_within_cos": round(float(np.mean(b4_w)), 4) if b4_w else None,
        "v8_esym_within_cos": round(float(np.mean(v8_w)), 4) if v8_w else None,
        "b4_esym_margin": round(float(np.mean(b4_mg)), 4) if b4_mg else None,
        "v8_esym_margin": round(float(np.mean(v8_mg)), 4) if v8_mg else None,
    }


# =============================================================================
# 1. LIVE SYNTHETIC INVARIANCE SELF-TESTS FOR `partb_guards_v34b.py`
# =============================================================================
def run_synthetic_guard_selftests() -> Dict[str, Any]:
    """Verify exact `c^0`, `L<->R`, `88`-key zero-empty-bin, pitch-mismatch abstention & bus-comp invariances."""
    sr = SR_DEFAULT
    t = np.arange(sr, dtype=np.float64) / float(sr)

    # 1. 88-key zero-empty-bin + H3/H1 accuracy + c^0 + L<->R on `compute_note_synchronous_harmonic_cues_v34b`
    max_h3_err = 0.0
    max_c0_drift = 0.0
    max_lr_drift = 0.0
    n_empty = 0
    for pm in range(21, 109):
        f0 = 440.0 * (2.0 ** ((pm - 69.0) / 12.0))
        sig = np.sin(2.0 * math.pi * f0 * t)
        if 3.0 * f0 < 0.45 * sr:
            sig = sig + 0.1 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
        w = np.stack([sig, 0.7 * sig], axis=-1)
        nt = [{"pitch_midi": pm, "onset_s": 0.05, "offset_s": 0.85}]
        c1 = guards34b.compute_note_synchronous_harmonic_cues_v34b(w, nt, sr=sr)
        if c1["n_used"] != 1:
            n_empty += 1
        if 3.0 * f0 < 0.45 * sr:
            max_h3_err = max(max_h3_err, abs(c1["tilt_odd_db"] - (-20.0)))
        if pm in (28, 31, 35, 40, 47, 57, 72):
            c_sw = guards34b.compute_note_synchronous_harmonic_cues_v34b(w[:, ::-1], nt, sr=sr)
            for k in ("tilt_odd_db", "tilt_25_db", "mid_db", "hf_db", "h1_rel_db"):
                max_lr_drift = max(max_lr_drift, abs(c1[k] - c_sw[k]))
            for sc in (0.01, 2.0, 1e-4):
                cg = guards34b.compute_note_synchronous_harmonic_cues_v34b(w * sc, nt, sr=sr)
                for k in ("tilt_odd_db", "tilt_25_db", "mid_db", "hf_db", "h1_rel_db"):
                    max_c0_drift = max(max_c0_drift, abs(c1[k] - cg[k]))
    assert n_empty == 0 and max_h3_err < 0.25 and max_c0_drift < 1e-10 and max_lr_drift < 1e-10

    # 2. Pitch-mismatch abstention proof (octave-up d_odd << 0 + octave-down -24st H1-missing) & exact stereo pan invariance!
    f_q = 261.6256  # C4 (MIDI 60)
    f_r = 130.8128  # C3 (MIDI 48, 1 octave wrong!)
    sq = np.sin(2.0 * math.pi * f_q * t) + 0.35 * np.sin(2.0 * math.pi * 1200.0 * t)
    sr_w = np.sin(2.0 * math.pi * f_r * t) + 0.5 * np.sin(2.0 * math.pi * 3.0 * f_r * t) + 0.4 * np.sin(2.0 * math.pi * 5.0 * f_r * t)
    wq = np.stack([sq, sq], axis=-1)
    wr = np.stack([sr_w, sr_w], axis=-1)
    mm_res = guards34b.evaluate_drive_matched_note_delta_v34b(wq, wr, [{"pitch_midi": 60, "onset_s": 0.05, "offset_s": 0.85}], sr=sr)
    assert mm_res["abstain_pitch_mismatch"] is True and mm_res["overdrive_detected"] is False, mm_res

    # 2b. Stereo pan invariance on asymmetric true-stereo dry note (L richer H3/H5 than R, pan=-0.6 vs pan=0.0 -> 0.0000 dB!)
    f64 = 440.0 * (2.0 ** ((64.0 - 69.0) / 12.0))
    env_p = np.exp(-t * 2.5) * (1.0 - np.exp(-t * 150.0))
    sL_a = (np.sin(2.0 * math.pi * f64 * t) + 0.45 * np.sin(2.0 * math.pi * 3.0 * f64 * t) + 0.25 * np.sin(2.0 * math.pi * 5.0 * f64 * t)) * env_p
    sR_a = (np.sin(2.0 * math.pi * f64 * t) + 0.10 * np.sin(2.0 * math.pi * 3.0 * f64 * t) + 0.05 * np.sin(2.0 * math.pi * 5.0 * f64 * t)) * env_p
    w_ctr = np.stack([sL_a, sR_a], axis=-1)
    gL_p = math.cos((-0.6 + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    gR_p = math.sin((-0.6 + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    w_pan = np.stack([sL_a * gL_p, sR_a * gR_p], axis=-1)
    pan_res = guards34b.evaluate_drive_matched_note_delta_v34b(w_pan, w_ctr, [{"pitch_midi": 64, "onset_s": 0.0, "offset_s": 0.9}], sr=sr)
    pan_harm_drift = max(abs(pan_res["delta_tilt_odd_db"]), abs(pan_res["delta_mid_db"]))
    assert pan_harm_drift < 1e-10 and (not pan_res["overdrive_detected"]), pan_res

    # 2c. Octave-down (-24 st) H1-missing bypass abstention proof
    f40 = 440.0 * (2.0 ** ((40.0 - 69.0) / 12.0))
    w_lo = np.stack([(np.sin(2.0 * math.pi * f40 * t) + 0.2 * np.sin(2.0 * math.pi * 2.0 * f40 * t)) * env_p] * 2, axis=-1)
    mm24_res = guards34b.evaluate_drive_matched_note_delta_v34b(w_ctr, w_lo, [{"pitch_midi": 40, "onset_s": 0.0, "offset_s": 0.9}], sr=sr)
    assert mm24_res["abstain_pitch_mismatch"] is True and mm24_res["overdrive_detected"] is False, mm24_res

    # 2d. Adversarial quiet-channel bleed rejection (`-30 dB` white noise in R on hard-panned dry A3 in L -> NO false OD!)
    rng_b = np.random.default_rng(34002)
    f57 = 220.0
    s_a3 = (np.sin(2.0 * math.pi * f57 * t) + 0.15 * np.sin(2.0 * math.pi * 2.0 * f57 * t)) * env_p
    bleed_r = rng_b.standard_normal(len(t))
    bleed_r = bleed_r * (math.sqrt(float(np.mean(s_a3 ** 2))) * (10.0 ** (-30.0 / 20.0)) / max(math.sqrt(float(np.mean(bleed_r ** 2))), 1e-12))
    w_hard_bleed = np.stack([s_a3, bleed_r], axis=-1)
    w_hard_clean = np.stack([s_a3, np.zeros_like(s_a3)], axis=-1)
    bleed_res = guards34b.evaluate_drive_matched_note_delta_v34b(w_hard_bleed, w_hard_clean, [{"pitch_midi": 57, "onset_s": 0.0, "offset_s": 0.9}], sr=sr)
    assert (not bleed_res["overdrive_detected"]) and abs(bleed_res["delta_tilt_odd_db"]) < 0.05, bleed_res

    # 3. Bus-comp acoustic sidecar exact `c^0`, `L<->R` & note attack-overshoot `c^0`/`L<->R`/`pan` invariance
    rng_t = np.random.default_rng(34001)
    t3 = np.arange(int(3.0 * sr), dtype=np.float64) / float(sr)
    env = np.where((t3 % 0.6) < 0.25, np.exp(-(t3 % 0.6) / 0.12), 0.05)
    w_dyn = np.stack([env * np.sin(2.0 * math.pi * 220.0 * t3), 0.6 * env * np.sin(2.0 * math.pi * 330.0 * t3) + 0.01 * rng_t.standard_normal(len(t3))], axis=-1)
    f_base = guards34b.compute_acoustic_dynamics_features(w_dyn, sr=sr)
    f_swap = guards34b.compute_acoustic_dynamics_features(w_dyn[:, ::-1], sr=sr)
    bc_lr_drift = max(abs(f_base[k] - f_swap[k]) for k in f_base)
    bc_c0_drift = 0.0
    for sc in (0.01, 50.0, 1e-4):
        fs = guards34b.compute_acoustic_dynamics_features(w_dyn * sc, sr=sr)
        bc_c0_drift = max(bc_c0_drift, max(abs(f_base[k] - fs[k]) for k in f_base))
    assert bc_lr_drift < 1e-10 and bc_c0_drift < 1e-10

    nt_atk = [{"pitch_midi": 57, "onset_s": 0.0 + 0.6 * k, "offset_s": 0.25 + 0.6 * k} for k in range(4)]
    w_dyn_pan = np.stack([w_dyn[:, 0] * gL_p, w_dyn[:, 1] * gR_p], axis=-1)
    atk_pan = guards34b.compute_note_attack_overshoot_delta_v34b(w_dyn_pan, w_dyn, nt_atk, sr=sr)
    atk_lr = guards34b.compute_note_attack_overshoot_delta_v34b(w_dyn[:, ::-1], w_dyn, nt_atk, sr=sr)
    atk_inv_drift = max(abs(atk_pan["delta_atk_overshoot_db"]), abs(atk_lr["delta_atk_overshoot_db"]))
    for sc_a in (0.01, 50.0, 1e-4, 1e-6):
        atk_c0 = guards34b.compute_note_attack_overshoot_delta_v34b(w_dyn * sc_a, w_dyn, nt_atk, sr=sr)
        assert atk_c0["valid"] and atk_c0["n_notes_used"] == atk_pan["n_notes_used"], (sc_a, atk_c0)
        atk_inv_drift = max(atk_inv_drift, abs(atk_c0["delta_atk_overshoot_db"]))
    assert atk_pan["valid"] and atk_inv_drift < 1e-10, (atk_pan, atk_lr, atk_inv_drift)

    return {
        "keys_88_empty_bins": int(n_empty),
        "synthetic_h3_max_err_db": round(float(max_h3_err), 4),
        "synthetic_harm_c0_max_drift_db": float(f"{max_c0_drift:.3e}"),
        "synthetic_harm_lr_max_drift_db": float(f"{max_lr_drift:.3e}"),
        "synthetic_harm_pan_max_drift_db": float(f"{pan_harm_drift:.3e}"),
        "quiet_channel_bleed_30db_rejected": bool((not bleed_res["overdrive_detected"]) and abs(bleed_res["delta_tilt_odd_db"]) < 0.05),
        "pitch_mismatch_abstain_verified": bool(mm_res["abstain_pitch_mismatch"] and not mm_res["overdrive_detected"]),
        "pitch_mismatch_minus24st_abstain_verified": bool(mm24_res["abstain_pitch_mismatch"] and not mm24_res["overdrive_detected"]),
        "pitch_mismatch_demo_d_odd_db": mm_res["delta_tilt_odd_db"],
        "pitch_mismatch_demo_d_mid_db": mm_res["delta_mid_db"],
        "bus_comp_sidecar_c0_max_drift_db": float(f"{bc_c0_drift:.3e}"),
        "bus_comp_sidecar_lr_max_drift_db": float(f"{bc_lr_drift:.3e}"),
        "bus_comp_note_atk_c0_1e6_lr_pan_max_drift_db": float(f"{atk_inv_drift:.3e}"),
        "all_selftests_pass": True,
    }


# =============================================================================
# 2. BLOCK A (`D-S34B-P1`): CLUSTERING SIGN-FLIP LOCALIZATION & `mix_idx 13`
# =============================================================================
def _build_paired_vst3_poly_midi21_108(val_bank: s3d.AnonVST3CacheBankAdj, seed: int = 41202) -> List[Dict[str, Any]]:
    """Exact replica of `Stage 3.4A` true 1-factor paired `seed=41202` `MIDI 21..108` poly mixes."""
    rng_p = np.random.default_rng(seed)
    for idx, aid in enumerate(val_bank.ids):
        rec = val_bank.presets[aid]
        sus_p, _, stac_p = val_bank.available_pitches_and_vels(aid)
        _ = s3d._sample_phrase_notes_adj(sus_p, rng_p, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
        _ = s3d._sample_phrase_notes_adj(sus_p, rng_p, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
        _ = float(rng_p.uniform(-0.6, 0.6)); _ = float(rng_p.uniform(-8.0, 4.0))
        w_pool = sus_p[len(sus_p) // 2 :] if (len(sus_p) >= 2 and idx % 2 == 0) else (sus_p[: max(1, len(sus_p) // 2)] if len(sus_p) >= 2 else sus_p)
        art = "stac" if (stac_p and idx % 3 == 1) else "sus"
        if art == "stac":
            w_pool = stac_p
        _ = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(w_pool, rng_p, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation=art))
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
            ok_p = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108)
            if not ok_p:
                ok_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok_p, rng_p, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
            gain_j = float(rng_p.uniform(-4.0, 3.0))
            if rms_s > 1e-6:
                ws = (ws * (0.11 / rms_s) * float(10.0 ** (gain_j / 20.0))).astype(np.float32)
            ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)] if bool(rec["intrinsic_dry"]) else "clean_dry"
            wf, im = s3d.apply_insert_fx_adj(ws, ic, rng_p, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            trks.append({"uid": aid, "notes": nt, "meta": rec, "ins_meta": im, "pan": round(float(pans[ti]), 4), "gain_db": round(gain_j, 2)})
        bc = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bc, rng_p, sr=SR_DEFAULT, split="eval")
        poly_out.append({"mix_idx": mi, "wav": wmix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm})
    return poly_out


def _build_sparse_stratum_2x3(
    val_bank: s3d.AnonVST3CacheBankAdj,
    preset_ids: Sequence[str],
    seed: int,
) -> List[Dict[str, Any]]:
    """Controlled `18`-mix `2 x 3` (`pan x fx`, `3` mixes/cell, `K in {2, 3}`, `4.4 s`, `MIDI 21..108`) on one stratum."""
    rng = np.random.default_rng(seed)
    mixes: List[Dict[str, Any]] = []
    cells = [
        ("tight", "dry"), ("tight", "wet_bus"), ("tight", "wet_insert_bus"),
        ("wide", "dry"), ("wide", "wet_bus"), ("wide", "wet_insert_bus"),
    ]
    for ci, (pan_m, fx_m) in enumerate(cells):
        for r in range(3):
            k_n = 2 if (r % 2 == 0) else 3
            chosen = [preset_ids[int(x)] for x in rng.choice(len(preset_ids), size=k_n, replace=False)]
            dur_m = 4.4
            pans = np.linspace(-0.18, 0.18, k_n) if pan_m == "tight" else np.linspace(-0.72, 0.72, k_n)
            rng.shuffle(pans)
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            gt_all: List[Dict[str, Any]] = []
            for ti, aid in enumerate(chosen):
                rec = val_bank.presets[aid]
                ok_p = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108)
                if not ok_p:
                    ok_p, _, _ = val_bank.available_pitches_and_vels(aid)
                nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok_p, rng, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
                rm = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    ws = (ws * (0.11 / rm)).astype(np.float32)
                if fx_m == "wet_insert_bus" and bool(rec["intrinsic_dry"]):
                    ic = INSERT_FX_CLASSES[1 + ((ci + r + ti) % (len(INSERT_FX_CLASSES) - 1))]
                    ws, _ = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
                buf += ws.astype(np.float64)
                for ev in nt:
                    e2 = dict(ev); e2["track_id"] = ti + 1
                    gt_all.append(e2)
            wmix = buf.astype(np.float32)
            if fx_m in ("wet_bus", "wet_insert_bus"):
                bc = "bus_reverb" if (r % 2 == 0) else "bus_reverb_comp"
                wmix, _ = s3d.apply_bus_fx_adj(wmix, bc, rng, sr=SR_DEFAULT, split="eval")
            gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
            mixes.append({"pan": pan_m, "fx": fx_m, "k_gt": k_n, "wav": wmix, "gt": gt_all})
    return mixes


def _sample_musical_role_phrase_from_pool(
    raw_pool: Sequence[int],
    role: str,
    rng: np.random.Generator,
    dur_s: float = 12.0,
    allowed_vels: Sequence[int] = (56, 80, 104, 124),
) -> List[Dict[str, Any]]:
    """Build realistic multi-bar beat-aligned musical phrasing (`12 s`) strictly from cached pitches (zero snapping!)."""
    pool = sorted({int(p) for p in raw_pool})
    if not pool:
        return []
    notes: List[Dict[str, Any]] = []
    beat_s = 0.50  # 120 BPM
    if role == "bass":
        # Idiomatic root/fifth/octave bass ostinato every 1-2 beats (steady low foundation, ~18-22 notes)
        t_cur = 0.15
        pat_idx = 0
        while t_cur < dur_s - 0.55:
            p = pool[pat_idx % len(pool)] if (pat_idx % 4 != 3) else pool[min(len(pool) - 1, (pat_idx + 1) % len(pool))]
            dur_n = beat_s * (1.5 if pat_idx % 3 == 0 else 0.85)
            off_s = min(dur_s - 0.12, t_cur + dur_n)
            vel = int(allowed_vels[int(rng.integers(max(0, len(allowed_vels) - 2), len(allowed_vels)))])
            notes.append({"pitch_midi": int(p), "onset_s": round(t_cur, 4), "offset_s": round(off_s, 4), "vel": vel, "articulation": "sus"})
            t_cur += beat_s * (1.5 if pat_idx % 3 == 0 else 1.0)
            pat_idx += 1
    elif role == "mid":
        # Idiomatic comping / arpeggiated mid-register harmonic accompaniment (~20-26 notes, clean rhythmic spacing)
        t_cur = 0.25
        bar = 0
        while t_cur < dur_s - 0.65:
            # Play 1-2 chord tones or short arpeggio per half-bar
            p_a = pool[bar % len(pool)]
            vel = int(allowed_vels[int(rng.integers(0, len(allowed_vels)))])
            off_a = min(dur_s - 0.12, t_cur + 0.65)
            notes.append({"pitch_midi": int(p_a), "onset_s": round(t_cur, 4), "offset_s": round(off_a, 4), "vel": vel, "articulation": "sus"})
            if len(pool) >= 2 and (bar % 2 == 0):
                p_b = pool[(bar + 1) % len(pool)]
                if p_b != p_a:
                    notes.append({"pitch_midi": int(p_b), "onset_s": round(t_cur + 0.25, 4), "offset_s": round(min(dur_s - 0.12, t_cur + 0.80), 4), "vel": vel, "articulation": "sus"})
            t_cur += beat_s * 1.5
            bar += 1
    else:
        # Idiomatic upper melodic phrasing with phrase rests (leaving musical space!)
        t_cur = 0.40
        step = 0
        while t_cur < dur_s - 0.55:
            if step % 5 == 4:
                t_cur += beat_s * 1.5
                step += 1
                continue
            p = pool[(step + (step // 3)) % len(pool)]
            dur_n = beat_s * (0.75 if step % 2 == 0 else 1.15)
            off_s = min(dur_s - 0.12, t_cur + dur_n)
            vel = int(allowed_vels[int(rng.integers(0, len(allowed_vels)))])
            notes.append({"pitch_midi": int(p), "onset_s": round(t_cur, 4), "offset_s": round(off_s, 4), "vel": vel, "articulation": "sus"})
            t_cur += beat_s * (0.85 if step % 2 == 0 else 1.25)
            step += 1
    notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return notes


def _build_musical_12s_vst3_suite(
    val_bank: s3d.AnonVST3CacheBankAdj,
    preset_ids: Sequence[str],
    seed: int,
) -> List[Dict[str, Any]]:
    """`16` realistic `12.0 s` multi-bar non-colliding register-separated VST3 mixes (`4` cells x `4` mixes, `MIDI 21..108`)."""
    rng = np.random.default_rng(seed)
    # Partition presets by role suitability (with fallbacks to any preset having pitches in that band)
    low_cands = [a for a in preset_ids if _vst3_sounding_ok_raw_pitches(val_bank, a, 28, 52)]
    mid_cands = [a for a in preset_ids if _vst3_sounding_ok_raw_pitches(val_bank, a, 48, 74)]
    hi_cands = [a for a in preset_ids if _vst3_sounding_ok_raw_pitches(val_bank, a, 64, 96)]
    # Prefer true bass roles for low, keys/guitar/pad for mid, lead/bell/keys for high
    low_pref = [a for a in low_cands if "bass" in str(val_bank.presets[a].get("acoustic_role_bucket", ""))] or low_cands
    mid_pref = [a for a in mid_cands if str(val_bank.presets[a].get("acoustic_role_bucket", "")) in ("piano_ep_keys", "guitar_pluck", "strings_pad", "organ_harpsi_keys")] or mid_cands
    hi_pref = [a for a in hi_cands if str(val_bank.presets[a].get("acoustic_role_bucket", "")) in ("synth_lead", "mallet_bell", "brass_reed", "guitar_pluck", "piano_ep_keys")] or hi_cands

    cells = [("tight", "dry"), ("tight", "wet_insert_bus"), ("wide", "dry"), ("wide", "wet_insert_bus")]
    mixes: List[Dict[str, Any]] = []
    dur_m = 12.0
    for ci, (pan_m, fx_m) in enumerate(cells):
        for r in range(4):
            k_n = 2 if (r % 2 == 0) else 3
            a_lo = low_pref[(ci * 4 + r) % len(low_pref)]
            mid_pool = [a for a in mid_pref if a != a_lo] or [a for a in mid_cands if a != a_lo]
            a_mid = mid_pool[(ci * 3 + r) % len(mid_pool)]
            role_specs = [("bass", a_lo, 28, 52), ("mid", a_mid, 52, 74)]
            if k_n == 3:
                hi_pool = [a for a in hi_pref if a not in (a_lo, a_mid)] or [a for a in hi_cands if a not in (a_lo, a_mid)]
                a_hi = hi_pool[(ci * 5 + r) % len(hi_pool)]
                role_specs.append(("lead", a_hi, 72, 96))
            pans = np.linspace(-0.18, 0.18, k_n) if pan_m == "tight" else np.linspace(-0.68, 0.68, k_n)
            rng.shuffle(pans)
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            gt_all: List[Dict[str, Any]] = []
            for ti, (role, aid, p_lo, p_hi) in enumerate(role_specs):
                rec = val_bank.presets[aid]
                ok_p = _vst3_sounding_ok_raw_pitches(val_bank, aid, p_lo, p_hi)
                if not ok_p:
                    ok_p = _vst3_sounding_ok_raw_pitches(val_bank, aid, 24, 108)
                raw_nt = _sample_musical_role_phrase_from_pool(ok_p, role, rng, dur_s=dur_m)
                nt = val_bank.to_sounding_notes(aid, raw_nt)
                ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
                rm = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    ws = (ws * (0.11 / rm)).astype(np.float32)
                if fx_m == "wet_insert_bus" and bool(rec["intrinsic_dry"]):
                    ic = INSERT_FX_CLASSES[1 + ((ci + r + ti) % (len(INSERT_FX_CLASSES) - 1))]
                    ws, _ = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
                buf += ws.astype(np.float64)
                for ev in nt:
                    e2 = dict(ev); e2["track_id"] = ti + 1
                    gt_all.append(e2)
            wmix = buf.astype(np.float32)
            if fx_m == "wet_insert_bus":
                bc = "bus_reverb" if (r % 2 == 0) else "bus_reverb_comp"
                wmix, _ = s3d.apply_bus_fx_adj(wmix, bc, rng, sr=SR_DEFAULT, split="eval")
            gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
            mixes.append({"pan": pan_m, "fx": fx_m, "k_gt": k_n, "wav": wmix, "gt": gt_all})
    return mixes


def _build_musical_12s_sf2_suite(tm_bank: s3d.SF2Step3BankAdj, seed: int) -> List[Dict[str, Any]]:
    """`16` realistic `12.0 s` multi-bar register-separated `TimGM6mb` SF2 arrangements (`4` cells x `4` mixes)."""
    rng = np.random.default_rng(seed)
    bass_p = [p for p in tm_bank.progs if 32 <= int(p) <= 39]
    mid_p = [p for p in tm_bank.progs if (0 <= int(p) <= 7) or (24 <= int(p) <= 31)]
    hi_p = [p for p in tm_bank.progs if (40 <= int(p) <= 47) or (56 <= int(p) <= 79)]
    cells = [("tight", "dry"), ("tight", "wet_insert_bus"), ("wide", "dry"), ("wide", "wet_insert_bus")]
    scales = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
    mixes: List[Dict[str, Any]] = []
    dur_m = 12.0
    for ci, (pan_m, fx_m) in enumerate(cells):
        for r in range(4):
            k_n = 2 if (r % 2 == 0) else 3
            root = int(rng.integers(0, 12))
            sc = scales[(ci + r) % len(scales)]
            p_b = bass_p[(ci * 4 + r) % len(bass_p)]
            p_m = mid_p[(ci * 5 + r) % len(mid_p)]
            p_h = hi_p[(ci * 3 + r) % len(hi_p)]
            bass_pool = [36 + root + d for d in (0, 5, 7, 12) if 28 <= 36 + root + d <= 54]
            mid_pool = [52 + root + d for d in sc if 50 <= 52 + root + d <= 72]
            hi_pool = [68 + root + d for d in sc if 68 <= 68 + root + d <= 88]
            specs = [("bass", p_b, bass_pool), ("mid", p_m, mid_pool)]
            if k_n == 3:
                specs.append(("lead", p_h, hi_pool))
            pans = np.linspace(-0.18, 0.18, k_n) if pan_m == "tight" else np.linspace(-0.68, 0.68, k_n)
            rng.shuffle(pans)
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            gt_all: List[Dict[str, Any]] = []
            for ti, (role, prog, pool) in enumerate(specs):
                nt = _sample_musical_role_phrase_from_pool(pool, role, rng, dur_s=dur_m, allowed_vels=(64, 84, 102, 118))
                ws = tm_bank.render_track_phrase(prog, nt, dur_s=dur_m, pan=float(pans[ti]))
                rm = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    ws = (ws * (0.11 / rm)).astype(np.float32)
                if fx_m == "wet_insert_bus":
                    ic = INSERT_FX_CLASSES[1 + ((ci + r + ti) % (len(INSERT_FX_CLASSES) - 1))]
                    ws, _ = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
                buf += ws.astype(np.float64)
                for ev in nt:
                    e2 = dict(ev); e2["track_id"] = ti + 1
                    gt_all.append(e2)
            wmix = buf.astype(np.float32)
            if fx_m == "wet_insert_bus":
                bc = "bus_reverb" if (r % 2 == 0) else "bus_reverb_comp"
                wmix, _ = s3d.apply_bus_fx_adj(wmix, bc, rng, sr=SR_DEFAULT, split="eval")
            gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
            mixes.append({"pan": pan_m, "fx": fx_m, "k_gt": k_n, "wav": wmix, "gt": gt_all})
    return mixes


def _eval_clustering_suite(mixes: Sequence[Dict[str, Any]], bridge: bridge_mod.HybridB4Step3Bridge) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for m in mixes:
        ee = _extract_event_embeddings(m["wav"], bridge, sr=SR_DEFAULT)
        sc_b4 = _score_events_vs_gt(m["gt"], ee["b4_events"], m["k_gt"])
        sc_v8 = _score_events_vs_gt(m["gt"], ee["v8_events"], m["k_gt"])
        b4_w, _, b4_mg = _esym_within_between(m["gt"], ee["b4_events"], ee["b4_e_sym"], sc_b4["pairs"])
        v8_w, _, v8_mg = _esym_within_between(m["gt"], ee["v8_events"], ee["v8_e_sym"], sc_v8["pairs"])
        rows.append({
            "pan": m.get("pan", "all"), "fx": m.get("fx", "all"), "k_gt": m["k_gt"],
            "b4_m50": sc_b4["m50"], "v8_m50": sc_v8["m50"],
            "b4_off50": sc_b4["off50"], "v8_off50": sc_v8["off50"],
            "b4_track_f1": sc_b4["track_f1"], "v8_track_f1": sc_v8["track_f1"],
            "b4_ari": sc_b4["ari"], "v8_ari": sc_v8["ari"],
            "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
            "b4_exact_k": sc_b4["exact_k"], "v8_exact_k": sc_v8["exact_k"],
            "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
            "b4_esym_w": b4_w, "v8_esym_w": v8_w, "b4_esym_m": b4_mg, "v8_esym_m": v8_mg,
        })
    out: Dict[str, Any] = {"overall": _agg_clustering_rows(rows)}
    pans = sorted({r["pan"] for r in rows})
    if len(pans) > 1:
        out["by_pan"] = {p: _agg_clustering_rows([r for r in rows if r["pan"] == p]) for p in pans}
    fxs = sorted({r["fx"] for r in rows})
    if len(fxs) > 1:
        out["by_fx"] = {f: _agg_clustering_rows([r for r in rows if r["fx"] == f]) for f in fxs}
    if len(pans) > 1 and len(fxs) > 1:
        out["by_cell"] = {
            f"{p}__{f}": _agg_clustering_rows([r for r in rows if r["pan"] == p and r["fx"] == f])
            for p in pans for f in fxs if any(r["pan"] == p and r["fx"] == f for r in rows)
        }
    return out


def run_block_a(
    bridge: bridge_mod.HybridB4Step3Bridge,
    val_bank: s3d.AnonVST3CacheBankAdj,
    tm_bank: s3d.SF2Step3BankAdj,
) -> Dict[str, Any]:
    print("[STAGE3.4B-A] Block A: Clustering sign-flip localization (H-Flip-1 vs H-Flip-2 + mix_idx 13 root cause)...", flush=True)
    seen_ids = [a for a in val_bank.ids if val_bank.presets[a].get("val_stratum") == "seen_engine_disjoint_subbank"]
    unseen_ids = [a for a in val_bank.ids if val_bank.presets[a].get("val_stratum") == "unseen_engine"]
    assert len(seen_ids) == 49 and len(unseen_ids) == 20

    # --- A1: Forensic root-cause of `mix_idx 13` / `mix_idx 21` + stratum split of `OfflineVal_VST3_69_Paired_MIDI21_108` ---
    paired_poly = _build_paired_vst3_poly_midi21_108(val_bank, seed=41202)
    flipped_forensics: List[Dict[str, Any]] = []
    seen_mix_rows: List[Dict[str, Any]] = []
    unseen_mix_rows: List[Dict[str, Any]] = []
    for m in paired_poly:
        mi = int(m["mix_idx"])
        gt_all = []
        for ti, t in enumerate(m["tracks"]):
            for ev in t["notes"]:
                e2 = dict(ev); e2["track_id"] = ti + 1
                gt_all.append(e2)
        gt_all.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["track_id"]))
        ee = _extract_event_embeddings(m["wav"], bridge, sr=SR_DEFAULT)
        sc_b4 = _score_events_vs_gt(gt_all, ee["b4_events"], len(m["tracks"]))
        sc_v8 = _score_events_vs_gt(gt_all, ee["v8_events"], len(m["tracks"]))
        b4_w, b4_b, b4_mg = _esym_within_between(gt_all, ee["b4_events"], ee["b4_e_sym"], sc_b4["pairs"])
        v8_w, v8_b, v8_mg = _esym_within_between(gt_all, ee["v8_events"], ee["v8_e_sym"], sc_v8["pairs"])

        has_unseen = any(t["meta"].get("val_stratum") == "unseen_engine" for t in m["tracks"])
        row = {
            "pan": "all", "fx": "all", "k_gt": len(m["tracks"]),
            "b4_m50": sc_b4["m50"], "v8_m50": sc_v8["m50"],
            "b4_off50": sc_b4["off50"], "v8_off50": sc_v8["off50"],
            "b4_track_f1": sc_b4["track_f1"], "v8_track_f1": sc_v8["track_f1"],
            "b4_ari": sc_b4["ari"], "v8_ari": sc_v8["ari"],
            "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
            "b4_exact_k": sc_b4["exact_k"], "v8_exact_k": sc_v8["exact_k"],
            "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
            "b4_esym_w": b4_w, "v8_esym_w": v8_w, "b4_esym_m": b4_mg, "v8_esym_m": v8_mg,
        }
        if has_unseen:
            unseen_mix_rows.append(row)
        else:
            seen_mix_rows.append(row)

        if mi in (1, 11, 13, 21):
            # Compute pitch-overlap & onset collisions between tracks
            t_info = []
            for ti, t in enumerate(m["tracks"]):
                ps = [int(n["pitch_midi"]) for n in t["notes"]]
                t_info.append({
                    "track_id": ti + 1,
                    "uid": t["uid"],
                    "val_stratum": t["meta"].get("val_stratum"),
                    "role": t["meta"].get("acoustic_role_bucket"),
                    "transpose_est": int(t["meta"].get("transpose_semitones_est", 0) or 0),
                    "intrinsic_dry": bool(t["meta"].get("intrinsic_dry", False)),
                    "pan": t["pan"],
                    "gain_db": t["gain_db"],
                    "insert_class": t["ins_meta"]["insert_class"],
                    "pitch_range": [min(ps), max(ps)],
                    "pitches": sorted(set(ps)),
                })
            # Check exact pairwise cosine matrix on matched B4 vs v8 notes for mix_idx 13 & 21
            flipped_forensics.append({
                "mix_idx": mi,
                "k_gt": len(m["tracks"]),
                "bus_class": m["bus_meta"]["bus_class"],
                "tracks": t_info,
                "b4": {
                    "m50": round(sc_b4["m50"], 4), "ari": round(sc_b4["ari"], 4) if sc_b4["ari"] is not None else None,
                    "k_hat": sc_b4["k_hat"], "n_gt": sc_b4["n_gt"], "n_pred": sc_b4["n_pred"], "n_pairs": sc_b4["n_pairs"],
                    "esym_within": round(b4_w, 4) if b4_w is not None else None,
                    "esym_between": round(b4_b, 4) if b4_b is not None else None,
                    "esym_margin": round(b4_mg, 4) if b4_mg is not None else None,
                    "cl_confusion": sc_b4["cl_confusion"],
                },
                "v8": {
                    "m50": round(sc_v8["m50"], 4), "ari": round(sc_v8["ari"], 4) if sc_v8["ari"] is not None else None,
                    "k_hat": sc_v8["k_hat"], "n_gt": sc_v8["n_gt"], "n_pred": sc_v8["n_pred"], "n_pairs": sc_v8["n_pairs"],
                    "esym_within": round(v8_w, 4) if v8_w is not None else None,
                    "esym_between": round(v8_b, 4) if v8_b is not None else None,
                    "esym_margin": round(v8_mg, 4) if v8_mg is not None else None,
                    "cl_confusion": sc_v8["cl_confusion"],
                },
            })

    # --- A2 (`H-Flip-1`): Pure Seen-Engine (49) vs Pure Unseen-Engine (20) Sparse 4.4 s 2x3 Matrix ---
    print("[STAGE3.4B-A2] Running H-Flip-1 pure seen-engine vs pure unseen-engine 4.4 s 2x3...", flush=True)
    sparse_seen = _eval_clustering_suite(_build_sparse_stratum_2x3(val_bank, seen_ids, seed=44101), bridge)
    sparse_unseen = _eval_clustering_suite(_build_sparse_stratum_2x3(val_bank, unseen_ids, seed=44102), bridge)

    # --- A3 (`H-Flip-2`): Realistic Multi-Bar 12.0 s Musical-Voicing Suites + LongSong60s + CoPan/SingleTrk ---
    print("[STAGE3.4B-A3] Running H-Flip-2 realistic 12.0 s musical-voicing suites (VST3 unseen, VST3 seen, TimGM6mb)...", flush=True)
    mus12_unseen = _eval_clustering_suite(_build_musical_12s_vst3_suite(val_bank, unseen_ids, seed=44201), bridge)
    mus12_seen = _eval_clustering_suite(_build_musical_12s_vst3_suite(val_bank, seen_ids, seed=44202), bridge)
    mus12_sf2 = _eval_clustering_suite(_build_musical_12s_sf2_suite(tm_bank, seed=44203), bridge)

    print("[STAGE3.4B-A3] Running Offline_CoPan_SingleTrk_01_12 & Offline_LongSong60s_01_04 (offline_suites_v8)...", flush=True)
    sf2_tim = sfl.SF2Bank(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA)
    copan_items = suites_v8.build_offline_copan_singletrk_suite(sf2_tim)
    copan_rows, single2h_rows = [], []
    for item in copan_items:
        ee = _extract_event_embeddings(item["wav"], bridge, sr=SR_DEFAULT)
        sc_b4 = _score_events_vs_gt(item["gt"], ee["b4_events"], item["k_gt"])
        sc_v8 = _score_events_vs_gt(item["gt"], ee["v8_events"], item["k_gt"])
        b4_w, _, b4_mg = _esym_within_between(item["gt"], ee["b4_events"], ee["b4_e_sym"], sc_b4["pairs"])
        v8_w, _, v8_mg = _esym_within_between(item["gt"], ee["v8_events"], ee["v8_e_sym"], sc_v8["pairs"])
        r = {
            "pan": "all", "fx": "all", "k_gt": item["k_gt"],
            "b4_m50": sc_b4["m50"], "v8_m50": sc_v8["m50"],
            "b4_off50": sc_b4["off50"], "v8_off50": sc_v8["off50"],
            "b4_track_f1": sc_b4["track_f1"], "v8_track_f1": sc_v8["track_f1"],
            "b4_ari": sc_b4["ari"], "v8_ari": sc_v8["ari"],
            "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
            "b4_exact_k": sc_b4["exact_k"], "v8_exact_k": sc_v8["exact_k"],
            "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
            "b4_esym_w": b4_w, "v8_esym_w": v8_w, "b4_esym_m": b4_mg, "v8_esym_m": v8_mg,
        }
        if item["meta"]["control_type"] == "copan_2trk":
            copan_rows.append(r)
        else:
            single2h_rows.append(r)

    ls60_items = suites_v8.build_offline_long_song_60s_suite(sf2_tim)
    ls60_rows: List[Dict[str, Any]] = []
    ls60_per_clip: List[Dict[str, Any]] = []
    for item in ls60_items:
        ee = _extract_event_embeddings(item["wav"], bridge, sr=SR_DEFAULT)
        sc_b4 = _score_events_vs_gt(item["gt"], ee["b4_events"], item["k_gt"])
        sc_v8 = _score_events_vs_gt(item["gt"], ee["v8_events"], item["k_gt"])
        ls60_rows.append({
            "pan": "all", "fx": "all", "k_gt": item["k_gt"],
            "b4_m50": sc_b4["m50"], "v8_m50": sc_v8["m50"],
            "b4_off50": sc_b4["off50"], "v8_off50": sc_v8["off50"],
            "b4_track_f1": sc_b4["track_f1"], "v8_track_f1": sc_v8["track_f1"],
            "b4_ari": sc_b4["ari"], "v8_ari": sc_v8["ari"],
            "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
            "b4_exact_k": sc_b4["exact_k"], "v8_exact_k": sc_v8["exact_k"],
            "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
            "b4_esym_w": None, "v8_esym_w": None, "b4_esym_m": None, "v8_esym_m": None,
        })
        ls60_per_clip.append({
            "clip_id": item["clip_id"],
            "fx_mode": item["meta"]["fx_mode"],
            "b4_m50": round(sc_b4["m50"], 4), "v8_m50": round(sc_v8["m50"], 4),
            "b4_ari": round(sc_b4["ari"], 4) if sc_b4["ari"] is not None else None,
            "v8_ari": round(sc_v8["ari"], 4) if sc_v8["ari"] is not None else None,
            "b4_k_hat": sc_b4["k_hat"], "v8_k_hat": sc_v8["k_hat"],
            "b4_idsw": sc_b4["id_switches"], "v8_idsw": sc_v8["id_switches"],
        })

    return {
        "g06_dev_blocked_by_unmodified_og126": True,
        "stratum_counts": {"seen_engine_disjoint_subbank": len(seen_ids), "unseen_engine": len(unseen_ids)},
        "a1_paired_midi21_108_by_mix_stratum": {
            "pure_seen_engine_mixes": _agg_clustering_rows(seen_mix_rows),
            "contains_unseen_engine_mixes": _agg_clustering_rows(unseen_mix_rows),
        },
        "a1_flipped_mixes_root_cause": flipped_forensics,
        "a2_h_flip1_sparse_4s_seen_engine": sparse_seen,
        "a2_h_flip1_sparse_4s_unseen_engine": sparse_unseen,
        "a3_h_flip2_musical_12s_vst3_unseen": mus12_unseen,
        "a3_h_flip2_musical_12s_vst3_seen": mus12_seen,
        "a3_h_flip2_musical_12s_timgm6mb": mus12_sf2,
        "a3_offline_copan_2trk_6": _agg_clustering_rows(copan_rows),
        "a3_offline_single_2hand_6": _agg_clustering_rows(single2h_rows),
        "a3_offline_longsong60s_4": {
            "summary": _agg_clustering_rows(ls60_rows),
            "per_clip": ls60_per_clip,
        },
    }


# =============================================================================
# 3. BLOCK B (`D-S34B-P2`): TRUE PART-B `K = 1` ISOLATED-STEM RETRIEVAL PARITY
# =============================================================================
def _build_paired_vst3_solo_wet_midi21_108(val_bank: s3d.AnonVST3CacheBankAdj, seed: int = 41202) -> List[Dict[str, Any]]:
    """True 1-factor paired `K = 1` solo wet queries (`69` VST3 stems, identical `seed=41202` FX, ONLY `MIDI 21..108`)."""
    rng = np.random.default_rng(seed)
    wet_out: List[Dict[str, Any]] = []
    for idx, aid in enumerate(val_bank.ids):
        rec = val_bank.presets[aid]
        sus_p, _, stac_p = val_bank.available_pitches_and_vels(aid)
        _ = s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
        _ = s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
        _ = float(rng.uniform(-0.6, 0.6)); _ = float(rng.uniform(-8.0, 4.0))

        # Restrict candidate pitch pool strictly to sounding `MIDI 21..108`!
        ok_sus = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108, sus_p) or list(sus_p)
        ok_stac = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108, stac_p) if stac_p else []
        w_pool = ok_sus[len(ok_sus) // 2 :] if (len(ok_sus) >= 2 and idx % 2 == 0) else (ok_sus[: max(1, len(ok_sus) // 2)] if len(ok_sus) >= 2 else ok_sus)
        art = "stac" if (ok_stac and idx % 3 == 1) else "sus"
        if art == "stac":
            w_pool = ok_stac
        nt_w = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(w_pool, rng, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation=art))
        pan_w = float(rng.uniform(-0.7, 0.7))
        gdb_w = float(rng.uniform(-6.0, 4.0))
        w0 = val_bank.render_track_phrase(aid, nt_w, dur_s=3.6, pan=pan_w, gain_db=gdb_w, articulation=art)
        if bool(rec["intrinsic_dry"]):
            ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
            bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        else:
            ins_c = "clean_dry"; bus_c = "bus_comp" if (idx % 2 == 0) else "bus_reverb"
        wi, im = s3d.apply_insert_fx_adj(w0, ins_c, rng, sr=SR_DEFAULT, split="eval")
        wb, bm = s3d.apply_bus_fx_adj(wi, bus_c, rng, sr=SR_DEFAULT, split="eval")
        wet_out.append({
            "uid": aid, "wav": wb, "notes": nt_w, "meta": rec, "ins_meta": im, "bus_meta": bm,
            "val_stratum": rec.get("val_stratum", "unknown"),
        })
    return wet_out


def _eval_k1_solo_retrieval(
    bridge: bridge_mod.HybridB4Step3Bridge,
    catalog: Sequence[Dict[str, Any]],
    wet_q: Sequence[Dict[str, Any]],
    label: str,
    stratum_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score `K = 1` isolated-stem `solo_wet_to_dry` retrieval (`Oracle-GT` vs `pred_v8` vs `pred_b4`, merged + largest-cluster)."""
    with torch.no_grad():
        c_embs, c_uids = [], []
        for c in catalog:
            b = bridge.extract_step3_bundle(c["wav"])
            o = bridge.fac.forward_step3_on_tracks(b, [c["notes"]])
            c_embs.append(o["e_timbre_dry"][0].cpu().numpy())
            c_uids.append(c["uid"])
        C_mat = np.stack(c_embs, axis=0)
        u2i = {u: i for i, u in enumerate(c_uids)}

        def _largest_cluster(evs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not evs:
                return []
            cl: Dict[int, List[Dict[str, Any]]] = {}
            for e in evs:
                cl.setdefault(int(e.get("track_id", 1)), []).append(dict(e))
            return max(cl.values(), key=len)

        rows: List[Dict[str, Any]] = []
        emb_ora, emb_v8, emb_b4, emb_b4_lc = [], [], [], []
        uids_all: List[str] = []
        v8_empty = 0; b4_empty = 0; v8_oversplit = 0; b4_oversplit = 0

        for q in wet_q:
            wav = q["wav"]; gt_n = q["notes"]; uid = q["uid"]
            b = bridge.extract_step3_bundle(wav)
            ev_b4 = bridge.transcribe_b4(wav, sr=SR_DEFAULT)["events"]
            ev_v8_flat = _decode_v8_from_bundle(b, float(wav.shape[0]) / float(SR_DEFAULT))
            if not ev_b4:
                b4_empty += 1
            if not ev_v8_flat:
                v8_empty += 1
            k_b4 = len({int(e.get("track_id", 1)) for e in ev_b4}) if ev_b4 else 0
            k_v8 = len({int(e.get("track_id", 1)) for e in ev_v8_flat}) if ev_v8_flat else 0
            if k_b4 > 1:
                b4_oversplit += 1
            if k_v8 > 1:
                v8_oversplit += 1

            # K = 1 separated stem: all notes belong to this single stem (fallback to 1 dummy empty -> zero emb handled by fac)
            # In Part B, if a stem has 0 decoded notes, fallback to whole-clip midpoint note or empty list handled cleanly
            n_b4_m = list(ev_b4) if ev_b4 else [{"pitch_midi": 60, "onset_s": 0.1, "offset_s": max(0.5, wav.shape[0] / SR_DEFAULT - 0.1)}]
            n_v8_m = list(ev_v8_flat) if ev_v8_flat else [{"pitch_midi": 60, "onset_s": 0.1, "offset_s": max(0.5, wav.shape[0] / SR_DEFAULT - 0.1)}]
            n_b4_lc = _largest_cluster(ev_b4) if ev_b4 else n_b4_m

            eo = bridge.fac.forward_step3_on_tracks(b, [gt_n])["e_timbre_dry"][0].cpu().numpy()
            ev = bridge.fac.forward_step3_on_tracks(b, [n_v8_m])["e_timbre_dry"][0].cpu().numpy()
            eb = bridge.fac.forward_step3_on_tracks(b, [n_b4_m])["e_timbre_dry"][0].cpu().numpy()
            eb_lc = bridge.fac.forward_step3_on_tracks(b, [n_b4_lc])["e_timbre_dry"][0].cpu().numpy()

            emb_ora.append(eo); emb_v8.append(ev); emb_b4.append(eb); emb_b4_lc.append(eb_lc)
            uids_all.append(uid)

            m50_v8, _, _ = _greedy_match_f1(list(gt_n), list(ev_v8_flat), 0.050, False)
            m50_b4, _, _ = _greedy_match_f1(list(gt_n), list(ev_b4), 0.050, False)
            gi = u2i[uid]
            h_o = int(int(np.argmax(np.matmul(C_mat, eo))) == gi)
            h_v = int(int(np.argmax(np.matmul(C_mat, ev))) == gi)
            h_b = int(int(np.argmax(np.matmul(C_mat, eb))) == gi)
            ps = [int(n["pitch_midi"]) for n in gt_n]
            rows.append({
                "uid": uid,
                "stratum": stratum_fn(q) if stratum_fn is not None else "all",
                "pitch_range": [min(ps), max(ps)] if ps else [0, 0],
                "has_sub21": bool(ps and min(ps) < 21),
                "has_lt29": bool(ps and min(ps) < 29),
                "ora_top1": h_o, "v8_top1": h_v, "b4_top1": h_b,
                "m50_v8": round(float(m50_v8), 4), "m50_b4": round(float(m50_b4), 4),
                "k_hat_v8": int(k_v8), "k_hat_b4": int(k_b4),
                "n_pred_v8": len(ev_v8_flat), "n_pred_b4": len(ev_b4),
            })

        sc_o = gate_v10._score_retrieval(emb_ora, uids_all, C_mat, u2i)
        sc_v = gate_v10._score_retrieval(emb_v8, uids_all, C_mat, u2i)
        sc_b = gate_v10._score_retrieval(emb_b4, uids_all, C_mat, u2i)
        sc_blc = gate_v10._score_retrieval(emb_b4_lc, uids_all, C_mat, u2i)
        b4_w = sum(1 for r in rows if r["b4_top1"] == 1 and r["v8_top1"] == 0)
        v8_w = sum(1 for r in rows if r["v8_top1"] == 1 and r["b4_top1"] == 0)
        ties = len(rows) - b4_w - v8_w

        out: Dict[str, Any] = {
            "bank": label,
            "n_catalog": len(c_uids),
            "n_queries": len(rows),
            "solo_oracle_gt": sc_o,
            "solo_pred_v8_merged": sc_v,
            "solo_pred_b4_merged": sc_b,
            "solo_pred_b4_largest_cluster": sc_blc,
            "b4_minus_v8_top1": round(sc_b["top1"] - sc_v["top1"], 4),
            "b4_minus_v8_top5": round(sc_b["top5"] - sc_v["top5"], 4),
            "b4_minus_v8_mrr": round(sc_b["mrr"] - sc_v["mrr"], 4),
            "b4_minus_oracle_top1": round(sc_b["top1"] - sc_o["top1"], 4),
            "mcnemar_b4_vs_v8": _mcnemar_exact(b4_w, v8_w, ties),
            "transcription_diag": {
                "v8_m50": round(float(np.mean([r["m50_v8"] for r in rows])), 4),
                "b4_m50": round(float(np.mean([r["m50_b4"] for r in rows])), 4),
                "v8_empty_clips": int(v8_empty),
                "b4_empty_clips": int(b4_empty),
                "v8_oversplit_kge2": int(v8_oversplit),
                "b4_oversplit_kge2": int(b4_oversplit),
                "n_queries_with_sub21": int(sum(1 for r in rows if r["has_sub21"])),
                "n_queries_with_lt29": int(sum(1 for r in rows if r["has_lt29"])),
            },
            "flipped_stems_b4_vs_v8": [r for r in rows if r["b4_top1"] != r["v8_top1"]],
        }
        strata = sorted({r["stratum"] for r in rows})
        if len(strata) > 1:
            by_s: Dict[str, Any] = {}
            for st in strata:
                idxs = [i for i, r in enumerate(rows) if r["stratum"] == st]
                s_o = gate_v10._score_retrieval([emb_ora[i] for i in idxs], [uids_all[i] for i in idxs], C_mat, u2i)
                s_v = gate_v10._score_retrieval([emb_v8[i] for i in idxs], [uids_all[i] for i in idxs], C_mat, u2i)
                s_b = gate_v10._score_retrieval([emb_b4[i] for i in idxs], [uids_all[i] for i in idxs], C_mat, u2i)
                by_s[st] = {
                    "n": len(idxs),
                    "oracle_top1": s_o["top1"], "v8_top1": s_v["top1"], "b4_top1": s_b["top1"],
                    "b4_minus_v8_top1": round(s_b["top1"] - s_v["top1"], 4),
                    "v8_m50": round(float(np.mean([rows[i]["m50_v8"] for i in idxs])), 4),
                    "b4_m50": round(float(np.mean([rows[i]["m50_b4"] for i in idxs])), 4),
                }
            out["by_stratum"] = by_s
        return out


def run_block_b(
    bridge: bridge_mod.HybridB4Step3Bridge,
    val_bank: s3d.AnonVST3CacheBankAdj,
    tm_bank: s3d.SF2Step3BankAdj,
    vst_fix: Dict[str, Any],
    tm_fix: Dict[str, Any],
    urmp_fix: Dict[str, Any],
) -> Dict[str, Any]:
    print("[STAGE3.4B-B] Block B: True Part-B K=1 isolated-stem wet-to-dry retrieval parity + vst3_ret_iso diagnosis...", flush=True)
    ret_tm_k1 = _eval_k1_solo_retrieval(bridge, tm_fix["catalog"], tm_fix["wet_q"], "TimGM6mb_100_K1_Solo")
    ret_vst_unfilt_k1 = _eval_k1_solo_retrieval(
        bridge, vst_fix["catalog"], vst_fix["wet_q"], "OfflineVal_VST3_69_K1_Solo_Unfiltered",
        stratum_fn=lambda q: val_bank.presets[q["uid"]].get("val_stratum", "unknown"),
    )
    vst21_wet_q = _build_paired_vst3_solo_wet_midi21_108(val_bank, seed=41202)
    ret_vst21_k1 = _eval_k1_solo_retrieval(
        bridge, vst_fix["catalog"], vst21_wet_q, "OfflineVal_VST3_69_K1_Solo_Paired_MIDI21_108",
        stratum_fn=lambda q: val_bank.presets[q["uid"]].get("val_stratum", "unknown"),
    )
    ret_urmp_k1 = _eval_k1_solo_retrieval(bridge, urmp_fix["catalog"], urmp_fix["wet_q"], "URMP_38_44_K1_Solo")

    # --- Direct forensic diagnosis of `Stage 3.4A`'s `vst3_ret_iso_top1_acc = 0.1875` vs `K = 2` `0.3125` ---
    print("[STAGE3.4B-B] Diagnosing Stage 3.4A bright-dry VST3 `vst3_ret_iso_top1_acc = 0.1875` vs `K=2 0.3125`...", flush=True)
    with torch.no_grad():
        c_embs, c_uids = [], []
        for c in vst_fix["catalog"]:
            b = bridge.extract_step3_bundle(c["wav"])
            o = bridge.fac.forward_step3_on_tracks(b, [c["notes"]])
            c_embs.append(o["e_timbre_dry"][0].cpu().numpy())
            c_uids.append(c["uid"])
        C_vst = np.stack(c_embs, axis=0)
        u2i = {u: i for i, u in enumerate(c_uids)}

        # Reconstruct exact 8 K=2 (16 VST3 tracks) bright-dry nulls from Stage 3.4A (`seed = 43501`)
        rng_null = np.random.default_rng(43501)
        # Advance through SF2 nulls identically to Stage 3.4A (`8` K=2 SF2 mixes)
        bright_sf2 = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
        if len(bright_sf2) < 8:
            bright_sf2 = [p for p in tm_bank.progs if comp_v10._gm_family_name(p) in ("guitar_pluck", "piano_keys", "brass_wind", "mallet_bell")][:16]
        for i in range(8):
            p1 = bright_sf2[(2 * i) % len(bright_sf2)]
            p2 = bright_sf2[(2 * i + 1) % len(bright_sf2)]
            lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
            lo2, hi2 = _idiomatic_sf2_range(p2, tm_bank.meta[p2])
            _ = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_null, dur_s=3.8, n_notes=6, vel_mode="realistic")
            _ = s3d._sample_phrase_notes_adj(list(range(lo2, hi2 + 1)), rng_null, dur_s=3.8, n_notes=6, vel_mode="realistic")

        dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
        dry_vids.sort(key=lambda a: _vst3_hf_ratio(val_bank.presets[a]) + _vst3_stac_rt60(val_bank.presets[a]), reverse=True)

        iso_diag_rows: List[Dict[str, Any]] = []
        for i in range(8):
            a1 = dry_vids[(2 * i) % len(dry_vids)]
            a2 = dry_vids[(2 * i + 1) % len(dry_vids)]
            s1, _, _ = val_bank.available_pitches_and_vels(a1)
            s2, _, _ = val_bank.available_pitches_and_vels(a2)
            n1 = val_bank.to_sounding_notes(a1, s3d._sample_phrase_notes_adj(s1, rng_null, dur_s=3.8, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            n2 = val_bank.to_sounding_notes(a2, s3d._sample_phrase_notes_adj(s2, rng_null, dur_s=3.8, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w1 = val_bank.render_track_phrase(a1, n1, dur_s=3.8, pan=-0.6)
            w2 = val_bank.render_track_phrase(a2, n2, dur_s=3.8, pan=+0.6)
            for idx_w, ww in ((0, w1), (1, w2)):
                rm = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    if idx_w == 0:
                        w1 = (ww * (0.11 / rm)).astype(np.float32)
                    else:
                        w2 = (ww * (0.11 / rm)).astype(np.float32)
            wmix = (w1 + w2).astype(np.float32)
            b_mix = bridge.extract_step3_bundle(wmix)
            o_mix = bridge.fac.forward_step3_on_tracks(b_mix, [n1, n2])

            for ti, (aid, nt, w_iso) in enumerate(((a1, n1, w1), (a2, n2, w2))):
                gi = u2i[aid]
                h_k2_ora = int(int(np.argmax(np.matmul(C_vst, o_mix["e_timbre_dry"][ti].cpu().numpy()))) == gi)
                b_iso = bridge.extract_step3_bundle(w_iso)
                o_iso_ora = bridge.fac.forward_step3_on_tracks(b_iso, [nt])
                h_iso_ora = int(int(np.argmax(np.matmul(C_vst, o_iso_ora["e_timbre_dry"][0].cpu().numpy()))) == gi)

                ev_b4 = bridge.transcribe_b4(w_iso, sr=SR_DEFAULT)["events"]
                nt_b4 = ev_b4 if len(ev_b4) >= 3 else nt
                o_iso_b4 = bridge.fac.forward_step3_on_tracks(b_iso, [nt_b4])
                h_iso_b4 = int(int(np.argmax(np.matmul(C_vst, o_iso_b4["e_timbre_dry"][0].cpu().numpy()))) == gi)

                ev_v8 = _decode_v8_from_bundle(b_iso, float(w_iso.shape[0]) / float(SR_DEFAULT))
                nt_v8 = ev_v8 if len(ev_v8) >= 3 else nt
                o_iso_v8 = bridge.fac.forward_step3_on_tracks(b_iso, [nt_v8])
                h_iso_v8 = int(int(np.argmax(np.matmul(C_vst, o_iso_v8["e_timbre_dry"][0].cpu().numpy()))) == gi)

                # Also re-render same preset strictly in MIDI 21..108
                rng_21 = np.random.default_rng(43599 + i * 17 + ti)
                ok21 = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108)
                nt21 = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok21, rng_21, dur_s=3.8, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                w21 = val_bank.render_track_phrase(aid, nt21, dur_s=3.8, pan=-0.6 if ti == 0 else +0.6)
                rm21 = math.sqrt(float(np.mean(w21.astype(np.float64) ** 2)) + 1e-12)
                if rm21 > 1e-6:
                    w21 = (w21 * (0.11 / rm21)).astype(np.float32)
                b21 = bridge.extract_step3_bundle(w21)
                h_21_ora = int(int(np.argmax(np.matmul(C_vst, bridge.fac.forward_step3_on_tracks(b21, [nt21])["e_timbre_dry"][0].cpu().numpy()))) == gi)
                ev_b4_21 = bridge.transcribe_b4(w21, sr=SR_DEFAULT)["events"]
                nt_b4_21 = ev_b4_21 if len(ev_b4_21) >= 3 else nt21
                h_21_b4 = int(int(np.argmax(np.matmul(C_vst, bridge.fac.forward_step3_on_tracks(b21, [nt_b4_21])["e_timbre_dry"][0].cpu().numpy()))) == gi)
                ev_v8_21 = _decode_v8_from_bundle(b21, float(w21.shape[0]) / float(SR_DEFAULT))
                nt_v8_21 = ev_v8_21 if len(ev_v8_21) >= 3 else nt21
                h_21_v8 = int(int(np.argmax(np.matmul(C_vst, bridge.fac.forward_step3_on_tracks(b21, [nt_v8_21])["e_timbre_dry"][0].cpu().numpy()))) == gi)

                m50_b4_u, _, _ = _greedy_match_f1(list(nt), list(ev_b4), 0.050, False)
                m50_v8_u, _, _ = _greedy_match_f1(list(nt), list(ev_v8), 0.050, False)
                m50_b4_21, _, _ = _greedy_match_f1(list(nt21), list(ev_b4_21), 0.050, False)
                m50_v8_21, _, _ = _greedy_match_f1(list(nt21), list(ev_v8_21), 0.050, False)
                ps = [int(n["pitch_midi"]) for n in nt]
                iso_diag_rows.append({
                    "uid": aid,
                    "val_stratum": val_bank.presets[aid].get("val_stratum"),
                    "transpose_est": int(val_bank.presets[aid].get("transpose_semitones_est", 0) or 0),
                    "unfilt_min_pitch": min(ps),
                    "h_k2_ora": h_k2_ora, "h_iso_ora": h_iso_ora, "h_iso_v8": h_iso_v8, "h_iso_b4": h_iso_b4,
                    "h_21_ora": h_21_ora, "h_21_v8": h_21_v8, "h_21_b4": h_21_b4,
                    "m50_b4_unfilt": round(float(m50_b4_u), 4), "m50_v8_unfilt": round(float(m50_v8_u), 4),
                    "m50_b4_21": round(float(m50_b4_21), 4), "m50_v8_21": round(float(m50_v8_21), 4),
                    "used_b4_unfilt": bool(len(ev_b4) >= 3), "used_b4_21": bool(len(ev_b4_21) >= 3),
                })

    iso_diag_summary = {
        "n_tracks": len(iso_diag_rows),
        "n_unfilt_with_sub21": sum(1 for r in iso_diag_rows if r["unfilt_min_pitch"] < 21),
        "n_nonzero_transpose": sum(1 for r in iso_diag_rows if r["transpose_est"] != 0),
        "unfilt_k2_oracle_top1": round(float(np.mean([r["h_k2_ora"] for r in iso_diag_rows])), 4),
        "unfilt_iso_oracle_top1": round(float(np.mean([r["h_iso_ora"] for r in iso_diag_rows])), 4),
        "unfilt_iso_v8_top1": round(float(np.mean([r["h_iso_v8"] for r in iso_diag_rows])), 4),
        "unfilt_iso_b4_top1": round(float(np.mean([r["h_iso_b4"] for r in iso_diag_rows])), 4),
        "midi21_iso_oracle_top1": round(float(np.mean([r["h_21_ora"] for r in iso_diag_rows])), 4),
        "midi21_iso_v8_top1": round(float(np.mean([r["h_21_v8"] for r in iso_diag_rows])), 4),
        "midi21_iso_b4_top1": round(float(np.mean([r["h_21_b4"] for r in iso_diag_rows])), 4),
        "mean_m50_b4_unfilt": round(float(np.mean([r["m50_b4_unfilt"] for r in iso_diag_rows])), 4),
        "mean_m50_v8_unfilt": round(float(np.mean([r["m50_v8_unfilt"] for r in iso_diag_rows])), 4),
        "mean_m50_b4_midi21": round(float(np.mean([r["m50_b4_21"] for r in iso_diag_rows])), 4),
        "mean_m50_v8_midi21": round(float(np.mean([r["m50_v8_21"] for r in iso_diag_rows])), 4),
        "per_track": iso_diag_rows,
    }

    return {
        "timgm6mb_100_k1_solo": ret_tm_k1,
        "offline_val_vst3_69_k1_solo_unfiltered": ret_vst_unfilt_k1,
        "offline_val_vst3_69_k1_solo_paired_midi21_108": ret_vst21_k1,
        "urmp_38_44_k1_solo": ret_urmp_k1,
        "stage34a_bright_dry_vst3_iso_top1_diagnosis": iso_diag_summary,
    }


# =============================================================================
# 4. BLOCK C (`D-S34B-P3`): PHYSICAL DRIVE GUARD (`L327` FIX) & BUS-COMP SIDECAR
# =============================================================================
def run_block_c(
    bridge: bridge_mod.HybridB4Step3Bridge,
    val_bank: s3d.AnonVST3CacheBankAdj,
    tm_bank: s3d.SF2Step3BankAdj,
    vst_fix: Dict[str, Any],
    tm_fix: Dict[str, Any],
) -> Dict[str, Any]:
    print("[STAGE3.4B-C1] Block C1: Physical-consistency drive guard (L327 fix + transpose-aware dry synthesis)...", flush=True)
    sf2_uid_to_prog = {tm_bank.meta[p]["patch_uid"]: p for p in tm_bank.progs}

    # Build catalog matrices for Top-1 isolated retrieval
    with torch.no_grad():
        sf2_cat_e, sf2_cat_u = [], []
        for c in tm_fix["catalog"]:
            b = bridge.extract_step3_bundle(c["wav"])
            sf2_cat_e.append(bridge.fac.forward_step3_on_tracks(b, [c["notes"]])["e_timbre_dry"][0].cpu().numpy())
            sf2_cat_u.append(c["uid"])
        C_sf2 = np.stack(sf2_cat_e, axis=0)

        vst_cat_e, vst_cat_u = [], []
        for c in vst_fix["catalog"]:
            b = bridge.extract_step3_bundle(c["wav"])
            vst_cat_e.append(bridge.fac.forward_step3_on_tracks(b, [c["notes"]])["e_timbre_dry"][0].cpu().numpy())
            vst_cat_u.append(c["uid"])
        C_vst = np.stack(vst_cat_e, axis=0)

    def _ret_top1(src: str, q_emb: np.ndarray) -> Tuple[str, float]:
        C = C_sf2 if src == "sf2" else C_vst
        U = sf2_cat_u if src == "sf2" else vst_cat_u
        sims = np.matmul(C, q_emb)
        bi = int(np.argmax(sims))
        return U[bi], float(sims[bi])

    def _render_dry_track(uid: str, notes: Sequence[Dict[str, Any]], dur_s: float, pan: float, fix_transpose: bool) -> np.ndarray:
        if uid in sf2_uid_to_prog:
            return tm_bank.render_track_phrase(sf2_uid_to_prog[uid], notes, dur_s=dur_s, pan=pan)
        n_use = _to_raw_midi_for_vst3(val_bank, uid, notes) if fix_transpose else notes
        return val_bank.render_track_phrase(uid, n_use, dur_s=dur_s, pan=pan)

    def _build_drive_benchmark(restrict_midi21: bool) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        rng_n = np.random.default_rng(43501)
        bright_sf2 = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
        if len(bright_sf2) < 8:
            bright_sf2 = [p for p in tm_bank.progs if comp_v10._gm_family_name(p) in ("guitar_pluck", "piano_keys", "brass_wind", "mallet_bell")][:16]
        nulls: List[Dict[str, Any]] = []
        for i in range(8):
            p1 = bright_sf2[(2 * i) % len(bright_sf2)]; p2 = bright_sf2[(2 * i + 1) % len(bright_sf2)]
            lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1]); lo2, hi2 = _idiomatic_sf2_range(p2, tm_bank.meta[p2])
            n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_n, dur_s=3.8, n_notes=6, vel_mode="realistic")
            n2 = s3d._sample_phrase_notes_adj(list(range(lo2, hi2 + 1)), rng_n, dur_s=3.8, n_notes=6, vel_mode="realistic")
            w1 = tm_bank.render_track_phrase(p1, n1, dur_s=3.8, pan=-0.6)
            w2 = tm_bank.render_track_phrase(p2, n2, dur_s=3.8, pan=+0.6)
            for idx_w, ww in ((0, w1), (1, w2)):
                rm = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    if idx_w == 0: w1 = (ww * (0.11 / rm)).astype(np.float32)
                    else: w2 = (ww * (0.11 / rm)).astype(np.float32)
            nulls.append({"source": "sf2", "wav": (w1 + w2).astype(np.float32), "solo_wavs": [w1, w2], "dur_s": 3.8, "tracks": [n1, n2], "uids": [tm_bank.meta[p1]["patch_uid"], tm_bank.meta[p2]["patch_uid"]], "pans": [-0.6, +0.6]})

        dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
        dry_vids.sort(key=lambda a: _vst3_hf_ratio(val_bank.presets[a]) + _vst3_stac_rt60(val_bank.presets[a]), reverse=True)
        for i in range(8):
            a1 = dry_vids[(2 * i) % len(dry_vids)]; a2 = dry_vids[(2 * i + 1) % len(dry_vids)]
            s1 = _vst3_sounding_ok_raw_pitches(val_bank, a1, 21, 108) if restrict_midi21 else val_bank.available_pitches_and_vels(a1)[0]
            s2 = _vst3_sounding_ok_raw_pitches(val_bank, a2, 21, 108) if restrict_midi21 else val_bank.available_pitches_and_vels(a2)[0]
            n1 = val_bank.to_sounding_notes(a1, s3d._sample_phrase_notes_adj(s1, rng_n, dur_s=3.8, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            n2 = val_bank.to_sounding_notes(a2, s3d._sample_phrase_notes_adj(s2, rng_n, dur_s=3.8, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w1 = val_bank.render_track_phrase(a1, n1, dur_s=3.8, pan=-0.6)
            w2 = val_bank.render_track_phrase(a2, n2, dur_s=3.8, pan=+0.6)
            for idx_w, ww in ((0, w1), (1, w2)):
                rm = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    if idx_w == 0: w1 = (ww * (0.11 / rm)).astype(np.float32)
                    else: w2 = (ww * (0.11 / rm)).astype(np.float32)
            nulls.append({"source": "vst3", "wav": (w1 + w2).astype(np.float32), "solo_wavs": [w1, w2], "dur_s": 3.8, "tracks": [n1, n2], "uids": [a1, a2], "pans": [-0.6, +0.6]})

        rng_od = np.random.default_rng(43607)
        wets: List[Dict[str, Any]] = []
        for i in range(12):
            aid = dry_vids[i % len(dry_vids)]
            sp = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108) if restrict_midi21 else val_bank.available_pitches_and_vels(aid)[0]
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sp, rng_od, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            pan_i = float(rng_od.uniform(-0.6, 0.6))
            w0 = val_bank.render_track_phrase(aid, nt, dur_s=3.6, pan=pan_i)
            rm0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
            if rm0 > 1e-6: w0 = (w0 * (0.12 / rm0)).astype(np.float32)
            wi, im = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
            bc = "bus_dry" if (i % 2 == 0) else "bus_reverb"
            wb, _ = s3d.apply_bus_fx_adj(wi, bc, rng_od, sr=SR_DEFAULT, split="eval")
            wets.append({"source": "vst3", "mode": "solo", "wav": wb, "solo_wavs": [wb], "dur_s": 3.6, "tracks": [nt], "uids": [aid], "pans": [pan_i], "target_ti": 0})
        sf2_rr = _stratified_round_robin(tm_bank.progs, lambda p: comp_v10._gm_family_name(p))
        for i in range(12):
            p = sf2_rr[i % len(sf2_rr)]
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_od, dur_s=3.6, n_notes=6, vel_mode="realistic")
            pan_i = float(rng_od.uniform(-0.6, 0.6))
            w0 = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=pan_i)
            rm0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
            if rm0 > 1e-6: w0 = (w0 * (0.12 / rm0)).astype(np.float32)
            wi, im = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
            bc = "bus_dry" if (i % 2 == 0) else "bus_reverb"
            wb, _ = s3d.apply_bus_fx_adj(wi, bc, rng_od, sr=SR_DEFAULT, split="eval")
            wets.append({"source": "sf2", "mode": "solo", "wav": wb, "solo_wavs": [wb], "dur_s": 3.6, "tracks": [nt], "uids": [tm_bank.meta[p]["patch_uid"]], "pans": [pan_i], "target_ti": 0})
        for i in range(12):
            use_v0 = (i % 2 == 0)
            if use_v0:
                a0 = dry_vids[(i + 5) % len(dry_vids)]
                s0 = _vst3_sounding_ok_raw_pitches(val_bank, a0, 21, 108) if restrict_midi21 else val_bank.available_pitches_and_vels(a0)[0]
                n0 = val_bank.to_sounding_notes(a0, s3d._sample_phrase_notes_adj(s0, rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                w0 = val_bank.render_track_phrase(a0, n0, dur_s=4.0, pan=-0.65)
                uid0, src0 = a0, "vst3"
            else:
                p0 = sf2_rr[(i + 12) % len(sf2_rr)]
                lo, hi = _idiomatic_sf2_range(p0, tm_bank.meta[p0])
                n0 = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic")
                w0 = tm_bank.render_track_phrase(p0, n0, dur_s=4.0, pan=-0.65)
                uid0, src0 = tm_bank.meta[p0]["patch_uid"], "sf2"
            p1 = sf2_rr[(i + 20) % len(sf2_rr)]
            lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
            n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_od, dur_s=4.0, n_notes=6, vel_mode="realistic")
            w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=+0.65)
            for idx_w, ww in ((0, w0), (1, w1)):
                rm = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
                if rm > 1e-6:
                    if idx_w == 0: w0 = (ww * (0.11 / rm)).astype(np.float32)
                    else: w1 = (ww * (0.11 / rm)).astype(np.float32)
            w0_od, _ = s3d.apply_insert_fx_adj(w0, "overdrive_sat", rng_od, sr=SR_DEFAULT, split="eval")
            w1_cl, _ = s3d.apply_insert_fx_adj(w1, "clean_dry" if i % 2 == 0 else "chorus_mod", rng_od, sr=SR_DEFAULT, split="eval")
            bc_k2 = "bus_dry" if i % 2 == 0 else "bus_reverb"
            wmix, _ = s3d.apply_bus_fx_adj((w0_od + w1_cl).astype(np.float32), bc_k2, rng_od, sr=SR_DEFAULT, split="eval")
            wets.append({"source": src0, "mode": "k2_mix", "wav": wmix, "solo_wavs": [w0_od, w1_cl], "dur_s": 4.0, "tracks": [n0, n1], "uids": [uid0, tm_bank.meta[p1]["patch_uid"]], "pans": [-0.65, +0.65], "target_ti": 0})
        return nulls, wets

    def _eval_drive_arm(
        nulls: Sequence[Dict[str, Any]],
        wets: Sequence[Dict[str, Any]],
        use_v34b: bool,
        fix_transpose: bool,
    ) -> Dict[str, Any]:
        null_rows: List[Dict[str, Any]] = []
        wet_rows: List[Dict[str, Any]] = []
        with torch.no_grad():
            def _run_one(clip: Dict[str, Any], ti: int, is_wet: bool) -> Dict[str, Any]:
                w_iso = clip["solo_wavs"][ti]
                uid = clip["uids"][ti]; src = clip["source"]; dur_s = float(clip["dur_s"])
                ev_b4 = bridge.transcribe_b4(w_iso, sr=SR_DEFAULT)["events"]
                notes_iso = ev_b4 if len(ev_b4) >= 3 else clip["tracks"][ti]
                w_dry_ora = _render_dry_track(uid, notes_iso, dur_s, pan=0.0, fix_transpose=fix_transpose)
                b_iso = bridge.extract_step3_bundle(w_iso)
                o_iso = bridge.fac.forward_step3_on_tracks(b_iso, [notes_iso])
                raw_drv = bool(int(np.argmax(o_iso["insert_fam_logits"][0].cpu().numpy())) == 1)
                ret_uid, ret_sim = _ret_top1(src, o_iso["e_timbre_dry"][0].cpu().numpy())
                w_dry_ret = _render_dry_track(ret_uid, notes_iso, dur_s, pan=0.0, fix_transpose=fix_transpose)

                if use_v34b:
                    g_ora = guards34b.evaluate_drive_matched_note_delta_v34b(w_iso, w_dry_ora, notes_iso, sr=SR_DEFAULT)
                    g_ret = guards34b.evaluate_drive_matched_note_delta_v34b(w_iso, w_dry_ret, notes_iso, sr=SR_DEFAULT)
                else:
                    g_ora = bridge_mod.evaluate_drive_matched_note_delta(w_iso, w_dry_ora, notes_iso, sr=SR_DEFAULT)
                    g_ret = bridge_mod.evaluate_drive_matched_note_delta(w_iso, w_dry_ret, notes_iso, sr=SR_DEFAULT)
                    g_ora["abstain_pitch_mismatch"] = False
                    g_ret["abstain_pitch_mismatch"] = False

                ret_conf_det = bool(g_ret["overdrive_detected"] and (ret_sim >= 0.70 or raw_drv))
                return {
                    "source": src, "mode": clip.get("mode", "null"), "uid": uid,
                    "used_b4": bool(len(ev_b4) >= 3),
                    "ora_det": bool(g_ora["overdrive_detected"]),
                    "ora_abs": bool(g_ora["abstain_pitch_mismatch"]),
                    "ret_det": bool(g_ret["overdrive_detected"]),
                    "ret_abs": bool(g_ret["abstain_pitch_mismatch"]),
                    "ret_conf_det": ret_conf_det,
                    "d_odd_ora": g_ora["delta_tilt_odd_db"],
                    "d_mid_ora": g_ora["delta_mid_db"],
                }

            for nc in nulls:
                for ti in range(len(nc["tracks"])):
                    null_rows.append(_run_one(nc, ti, False))
            for wc in wets:
                wet_rows.append(_run_one(wc, wc["target_ti"], True))

        def _summ_null(rs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(rs)
            n_al_ora = sum(1 for r in rs if not r["ora_abs"])
            n_fp_ora = sum(1 for r in rs if r["ora_det"])
            return {
                "n": n,
                "used_b4_notes_count": int(sum(1 for r in rs if r["used_b4"])),
                "ora_fp_rate": round(n_fp_ora / max(1, n), 4),
                "ora_fp_rate_aligned": round(n_fp_ora / max(1, n_al_ora), 4) if n_al_ora > 0 else 0.0,
                "ora_fp_uids": [r["uid"] for r in rs if r["ora_det"]],
                "ora_abstain_rate": round(sum(1 for r in rs if r["ora_abs"]) / max(1, n), 4),
                "ora_aligned_n": int(n_al_ora),
                "ret_fp_rate": round(sum(1 for r in rs if r["ret_det"]) / max(1, n), 4),
                "ret_abstain_rate": round(sum(1 for r in rs if r["ret_abs"]) / max(1, n), 4),
                "ret_conf_fp_rate": round(sum(1 for r in rs if r["ret_conf_det"]) / max(1, n), 4),
                "mean_d_odd_ora_db": round(float(np.mean([r["d_odd_ora"] for r in rs])), 4),
            }

        def _summ_wet(rs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(rs)
            al_ora = [r for r in rs if not r["ora_abs"]]
            al_ret = [r for r in rs if not r["ret_abs"]]
            return {
                "n": n,
                "used_b4_notes_count": int(sum(1 for r in rs if r["used_b4"])),
                "ora_recall_total": round(sum(1 for r in rs if r["ora_det"]) / max(1, n), 4),
                "ora_abstain_rate": round(sum(1 for r in rs if r["ora_abs"]) / max(1, n), 4),
                "ora_aligned_n": len(al_ora),
                "ora_recall_aligned": round(sum(1 for r in al_ora if r["ora_det"]) / max(1, len(al_ora)), 4) if al_ora else 0.0,
                "ret_recall_total": round(sum(1 for r in rs if r["ret_det"]) / max(1, n), 4),
                "ret_conf_recall_total": round(sum(1 for r in rs if r["ret_conf_det"]) / max(1, n), 4),
                "ret_conf_recall_aligned": round(sum(1 for r in al_ret if r["ret_conf_det"]) / max(1, len(al_ret)), 4) if al_ret else 0.0,
                "mean_d_odd_ora_db": round(float(np.mean([r["d_odd_ora"] for r in rs])), 4),
            }

        return {
            "null_sf2": _summ_null([r for r in null_rows if r["source"] == "sf2"]),
            "null_vst3": _summ_null([r for r in null_rows if r["source"] == "vst3"]),
            "wet_all": _summ_wet(wet_rows),
            "wet_vst3": _summ_wet([r for r in wet_rows if r["source"] == "vst3"]),
            "wet_sf2": _summ_wet([r for r in wet_rows if r["source"] == "sf2"]),
            "wet_solo": _summ_wet([r for r in wet_rows if r["mode"] == "solo"]),
            "wet_k2": _summ_wet([r for r in wet_rows if r["mode"] == "k2_mix"]),
        }

    nulls_u, wets_u = _build_drive_benchmark(restrict_midi21=False)
    nulls_21, wets_21 = _build_drive_benchmark(restrict_midi21=True)
    arm_c1_0 = _eval_drive_arm(nulls_u, wets_u, use_v34b=False, fix_transpose=False)
    arm_c1_1 = _eval_drive_arm(nulls_u, wets_u, use_v34b=True, fix_transpose=False)
    arm_c1_2 = _eval_drive_arm(nulls_u, wets_u, use_v34b=True, fix_transpose=True)
    arm_c1_3 = _eval_drive_arm(nulls_21, wets_21, use_v34b=True, fix_transpose=True)

    # --- C2: Zero-Training Deterministic Acoustic Crest / PSR / PLR Bus-Comp Sidecar ---
    print("[STAGE3.4B-C2] Block C2: Zero-training deterministic Crest/PSR/PLR bus-comp sidecar on Offline-Val VST3...", flush=True)
    rng_bc = np.random.default_rng(44809)
    resp_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("vel_identifiable", False))]
    all_vids = _stratified_round_robin(val_bank.ids, lambda a: str(val_bank.presets[a].get("acoustic_role_bucket", "other")))
    piano_progs = [p for p in tm_bank.progs if 0 <= int(p) <= 7 and tm_bank.meta[p]["vel_identifiable"]]

    bc_eval: Dict[str, List[Dict[str, Any]]] = {
        "solo_bus_dry": [], "solo_bus_comp": [], "solo_bus_reverb": [], "solo_bus_reverb_comp": [],
        "k2_bus_dry": [], "k2_bus_comp": [], "k2_bus_reverb": [], "k2_bus_reverb_comp": [],
    }
    with torch.no_grad():
        for i in range(12):
            aid = resp_vids[i % len(resp_vids)] if i < 8 else all_vids[i % len(all_vids)]
            ok_p = _vst3_sounding_ok_raw_pitches(val_bank, aid, 21, 108)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(ok_p, rng_bc, dur_s=3.8, n_notes=8, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w0 = val_bank.render_track_phrase(aid, nt, dur_s=3.8, pan=0.0)
            r0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
            if r0 > 1e-6: w0 = (w0 * (0.14 / r0)).astype(np.float32)

            # K = 2 pair (VST3 + SF2 piano/keys)
            p_k2 = piano_progs[i % len(piano_progs)]
            lo_k2, hi_k2 = _idiomatic_sf2_range(p_k2, tm_bank.meta[p_k2])
            nt_k2 = s3d._sample_phrase_notes_adj(list(range(lo_k2, hi_k2 + 1)), rng_bc, dur_s=3.8, n_notes=8, vel_mode="realistic")
            w0_k = val_bank.render_track_phrase(aid, nt, dur_s=3.8, pan=-0.55)
            rk0 = math.sqrt(float(np.mean(w0_k.astype(np.float64) ** 2)) + 1e-12)
            if rk0 > 1e-6: w0_k = (w0_k * (0.11 / rk0)).astype(np.float32)
            w1_k = tm_bank.render_track_phrase(p_k2, nt_k2, dur_s=3.8, pan=+0.55)
            rk1 = math.sqrt(float(np.mean(w1_k.astype(np.float64) ** 2)) + 1e-12)
            if rk1 > 1e-6: w1_k = (w1_k * (0.11 / rk1)).astype(np.float32)
            wk0 = (w0_k + w1_k).astype(np.float32)
            # Non-tautological +-3 dB perturbed dry ref for K=2
            j0, j1 = float(rng_bc.uniform(-3.0, 3.0)), float(rng_bc.uniform(-3.0, 3.0))
            wk_dry_pert = (w0_k * float(10.0 ** (j0 / 20.0)) + w1_k * float(10.0 ** (j1 / 20.0))).astype(np.float32)

            for bc in ("bus_dry", "bus_comp", "bus_reverb", "bus_reverb_comp"):
                # Solo
                ys, _ = s3d.apply_bus_fx_adj(w0, bc, rng_bc, sr=SR_DEFAULT, split="eval")
                bs = bridge.extract_step3_bundle(ys)
                os_ = bridge.fac.forward_step3_on_tracks(bs, [nt])
                p_nn_s = float(torch.sigmoid(os_["bus_comp_logit"][0]).item())
                # B4-decoded notes dry re-synthesis for non-oracle Part B counterfactual
                ev_b4_s = bridge.transcribe_b4(ys, sr=SR_DEFAULT)["events"]
                nt_b4_s = ev_b4_s if len(ev_b4_s) >= 3 else nt
                w_dry_b4_s = _render_dry_track(aid, nt_b4_s, 3.8, pan=0.0, fix_transpose=True)
                sc_s_gt = guards34b.detect_bus_comp_acoustic_sidecar(ys, dry_ref_wav=w0, notes=nt, bus_comp_prob_neural=p_nn_s, sr=SR_DEFAULT)
                sc_s_b4 = guards34b.detect_bus_comp_acoustic_sidecar(ys, dry_ref_wav=w_dry_b4_s, notes=nt_b4_s, bus_comp_prob_neural=p_nn_s, sr=SR_DEFAULT)
                bc_eval[f"solo_{bc}"].append({
                    "uid": aid,
                    "used_b4": bool(len(ev_b4_s) >= 3),
                    "p_nn": p_nn_s,
                    "nn_050": bool(p_nn_s >= 0.50),
                    "sa_flag": sc_s_gt["standalone_comp_flag"],
                    "hyb_rf_flag": sc_s_gt["hybrid_ref_free_comp_flag"],
                    "cf_gt_flag": bool(sc_s_gt["counterfactual_comp_flag"]),
                    "cf_gt_clip_flag": bool(sc_s_gt["counterfactual_clip_comp_flag"]),
                    "cf_b4_flag": bool(sc_s_b4["counterfactual_comp_flag"]),
                    "cf_b4_clip_flag": bool(sc_s_b4["counterfactual_clip_comp_flag"]),
                    "d_pm": sc_s_gt["delta_plr_minus_psr_db"],
                    "d_p98": sc_s_gt["delta_p98_p50_db"],
                    "d_atk_gt": sc_s_gt["delta_atk_overshoot_db"],
                    "d_atk_b4": sc_s_b4["delta_atk_overshoot_db"],
                })

                # K = 2
                yk, _ = s3d.apply_bus_fx_adj(wk0, bc, rng_bc, sr=SR_DEFAULT, split="eval")
                bk = bridge.extract_step3_bundle(yk)
                ok_ = bridge.fac.forward_step3_on_tracks(bk, [nt, nt_k2])
                p_nn_k = float(torch.sigmoid(ok_["bus_comp_logit"][0]).item())
                sc_k_gt = guards34b.detect_bus_comp_acoustic_sidecar(yk, dry_ref_wav=wk0, bus_comp_prob_neural=p_nn_k, sr=SR_DEFAULT)
                sc_k_pert = guards34b.detect_bus_comp_acoustic_sidecar(yk, dry_ref_wav=wk_dry_pert, bus_comp_prob_neural=p_nn_k, sr=SR_DEFAULT)
                bc_eval[f"k2_{bc}"].append({
                    "p_nn": p_nn_k,
                    "nn_050": bool(p_nn_k >= 0.50),
                    "sa_flag": sc_k_gt["standalone_comp_flag"],
                    "hyb_rf_flag": sc_k_gt["hybrid_ref_free_comp_flag"],
                    "cf_gt_flag": bool(sc_k_gt["counterfactual_comp_flag"]),
                    "cf_pert3db_flag": bool(sc_k_pert["counterfactual_comp_flag"]),
                    "d_pm": sc_k_gt["delta_plr_minus_psr_db"],
                    "d_p98": sc_k_gt["delta_p98_p50_db"],
                })

    def _agg_bc(rows: Sequence[Dict[str, Any]], is_k2: bool) -> Dict[str, Any]:
        n = len(rows)
        out = {
            "n": n,
            "neural_only_050_rate": round(sum(1 for r in rows if r["nn_050"]) / max(1, n), 4),
            "neural_mean_prob": round(float(np.mean([r["p_nn"] for r in rows])), 4),
            "acoustic_standalone_rate": round(sum(1 for r in rows if r["sa_flag"]) / max(1, n), 4),
            "hybrid_ref_free_rate": round(sum(1 for r in rows if r["hyb_rf_flag"]) / max(1, n), 4),
            "counterfactual_gt_rate": round(sum(1 for r in rows if r["cf_gt_flag"]) / max(1, n), 4),
            "mean_d_plr_minus_psr_db": round(float(np.mean([r["d_pm"] for r in rows if r["d_pm"] is not None])), 4),
            "mean_d_p98_p50_db": round(float(np.mean([r["d_p98"] for r in rows if r["d_p98"] is not None])), 4),
        }
        if is_k2:
            out["counterfactual_pert3db_rate"] = round(sum(1 for r in rows if r["cf_pert3db_flag"]) / max(1, n), 4)
        else:
            out["used_b4_notes_count"] = int(sum(1 for r in rows if r["used_b4"]))
            out["counterfactual_gt_clip_rate"] = round(sum(1 for r in rows if r["cf_gt_clip_flag"]) / max(1, n), 4)
            out["counterfactual_b4_notes_rate"] = round(sum(1 for r in rows if r["cf_b4_flag"]) / max(1, n), 4)
            out["counterfactual_b4_clip_rate"] = round(sum(1 for r in rows if r["cf_b4_clip_flag"]) / max(1, n), 4)
            atks_gt = [r["d_atk_gt"] for r in rows if r.get("d_atk_gt") is not None]
            atks_b4 = [r["d_atk_b4"] for r in rows if r.get("d_atk_b4") is not None]
            out["mean_d_atk_overshoot_gt_db"] = round(float(np.mean(atks_gt)), 4) if atks_gt else None
            out["mean_d_atk_overshoot_b4_db"] = round(float(np.mean(atks_b4)), 4) if atks_b4 else None
        return out

    all_dry = bc_eval["solo_bus_dry"] + bc_eval["k2_bus_dry"]
    all_rev = bc_eval["solo_bus_reverb"] + bc_eval["k2_bus_reverb"]
    bus_comp_summary = {
        "solo_bus_comp": _agg_bc(bc_eval["solo_bus_comp"], is_k2=False),
        "k2_bus_comp": _agg_bc(bc_eval["k2_bus_comp"], is_k2=True),
        "solo_bus_reverb_comp": _agg_bc(bc_eval["solo_bus_reverb_comp"], is_k2=False),
        "k2_bus_reverb_comp": _agg_bc(bc_eval["k2_bus_reverb_comp"], is_k2=True),
        "solo_bus_dry_ctrl": _agg_bc(bc_eval["solo_bus_dry"], is_k2=False),
        "k2_bus_dry_ctrl": _agg_bc(bc_eval["k2_bus_dry"], is_k2=True),
        "all_uncompressed_dry_ctrl_24": {
            "n": len(all_dry),
            "neural_only_050_fp": round(sum(1 for r in all_dry if r["nn_050"]) / max(1, len(all_dry)), 4),
            "acoustic_standalone_fp": round(sum(1 for r in all_dry if r["sa_flag"]) / max(1, len(all_dry)), 4),
            "hybrid_ref_free_fp": round(sum(1 for r in all_dry if r["hyb_rf_flag"]) / max(1, len(all_dry)), 4),
            "counterfactual_gt_fp": round(sum(1 for r in all_dry if r["cf_gt_flag"]) / max(1, len(all_dry)), 4),
            "counterfactual_b4_or_pert3db_fp": round(
                (sum(1 for r in bc_eval["solo_bus_dry"] if r["cf_b4_flag"]) + sum(1 for r in bc_eval["k2_bus_dry"] if r["cf_pert3db_flag"])) / max(1, len(all_dry)), 4
            ),
        },
        "all_uncompressed_reverb_ctrl_24": {
            "n": len(all_rev),
            "neural_only_050_fp": round(sum(1 for r in all_rev if r["nn_050"]) / max(1, len(all_rev)), 4),
            "acoustic_standalone_fp": round(sum(1 for r in all_rev if r["sa_flag"]) / max(1, len(all_rev)), 4),
            "hybrid_ref_free_fp": round(sum(1 for r in all_rev if r["hyb_rf_flag"]) / max(1, len(all_rev)), 4),
            "counterfactual_gt_fp": round(sum(1 for r in all_rev if r["cf_gt_flag"]) / max(1, len(all_rev)), 4),
            "counterfactual_b4_or_pert3db_fp": round(
                (sum(1 for r in bc_eval["solo_bus_reverb"] if r["cf_b4_flag"]) + sum(1 for r in bc_eval["k2_bus_reverb"] if r["cf_pert3db_flag"])) / max(1, len(all_rev)), 4
            ),
        },
    }

    return {
        "drive_guard_1factor_progression": {
            "arm_c1_0_stage34a_baseline_unfilt_raw": arm_c1_0,
            "arm_c1_1_v34b_l327_fix_unfilt_raw": arm_c1_1,
            "arm_c1_2_v34b_l327_fix_plus_transpose_unfilt": arm_c1_2,
            "arm_c1_3_v34b_l327_fix_plus_transpose_midi21_108": arm_c1_3,
        },
        "bus_comp_deterministic_sidecar": bus_comp_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.4B zero-training sign-flip & Part B guard gate.")
    parser.add_argument("--out-json", type=str, default=str(_THIS_DIR / "stage3_4b_results.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    og_blocks = _verify_live_og126_blocks()
    assert all(og_blocks.values()), f"og126 live block failed: {og_blocks}"
    pins_pre = _verify_all_frozen_pins()
    selftests = run_synthetic_guard_selftests()
    print(f"[STAGE3.4B] Live og126 blocks={len(og_blocks)}/{len(og_blocks)} | 11/11 frozen pins OK | selftests PASS", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = bridge_mod.HybridB4Step3Bridge(device=device)
    val_bank = s3d.AnonVST3CacheBankAdj(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)
    tm_bank = s3d.SF2Step3BankAdj(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)

    print("[STAGE3.4B] Building canonical non-blind Offline-Val fixtures (VST3 69, TimGM6mb 100, URMP 38..44)...", flush=True)
    vst_fix = eval_adj._build_vst3_val_fixtures_adj(val_bank, seed=41202)
    tm_fix = eval_adj._build_timgm_fixtures_adj(tm_bank, seed=41101)
    urmp_raw = comp_v10._build_urmp_38_44_fixtures(seed=40909)
    urmp_fix = {"catalog": urmp_raw["catalog"], "dry_q": urmp_raw["dry_queries"], "wet_q": urmp_raw["solo_wet"], "poly_q": []}

    block_a = run_block_a(bridge, val_bank, tm_bank)
    block_b = run_block_b(bridge, val_bank, tm_bank, vst_fix, tm_fix, urmp_fix)
    block_c = run_block_c(bridge, val_bank, tm_bank, vst_fix, tm_fix)

    pins_post = _verify_all_frozen_pins()
    assert pins_pre == pins_post, "Frozen pin mismatch PRE != POST!"
    wall_s = round(time.perf_counter() - t0, 2)

    # Pre-locked Entry 134 binary gate informational check (`D-E133-4`)
    b_tm_d = float(block_b["timgm6mb_100_k1_solo"]["b4_minus_v8_top1"])
    b_v21_d = float(block_b["offline_val_vst3_69_k1_solo_paired_midi21_108"]["b4_minus_v8_top1"])
    c_drv = block_c["drive_guard_1factor_progression"]["arm_c1_3_v34b_l327_fix_plus_transpose_midi21_108"]
    c_bc = block_c["bus_comp_deterministic_sidecar"]
    gate_b_pass = bool((b_tm_d >= -0.0200) and (b_v21_d >= -0.0200))
    gate_c_drv_pass = bool(
        (c_drv["null_vst3"]["ora_fp_rate"] <= 0.125)
        and (c_drv["null_sf2"]["ora_fp_rate"] <= 0.125)
        and (c_drv["wet_all"]["ora_recall_aligned"] >= 0.700)
    )
    gate_c_bc_cf_pass = bool(
        (c_bc["solo_bus_comp"]["counterfactual_b4_notes_rate"] >= 0.750)
        and (c_bc["k2_bus_comp"]["counterfactual_pert3db_rate"] >= 0.750)
        and (c_bc["all_uncompressed_dry_ctrl_24"]["counterfactual_b4_or_pert3db_fp"] <= 0.150)
    )
    gate_c_bc_rf_pass = bool(
        (c_bc["solo_bus_comp"]["hybrid_ref_free_rate"] >= 0.750)
        and (c_bc["k2_bus_comp"]["hybrid_ref_free_rate"] >= 0.750)
        and (c_bc["all_uncompressed_dry_ctrl_24"]["hybrid_ref_free_fp"] <= 0.150)
    )

    result: Dict[str, Any] = {
        "schema": "stage3_4b_signflip_and_partb_guards_v1.2",
        "device": str(device),
        "wall_s": wall_s,
        "og126_installed": bool(og126._GUARD_INSTALLED),
        "og126_allow_subprocess": bool(og126._ALLOW_SUBPROCESS),
        "og126_live_blocks": og_blocks,
        "frozen_pins_pre_eq_post": True,
        "frozen_pins": pins_post,
        "offline_val_manifest_sha256": val_bank.manifest_sha256,
        "synthetic_guard_selftests": selftests,
        "block_a_signflip_localization": block_a,
        "block_b_k1_isolated_retrieval": block_b,
        "block_c_drive_guard_and_bus_comp_sidecar": block_c,
        "entry134_locked_binary_gate_informational": {
            "block_b_k1_within_2pt_both_banks": gate_b_pass,
            "block_c_drive_guard_midi21_ora_pass": gate_c_drv_pass,
            "block_c_bus_comp_counterfactual_pass": gate_c_bc_cf_pass,
            "block_c_bus_comp_hybrid_ref_free_pass": gate_c_bc_rf_pass,
            "render_handoff_wiring_status": "LOCKED_PENDING_ENTRY_134",
        },
    }
    nf = _check_all_finite(result)
    result["nonfinite_values"] = int(nf)
    assert nf == 0, f"Found {nf} non-finite values!"

    out_p = Path(args.out_json)
    out_p.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"[STAGE3.4B] COMPLETE in {wall_s:.2f} s -> {out_p} (nonfinite={nf})", flush=True)
    print(f"[STAGE3.4B] Summary Gate B={gate_b_pass} (TimGM {b_tm_d:+.4f}, VST21 {b_v21_d:+.4f}) | Gate C_drv={gate_c_drv_pass} | Gate C_bc_cf={gate_c_bc_cf_pass} | Gate C_bc_rf={gate_c_bc_rf_pass}", flush=True)


if __name__ == "__main__":
    main()
