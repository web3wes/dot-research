#!/usr/bin/env python3
"""`Stage 3.2B-adj` Upgraded Non-Averaging Matched-Observer Evaluator (`studies/G07_H1_v8_step3_adj/`).

Strictly compliant with Director Entry 129 (`D-E129-1`, `D-E129-5`, `D-E129-6`, `D-S32BADJ-P1..P3`):
Evaluates BOTH frozen `Stage 3.2B v1.0 full` (`8e5db1fb...`) AND `Stage 3.2B-adj full_adj`
through the IDENTICAL upgraded non-averaging fixtures & observers (`Offline-Val` labeled `Exposure #2`,
`0` `G07-Blind` access):
1. Retrieval across `TimGM6mb`, `Offline-Val .vst3` (overall + `unseen_engine` / `seen_engine`,
   pitch-matched `art="sus"` dry->dry), `URMP 38..44` real-acoustic studio instruments, and `OOD` synths.
2. `5`-fold GroupKFold CV-regularized FX-leakage probes (`LogisticRegression`, alpha-tuned `MLPClassifier`,
   `Ridge`, `RBF-SVR`, alpha-tuned `MLPRegressor`, `kNN 5/15`) reporting BOTH overall AND non-zero conditional `R^2`.
3. Strictly separate `bus_axis` and `ins_axis` gating (NEVER scalar `2x2` average!) on `K = 2` mixes
   (Oracle-GT + Predicted `h1_v8b_adj`), clip-global-ablated `e_fx_bus` cross-track cosine (`C3`),
   exact `5x5` insert & `4x4` bus confusion matrices, `drive_db r`, `RT60 r`, and `32`-track SF2+`.vst3` dry null.
4. Multi-seed (`5` phrases/patch) narrow- vs wide-register realistic-spread velocity + `NMAE`,
   fixed-threshold polyphonic mix-driven bus compression (NO `0.16 RMS` pre-norm),
   genuine audio-only dry-catalog loudness-curve inversion `MAE_abs`, `equal_vel` (`MIDI 36..84`) neutrality,
   unseen `MAESTRO validation` (`6` pieces, `18` windows; `0` test), and dual-factor abstention.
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
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126

og126.install_guard_v126(allow_subprocess=False)

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch

import eval_stage3_2b_companion as comp_v10
import eval_stage3_2b_gate as gate_v10
import sf2_real_lab_v4 as sfl
import step3_adj_data_lab as s3d
import v6_data_lab as v6d
import v7_data_lab as v7d
from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, SR_DEFAULT
from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    EXPECTED_STAGE3_2A_CORE_SHA_PREFIX,
    INSERT_FX_CLASSES,
    StereoHarmNetV8Step3,
    sha256_file_step3,
)
from h1_v8_step3_adj_heads import (
    StereoHarmNetV8Step3Adj,
    run_step3_adj_model_selftest,
)


def _load_arm(kind: str, ckpt_path: Path, device: torch.device) -> Tuple[Any, Dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    use_hf = bool(ckpt.get("use_hf_branch", True))
    if kind == "v10":
        model: Any = StereoHarmNetV8Step3(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=use_hf).to(device)
    else:
        model = StereoHarmNetV8Step3Adj(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=use_hf).to(device)
    missing, unexpected = model.load_state_dict(ckpt["step3_state"], strict=False)
    s3_miss = [k for k in missing if not k.startswith("core.")]
    assert not s3_miss and not unexpected, f"Step 3 load mismatch ({kind}): miss={s3_miss}, unexp={unexpected}"
    model.eval()
    return model, ckpt


def _fwd(model: Any, kind: str, bundle: Dict[str, torch.Tensor], tracks: Sequence[Sequence[Dict[str, Any]]], ablate_bus_global: bool = False) -> Dict[str, Any]:
    if kind == "adj":
        return model.forward_step3_on_tracks(bundle, tracks, ablate_bus_global=ablate_bus_global)
    return model.forward_step3_on_tracks(bundle, tracks)


def _get_flat_prior_prob(out: Dict[str, Any], kind: str, ti: int) -> float:
    if kind == "adj":
        return float(torch.sigmoid(out["vel_flat_prior_logits"][ti]).item())
    # v1.0 emitted `vel_id_logits` (`+` = responsive) -> `P(flat) = sigmoid(-vel_id_logit)`
    return float(torch.sigmoid(-out["vel_id_logits"][ti]).item())


def _get_clip_dyn_prob(out: Dict[str, Any], kind: str, ti: int) -> Optional[float]:
    if kind == "adj" and "vel_clip_dyn_logits" in out and ti < len(out["vel_clip_dyn_logits"]):
        return float(torch.sigmoid(out["vel_clip_dyn_logits"][ti]).item())
    return None


# =============================================================================
# 1. RETRIEVAL FIXTURES (`TimGM6mb`, `Offline-Val .vst3`, `URMP 38..44`, `OOD Synths`)
# =============================================================================
def _build_timgm_fixtures_adj(tm_bank: s3d.SF2Step3BankAdj, seed: int = 41101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    catalog, dry_q, wet_q = [], [], []
    for idx, p in enumerate(tm_bank.progs):
        m = tm_bank.meta[p]
        uid = m["patch_uid"]
        p_pool = list(range(m["p_lo"], m["p_hi"] + 1))
        n_cat = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic", articulation="sus")
        w_cat = tm_bank.render_track_phrase(p, n_cat, dur_s=3.4, pan=0.0, gain_db=0.0)
        catalog.append({"uid": uid, "wav": w_cat, "notes": n_cat, "meta": m})

        n_dq = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic", articulation="sus")
        w_dq = tm_bank.render_track_phrase(p, n_dq, dur_s=3.4, pan=float(rng.uniform(-0.6, 0.6)), gain_db=float(rng.uniform(-8.0, 4.0)))
        dry_q.append({"uid": uid, "wav": w_dq, "notes": n_dq, "meta": m})

        # Cross-register + cross-articulation + disjoint eval FX wet query
        mid = (m["p_lo"] + m["p_hi"]) // 2
        w_pool = list(range(mid, m["p_hi"] + 1)) if (idx % 2 == 0) else list(range(m["p_lo"], mid + 1))
        if len(w_pool) < 4:
            w_pool = p_pool
        art = "stac" if (idx % 3 == 1) else "sus"
        n_wq = s3d._sample_phrase_notes_adj(w_pool, rng, dur_s=3.6, n_notes=7, vel_mode="realistic", articulation=art)
        w_wq = tm_bank.render_track_phrase(p, n_wq, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), gain_db=0.0)
        rms0 = math.sqrt(float(np.mean(w_wq.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6:
            w_wq = (w_wq * (0.12 / rms0) * float(10.0 ** (float(rng.uniform(-6.0, 4.0)) / 20.0))).astype(np.float32)
        ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
        bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        w_i, im = s3d.apply_insert_fx_adj(w_wq, ins_c, rng, sr=SR_DEFAULT, split="eval")
        w_b, bm = s3d.apply_bus_fx_adj(w_i, bus_c, rng, sr=SR_DEFAULT, split="eval")
        wet_q.append({"uid": uid, "wav": w_b, "notes": n_wq, "meta": m, "ins_meta": im, "bus_meta": bm})

    poly_q = []
    for mi in range(30):
        k_n = 2 if (mi % 3 != 2) else 3
        chosen = [tm_bank.progs[int(x)] for x in rng.choice(len(tm_bank.progs), size=k_n, replace=False)]
        dur_m = 4.2
        pans = np.linspace(-0.7, 0.7, k_n)
        rng.shuffle(pans)
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        trks = []
        for ti, p in enumerate(chosen):
            m = tm_bank.meta[p]
            nt = s3d._sample_phrase_notes_adj(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=dur_m, n_notes=6, vel_mode="realistic")
            ws = tm_bank.render_track_phrase(p, nt, dur_s=dur_m, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                ws = (ws * (0.11 / rms_s) * float(10.0 ** (float(rng.uniform(-4.0, 3.0)) / 20.0))).astype(np.float32)
            ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)]
            wf, im = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            trks.append({"uid": m["patch_uid"], "notes": nt, "meta": m, "ins_meta": im})
        bc = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bc, rng, sr=SR_DEFAULT, split="eval")
        poly_q.append({"wav": wmix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": poly_q}


def _build_vst3_val_fixtures_adj(val_bank: s3d.AnonVST3CacheBankAdj, seed: int = 41202) -> Dict[str, Any]:
    """Build pitch-matched `Offline-Val .vst3` fixtures (`art="sus"` dry->dry, ZERO `L365 rep` bug, true-stereo pan!)."""
    rng = np.random.default_rng(seed)
    catalog, dry_q, wet_q = [], [], []
    for idx, aid in enumerate(val_bank.ids):
        rec = val_bank.presets[aid]
        sus_p, _, stac_p = val_bank.available_pitches_and_vels(aid)
        n_cat = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus"))
        w_cat = val_bank.render_track_phrase(aid, n_cat, dur_s=3.4, pan=0.0, articulation="sus")
        catalog.append({"uid": aid, "wav": w_cat, "notes": n_cat, "meta": rec})

        # Pitch-matched `art="sus"` dry->dry (eliminating `v1.0 eval:L365` `rep` bug!)
        n_dq = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus"))
        w_dq = val_bank.render_track_phrase(aid, n_dq, dur_s=3.4, pan=float(rng.uniform(-0.6, 0.6)), gain_db=float(rng.uniform(-8.0, 4.0)), articulation="sus")
        dry_q.append({"uid": aid, "wav": w_dq, "notes": n_dq, "meta": rec})

        # Cross-register + cross-articulation (`stac`/`sus`) + disjoint eval FX wet query
        w_pool = sus_p[len(sus_p) // 2 :] if (len(sus_p) >= 2 and idx % 2 == 0) else (sus_p[: max(1, len(sus_p) // 2)] if len(sus_p) >= 2 else sus_p)
        art = "stac" if (stac_p and idx % 3 == 1) else "sus"
        if art == "stac":
            w_pool = stac_p
        n_wq = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(w_pool, rng, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation=art))
        w_wq = val_bank.render_track_phrase(aid, n_wq, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), articulation=art)
        rms0 = math.sqrt(float(np.mean(w_wq.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6:
            w_wq = (w_wq * (0.12 / rms0) * float(10.0 ** (float(rng.uniform(-6.0, 4.0)) / 20.0))).astype(np.float32)
        if bool(rec["intrinsic_dry"]):
            ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
            bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        else:
            ins_c = "clean_dry"
            bus_c = "bus_comp" if (idx % 2 == 0) else "bus_reverb"
        w_i, im = s3d.apply_insert_fx_adj(w_wq, ins_c, rng, sr=SR_DEFAULT, split="eval")
        w_b, bm = s3d.apply_bus_fx_adj(w_i, bus_c, rng, sr=SR_DEFAULT, split="eval")
        wet_q.append({"uid": aid, "wav": w_b, "notes": n_wq, "meta": rec, "ins_meta": im, "bus_meta": bm})

    poly_q = []
    for mi in range(28):
        k_n = 2 if (mi % 3 != 2) else 3
        chosen = [val_bank.ids[int(x)] for x in rng.choice(len(val_bank.ids), size=k_n, replace=False)]
        dur_m = 4.2
        pans = np.linspace(-0.7, 0.7, k_n)
        rng.shuffle(pans)
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        trks = []
        for ti, aid in enumerate(chosen):
            rec = val_bank.presets[aid]
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            ws = val_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=float(pans[ti]))
            rms_s = math.sqrt(float(np.mean(ws.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                ws = (ws * (0.11 / rms_s) * float(10.0 ** (float(rng.uniform(-4.0, 3.0)) / 20.0))).astype(np.float32)
            ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)] if bool(rec["intrinsic_dry"]) else "clean_dry"
            wf, im = s3d.apply_insert_fx_adj(ws, ic, rng, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            trks.append({"uid": aid, "notes": nt, "meta": rec, "ins_meta": im})
        bc = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bc, rng, sr=SR_DEFAULT, split="eval")
        poly_q.append({"wav": wmix, "dur_s": dur_m, "tracks": trks, "bus_meta": bm})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": poly_q}


def _build_ood_synth_fixtures_adj(seed: int = 41303) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    profs = list(v6d.UNSEEN_VAL_V6_SYNTH_PROFILES)
    catalog, dry_q, wet_q = [], [], []
    for idx, sp in enumerate(profs):
        uid = f"ood_{sp}"
        p_pool = list(range(30, 56)) if "bass" in sp else list(range(48, 78))
        n_c = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic")
        w_c = s3d._render_synth_v7_adj_clip(sp, n_c, dur_s=3.4, pan=0.0, gain_db=0.0, rng=rng)
        catalog.append({"uid": uid, "wav": w_c, "notes": n_c, "meta": {"is_bright_plucked": True}})
        n_d = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic")
        w_d = s3d._render_synth_v7_adj_clip(sp, n_d, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)), gain_db=float(rng.uniform(-6.0, 4.0)), rng=rng)
        dry_q.append({"uid": uid, "wav": w_d, "notes": n_d, "meta": {"is_bright_plucked": True}})
        for wi in range(2):
            n_w = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.6, n_notes=7, vel_mode="realistic")
            w_w = s3d._render_synth_v7_adj_clip(sp, n_w, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), gain_db=0.0, rng=rng)
            rms0 = math.sqrt(float(np.mean(w_w.astype(np.float64) ** 2)) + 1e-12)
            if rms0 > 1e-6:
                w_w = (w_w * (0.12 / rms0)).astype(np.float32)
            w_i, im = s3d.apply_insert_fx_adj(w_w, INSERT_FX_CLASSES[(idx + wi + 1) % len(INSERT_FX_CLASSES)], rng, sr=SR_DEFAULT, split="eval")
            w_b, bm = s3d.apply_bus_fx_adj(w_i, BUS_FX_CLASSES[(idx + wi + 1) % len(BUS_FX_CLASSES)], rng, sr=SR_DEFAULT, split="eval")
            wet_q.append({"uid": uid, "wav": w_b, "notes": n_w, "meta": {"is_bright_plucked": True}, "ins_meta": im, "bus_meta": bm})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": []}


def _eval_retrieval_bank(
    model: Any,
    kind: str,
    fix: Dict[str, Any],
    device: torch.device,
    is_vst3_val: bool = False,
    is_timgm: bool = False,
) -> Dict[str, Any]:
    with torch.no_grad():
        cat_embs, cat_uids = [], []
        for c in fix["catalog"]:
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(c["wav"]).to(device))
            o = _fwd(model, kind, b, [c["notes"]])
            cat_embs.append(o["e_timbre_dry"][0].cpu().numpy() if o["e_timbre_dry"] else np.zeros(64, dtype=np.float32))
            cat_uids.append(c["uid"])
        C_mat = np.stack(cat_embs, axis=0)
        u2i = {u: i for i, u in enumerate(cat_uids)}

        def _score_list(qlist: Sequence[Dict[str, Any]], pred_fn=None) -> Dict[str, Any]:
            embs, uids = [], []
            for q in qlist:
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(q["wav"]).to(device))
                o = _fwd(model, kind, b, [q["notes"]])
                if o["e_timbre_dry"]:
                    embs.append(o["e_timbre_dry"][0].cpu().numpy())
                    uids.append(q["uid"])
            res = gate_v10._score_retrieval(embs, uids, C_mat, u2i)
            if pred_fn is not None:
                bkt: Dict[str, Tuple[List[np.ndarray], List[str]]] = {}
                for e, q in zip(embs, qlist):
                    k = pred_fn(q)
                    if k is not None:
                        bkt.setdefault(k, ([], []))
                        bkt[k][0].append(e)
                        bkt[k][1].append(q["uid"])
                res["by_group"] = {k: gate_v10._score_retrieval(v[0], v[1], C_mat, u2i) for k, v in sorted(bkt.items())}
            return res

        sub_fn = (lambda q: str(q["meta"].get("val_stratum", "unknown"))) if is_vst3_val else (
            (lambda q: comp_v10._gm_family_name(comp_v10._prog_from_item(q))) if is_timgm else None
        )
        dry_res = _score_list(fix["dry_q"], pred_fn=sub_fn)
        wet_res = _score_list(fix["wet_q"], pred_fn=sub_fn)
        bright_q = [q for q in fix["wet_q"] if q["meta"].get("is_bright_plucked") or (is_vst3_val and float(q["meta"].get("hf_centroid_hz", 0.0)) >= 1400.0)]
        bright_res = _score_list(bright_q) if bright_q else {"n": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0}

        out: Dict[str, Any] = {
            "n_catalog": len(cat_uids),
            "solo_dry_to_dry": dry_res,
            "solo_wet_to_dry": wet_res,
            "solo_wet_bright_plucked": bright_res,
        }
        if fix["poly_q"]:
            o_embs, o_uids, p_embs, p_uids = [], [], [], []
            for pmix in fix["poly_q"]:
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(pmix["wav"]).to(device))
                gt_trks = [t["notes"] for t in pmix["tracks"]]
                oo = _fwd(model, kind, b, gt_trks)
                for ti, t in enumerate(pmix["tracks"]):
                    if ti < len(oo["e_timbre_dry"]):
                        o_embs.append(oo["e_timbre_dry"][ti].cpu().numpy())
                        o_uids.append(t["uid"])
                pr_trks = gate_v10._predict_h1_v8b_adj_clusters_matched_to_gt(model, b, gt_trks, float(pmix["dur_s"]))
                op = _fwd(model, kind, b, pr_trks)
                for ti, t in enumerate(pmix["tracks"]):
                    if ti < len(op["e_timbre_dry"]) and pr_trks[ti]:
                        p_embs.append(op["e_timbre_dry"][ti].cpu().numpy())
                        p_uids.append(t["uid"])
            o_sc = gate_v10._score_retrieval(o_embs, o_uids, C_mat, u2i)
            p_sc = gate_v10._score_retrieval(p_embs, p_uids, C_mat, u2i)
            out["poly_oracle_gt"] = o_sc
            out["poly_pred_h1_v8b_adj"] = p_sc
            out["poly_oracle_minus_pred_top1_pts"] = round(100.0 * (o_sc["top1"] - p_sc["top1"]), 2)
        return out


# =============================================================================
# 2. FX SUITE: CV-REGULARIZED LEAKAGE PROBES + SEPARATE `bus_axis`/`ins_axis` + CLIP-GLOBAL ABLATION (`D-S32BADJ-P1/P2`)
# =============================================================================
def _cv_reg_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, mode: str) -> Dict[str, Any]:
    """`5`-fold GroupKFold CV-regularized continuous regression probe (`Ridge`, `RBF-SVR`, `alpha-tuned MLP`, `kNN 5/15`)."""
    gkf = GroupKFold(n_splits=5)
    preds_all: Dict[str, np.ndarray] = {
        "ridge": np.zeros_like(y),
        "rbf_svr": np.zeros_like(y),
        "mlp_tuned": np.zeros_like(y),
        "knn5": np.zeros_like(y),
        "knn15": np.zeros_like(y),
    }
    ridge_alphas = np.logspace(-2, 4, 13)
    svr_cs = (0.1, 1.0, 10.0)
    mlp_alphas = (0.01, 0.1, 1.0, 10.0)

    for tr_i, te_i in gkf.split(X, y, groups):
        Xtr, Xte, ytr, yte = X[tr_i], X[te_i], y[tr_i], y[te_i]
        gtr = groups[tr_i]
        inner = GroupKFold(n_splits=3)

        # 1. CV-selected Ridge
        best_a, best_s = 1.0, -1e9
        for a in ridge_alphas:
            scs = []
            for itr, iva in inner.split(Xtr, ytr, gtr):
                m = make_pipeline(StandardScaler(), Ridge(alpha=float(a))).fit(Xtr[itr], ytr[itr])
                scs.append(float(r2_score(ytr[iva], m.predict(Xtr[iva]))))
            if float(np.mean(scs)) > best_s:
                best_s = float(np.mean(scs)); best_a = float(a)
        preds_all["ridge"][te_i] = make_pipeline(StandardScaler(), Ridge(alpha=best_a)).fit(Xtr, ytr).predict(Xte)

        # 2. CV-selected RBF-SVR
        best_c, best_s = 1.0, -1e9
        for c in svr_cs:
            scs = []
            for itr, iva in inner.split(Xtr, ytr, gtr):
                m = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=float(c), gamma="scale")).fit(Xtr[itr], ytr[itr])
                scs.append(float(r2_score(ytr[iva], m.predict(Xtr[iva]))))
            if float(np.mean(scs)) > best_s:
                best_s = float(np.mean(scs)); best_c = float(c)
        preds_all["rbf_svr"][te_i] = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=best_c, gamma="scale")).fit(Xtr, ytr).predict(Xte)

        # 3. CV-selected alpha-tuned MLPRegressor
        best_ma, best_s = 1.0, -1e9
        for ma in mlp_alphas:
            scs = []
            for itr, iva in inner.split(Xtr, ytr, gtr):
                m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=float(ma), max_iter=260, random_state=42)).fit(Xtr[itr], ytr[itr])
                scs.append(float(r2_score(ytr[iva], m.predict(Xtr[iva]))))
            if float(np.mean(scs)) > best_s:
                best_s = float(np.mean(scs)); best_ma = float(ma)
        preds_all["mlp_tuned"][te_i] = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=best_ma, max_iter=260, random_state=42)).fit(Xtr, ytr).predict(Xte)

        # 4. kNN (5, 15) cosine
        preds_all["knn5"][te_i] = KNeighborsRegressor(n_neighbors=5, metric="cosine").fit(Xtr, ytr).predict(Xte)
        preds_all["knn15"][te_i] = KNeighborsRegressor(n_neighbors=15, metric="cosine").fit(Xtr, ytr).predict(Xte)

    nz = y > 1e-4
    overall = {k: round(float(r2_score(y, pr)), 4) for k, pr in preds_all.items()}
    cond_nz = {k: round(float(r2_score(y[nz], pr[nz])), 4) if int(np.sum(nz)) >= 10 else 0.0 for k, pr in preds_all.items()}
    return {
        "target": mode,
        "n_all": int(len(y)),
        "n_nonzero": int(np.sum(nz)),
        "r2_overall": overall,
        "r2_nonzero_cond": cond_nz,
        "best_r2_overall": round(max(overall.values()), 4),
        "best_r2_nonzero_cond": round(max(cond_nz.values()), 4),
    }


def _build_fx_fixtures_adj(tm_bank: s3d.SF2Step3BankAdj, val_bank: s3d.AnonVST3CacheBankAdj, seed: int = 41404) -> Dict[str, Any]:
    """Pre-render ALL FX leakage, `K=2` disentanglement, and `32`-track SF2+`.vst3` dry null clips ONCE for matched-observer reuse."""
    rng = np.random.default_rng(seed)
    dry_sources: List[Tuple[str, str, Any]] = []
    for p in tm_bank.progs[:30]:
        dry_sources.append((tm_bank.meta[p]["patch_uid"], "sf2", p))
    dry_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("intrinsic_dry", False))]
    for aid in dry_vids[:20]:
        dry_sources.append((aid, "vst3", aid))

    fx_modes = [
        ("clean_dry", "bus_dry"),
        ("overdrive_sat", "bus_dry"),
        ("chorus_mod", "bus_dry"),
        ("delay_echo", "bus_dry"),
        ("clean_dry", "bus_reverb"),
        ("clean_dry", "bus_comp"),
        ("overdrive_sat", "bus_reverb_comp"),
        ("chorus_mod", "bus_reverb"),
    ]
    probe_clips = []
    for uid, src, key in dry_sources[:25]:
        for mi, (ic, bc) in enumerate(fx_modes):
            dur_s = 3.4
            if src == "sf2":
                m = tm_bank.meta[key]
                nt = s3d._sample_phrase_notes_adj(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=dur_s, n_notes=6, vel_mode="realistic")
                w0 = tm_bank.render_track_phrase(key, nt, dur_s=dur_s, pan=float(rng.uniform(-0.6, 0.6)))
            else:
                sus_p, _, _ = val_bank.available_pitches_and_vels(key)
                nt = val_bank.to_sounding_notes(key, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=dur_s, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                w0 = val_bank.render_track_phrase(key, nt, dur_s=dur_s, pan=float(rng.uniform(-0.6, 0.6)))
            rms0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
            if rms0 > 1e-6:
                w0 = (w0 * (0.13 / rms0)).astype(np.float32)
            wi, im = s3d.apply_insert_fx_adj(w0, ic, rng, sr=SR_DEFAULT, split="eval")
            wb, bm = s3d.apply_bus_fx_adj(wi, bc, rng, sr=SR_DEFAULT, split="eval")
            probe_clips.append({
                "uid": uid, "wav": wb, "notes": nt, "mode_idx": mi,
                "ins_idx": int(im["insert_idx"]), "bus_idx": int(bm["bus_idx"]),
                "rt60": float(bm["bus_rt60_s"]), "drive_db": float(im["drive_db"]),
            })

    # `K = 2` heterogeneous-insert + shared-bus mixes (`36` mixes)
    rng_k = np.random.default_rng(seed + 505)
    k2_mixes = []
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
                nt = s3d._sample_phrase_notes_adj(list(range(m["p_lo"], m["p_hi"] + 1)), rng_k, dur_s=dur_m, n_notes=6, vel_mode="realistic")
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
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bus_c, rng_k, sr=SR_DEFAULT, split="eval")
        k2_mixes.append({"wav": wmix, "dur_s": dur_m, "gt_trks": gt_trks, "ins_metas": ins_metas, "bus_meta": bm})

    # Clean-Dry Bright/Long-Release Null (`32` tracks = `16` SF2 + `16` real `Offline-Val .vst3` intrinsic-dry!)
    rng_null = np.random.default_rng(seed + 808)
    null_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
    if len(null_progs) < 4:
        null_progs = tm_bank.progs[:8]
    null_clips = []
    for _ in range(8):
        p1, p2 = [null_progs[int(x)] for x in rng_null.choice(len(null_progs), size=2, replace=False)]
        m1, m2 = tm_bank.meta[p1], tm_bank.meta[p2]
        n1 = s3d._sample_phrase_notes_adj(list(range(m1["p_lo"], m1["p_hi"] + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        n2 = s3d._sample_phrase_notes_adj(list(range(m2["p_lo"], m2["p_hi"] + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=-0.6)
        w2 = tm_bank.render_track_phrase(p2, n2, dur_s=4.0, pan=+0.6)
        null_clips.append({"source": "sf2", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2]})
    # `16` tracks (`8` `K=2` mixes) strictly from real intrinsic-dry `Offline-Val .vst3` presets!
    dry_vst_bright = sorted(dry_vids, key=lambda aid: -float(val_bank.presets[aid].get("hf_centroid_hz", 0.0)))[: max(8, len(dry_vids) // 2)]
    for _ in range(8):
        a1, a2 = [dry_vst_bright[int(x)] for x in rng_null.choice(len(dry_vst_bright), size=2, replace=False)]
        s1, _, _ = val_bank.available_pitches_and_vels(a1)
        s2, _, _ = val_bank.available_pitches_and_vels(a2)
        n1 = val_bank.to_sounding_notes(a1, s3d._sample_phrase_notes_adj(s1, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
        n2 = val_bank.to_sounding_notes(a2, s3d._sample_phrase_notes_adj(s2, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
        w1 = val_bank.render_track_phrase(a1, n1, dur_s=4.0, pan=-0.6)
        w2 = val_bank.render_track_phrase(a2, n2, dur_s=4.0, pan=+0.6)
        null_clips.append({"source": "vst3", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2]})

    return {"probe_clips": probe_clips, "k2_mixes": k2_mixes, "null_clips": null_clips, "n_fx_modes": len(fx_modes)}


def _eval_fx_suite_adj(model: Any, kind: str, fx_fix: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    with torch.no_grad():
        # 1. Extract timbre embeddings for CV-regularized FX-leakage probes & anti-collapse margin
        X_list, y_mode, y_ins, y_bus, y_rt60, y_drv, groups, fx_keys = [], [], [], [], [], [], [], []
        for cl in fx_fix["probe_clips"]:
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(cl["wav"]).to(device))
            o = _fwd(model, kind, b, [cl["notes"]])
            if not o["e_timbre_dry"]:
                continue
            X_list.append(o["e_timbre_dry"][0].cpu().numpy())
            y_mode.append(cl["mode_idx"])
            y_ins.append(cl["ins_idx"])
            y_bus.append(cl["bus_idx"])
            y_rt60.append(cl["rt60"])
            y_drv.append(cl["drive_db"])
            groups.append(cl["uid"])
            fx_keys.append((cl["ins_idx"], cl["bus_idx"]))

        X_arr = np.stack(X_list, axis=0)
        ym_arr = np.array(y_mode, dtype=np.int64)
        yr_arr = np.array(y_rt60, dtype=np.float64)
        yd_arr = np.array(y_drv, dtype=np.float64)
        g_arr = np.array(groups)

        gkf = GroupKFold(n_splits=5)
        logreg_accs, mlp_accs, knn5_accs, knn15_accs = [], [], [], []
        for tr_i, te_i in gkf.split(X_arr, ym_arr, g_arr):
            Xtr, Xte, ytr, yte = X_arr[tr_i], X_arr[te_i], ym_arr[tr_i], ym_arr[te_i]
            gtr = g_arr[tr_i]
            # CV-selected LogisticRegression
            best_c, best_s = 1.0, -1.0
            inner = GroupKFold(n_splits=3)
            for c in (0.1, 1.0, 10.0):
                scs = [float(accuracy_score(ytr[iva], make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                if float(np.mean(scs)) > best_s:
                    best_s = float(np.mean(scs)); best_c = c
            logreg_accs.append(float(accuracy_score(yte, make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=500)).fit(Xtr, ytr).predict(Xte))))

            # CV-selected alpha-tuned MLPClassifier
            best_a, best_s = 0.1, -1.0
            for a in (1e-3, 1e-2, 1e-1, 1.0):
                scs = [float(accuracy_score(ytr[iva], make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=a, max_iter=300, random_state=42)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                if float(np.mean(scs)) > best_s:
                    best_s = float(np.mean(scs)); best_a = a
            mlp_accs.append(float(accuracy_score(yte, make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=best_a, max_iter=300, random_state=42)).fit(Xtr, ytr).predict(Xte))))

            knn5_accs.append(float(accuracy_score(yte, KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(Xtr, ytr).predict(Xte))))
            knn15_accs.append(float(accuracy_score(yte, KNeighborsClassifier(n_neighbors=15, metric="cosine").fit(Xtr, ytr).predict(Xte))))

        rt60_probe = _cv_reg_r2(X_arr, yr_arr, g_arr, mode="rt60_s")
        drv_probe = _cv_reg_r2(X_arr, yd_arr, g_arr, mode="drive_db")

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

        # 2. `K = 2` Strictly Separate `bus_axis` and `ins_axis` + Clip-Global Bus Ablation (`C3`, `C5`)
        def _score_k2(use_pred: bool, ablate_glob: bool = False) -> Dict[str, Any]:
            ins_ok = ins_tot = bus_ok = bus_tot = 0
            ins_cm = np.zeros((len(INSERT_FX_CLASSES), len(INSERT_FX_CLASSES)), dtype=np.int64)
            bus_cm = np.zeros((len(BUS_FX_CLASSES), len(BUS_FX_CLASSES)), dtype=np.int64)
            rt_gt, rt_pr, drv_gt, drv_pr = [], [], [], []
            bus_same_mix_cos, ins_diff_same_mix_cos = [], []
            all_bus_recs: List[Tuple[int, np.ndarray]] = []
            all_ins_recs: List[Tuple[int, int, np.ndarray]] = []

            for mi, mx in enumerate(fx_fix["k2_mixes"]):
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(mx["wav"]).to(device))
                trks = gate_v10._predict_h1_v8b_adj_clusters_matched_to_gt(model, b, mx["gt_trks"], float(mx["dur_s"])) if use_pred else mx["gt_trks"]
                o = _fwd(model, kind, b, trks, ablate_bus_global=ablate_glob)
                if len(o["e_fx_bus"]) < 2:
                    continue
                eb0, eb1 = o["e_fx_bus"][0].cpu().numpy(), o["e_fx_bus"][1].cpu().numpy()
                ei0, ei1 = o["e_fx_insert"][0].cpu().numpy(), o["e_fx_insert"][1].cpu().numpy()
                bus_same_mix_cos.append(float(np.dot(eb0, eb1)))
                ins_diff_same_mix_cos.append(float(np.dot(ei0, ei1)))
                bm = mx["bus_meta"]
                all_bus_recs.append((int(bm["bus_idx"]), eb0))
                all_ins_recs.append((mi, int(mx["ins_metas"][0]["insert_idx"]), ei0))
                all_ins_recs.append((mi, int(mx["ins_metas"][1]["insert_idx"]), ei1))
                for ti in (0, 1):
                    gt_i = int(mx["ins_metas"][ti]["insert_idx"])
                    pr_i = int(torch.argmax(o["insert_fam_logits"][ti]).item())
                    gt_b = int(bm["bus_idx"])
                    pr_b = int(torch.argmax(o["bus_fam_logits"][ti]).item())
                    ins_cm[gt_i, pr_i] += 1
                    bus_cm[gt_b, pr_b] += 1
                    ins_ok += int(pr_i == gt_i); ins_tot += 1
                    bus_ok += int(pr_b == gt_b); bus_tot += 1
                    rt_gt.append(float(bm["bus_rt60_s"]))
                    rt_pr.append(float(o["bus_rt60_norm"][ti].item()) * 2.5)
                    drv_gt.append(float(mx["ins_metas"][ti]["drive_db"]))
                    drv_pr.append(float(o["insert_drive_norm"][ti].item()) * 24.0)

            bus_diff_mix_cos = [
                float(np.dot(all_bus_recs[i][1], all_bus_recs[j][1]))
                for i in range(len(all_bus_recs)) for j in range(i + 1, len(all_bus_recs))
                if all_bus_recs[i][0] != all_bus_recs[j][0]
            ]
            ins_same_diff_mix_cos = [
                float(np.dot(all_ins_recs[i][2], all_ins_recs[j][2]))
                for i in range(len(all_ins_recs)) for j in range(i + 1, len(all_ins_recs))
                if all_ins_recs[i][1] == all_ins_recs[j][1] and all_ins_recs[i][0] != all_ins_recs[j][0]
            ]
            b_same = float(np.mean(bus_same_mix_cos)) if bus_same_mix_cos else 0.0
            b_diff = float(np.mean(bus_diff_mix_cos)) if bus_diff_mix_cos else 0.0
            i_same = float(np.mean(ins_same_diff_mix_cos)) if ins_same_diff_mix_cos else 0.0
            i_diff = float(np.mean(ins_diff_same_mix_cos)) if ins_diff_same_mix_cos else 0.0
            rt_gt_a, rt_pr_a = np.array(rt_gt), np.array(rt_pr)
            dr_gt_a, dr_pr_a = np.array(drv_gt), np.array(drv_pr)
            r_rt = float(np.corrcoef(rt_gt_a, rt_pr_a)[0, 1]) if np.std(rt_pr_a) > 1e-6 else 0.0
            r_dr = float(np.corrcoef(dr_gt_a, dr_pr_a)[0, 1]) if np.std(dr_pr_a) > 1e-6 else 0.0
            nz_rt = rt_gt_a > 1e-4
            nz_dr = dr_gt_a > 1e-4
            r_rt_nz = float(np.corrcoef(rt_gt_a[nz_rt], rt_pr_a[nz_rt])[0, 1]) if (np.sum(nz_rt) >= 4 and np.std(rt_pr_a[nz_rt]) > 1e-6) else 0.0
            r_dr_nz = float(np.corrcoef(dr_gt_a[nz_dr], dr_pr_a[nz_dr])[0, 1]) if (np.sum(nz_dr) >= 4 and np.std(dr_pr_a[nz_dr]) > 1e-6) else 0.0
            return {
                "insert_fam_acc": round(float(ins_ok) / max(1, ins_tot), 4),
                "bus_fam_acc": round(float(bus_ok) / max(1, bus_tot), 4),
                "rt60_pearson_r": round(r_rt, 4),
                "rt60_pearson_r_nonzero": round(r_rt_nz, 4),
                "drive_pearson_r": round(r_dr, 4),
                "drive_pearson_r_nonzero": round(r_dr_nz, 4),
                "bus_cross_track_cos": round(b_same, 4),
                "bus_diff_fx_cos": round(b_diff, 4),
                "bus_axis_margin": round(b_same - b_diff, 4),
                "insert_same_fx_diff_mix_cos": round(i_same, 4),
                "insert_diff_fx_same_mix_cos": round(i_diff, 4),
                "ins_axis_margin": round(i_same - i_diff, 4),
                "insert_confusion": {"classes": list(INSERT_FX_CLASSES), "matrix": ins_cm.tolist()},
                "bus_confusion": {"classes": list(BUS_FX_CLASSES), "matrix": bus_cm.tolist()},
            }

        k2_oracle = _score_k2(use_pred=False, ablate_glob=False)
        k2_pred = _score_k2(use_pred=True, ablate_glob=False)
        k2_oracle_no_glob = _score_k2(use_pred=False, ablate_glob=True) if kind == "adj" else None

        # 3. Clean-Dry Bright/Long-Release Null (`32` tracks: `16` SF2 + `16` real `.vst3`)
        null_by_src: Dict[str, Dict[str, int]] = {"sf2": {"fd": 0, "fr": 0, "n": 0}, "vst3": {"fd": 0, "fr": 0, "n": 0}}
        for nc in fx_fix["null_clips"]:
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(nc["wav"]).to(device))
            o = _fwd(model, kind, b, nc["tracks"])
            rec = null_by_src[nc["source"]]
            for ti in range(len(o["insert_fam_logits"])):
                pi = int(torch.argmax(o["insert_fam_logits"][ti]).item())
                pb = int(torch.argmax(o["bus_fam_logits"][ti]).item())
                pwet = float(torch.sigmoid(o["bus_wet_logit"][ti]).item())
                rec["fd"] += int(pi == 1)
                rec["fr"] += int((pb in (1, 3)) or (pi == 4) or (pwet >= 0.5))
                rec["n"] += 1
        tot_n = null_by_src["sf2"]["n"] + null_by_src["vst3"]["n"]
        tot_fd = null_by_src["sf2"]["fd"] + null_by_src["vst3"]["fd"]
        tot_fr = null_by_src["sf2"]["fr"] + null_by_src["vst3"]["fr"]

        return {
            "n_probe_samples": len(groups),
            "fx_mode_chance": round(1.0 / float(fx_fix["n_fx_modes"]), 4),
            "timbre_fx_leakage_logreg": round(float(np.mean(logreg_accs)), 4),
            "timbre_fx_leakage_mlp_tuned": round(float(np.mean(mlp_accs)), 4),
            "timbre_fx_leakage_knn5": round(float(np.mean(knn5_accs)), 4),
            "timbre_fx_leakage_knn15": round(float(np.mean(knn15_accs)), 4),
            "timbre_rt60_cv_probes": rt60_probe,
            "timbre_drive_cv_probes": drv_probe,
            "anti_collapse_cos_same_patch_diff_fx": round(cos_same_p, 4),
            "anti_collapse_cos_diff_patch_same_fx": round(cos_same_fx, 4),
            "anti_collapse_margin": round(anti_collapse_margin, 4),
            "k2_oracle_gt": k2_oracle,
            "k2_pred_h1_v8b_adj": k2_pred,
            "k2_oracle_gt_ablate_bus_global": k2_oracle_no_glob,
            "clean_dry_bright_long_null": {
                "n_tracks": tot_n,
                "false_drive_rate": round(float(tot_fd) / max(1, tot_n), 4),
                "false_reverb_rate": round(float(tot_fr) / max(1, tot_n), 4),
                "max_false_fx_rate": round(float(max(tot_fd, tot_fr)) / max(1, tot_n), 4),
                "sf2_only": {
                    "n": null_by_src["sf2"]["n"],
                    "max_false_fx_rate": round(float(max(null_by_src["sf2"]["fd"], null_by_src["sf2"]["fr"])) / max(1, null_by_src["sf2"]["n"]), 4),
                },
                "vst3_only": {
                    "n": null_by_src["vst3"]["n"],
                    "max_false_fx_rate": round(float(max(null_by_src["vst3"]["fd"], null_by_src["vst3"]["fr"])) / max(1, null_by_src["vst3"]["n"]), 4),
                },
            },
        }


# =============================================================================
# 3. VELOCITY SUITE: MULTI-SEED NARROW/WIDE + `NMAE` + AUDIO-ONLY CURVE-INVERSION `MAE_abs` + DUAL ABSTENTION (`D-S32BADJ-P3`)
# =============================================================================
def _measure_note_s0_h4_db(model: Any, wav: np.ndarray, notes: Sequence[Dict[str, Any]], device: torch.device) -> np.ndarray:
    """Measure calibrated Parseval `s0_h4_db` peak over each note's `[t0 : t0+8]` attack (audio-only curve calibration!)."""
    b = model.extract_frozen_core_frame_bundle(torch.from_numpy(wav).to(device))
    s0_h4 = b["s0_harm4_db_key"]  # (T, 92)
    T = int(s0_h4.shape[0])
    vals = []
    for ev in notes:
        ki = int(ev["pitch_midi"]) - MIDI_LO_V8
        t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / 0.01))))
        t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / 0.01))))
        tae = min(T, max(t0 + 2, min(t1, t0 + 8)))
        vals.append(float(torch.max(s0_h4[t0:tae, ki]).item()))
    return np.array(vals, dtype=np.float64)


def _invert_dry_curve(obs_db: np.ndarray, cal_vels: np.ndarray, cal_dbs: np.ndarray) -> float:
    """Strictly audio-only monotonic dry-catalog loudness-curve inversion for `v_mean_hat_audio` (`C4`)!"""
    # Ensure monotonic ascending in dB
    order = np.argsort(cal_dbs)
    xs = cal_dbs[order]
    ys = cal_vels[order]
    est_vs = np.interp(obs_db, xs, ys)
    return float(np.mean(est_vs))


def _eval_velocity_suite_adj(
    model: Any,
    kind: str,
    tm_bank: s3d.SF2Step3BankAdj,
    val_bank: s3d.AnonVST3CacheBankAdj,
    device: torch.device,
    seed: int = 41505,
) -> Dict[str, Any]:
    with torch.no_grad():
        rng = np.random.default_rng(seed)
        cal_grid = np.array([32.0, 56.0, 80.0, 104.0, 124.0], dtype=np.float64)

        def _score_clip(
            wav: np.ndarray,
            notes: Sequence[Dict[str, Any]],
            cal_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            fixed_prior_off: Optional[float] = None,
        ) -> Optional[Dict[str, float]]:
            if len(notes) < 4:
                return None
            v_gt = np.array([float(n["vel"]) for n in notes], dtype=np.float64)
            if float(np.std(v_gt)) < 5.0:
                return None
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(wav).to(device))
            o = _fwd(model, kind, b, [notes])
            if not o["vel_rel_preds"] or len(o["vel_rel_preds"][0]) != len(notes):
                return None
            v_pr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
            vc = v_gt - np.mean(v_gt)
            r = float(np.corrcoef(v_pr, vc)[0, 1]) if np.std(v_pr) > 1e-6 else 0.0
            rho = float(spearmanr(v_pr, vc).statistic) if np.std(v_pr) > 1e-6 else 0.0
            if not math.isfinite(rho):
                rho = 0.0
            mae_rel = float(np.mean(np.abs(v_pr - vc)))
            mae_null_rel = float(np.mean(np.abs(vc)))
            nmae = mae_rel / max(1e-6, mae_null_rel)
            # Genuine audio-only dry-catalog loudness-curve inversion `MAE_abs` (`C4`)!
            mae_abs_inv = float("nan")
            mae_null_abs = float(np.mean(np.abs(80.0 - v_gt)))
            if cal_curve is not None:
                s0_h4 = b["s0_harm4_db_key"]
                T = int(s0_h4.shape[0])
                obs_db = []
                for ev in notes:
                    ki = int(ev["pitch_midi"]) - MIDI_LO_V8
                    t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / 0.01))))
                    t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / 0.01))))
                    tae = min(T, max(t0 + 2, min(t1, t0 + 8)))
                    obs_db.append(float(torch.max(s0_h4[t0:tae, ki]).item()))
                v_mean_audio = _invert_dry_curve(np.array(obs_db, dtype=np.float64), cal_curve[0], cal_curve[1])
                v_abs_hat = np.clip(v_mean_audio + v_pr, 1.0, 127.0)
                mae_abs_inv = float(np.mean(np.abs(v_abs_hat - v_gt)))
            elif fixed_prior_off is not None:
                mae_abs_inv = float(np.mean(np.abs((fixed_prior_off + v_pr) - v_gt)))
            dyn_p = _get_clip_dyn_prob(o, kind, 0)
            return {
                "r": r, "rho": rho, "mae_rel": mae_rel, "mae_null": mae_null_rel, "nmae": nmae,
                "mae_abs_inv": mae_abs_inv, "mae_null_abs": mae_null_abs,
                "clip_dyn_p": dyn_p if dyn_p is not None else -1.0,
            }

        def _agg(rows: List[Dict[str, float]]) -> Dict[str, Any]:
            if not rows:
                return {"n": 0, "r": 0.0, "rho": 0.0, "mae_rel": 99.0, "mae_null": 0.0, "nmae": 9.9, "mae_abs_inv": 99.0, "mae_null_abs": 0.0}
            abs_vals = [x["mae_abs_inv"] for x in rows if math.isfinite(x["mae_abs_inv"])]
            return {
                "n": len(rows),
                "r": round(float(np.mean([x["r"] for x in rows])), 4),
                "rho": round(float(np.mean([x["rho"] for x in rows])), 4),
                "mae_rel": round(float(np.mean([x["mae_rel"] for x in rows])), 3),
                "mae_null": round(float(np.mean([x["mae_null"] for x in rows])), 3),
                "nmae": round(float(np.mean([x["nmae"] for x in rows])), 4),
                "mae_abs_inv": round(float(np.mean(abs_vals)), 3) if abs_vals else 99.0,
                "mae_null_abs": round(float(np.mean([x["mae_null_abs"] for x in rows])), 3),
            }

        # 1. `TimGM6mb` Broad Orchestral Multi-Seed (`5` phrases/patch) Narrow vs Wide + Fixed-Threshold Bus Comp + Curve-Inversion `MAE_abs`
        resp_tm = [p for p in tm_bank.progs if tm_bank.meta[p]["vel_identifiable"]]
        # Stratified sample across ALL orchestral families (piano, chrom, gtr, bass, strings, brass, reeds, leads — NOT [:36]!)
        fam_bkts: Dict[str, List[int]] = {}
        for p in resp_tm:
            fam_bkts.setdefault(comp_v10._gm_family_name(p), []).append(p)
        picked_tm: List[int] = []
        for fn in sorted(fam_bkts.keys()):
            picked_tm.extend(fam_bkts[fn][:4])
        picked_tm = picked_tm[:32]

        tm_narrow, tm_wide, tm_comp = [], [], []
        tm_by_fam: Dict[str, List[Dict[str, float]]] = {}
        dyn_pos_probs: List[float] = []

        for p in picked_tm:
            m = tm_bank.meta[p]
            p_pool = list(range(m["p_lo"], m["p_hi"] + 1))
            # Out-of-sample dry catalog loudness curve calibration (`5` isolated reference notes at `p_center`)
            cal_notes = [
                {"pitch_midi": int(m["p_center"]), "onset_s": round(0.10 + 0.55 * i, 4), "offset_s": round(0.45 + 0.55 * i, 4), "vel": int(v)}
                for i, v in enumerate(cal_grid)
            ]
            w_cal = tm_bank.render_track_phrase(p, cal_notes, dur_s=3.2, pan=0.0, gain_db=0.0)
            cal_dbs = _measure_note_s0_h4_db(model, w_cal, cal_notes, device)
            cal_curve = (cal_grid, cal_dbs)

            fam = comp_v10._gm_family_name(p)
            for si in range(5):
                # Narrow-register (`<= 16 st`, realistic velocity spread `sigma_v ~ 14..18`)
                nt_n = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", max_span_st=16)
                w_n = tm_bank.render_track_phrase(p, nt_n, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)), gain_db=0.0)
                rn = _score_clip(w_n, nt_n, cal_curve=cal_curve)
                if rn:
                    tm_narrow.append(rn)
                    tm_by_fam.setdefault(fam, []).append(rn)
                    if rn["clip_dyn_p"] >= 0.0:
                        dyn_pos_probs.append(rn["clip_dyn_p"])

                # Wide-register (`full` range)
                nt_w = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", max_span_st=None)
                w_w = tm_bank.render_track_phrase(p, nt_w, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)), gain_db=0.0)
                rw = _score_clip(w_w, nt_w, cal_curve=cal_curve)
                if rw:
                    tm_wide.append(rw)

                # Fixed-threshold bus-compressed (`NO 0.16 RMS pre-norm!`, `3:1..6:1`, realistic native mix headroom!)
                if si < 2:
                    rms_n = math.sqrt(float(np.mean(w_n.astype(np.float64) ** 2)) + 1e-12)
                    w_op = (w_n * (0.14 / max(rms_n, 1e-6)) * float(10.0 ** (float(rng.uniform(-4.0, 4.0)) / 20.0))).astype(np.float32)
                    w_cp = s3d.apply_bus_compressor_adj(w_op, ratio=float(rng.uniform(3.0, 6.0)), thresh_db=float(rng.uniform(-24.0, -18.0)), sr=SR_DEFAULT, split="eval")
                    rc = _score_clip(w_cp, nt_n, cal_curve=None)
                    if rc:
                        tm_comp.append(rc)

        # 2. `Offline-Val .vst3` Multi-Seed (`5` phrases/patch) Narrow (same-pitch `p_center`, 0 leap!) vs Wide (`[17,52,84]`) + Curve-Inversion `MAE_abs`
        vst_narrow, vst_wide, vst_comp = [], [], []
        vst_narrow_by_strat: Dict[str, List[Dict[str, float]]] = {}
        resp_vids = [aid for aid in val_bank.ids if bool(val_bank.presets[aid].get("vel_identifiable", False))]
        for aid in resp_vids:
            rec = val_bank.presets[aid]
            strat = str(rec.get("val_stratum", "unknown"))
            sus_p, vel_map, _ = val_bank.available_pitches_and_vels(aid)
            vp = sorted(vel_map.keys()) if vel_map else sus_p[:2]
            pc_v = int(rec["p_center"]) if int(rec["p_center"]) in vel_map else vp[len(vp) // 2]

            # Out-of-sample dry catalog loudness curve at `pc_v` (`5` cached native vel layers!)
            cal_v_raw = [
                {"pitch_midi": pc_v, "onset_s": round(0.10 + 0.55 * i, 4), "offset_s": round(0.45 + 0.55 * i, 4), "vel": int(v)}
                for i, v in enumerate(cal_grid)
            ]
            cal_v_snd = val_bank.to_sounding_notes(aid, cal_v_raw)
            w_cal = val_bank.render_track_phrase(aid, cal_v_snd, dur_s=3.2, pan=0.0)
            cal_dbs = _measure_note_s0_h4_db(model, w_cal, cal_v_snd, device)
            cal_curve = (cal_grid, cal_dbs)

            for si in range(5):
                # Narrow (`p_center`, `0` semitone register leap -> pure `.vst3` velocity dynamics!)
                nt_nr = s3d._sample_phrase_notes_adj([pc_v], rng, dur_s=4.0, n_notes=8, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124])
                for ev in nt_nr:
                    av = vel_map.get(ev["pitch_midi"])
                    if av:
                        ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
                nt_n = val_bank.to_sounding_notes(aid, nt_nr)
                w_n = val_bank.render_track_phrase(aid, nt_n, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)))
                rn = _score_clip(w_n, nt_n, cal_curve=cal_curve)
                if rn:
                    vst_narrow.append(rn)
                    vst_narrow_by_strat.setdefault(strat, []).append(rn)
                    if rn["clip_dyn_p"] >= 0.0:
                        dyn_pos_probs.append(rn["clip_dyn_p"])

                # Wide (`[17, 52, 84]` multi-register leap)
                nt_wr = s3d._sample_phrase_notes_adj(vp, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124])
                for ev in nt_wr:
                    av = vel_map.get(ev["pitch_midi"])
                    if av:
                        ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
                nt_w = val_bank.to_sounding_notes(aid, nt_wr)
                w_w = val_bank.render_track_phrase(aid, nt_w, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)))
                rw = _score_clip(w_w, nt_w, cal_curve=None)
                if rw:
                    vst_wide.append(rw)

                # Fixed-threshold bus-compressed (NO `0.16 RMS` pre-norm!)
                if si < 2:
                    rms_n = math.sqrt(float(np.mean(w_n.astype(np.float64) ** 2)) + 1e-12)
                    w_op = (w_n * (0.14 / max(rms_n, 1e-6)) * float(10.0 ** (float(rng.uniform(-4.0, 4.0)) / 20.0))).astype(np.float32)
                    w_cp = s3d.apply_bus_compressor_adj(w_op, ratio=float(rng.uniform(3.0, 6.0)), thresh_db=float(rng.uniform(-24.0, -18.0)), sr=SR_DEFAULT, split="eval")
                    rc = _score_clip(w_cp, nt_n, cal_curve=None)
                    if rc:
                        vst_comp.append(rc)

        # 3. Unseen Real-Acoustic `MAESTRO validation` (`6` pieces, `18` windows; `0` test!)
        m_eval_cat = s3d.MaestroVelocityCatalog(split_mode="eval_val_test")
        m_tr_cat = s3d.MaestroVelocityCatalog(split_mode="train")
        m_tr_means = []
        for rec in m_tr_cat.records[:10]:
            sw = m_tr_cat.sample_window(rec, rng, dur_s=4.5, sr=SR_DEFAULT)
            if sw:
                m_tr_means.append(float(np.mean([n["vel"] for n in sw[1]])))
        maestro_tr_mean = float(np.mean(m_tr_means)) if m_tr_means else 68.0
        maestro_dry, maestro_comp = [], []
        for rec in m_eval_cat.records:
            for _ in range(3):
                sw = m_eval_cat.sample_window(rec, rng, dur_s=5.0, sr=SR_DEFAULT)
                if sw:
                    rm = _score_clip(sw[0], sw[1], cal_curve=None, fixed_prior_off=maestro_tr_mean)
                    if rm:
                        maestro_dry.append(rm)
                    rms_m = math.sqrt(float(np.mean(sw[0].astype(np.float64) ** 2)) + 1e-12)
                    w_op = (sw[0] * (0.14 / max(rms_m, 1e-6))).astype(np.float32)
                    w_cm = s3d.apply_bus_compressor_adj(w_op, ratio=4.0, thresh_db=-21.0, sr=SR_DEFAULT, split="eval")
                    rcm = _score_clip(w_cm, sw[1], cal_curve=None, fixed_prior_off=maestro_tr_mean)
                    if rcm:
                        maestro_comp.append(rcm)

        # 4. `equal_vel` Multi-Register Neutrality (`MIDI 36..84` fixed `vel = 80` on `24` diverse SF2 + `12` `.vst3`)
        eq_sf2_bias, eq_sf2_sslope, eq_sf2_aslope = [], [], []
        multi_tm = [p for p in picked_tm if tm_bank.meta[p]["p_lo"] <= 48 and tm_bank.meta[p]["p_hi"] >= 72]
        if len(multi_tm) < 16:
            multi_tm = picked_tm
        for p in multi_tm[:24]:
            eq_p = [36, 43, 48, 55, 60, 67, 72, 79, 84]
            eq_n = [{"pitch_midi": pm, "onset_s": round(0.10 + 0.42 * i, 4), "offset_s": round(0.42 + 0.42 * i, 4), "vel": 80} for i, pm in enumerate(eq_p)]
            w_eq = tm_bank.render_track_phrase(p, eq_n, dur_s=4.3, pan=0.0)
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
            o = _fwd(model, kind, b, [eq_n])
            if o["vel_rel_preds"]:
                vp_a = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                eq_sf2_bias.append(float(np.mean(np.abs(vp_a))))
                sl = float(np.polyfit(np.array(eq_p, dtype=np.float64), vp_a, 1)[0])
                eq_sf2_sslope.append(sl)
                eq_sf2_aslope.append(abs(sl))

        eq_vst_bias, eq_vst_aslope = [], []
        for aid in resp_vids[:12]:
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            if len(sus_p) < 4:
                continue
            eq_n = val_bank.to_sounding_notes(aid, s3d._sample_multiregister_equal_vel_notes(17, 84, rng, dur_s=4.2, vel=96, explicit_pool=sus_p))
            w_eq = val_bank.render_track_phrase(aid, eq_n, dur_s=4.2, pan=0.0)
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
            o = _fwd(model, kind, b, [eq_n])
            if o["vel_rel_preds"]:
                vp_a = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                p_arr = np.array([int(n["pitch_midi"]) for n in eq_n], dtype=np.float64)
                eq_vst_bias.append(float(np.mean(np.abs(vp_a))))
                eq_vst_aslope.append(abs(float(np.polyfit(p_arr, vp_a, 1)[0])))

        # 5. Dual-Factor Abstention (`C6`):
        # (a) `timbre_flat_prior`: organ/harpsichord recall (`TimGM progs 6, 16..23`, `3` phrases each) + flat `.vst3`
        org_hit = org_tot = 0
        vst_flat_hit = vst_flat_tot = 0
        dyn_neg_probs: List[float] = []
        org_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_organ_harpsi"]]
        for p in org_progs:
            m = tm_bank.meta[p]
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(m["p_lo"], m["p_hi"] + 1)), rng, dur_s=3.6, n_notes=7, vel_mode="realistic")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=0.0, flat_vel_override=80)
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
                o = _fwd(model, kind, b, [nt])
                if o["vel_id_logits"]:
                    org_hit += int(_get_flat_prior_prob(o, kind, 0) >= 0.5)
                    org_tot += 1
                    dp = _get_clip_dyn_prob(o, kind, 0)
                    if dp is not None:
                        dyn_neg_probs.append(dp)
        flat_vids = [aid for aid in val_bank.ids if not bool(val_bank.presets[aid].get("vel_identifiable", True))]
        for aid in flat_vids:
            sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
            nt = val_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.6, n_notes=7, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w = val_bank.render_track_phrase(aid, nt, dur_s=3.6, pan=0.0)
            b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
            o = _fwd(model, kind, b, [nt])
            if o["vel_id_logits"]:
                vst_flat_hit += int(_get_flat_prior_prob(o, kind, 0) >= 0.5)
                vst_flat_tot += 1
                dp = _get_clip_dyn_prob(o, kind, 0)
                if dp is not None:
                    dyn_neg_probs.append(dp)

        # (b) `const_vel96` responsive pianos -> non-abstention precision (`timbre_flat_prior < 0.5`) AND low `clip_dyn_excitation`!
        cp_non_abst = cp_tot = 0
        cp_dyn_probs: List[float] = []
        piano_tm = [p for p in tm_bank.progs if p <= 7 and tm_bank.meta[p]["vel_identifiable"]]
        for p in piano_tm:
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(45, 78)), rng, dur_s=3.6, n_notes=8, vel_mode="constant_96")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=float(rng.uniform(-0.4, 0.4)))
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
                o = _fwd(model, kind, b, [nt])
                if o["vel_id_logits"]:
                    cp_non_abst += int(_get_flat_prior_prob(o, kind, 0) < 0.5)
                    cp_tot += 1
                    dp = _get_clip_dyn_prob(o, kind, 0)
                    if dp is not None:
                        cp_dyn_probs.append(dp)
                        dyn_neg_probs.append(dp)

        tm_n_agg = _agg(tm_narrow)
        tm_c_agg = _agg(tm_comp)
        vst_n_agg = _agg(vst_narrow)
        vst_c_agg = _agg(vst_comp)
        dyn_acc = (
            float(sum(1 for p in dyn_pos_probs if p >= 0.5) + sum(1 for p in dyn_neg_probs if p < 0.5))
            / max(1, len(dyn_pos_probs) + len(dyn_neg_probs))
        ) if (dyn_pos_probs and dyn_neg_probs) else None

        return {
            "timgm_narrow_5seed": tm_n_agg,
            "timgm_wide_5seed": _agg(tm_wide),
            "timgm_fixed_thr_bus_comp": tm_c_agg,
            "timgm_fixed_thr_comp_r_drop": round(tm_n_agg["r"] - tm_c_agg["r"], 4),
            "timgm_narrow_by_family": {k: _agg(v) for k, v in sorted(tm_by_fam.items())},
            "offline_val_vst3_narrow_5seed": vst_n_agg,
            "offline_val_vst3_narrow_by_stratum": {k: _agg(v) for k, v in sorted(vst_narrow_by_strat.items())},
            "offline_val_vst3_wide_5seed": _agg(vst_wide),
            "offline_val_vst3_fixed_thr_bus_comp": vst_c_agg,
            "offline_val_vst3_fixed_thr_comp_r_drop": round(vst_n_agg["r"] - vst_c_agg["r"], 4),
            "maestro_validation_dry": _agg(maestro_dry),
            "maestro_validation_fixed_thr_comp": _agg(maestro_comp),
            "maestro_train_only_mean_vel_prior": round(maestro_tr_mean, 3),
            "equal_vel_multiregister_sf2": {
                "n_patches": len(eq_sf2_bias),
                "mean_abs_bias_vel": round(float(np.mean(eq_sf2_bias)) if eq_sf2_bias else 99.0, 3),
                "mean_signed_slope_vel_per_st": round(float(np.mean(eq_sf2_sslope)) if eq_sf2_sslope else 0.0, 4),
                "mean_abs_slope_vel_per_st": round(float(np.mean(eq_sf2_aslope)) if eq_sf2_aslope else 99.0, 4),
            },
            "equal_vel_multiregister_vst3": {
                "n_patches": len(eq_vst_bias),
                "mean_abs_bias_vel": round(float(np.mean(eq_vst_bias)) if eq_vst_bias else 99.0, 3),
                "mean_abs_slope_vel_per_st": round(float(np.mean(eq_vst_aslope)) if eq_vst_aslope else 99.0, 4),
            },
            "dual_abstention": {
                "timbre_flat_prior_organ_harpsi_n": org_tot,
                "timbre_flat_prior_organ_harpsi_recall": round(float(org_hit) / max(1, org_tot), 4),
                "timbre_flat_prior_vst3_flat_n": vst_flat_tot,
                "timbre_flat_prior_vst3_flat_recall": round(float(vst_flat_hit) / max(1, vst_flat_tot), 4),
                "const_vel96_piano_n": cp_tot,
                "const_vel96_piano_non_abstention_precision": round(float(cp_non_abst) / max(1, cp_tot), 4),
                "const_vel96_piano_false_abstention_rate": round(1.0 - float(cp_non_abst) / max(1, cp_tot), 4),
                "clip_dyn_excitation_acc": round(dyn_acc, 4) if dyn_acc is not None else None,
                "clip_dyn_const_vel96_mean_p": round(float(np.mean(cp_dyn_probs)), 4) if cp_dyn_probs else None,
                "clip_dyn_dynamic_mean_p": round(float(np.mean(dyn_pos_probs)), 4) if dyn_pos_probs else None,
            },
        }


def _compute_rollback_and_prediction_checks(v10_r: Dict[str, Any], adj_r: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate exact Entry 129 `D-E129-6` rollback guard & `D-S32BADJ-P1..P3` mechanical thresholds."""
    fx_a = adj_r["fx_suite"]
    vel_a = adj_r["velocity_suite"]
    ret_tm_a = adj_r["retrieval_timgm6mb"]
    ret_vs_a = adj_r["retrieval_offline_val_vst3"]
    ret_ur_a = adj_r["retrieval_urmp_38_44"]

    v10_val_wet = v10_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["top1"]
    adj_val_wet = ret_vs_a["solo_wet_to_dry"]["top1"]
    adj_unseen_wet = ret_vs_a["solo_wet_to_dry"]["by_group"].get("unseen_engine", {}).get("top1", 0.0)

    rollback_clauses = {
        "ins_axis_oracle_gt_012": fx_a["k2_oracle_gt"]["ins_axis_margin"] > 0.12,
        "ins_axis_pred_gt_012": fx_a["k2_pred_h1_v8b_adj"]["ins_axis_margin"] > 0.12,
        "mlp_fx_leak_le_042": fx_a["timbre_fx_leakage_mlp_tuned"] <= 0.42,
        "cv_rt60_r2_le_018": fx_a["timbre_rt60_cv_probes"]["best_r2_overall"] <= 0.18,
        "equal_vel_bias_le_10": vel_a["equal_vel_multiregister_sf2"]["mean_abs_bias_vel"] <= 10.0,
        "maestro_no_regress": (vel_a["maestro_validation_dry"]["r"] >= 0.75 and vel_a["maestro_validation_dry"]["mae_rel"] <= 7.5),
        "val_retrieval_no_regress": adj_val_wet >= (v10_val_wet - 0.03),
        "dry_null_le_015": fx_a["clean_dry_bright_long_null"]["max_false_fx_rate"] < 0.15,
    }
    promote_adj = all(rollback_clauses.values())
    return {
        "d_e129_6_rollback_clauses": rollback_clauses,
        "d_e129_6_promote_full_adj": bool(promote_adj),
        "headline_deltas_adj_minus_v10": {
            "timgm_wet_top1_pts": round(100.0 * (ret_tm_a["solo_wet_to_dry"]["top1"] - v10_r["retrieval_timgm6mb"]["solo_wet_to_dry"]["top1"]), 2),
            "val_wet_top1_pts": round(100.0 * (adj_val_wet - v10_val_wet), 2),
            "val_unseen_engine_wet_top1_pts": round(100.0 * (adj_unseen_wet - v10_r["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["by_group"].get("unseen_engine", {}).get("top1", 0.0)), 2),
            "urmp_wet_top1_pts": round(100.0 * (ret_ur_a["solo_wet_to_dry"]["top1"] - v10_r["retrieval_urmp_38_44"]["solo_wet_to_dry"]["top1"]), 2),
            "mlp_fx_leak_delta": round(fx_a["timbre_fx_leakage_mlp_tuned"] - v10_r["fx_suite"]["timbre_fx_leakage_mlp_tuned"], 4),
            "cv_rt60_best_r2_delta": round(fx_a["timbre_rt60_cv_probes"]["best_r2_overall"] - v10_r["fx_suite"]["timbre_rt60_cv_probes"]["best_r2_overall"], 4),
            "k2_oracle_ins_axis_delta": round(fx_a["k2_oracle_gt"]["ins_axis_margin"] - v10_r["fx_suite"]["k2_oracle_gt"]["ins_axis_margin"], 4),
            "k2_pred_ins_axis_delta": round(fx_a["k2_pred_h1_v8b_adj"]["ins_axis_margin"] - v10_r["fx_suite"]["k2_pred_h1_v8b_adj"]["ins_axis_margin"], 4),
            "k2_oracle_drive_r_delta": round(fx_a["k2_oracle_gt"]["drive_pearson_r"] - v10_r["fx_suite"]["k2_oracle_gt"]["drive_pearson_r"], 4),
            "equal_vel_sf2_bias_delta": round(vel_a["equal_vel_multiregister_sf2"]["mean_abs_bias_vel"] - v10_r["velocity_suite"]["equal_vel_multiregister_sf2"]["mean_abs_bias_vel"], 3),
            "vst3_narrow_r_delta": round(vel_a["offline_val_vst3_narrow_5seed"]["r"] - v10_r["velocity_suite"]["offline_val_vst3_narrow_5seed"]["r"], 4),
            "maestro_r_delta": round(vel_a["maestro_validation_dry"]["r"] - v10_r["velocity_suite"]["maestro_validation_dry"]["r"], 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.2B-adj Matched-Observer Upgraded Non-Averaging Evaluator")
    ap.add_argument("--v10-ckpt", type=str, default=str(_S32B_V10_DIR / "h1_v8_step3_full_best.pt"))
    ap.add_argument("--adj-ckpt", type=str, default=str(_THIS_DIR / "h1_v8_step3_adj_best.pt"))
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "eval_stage3_2b_adj_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    b4_pre = og126.verify_frozen_b4()
    core_sha_pre = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert core_sha_pre.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX)
    v10_p = Path(args.v10_ckpt)
    adj_p = Path(args.adj_ckpt)
    v10_sha_pre = sha256_file_step3(v10_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[S32B-ADJ-EVAL] Running exact 0.0 selftest on Stage 3.2B-adj architecture...", flush=True)
    selftest = run_step3_adj_model_selftest(device=device)

    print("[S32B-ADJ-EVAL] Loading eval banks & deterministic matched fixtures (Offline-Val = Exposure #2)...", flush=True)
    tm_bank = s3d.SF2Step3BankAdj(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)
    val_bank = s3d.AnonVST3CacheBankAdj(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)

    tm_fix = _build_timgm_fixtures_adj(tm_bank, seed=41101)
    vst_fix = _build_vst3_val_fixtures_adj(val_bank, seed=41202)
    ood_fix = _build_ood_synth_fixtures_adj(seed=41303)
    urmp_raw = comp_v10._build_urmp_38_44_fixtures(seed=40909)
    urmp_fix = {
        "catalog": urmp_raw["catalog"],
        "dry_q": urmp_raw["dry_queries"],
        "wet_q": urmp_raw["solo_wet"],
        "poly_q": [],
    }
    fx_fix = _build_fx_fixtures_adj(tm_bank, val_bank, seed=41404)

    arms_out: Dict[str, Any] = {}
    for arm_name, kind, ckpt_p in (("v10_full_frozen", "v10", v10_p), ("adj_full", "adj", adj_p)):
        print(f"[S32B-ADJ-EVAL] === Evaluating `{arm_name}` ({ckpt_p.name}) ===", flush=True)
        model, ckpt_meta = _load_arm(kind, ckpt_p, device)
        ret_tm = _eval_retrieval_bank(model, kind, tm_fix, device, is_vst3_val=False, is_timgm=True)
        ret_vst = _eval_retrieval_bank(model, kind, vst_fix, device, is_vst3_val=True, is_timgm=False)
        ret_urmp = _eval_retrieval_bank(model, kind, urmp_fix, device, is_vst3_val=False, is_timgm=False)
        ret_ood = _eval_retrieval_bank(model, kind, ood_fix, device, is_vst3_val=False, is_timgm=False)
        print(f"[S32B-ADJ-EVAL] [{arm_name}] Scoring FX disentanglement + CV-regularized probes + dry null...", flush=True)
        fx_res = _eval_fx_suite_adj(model, kind, fx_fix, device)
        print(f"[S32B-ADJ-EVAL] [{arm_name}] Scoring multi-seed velocity + curve-inv MAE_abs + equal_vel + abstention...", flush=True)
        vel_res = _eval_velocity_suite_adj(model, kind, tm_bank, val_bank, device, seed=41505)

        rec: Dict[str, Any] = {
            "kind": kind,
            "ckpt_name": ckpt_p.name,
            "ckpt_sha256": sha256_file_step3(ckpt_p),
            "best_step": int(ckpt_meta.get("step", -1)),
            "retrieval_timgm6mb": ret_tm,
            "retrieval_offline_val_vst3": ret_vst,
            "retrieval_urmp_38_44": ret_urmp,
            "retrieval_ood_synths": ret_ood,
            "fx_suite": fx_res,
            "velocity_suite": vel_res,
        }
        if arm_name == "adj_full":
            print("[S32B-ADJ-EVAL] [adj_full] Verifying frozen-core LongSong60s OA + M904b parity...", flush=True)
            rec["m904b_and_ls60"] = gate_v10._eval_m904b_and_ls60_parity(model, tm_bank, device)
        arms_out[arm_name] = rec
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison = _compute_rollback_and_prediction_checks(arms_out["v10_full_frozen"], arms_out["adj_full"])

    b4_post = og126.verify_frozen_b4()
    core_sha_post = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    v10_sha_post = sha256_file_step3(v10_p)
    assert b4_pre == b4_post and core_sha_pre == core_sha_post and v10_sha_pre == v10_sha_post

    out_obj = {
        "schema": "stage3_2b_adj_matched_eval_v1",
        "exposure_label": "Offline-Val Exposure #2 (G07-Blind strictly untouched, 0 queries/renders)",
        "wall_s": round(time.time() - t0, 2),
        "frozen_b4_pre_eq_post": True,
        "core_ckpt_sha256_pre_eq_post": True,
        "core_ckpt_sha256": core_sha_pre,
        "v10_ckpt_sha256_pre_eq_post": True,
        "offline_val_manifest_sha256": val_bank.manifest_sha256,
        "offline_val_private_seal_sha256": val_bank.manifest.get("private_seal_sha256"),
        "selftest_invariants": selftest,
        "arms": arms_out,
        "matched_comparison": comparison,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[S32B-ADJ-EVAL] DONE wall={out_obj['wall_s']:.1f}s -> {out_p}", flush=True)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
