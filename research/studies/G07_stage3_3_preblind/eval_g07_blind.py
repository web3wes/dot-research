#!/usr/bin/env python3
"""`Stage 3.3` (`F-011` Pre-Blind & Confirmatory `G07-Blind`) Non-Averaging Evaluator (`studies/G07_stage3_3_preblind/`).

Strictly compliant with Director Entry 130 (`D-E130-2`, `D-E130-3`, `D-E130-4`, `D-E130-5`, `D-E130-6`, `D-F011-P1..P3`):

1. Modes:
   - `--dry-run-offline`: Installs `offline_guard_v126(allow_subprocess=False)` (`0` `G07-Blind` reads!).
     Evaluates `H1V8Step3Factorized` (Option R2) PLUS non-competing diagnostic reference rows (`v10_ref`, `adj_ref`)
     from ONE shared frozen core pass on public offline benchmarks (`TimGM6mb`, `Offline-Val .vst3`, `URMP 38..44`,
     `OOD Eval Synths`, `MAESTRO validation`, `Offline_LongSong60s`, `M904b`), closing all `4` `D-E130-3` bugs.
   - `--g07-blind-mode` (HARD-LOCKED behind `--confirm-entry131-authorized`; strictly ZERO execution prior to Entry 131!):
     Runs single-shot confirmatory `G07-Blind` head-to-head between frozen blind-certified champion `B4`
     (`H1_V74_MERGED`) and `H1V8Step3Factorized` (+ non-competing `v10_ref` & `adj_ref` reference rows on the exact
     same core pass), with `Tier1-UnseenEngine` vs `Tier2-DisjointSubBank` disaggregation, cluster-bootstrap `95%` CIs,
     and automatic `pre_grade_seal.json`, `recount_receipt.json`, `retirement_receipt.json` emission.

2. All `4` `D-E130-3` Bug Fixes Verified Cleanly:
   (a) Nested manifest lookups (`intrinsic_fx_metrics.{hf_4_18k_ratio, rt60_post_off_s, stac_rt60_post_off_s}` &
       `acoustic_role_bucket`, plus direct `4-18 kHz` audio ratio fallback) -> populated `solo_wet_bright_plucked`
       (`n > 0`) and genuine brightest/longest-release `.vst3` clean-dry null selection.
   (b) Non-self-normalized native-dBFS (`rms_ref=1.0`) per-pitch dry-catalog curve inversion (`mae_abs_dbfs_inv`)
       paired with `c^0`-invariant `H2..H5/H1` spectral-tilt curve inversion (`mae_abs_tilt_inv`), leaving neural
       inference `100%` `c^0`-invariant (`rms_ref=None`), with ZERO `99.0` sentinels (`None` when invalid).
   (c) Balanced `50/50` SF2 + real `.vst3` Block B1 FX-leakage probes (`15` SF2 + `15` `.vst3` = `30 x 8 = 240`),
       separate `5`-fold GroupKFold CV refit strictly on `(X[nz], y[nz])` for true conditional `r2_nonzero_cond`,
       and explicit `acc_minus_chance` reporting.
   (d) True `K >= 2` polyphonic mix-driven fixed-threshold (`-24..-18 dBFS`, `3:1..6:1`) bus-compression velocity eval,
       clamped idiomatic orchestral SF2 ranges (ZERO Tuba/Bassoon/Cello at `MIDI 92`), and idiomatic `1-2` oct +
       2-hand chordal `.vst3` phrases (`0` `5.6`-oct leaps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = _STUDIES / "G07_H1_v8_step3_adj"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR, _S32B_ADJ_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.io import wavfile
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch

import g07_blind_dsp_and_scoring as gd
from g07_blind_dsp_and_scoring import (
    BUS_FX_CLASSES,
    INSERT_FX_CLASSES,
    MIDI_HI_V8,
    MIDI_LO_V8,
    SR_DEFAULT,
)


# =============================================================================
# 0. IDIOMATIC ORCHESTRAL RANGES, NESTED MANIFEST HELPERS & CLUSTER BOOTSTRAP
# =============================================================================
IDIOMATIC_GM_RANGES: Dict[int, Tuple[int, int]] = {
    # Bass family (`32..39`): E1..C4 (`28..60`)
    **{p: (28, 60) for p in range(32, 40)},
    # Cello (`42`): C2..C5 (`36..72`); Contrabass (`43`): E1..G3 (`28..55`)
    42: (36, 72),
    43: (28, 55),
    # Low brass (`57` Trombone E2..Bb4 `40..70`; `58` Tuba F1..G3 `29..55`; `60` French Horn F2..F5 `41..77`)
    57: (40, 70),
    58: (29, 55),
    60: (41, 77),
    # Baritone Sax (`67`): C2..G4 (`36..67`); Bassoon (`70`): Bb1..G4 (`34..67`)
    67: (36, 67),
    70: (34, 67),
}

BRIGHT_PLUCKED_ROLES = {
    "guitar_pluck",
    "mallet_bell",
    "synth_lead",
    "organ_harpsi_keys",
    "brass_reed",
}


def _idiomatic_sf2_range(prog: int, meta: Dict[str, Any]) -> Tuple[int, int]:
    """Clamp orchestral low bass/brass/winds/strings to real playable ranges (`D-E130-3(d)`)."""
    lo = int(meta["p_lo"])
    hi = int(meta["p_hi"])
    if prog in IDIOMATIC_GM_RANGES:
        r_lo, r_hi = IDIOMATIC_GM_RANGES[prog]
        lo_c = max(lo, r_lo)
        hi_c = min(hi, r_hi)
        if hi_c - lo_c >= 12:
            return lo_c, hi_c
    return lo, hi


def _audio_hf_4_18k_ratio(wav: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Direct `4-18 kHz / 0-18 kHz` spectral power ratio fallback for manifest brightness."""
    mono = np.mean(wav.astype(np.float64), axis=-1) if wav.ndim == 2 else wav.astype(np.float64)
    if mono.size < 256:
        return 0.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sr))
    m_tot = (freqs >= 20.0) & (freqs <= 18000.0)
    m_hf = (freqs >= 4000.0) & (freqs <= 18000.0)
    tot = float(np.sum(spec[m_tot]))
    if tot <= 1e-18:
        return 0.0
    return float(np.sum(spec[m_hf]) / tot)


def _vst3_hf_ratio(rec: Dict[str, Any], dry_wav: Optional[np.ndarray] = None) -> float:
    """Read real nested `intrinsic_fx_metrics.hf_4_18k_ratio` (`D-E130-3(a)`), with audio fallback."""
    ifm = rec.get("intrinsic_fx_metrics")
    if isinstance(ifm, dict) and "hf_4_18k_ratio" in ifm and ifm["hf_4_18k_ratio"] is not None:
        return float(ifm["hf_4_18k_ratio"])
    if dry_wav is not None:
        return _audio_hf_4_18k_ratio(dry_wav)
    return 0.0


def _vst3_stac_rt60(rec: Dict[str, Any]) -> float:
    ifm = rec.get("intrinsic_fx_metrics")
    if isinstance(ifm, dict) and ifm.get("stac_rt60_post_off_s") is not None:
        return float(ifm["stac_rt60_post_off_s"])
    if isinstance(ifm, dict) and ifm.get("rt60_post_off_s") is not None:
        return float(ifm["rt60_post_off_s"])
    return 0.0


def _is_vst3_bright_plucked(rec: Dict[str, Any], dry_wav: Optional[np.ndarray] = None) -> bool:
    """Nested-key + acoustic-role bright/plucked classification (`D-E130-3(a)`)."""
    role = str(rec.get("acoustic_role_bucket", ""))
    if role in BRIGHT_PLUCKED_ROLES:
        return True
    return _vst3_hf_ratio(rec, dry_wav) >= 0.008


def _cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 13107,
) -> Dict[str, Optional[float]]:
    """Cluster-level nonparametric bootstrap `95%` CI (`[M-S33ADJ-5]`)."""
    if not values:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "n_items": 0, "n_clusters": 0}
    by_cl: Dict[str, List[float]] = {}
    for v, c in zip(values, clusters):
        if math.isfinite(float(v)):
            by_cl.setdefault(str(c), []).append(float(v))
    if not by_cl:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None, "n_items": 0, "n_clusters": 0}
    all_v = [x for xs in by_cl.values() for x in xs]
    mean_v = float(np.mean(all_v))
    cl_keys = sorted(by_cl.keys())
    k_cl = len(cl_keys)
    if k_cl < 2:
        return {"mean": round(mean_v, 4), "ci95_lo": round(mean_v, 4), "ci95_hi": round(mean_v, 4), "n_items": len(all_v), "n_clusters": k_cl}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    cl_arrays = [np.array(by_cl[k], dtype=np.float64) for k in cl_keys]
    for bi in range(n_boot):
        idxs = rng.integers(0, k_cl, size=k_cl)
        s_sum = 0.0
        s_cnt = 0
        for idx in idxs:
            a = cl_arrays[int(idx)]
            s_sum += float(np.sum(a))
            s_cnt += int(a.size)
        boots[bi] = s_sum / max(1, s_cnt)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean": round(mean_v, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n_items": len(all_v),
        "n_clusters": k_cl,
    }


def _arm_output_view(out_fac: Dict[str, Any], arm: str) -> Dict[str, Any]:
    """Select `factorized`, `v10_ref`, or `adj_ref` view from ONE single core+head forward pass."""
    if arm == "factorized":
        return out_fac
    if arm == "v10_ref":
        return out_fac["v10_ref"]
    if arm == "adj_ref":
        return out_fac["adj_ref"]
    raise ValueError(f"Unknown arm view: {arm}")


def _flat_prior_prob(out_view: Dict[str, Any], arm: str, ti: int) -> float:
    if arm == "adj_ref":
        return float(torch.sigmoid(out_view["vel_flat_prior_logits"][ti]).item())
    # Both `factorized` (routed from v1.0) and `v10_ref` use `v1.0` `vel_id_logits` (`+` = responsive)
    return float(torch.sigmoid(-out_view["vel_id_logits"][ti]).item())


def _clip_dyn_prob(out_view: Dict[str, Any], arm: str, ti: int) -> Optional[float]:
    if arm in ("factorized", "adj_ref") and "vel_clip_dyn_logits" in out_view and ti < len(out_view["vel_clip_dyn_logits"]):
        return float(torch.sigmoid(out_view["vel_clip_dyn_logits"][ti]).item())
    return None


# =============================================================================
# 1. RETRIEVAL FIXTURES & SINGLE-PASS MULTI-ARM EVALUATION (`D-E130-3(a)`)
# =============================================================================
def _build_timgm_retrieval_fix(tm_bank: Any, s3d: Any, seed: int = 41101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    catalog, dry_q, wet_q = [], [], []
    for idx, p in enumerate(tm_bank.progs):
        m = tm_bank.meta[p]
        uid = m["patch_uid"]
        lo, hi = _idiomatic_sf2_range(p, m)
        p_pool = list(range(lo, hi + 1))
        n_cat = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic", articulation="sus")
        w_cat = tm_bank.render_track_phrase(p, n_cat, dur_s=3.4, pan=0.0, gain_db=0.0)
        catalog.append({"uid": uid, "wav": w_cat, "notes": n_cat, "meta": m})

        n_dq = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.4, n_notes=7, vel_mode="realistic", articulation="sus")
        w_dq = tm_bank.render_track_phrase(p, n_dq, dur_s=3.4, pan=float(rng.uniform(-0.6, 0.6)), gain_db=float(rng.uniform(-6.0, 4.0)))
        dry_q.append({"uid": uid, "wav": w_dq, "notes": n_dq, "meta": m})

        n_wq = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=3.8, n_notes=7, vel_mode="realistic", articulation="sus")
        w_wq = tm_bank.render_track_phrase(p, n_wq, dur_s=3.8, pan=float(rng.uniform(-0.7, 0.7)), gain_db=0.0)
        rms0 = math.sqrt(float(np.mean(w_wq.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6:
            w_wq = (w_wq * (0.12 / rms0)).astype(np.float32)
        ins_c = INSERT_FX_CLASSES[(idx + 1) % len(INSERT_FX_CLASSES)]
        bus_c = BUS_FX_CLASSES[(idx + 1) % len(BUS_FX_CLASSES)]
        w_i, im = s3d.apply_insert_fx_adj(w_wq, ins_c, rng, sr=SR_DEFAULT, split="eval")
        w_b, bm = s3d.apply_bus_fx_adj(w_i, bus_c, rng, sr=SR_DEFAULT, split="eval")
        wet_q.append({"uid": uid, "wav": w_b, "notes": n_wq, "meta": m, "ins_meta": im, "bus_meta": bm})

    poly_q = []
    for mi in range(30):
        k = 2 if mi < 20 else 3
        chosen = [tm_bank.progs[int(x)] for x in rng.choice(len(tm_bank.progs), size=k, replace=False)]
        pans = [-0.6, 0.6] if k == 2 else [-0.7, 0.0, 0.7]
        dur_m = 4.2
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        tracks_meta = []
        for ti, p in enumerate(chosen):
            m = tm_bank.meta[p]
            lo, hi = _idiomatic_sf2_range(p, m)
            nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng, dur_s=dur_m, n_notes=6, vel_mode="realistic")
            wt_s = tm_bank.render_track_phrase(p, nt, dur_s=dur_m, pan=pans[ti], gain_db=0.0)
            rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                wt_s = (wt_s * (0.10 / rms_s)).astype(np.float32)
            ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)]
            wf, _ = s3d.apply_insert_fx_adj(wt_s, ic, rng, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            tracks_meta.append({"uid": m["patch_uid"], "notes": nt, "meta": m})
        wmix, _ = s3d.apply_bus_fx_adj(buf.astype(np.float32), BUS_FX_CLASSES[(mi + 1) % len(BUS_FX_CLASSES)], rng, sr=SR_DEFAULT, split="eval")
        poly_q.append({"wav": wmix, "dur_s": dur_m, "tracks": tracks_meta})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": poly_q}


def _build_vst3_retrieval_fix(vst_bank: Any, s3d: Any, seed: int = 41202, stratum_key: str = "val_stratum") -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    catalog, dry_q, wet_q = [], [], []
    for idx, aid in enumerate(vst_bank.ids):
        rec = dict(vst_bank.presets[aid])
        sus_p, _, stac_p = vst_bank.available_pitches_and_vels(aid)
        if not sus_p:
            continue
        n_cat = vst_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus"))
        w_cat = vst_bank.render_track_phrase(aid, n_cat, dur_s=3.4, pan=0.0, gain_db=0.0, articulation="sus")
        rec["_bright_plucked_resolved"] = _is_vst3_bright_plucked(rec, w_cat)
        rec["_hf_ratio_resolved"] = round(_vst3_hf_ratio(rec, w_cat), 6)
        catalog.append({"uid": aid, "wav": w_cat, "notes": n_cat, "meta": rec})

        n_dq = vst_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus"))
        w_dq = vst_bank.render_track_phrase(aid, n_dq, dur_s=3.4, pan=float(rng.uniform(-0.6, 0.6)), gain_db=float(rng.uniform(-8.0, 4.0)), articulation="sus")
        dry_q.append({"uid": aid, "wav": w_dq, "notes": n_dq, "meta": rec})

        # Cross-register + cross-articulation (`stac`/`sus`) + external DAW FX (matching `eval_stage3_2b_adj.py` hardness!)
        w_pool = sus_p[len(sus_p) // 2 :] if (len(sus_p) >= 2 and idx % 2 == 0) else (sus_p[: max(1, len(sus_p) // 2)] if len(sus_p) >= 2 else sus_p)
        art = "stac" if (stac_p and idx % 3 == 1) else "sus"
        if art == "stac":
            w_pool = stac_p
        n_wq = vst_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(w_pool, rng, dur_s=3.6, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124], articulation=art))
        w_wq = vst_bank.render_track_phrase(aid, n_wq, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), articulation=art)
        rms0 = math.sqrt(float(np.mean(w_wq.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6:
            w_wq = (w_wq * (0.12 / rms0) * float(10.0 ** (float(rng.uniform(-6.0, 4.0)) / 20.0))).astype(np.float32)
        if bool(rec.get("intrinsic_dry", False)):
            ic = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
            bc = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        else:
            ic = "clean_dry"
            bc = "bus_comp" if (idx % 2 == 0) else "bus_reverb"
        w_i, im = s3d.apply_insert_fx_adj(w_wq, ic, rng, sr=SR_DEFAULT, split="eval")
        w_b, bm = s3d.apply_bus_fx_adj(w_i, bc, rng, sr=SR_DEFAULT, split="eval")
        wet_q.append({"uid": aid, "wav": w_b, "notes": n_wq, "meta": rec, "ins_meta": im, "bus_meta": bm})

    poly_q = []
    if len(vst_bank.ids) >= 3:
        for mi in range(28):
            k = 2 if mi < 19 else 3
            chosen = [vst_bank.ids[int(x)] for x in rng.choice(len(vst_bank.ids), size=k, replace=False)]
            pans = [-0.6, 0.6] if k == 2 else [-0.7, 0.0, 0.7]
            dur_m = 4.2
            buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
            tracks_meta = []
            for ti, aid in enumerate(chosen):
                rec = vst_bank.presets[aid]
                sus_p, _, _ = vst_bank.available_pitches_and_vels(aid)
                nt = vst_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                wt_s = vst_bank.render_track_phrase(aid, nt, dur_s=dur_m, pan=pans[ti])
                rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
                if rms_s > 1e-6:
                    wt_s = (wt_s * (0.10 / rms_s)).astype(np.float32)
                ic = INSERT_FX_CLASSES[(mi + ti) % len(INSERT_FX_CLASSES)] if bool(rec.get("intrinsic_dry", False)) else "clean_dry"
                wf, _ = s3d.apply_insert_fx_adj(wt_s, ic, rng, sr=SR_DEFAULT, split="eval")
                buf += wf.astype(np.float64)
                tracks_meta.append({"uid": aid, "notes": nt, "meta": rec})
            wmix, _ = s3d.apply_bus_fx_adj(buf.astype(np.float32), BUS_FX_CLASSES[(mi + 1) % len(BUS_FX_CLASSES)], rng, sr=SR_DEFAULT, split="eval")
            poly_q.append({"wav": wmix, "dur_s": dur_m, "tracks": tracks_meta})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": poly_q, "stratum_key": stratum_key}


def _eval_retrieval_multi_arm(
    fac: fac_mod.H1V8Step3Factorized,
    fix: Dict[str, Any],
    device: torch.device,
    gate_v10: Any,
    comp_v10: Any,
    is_vst3: bool = False,
    is_timgm: bool = False,
    arms: Tuple[str, ...] = ("factorized", "v10_ref", "adj_ref"),
) -> Dict[str, Dict[str, Any]]:
    """Run ONE core pass per clip and score `factorized`, `v10_ref`, and `adj_ref` simultaneously."""
    stratum_key = str(fix.get("stratum_key", "val_stratum"))
    with torch.no_grad():
        cat_embs: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        cat_uids: List[str] = []
        for c in fix["catalog"]:
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(c["wav"]).to(device))
            o = fac.forward_step3_on_tracks(b, [c["notes"]], return_diagnostic_refs=True)
            for a in arms:
                v = _arm_output_view(o, a)
                cat_embs[a].append(v["e_timbre_dry"][0].cpu().numpy() if v["e_timbre_dry"] else np.zeros(64, dtype=np.float32))
            cat_uids.append(c["uid"])
        C_mats = {a: np.stack(cat_embs[a], axis=0) for a in arms}
        u2i = {u: i for i, u in enumerate(cat_uids)}

        def _extract_q(qlist: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, List[np.ndarray]], List[str], List[Dict[str, Any]]]:
            embs_by: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
            uids_ok: List[str] = []
            qs_ok: List[Dict[str, Any]] = []
            for q in qlist:
                b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(q["wav"]).to(device))
                o = fac.forward_step3_on_tracks(b, [q["notes"]], return_diagnostic_refs=True)
                if o["e_timbre_dry"]:
                    for a in arms:
                        embs_by[a].append(_arm_output_view(o, a)["e_timbre_dry"][0].cpu().numpy())
                    uids_ok.append(q["uid"])
                    qs_ok.append(q)
            return embs_by, uids_ok, qs_ok

        dry_e, dry_u, dry_qs = _extract_q(fix["dry_q"])
        wet_e, wet_u, wet_qs = _extract_q(fix["wet_q"])

        poly_o: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        poly_p: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        poly_ou: List[str] = []
        poly_pu: List[str] = []
        if fix["poly_q"]:
            for pmix in fix["poly_q"]:
                b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(pmix["wav"]).to(device))
                gt_trks = [t["notes"] for t in pmix["tracks"]]
                oo = fac.forward_step3_on_tracks(b, gt_trks, return_diagnostic_refs=True)
                for ti, t in enumerate(pmix["tracks"]):
                    if ti < len(oo["e_timbre_dry"]):
                        for a in arms:
                            poly_o[a].append(_arm_output_view(oo, a)["e_timbre_dry"][ti].cpu().numpy())
                        poly_ou.append(t["uid"])
                pr_trks = gate_v10._predict_h1_v8b_adj_clusters_matched_to_gt(fac, b, gt_trks, float(pmix["dur_s"]))
                op = fac.forward_step3_on_tracks(b, pr_trks, return_diagnostic_refs=True)
                for ti, t in enumerate(pmix["tracks"]):
                    if ti < len(op["e_timbre_dry"]) and pr_trks[ti]:
                        for a in arms:
                            poly_p[a].append(_arm_output_view(op, a)["e_timbre_dry"][ti].cpu().numpy())
                        poly_pu.append(t["uid"])

        sub_fn = (lambda q: str(q["meta"].get(stratum_key, "unknown"))) if is_vst3 else (
            (lambda q: comp_v10._gm_family_name(comp_v10._prog_from_item(q))) if is_timgm else None
        )

        out_by_arm: Dict[str, Dict[str, Any]] = {}
        for a in arms:
            C_mat = C_mats[a]

            def _score_with_groups(embs: List[np.ndarray], uids: List[str], qs: List[Dict[str, Any]], include_ci: bool = False) -> Dict[str, Any]:
                res = gate_v10._score_retrieval(embs, uids, C_mat, u2i)
                if include_ci and embs:
                    hits = []
                    cls_ids = []
                    for e, u, q in zip(embs, uids, qs):
                        sc = np.matmul(C_mat, e)
                        hits.append(1.0 if int(np.argmax(sc)) == u2i[u] else 0.0)
                        cls_ids.append(str(q["meta"].get("cluster_id") or u))
                    res["top1_cluster_ci95"] = _cluster_bootstrap_ci(hits, cls_ids)
                if sub_fn is not None:
                    bkt: Dict[str, Tuple[List[np.ndarray], List[str], List[Dict[str, Any]]]] = {}
                    for e, u, q in zip(embs, uids, qs):
                        k = sub_fn(q)
                        if k is not None:
                            bkt.setdefault(k, ([], [], []))
                            bkt[k][0].append(e)
                            bkt[k][1].append(u)
                            bkt[k][2].append(q)
                    res["by_group"] = {}
                    for k, (es, us, qsub) in sorted(bkt.items()):
                        gr = gate_v10._score_retrieval(es, us, C_mat, u2i)
                        if include_ci and es:
                            gh = [1.0 if int(np.argmax(np.matmul(C_mat, e))) == u2i[u] else 0.0 for e, u in zip(es, us)]
                            gc = [str(q["meta"].get("cluster_id") or u) for q, u in zip(qsub, us)]
                            gr["top1_cluster_ci95"] = _cluster_bootstrap_ci(gh, gc)
                        res["by_group"][k] = gr
                return res

            dry_res = _score_with_groups(dry_e[a], dry_u, dry_qs, include_ci=is_vst3)
            wet_res = _score_with_groups(wet_e[a], wet_u, wet_qs, include_ci=is_vst3)
            # Fixed `D-E130-3(a)` nested bright/plucked slice!
            b_idx = [
                i for i, q in enumerate(wet_qs)
                if q["meta"].get("is_bright_plucked")
                or (is_vst3 and bool(q["meta"].get("_bright_plucked_resolved", _is_vst3_bright_plucked(q["meta"]))))
            ]
            if b_idx:
                bright_res = gate_v10._score_retrieval([wet_e[a][i] for i in b_idx], [wet_u[i] for i in b_idx], C_mat, u2i)
            else:
                bright_res = {"n": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0}

            arm_d: Dict[str, Any] = {
                "n_catalog": len(cat_uids),
                "solo_dry_to_dry": dry_res,
                "solo_wet_to_dry": wet_res,
                "solo_wet_bright_plucked": bright_res,
            }
            if fix["poly_q"]:
                o_sc = gate_v10._score_retrieval(poly_o[a], poly_ou, C_mat, u2i)
                p_sc = gate_v10._score_retrieval(poly_p[a], poly_pu, C_mat, u2i)
                arm_d["poly_oracle_gt"] = o_sc
                arm_d["poly_pred_h1_v8b_adj"] = p_sc
                arm_d["poly_oracle_minus_pred_top1_pts"] = round(100.0 * (o_sc["top1"] - p_sc["top1"]), 2)
            out_by_arm[a] = arm_d
        return out_by_arm


# =============================================================================
# 2. FX SUITE: BALANCED SF2+.VST3 BLOCK B1 + TRUE (X[nz], y[nz]) REFIT + BRIGHT .VST3 NULL (`D-E130-3(a,c)`)
# =============================================================================
def _fit_cv_reg_5fold(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    """Run `5`-fold GroupKFold CV-regularized regression suite (`Ridge`, `RBF-SVR`, `MLP`, `kNN5/15`)."""
    uniq_g = np.unique(groups)
    n_sp = min(5, int(len(uniq_g)))
    if len(y) < 12 or n_sp < 2 or float(np.std(y)) < 1e-8:
        return {"ridge": 0.0, "rbf_svr": 0.0, "mlp_tuned": 0.0, "knn5": 0.0, "knn15": 0.0}
    gkf = GroupKFold(n_splits=n_sp)
    preds_all: Dict[str, np.ndarray] = {k: np.zeros_like(y, dtype=np.float64) for k in ("ridge", "rbf_svr", "mlp_tuned", "knn5", "knn15")}
    ridge_alphas = np.logspace(-2, 4, 13)
    svr_cs = (0.1, 1.0, 10.0)
    mlp_alphas = (0.01, 0.1, 1.0, 10.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for tr_i, te_i in gkf.split(X, y, groups):
            Xtr, Xte, ytr = X[tr_i], X[te_i], y[tr_i]
            gtr = groups[tr_i]
            n_in = min(3, int(len(np.unique(gtr))))
            inner = GroupKFold(n_splits=max(2, n_in))

            # 1. Ridge
            best_a, best_s = 1.0, -1e9
            for a in ridge_alphas:
                scs = [float(r2_score(ytr[iva], make_pipeline(StandardScaler(), Ridge(alpha=float(a))).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                if float(np.mean(scs)) > best_s:
                    best_s = float(np.mean(scs)); best_a = float(a)
            preds_all["ridge"][te_i] = make_pipeline(StandardScaler(), Ridge(alpha=best_a)).fit(Xtr, ytr).predict(Xte)

            # 2. RBF-SVR
            best_c, best_s = 1.0, -1e9
            for c in svr_cs:
                scs = [float(r2_score(ytr[iva], make_pipeline(StandardScaler(), SVR(kernel="rbf", C=float(c), gamma="scale")).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                if float(np.mean(scs)) > best_s:
                    best_s = float(np.mean(scs)); best_c = float(c)
            preds_all["rbf_svr"][te_i] = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=best_c, gamma="scale")).fit(Xtr, ytr).predict(Xte)

            # 3. Alpha-tuned MLPRegressor
            best_ma, best_s = 1.0, -1e9
            for ma in mlp_alphas:
                scs = [float(r2_score(ytr[iva], make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=float(ma), max_iter=400, random_state=42)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                if float(np.mean(scs)) > best_s:
                    best_s = float(np.mean(scs)); best_ma = float(ma)
            preds_all["mlp_tuned"][te_i] = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=best_ma, max_iter=400, random_state=42)).fit(Xtr, ytr).predict(Xte)

            # 4. kNN (5, 15) cosine
            k5 = min(5, len(Xtr))
            k15 = min(15, len(Xtr))
            preds_all["knn5"][te_i] = KNeighborsRegressor(n_neighbors=k5, metric="cosine").fit(Xtr, ytr).predict(Xte)
            preds_all["knn15"][te_i] = KNeighborsRegressor(n_neighbors=k15, metric="cosine").fit(Xtr, ytr).predict(Xte)

    return {k: round(float(r2_score(y, pr)), 4) for k, pr in preds_all.items()}


def _cv_reg_r2_fixed(X: np.ndarray, y: np.ndarray, groups: np.ndarray, mode: str) -> Dict[str, Any]:
    """True `(X[nz], y[nz])` refit for conditional non-zero `R^2` alongside overall `R^2` (`D-E130-3(c)`)."""
    overall = _fit_cv_reg_5fold(X, y, groups)
    nz = y > 1e-4
    if int(np.sum(nz)) >= 15:
        cond_nz = _fit_cv_reg_5fold(X[nz], y[nz], groups[nz])
    else:
        cond_nz = {"ridge": 0.0, "rbf_svr": 0.0, "mlp_tuned": 0.0, "knn5": 0.0, "knn15": 0.0}
    return {
        "target": mode,
        "n_all": int(len(y)),
        "n_nonzero": int(np.sum(nz)),
        "r2_overall": overall,
        "r2_nonzero_cond": cond_nz,
        "best_r2_overall": round(max(overall.values()), 4),
        "best_r2_nonzero_cond": round(max(cond_nz.values()), 4),
    }


def _stratified_round_robin(items: Sequence[Any], key_fn: Any) -> List[Any]:
    """Deterministically interleave items round-robin across sorted strata keys (zero alphabetical bias!)."""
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


def _build_fx_fixtures_fixed(
    tm_bank: Any,
    vst_bank: Any,
    s3d: Any,
    seed: int = 41404,
    stratum_key: str = "val_stratum",
) -> Dict[str, Any]:
    """Balanced `50/50` stratified SF2+`.vst3` Block B1 (`15+15`), `K=2` disentanglement, and genuine bright `.vst3` dry null."""
    rng = np.random.default_rng(seed)
    sf2_progs_rr = _stratified_round_robin(tm_bank.progs, lambda p: gd._gm_family_name(p))
    sf2_dry = [(tm_bank.meta[p]["patch_uid"], "sf2", p) for p in sf2_progs_rr[:30]]
    dry_vids = [aid for aid in vst_bank.ids if bool(vst_bank.presets[aid].get("intrinsic_dry", False))]
    # Two-level stratified round-robin: interleave across `stratum_key`, and within each stratum across `acoustic_role_bucket`!
    by_strat: Dict[str, List[str]] = {}
    for aid in dry_vids:
        sk = str(vst_bank.presets[aid].get(stratum_key, "unknown"))
        by_strat.setdefault(sk, []).append(aid)
    for sk in list(by_strat.keys()):
        by_strat[sk] = _stratified_round_robin(
            by_strat[sk],
            lambda aid: str(vst_bank.presets[aid].get("acoustic_role_bucket", "unknown")),
        )
    dry_vids_rr: List[str] = []
    sk_sorted = sorted(by_strat.keys())
    s_idx = 0
    while True:
        added = False
        for sk in sk_sorted:
            if s_idx < len(by_strat[sk]):
                dry_vids_rr.append(by_strat[sk][s_idx])
                added = True
        if not added:
            break
        s_idx += 1
    vst_dry = [(aid, "vst3", aid) for aid in dry_vids_rr]

    # Balanced `15` stratified SF2 + `15` stratified `.vst3` (`30` sources x `8` modes = `240` samples; ZERO prefix bias!)
    n_each = min(15, len(sf2_dry), len(vst_dry))
    balanced_probe_sources: List[Tuple[str, str, Any]] = []
    for i in range(n_each):
        balanced_probe_sources.append(sf2_dry[i])
        balanced_probe_sources.append(vst_dry[i])
    all_dry_sources = sf2_dry + vst_dry[:20]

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
    for uid, src, key in balanced_probe_sources:
        for mi, (ic, bc) in enumerate(fx_modes):
            dur_s = 3.4
            if src == "sf2":
                m = tm_bank.meta[key]
                lo, hi = _idiomatic_sf2_range(key, m)
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng, dur_s=dur_s, n_notes=6, vel_mode="realistic")
                w0 = tm_bank.render_track_phrase(key, nt, dur_s=dur_s, pan=float(rng.uniform(-0.6, 0.6)))
            else:
                sus_p, _, _ = vst_bank.available_pitches_and_vels(key)
                nt = vst_bank.to_sounding_notes(key, s3d._sample_phrase_notes_adj(sus_p, rng, dur_s=dur_s, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                w0 = vst_bank.render_track_phrase(key, nt, dur_s=dur_s, pan=float(rng.uniform(-0.6, 0.6)))
            rms0 = math.sqrt(float(np.mean(w0.astype(np.float64) ** 2)) + 1e-12)
            if rms0 > 1e-6:
                w0 = (w0 * (0.13 / rms0)).astype(np.float32)
            wi, im = s3d.apply_insert_fx_adj(w0, ic, rng, sr=SR_DEFAULT, split="eval")
            wb, bm = s3d.apply_bus_fx_adj(wi, bc, rng, sr=SR_DEFAULT, split="eval")
            probe_clips.append({
                "uid": uid, "src": src, "wav": wb, "notes": nt, "mode_idx": mi,
                "ins_idx": int(im["insert_idx"]), "bus_idx": int(bm["bus_idx"]),
                "rt60": float(bm["bus_rt60_s"]), "drive_db": float(im["drive_db"]),
            })

    # `K = 2` heterogeneous-insert + shared-bus mixes (`36` mixes)
    rng_k = np.random.default_rng(seed + 505)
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
        gt_trks, ins_metas = [], []
        for ti, (uid, src, key, ic) in enumerate(((p1[0], p1[1], p1[2], ins1), (p2[0], p2[1], p2[2], ins2))):
            if src == "sf2":
                m = tm_bank.meta[key]
                lo, hi = _idiomatic_sf2_range(key, m)
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_k, dur_s=dur_m, n_notes=6, vel_mode="realistic")
                wt_s = tm_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            else:
                sus_p, _, _ = vst_bank.available_pitches_and_vels(key)
                nt = vst_bank.to_sounding_notes(key, s3d._sample_phrase_notes_adj(sus_p, rng_k, dur_s=dur_m, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                wt_s = vst_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                wt_s = (wt_s * (0.11 / rms_s)).astype(np.float32)
            wf, im = s3d.apply_insert_fx_adj(wt_s, ic, rng_k, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            gt_trks.append(nt)
            ins_metas.append(im)
        wmix, bm = s3d.apply_bus_fx_adj(buf.astype(np.float32), bus_c, rng_k, sr=SR_DEFAULT, split="eval")
        k2_mixes.append({"wav": wmix, "dur_s": dur_m, "gt_trks": gt_trks, "ins_metas": ins_metas, "bus_meta": bm})

    # Clean-Dry Bright/Long-Release Null (`32` tracks = `16` SF2 + `16` GENUINELY BRIGHTEST `.vst3`!)
    rng_null = np.random.default_rng(seed + 808)
    null_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_clean_dry_long_bright"]]
    if len(null_progs) < 4:
        null_progs = tm_bank.progs[:8]
    null_clips = []
    for _ in range(8):
        p1, p2 = [null_progs[int(x)] for x in rng_null.choice(len(null_progs), size=2, replace=False)]
        lo1, hi1 = _idiomatic_sf2_range(p1, tm_bank.meta[p1])
        lo2, hi2 = _idiomatic_sf2_range(p2, tm_bank.meta[p2])
        n1 = s3d._sample_phrase_notes_adj(list(range(lo1, hi1 + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        n2 = s3d._sample_phrase_notes_adj(list(range(lo2, hi2 + 1)), rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic")
        w1 = tm_bank.render_track_phrase(p1, n1, dur_s=4.0, pan=-0.6)
        w2 = tm_bank.render_track_phrase(p2, n2, dur_s=4.0, pan=+0.6)
        null_clips.append({"source": "sf2", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2]})

    # Fixed `D-E130-3(a)`: sort real intrinsic-dry `.vst3` by real nested `hf_4_18k_ratio` + `stac_rt60`!
    dry_vst_sorted = sorted(
        dry_vids,
        key=lambda aid: -(_vst3_hf_ratio(vst_bank.presets[aid]) + 0.05 * _vst3_stac_rt60(vst_bank.presets[aid])),
    )
    dry_vst_bright = dry_vst_sorted[: max(8, len(dry_vst_sorted) // 2)]
    if len(dry_vst_bright) >= 2:
        for _ in range(8):
            a1, a2 = [dry_vst_bright[int(x)] for x in rng_null.choice(len(dry_vst_bright), size=2, replace=False)]
            s1, _, _ = vst_bank.available_pitches_and_vels(a1)
            s2, _, _ = vst_bank.available_pitches_and_vels(a2)
            n1 = vst_bank.to_sounding_notes(a1, s3d._sample_phrase_notes_adj(s1, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            n2 = vst_bank.to_sounding_notes(a2, s3d._sample_phrase_notes_adj(s2, rng_null, dur_s=4.0, n_notes=6, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w1 = vst_bank.render_track_phrase(a1, n1, dur_s=4.0, pan=-0.6)
            w2 = vst_bank.render_track_phrase(a2, n2, dur_s=4.0, pan=+0.6)
            null_clips.append({"source": "vst3", "wav": (w1 + w2).astype(np.float32), "tracks": [n1, n2]})

    return {
        "probe_clips": probe_clips,
        "n_probe_sf2_sources": n_each,
        "n_probe_vst3_sources": n_each,
        "dry_vst_bright_hf_min": round(min(_vst3_hf_ratio(vst_bank.presets[a]) for a in dry_vst_bright), 5) if dry_vst_bright else 0.0,
        "dry_vst_bright_hf_max": round(max(_vst3_hf_ratio(vst_bank.presets[a]) for a in dry_vst_bright), 5) if dry_vst_bright else 0.0,
        "k2_mixes": k2_mixes,
        "null_clips": null_clips,
        "n_fx_modes": len(fx_modes),
    }


def _eval_fx_suite_multi_arm(
    fac: fac_mod.H1V8Step3Factorized,
    fx_fix: Dict[str, Any],
    device: torch.device,
    gate_v10: Any,
    arms: Tuple[str, ...] = ("factorized", "v10_ref", "adj_ref"),
) -> Dict[str, Dict[str, Any]]:
    with torch.no_grad():
        X_by: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        y_mode, y_rt60, y_drv, groups, fx_keys = [], [], [], [], []
        for cl in fx_fix["probe_clips"]:
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(cl["wav"]).to(device))
            o = fac.forward_step3_on_tracks(b, [cl["notes"]], return_diagnostic_refs=True)
            if not o["e_timbre_dry"]:
                continue
            for a in arms:
                X_by[a].append(_arm_output_view(o, a)["e_timbre_dry"][0].cpu().numpy())
            y_mode.append(cl["mode_idx"])
            y_rt60.append(cl["rt60"])
            y_drv.append(cl["drive_db"])
            groups.append(cl["uid"])
            fx_keys.append((cl["ins_idx"], cl["bus_idx"]))

        ym_arr = np.array(y_mode, dtype=np.int64)
        yr_arr = np.array(y_rt60, dtype=np.float64)
        yd_arr = np.array(y_drv, dtype=np.float64)
        g_arr = np.array(groups)
        chance = 1.0 / float(fx_fix["n_fx_modes"])

        # Note: `factorized` and `v10_ref` have bit-identical Head 1 (`e_timbre_dry`), compute once per unique `X_arr`!
        leak_cache: Dict[str, Dict[str, Any]] = {}
        for a in arms:
            if a == "v10_ref" and "factorized" in leak_cache:
                leak_cache[a] = leak_cache["factorized"]
                continue
            X_arr = np.stack(X_by[a], axis=0)
            gkf = GroupKFold(n_splits=5)
            lr_a, mlp_a, k5_a, k15_a = [], [], [], []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                for tr_i, te_i in gkf.split(X_arr, ym_arr, g_arr):
                    Xtr, Xte, ytr, yte = X_arr[tr_i], X_arr[te_i], ym_arr[tr_i], ym_arr[te_i]
                    gtr = g_arr[tr_i]
                    inner = GroupKFold(n_splits=3)
                    best_c, best_s = 1.0, -1.0
                    for c in (0.1, 1.0, 10.0):
                        scs = [float(accuracy_score(ytr[iva], make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                        if float(np.mean(scs)) > best_s:
                            best_s = float(np.mean(scs)); best_c = c
                    lr_a.append(float(accuracy_score(yte, make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=500)).fit(Xtr, ytr).predict(Xte))))

                    best_al, best_s = 0.1, -1.0
                    for al in (1e-3, 1e-2, 1e-1, 1.0):
                        scs = [float(accuracy_score(ytr[iva], make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=al, max_iter=400, random_state=42)).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]))) for itr, iva in inner.split(Xtr, ytr, gtr)]
                        if float(np.mean(scs)) > best_s:
                            best_s = float(np.mean(scs)); best_al = al
                    mlp_a.append(float(accuracy_score(yte, make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=best_al, max_iter=400, random_state=42)).fit(Xtr, ytr).predict(Xte))))
                    k5_a.append(float(accuracy_score(yte, KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(Xtr, ytr).predict(Xte))))
                    k15_a.append(float(accuracy_score(yte, KNeighborsClassifier(n_neighbors=15, metric="cosine").fit(Xtr, ytr).predict(Xte))))

            S = np.matmul(X_arr, X_arr.T)
            sp_v, sf_v = [], []
            for i in range(len(X_arr)):
                for j in range(i + 1, len(X_arr)):
                    if groups[i] == groups[j] and fx_keys[i] != fx_keys[j]:
                        sp_v.append(float(S[i, j]))
                    elif groups[i] != groups[j] and fx_keys[i] == fx_keys[j]:
                        sf_v.append(float(S[i, j]))
            sp_m = float(np.mean(sp_v)) if sp_v else 0.0
            sf_m = float(np.mean(sf_v)) if sf_v else 0.0

            lr_m = float(np.mean(lr_a))
            mlp_m = float(np.mean(mlp_a))
            k5_m = float(np.mean(k5_a))
            k15_m = float(np.mean(k15_a))
            leak_cache[a] = {
                "n_samples": int(len(X_arr)),
                "n_sf2_sources": int(fx_fix["n_probe_sf2_sources"]),
                "n_vst3_sources": int(fx_fix["n_probe_vst3_sources"]),
                "chance": round(chance, 4),
                "discrete_fx_mode_logreg_acc": round(lr_m, 4),
                "discrete_fx_mode_logreg_excess": round(lr_m - chance, 4),
                "discrete_fx_mode_mlp_cv_acc": round(mlp_m, 4),
                "discrete_fx_mode_mlp_cv_excess": round(mlp_m - chance, 4),
                "discrete_fx_mode_knn5_acc": round(k5_m, 4),
                "discrete_fx_mode_knn5_excess": round(k5_m - chance, 4),
                "discrete_fx_mode_knn15_acc": round(k15_m, 4),
                "discrete_fx_mode_knn15_excess": round(k15_m - chance, 4),
                "rt60_cv_probes": _cv_reg_r2_fixed(X_arr, yr_arr, g_arr, "rt60"),
                "drive_cv_probes": _cv_reg_r2_fixed(X_arr, yd_arr, g_arr, "drive_db"),
                "same_patch_diff_fx_cos": round(sp_m, 4),
                "diff_patch_same_fx_cos": round(sf_m, 4),
                "anti_collapse_margin": round(sp_m - sf_m, 4),
            }

        # 2. `K = 2` disentanglement (Oracle, Pred, Oracle+ablate_bus_global) on ONE core pass per mix!
        def _empty_k2() -> Dict[str, Any]:
            return {
                "bus_embs": [], "ins_embs": [], "mix_ids": [], "ins_ids": [], "bus_ids": [],
                "ins_c": 0, "ins_n": 0, "bus_c": 0, "bus_n": 0,
                "ins_cm": np.zeros((len(INSERT_FX_CLASSES), len(INSERT_FX_CLASSES)), dtype=int),
                "bus_cm": np.zeros((len(BUS_FX_CLASSES), len(BUS_FX_CLASSES)), dtype=int),
                "rt_gt": [], "rt_pr": [], "dr_gt": [], "dr_pr": [],
            }

        k2_acc: Dict[str, Dict[str, Dict[str, Any]]] = {
            a: {"oracle": _empty_k2(), "pred": _empty_k2(), "oracle_abl": _empty_k2()}
            for a in arms
        }

        def _rec_k2(st: Dict[str, Any], o_view: Dict[str, Any], mi: int, ins_metas: List[Dict[str, Any]], bus_meta: Dict[str, Any], active_trks: Sequence[Sequence[Dict[str, Any]]]) -> None:
            for ti in range(min(2, len(o_view["e_fx_insert"]))):
                if not active_trks[ti]:
                    continue
                st["bus_embs"].append(o_view["e_fx_bus"][ti].cpu().numpy())
                st["ins_embs"].append(o_view["e_fx_insert"][ti].cpu().numpy())
                st["mix_ids"].append(mi)
                gt_i = int(ins_metas[ti]["insert_idx"])
                gt_b = int(bus_meta["bus_idx"])
                st["ins_ids"].append(gt_i)
                st["bus_ids"].append(gt_b)
                pr_i = int(torch.argmax(o_view["insert_fam_logits"][ti]).item())
                pr_b = int(torch.argmax(o_view["bus_fam_logits"][ti]).item())
                st["ins_cm"][gt_i, pr_i] += 1
                st["bus_cm"][gt_b, pr_b] += 1
                st["ins_c"] += int(pr_i == gt_i); st["ins_n"] += 1
                st["bus_c"] += int(pr_b == gt_b); st["bus_n"] += 1
                st["rt_gt"].append(float(bus_meta["bus_rt60_s"]))
                st["rt_pr"].append(float(o_view["bus_rt60_norm"][ti].item()) * 2.5)
                st["dr_gt"].append(float(ins_metas[ti]["drive_db"]))
                st["dr_pr"].append(float(o_view["insert_drive_norm"][ti].item()) * 24.0)

        for mi, mrec in enumerate(fx_fix["k2_mixes"]):
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(mrec["wav"]).to(device))
            oo = fac.forward_step3_on_tracks(b, mrec["gt_trks"], ablate_bus_global=False, return_diagnostic_refs=True)
            oa = fac.forward_step3_on_tracks(b, mrec["gt_trks"], ablate_bus_global=True, return_diagnostic_refs=True)
            pr_trks = gate_v10._predict_h1_v8b_adj_clusters_matched_to_gt(fac, b, mrec["gt_trks"], float(mrec["dur_s"]))
            op = fac.forward_step3_on_tracks(b, pr_trks, ablate_bus_global=False, return_diagnostic_refs=True)
            for a in arms:
                _rec_k2(k2_acc[a]["oracle"], _arm_output_view(oo, a), mi, mrec["ins_metas"], mrec["bus_meta"], mrec["gt_trks"])
                _rec_k2(k2_acc[a]["pred"], _arm_output_view(op, a), mi, mrec["ins_metas"], mrec["bus_meta"], pr_trks)
                if a in ("factorized", "adj_ref"):
                    _rec_k2(k2_acc[a]["oracle_abl"], _arm_output_view(oa, a), mi, mrec["ins_metas"], mrec["bus_meta"], mrec["gt_trks"])

        def _fin_k2(st: Dict[str, Any]) -> Dict[str, Any]:
            if not st["bus_embs"]:
                return {}
            B_m = np.stack(st["bus_embs"], axis=0)
            I_m = np.stack(st["ins_embs"], axis=0)
            SB = np.matmul(B_m, B_m.T)
            SI = np.matmul(I_m, I_m.T)
            b_same, b_diff, b_same_fx_dm, i_same_dm, i_diff_sm = [], [], [], [], []
            for u in range(len(st["mix_ids"])):
                for v in range(u + 1, len(st["mix_ids"])):
                    if st["mix_ids"][u] == st["mix_ids"][v]:
                        b_same.append(float(SB[u, v]))
                        if st["ins_ids"][u] != st["ins_ids"][v]:
                            i_diff_sm.append(float(SI[u, v]))
                    else:
                        if st["bus_ids"][u] != st["bus_ids"][v]:
                            b_diff.append(float(SB[u, v]))
                        else:
                            b_same_fx_dm.append(float(SB[u, v]))
                        if st["ins_ids"][u] == st["ins_ids"][v]:
                            i_same_dm.append(float(SI[u, v]))
            bs_m = float(np.mean(b_same)) if b_same else 0.0
            bd_m = float(np.mean(b_diff)) if b_diff else 0.0
            bsfx_m = float(np.mean(b_same_fx_dm)) if b_same_fx_dm else None
            is_m = float(np.mean(i_same_dm)) if i_same_dm else 0.0
            id_m = float(np.mean(i_diff_sm)) if i_diff_sm else 0.0
            rt_g, rt_p = np.array(st["rt_gt"]), np.array(st["rt_pr"])
            dr_g, dr_p = np.array(st["dr_gt"]), np.array(st["dr_pr"])
            rt_r = float(np.corrcoef(rt_g, rt_p)[0, 1]) if np.std(rt_g) > 1e-6 and np.std(rt_p) > 1e-6 else 0.0
            dr_r = float(np.corrcoef(dr_g, dr_p)[0, 1]) if np.std(dr_g) > 1e-6 and np.std(dr_p) > 1e-6 else 0.0
            rn_m = rt_g > 0.05
            dn_m = dr_g > 0.5
            rt_rn = float(np.corrcoef(rt_g[rn_m], rt_p[rn_m])[0, 1]) if int(np.sum(rn_m)) >= 5 and np.std(rt_g[rn_m]) > 1e-6 and np.std(rt_p[rn_m]) > 1e-6 else 0.0
            dr_rn = float(np.corrcoef(dr_g[dn_m], dr_p[dn_m])[0, 1]) if int(np.sum(dn_m)) >= 5 and np.std(dr_g[dn_m]) > 1e-6 and np.std(dr_p[dn_m]) > 1e-6 else 0.0
            return {
                "bus_same_mix_cos": round(bs_m, 4),
                "bus_diff_mix_cos": round(bd_m, 4),
                "bus_same_fx_diff_mix_cos": round(bsfx_m, 4) if bsfx_m is not None else None,
                "bus_axis": round(bs_m - bd_m, 4),
                "ins_same_diff_mix_cos": round(is_m, 4),
                "ins_diff_same_mix_cos": round(id_m, 4),
                "ins_axis": round(is_m - id_m, 4),
                "insert_fam_acc": round(float(st["ins_c"]) / max(1, st["ins_n"]), 4),
                "bus_fam_acc": round(float(st["bus_c"]) / max(1, st["bus_n"]), 4),
                "rt60_pearson_r": round(rt_r, 4),
                "rt60_pearson_r_nonzero": round(rt_rn, 4),
                "drive_pearson_r": round(dr_r, 4),
                "drive_pearson_r_nonzero": round(dr_rn, 4),
                "insert_cm": st["ins_cm"].tolist(),
                "bus_cm": st["bus_cm"].tolist(),
            }

        # 3. Disaggregated SF2 vs genuinely brightest `.vst3` dry null (`false_drive` & exact canonical `false_reverb`!)
        null_acc = {
            a: {
                "sf2": {"n": 0, "fd": 0, "fr": 0, "fr_bus_cls": 0, "fr_ins_rev": 0, "fr_bus_wet": 0},
                "vst3": {"n": 0, "fd": 0, "fr": 0, "fr_bus_cls": 0, "fr_ins_rev": 0, "fr_bus_wet": 0},
            }
            for a in arms
        }
        for nc in fx_fix["null_clips"]:
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(nc["wav"]).to(device))
            o = fac.forward_step3_on_tracks(b, nc["tracks"], return_diagnostic_refs=True)
            src = nc["source"]
            for a in arms:
                ov = _arm_output_view(o, a)
                for ti in range(len(ov["insert_fam_logits"])):
                    null_acc[a][src]["n"] += 1
                    pi = int(torch.argmax(ov["insert_fam_logits"][ti]).item())
                    pb = int(torch.argmax(ov["bus_fam_logits"][ti]).item())
                    pwet = float(torch.sigmoid(ov["bus_wet_logit"][ti]).item())
                    if pi == 1:
                        null_acc[a][src]["fd"] += 1
                    if (pb in (1, 3)) or (pi == 4) or (pwet >= 0.5):
                        null_acc[a][src]["fr"] += 1
                    if pb in (1, 3):
                        null_acc[a][src]["fr_bus_cls"] += 1
                    if pi == 4:
                        null_acc[a][src]["fr_ins_rev"] += 1
                    if pwet >= 0.5:
                        null_acc[a][src]["fr_bus_wet"] += 1

        out: Dict[str, Dict[str, Any]] = {}
        for a in arms:
            ns, nv = null_acc[a]["sf2"], null_acc[a]["vst3"]
            tot_n = ns["n"] + nv["n"]
            tot_fd = ns["fd"] + nv["fd"]
            tot_fr = ns["fr"] + nv["fr"]
            out[a] = {
                "timbre_fx_leakage_cv": leak_cache[a],
                "k2_disentanglement_oracle": _fin_k2(k2_acc[a]["oracle"]),
                "k2_disentanglement_pred": _fin_k2(k2_acc[a]["pred"]),
                "k2_disentanglement_oracle_ablate_bus_global": _fin_k2(k2_acc[a]["oracle_abl"]) if a in ("factorized", "adj_ref") else None,
                "clean_dry_bright_null": {
                    "n_tracks": tot_n,
                    "false_drive_rate": round(float(tot_fd) / max(1, tot_n), 4),
                    "false_reverb_rate": round(float(tot_fr) / max(1, tot_n), 4),
                    "max_false_fx_rate": round(float(max(tot_fd, tot_fr)) / max(1, tot_n), 4),
                    "vst3_bright_hf_range": [fx_fix["dry_vst_bright_hf_min"], fx_fix["dry_vst_bright_hf_max"]],
                    "sf2_only": {
                        "n": ns["n"],
                        "false_drive_rate": round(float(ns["fd"]) / max(1, ns["n"]), 4),
                        "false_reverb_rate": round(float(ns["fr"]) / max(1, ns["n"]), 4),
                        "false_reverb_bus_cls_rate": round(float(ns["fr_bus_cls"]) / max(1, ns["n"]), 4),
                        "false_reverb_ins_rev_rate": round(float(ns["fr_ins_rev"]) / max(1, ns["n"]), 4),
                        "false_reverb_bus_wet_rate": round(float(ns["fr_bus_wet"]) / max(1, ns["n"]), 4),
                        "max_false_fx_rate": round(float(max(ns["fd"], ns["fr"])) / max(1, ns["n"]), 4),
                    },
                    "vst3_only": {
                        "n": nv["n"],
                        "false_drive_rate": round(float(nv["fd"]) / max(1, nv["n"]), 4),
                        "false_reverb_rate": round(float(nv["fr"]) / max(1, nv["n"]), 4),
                        "false_reverb_bus_cls_rate": round(float(nv["fr_bus_cls"]) / max(1, nv["n"]), 4),
                        "false_reverb_ins_rev_rate": round(float(nv["fr_ins_rev"]) / max(1, nv["n"]), 4),
                        "false_reverb_bus_wet_rate": round(float(nv["fr_bus_wet"]) / max(1, nv["n"]), 4),
                        "max_false_fx_rate": round(float(max(nv["fd"], nv["fr"])) / max(1, nv["n"]), 4),
                    },
                },
            }
        return out


# =============================================================================
# 3. VELOCITY SUITE: NATIVE-DBFS (`rms_ref=1.0`) + SPECTRAL-TILT `MAE_abs_inv`,
#    TRUE `K>=2` POLYPHONIC MIX-DRIVEN BUS COMP, IDIOMATIC RANGES & 2-HAND CHORDS (`D-E130-3(b,d)`)
# =============================================================================
def _measure_native_note_cues(
    fac: fac_mod.H1V8Step3Factorized,
    wav: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Measure non-self-normalized (`rms_ref=1.0`) `s0_harm4_dbfs` AND `c^0`-invariant `H2..H5/H1` tilt per note."""
    nd = fac.extract_native_dbfs_harmonics(torch.from_numpy(wav).to(device))
    s0_h4 = nd["s0_harm4_dbfs_key"]
    tilt = nd["harm_tilt_25_over_1_db_key"]
    T = int(s0_h4.shape[0])
    dbfs_vals, tilt_vals = [], []
    for ev in notes:
        ki = max(0, min(int(s0_h4.shape[1]) - 1, int(ev["pitch_midi"]) - MIDI_LO_V8))
        t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / 0.01))))
        t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / 0.01))))
        tae = min(T, max(t0 + 4, min(t1, t0 + 35)))
        pk_rel = int(torch.argmax(s0_h4[t0:tae, ki]).item())
        dbfs_vals.append(float(s0_h4[t0 + pk_rel, ki].item()))
        tilt_vals.append(float(tilt[t0 + pk_rel, ki].item()))
    return np.array(dbfs_vals, dtype=np.float64), np.array(tilt_vals, dtype=np.float64)


def _invert_per_pitch_curve(
    obs_vals: np.ndarray,
    note_pitches: Sequence[int],
    v_pr: np.ndarray,
    cal_grid: np.ndarray,
    cal_by_pitch: Dict[int, np.ndarray],
    min_span_db: float = 1.0,
) -> Optional[float]:
    """Per-pitch (`b_reg`-aligned) monotonic curve inversion returning `v_mean_hat_audio` (or `None` if flat)."""
    if not cal_by_pitch:
        return None
    cal_ps = sorted(cal_by_pitch.keys())
    est_means = []
    for obs, pm, vp in zip(obs_vals, note_pitches, v_pr):
        if pm <= cal_ps[0]:
            curve = cal_by_pitch[cal_ps[0]]
        elif pm >= cal_ps[-1]:
            curve = cal_by_pitch[cal_ps[-1]]
        else:
            # Linearly interpolate calibration curve between bracketing pitches
            hi_idx = next(i for i, cp in enumerate(cal_ps) if cp >= pm)
            lo_idx = max(0, hi_idx - 1)
            p0, p1 = cal_ps[lo_idx], cal_ps[hi_idx]
            if p0 == p1:
                curve = cal_by_pitch[p0]
            else:
                alpha = float(pm - p0) / float(p1 - p0)
                curve = (1.0 - alpha) * cal_by_pitch[p0] + alpha * cal_by_pitch[p1]
        if float(np.max(curve) - np.min(curve)) < min_span_db:
            continue
        order = np.argsort(curve)
        v_est_i = float(np.interp(float(obs), curve[order], cal_grid[order]))
        est_means.append(v_est_i - float(vp))
    if not est_means:
        return None
    return float(np.median(est_means))


def _sample_2hand_chordal_vst3_phrase(
    p_pool: Sequence[int],
    rng: np.random.Generator,
    allowed_vels: Sequence[int],
    dur_s: float = 4.0,
) -> List[Dict[str, Any]]:
    """True 2-hand polyphonic chordal phrase (LH low anchor + RH voiced chord, realistic velocity spread)."""
    ps = sorted(int(x) for x in p_pool)
    if len(ps) < 2:
        return []
    # Pick 4 chord events across 4.0 s, 2 simultaneous notes per beat (8 notes total)
    notes: List[Dict[str, Any]] = []
    v_mu = float(rng.uniform(62.0, 96.0))
    v_sig = float(rng.uniform(14.0, 20.0))
    lo_half = ps[: max(1, len(ps) // 2)]
    hi_half = ps[max(1, len(ps) // 2):]
    for ci in range(4):
        on_s = round(0.12 + ci * 0.90 + float(rng.uniform(-0.02, 0.02)), 4)
        off_s = round(min(dur_s - 0.10, on_s + float(rng.uniform(0.55, 0.78))), 4)
        p_lh = int(lo_half[int(rng.integers(0, len(lo_half)))])
        p_rh = int(hi_half[int(rng.integers(0, len(hi_half)))])
        for p_pick, bias in ((p_lh, -6.0), (p_rh, +6.0)):
            v_raw = float(np.clip(rng.normal(v_mu + bias, v_sig), 24.0, 126.0))
            v_q = int(min(allowed_vels, key=lambda vv: abs(vv - v_raw)))
            notes.append({"pitch_midi": p_pick, "onset_s": on_s, "offset_s": off_s, "vel": v_q})
    return notes


def _eval_velocity_suite_multi_arm(
    fac: fac_mod.H1V8Step3Factorized,
    tm_bank: Any,
    vst_bank: Any,
    s3d: Any,
    comp_v10: Any,
    device: torch.device,
    seed: int = 41505,
    stratum_key: str = "val_stratum",
    maestro_split_mode: str = "eval_val_test",
    arms: Tuple[str, ...] = ("factorized", "v10_ref", "adj_ref"),
) -> Dict[str, Dict[str, Any]]:
    with torch.no_grad():
        rng = np.random.default_rng(seed)
        cal_grid = np.array([32.0, 56.0, 80.0, 104.0, 124.0], dtype=np.float64)

        def _score_clip_all(
            wav: np.ndarray,
            tracks: Sequence[Sequence[Dict[str, Any]]],
            target_ti: int = 0,
            cal_dbfs_by_p: Optional[Dict[int, np.ndarray]] = None,
            cal_tilt_by_p: Optional[Dict[int, np.ndarray]] = None,
            fixed_prior_off: Optional[float] = None,
            cluster_id: str = "default",
        ) -> Optional[Dict[str, Dict[str, Any]]]:
            notes = tracks[target_ti]
            if len(notes) < 4:
                return None
            v_gt = np.array([float(n["vel"]) for n in notes], dtype=np.float64)
            if float(np.std(v_gt)) < 5.0:
                return None
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(wav).to(device))
            o = fac.forward_step3_on_tracks(b, tracks, return_diagnostic_refs=True)
            if target_ti >= len(o["vel_rel_preds"]) or len(o["vel_rel_preds"][target_ti]) != len(notes):
                return None

            obs_dbfs = obs_tilt = None
            note_ps = [int(n["pitch_midi"]) for n in notes]
            if cal_dbfs_by_p is not None or cal_tilt_by_p is not None:
                obs_dbfs, obs_tilt = _measure_native_note_cues(fac, wav, notes, device)

            vc = v_gt - np.mean(v_gt)
            mae_null_rel = float(np.mean(np.abs(vc)))
            mae_null_abs = float(np.mean(np.abs(80.0 - v_gt)))
            res_by: Dict[str, Dict[str, Any]] = {}
            for a in arms:
                ov = _arm_output_view(o, a)
                v_pr = ov["vel_rel_preds"][target_ti].cpu().numpy().astype(np.float64)
                r = float(np.corrcoef(v_pr, vc)[0, 1]) if np.std(v_pr) > 1e-6 else 0.0
                rho = float(spearmanr(v_pr, vc).statistic) if np.std(v_pr) > 1e-6 else 0.0
                if not math.isfinite(rho):
                    rho = 0.0
                mae_rel = float(np.mean(np.abs(v_pr - vc)))
                nmae = mae_rel / max(1e-6, mae_null_rel)

                mae_abs_dbfs: Optional[float] = None
                mae_abs_tilt: Optional[float] = None
                if cal_dbfs_by_p is not None and obs_dbfs is not None:
                    vm = _invert_per_pitch_curve(obs_dbfs, note_ps, v_pr, cal_grid, cal_dbfs_by_p, min_span_db=1.0)
                    if vm is not None:
                        mae_abs_dbfs = float(np.mean(np.abs(np.clip(vm + v_pr, 1.0, 127.0) - v_gt)))
                elif fixed_prior_off is not None:
                    mae_abs_dbfs = float(np.mean(np.abs(np.clip(fixed_prior_off + v_pr, 1.0, 127.0) - v_gt)))
                if cal_tilt_by_p is not None and obs_tilt is not None:
                    vmt = _invert_per_pitch_curve(obs_tilt, note_ps, v_pr, cal_grid, cal_tilt_by_p, min_span_db=1.0)
                    if vmt is not None:
                        mae_abs_tilt = float(np.mean(np.abs(np.clip(vmt + v_pr, 1.0, 127.0) - v_gt)))

                dp = _clip_dyn_prob(ov, a, target_ti)
                res_by[a] = {
                    "r": r, "rho": rho, "mae_rel": mae_rel, "mae_null": mae_null_rel, "nmae": nmae,
                    "mae_abs_dbfs_inv": mae_abs_dbfs,
                    "mae_abs_tilt_inv": mae_abs_tilt,
                    "mae_null_abs": mae_null_abs,
                    "clip_dyn_p": dp,
                    "cluster_id": cluster_id,
                }
            return res_by

        def _agg(rows: List[Dict[str, Any]], include_ci: bool = False) -> Dict[str, Any]:
            """Aggregate strictly with ZERO `99.0` sentinels (`None` whenever invalid)."""
            if not rows:
                return {
                    "n": 0, "r": None, "rho": None, "mae_rel": None, "mae_null": None, "nmae": None,
                    "n_valid_abs_dbfs": 0, "mae_abs_dbfs_inv": None,
                    "n_valid_abs_tilt": 0, "mae_abs_tilt_inv": None,
                    "mae_null_abs": None,
                }
            dbfs_v = [float(x["mae_abs_dbfs_inv"]) for x in rows if x["mae_abs_dbfs_inv"] is not None and math.isfinite(float(x["mae_abs_dbfs_inv"]))]
            tilt_v = [float(x["mae_abs_tilt_inv"]) for x in rows if x["mae_abs_tilt_inv"] is not None and math.isfinite(float(x["mae_abs_tilt_inv"]))]
            out_d: Dict[str, Any] = {
                "n": len(rows),
                "r": round(float(np.mean([x["r"] for x in rows])), 4),
                "rho": round(float(np.mean([x["rho"] for x in rows])), 4),
                "mae_rel": round(float(np.mean([x["mae_rel"] for x in rows])), 3),
                "mae_null": round(float(np.mean([x["mae_null"] for x in rows])), 3),
                "nmae": round(float(np.mean([x["nmae"] for x in rows])), 4),
                "n_valid_abs_dbfs": len(dbfs_v),
                "mae_abs_dbfs_inv": round(float(np.mean(dbfs_v)), 3) if dbfs_v else None,
                "n_valid_abs_tilt": len(tilt_v),
                "mae_abs_tilt_inv": round(float(np.mean(tilt_v)), 3) if tilt_v else None,
                "mae_null_abs": round(float(np.mean([x["mae_null_abs"] for x in rows])), 3),
            }
            if include_ci:
                out_d["r_cluster_ci95"] = _cluster_bootstrap_ci([x["r"] for x in rows], [x["cluster_id"] for x in rows])
            return out_d

        # Accumulators per arm
        acc: Dict[str, Dict[str, Any]] = {
            a: {
                "tm_narrow": [], "tm_wide": [], "tm_comp_solo": [], "tm_comp_poly_k2": [],
                "tm_by_fam": {},
                "vst_narrow": [], "vst_idiom_1_2oct": [], "vst_2hand": [],
                "vst_comp_solo": [], "vst_comp_poly_k2": [],
                "vst_narrow_by_strat": {},
                "maestro_dry": [], "maestro_comp_solo": [],
                "eq_sf2_bias": [], "eq_sf2_sslope": [], "eq_sf2_aslope": [],
                "eq_vst_bias": [], "eq_vst_aslope": [], "eq_vst_by_strat": {},
                "org_hit": 0, "org_tot": 0,
                "vst_flat_hit": 0, "vst_flat_tot": 0,
                "cp_non_abst": 0, "cp_tot": 0,
                "dyn_pos": [], "dyn_neg": [], "cp_dyn": [],
            }
            for a in arms
        }

        # 1. `TimGM6mb` Broad Orchestral (Clamped Idiomatic Ranges + Per-Pitch Native-dBFS & Tilt Curves + True `K=2` Poly Comp!)
        resp_tm = [p for p in tm_bank.progs if tm_bank.meta[p]["vel_identifiable"]]
        fam_bkts: Dict[str, List[int]] = {}
        for p in resp_tm:
            fam_bkts.setdefault(comp_v10._gm_family_name(p), []).append(p)
        picked_tm: List[int] = []
        for fn in sorted(fam_bkts.keys()):
            picked_tm.extend(fam_bkts[fn][:4])
        picked_tm = picked_tm[:32]

        for pi, p in enumerate(picked_tm):
            m = tm_bank.meta[p]
            lo, hi = _idiomatic_sf2_range(p, m)
            p_pool = list(range(lo, hi + 1))
            # On-demand exact per-pitch zero-bleed isolated single-note calibration cache (eliminates keyzone & tail bleed!)
            cal_dbfs_map: Dict[int, np.ndarray] = {}
            cal_tilt_map: Dict[int, np.ndarray] = {}

            def _ensure_tm_pitch_cal(notes_seq: Sequence[Dict[str, Any]]) -> None:
                for ev in notes_seq:
                    pm = int(ev["pitch_midi"])
                    if pm in cal_dbfs_map:
                        continue
                    cd_v, ct_v = [], []
                    for v in cal_grid:
                        cn1 = [{"pitch_midi": pm, "onset_s": 0.05, "offset_s": 0.45, "vel": int(v)}]
                        w1 = tm_bank.render_track_phrase(p, cn1, dur_s=0.65, pan=0.0, gain_db=0.0)
                        d1, t1 = _measure_native_note_cues(fac, w1, cn1, device)
                        cd_v.append(float(d1[0]))
                        ct_v.append(float(t1[0]))
                    cal_dbfs_map[pm] = np.array(cd_v, dtype=np.float64)
                    cal_tilt_map[pm] = np.array(ct_v, dtype=np.float64)

            fam = comp_v10._gm_family_name(p)
            comp_p = picked_tm[(pi + 7) % len(picked_tm)]
            c_lo, c_hi = _idiomatic_sf2_range(comp_p, tm_bank.meta[comp_p])
            c_pool = list(range(c_lo, c_hi + 1))

            for si in range(5):
                # Narrow (`<= 16 st`)
                nt_n = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", max_span_st=16)
                _ensure_tm_pitch_cal(nt_n)
                w_n = tm_bank.render_track_phrase(p, nt_n, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)), gain_db=0.0)
                rn_all = _score_clip_all(w_n, [nt_n], 0, cal_dbfs_map, cal_tilt_map, cluster_id=fam)
                if rn_all:
                    for a in arms:
                        acc[a]["tm_narrow"].append(rn_all[a])
                        acc[a]["tm_by_fam"].setdefault(fam, []).append(rn_all[a])
                        if rn_all[a]["clip_dyn_p"] is not None:
                            acc[a]["dyn_pos"].append(rn_all[a]["clip_dyn_p"])

                # Wide (clamped idiomatic full range!)
                nt_w = s3d._sample_phrase_notes_adj(p_pool, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", max_span_st=None)
                _ensure_tm_pitch_cal(nt_w)
                w_w = tm_bank.render_track_phrase(p, nt_w, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)), gain_db=0.0)
                rw_all = _score_clip_all(w_w, [nt_w], 0, cal_dbfs_map, cal_tilt_map, cluster_id=fam)
                if rw_all:
                    for a in arms:
                        acc[a]["tm_wide"].append(rw_all[a])

                if si < 2:
                    # (i) Solo fixed-threshold bus comp (reference comparison)
                    rms_n = math.sqrt(float(np.mean(w_n.astype(np.float64) ** 2)) + 1e-12)
                    w_op = (w_n * (0.14 / max(rms_n, 1e-6)) * float(10.0 ** (float(rng.uniform(-4.0, 4.0)) / 20.0))).astype(np.float32)
                    ratio_c = float(rng.uniform(3.0, 6.0))
                    thr_c = float(rng.uniform(-24.0, -18.0))
                    w_cp_s = s3d.apply_bus_compressor_adj(w_op, ratio=ratio_c, thresh_db=thr_c, sr=SR_DEFAULT, split="eval")
                    rcs_all = _score_clip_all(w_cp_s, [nt_n], 0, None, None, cluster_id=fam)
                    if rcs_all:
                        for a in arms:
                            acc[a]["tm_comp_solo"].append(rcs_all[a])

                    # (ii) TRUE `K = 2` polyphonic mix-driven fixed-threshold bus comp (`D-E130-3(d)` / `D-F011-P3`)!
                    nt_bg = s3d._sample_phrase_notes_adj(c_pool, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", max_span_st=16)
                    w_t0 = tm_bank.render_track_phrase(p, nt_n, dur_s=4.0, pan=-0.55, gain_db=0.0)
                    w_bg = tm_bank.render_track_phrase(comp_p, nt_bg, dur_s=4.0, pan=+0.55, gain_db=0.0)
                    rms_bg = math.sqrt(float(np.mean(w_bg.astype(np.float64) ** 2)) + 1e-12)
                    if rms_bg > 1e-6:
                        w_bg = (w_bg * (rms_n / rms_bg) * float(rng.uniform(0.75, 1.25))).astype(np.float32)
                    w_mix2 = (w_t0 + w_bg).astype(np.float32)
                    rms_m2 = math.sqrt(float(np.mean(w_mix2.astype(np.float64) ** 2)) + 1e-12)
                    w_mix2 = (w_mix2 * (0.14 / max(rms_m2, 1e-6)) * float(10.0 ** (float(rng.uniform(-3.0, 3.0)) / 20.0))).astype(np.float32)
                    w_cp_k2 = s3d.apply_bus_compressor_adj(w_mix2, ratio=ratio_c, thresh_db=thr_c, sr=SR_DEFAULT, split="eval")
                    rck2_all = _score_clip_all(w_cp_k2, [nt_n, nt_bg], 0, None, None, cluster_id=fam)
                    if rck2_all:
                        for a in arms:
                            acc[a]["tm_comp_poly_k2"].append(rck2_all[a])

        # 2. `.vst3` Bank (`Offline-Val` OR `G07-Blind`): Narrow, Idiomatic 1-2 Oct, 2-Hand Chordal, Native-dBFS+Tilt `MAE_abs`, & True `K=2` Poly Comp!
        resp_vids = [aid for aid in vst_bank.ids if bool(vst_bank.presets[aid].get("vel_identifiable", False))]
        for vi, aid in enumerate(resp_vids):
            rec = vst_bank.presets[aid]
            strat = str(rec.get(stratum_key, "unknown"))
            clid = str(rec.get("cluster_id") or aid)
            sus_p, vel_map, _ = vst_bank.available_pitches_and_vels(aid)
            vp = sorted(vel_map.keys()) if vel_map else sus_p[:2]
            pc_v = int(rec["p_center"]) if int(rec["p_center"]) in vel_map else vp[len(vp) // 2]

            # Per-pitch zero-bleed isolated single-note native-dBFS (`rms_ref=1.0`) + `c^0` tilt calibration!
            cal_dbfs_map_v: Dict[int, np.ndarray] = {}
            cal_tilt_map_v: Dict[int, np.ndarray] = {}
            for cp in vp:
                av = vel_map.get(cp, [32, 56, 80, 104, 124])
                if len(av) < 3:
                    continue
                cd_v, ct_v = [], []
                snd_p = int(cp)
                for v in cal_grid:
                    vq = int(min(av, key=lambda vv: abs(vv - v)))
                    cn1 = vst_bank.to_sounding_notes(aid, [{"pitch_midi": int(cp), "onset_s": 0.05, "offset_s": 0.45, "vel": vq}])
                    w1 = vst_bank.render_track_phrase(aid, cn1, dur_s=0.65, pan=0.0)
                    d1, t1 = _measure_native_note_cues(fac, w1, cn1, device)
                    cd_v.append(float(d1[0]))
                    ct_v.append(float(t1[0]))
                    snd_p = int(cn1[0]["pitch_midi"])
                cal_dbfs_map_v[snd_p] = np.array(cd_v, dtype=np.float64)
                cal_tilt_map_v[snd_p] = np.array(ct_v, dtype=np.float64)

            # Idiomatic `1-2` octave pitch pool: strictly true span `max - min <= 24 st` (ZERO `[17, 52, 84]` `5.6`-oct fallback!)
            vp_multi = sorted(p for p, av in vel_map.items() if len(av) >= 3)
            best_sub: List[int] = []
            for ii in range(len(vp_multi)):
                sub = [p for p in vp_multi[ii:] if p - vp_multi[ii] <= 24]
                if len(sub) > len(best_sub) or (
                    len(sub) == len(best_sub) and sub and best_sub
                    and abs(float(np.mean(sub)) - pc_v) < abs(float(np.mean(best_sub)) - pc_v)
                ):
                    best_sub = sub
            idiom_vp = best_sub if len(best_sub) >= 2 else ([pc_v] if pc_v in vp_multi else vp_multi[:1])
            # For 2-hand chordal phrases, strictly require true `<= 24 st` multi-velocity pitches (NO `5.6`-oct fallback!)
            chord_vp = idiom_vp if len(idiom_vp) >= 2 else []

            # Companion `.vst3` track for true `K = 2` polyphonic bus compression
            bg_aid = resp_vids[(vi + 5) % len(resp_vids)] if len(resp_vids) >= 2 else aid
            bg_sus, _, _ = vst_bank.available_pitches_and_vels(bg_aid)

            for si in range(5):
                # Narrow (`pc_v`, `0` leap)
                nt_nr = s3d._sample_phrase_notes_adj([pc_v], rng, dur_s=4.0, n_notes=8, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124])
                for ev in nt_nr:
                    av = vel_map.get(ev["pitch_midi"])
                    if av:
                        ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
                nt_n = vst_bank.to_sounding_notes(aid, nt_nr)
                w_n = vst_bank.render_track_phrase(aid, nt_n, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)))
                rn_all = _score_clip_all(w_n, [nt_n], 0, cal_dbfs_map_v, cal_tilt_map_v, cluster_id=clid)
                if rn_all:
                    for a in arms:
                        acc[a]["vst_narrow"].append(rn_all[a])
                        acc[a]["vst_narrow_by_strat"].setdefault(strat, []).append(rn_all[a])
                        if rn_all[a]["clip_dyn_p"] is not None:
                            acc[a]["dyn_pos"].append(rn_all[a]["clip_dyn_p"])

                # Idiomatic `1-2` octave `.vst3` phrase (`<= 24 st` span, ZERO `5.6`-oct leaps!)
                if len(idiom_vp) >= 2:
                    nt_ir = s3d._sample_phrase_notes_adj(idiom_vp, rng, dur_s=4.0, n_notes=8, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124])
                    for ev in nt_ir:
                        av = vel_map.get(ev["pitch_midi"])
                        if av:
                            ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
                    nt_i = vst_bank.to_sounding_notes(aid, nt_ir)
                    w_i = vst_bank.render_track_phrase(aid, nt_i, dur_s=4.0, pan=float(rng.uniform(-0.5, 0.5)))
                    ri_all = _score_clip_all(w_i, [nt_i], 0, cal_dbfs_map_v, cal_tilt_map_v, cluster_id=clid)
                    if ri_all:
                        for a in arms:
                            acc[a]["vst_idiom_1_2oct"].append(ri_all[a])

                # True 2-hand chordal phrase (`si < 2`, strictly multi-velocity pitches — ZERO v96-only fallback!)
                if si < 2 and len(chord_vp) >= 2:
                    nt_2h_r = _sample_2hand_chordal_vst3_phrase(chord_vp, rng, [32, 56, 80, 104, 124], dur_s=4.0)
                    for ev in nt_2h_r:
                        av = vel_map.get(ev["pitch_midi"])
                        if av:
                            ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
                    nt_2h = vst_bank.to_sounding_notes(aid, nt_2h_r)
                    w_2h = vst_bank.render_track_phrase(aid, nt_2h, dur_s=4.0, pan=float(rng.uniform(-0.4, 0.4)))
                    r2h_all = _score_clip_all(w_2h, [nt_2h], 0, None, None, cluster_id=clid)
                    if r2h_all:
                        for a in arms:
                            acc[a]["vst_2hand"].append(r2h_all[a])

                if si < 2:
                    # (i) Solo fixed-threshold bus comp
                    rms_n = math.sqrt(float(np.mean(w_n.astype(np.float64) ** 2)) + 1e-12)
                    ratio_c = float(rng.uniform(3.0, 6.0))
                    thr_c = float(rng.uniform(-24.0, -18.0))
                    w_op = (w_n * (0.14 / max(rms_n, 1e-6)) * float(10.0 ** (float(rng.uniform(-4.0, 4.0)) / 20.0))).astype(np.float32)
                    w_cp_s = s3d.apply_bus_compressor_adj(w_op, ratio=ratio_c, thresh_db=thr_c, sr=SR_DEFAULT, split="eval")
                    rcs_all = _score_clip_all(w_cp_s, [nt_n], 0, None, None, cluster_id=clid)
                    if rcs_all:
                        for a in arms:
                            acc[a]["vst_comp_solo"].append(rcs_all[a])

                    # (ii) TRUE `K = 2` polyphonic mix-driven fixed-threshold bus comp (`D-E130-3(d)` / `D-F011-P3`)!
                    nt_bg = vst_bank.to_sounding_notes(bg_aid, s3d._sample_phrase_notes_adj(bg_sus, rng, dur_s=4.0, n_notes=7, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
                    w_t0 = vst_bank.render_track_phrase(aid, nt_n, dur_s=4.0, pan=-0.55)
                    w_bg = vst_bank.render_track_phrase(bg_aid, nt_bg, dur_s=4.0, pan=+0.55)
                    rms_bg = math.sqrt(float(np.mean(w_bg.astype(np.float64) ** 2)) + 1e-12)
                    if rms_bg > 1e-6:
                        w_bg = (w_bg * (rms_n / rms_bg) * float(rng.uniform(0.75, 1.25))).astype(np.float32)
                    w_mix2 = (w_t0 + w_bg).astype(np.float32)
                    rms_m2 = math.sqrt(float(np.mean(w_mix2.astype(np.float64) ** 2)) + 1e-12)
                    w_mix2 = (w_mix2 * (0.14 / max(rms_m2, 1e-6)) * float(10.0 ** (float(rng.uniform(-3.0, 3.0)) / 20.0))).astype(np.float32)
                    w_cp_k2 = s3d.apply_bus_compressor_adj(w_mix2, ratio=ratio_c, thresh_db=thr_c, sr=SR_DEFAULT, split="eval")
                    rck2_all = _score_clip_all(w_cp_k2, [nt_n, nt_bg], 0, None, None, cluster_id=clid)
                    if rck2_all:
                        for a in arms:
                            acc[a]["vst_comp_poly_k2"].append(rck2_all[a])

        # 3. Unseen Real-Acoustic `MAESTRO` (`validation` in offline dry-run; `test` only if authorized in G07!)
        m_eval_cat = s3d.MaestroVelocityCatalog(split_mode=maestro_split_mode)
        m_tr_cat = s3d.MaestroVelocityCatalog(split_mode="train")
        m_tr_means = []
        for rec in m_tr_cat.records[:10]:
            sw = m_tr_cat.sample_window(rec, rng, dur_s=4.5, sr=SR_DEFAULT)
            if sw:
                m_tr_means.append(float(np.mean([n["vel"] for n in sw[1]])))
        maestro_tr_mean = float(np.mean(m_tr_means)) if m_tr_means else 68.0
        for rec in m_eval_cat.records:
            for _ in range(3):
                sw = m_eval_cat.sample_window(rec, rng, dur_s=5.0, sr=SR_DEFAULT)
                if sw:
                    m_clid = str(rec.get("item_id") or rec.get("midi_filename") or "maestro")
                    rm_all = _score_clip_all(sw[0], [sw[1]], 0, None, None, fixed_prior_off=maestro_tr_mean, cluster_id=m_clid)
                    if rm_all:
                        for a in arms:
                            acc[a]["maestro_dry"].append(rm_all[a])
                    rms_m = math.sqrt(float(np.mean(sw[0].astype(np.float64) ** 2)) + 1e-12)
                    w_op = (sw[0] * (0.14 / max(rms_m, 1e-6))).astype(np.float32)
                    w_cm = s3d.apply_bus_compressor_adj(w_op, ratio=4.0, thresh_db=-21.0, sr=SR_DEFAULT, split="eval")
                    rcm_all = _score_clip_all(w_cm, [sw[1]], 0, None, None, fixed_prior_off=maestro_tr_mean, cluster_id=m_clid)
                    if rcm_all:
                        for a in arms:
                            acc[a]["maestro_comp_solo"].append(rcm_all[a])

        # 4. `equal_vel` Multi-Register Neutrality (`SF2` clamped idiomatic + `.vst3`)
        multi_tm = [p for p in picked_tm if _idiomatic_sf2_range(p, tm_bank.meta[p])[0] <= 48 and _idiomatic_sf2_range(p, tm_bank.meta[p])[1] >= 72]
        if len(multi_tm) < 16:
            multi_tm = picked_tm
        for p in multi_tm[:24]:
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            eq_p = [pm for pm in (36, 43, 48, 55, 60, 67, 72, 79, 84) if lo <= pm <= hi]
            if len(eq_p) < 4:
                eq_p = sorted({int(round(x)) for x in np.linspace(lo, hi, 7)})
            eq_n = [{"pitch_midi": pm, "onset_s": round(0.10 + 0.42 * i, 4), "offset_s": round(0.42 + 0.42 * i, 4), "vel": 80} for i, pm in enumerate(eq_p)]
            w_eq = tm_bank.render_track_phrase(p, eq_n, dur_s=4.3, pan=0.0)
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
            o = fac.forward_step3_on_tracks(b, [eq_n], return_diagnostic_refs=True)
            for a in arms:
                ov = _arm_output_view(o, a)
                if ov["vel_rel_preds"]:
                    vp_a = ov["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                    acc[a]["eq_sf2_bias"].append(float(np.mean(np.abs(vp_a))))
                    sl = float(np.polyfit(np.array(eq_p, dtype=np.float64), vp_a, 1)[0])
                    acc[a]["eq_sf2_sslope"].append(sl)
                    acc[a]["eq_sf2_aslope"].append(abs(sl))

        # Evaluate ALL responsive `.vst3` presets (`34` on Offline-Val, `37` on G07-Blind; ZERO alphabetical `[:12]` bias!)
        for aid in resp_vids:
            sus_p, _, _ = vst_bank.available_pitches_and_vels(aid)
            if len(sus_p) < 4:
                continue
            strat = str(vst_bank.presets[aid].get(stratum_key, "unknown"))
            eq_n = vst_bank.to_sounding_notes(aid, s3d._sample_multiregister_equal_vel_notes(17, 84, rng, dur_s=4.2, vel=96, explicit_pool=sus_p))
            w_eq = vst_bank.render_track_phrase(aid, eq_n, dur_s=4.2, pan=0.0)
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
            o = fac.forward_step3_on_tracks(b, [eq_n], return_diagnostic_refs=True)
            p_arr = np.array([int(n["pitch_midi"]) for n in eq_n], dtype=np.float64)
            for a in arms:
                ov = _arm_output_view(o, a)
                if ov["vel_rel_preds"]:
                    vp_a = ov["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                    b_val = float(np.mean(np.abs(vp_a)))
                    s_val = abs(float(np.polyfit(p_arr, vp_a, 1)[0]))
                    acc[a]["eq_vst_bias"].append(b_val)
                    acc[a]["eq_vst_aslope"].append(s_val)
                    sb = acc[a]["eq_vst_by_strat"].setdefault(strat, {"bias": [], "aslope": []})
                    sb["bias"].append(b_val)
                    sb["aslope"].append(s_val)

        # 5. Dual-Factor Abstention (`timbre_flat_prior` [v1.0 in factorized!] + `clip_dyn` [adj in factorized!])
        rng_abst = np.random.default_rng(seed + 909)
        org_progs = [p for p in tm_bank.progs if tm_bank.meta[p]["is_organ_harpsi"]]
        for p in org_progs:
            lo, hi = _idiomatic_sf2_range(p, tm_bank.meta[p])
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(lo, hi + 1)), rng_abst, dur_s=3.6, n_notes=7, vel_mode="realistic")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=0.0, flat_vel_override=80)
                b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
                o = fac.forward_step3_on_tracks(b, [nt], return_diagnostic_refs=True)
                for a in arms:
                    ov = _arm_output_view(o, a)
                    if ov["vel_id_logits"]:
                        acc[a]["org_hit"] += int(_flat_prior_prob(ov, a, 0) >= 0.5)
                        acc[a]["org_tot"] += 1
                        dp = _clip_dyn_prob(ov, a, 0)
                        if dp is not None:
                            acc[a]["dyn_neg"].append(dp)

        flat_vids = [aid for aid in vst_bank.ids if not bool(vst_bank.presets[aid].get("vel_identifiable", True))]
        for aid in flat_vids:
            sus_p, _, _ = vst_bank.available_pitches_and_vels(aid)
            nt = vst_bank.to_sounding_notes(aid, s3d._sample_phrase_notes_adj(sus_p, rng_abst, dur_s=3.6, n_notes=7, vel_mode="realistic", allowed_vels=[32, 56, 80, 104, 124]))
            w = vst_bank.render_track_phrase(aid, nt, dur_s=3.6, pan=0.0)
            b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
            o = fac.forward_step3_on_tracks(b, [nt], return_diagnostic_refs=True)
            for a in arms:
                ov = _arm_output_view(o, a)
                if ov["vel_id_logits"]:
                    acc[a]["vst_flat_hit"] += int(_flat_prior_prob(ov, a, 0) >= 0.5)
                    acc[a]["vst_flat_tot"] += 1
                    dp = _clip_dyn_prob(ov, a, 0)
                    if dp is not None:
                        acc[a]["dyn_neg"].append(dp)

        piano_tm = [p for p in tm_bank.progs if p <= 7 and tm_bank.meta[p]["vel_identifiable"]]
        for p in piano_tm:
            for _ in range(3):
                nt = s3d._sample_phrase_notes_adj(list(range(45, 78)), rng_abst, dur_s=3.6, n_notes=8, vel_mode="constant_96")
                w = tm_bank.render_track_phrase(p, nt, dur_s=3.6, pan=float(rng_abst.uniform(-0.4, 0.4)))
                b = fac.extract_frozen_core_frame_bundle(torch.from_numpy(w).to(device))
                o = fac.forward_step3_on_tracks(b, [nt], return_diagnostic_refs=True)
                for a in arms:
                    ov = _arm_output_view(o, a)
                    if ov["vel_id_logits"]:
                        acc[a]["cp_non_abst"] += int(_flat_prior_prob(ov, a, 0) < 0.5)
                        acc[a]["cp_tot"] += 1
                        dp = _clip_dyn_prob(ov, a, 0)
                        if dp is not None:
                            acc[a]["cp_dyn"].append(dp)
                            acc[a]["dyn_neg"].append(dp)

        out: Dict[str, Dict[str, Any]] = {}
        for a in arms:
            st = acc[a]
            tm_n = _agg(st["tm_narrow"])
            tm_cs = _agg(st["tm_comp_solo"])
            tm_ck2 = _agg(st["tm_comp_poly_k2"])
            vs_n = _agg(st["vst_narrow"], include_ci=True)
            vs_cs = _agg(st["vst_comp_solo"])
            vs_ck2 = _agg(st["vst_comp_poly_k2"])
            dyn_acc = (
                float(sum(1 for x in st["dyn_pos"] if x >= 0.5) + sum(1 for x in st["dyn_neg"] if x < 0.5))
                / max(1, len(st["dyn_pos"]) + len(st["dyn_neg"]))
            ) if (st["dyn_pos"] and st["dyn_neg"]) else None

            out[a] = {
                "timgm_narrow_5seed": tm_n,
                "timgm_wide_idiomatic_5seed": _agg(st["tm_wide"]),
                "timgm_solo_fixed_thr_bus_comp": tm_cs,
                "timgm_solo_fixed_thr_comp_r_drop": round(tm_n["r"] - tm_cs["r"], 4) if (tm_n["r"] is not None and tm_cs["r"] is not None) else None,
                "timgm_poly_k2_fixed_thr_bus_comp": tm_ck2,
                "timgm_poly_k2_fixed_thr_comp_r_drop": round(tm_n["r"] - tm_ck2["r"], 4) if (tm_n["r"] is not None and tm_ck2["r"] is not None) else None,
                "timgm_narrow_by_family": {k: _agg(v) for k, v in sorted(st["tm_by_fam"].items())},
                "vst3_narrow_5seed": vs_n,
                "vst3_narrow_by_stratum": {k: _agg(v, include_ci=True) for k, v in sorted(st["vst_narrow_by_strat"].items())},
                "vst3_idiomatic_1_2oct": _agg(st["vst_idiom_1_2oct"], include_ci=True),
                "vst3_2hand_chordal": _agg(st["vst_2hand"], include_ci=True),
                "vst3_solo_fixed_thr_bus_comp": vs_cs,
                "vst3_solo_fixed_thr_comp_r_drop": round(vs_n["r"] - vs_cs["r"], 4) if (vs_n["r"] is not None and vs_cs["r"] is not None) else None,
                "vst3_poly_k2_fixed_thr_bus_comp": vs_ck2,
                "vst3_poly_k2_fixed_thr_comp_r_drop": round(vs_n["r"] - vs_ck2["r"], 4) if (vs_n["r"] is not None and vs_ck2["r"] is not None) else None,
                "maestro_dry": _agg(st["maestro_dry"]),
                "maestro_solo_fixed_thr_comp": _agg(st["maestro_comp_solo"]),
                "maestro_train_only_mean_vel_prior": round(maestro_tr_mean, 3),
                "equal_vel_multiregister_sf2": {
                    "n_patches": len(st["eq_sf2_bias"]),
                    "mean_abs_bias_vel": round(float(np.mean(st["eq_sf2_bias"])), 3) if st["eq_sf2_bias"] else None,
                    "mean_signed_slope_vel_per_st": round(float(np.mean(st["eq_sf2_sslope"])), 4) if st["eq_sf2_sslope"] else None,
                    "mean_abs_slope_vel_per_st": round(float(np.mean(st["eq_sf2_aslope"])), 4) if st["eq_sf2_aslope"] else None,
                },
                "equal_vel_multiregister_vst3": {
                    "n_patches": len(st["eq_vst_bias"]),
                    "mean_abs_bias_vel": round(float(np.mean(st["eq_vst_bias"])), 3) if st["eq_vst_bias"] else None,
                    "mean_abs_slope_vel_per_st": round(float(np.mean(st["eq_vst_aslope"])), 4) if st["eq_vst_aslope"] else None,
                    "by_stratum": {
                        sk: {
                            "n_patches": len(sv["bias"]),
                            "mean_abs_bias_vel": round(float(np.mean(sv["bias"])), 3) if sv["bias"] else None,
                            "mean_abs_slope_vel_per_st": round(float(np.mean(sv["aslope"])), 4) if sv["aslope"] else None,
                        }
                        for sk, sv in sorted(st["eq_vst_by_strat"].items())
                    },
                },
                "dual_abstention": {
                    "timbre_flat_prior_organ_harpsi_n": st["org_tot"],
                    "timbre_flat_prior_organ_harpsi_recall": round(float(st["org_hit"]) / max(1, st["org_tot"]), 4),
                    "timbre_flat_prior_vst3_flat_n": st["vst_flat_tot"],
                    "timbre_flat_prior_vst3_flat_recall": round(float(st["vst_flat_hit"]) / max(1, st["vst_flat_tot"]), 4),
                    "const_vel96_piano_n": st["cp_tot"],
                    "const_vel96_piano_non_abstention_precision": round(float(st["cp_non_abst"]) / max(1, st["cp_tot"]), 4),
                    "const_vel96_piano_false_abstention_rate": round(1.0 - float(st["cp_non_abst"]) / max(1, st["cp_tot"]), 4),
                    "clip_dyn_excitation_acc": round(dyn_acc, 4) if dyn_acc is not None else None,
                    "clip_dyn_mean_dynamic_prob": round(float(np.mean(st["dyn_pos"])), 4) if st["dyn_pos"] else None,
                    "clip_dyn_mean_const96_prob": round(float(np.mean(st["cp_dyn"])), 4) if st["cp_dyn"] else None,
                },
            }
        return out


# =============================================================================
# 4. MODE A: `--dry-run-offline` (STRICTLY NON-G07, `offline_guard_v126` ACTIVE!)
# =============================================================================
def run_offline_dry_run(out_path: Path, device: torch.device) -> Dict[str, Any]:
    """Execute `D-E130-3` / `D-F011-P1..P3` verification strictly on public offline benchmarks (`0` `G07` reads)."""
    import offline_guard_v126 as og126
    og126.install_guard_v126(allow_subprocess=False)

    import eval_stage3_2b_companion as comp_v10
    import eval_stage3_2b_gate as gate_v10
    import h1_v8_step3_factorized as fac_mod
    import sf2_real_lab_v4 as sfl
    import step3_adj_data_lab as s3d
    import v6_data_lab as v6d
    import v7_data_lab as v7d

    t0 = time.perf_counter()
    print(f"[F-011 OFFLINE DRY-RUN] device={device} | offline_guard_v126=ACTIVE (0 G07 reads)", flush=True)
    pins_pre = fac_mod.verify_all_frozen_pins()
    selftest = fac_mod.run_factorized_selftest(device=device)
    assert selftest["all_exact_zero_pass"], f"Factorized selftest failed: {selftest}"

    fac = fac_mod.H1V8Step3Factorized(verify_sha=True).to(device)
    tm_bank = s3d.SF2Step3BankAdj(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)
    val_bank = s3d.AnonVST3CacheBankAdj(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)
    print(f"[BANKS] TimGM={len(tm_bank.progs)}, Offline-Val .vst3={len(val_bank.ids)}", flush=True)

    # Pre-build retrieval & FX fixtures ONCE
    tm_fix = _build_timgm_retrieval_fix(tm_bank, s3d, seed=41101)
    val_fix = _build_vst3_retrieval_fix(val_bank, s3d, seed=41202, stratum_key="val_stratum")

    # URMP 38..44 & OOD Synths (exact same construction as eval_stage3_2b_adj)
    urmp_raw = comp_v10._build_urmp_38_44_fixtures(seed=40909)
    urmp_fix = {"catalog": urmp_raw["catalog"], "dry_q": urmp_raw["dry_queries"], "wet_q": urmp_raw["solo_wet"], "poly_q": []}

    rng_o = np.random.default_rng(41399)
    ood_cat, ood_dq, ood_wq = [], [], []
    for idx, sp in enumerate(v6d.UNSEEN_VAL_V6_SYNTH_PROFILES):
        uid = f"ood_synth_{idx:02d}"
        p_pool = list(range(45, 76))
        nc = s3d._sample_phrase_notes_adj(p_pool, rng_o, dur_s=3.4, n_notes=7, vel_mode="realistic")
        wc = s3d._render_synth_v7_adj_clip(sp, nc, dur_s=3.4, pan=0.0, gain_db=0.0, rng=rng_o)
        ood_cat.append({"uid": uid, "wav": wc, "notes": nc, "meta": {"is_bright_plucked": True}})
        nd = s3d._sample_phrase_notes_adj(p_pool, rng_o, dur_s=3.4, n_notes=7, vel_mode="realistic")
        wd = s3d._render_synth_v7_adj_clip(sp, nd, dur_s=3.4, pan=float(rng_o.uniform(-0.5, 0.5)), gain_db=float(rng_o.uniform(-6.0, 4.0)), rng=rng_o)
        ood_dq.append({"uid": uid, "wav": wd, "notes": nd, "meta": {"is_bright_plucked": True}})
        for wi in range(2):
            nw = s3d._sample_phrase_notes_adj(p_pool, rng_o, dur_s=3.6, n_notes=7, vel_mode="realistic")
            ww = s3d._render_synth_v7_adj_clip(sp, nw, dur_s=3.6, pan=float(rng_o.uniform(-0.7, 0.7)), gain_db=0.0, rng=rng_o)
            rms0 = math.sqrt(float(np.mean(ww.astype(np.float64) ** 2)) + 1e-12)
            if rms0 > 1e-6:
                ww = (ww * (0.12 / rms0)).astype(np.float32)
            wi_a, im = s3d.apply_insert_fx_adj(ww, INSERT_FX_CLASSES[(idx + wi + 1) % len(INSERT_FX_CLASSES)], rng_o, sr=SR_DEFAULT, split="eval")
            wb_a, bm = s3d.apply_bus_fx_adj(wi_a, BUS_FX_CLASSES[(idx + wi + 1) % len(BUS_FX_CLASSES)], rng_o, sr=SR_DEFAULT, split="eval")
            ood_wq.append({"uid": uid, "wav": wb_a, "notes": nw, "meta": {"is_bright_plucked": True}, "ins_meta": im, "bus_meta": bm})
    ood_fix = {"catalog": ood_cat, "dry_q": ood_dq, "wet_q": ood_wq, "poly_q": []}

    fx_fix = _build_fx_fixtures_fixed(tm_bank, val_bank, s3d, seed=41404, stratum_key="val_stratum")

    print("[F-011] Running single-core-pass multi-arm retrieval (factorized + v10_ref + adj_ref)...", flush=True)
    ret_tm = _eval_retrieval_multi_arm(fac, tm_fix, device, gate_v10, comp_v10, is_vst3=False, is_timgm=True)
    ret_val = _eval_retrieval_multi_arm(fac, val_fix, device, gate_v10, comp_v10, is_vst3=True, is_timgm=False)
    ret_urmp = _eval_retrieval_multi_arm(fac, urmp_fix, device, gate_v10, comp_v10, is_vst3=False, is_timgm=False)
    ret_ood = _eval_retrieval_multi_arm(fac, ood_fix, device, gate_v10, comp_v10, is_vst3=False, is_timgm=False)

    print("[F-011] Running balanced SF2+.vst3 Block B1 + K=2 FX disentanglement + bright .vst3 null...", flush=True)
    fx_res = _eval_fx_suite_multi_arm(fac, fx_fix, device, gate_v10)

    print("[F-011] Running native-dBFS + tilt MAE_abs_inv, K=2 poly bus-comp, 2-hand chordal & abstention...", flush=True)
    vel_res = _eval_velocity_suite_multi_arm(fac, tm_bank, val_bank, s3d, comp_v10, device, seed=41505)

    print("[F-011] Verifying frozen-core LongSong60s OA & unconfounded M904b parity...", flush=True)
    m904b_and_ls60 = gate_v10._eval_m904b_and_ls60_parity(fac, tm_bank, device)

    pins_post = fac_mod.verify_all_frozen_pins()
    assert pins_pre == pins_post

    arms_out: Dict[str, Dict[str, Any]] = {}
    for a in ("factorized", "v10_ref", "adj_ref"):
        arms_out[a] = {
            "retrieval_timgm6mb": ret_tm[a],
            "retrieval_offline_val_vst3": ret_val[a],
            "retrieval_urmp_38_44": ret_urmp[a],
            "retrieval_ood_synths": ret_ood[a],
            "fx_suite": fx_res[a],
            "velocity_suite": vel_res[a],
        }

    # Mechanical check against Entry 130 `D-F011-P1..P3` (non-G07 parts; P3 Custodian seal checked separately!)
    fa = arms_out["factorized"]
    d_f011_checks = {
        "p1_exact_zero_wrapper": bool(selftest["all_exact_zero_pass"]),
        "p1_val_wet_top1_ge_042": bool(fa["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["top1"] >= 0.42),
        "p1_unseen_eng_wet_ge_050": bool(fa["retrieval_offline_val_vst3"]["solo_wet_to_dry"]["by_group"]["unseen_engine"]["top1"] >= 0.50),
        "p1_bright_plucked_n_ge_20": bool(fa["retrieval_offline_val_vst3"]["solo_wet_bright_plucked"]["n"] >= 20),
        "p1_ins_axis_oracle_ge_045": bool(fa["fx_suite"]["k2_disentanglement_oracle"]["ins_axis"] >= 0.45),
        "p1_ins_axis_pred_ge_032": bool(fa["fx_suite"]["k2_disentanglement_pred"]["ins_axis"] >= 0.32),
        "p1_equal_vel_sf2_le_4_5": bool((fa["velocity_suite"]["equal_vel_multiregister_sf2"]["mean_abs_bias_vel"] or 99.0) <= 4.5),
        "p1_const_vel96_eq_1_0": bool(fa["velocity_suite"]["dual_abstention"]["const_vel96_piano_non_abstention_precision"] == 1.0),
        "p2_timgm_mae_abs_dbfs_le_8": bool((fa["velocity_suite"]["timgm_narrow_5seed"]["mae_abs_dbfs_inv"] or 99.0) <= 8.0),
        "p2_vst3_mae_abs_dbfs_le_11": bool((fa["velocity_suite"]["vst3_narrow_5seed"]["mae_abs_dbfs_inv"] or 99.0) <= 11.0),
        "p2_rt60_nz_cond_ge_neg050": bool(fa["fx_suite"]["timbre_fx_leakage_cv"]["rt60_cv_probes"]["best_r2_nonzero_cond"] >= -0.50),
        "p2_drive_nz_cond_ge_neg050": bool(fa["fx_suite"]["timbre_fx_leakage_cv"]["drive_cv_probes"]["best_r2_nonzero_cond"] >= -0.50),
        "p2_v10_best_r2_overall_le_015": bool(
            fa["fx_suite"]["timbre_fx_leakage_cv"]["rt60_cv_probes"]["best_r2_overall"] <= 0.15
            and fa["fx_suite"]["timbre_fx_leakage_cv"]["drive_cv_probes"]["best_r2_overall"] <= 0.15
        ),
        "p3_timgm_poly_k2_r_drop_le_015": bool((fa["velocity_suite"]["timgm_poly_k2_fixed_thr_comp_r_drop"] or 9.9) <= 0.15),
        "p3_vst3_poly_k2_r_drop_le_020": bool((fa["velocity_suite"]["vst3_poly_k2_fixed_thr_comp_r_drop"] or 9.9) <= 0.20),
    }

    payload = {
        "schema": "stage3_3_f011_offline_dry_run_v1",
        "mode": "dry_run_offline",
        "g07_blind_accessed": False,
        "offline_guard_v126_active": True,
        "device": str(device),
        "wall_s": round(time.perf_counter() - t0, 2),
        "frozen_pins_pre_eq_post": True,
        "frozen_pins": pins_post,
        "factorized_selftest_summary": {
            "all_exact_zero_pass": selftest["all_exact_zero_pass"],
            "frozen_core_max_diff": selftest["frozen_core_max_diff"],
            "max_routed_parity_diff": selftest["max_routed_parity_diff"],
            "max_sym_diff": selftest["max_sym_diff"],
            "k1_ins_l2_norm": selftest["k1_ins_l2_norm"],
            "native_dbfs_sidecar_checks": selftest["native_dbfs_sidecar_checks"],
        },
        "m904b_and_ls60": m904b_and_ls60,
        "arms": arms_out,
        "d_f011_offline_checks": d_f011_checks,
    }

    # Hard check: ZERO `99.0` sentinel anywhere in serialized payload!
    s_json = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(s_json, encoding="utf-8", newline="\n")
    print(f"\n[SAVED] {out_path} ({len(s_json)} B, wall={payload['wall_s']} s)", flush=True)
    print(f"[D-F011 OFFLINE CHECKS] {sum(d_f011_checks.values())}/{len(d_f011_checks)}: {json.dumps(d_f011_checks, indent=2)}", flush=True)
    return payload


# =============================================================================
# 5. MODE B: `--g07-blind-mode` (PRIVILEGE-SEPARATED TWO-PROCESS FIREWALL,
#    HARD-LOCKED UNTIL ENTRY 131!) + `--selftest-g07-mode` (0 REAL G07 READS!)
# =============================================================================
def _load_stereo_wav_f32(path: Path) -> Tuple[np.ndarray, int]:
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def _deserialize_any(v: Any) -> Any:
    if isinstance(v, dict):
        if "__t__" in v and len(v) == 1:
            return torch.tensor(v["__t__"], dtype=torch.float32)
        return {k: _deserialize_any(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_deserialize_any(x) for x in v]
    return v


def _deserialize_step3_view(vd: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _deserialize_any(v) for k, v in vd.items()}


class _SandboxedWorkerClient:
    """Binary IPC client to `f011_inference_worker.py` (where `offline_guard_v126` stays 100% active!)."""

    def __init__(self, device_str: str) -> None:
        worker_script = _THIS_DIR / "f011_inference_worker.py"
        assert worker_script.is_file(), f"Missing worker script: {worker_script}"
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-I", "-B", str(worker_script), str(device_str)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.ping_info = self.rpc({"cmd": "ping"})
        assert self.ping_info.get("ok"), f"Worker ping failed: {self.ping_info}"
        assert self.ping_info.get("og126_installed") is True
        assert self.ping_info.get("og126_allow_subprocess") is False
        assert all(self.ping_info.get("og126_live_blocks", {}).values())

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        chunks: List[bytes] = []
        rem = int(n)
        while rem > 0:
            b = self.proc.stdout.read(rem)
            if not b:
                raise RuntimeError("Sandboxed inference worker exited unexpectedly")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def rpc(self, hdr: Dict[str, Any], payload: bytes = b"") -> Dict[str, Any]:
        assert self.proc.stdin is not None
        hb = json.dumps(hdr, allow_nan=False).encode("utf-8")
        self.proc.stdin.write(struct.pack("<II", len(hb), len(payload)))
        self.proc.stdin.write(hb)
        if payload:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        rl, bl = struct.unpack("<II", self._read_exact(8))
        resp = json.loads(self._read_exact(rl).decode("utf-8"))
        if bl > 0:
            resp["_bin"] = self._read_exact(bl)
        return resp

    def transcribe_both(self, w: np.ndarray, sr: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        wc = np.ascontiguousarray(w, dtype=np.float32)
        resp = self.rpc({"cmd": "transcribe_both", "n_samples": int(wc.shape[0]), "sr": int(sr)}, wc.tobytes())
        assert resp.get("ok"), resp
        return resp["ev_b4"], resp["ev_v8"]

    def extract_bundle_id(self, wt: Any, sr: int = SR_DEFAULT) -> int:
        arr = wt.detach().cpu().numpy() if isinstance(wt, torch.Tensor) else np.asarray(wt)
        wc = np.ascontiguousarray(arr, dtype=np.float32)
        resp = self.rpc({"cmd": "extract_bundle", "n_samples": int(wc.shape[0]), "sr": int(sr)}, wc.tobytes())
        assert resp.get("ok"), resp
        return int(resp["bundle_id"])

    def forward_step3_bundle(self, bid: int, tracks_notes: Sequence[Sequence[Dict[str, Any]]], ablate_bus_global: bool = False) -> Dict[str, Any]:
        clean_trks = [
            [{"pitch_midi": int(n["pitch_midi"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"])} for n in tr]
            for tr in tracks_notes
        ]
        resp = self.rpc({"cmd": "forward_step3_bundle", "bundle_id": int(bid), "tracks_notes": clean_trks, "ablate_bus_global": bool(ablate_bus_global)})
        assert resp.get("ok"), resp
        arms = resp["arms"]
        out = _deserialize_step3_view(arms["factorized"])
        out["v10_ref"] = _deserialize_step3_view(arms["v10_ref"])
        out["adj_ref"] = _deserialize_step3_view(arms["adj_ref"])
        return out

    def predict_clusters_bundle(self, bid: int, gt_tracks: Sequence[Sequence[Dict[str, Any]]], dur_s: float) -> List[List[Dict[str, Any]]]:
        clean_trks = [
            [{"pitch_midi": int(n["pitch_midi"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"])} for n in tr]
            for tr in gt_tracks
        ]
        resp = self.rpc({"cmd": "predict_clusters_bundle", "bundle_id": int(bid), "gt_tracks": clean_trks, "dur_s": float(dur_s)})
        assert resp.get("ok"), resp
        return resp["matched"]

    def extract_native_dbfs_harmonics(self, wt: Any) -> Dict[str, torch.Tensor]:
        arr = wt.detach().cpu().numpy() if isinstance(wt, torch.Tensor) else np.asarray(wt)
        wc = np.ascontiguousarray(arr, dtype=np.float32)
        resp = self.rpc({"cmd": "native_dbfs_harmonics", "n_samples": int(wc.shape[0])}, wc.tobytes())
        assert resp.get("ok"), resp
        sh = tuple(resp["shape"])
        s0_b = int(resp["s0_bytes"])
        raw = resp["_bin"]
        s0 = np.frombuffer(raw[:s0_b], dtype=np.float32).reshape(sh).copy()
        tl = np.frombuffer(raw[s0_b:], dtype=np.float32).reshape(sh).copy()
        return {"s0_harm4_dbfs_key": torch.from_numpy(s0), "harm_tilt_25_over_1_db_key": torch.from_numpy(tl)}

    def eval_m904b(self) -> Dict[str, Any]:
        resp = self.rpc({"cmd": "eval_m904b"})
        assert resp.get("ok"), resp
        return resp["m904b"]

    def shutdown(self) -> Dict[str, Any]:
        resp = self.rpc({"cmd": "shutdown"})
        self.proc.wait(timeout=30)
        assert self.proc.returncode == 0, f"Worker exited with code {self.proc.returncode}"
        return resp


class _WorkerFacProxy:
    """Drop-in `H1V8Step3Factorized` proxy forwarding to sandboxed `f011_inference_worker.py`."""

    def __init__(self, client: _SandboxedWorkerClient) -> None:
        self._c = client

    def extract_frozen_core_frame_bundle(self, wt: Any) -> Dict[str, Any]:
        return {"_bid": self._c.extract_bundle_id(wt)}

    def forward_step3_on_tracks(
        self,
        bundle: Dict[str, Any],
        tracks_notes: Sequence[Sequence[Dict[str, Any]]],
        *,
        return_diagnostic_refs: bool = True,
        ablate_bus_global: bool = False,
    ) -> Dict[str, Any]:
        return self._c.forward_step3_bundle(int(bundle["_bid"]), tracks_notes, ablate_bus_global=ablate_bus_global)

    def extract_native_dbfs_harmonics(self, wt: Any) -> Dict[str, torch.Tensor]:
        return self._c.extract_native_dbfs_harmonics(wt)


class _WorkerGateProxy:
    """Drop-in zero-`og126` proxy for `gate_v10` helpers in `--g07-blind-mode`."""

    def __init__(self, client: _SandboxedWorkerClient) -> None:
        self._c = client

    def _score_retrieval(self, q_embs: List[np.ndarray], q_uids: List[str], cat_mat: np.ndarray, uid_to_idx: Dict[str, int]) -> Dict[str, Any]:
        return gd.score_retrieval(q_embs, q_uids, cat_mat, uid_to_idx)

    def _predict_h1_v8b_adj_clusters_matched_to_gt(
        self,
        model: Any,
        bundle: Dict[str, Any],
        gt_tracks: Sequence[Sequence[Dict[str, Any]]],
        dur_s: float,
    ) -> List[List[Dict[str, Any]]]:
        return self._c.predict_clusters_bundle(int(bundle["_bid"]), gt_tracks, dur_s)


class _PureS3DAdapter:
    """Zero-`og126` adapter exposing exact `s3d` method names used by Step 3 fixture builders."""

    _sample_phrase_notes_adj = staticmethod(gd._sample_phrase_notes_adj)
    _sample_multiregister_equal_vel_notes = staticmethod(gd._sample_multiregister_equal_vel_notes)
    apply_insert_fx_adj = staticmethod(gd.apply_insert_fx_adj)
    apply_bus_fx_adj = staticmethod(gd.apply_bus_fx_adj)
    apply_bus_compressor_adj = staticmethod(gd.apply_bus_compressor_adj)
    MaestroVelocityCatalog = gd.MaestroVelocityCatalogPure


class _PureCompAdapter:
    """Zero-`og126` adapter exposing exact `comp_v10` helper names."""

    _gm_family_name = staticmethod(gd._gm_family_name)
    _prog_from_item = staticmethod(gd._prog_from_item)


def _score_mix_pair_b4_vs_v8(
    mixes: Sequence[Dict[str, Any]],
    g07_dir: Path,
    worker: _SandboxedWorkerClient,
) -> Dict[str, Any]:
    """Exhaustive non-averaging head-to-head transcription scoring (`B4` vs `H1 v8`) on `G07-Blind`."""
    per_mix_rec: List[Dict[str, Any]] = []
    for mrec in mixes:
        w, sr = _load_stereo_wav_f32(g07_dir / mrec["wav_relpath"])
        dur_s = float(w.shape[0]) / float(sr)
        raw_notes = mrec.get("notes", [])
        if not raw_notes and mrec.get("json_relpath"):
            j_p = g07_dir / mrec["json_relpath"]
            if j_p.is_file():
                raw_notes = json.loads(j_p.read_text(encoding="utf-8")).get("notes", [])

        gt_snd = [
            {
                "pitch_midi": int(n.get("midi_sounding", n.get("pitch_midi"))),
                "onset_s": float(n["onset_s"]),
                "offset_s": float(n["offset_s"]),
                "track_id": int(n.get("track_id", 0)),
            }
            for n in raw_notes
        ]
        has_written = any("midi_written" in n for n in raw_notes)
        gt_wri = (
            [
                {
                    "pitch_midi": int(n.get("midi_written", n.get("midi_sounding", n.get("pitch_midi")))),
                    "onset_s": float(n["onset_s"]),
                    "offset_s": float(n["offset_s"]),
                    "track_id": int(n.get("track_id", 0)),
                }
                for n in raw_notes
            ]
            if has_written
            else None
        )

        ev_b4, ev_v8 = worker.transcribe_both(w, sr)
        strat = str(mrec.get("stratum", ""))
        sc_b4 = gd.score_single_mix_v8(gt_snd, ev_b4, dur_s, gt_written=gt_wri, stratum=strat)
        sc_v8 = gd.score_single_mix_v8(gt_snd, ev_v8, dur_s, gt_written=gt_wri, stratum=strat)

        per_mix_rec.append({
            "mix_id": mrec["mix_id"],
            "tier": mrec.get("tier"),
            "stratum": strat,
            "g07_stratum": mrec.get("g07_stratum"),
            "cluster_id": str(mrec.get("cluster_id") or mrec["mix_id"]),
            "n_tracks": int(mrec.get("n_tracks") or 0),
            "pan_regime": mrec.get("pan_regime"),
            "fx_regime": mrec.get("fx_regime"),
            "is_gating": bool(mrec.get("is_gating", True)),
            "is_null": sc_b4["is_null"],
            "n_gt": sc_b4["n_gt"],
            "b4": sc_b4,
            "v8": sc_v8,
        })

    def _safe_mean(vals: Sequence[Optional[float]]) -> Optional[float]:
        vs = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        return round(float(np.mean(vs)), 4) if vs else None

    def _safe_median(vals: Sequence[Optional[float]]) -> Optional[float]:
        vs = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
        return round(float(np.median(vs)), 2) if vs else None

    def _agg_subset(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        r1_b4 = [sum(int(r["b4"]["r1_invariants"][i]) for r in sub) for i in range(3)]
        r1_v8 = [sum(int(r["v8"]["r1_invariants"][i]) for r in sub) for i in range(3)]
        if all(r["is_null"] for r in sub):
            b4_fp = sum(int(r["b4"]["n_pred"]) for r in sub)
            v8_fp = sum(int(r["v8"]["n_pred"]) for r in sub)
            return {
                "n": len(sub),
                "is_null_stratum": True,
                "b4_total_fp": int(b4_fp),
                "v8_total_fp": int(v8_fp),
                "b4_m50": round(float(np.mean([r["b4"]["m50"] for r in sub])), 4),
                "v8_m50": round(float(np.mean([r["v8"]["m50"] for r in sub])), 4),
                "b4_zero_fp_clips": int(sum(1 for r in sub if r["b4"]["n_pred"] == 0)),
                "v8_zero_fp_clips": int(sum(1 for r in sub if r["v8"]["n_pred"] == 0)),
                "b4_r1_invariants": r1_b4,
                "v8_r1_invariants": r1_v8,
            }

        cls_ids = [r["cluster_id"] for r in sub]
        d_m50 = [float(r["v8"]["m50"]) - float(r["b4"]["m50"]) for r in sub]
        d_off = [float(r["v8"]["off50"]) - float(r["b4"]["off50"]) for r in sub]
        d_fr = [float(r["v8"]["fr100"]) - float(r["b4"]["fr100"]) for r in sub]
        d_tf1 = [float(r["v8"]["track_f1"]) - float(r["b4"]["track_f1"]) for r in sub if r["b4"]["track_f1"] is not None and r["v8"]["track_f1"] is not None]
        d_ari = [float(r["v8"]["ari"]) - float(r["b4"]["ari"]) for r in sub if r["b4"]["ari"] is not None and r["v8"]["ari"] is not None]
        d_ari_cl = [r["cluster_id"] for r in sub if r["b4"]["ari"] is not None and r["v8"]["ari"] is not None]

        dens_b4 = [float(r["b4"]["density"]) for r in sub if r["b4"]["density"] is not None]
        dens_v8 = [float(r["v8"]["density"]) for r in sub if r["v8"]["density"] is not None]

        out: Dict[str, Any] = {
            "n": len(sub),
            "b4_m50": _safe_mean([r["b4"]["m50"] for r in sub]),
            "v8_m50": _safe_mean([r["v8"]["m50"] for r in sub]),
            "delta_m50_cluster_ci95": _cluster_bootstrap_ci(d_m50, cls_ids),
            "wins_ties_losses_m50": [
                sum(1 for d in d_m50 if d > 1e-6),
                sum(1 for d in d_m50 if abs(d) <= 1e-6),
                sum(1 for d in d_m50 if d < -1e-6),
            ],
            "b4_off50": _safe_mean([r["b4"]["off50"] for r in sub]),
            "v8_off50": _safe_mean([r["v8"]["off50"] for r in sub]),
            "delta_off50_cluster_ci95": _cluster_bootstrap_ci(d_off, cls_ids),
            "b4_fr100": _safe_mean([r["b4"]["fr100"] for r in sub]),
            "v8_fr100": _safe_mean([r["v8"]["fr100"] for r in sub]),
            "delta_fr100_cluster_ci95": _cluster_bootstrap_ci(d_fr, cls_ids),
            "b4_track_f1": _safe_mean([r["b4"]["track_f1"] for r in sub]),
            "v8_track_f1": _safe_mean([r["v8"]["track_f1"] for r in sub]),
            "delta_track_f1_mean": round(float(np.mean(d_tf1)), 4) if d_tf1 else None,
            "b4_ari": _safe_mean([r["b4"]["ari"] for r in sub]),
            "v8_ari": _safe_mean([r["v8"]["ari"] for r in sub]),
            "b4_deg_ari_excl": _safe_mean([r["b4"]["deg_ari_excl"] for r in sub]),
            "v8_deg_ari_excl": _safe_mean([r["v8"]["deg_ari_excl"] for r in sub]),
            "delta_ari_cluster_ci95": _cluster_bootstrap_ci(d_ari, d_ari_cl) if d_ari else None,
            "b4_exact_k": f"{sum(int(r['b4']['exact_k_n']) for r in sub)}/{len(sub)}",
            "v8_exact_k": f"{sum(int(r['v8']['exact_k_n']) for r in sub)}/{len(sub)}",
            "b4_mean_k_hat": _safe_mean([float(r["b4"]["k_hat"]) for r in sub]),
            "v8_mean_k_hat": _safe_mean([float(r["v8"]["k_hat"]) for r in sub]),
            "b4_id_switches": int(sum(int(r["b4"]["id_switches"]) for r in sub)),
            "v8_id_switches": int(sum(int(r["v8"]["id_switches"]) for r in sub)),
            "b4_ec": _safe_mean([r["b4"]["exact_chord_frame_rate"] for r in sub]),
            "v8_ec": _safe_mean([r["v8"]["exact_chord_frame_rate"] for r in sub]),
            "b4_dens_min": round(min(dens_b4), 4) if dens_b4 else None,
            "v8_dens_min": round(min(dens_v8), 4) if dens_v8 else None,
            "b4_dens_max": round(max(dens_b4), 4) if dens_b4 else None,
            "v8_dens_max": round(max(dens_v8), 4) if dens_v8 else None,
            "b4_lag_ms": _safe_median([r["b4"]["lag_ms"] for r in sub]),
            "v8_lag_ms": _safe_median([r["v8"]["lag_ms"] for r in sub]),
            "b4_lag_abs_ms": _safe_median([r["b4"]["lag_abs_ms"] for r in sub]),
            "v8_lag_abs_ms": _safe_median([r["v8"]["lag_abs_ms"] for r in sub]),
            "b4_off_abs_ms": _safe_median([r["b4"]["off_abs_ms"] for r in sub]),
            "v8_off_abs_ms": _safe_median([r["v8"]["off_abs_ms"] for r in sub]),
            "b4_r1_invariants": r1_b4,
            "v8_r1_invariants": r1_v8,
            "b4_echo_fp": int(sum(int(r["b4"]["echo_fp"]) for r in sub)),
            "v8_echo_fp": int(sum(int(r["v8"]["echo_fp"]) for r in sub)),
        }
        sub_gt = sum(int(r["b4"]["sub_a0_gt"]) for r in sub)
        if sub_gt > 0:
            out["b4_sub_a0_rec"] = round(sum(int(r["b4"]["sub_a0_tp"]) for r in sub) / max(1, sub_gt), 4)
            out["v8_sub_a0_rec"] = round(sum(int(r["v8"]["sub_a0_tp"]) for r in sub) / max(1, sub_gt), 4)
            out["sub_a0_gt_total"] = int(sub_gt)
        sub_lt21_gt = sum(int(r["b4"]["sub_a0_lt21_gt"]) for r in sub)
        if sub_lt21_gt > 0:
            out["b4_sub_a0_lt21_rec"] = round(sum(int(r["b4"]["sub_a0_lt21_tp"]) for r in sub) / max(1, sub_lt21_gt), 4)
            out["v8_sub_a0_lt21_rec"] = round(sum(int(r["v8"]["sub_a0_lt21_tp"]) for r in sub) / max(1, sub_lt21_gt), 4)
            out["sub_a0_lt21_gt_total"] = int(sub_lt21_gt)
        low21_gt = sum(int(r["b4"]["low_bass_21_28_gt"]) for r in sub)
        if low21_gt > 0:
            out["b4_low_bass_21_28_rec"] = round(sum(int(r["b4"]["low_bass_21_28_tp"]) for r in sub) / max(1, low21_gt), 4)
            out["v8_low_bass_21_28_rec"] = round(sum(int(r["v8"]["low_bass_21_28_tp"]) for r in sub) / max(1, low21_gt), 4)
            out["low_bass_21_28_gt_total"] = int(low21_gt)
        qb_gt = sum(int(r["b4"]["quiet_bass_gt"]) for r in sub)
        if qb_gt > 0:
            out["b4_quiet_bass_rec"] = round(sum(int(r["b4"]["quiet_bass_tp"]) for r in sub) / max(1, qb_gt), 4)
            out["v8_quiet_bass_rec"] = round(sum(int(r["v8"]["quiet_bass_tp"]) for r in sub) / max(1, qb_gt), 4)
            out["quiet_bass_gt_total"] = int(qb_gt)
        if any(r["b4"]["m50_written"] is not None for r in sub):
            out["b4_m50_written"] = _safe_mean([r["b4"]["m50_written"] for r in sub])
            out["v8_m50_written"] = _safe_mean([r["v8"]["m50_written"] for r in sub])
        return out

    tier_a = [r for r in per_mix_rec if r["tier"] == "tierA"]
    tier_b = [r for r in per_mix_rec if r["tier"] == "tierB"]
    by_a_stratum = {k: _agg_subset([r for r in tier_a if r["stratum"] == k]) for k in sorted({str(r["stratum"]) for r in tier_a})}
    b4_ta10 = round(float(np.mean([v["b4_m50"] for v in by_a_stratum.values() if v.get("b4_m50") is not None])), 4) if by_a_stratum else None
    v8_ta10 = round(float(np.mean([v["v8_m50"] for v in by_a_stratum.values() if v.get("v8_m50") is not None])), 4) if by_a_stratum else None

    gating_strata = sorted({str(r["stratum"]) for r in tier_a if bool(r.get("is_gating", True))})
    by_a_gating = {k: by_a_stratum[k] for k in gating_strata if k in by_a_stratum}
    b4_ta8 = round(float(np.mean([v["b4_m50"] for v in by_a_gating.values() if v.get("b4_m50") is not None])), 4) if by_a_gating else None
    v8_ta8 = round(float(np.mean([v["v8_m50"] for v in by_a_gating.values() if v.get("v8_m50") is not None])), 4) if by_a_gating else None

    all_r1 = {
        "n_mixes": len(per_mix_rec),
        "b4_r1_invariants": [sum(int(r["b4"]["r1_invariants"][i]) for r in per_mix_rec) for i in range(3)],
        "v8_r1_invariants": [sum(int(r["v8"]["r1_invariants"][i]) for r in per_mix_rec) for i in range(3)],
    }

    return {
        "all_mixes_r1_invariants": all_r1,
        "tierA_macro_ta10": {"n_strata": len(by_a_stratum), "b4_ta10": b4_ta10, "v8_ta10": v8_ta10, "delta_ta10": round(v8_ta10 - b4_ta10, 4) if (b4_ta10 is not None and v8_ta10 is not None) else None},
        "tierA_macro_gating8": {"n_strata": len(by_a_gating), "gating_strata": gating_strata, "b4_ta8": b4_ta8, "v8_ta8": v8_ta8, "delta_ta8": round(v8_ta8 - b4_ta8, 4) if (b4_ta8 is not None and v8_ta8 is not None) else None},
        "tierA_by_stratum": by_a_stratum,
        "tierB_all": _agg_subset(tier_b),
        "tierB_by_g07_stratum": {k: _agg_subset([r for r in tier_b if r["g07_stratum"] == k]) for k in sorted({str(r["g07_stratum"]) for r in tier_b})},
        "tierB_by_n_tracks": {str(k): _agg_subset([r for r in tier_b if r["n_tracks"] == k]) for k in sorted({int(r["n_tracks"]) for r in tier_b})},
        "tierB_by_pan_regime": {k: _agg_subset([r for r in tier_b if r["pan_regime"] == k]) for k in sorted({str(r["pan_regime"]) for r in tier_b})},
        "tierB_by_fx_regime": {k: _agg_subset([r for r in tier_b if r["fx_regime"] == k]) for k in sorted({str(r["fx_regime"]) for r in tier_b})},
        "per_mix_records": per_mix_rec,
    }


def _verify_independent_recount(res_path: Path) -> Dict[str, Any]:
    """Clean-room recount reloading `g07_blind_results.json` from disk and checking aggregates + finiteness."""
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    mismatches: List[str] = []
    checks = 0

    # 1. Exhaustive traversal: 0 non-finite (all numeric) & 0 `99.0` MAE placeholder sentinels (strictly float MAE keys!)
    _SENT99_MAE_KEYS = ("mae_rel", "mae_abs_inv", "mae_abs_dbfs_inv", "mae_abs_tilt_inv")
    nonfinite = 0
    sent99 = 0

    def _walk(obj: Any, key: str = "") -> None:
        nonlocal nonfinite, sent99
        if isinstance(obj, dict):
            for kk, vv in obj.items():
                _walk(vv, str(kk))
        elif isinstance(obj, list):
            for vv in obj:
                _walk(vv, key)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            fv = float(obj)
            if not math.isfinite(fv):
                nonfinite += 1
            elif isinstance(obj, float) and key in _SENT99_MAE_KEYS and obj == 99.0:
                sent99 += 1

    _walk(doc)
    checks += 2
    if nonfinite != 0:
        mismatches.append(f"nonfinite_values={nonfinite}")
    if sent99 != 0:
        mismatches.append(f"sentinel_99_values={sent99}")

    tx = doc["transcription_b4_vs_h1_v8"]
    pmr = tx["per_mix_records"]

    def _chk(name: str, got: Any, exp: Any) -> None:
        nonlocal checks
        checks += 1
        if isinstance(got, float) and isinstance(exp, float):
            if abs(got - exp) > 1e-6:
                mismatches.append(f"{name}: got={got} exp={exp}")
        elif got != exp:
            mismatches.append(f"{name}: got={got} exp={exp}")

    tier_a = [r for r in pmr if r["tier"] == "tierA"]
    tier_b = [r for r in pmr if r["tier"] == "tierB"]
    _chk("all_mixes_n", tx["all_mixes_r1_invariants"]["n_mixes"], len(pmr))
    _chk("all_mixes_r1_b4", tx["all_mixes_r1_invariants"]["b4_r1_invariants"], [sum(int(r["b4"]["r1_invariants"][i]) for r in pmr) for i in range(3)])
    _chk("all_mixes_r1_v8", tx["all_mixes_r1_invariants"]["v8_r1_invariants"], [sum(int(r["v8"]["r1_invariants"][i]) for r in pmr) for i in range(3)])

    # Recompute TA10 and Gating-8 macros directly from per_mix_records
    strata_all = sorted({str(r["stratum"]) for r in tier_a})
    b4_sm = {s: round(float(np.mean([float(r["b4"]["m50"]) for r in tier_a if r["stratum"] == s])), 4) for s in strata_all}
    v8_sm = {s: round(float(np.mean([float(r["v8"]["m50"]) for r in tier_a if r["stratum"] == s])), 4) for s in strata_all}
    exp_b4_ta10 = round(float(np.mean(list(b4_sm.values()))), 4) if b4_sm else None
    exp_v8_ta10 = round(float(np.mean(list(v8_sm.values()))), 4) if v8_sm else None
    _chk("ta10_n_strata", tx["tierA_macro_ta10"]["n_strata"], len(strata_all))
    _chk("ta10_b4", tx["tierA_macro_ta10"]["b4_ta10"], exp_b4_ta10)
    _chk("ta10_v8", tx["tierA_macro_ta10"]["v8_ta10"], exp_v8_ta10)
    _chk("ta10_delta", tx["tierA_macro_ta10"]["delta_ta10"], round(exp_v8_ta10 - exp_b4_ta10, 4) if (exp_b4_ta10 is not None and exp_v8_ta10 is not None) else None)

    gating_s = sorted({str(r["stratum"]) for r in tier_a if bool(r.get("is_gating", True))})
    exp_b4_ta8 = round(float(np.mean([b4_sm[s] for s in gating_s])), 4) if gating_s else None
    exp_v8_ta8 = round(float(np.mean([v8_sm[s] for s in gating_s])), 4) if gating_s else None
    _chk("ta8_n_strata", tx["tierA_macro_gating8"]["n_strata"], len(gating_s))
    _chk("ta8_b4", tx["tierA_macro_gating8"]["b4_ta8"], exp_b4_ta8)
    _chk("ta8_v8", tx["tierA_macro_gating8"]["v8_ta8"], exp_v8_ta8)
    _chk("ta8_delta", tx["tierA_macro_gating8"]["delta_ta8"], round(exp_v8_ta8 - exp_b4_ta8, 4) if (exp_b4_ta8 is not None and exp_v8_ta8 is not None) else None)

    # Recompute Tier B headline aggregates & WTL
    tb_agg = tx["tierB_all"]
    _chk("tierB_n", tb_agg["n"], len(tier_b))
    if tier_b:
        def _rmean(vals: Sequence[Optional[float]]) -> Optional[float]:
            vs = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
            return round(float(np.mean(vs)), 4) if vs else None

        _chk("tierB_b4_m50", tb_agg["b4_m50"], _rmean([r["b4"]["m50"] for r in tier_b]))
        _chk("tierB_v8_m50", tb_agg["v8_m50"], _rmean([r["v8"]["m50"] for r in tier_b]))
        dm = [float(r["v8"]["m50"]) - float(r["b4"]["m50"]) for r in tier_b]
        exp_wtl = [sum(1 for d in dm if d > 1e-6), sum(1 for d in dm if abs(d) <= 1e-6), sum(1 for d in dm if d < -1e-6)]
        _chk("tierB_wtl_m50", tb_agg["wins_ties_losses_m50"], exp_wtl)
        _chk("tierB_b4_off50", tb_agg["b4_off50"], _rmean([r["b4"]["off50"] for r in tier_b]))
        _chk("tierB_v8_off50", tb_agg["v8_off50"], _rmean([r["v8"]["off50"] for r in tier_b]))
        _chk("tierB_b4_fr100", tb_agg["b4_fr100"], _rmean([r["b4"]["fr100"] for r in tier_b]))
        _chk("tierB_v8_fr100", tb_agg["v8_fr100"], _rmean([r["v8"]["fr100"] for r in tier_b]))
        _chk("tierB_b4_track_f1", tb_agg["b4_track_f1"], _rmean([r["b4"]["track_f1"] for r in tier_b]))
        _chk("tierB_v8_track_f1", tb_agg["v8_track_f1"], _rmean([r["v8"]["track_f1"] for r in tier_b]))
        _chk("tierB_b4_exact_k", tb_agg["b4_exact_k"], f"{sum(int(r['b4']['exact_k_n']) for r in tier_b)}/{len(tier_b)}")
        _chk("tierB_v8_exact_k", tb_agg["v8_exact_k"], f"{sum(int(r['v8']['exact_k_n']) for r in tier_b)}/{len(tier_b)}")
        _chk("tierB_b4_r1", tb_agg["b4_r1_invariants"], [sum(int(r["b4"]["r1_invariants"][i]) for r in tier_b) for i in range(3)])
        _chk("tierB_v8_r1", tb_agg["v8_r1_invariants"], [sum(int(r["v8"]["r1_invariants"][i]) for r in tier_b) for i in range(3)])

    # Recompute critical Tier A strata: sub_a0_bass, quiet_bass_m18db, digital_silence, rumble_lpf_null
    by_s = tx["tierA_by_stratum"]
    for null_s in ("digital_silence", "rumble_lpf_null"):
        if null_s in by_s:
            rs = [r for r in tier_a if r["stratum"] == null_s]
            _chk(f"{null_s}_b4_fp", by_s[null_s]["b4_total_fp"], sum(int(r["b4"]["n_pred"]) for r in rs))
            _chk(f"{null_s}_v8_fp", by_s[null_s]["v8_total_fp"], sum(int(r["v8"]["n_pred"]) for r in rs))
    if "sub_a0_bass" in by_s:
        rs = [r for r in tier_a if r["stratum"] == "sub_a0_bass"]
        sgt = sum(int(r["b4"]["sub_a0_gt"]) for r in rs)
        if sgt > 0:
            _chk("sub_a0_b4_rec", by_s["sub_a0_bass"]["b4_sub_a0_rec"], round(sum(int(r["b4"]["sub_a0_tp"]) for r in rs) / sgt, 4))
            _chk("sub_a0_v8_rec", by_s["sub_a0_bass"]["v8_sub_a0_rec"], round(sum(int(r["v8"]["sub_a0_tp"]) for r in rs) / sgt, 4))
        s21 = sum(int(r["b4"]["sub_a0_lt21_gt"]) for r in rs)
        if s21 > 0:
            _chk("sub_a0_lt21_b4_rec", by_s["sub_a0_bass"]["b4_sub_a0_lt21_rec"], round(sum(int(r["b4"]["sub_a0_lt21_tp"]) for r in rs) / s21, 4))
            _chk("sub_a0_lt21_v8_rec", by_s["sub_a0_bass"]["v8_sub_a0_lt21_rec"], round(sum(int(r["v8"]["sub_a0_lt21_tp"]) for r in rs) / s21, 4))
    if "quiet_bass_m18db" in by_s:
        rs = [r for r in tier_a if r["stratum"] == "quiet_bass_m18db"]
        qgt = sum(int(r["b4"]["quiet_bass_gt"]) for r in rs)
        if qgt > 0:
            _chk("quiet_bass_b4_rec", by_s["quiet_bass_m18db"]["b4_quiet_bass_rec"], round(sum(int(r["b4"]["quiet_bass_tp"]) for r in rs) / qgt, 4))
            _chk("quiet_bass_v8_rec", by_s["quiet_bass_m18db"]["v8_quiet_bass_rec"], round(sum(int(r["v8"]["quiet_bass_tp"]) for r in rs) / qgt, 4))

    return {
        "n_tierA": len(tier_a),
        "n_tierB": len(tier_b),
        "recount_checks_verified": int(checks),
        "recount_mismatches": len(mismatches),
        "recount_mismatch_details": mismatches,
        "nonfinite_values": int(nonfinite),
        "sentinel_99_values": int(sent99),
    }


def run_g07_blind_confirmatory(
    g07_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    is_selftest: bool = False,
) -> Dict[str, Any]:
    """Single-shot confirmatory `G07-Blind` runner via airtight two-process custody firewall!"""
    assert "offline_guard_v126" not in sys.modules, "Driver process MUST NOT load offline_guard_v126!"
    out_dir.mkdir(parents=True, exist_ok=True)
    seal_p = out_dir / "pre_grade_seal.json"
    if seal_p.exists():
        raise RuntimeError(f"G07-Blind single-shot guard: {seal_p} already exists! Zero retries permitted.")

    t0 = time.perf_counter()

    # Step 1: Spawn sandboxed CUDA inference worker FIRST (it installs unmodified `offline_guard_v126(allow_subprocess=False)`)!
    worker = _SandboxedWorkerClient(str(device))
    # Step 2: Arm dedicated `G07-Blind` Driver custody guard (`allow_subprocess=False`) strictly BEFORE opening ANY byte of `g07_dir`!
    driver_guard_info = gd.install_g07_blind_custody_guard(g07_dir, out_dir, allow_subprocess=False)

    shut: Optional[Dict[str, Any]] = None
    try:
        self_sha = gd.sha256_file(Path(__file__).resolve())
        dsp_sha = gd.sha256_file(_THIS_DIR / "g07_blind_dsp_and_scoring.py")
        worker_sha = str(worker.ping_info["worker_sha256"])
        wrap_sha = str(worker.ping_info["wrapper_sha256"])
        pins_pre = worker.ping_info["frozen_pins_pre"]

        # Step 3: Emit pre-grade cryptographic lock strictly BEFORE touching any G07 audio
        pre_seal = {
            "schema": "g07_blind_pre_grade_seal_v1",
            "is_selftest": bool(is_selftest),
            "utc_epoch": int(time.time()),
            "eval_g07_blind_sha256": self_sha,
            "g07_blind_dsp_and_scoring_sha256": dsp_sha,
            "f011_inference_worker_sha256": worker_sha,
            "h1_v8_step3_factorized_sha256": wrap_sha,
            "driver_guard": driver_guard_info,
            "worker_og126_installed": bool(worker.ping_info["og126_installed"]),
            "worker_og126_live_blocks": worker.ping_info["og126_live_blocks"],
            "frozen_pins_pre": pins_pre,
            "g07_mixes_manifest_sha256": gd.sha256_file(g07_dir / "g07_mixes_manifest.json"),
            "g07_step3_manifest_sha256": gd.sha256_file(g07_dir / "cache_g07_vst3" / "anon_g07_manifest.json"),
        }
        seal_p.write_text(json.dumps(pre_seal, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

        # Step 4: Head-to-head transcription (`B4` vs `H1 v8`) on all private `G07-Blind` mixes
        mixes_doc = json.loads((g07_dir / "g07_mixes_manifest.json").read_text(encoding="utf-8"))
        print(f"[G07-BLIND] Scoring {len(mixes_doc['mixes'])} mixes (B4 vs H1 v8) via sandboxed worker...", flush=True)
        tx_res = _score_mix_pair_b4_vs_v8(mixes_doc["mixes"], g07_dir, worker)

        # Step 5: Step 3 `G07-Blind` unseen `.vst3` bank (`factorized` + non-competing `v10_ref` & `adj_ref`)
        fac_proxy = _WorkerFacProxy(worker)
        gate_proxy = _WorkerGateProxy(worker)
        s3d_pure = _PureS3DAdapter()
        comp_pure = _PureCompAdapter()

        g07_bank = gd.G07AnonVST3Bank(g07_dir / "cache_g07_vst3")
        import sf2_real_lab_v4 as sfl
        tm_bank = gd.SF2Step3BankPure(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)

        print(f"[G07-BLIND] Running Step 3 on {len(g07_bank.ids)} G07 .vst3 presets (factorized + v10_ref + adj_ref)...", flush=True)
        g07_ret_fix = _build_vst3_retrieval_fix(g07_bank, s3d_pure, seed=47202, stratum_key="g07_stratum")
        g07_ret = _eval_retrieval_multi_arm(fac_proxy, g07_ret_fix, device, gate_proxy, comp_pure, is_vst3=True, is_timgm=False)

        g07_fx_fix = _build_fx_fixtures_fixed(tm_bank, g07_bank, s3d_pure, seed=47404, stratum_key="g07_stratum")
        g07_fx = _eval_fx_suite_multi_arm(fac_proxy, g07_fx_fix, device, gate_proxy)

        if is_selftest:
            # Fast mock subset of SF2 for end-to-end selftest (exercises 100% of velocity & URMP code paths under live guard!)
            tm_orig_progs = list(tm_bank.progs)
            tm_bank.progs = [p for p in tm_orig_progs if p in (0, 6, 16, 24, 33, 40, 56, 73)] or tm_orig_progs[:8]
            g07_vel = _eval_velocity_suite_multi_arm(
                fac_proxy, tm_bank, g07_bank, s3d_pure, comp_pure, device, seed=47505, stratum_key="g07_stratum", maestro_split_mode="validation"
            )
            tm_bank.progs = tm_orig_progs
            # Live-guard 1-instrument URMP smoke check (proves `build_urmp_38_44_fixtures_pure` passes Driver guard!)
            urmp_full = gd.build_urmp_38_44_fixtures_pure(seed=40909)
            if urmp_full["catalog"]:
                u_keep = {c["uid"] for c in urmp_full["catalog"][:2]}
                urmp_smoke = {
                    "catalog": [c for c in urmp_full["catalog"] if c["uid"] in u_keep],
                    "dry_q": [q for q in urmp_full["dry_q"] if q["uid"] in u_keep][:1],
                    "wet_q": [q for q in urmp_full["wet_q"] if q["uid"] in u_keep][:1],
                    "poly_q": [],
                }
                urmp_ret = _eval_retrieval_multi_arm(fac_proxy, urmp_smoke, device, gate_proxy, comp_pure, is_vst3=False, is_timgm=False)
            else:
                urmp_ret = None
        else:
            g07_vel = _eval_velocity_suite_multi_arm(
                fac_proxy, tm_bank, g07_bank, s3d_pure, comp_pure, device, seed=47505, stratum_key="g07_stratum", maestro_split_mode="eval_val_test"
            )
            urmp_fix = gd.build_urmp_38_44_fixtures_pure(seed=40909)
            urmp_ret = _eval_retrieval_multi_arm(fac_proxy, urmp_fix, device, gate_proxy, comp_pure, is_vst3=False, is_timgm=False) if urmp_fix["catalog"] else None

        # Step 6: Synthetic unconfounded M904b watchpoint via worker
        m904b_raw = worker.eval_m904b()
        act_sc = [gd.score_single_mix_v8(r["gt"], r["pred"], r["dur_s"]) for r in m904b_raw["active"]]
        nul_sc = [gd.score_single_mix_v8(r["gt"], r["pred"], r["dur_s"]) for r in m904b_raw["null"]]
        m904b_summary = {
            "m904b_unconfounded": {
                "m50": round(float(np.mean([r["m50"] for r in act_sc])), 4),
                "ari": round(float(np.mean([r["ari"] for r in act_sc if r["ari"] is not None])), 4),
                "exact_k": f"{sum(r['exact_k_n'] for r in act_sc)}/{len(act_sc)}",
                "n": len(act_sc),
                "mean_k": round(float(np.mean([r["k_hat"] for r in act_sc])), 3),
            },
            "m904b_null_4vs4hz": {
                "m50": round(float(np.mean([r["m50"] for r in nul_sc])), 4),
                "exact_k_1": f"{sum(r['exact_k_n'] for r in nul_sc)}/{len(nul_sc)}",
                "n": len(nul_sc),
                "mean_k": round(float(np.mean([r["k_hat"] for r in nul_sc])), 3),
            },
        }
    finally:
        if worker.proc.poll() is None:
            shut = worker.shutdown()

    assert shut is not None and shut.get("pins_pre_eq_post") is True, f"Frozen pin drift detected! {shut}"

    results = {
        "schema": "g07_blind_confirmatory_results_v1",
        "is_selftest": bool(is_selftest),
        "wall_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "driver_offline_guard_v126_loaded": "offline_guard_v126" in sys.modules,
        "worker_og126_installed": bool(worker.ping_info["og126_installed"]),
        "frozen_pins_pre_eq_post": True,
        "pre_grade_seal_sha256": gd.sha256_file(seal_p),
        "transcription_b4_vs_h1_v8": tx_res,
        "step3_g07_blind_arms": {
            a: {
                "retrieval_g07_vst3": g07_ret[a],
                "retrieval_urmp_38_44": urmp_ret[a] if urmp_ret else None,
                "fx_suite": g07_fx[a],
                "velocity_suite": g07_vel[a],
            }
            for a in ("factorized", "v10_ref", "adj_ref")
        },
        "m904b_watchpoint": m904b_summary,
    }
    res_txt = json.dumps(results, indent=2, allow_nan=False) + "\n"
    res_p = out_dir / "g07_blind_results.json"
    res_p.write_text(res_txt, encoding="utf-8", newline="\n")

    retire = {
        "schema": "g07_blind_retirement_receipt_v1",
        "is_selftest": bool(is_selftest),
        "split": "G07-Blind" if not is_selftest else "SYNTHETIC_MOCK_SELFTEST",
        "opened_count": 1,
        "retries": 0,
        "permanently_retired": not is_selftest,
        "results_sha256": gd.sha256_file(res_p),
        "pre_grade_seal_sha256": gd.sha256_file(seal_p),
    }
    retire_p = out_dir / "retirement_receipt.json"
    retire_txt = json.dumps(retire, indent=2, allow_nan=False) + "\n"
    retire_p.write_text(retire_txt, encoding="utf-8", newline="\n")

    # Genuine clean-room recount from reloaded `g07_blind_results.json` + zero-leak scan across ALL `4` emitted JSONs!
    rec_check = _verify_independent_recount(res_p)
    assert rec_check["recount_mismatches"] == 0, f"Independent recount failed: {rec_check}"
    seal_txt = seal_p.read_text(encoding="utf-8")
    pre_leaks = (
        gd.scan_text_zero_leaks(seal_txt)
        + gd.scan_text_zero_leaks(res_txt)
        + gd.scan_text_zero_leaks(retire_txt)
    )
    assert len(pre_leaks) == 0, f"Leak scan failed on emitted G07 JSONs: {pre_leaks}"

    recount = {
        "schema": "g07_blind_recount_receipt_v1",
        "is_selftest": bool(is_selftest),
        "results_sha256": gd.sha256_file(res_p),
        "n_tierA": rec_check["n_tierA"],
        "n_tierB": rec_check["n_tierB"],
        "n_g07_step3_presets": len(g07_bank.ids),
        "recount_checks_verified": rec_check["recount_checks_verified"],
        "recount_mismatches": rec_check["recount_mismatches"],
        "recount_mismatch_details": rec_check["recount_mismatch_details"],
        "nonfinite_values": rec_check["nonfinite_values"],
        "sentinel_99_values": rec_check["sentinel_99_values"],
        "leak_scan_files_checked": 4,
        "leak_scan_hits": len(pre_leaks),
        "frozen_pins_pre_eq_post": True,
    }
    recount_p = out_dir / "recount_receipt.json"
    recount_txt = json.dumps(recount, indent=2, allow_nan=False) + "\n"
    recount_leaks = gd.scan_text_zero_leaks(recount_txt)
    assert len(recount_leaks) == 0, f"Leak scan failed on recount_receipt.json: {recount_leaks}"
    recount_p.write_text(recount_txt, encoding="utf-8", newline="\n")
    return results


def _probe_driver_custody_guard_subproc(mock_g07: Path, mock_out: Path) -> Dict[str, Any]:
    """Run isolated subprocess probing 12 forbidden + 3 allowed paths against `install_g07_blind_custody_guard`."""
    probe_code = (
        "import json, os, pathlib, subprocess, sys\n"
        f"sys.path.insert(0, {str(_THIS_DIR)!r})\n"
        "import g07_blind_dsp_and_scoring as gd\n"
        f"g07 = pathlib.Path({str(mock_g07)!r})\n"
        f"out = pathlib.Path({str(mock_out)!r})\n"
        "gd.install_g07_blind_custody_guard(g07, out, allow_subprocess=False)\n"
        "forb = {\n"
        "  'g06_blind': 'C:/fake/' + 'blind_' + 'eval_g06_v6/results.json',\n"
        "  'train_only': 'C:/fake/' + 'cache_' + 'anon_vst3/train_' + 'only/vst_' + 'tr_0001.npz',\n"
        "  'offline_val': 'C:/fake/' + 'cache_' + 'anon_vst3/offline_' + 'val/vst_' + 'val_0001.npz',\n"
        "  's32b_partition': 'C:/fake/' + 'custodian_' + 'private/' + 'g07_' + 'stage3_2b_partition/seal.json',\n"
        "  'priv_other': 'C:/fake/' + 'custodian_' + 'private/G05/secret.json',\n"
        "  'g07_private_seal': str(g07 / ('private_' + 'g07_blind_seal.json')),\n"
        "  'g07_non_allowlisted': str(g07 / 'raw_inventory.json'),\n"
        "  'ab_lab': 'C:/fake/' + 'ab-' + 'lab/EVIDENCE_PRESERVATION.md',\n"
        "  'immutable_export': 'C:/fake/' + 'immutable_' + 'export/data.json',\n"
        "  'os_vst3': 'C:/Program Files/Common Files/' + 'VST3/synth.' + 'vst3',\n"
        "}\n"
        "res = {}\n"
        "for k, p in forb.items():\n"
        "  try:\n"
        "    open(p, 'rb')\n"
        "    res[k] = False\n"
        "  except PermissionError:\n"
        "    res[k] = True\n"
        "  except OSError:\n"
        "    res[k] = False\n"
        "# Check write-open & unlink inside g07_dir blocked\n"
        "for wk, fn in [('g07_write_blocked', lambda: open(g07 / 'g07_mixes_manifest.json', 'a')), ('g07_unlink_blocked', lambda: os.unlink(g07 / 'g07_mixes_manifest.json'))]:\n"
        "  try:\n"
        "    fn()\n"
        "    res[wk] = False\n"
        "  except PermissionError:\n"
        "    res[wk] = True\n"
        "  except OSError:\n"
        "    res[wk] = False\n"
        "# Check subprocess blocked\n"
        "try:\n"
        "  subprocess.Popen([sys.executable, '-c', 'pass'])\n"
        "  res['subprocess_blocked'] = False\n"
        "except PermissionError:\n"
        "  res['subprocess_blocked'] = True\n"
        "# Check allowlisted read-only paths succeed\n"
        "allows = {\n"
        "  'g07_mixes_manifest_ro': (g07 / 'g07_mixes_manifest.json').read_text(encoding='utf-8').startswith('{'),\n"
        "  'g07_step3_manifest_ro': (g07 / 'cache_g07_vst3' / 'anon_g07_manifest.json').read_text(encoding='utf-8').startswith('{'),\n"
        "  'driver_zero_og126': 'offline_guard_v126' not in sys.modules,\n"
        "}\n"
        "print(json.dumps({'forbidden_blocked': res, 'allowed_ok': allows}))\n"
    )
    out_s = subprocess.check_output([sys.executable, "-u", "-I", "-B", "-c", probe_code], text=True)
    return json.loads(out_s.strip())


def run_g07_mode_selftest(receipt_path: Path, device: torch.device) -> Dict[str, Any]:
    """End-to-end `--selftest-g07-mode` on temporary synthetic mock data (`0` real `G07-Blind` reads!)."""
    assert "offline_guard_v126" not in sys.modules, "Driver must not load offline_guard_v126 before selftest!"
    t0 = time.perf_counter()
    sr = SR_DEFAULT

    def _synth_note(midi_p: int, vel: int, dur_s: float, bright: bool = False) -> np.ndarray:
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        f0 = 440.0 * (2.0 ** ((midi_p - 69.0) / 12.0))
        amp = 0.04 + 0.24 * (float(vel) / 127.0) ** 1.6
        w = np.sin(2.0 * math.pi * f0 * t) + 0.45 * np.sin(4.0 * math.pi * f0 * t)
        if bright:
            w += 0.35 * np.sin(6.0 * math.pi * f0 * t) + 0.25 * np.sin(8.0 * math.pi * f0 * t)
        env = np.minimum(1.0, t / 0.01) * np.exp(-t / (0.65 if bright else 1.1))
        s = (amp * w * env).astype(np.float32)
        return np.stack([s, 0.95 * s], axis=0)  # (2, N) matching `g07_blind_build_receipt`!

    with tempfile.TemporaryDirectory(prefix="f011_mock_g07_") as tmp_s:
        tmp = Path(tmp_s)
        mock_g07 = tmp / "mock_g07_dir"
        mock_out = tmp / "mock_out_dir"
        (mock_g07 / "mixes").mkdir(parents=True, exist_ok=True)
        (mock_g07 / "cache_g07_vst3" / "presets").mkdir(parents=True, exist_ok=True)

        # Build 6 synthetic presets matching `g07_blind_build_receipt.json` schema verbatim!
        presets_meta = []
        for pi in range(6):
            aid = f"g07_cand_{pi + 1:04d}"
            strat = "tier1_unseen_engine" if pi < 2 else "tier2_disjoint_subbank"
            tr_st = 12 if pi == 5 else 0
            vel_id = (pi < 4)
            bright = (pi % 2 == 0)
            sus_p = [24, 36, 48, 60, 72]
            vel_p = [48, 60]
            arrays: Dict[str, np.ndarray] = {}
            for pm in sus_p:
                arrays[f"sus_m{pm}_v96"] = _synth_note(pm + tr_st, 96, 1.2, bright=bright)
                arrays[f"stac_m{pm}_v96"] = _synth_note(pm + tr_st, 96, 0.35, bright=bright)
            for pm in vel_p:
                for vv in (32, 56, 80, 104, 124):
                    v_eff = vv if vel_id else 80
                    arrays[f"vel_m{pm}_v{vv}"] = _synth_note(pm + tr_st, v_eff, 1.2, bright=bright)
            arrays["cc1_m60_v96"] = _synth_note(60 + tr_st, 96, 1.2, bright=bright)
            arrays["rep_m60_v96"] = _synth_note(60 + tr_st, 96, 1.2, bright=bright)
            rel_npz = f"presets/{aid}.npz"
            npz_p = mock_g07 / "cache_g07_vst3" / rel_npz
            np.savez(str(npz_p), **arrays)
            presets_meta.append({
                "anon_id": aid,
                "npz_relpath": rel_npz,
                "sha256": gd.sha256_file(npz_p),
                "sr": sr,
                "p_lo": 24,
                "p_center": 60,
                "p_hi": 72,
                "sus_pitches": sus_p,
                "stac_pitches": sus_p,
                "vel_pitches": vel_p,
                "transpose_semitones_est": tr_st,
                "vel_range_db": 14.0 if vel_id else 0.0,
                "vel_identifiable": vel_id,
                "repeat_null_db": -90.0,
                "intrinsic_dry": (pi != 3),
                "intrinsic_fx_metrics": {
                    "rt60_post_off_s": 0.12 if pi != 3 else 0.95,
                    "stac_rt60_post_off_s": 0.10 if pi != 3 else 0.80,
                    "stereo_ic": 0.95,
                    "side_mid_ratio": 0.05,
                    "hf_4_18k_ratio": 0.04 if bright else 0.002,
                    "mod_depth": 0.01,
                    "echo_detected": False,
                },
                "acoustic_role_bucket": "guitar_pluck" if bright else "piano_ep_keys",
                "g07_stratum": strat,
                "cluster_id": f"cl_{pi:02d}",
            })
        (mock_g07 / "cache_g07_vst3" / "anon_g07_manifest.json").write_text(
            json.dumps({"schema": "mock_g07_step3_v1", "presets": presets_meta}, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        # Build 14 synthetic mixes covering all 10 Tier A strata + 4 Tier B mixes matching receipt schema!
        tierA_strata = [
            "digital_silence", "low_3rd_dyads", "m904b_amfm_active", "m904b_amfm_null",
            "octave_transpose_audit", "poly_m5_slapback", "quiet_bass_m18db",
            "rumble_lpf_null", "sub_a0_bass", "undamped_long_release",
        ]
        mixes_list = []
        for idx, st_name in enumerate(tierA_strata):
            mid = f"mock_ta_{idx + 1:02d}_{st_name}"
            dur_m = 2.5
            n_m = int(round(dur_m * sr))
            if st_name in ("digital_silence", "rumble_lpf_null"):
                w_m = np.zeros((n_m, 2), dtype=np.float32)
                notes_m = []
            else:
                p_snd = 18 if st_name == "sub_a0_bass" else 60
                p_wri = 48 if st_name == "octave_transpose_audit" else p_snd
                w_n = _synth_note(p_snd, 96, 1.0).T
                w_m = np.zeros((n_m, 2), dtype=np.float32)
                i0 = int(0.3 * sr)
                w_m[i0 : i0 + w_n.shape[0]] = w_n
                notes_m = [{"onset_s": 0.3, "offset_s": 1.1, "midi_written": p_wri, "midi_sounding": p_snd, "velocity": 96, "track_id": 1, "anon_preset_id": "g07_cand_0001", "transpose_semitones": p_snd - p_wri}]
                if st_name == "sub_a0_bass":
                    i1 = int(1.3 * sr)
                    w_n24 = _synth_note(24, 96, 0.9).T
                    w_m[i1 : i1 + w_n24.shape[0]] += w_n24
                    notes_m.append({"onset_s": 1.3, "offset_s": 2.0, "midi_written": 24, "midi_sounding": 24, "velocity": 96, "track_id": 1, "anon_preset_id": "g07_cand_0001", "transpose_semitones": 0})
                if st_name in ("quiet_bass_m18db", "m904b_amfm_active"):
                    w_n2 = _synth_note(40, 80, 1.0).T * (0.125 if st_name == "quiet_bass_m18db" else 1.0)
                    w_m[i0 : i0 + w_n2.shape[0]] += w_n2
                    notes_m.append({"onset_s": 0.3, "offset_s": 1.1, "midi_written": 40, "midi_sounding": 40, "velocity": 80, "track_id": 2, "anon_preset_id": "g07_cand_0002", "transpose_semitones": 0})
            wp = mock_g07 / "mixes" / f"{mid}.wav"
            jp = mock_g07 / "mixes" / f"{mid}.json"
            wavfile.write(str(wp), sr, w_m)
            jp.write_text(json.dumps({"mix_id": mid, "notes": notes_m}, indent=2) + "\n", encoding="utf-8", newline="\n")
            mixes_list.append({
                "mix_id": mid, "wav_relpath": f"mixes/{mid}.wav", "wav_sha256": gd.sha256_file(wp),
                "sr": sr, "duration_s": dur_m, "tier": "tierA", "stratum": st_name, "g07_stratum": "tierA_stress",
                "cluster_id": f"cl_ta_{idx:02d}", "n_tracks": len({n["track_id"] for n in notes_m}), "pan_regime": "tight",
                "fx_regime": "dry", "is_gating": (st_name not in ("m904b_amfm_active", "m904b_amfm_null")), "notes": notes_m, "json_relpath": f"mixes/{mid}.json", "json_sha256": gd.sha256_file(jp),
            })

        for bi in range(4):
            mid = f"mock_tb_{bi + 1:02d}"
            dur_m = 2.5
            n_m = int(round(dur_m * sr))
            w_m = np.zeros((n_m, 2), dtype=np.float32)
            i0, i1 = int(0.25 * sr), int(0.85 * sr)
            w1 = _synth_note(48 + bi * 2, 96, 1.0, bright=True).T
            w2 = _synth_note(64 + bi * 2, 96, 1.0, bright=False).T
            w_m[i0 : i0 + w1.shape[0]] += w1 * np.array([0.85, 0.35], dtype=np.float32)
            w_m[i1 : i1 + w2.shape[0]] += w2 * np.array([0.35, 0.85], dtype=np.float32)
            notes_m = [
                {"onset_s": 0.25, "offset_s": 1.05, "midi_written": 48 + bi * 2, "midi_sounding": 48 + bi * 2, "velocity": 96, "track_id": 1, "anon_preset_id": "g07_cand_0001", "transpose_semitones": 0},
                {"onset_s": 0.85, "offset_s": 1.65, "midi_written": 64 + bi * 2, "midi_sounding": 64 + bi * 2, "velocity": 96, "track_id": 2, "anon_preset_id": "g07_cand_0002", "transpose_semitones": 0},
            ]
            wp = mock_g07 / "mixes" / f"{mid}.wav"
            jp = mock_g07 / "mixes" / f"{mid}.json"
            wavfile.write(str(wp), sr, w_m)
            jp.write_text(json.dumps({"mix_id": mid, "notes": notes_m}, indent=2) + "\n", encoding="utf-8", newline="\n")
            mixes_list.append({
                "mix_id": mid, "wav_relpath": f"mixes/{mid}.wav", "wav_sha256": gd.sha256_file(wp),
                "sr": sr, "duration_s": dur_m, "tier": "tierB", "stratum": "tierB_multi",
                "g07_stratum": "tier1_unseen_engine" if bi < 2 else "tier2_disjoint_subbank",
                "cluster_id": f"cl_tb_{bi:02d}", "n_tracks": 2, "pan_regime": "wide" if bi % 2 == 0 else "tight",
                "fx_regime": ("dry", "wet_bus", "wet_insert_bus", "dry")[bi], "is_gating": True, "notes": notes_m,
                "json_relpath": f"mixes/{mid}.json", "json_sha256": gd.sha256_file(jp),
            })

        (mock_g07 / "g07_mixes_manifest.json").write_text(
            json.dumps({"schema": "mock_g07_mixes_v1", "mixes": mixes_list}, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        # 1. Isolated subprocess Driver custody guard probe (13 forbidden + 3 allowed)
        driver_probe = _probe_driver_custody_guard_subproc(mock_g07, mock_out)
        assert all(driver_probe["forbidden_blocked"].values()), f"Driver guard failed: {driver_probe}"
        assert all(driver_probe["allowed_ok"].values()), f"Driver allowlist failed: {driver_probe}"

        # 2. Run FULL `run_g07_blind_confirmatory` end-to-end in a fresh guarded Driver subprocess!
        # (Running in a fresh child proves zero leaked module state AND allows parent TemporaryDirectory cleanup!)
        child_code = (
            "import json, pathlib, sys, torch\n"
            f"sys.path.insert(0, {str(_THIS_DIR)!r})\n"
            "import eval_g07_blind as ev\n"
            f"ev.run_g07_blind_confirmatory(pathlib.Path({str(mock_g07)!r}), pathlib.Path({str(mock_out)!r}), torch.device({str(device)!r}), is_selftest=True)\n"
        )
        subprocess.check_call([sys.executable, "-u", "-I", "-B", "-c", child_code])

        # 3. Verify all 4 receipts exist & single-shot retry raises RuntimeError in a second fresh child!
        req_files = ("pre_grade_seal.json", "g07_blind_results.json", "recount_receipt.json", "retirement_receipt.json")
        receipts_present = {f: (mock_out / f).is_file() for f in req_files}
        assert all(receipts_present.values()), receipts_present
        seal_doc = json.loads((mock_out / "pre_grade_seal.json").read_text(encoding="utf-8"))
        mock_res = json.loads((mock_out / "g07_blind_results.json").read_text(encoding="utf-8"))
        mock_recount = json.loads((mock_out / "recount_receipt.json").read_text(encoding="utf-8"))
        assert mock_recount["recount_mismatches"] == 0 and mock_recount["recount_checks_verified"] >= 20, mock_recount
        assert mock_recount["leak_scan_files_checked"] == 4 and mock_recount["leak_scan_hits"] == 0, mock_recount
        assert mock_res["step3_g07_blind_arms"]["factorized"]["retrieval_urmp_38_44"] is not None, "URMP smoke failed!"
        # Verify sentinel-99 filter ignores legitimate int `n_gt: 99` while catching float `mae_abs_dbfs_inv: 99.0`!
        _s99_p_ok = mock_out / "_tmp_sent99_ok.json"
        _s99_p_bad = mock_out / "_tmp_sent99_bad.json"
        _ok_doc = json.loads((mock_out / "g07_blind_results.json").read_text(encoding="utf-8"))
        _ok_doc["_synthetic_int99_test"] = {"n_gt": 99, "n_pred": 99, "wall_s": 99.0}
        _s99_p_ok.write_text(json.dumps(_ok_doc, allow_nan=False), encoding="utf-8")
        _r_ok = _verify_independent_recount(_s99_p_ok)
        assert _r_ok["sentinel_99_values"] == 0 and _r_ok["recount_mismatches"] == 0, _r_ok
        _ok_doc["_synthetic_mae99_test"] = {"mae_abs_dbfs_inv": 99.0}
        _s99_p_bad.write_text(json.dumps(_ok_doc, allow_nan=False), encoding="utf-8")
        _r_bad = _verify_independent_recount(_s99_p_bad)
        assert _r_bad["sentinel_99_values"] == 1 and _r_bad["recount_mismatches"] == 1, _r_bad
        _s99_p_ok.unlink()
        _s99_p_bad.unlink()
        sentinel99_filter_verified = True

        retry_code = (
            "import pathlib, sys, torch\n"
            f"sys.path.insert(0, {str(_THIS_DIR)!r})\n"
            "import eval_g07_blind as ev\n"
            "try:\n"
            f"  ev.run_g07_blind_confirmatory(pathlib.Path({str(mock_g07)!r}), pathlib.Path({str(mock_out)!r}), torch.device({str(device)!r}), is_selftest=True)\n"
            "  sys.exit(99)\n"
            "except RuntimeError:\n"
            "  sys.exit(0)\n"
        )
        rc_retry = subprocess.call([sys.executable, "-u", "-I", "-B", "-c", retry_code])
        retry_blocked = (rc_retry == 0)
        assert retry_blocked, f"Single-shot guard did not block retry! rc={rc_retry}"

    receipt = {
        "schema": "g07_mode_selftest_receipt_v1",
        "real_g07_blind_accessed": False,
        "wall_s": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "driver_offline_guard_v126_loaded": "offline_guard_v126" in sys.modules,
        "worker_og126_installed": bool(seal_doc["worker_og126_installed"]),
        "worker_og126_live_blocks": seal_doc["worker_og126_live_blocks"],
        "driver_custody_guard_probes": driver_probe,
        "single_shot_retry_blocked": retry_blocked,
        "receipts_emitted": receipts_present,
        "mock_tierA_strata_scored": mock_res["transcription_b4_vs_h1_v8"]["tierA_macro_ta10"]["n_strata"],
        "mock_tierA_gating8_strata_scored": mock_res["transcription_b4_vs_h1_v8"]["tierA_macro_gating8"]["n_strata"],
        "mock_tierB_n_scored": mock_res["transcription_b4_vs_h1_v8"]["tierB_all"]["n"],
        "mock_all_mixes_r1_invariants": mock_res["transcription_b4_vs_h1_v8"]["all_mixes_r1_invariants"],
        "mock_sub_a0_disagg_present": all(
            k in mock_res["transcription_b4_vs_h1_v8"]["tierA_by_stratum"]["sub_a0_bass"]
            for k in ("v8_sub_a0_rec", "v8_sub_a0_lt21_rec", "v8_low_bass_21_28_rec")
        ),
        "mock_urmp_smoke_ok": bool(mock_res["step3_g07_blind_arms"]["factorized"]["retrieval_urmp_38_44"] is not None),
        "mock_recount_checks_verified": int(mock_recount["recount_checks_verified"]),
        "mock_recount_mismatches": int(mock_recount["recount_mismatches"]),
        "mock_sentinel99_filter_verified": bool(sentinel99_filter_verified),
        "mock_leak_scan_files_checked": int(mock_recount["leak_scan_files_checked"]),
        "mock_step3_arms_present": sorted(mock_res["step3_g07_blind_arms"].keys()),
        "mock_m904b_watchpoint": mock_res["m904b_watchpoint"],
        "frozen_pins_pre_eq_post": True,
        "code_sha256": {
            "eval_g07_blind.py": seal_doc["eval_g07_blind_sha256"],
            "g07_blind_dsp_and_scoring.py": seal_doc["g07_blind_dsp_and_scoring_sha256"],
            "f011_inference_worker.py": seal_doc["f011_inference_worker_sha256"],
            "h1_v8_step3_factorized.py": seal_doc["h1_v8_step3_factorized_sha256"],
        },
        "all_selftest_pass": True,
    }
    txt = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    assert len(gd.scan_text_zero_leaks(txt)) == 0
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(txt, encoding="utf-8", newline="\n")
    print(f"[G07-MODE SELFTEST PASS] saved {receipt_path} ({len(txt)} B, wall={receipt['wall_s']} s)", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3.3 F-011 Pre-Blind Dry-Run, Selftest & Confirmatory G07-Blind Evaluator")
    ap.add_argument("--dry-run-offline", action="store_true", help="Strictly non-G07 offline dry-run (offline_guard_v126 active)")
    ap.add_argument("--selftest-g07-mode", action="store_true", help="End-to-end synthetic mock test of --g07-blind-mode (0 real G07 reads)")
    ap.add_argument("--g07-blind-mode", action="store_true", help="Single-shot confirmatory G07-Blind (locked until Entry 131!)")
    ap.add_argument("--confirm-entry131-authorized", action="store_true", help="Required flag proving Entry 131 authorization")
    ap.add_argument("--g07-dir", type=str, default="", help="Private Custodian G07-Blind root directory")
    ap.add_argument("--out", type=str, default=str(_THIS_DIR / "f011_offline_dry_run_results.json"))
    ap.add_argument("--selftest-out", type=str, default=str(_THIS_DIR / "g07_mode_selftest_receipt.json"))
    ap.add_argument("--out-dir", type=str, default=str(_STUDIES / "G07_stage3_3_blind_eval"))
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if args.dry_run_offline:
        run_offline_dry_run(Path(args.out), dev)
        return 0
    if args.selftest_g07_mode:
        run_g07_mode_selftest(Path(args.selftest_out), dev)
        return 0
    if args.g07_blind_mode:
        if not args.confirm_entry131_authorized:
            raise PermissionError("G07-Blind execution is LOCKED prior to Director Entry 131 authorization!")
        if not args.g07_dir:
            raise ValueError("--g07-dir is required for --g07-blind-mode")
        run_g07_blind_confirmatory(Path(args.g07_dir), Path(args.out_dir), dev)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
