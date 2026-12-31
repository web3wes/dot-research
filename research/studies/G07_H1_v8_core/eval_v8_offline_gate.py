#!/usr/bin/env python3
"""Unified Offline Gate & Pre-Flight Evaluator for `Stage 3.2A` (`H1 v8` Core, Zero `G01..G07` Blind Reads).

Strictly compliant with Director Entry 127 (`D-E127-1..D-E127-7`) and `STAGE3_1_VERIFICATION_REPORT.md §6.1-§6.2`:
- Installs `offline_guard_v126.install_guard_v126()` at module top before study imports (`0` blind/private reads).
- Verifies `verify_frozen_b4()` PRE and POST every run.
- `--mode rung0_preflight` (`D-E127-6`): runs `run_v8_model_unit_tests`, `RealCorpusCatalogV8.disjointness_receipt()`,
  Epoch-0 unmasked `92`-key `TimGM6mb_R24` warm-start baseline, and full `Rung 0` (`B4_FROZEN_REF`) across ALL:
    * `7` `D-E121-G1` core suites + `le_100` (`R24+D4`) + `2` `v7.4` diag suites + `4` safety nulls (incl. exact non-GT bloom),
    * `4` `D-E126-5` Stage 3.1 suites (`Undamped_CL`, `M909_QuietBass`, `CoPan_SingleTrk`, `LongSong60s`),
    * `16` new `D-E125-2` stress + paired positive-control sub-suites (`v8_data_lab.build_v8_new_eval_suites`),
    * `exact_chord_frame_rate` & `dens_min` coverage (`D-E127-5`),
  persisting `rung0_preflight_receipt.json` and `rung0_b4_baseline.json` strictly BEFORE `Rung 1` step 1.
- `--mode eval_ckpt`: evaluates any `Stage 3.2A` checkpoint (`Rung 1`, `Rung 1b` decode-only, `Rung 2`, `Rung 2_no_symconv`)
  with exact `31/31` `D-E121-G1`, paired `W/T/L` & `t / p2` vs `Rung 0` `B4`, `c^0`/`L<->R`/`digital_silence`/`R1` invariants,
  `§6.2` promotion scorecard, and exact `D-S32A-P1..P3` metric readouts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
if str(_S31_DIR) not in sys.path:
    sys.path.insert(0, str(_S31_DIR))

import offline_guard_v126 as og126

og126.install_guard_v126()

_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V73_DIR = _STUDIES / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (_THIS_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch

import eval_v51_pitched_elec_audit as ep_aud
import offline_suites_v8 as os8
import sf2_real_lab_v4 as sfl
import track_scene_bundle as tsb
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v73_data_lab as v73d
import v74_data_lab as v74d
import v8_data_lab as v8d
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_v74_single_pass_all
from h1_v7_model import StereoHarmNetV7Universal
from h1_v8_model import (
    EMB_DECAY_TAU_FRAMES_V8,
    SR_DEFAULT,
    StereoHarmNetV8Core,
    run_v8_model_unit_tests,
    transcribe_v8_waveform,
)
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


def _mean_poly_10ms(ev: Sequence[Dict[str, Any]], dur_s: float) -> float:
    n_f = max(1, int(round(dur_s / 0.01)))
    cnt = np.zeros(n_f, dtype=np.float32)
    for e in ev:
        i0 = max(0, min(n_f, int(round(float(e["onset_s"]) / 0.01))))
        i1 = max(i0, min(n_f, int(round(float(e["offset_s"]) / 0.01))))
        cnt[i0:i1] += 1.0
    return float(np.mean(cnt))


def _exact_chord_frame_counts(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int]:
    """Exact octave-aware chord frame rate at `100 ms` grid over active GT frames (`D-E127-5`)."""
    n_f = max(1, int(dur_s / 0.10))
    hits = tot = 0
    for fi in range(n_f):
        t_c = (fi + 0.5) * 0.10
        g_set = {int(g["pitch_midi"]) for g in gt if float(g["onset_s"]) <= t_c <= float(g["offset_s"])}
        if not g_set:
            continue
        tot += 1
        p_set = {int(e["pitch_midi"]) for e in ev if float(e["onset_s"]) <= t_c <= float(e["offset_s"])}
        if p_set == g_set:
            hits += 1
    return hits, tot


def _score_le100_off50(items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    tp_on = tp_off = n_gt = n_pred_s = 0
    for it, ev in zip(items, preds):
        gt_s = [g for g in it["gt"] if (float(g["offset_s"]) - float(g["onset_s"])) <= 0.1005]
        if not gt_s:
            continue
        ev_s = [e for e in ev if (float(e["offset_s"]) - float(e["onset_s"])) <= 0.1005]
        _, _, p_on = _greedy_match_f1(gt_s, ev, 0.050, False)
        _, _, p_off = _greedy_match_f1(gt_s, ev, 0.050, True)
        tp_on += len(p_on)
        tp_off += len(p_off)
        n_gt += len(gt_s)
        n_pred_s += len(ev_s)
    rec_off = tp_off / max(1, n_gt)
    sub_f1 = (2.0 * tp_off) / max(1, n_gt + n_pred_s)
    return {
        "rec_off50": round(float(rec_off), 4),
        "sub_f1_off50": round(float(sub_f1), 4),
        "tp_off": int(tp_off),
        "tp_on": int(tp_on),
        "n_gt_le100": int(n_gt),
        "n_pred_le100": int(n_pred_s),
    }


def _check_r1_invariants(ev: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int, int]:
    """Return `[neg_or_zero_dur, same_pitch_overlap, out_of_bounds]` structural counts."""
    neg_dur = overlap = oob = 0
    by_p: Dict[int, List[Tuple[float, float]]] = {}
    for e in ev:
        on_s = float(e["onset_s"])
        off_s = float(e["offset_s"])
        if off_s <= on_s + 1e-6:
            neg_dur += 1
        if on_s < -1e-4 or off_s > dur_s + 0.05:
            oob += 1
        by_p.setdefault(int(e["pitch_midi"]), []).append((on_s, off_s))
    for segs in by_p.values():
        segs.sort()
        for i in range(len(segs) - 1):
            if segs[i][1] > segs[i + 1][0] + 1e-4:
                overlap += 1
    return neg_dur, overlap, oob


def _score_suite_v8(name: str, items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    m50s, offs, frs, aris, precs, recs = [], [], [], [], [], []
    lags_ms, lags_abs_ms, off_abs_ms, off_sgn_ms = [], [], [], []
    polys, k_hats, densities = [], [], []
    ex_k = k_cnt = 0
    ec_hits = ec_tot = 0
    qb_tp = qb_gt = 0
    per_clip_m50: List[float] = []
    per_clip_off50: List[float] = []
    per_clip_ari: List[Optional[float]] = []

    for it, ev in zip(items, preds):
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        if not gt:
            per_clip_m50.append(1.0 if len(ev) == 0 else 0.0)
            per_clip_off50.append(1.0 if len(ev) == 0 else 0.0)
            per_clip_ari.append(None)
            continue
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        tp = len(p50)
        m50s.append(f50)
        offs.append(foff)
        frs.append(ffr)
        per_clip_m50.append(round(float(f50), 5))
        per_clip_off50.append(round(float(foff), 5))
        precs.append(tp / max(1, len(ev)))
        recs.append(tp / max(1, len(gt)))
        polys.append(_mean_poly_10ms(ev, dur_s))
        densities.append(float(len(ev)) / float(max(1, len(gt))))

        ch_h, ch_t = _exact_chord_frame_counts(gt, ev, dur_s)
        ec_hits += ch_h
        ec_tot += ch_t

        m_gt = {gi for gi, _ in p50}
        for gi, pi in p50:
            lg = (float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0
            lags_ms.append(lg)
            lags_abs_ms.append(abs(lg))
            oe = (float(ev[pi]["offset_s"]) - float(gt[gi]["offset_s"])) * 1000.0
            off_abs_ms.append(abs(oe))
            off_sgn_ms.append(oe)
        for gi, g in enumerate(gt):
            if g.get("is_quiet_bass", False):
                qb_gt += 1
                if gi in m_gt:
                    qb_tp += 1

        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        k_hats.append(k_hat)
        if k_gt >= 1:
            k_cnt += 1
            if k_hat == k_gt:
                ex_k += 1
        a_clip: Optional[float] = None
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev, p50)
            if a is not None:
                a_clip = round(float(a), 5)
                aris.append(float(a))
        per_clip_ari.append(a_clip)

    out: Dict[str, Any] = {
        "suite": name,
        "n": len(items),
        "m50": round(float(np.mean(m50s)), 4) if m50s else 0.0,
        "off50": round(float(np.mean(offs)), 4) if offs else 0.0,
        "fr100": round(float(np.mean(frs)), 4) if frs else 0.0,
        "prec": round(float(np.mean(precs)), 4) if precs else 0.0,
        "rec": round(float(np.mean(recs)), 4) if recs else 0.0,
        "ari": round(float(np.mean(aris)), 4) if aris else None,
        "exact_k": f"{ex_k}/{k_cnt}",
        "exact_k_n": int(ex_k),
        "exact_k_den": int(k_cnt),
        "mean_k_hat": round(float(np.mean(k_hats)), 3) if k_hats else 0.0,
        "lag_ms": round(float(np.median(lags_ms)), 2) if lags_ms else 0.0,
        "lag_abs_ms": round(float(np.median(lags_abs_ms)), 2) if lags_abs_ms else 0.0,
        "off_abs_ms": round(float(np.median(off_abs_ms)), 2) if off_abs_ms else 0.0,
        "off_sgn_ms": round(float(np.median(off_sgn_ms)), 2) if off_sgn_ms else 0.0,
        "mean_pred_poly": round(float(np.mean(polys)), 3) if polys else 0.0,
        "exact_chord_frame_rate": round(float(ec_hits / max(1, ec_tot)), 4),
        "density_macro": round(float(np.mean(densities)), 3) if densities else 0.0,
        "dens_min": round(float(min(densities)), 3) if densities else 0.0,
        "dens_max": round(float(max(densities)), 3) if densities else 0.0,
        "per_clip_m50": per_clip_m50,
        "per_clip_off50": per_clip_off50,
        "per_clip_ari": per_clip_ari,
    }
    if qb_gt > 0:
        out["quiet_bass_rec"] = round(float(qb_tp / max(1, qb_gt)), 4)
        out["quiet_bass_tp_gt"] = f"{qb_tp}/{qb_gt}"
    return out


def _score_special_new_suite_metrics(
    sname: str,
    items: Sequence[Dict[str, Any]],
    preds: Sequence[List[Dict[str, Any]]],
    preds_p1: Optional[Sequence[List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Compute specialized domain-specific probe metrics required by `§6.2` & `D-S32A-P1..P3`."""
    extra: Dict[str, Any] = {}
    if sname == "Offline_M805_VibratoNoChatter_01_06":
        chatter_fp = 0
        for it, ev in zip(items, preds):
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            m_pred = {pi for _, pi in p50}
            for pi, e in enumerate(ev):
                if pi not in m_pred:
                    chatter_fp += 1
        extra["chatter_fp"] = int(chatter_fp)

    elif sname == "Offline_M5_Slapback_01_08":
        echo_fp = 0
        for it, ev in zip(items, preds):
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            echo_fp += max(0, len(ev) - len(p50))
        extra["echo_fp"] = int(echo_fp)

    elif sname == "Offline_M710_PercBleed_01_08":
        pure_fp = bleed_fp = sub_a0_perc_fp = 0
        for it, ev in zip(items, preds):
            if it["meta"].get("is_pure_null", False):
                pure_fp += len(ev)
                sub_a0_perc_fp += sum(1 for e in ev if int(e["pitch_midi"]) <= 20)
            else:
                _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
                m_pred = {pi for _, pi in p50}
                for pi, e in enumerate(ev):
                    if pi not in m_pred:
                        bleed_fp += 1
                        if int(e["pitch_midi"]) <= 20:
                            sub_a0_perc_fp += 1
        extra["pure_null_fp"] = int(pure_fp)
        extra["bleed_fp"] = int(bleed_fp)
        extra["total_fp"] = int(pure_fp + bleed_fp)
        extra["sub_a0_perc_fp"] = int(sub_a0_perc_fp)

    elif sname == "Offline_R005_FifthIMD_01_08":
        ghost_p12_fp = total_fp = 0
        for it, ev in zip(items, preds):
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            m_pred = {pi for _, pi in p50}
            g_set = set(int(p) for p in it["meta"].get("ghost_pitches", []))
            for pi, e in enumerate(ev):
                if pi not in m_pred:
                    total_fp += 1
                    if int(e["pitch_midi"]) in g_set:
                        ghost_p12_fp += 1
        extra["ghost_p12_fp"] = int(ghost_p12_fp)
        extra["total_fp"] = int(total_fp)

    elif sname == "Offline_BassPlusFifth_01_06":
        b_tp = b_gt = 0
        for it, ev in zip(items, preds):
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            m_gt = {gi for gi, _ in p50}
            for gi, g in enumerate(it["gt"]):
                if g.get("is_bass_root", False):
                    b_gt += 1
                    if gi in m_gt:
                        b_tp += 1
        extra["bass_root_rec"] = round(float(b_tp / max(1, b_gt)), 4)
        extra["bass_root_tp_gt"] = f"{b_tp}/{b_gt}"

    elif sname == "Offline_M911_SubA0_01_08":
        tp_cl = gt_cl = tp_hr = gt_hr = 0
        sub_lags_abs: List[float] = []
        for it, ev in zip(items, preds):
            is_clean = bool(it["meta"].get("is_clean_h1", False))
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            m_map = {gi: pi for gi, pi in p50}
            for gi, g in enumerate(it["gt"]):
                if g.get("is_sub_a0", False):
                    if is_clean:
                        gt_cl += 1
                    else:
                        gt_hr += 1
                    if gi in m_map:
                        pi = m_map[gi]
                        if is_clean:
                            tp_cl += 1
                        else:
                            tp_hr += 1
                        sub_lags_abs.append(abs((float(ev[pi]["onset_s"]) - float(g["onset_s"])) * 1000.0))
        rec_cl = tp_cl / max(1, gt_cl)
        rec_hr = tp_hr / max(1, gt_hr)
        rec_all = (tp_cl + tp_hr) / max(1, gt_cl + gt_hr)
        extra["sub_a0_rec_all"] = round(float(rec_all), 4)
        extra["sub_a0_rec_clean_h1"] = round(float(rec_cl), 4)
        extra["sub_a0_rec_harm_rich"] = round(float(rec_hr), 4)
        extra["harm_minus_clean_rec"] = round(float(rec_hr - rec_cl), 4)
        extra["sub_a0_tp_gt_clean"] = f"{tp_cl}/{gt_cl}"
        extra["sub_a0_tp_gt_harm"] = f"{tp_hr}/{gt_hr}"
        extra["sub_a0_lag50_abs_med_ms"] = round(float(np.median(sub_lags_abs)), 2) if sub_lags_abs else 999.0

    elif sname == "Offline_OctDoubled_01_08":
        def _upper_rec(pr_list: Sequence[List[Dict[str, Any]]]) -> Tuple[float, str, float]:
            u_tp = u_gt = 0
            f50s = []
            for it, ev in zip(items, pr_list):
                f50, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
                f50s.append(f50)
                m_gt = {gi for gi, _ in p50}
                for gi, g in enumerate(it["gt"]):
                    if g.get("is_upper_oct", False):
                        u_gt += 1
                        if gi in m_gt:
                            u_tp += 1
            return round(float(u_tp / max(1, u_gt)), 4), f"{u_tp}/{u_gt}", round(float(np.mean(f50s)), 4)

        u_r2, u_s2, m2 = _upper_rec(preds)
        extra["pass2_m50"] = m2
        extra["upper_oct_rec_p2"] = u_r2
        extra["upper_oct_tp_gt_p2"] = u_s2
        if preds_p1 is not None:
            u_r1, u_s1, m1 = _upper_rec(preds_p1)
            extra["pass1_m50"] = m1
            extra["upper_oct_rec_p1"] = u_r1
            extra["upper_oct_tp_gt_p1"] = u_s1
            extra["pass2_ge_pass1_m50"] = bool(m2 >= m1)
            extra["pass2_ge_pass1_upper_oct"] = bool(u_r2 >= u_r1)

    elif sname == "Offline_M908_UnisonCrossing_01_04":
        # Check if GT track 1 and GT track 2 preserve their majority predicted track_id before (< 2.0 s) vs after (>= 3.0 s) crossing!
        id_switches = 0
        for it, ev in zip(items, preds):
            _, _, p50 = _greedy_match_f1(it["gt"], ev, 0.050, False)
            pre = {1: [], 2: []}
            post = {1: [], 2: []}
            for gi, pi in p50:
                tid_g = int(it["gt"][gi]["track_id"])
                if tid_g not in (1, 2):
                    continue
                on_g = float(it["gt"][gi]["onset_s"])
                if on_g < 2.0:
                    pre[tid_g].append(int(ev[pi]["track_id"]))
                elif on_g >= 2.9:
                    post[tid_g].append(int(ev[pi]["track_id"]))
            for t_g in (1, 2):
                if pre[t_g] and post[t_g]:
                    m_pre = max(set(pre[t_g]), key=pre[t_g].count)
                    m_post = max(set(post[t_g]), key=post[t_g].count)
                    if m_pre != m_post:
                        id_switches += 1
        extra["id_switches"] = int(id_switches)

    elif sname == "Offline_Varispeed_Signed_01_08":
        neg_it, neg_pr, pos_it, pos_pr = [], [], [], []
        for it, ev in zip(items, preds):
            if it["meta"].get("is_vs_neg", False):
                neg_it.append(it)
                neg_pr.append(ev)
            else:
                pos_it.append(it)
                pos_pr.append(ev)
        sc_neg = _score_suite_v8("vs_neg", neg_it, neg_pr)
        sc_pos = _score_suite_v8("vs_pos", pos_it, pos_pr)
        extra["vs_neg"] = {k: sc_neg[k] for k in ("m50", "off50", "ari", "exact_k", "off_sgn_ms")}
        extra["vs_pos"] = {k: sc_pos[k] for k in ("m50", "off50", "ari", "exact_k", "off_sgn_ms")}

    return extra


def build_all_stage3_2a_eval_suites(val_bank: Any, real_cat: v8d.RealCorpusCatalogV8) -> Dict[str, Any]:
    """Assemble ALL `7` core + `2` diag + `4` nulls + `4` Stage 3.1 + `16` new `D-E125-2` offline eval suites."""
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

    core_suites: Dict[str, List[Dict[str, Any]]] = {
        "TimGM6mb_R24": sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R"),
        "Dense4Trk_E09_16": [it for it in e24 if it["group"] == "dense_4trk"],
        "E_pitched_01_12": epitched_items,
        "SlowSwell_01_08": v6_suites["slow_swell"],
        "UnivPhys_01_12": v6_suites["univ_phys"],
        "RealHuman_01_16": v7d.build_real_human_heldout_suite(real_cat, sr=SR_DEFAULT),
        "WetDense7Plus_01_12": v73_extra["wet_dense_7p"],
    }
    diag_suites: Dict[str, List[Dict[str, Any]]] = {
        "StaccatoWet_01_08": v74_diag["staccato_wet"],
        "TightEl_01_08": v74_diag["tight_el"],
    }
    null_suites: Dict[str, List[Dict[str, Any]]] = {
        "rest": [it for it in e24 if it["group"] == "rest_ctrl"],
        "noise": v6_suites["noise_null"],
        "bloom": v73_extra["bloom_null"],
        "oct": v73_extra["oct_null"],
    }
    s_cpst = os8.build_offline_copan_singletrk_suite(val_bank)
    stage3_1_suites: Dict[str, List[Dict[str, Any]]] = {
        "Offline_Undamped_CL": os8.build_offline_undamped_cl_suite(val_bank),
        "Offline_M909_QuietBass": os8.build_offline_m909_quiet_bass_suite(val_bank),
        "Offline_CoPan_2Trk": s_cpst[:6],
        "Offline_SingleTrk_2Hand": s_cpst[6:],
        "Offline_LongSong60s": os8.build_offline_long_song_60s_suite(val_bank),
    }
    new_d125_suites = v8d.build_v8_new_eval_suites(val_bank, sr=SR_DEFAULT)
    return {
        "core": core_suites,
        "diag": diag_suites,
        "nulls": null_suites,
        "stage3_1": stage3_1_suites,
        "new_d125": new_d125_suites,
    }


def _evaluate_predictor_full(
    tag: str,
    predict_fn: Callable[[np.ndarray, int], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    predict_long_fn: Callable[[Dict[str, Any]], List[Dict[str, Any]]],
    bundle: Dict[str, Any],
    v74_ref_json: Dict[str, Any],
    baseline_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run complete unified offline evaluation for one model/decoder configuration."""
    t0 = time.perf_counter()
    res: Dict[str, Any] = {
        "tag": tag,
        "core": {},
        "core_pass1": {},
        "diag": {},
        "le100_r24_d4": {},
        "safety_nulls": {},
        "invariants": {},
        "stage3_1": {},
        "new_d125": {},
        "d_e121_g1_checks": {},
        "D_E121_G1_ALL_PASS": False,
        "paired_vs_rung0": {},
        "stage3_2a_promotion_checks": {},
        "d_s32a_predictions": {},
    }

    r1_tot = [0, 0, 0]
    core_preds: Dict[str, List[List[Dict[str, Any]]]] = {}
    print(f"\n=== [{tag}] CORE 7 SUITES (D-E121-G1 + D-E127-5) ===", flush=True)
    for sname, items in bundle["core"].items():
        ps2: List[List[Dict[str, Any]]] = []
        ps1: List[List[Dict[str, Any]]] = []
        for it in items:
            ev2, ev1 = predict_fn(it["wav"], int(it["sr"]))
            ps2.append(ev2)
            ps1.append(ev1)
            a, b, c = _check_r1_invariants(ev2, float(it["wav"].shape[0]) / float(it["sr"]))
            r1_tot[0] += a
            r1_tot[1] += b
            r1_tot[2] += c
        core_preds[sname] = ps2
        sc2 = _score_suite_v8(sname, items, ps2)
        res["core"][sname] = sc2
        if sname in ("SlowSwell_01_08", "WetDense7Plus_01_12"):
            res["core_pass1"][sname] = _score_suite_v8(f"{sname}_P1", items, ps1)
        print(
            f"  {sname:20s}: M50={sc2['m50']:.4f} Off50={sc2['off50']:.4f} Fr100={sc2['fr100']:.4f} "
            f"ARI={sc2['ari']} ExK={sc2['exact_k']} lag={sc2['lag_ms']:+.2f}ms "
            f"EC={sc2['exact_chord_frame_rate']:.4f} dMin={sc2['dens_min']:.3f} poly={sc2['mean_pred_poly']:.2f}",
            flush=True,
        )

    res["le100_r24_d4"] = _score_le100_off50(
        bundle["core"]["TimGM6mb_R24"] + bundle["core"]["Dense4Trk_E09_16"],
        core_preds["TimGM6mb_R24"] + core_preds["Dense4Trk_E09_16"],
    )
    print(f"  le100(R24+D4)       : {json.dumps(res['le100_r24_d4'])}", flush=True)

    for dname, ditems in bundle["diag"].items():
        ps_d = [predict_fn(it["wav"], int(it["sr"]))[0] for it in ditems]
        sc_d = _score_suite_v8(dname, ditems, ps_d)
        if dname == "StaccatoWet_01_08":
            sc_d["le100"] = _score_le100_off50(ditems, ps_d)
        res["diag"][dname] = sc_d

    # Safety nulls + digital silence + c^0 + L<->R swap invariants
    sw_fp = sum(
        v5d.count_rest_fp_97(predict_fn(it["wav"], int(it["sr"]))[0], it["meta"].get("rest_windows_s", []), it["wav"].shape[0] / float(it["sr"]))
        for it in bundle["nulls"]["rest"]
    )
    nz_fp = sum(len(predict_fn(it["wav"], int(it["sr"]))[0]) for it in bundle["nulls"]["noise"])
    blm_preds = [predict_fn(it["wav"], int(it["sr"]))[0] for it in bundle["nulls"]["bloom"]]
    blm_fp_legacy = sum(max(0, len(ev) - len(it["gt"])) for it, ev in zip(bundle["nulls"]["bloom"], blm_preds))
    blm_fp_exact = sum(os8.count_bloom_null_exact(ev, it["gt"]) for it, ev in zip(bundle["nulls"]["bloom"], blm_preds))
    oct_fp = sum(v73d.count_octave_null_fp(predict_fn(it["wav"], int(it["sr"]))[0], it["gt"]) for it in bundle["nulls"]["oct"])
    dig_sil_fp = len(predict_fn(np.zeros((SR_DEFAULT * 4, 2), dtype=np.float32), SR_DEFAULT)[0])
    res["safety_nulls"] = {
        "reverb_rest_fp": int(sw_fp),
        "noise_null_fp": int(nz_fp),
        "bloom_null_fp": int(blm_fp_legacy),
        "bloom_null_exact_fp": int(blm_fp_exact),
        "oct_null_fp": int(oct_fp),
        "digital_silence_fp": int(dig_sil_fp),
    }

    # Exact `c^0` 2x gain & `L<->R` swap check on 2 real TimGM6mb clips
    c0_max_dt = sw_max_dt = 0.0
    c0_min_ari = sw_min_ari = 1.0
    for it in bundle["core"]["TimGM6mb_R24"][:2]:
        ev_o = predict_fn(it["wav"], int(it["sr"]))[0]
        ev_g = predict_fn((it["wav"] * 2.0).astype(np.float32), int(it["sr"]))[0]
        ev_s = predict_fn(it["wav"][:, ::-1].copy(), int(it["sr"]))[0]
        if len(ev_o) == len(ev_g) and len(ev_o) > 0:
            for a, b in zip(ev_o, ev_g):
                c0_max_dt = max(c0_max_dt, abs(a["onset_s"] - b["onset_s"]), abs(a["offset_s"] - b["offset_s"]), abs(a["pitch_midi"] - b["pitch_midi"]))
            ag = _ari_from_pairs(ev_o, ev_g, [(i, i) for i in range(len(ev_o))])
            if ag is not None:
                c0_min_ari = min(c0_min_ari, float(ag))
        else:
            c0_max_dt = 999.0
            c0_min_ari = 0.0
        if len(ev_o) == len(ev_s) and len(ev_o) > 0:
            for a, b in zip(ev_o, ev_s):
                sw_max_dt = max(sw_max_dt, abs(a["onset_s"] - b["onset_s"]), abs(a["offset_s"] - b["offset_s"]), abs(a["pitch_midi"] - b["pitch_midi"]))
            asw = _ari_from_pairs(ev_o, ev_s, [(i, i) for i in range(len(ev_o))])
            if asw is not None:
                sw_min_ari = min(sw_min_ari, float(asw))
        else:
            sw_max_dt = 999.0
            sw_min_ari = 0.0
    res["invariants"] = {
        "r1_counts": r1_tot,
        "c0_2x_max_diff": round(c0_max_dt, 6),
        "c0_2x_min_ari": round(c0_min_ari, 6),
        "lr_swap_max_diff": round(sw_max_dt, 6),
        "lr_swap_min_ari": round(sw_min_ari, 6),
    }
    print(f"  NULLS: {json.dumps(res['safety_nulls'])} | INV: {json.dumps(res['invariants'])}", flush=True)

    # Group D: Stage 3.1 `D-E126-5` Suites (including 60 s songs!)
    print(f"\n=== [{tag}] STAGE 3.1 SUITES (D-E126-5) ===", flush=True)
    for sname, items in bundle["stage3_1"].items():
        if sname == "Offline_LongSong60s":
            ps_l = [predict_long_fn(it) for it in items]
            sc_l = _score_suite_v8(sname, items, ps_l)
            re_ok = 0
            for it, ev_st in zip(items, ps_l):
                _, _, p50 = _greedy_match_f1(it["gt"], ev_st, 0.050, False)
                early_t = [int(ev_st[pi]["track_id"]) for gi, pi in p50 if int(it["gt"][gi]["track_id"]) == 1 and float(it["gt"][gi]["onset_s"]) < 30.0]
                late_t = [int(ev_st[pi]["track_id"]) for gi, pi in p50 if int(it["gt"][gi]["track_id"]) == 1 and float(it["gt"][gi]["onset_s"]) >= 45.0]
                if early_t and late_t and max(set(early_t), key=early_t.count) == max(set(late_t), key=late_t.count):
                    re_ok += 1
            sc_l["bass_reentry_preserved"] = f"{re_ok}/{len(items)}"
            sc_l["bass_reentry_n"] = int(re_ok)
            res["stage3_1"][sname] = sc_l
            print(f"  {sname:24s}: M50={sc_l['m50']:.4f} Off50={sc_l['off50']:.4f} ARI={sc_l['ari']} ExK={sc_l['exact_k']} Reentry={sc_l['bass_reentry_preserved']}", flush=True)
        else:
            ps_s = [predict_fn(it["wav"], int(it["sr"]))[0] for it in items]
            sc_s = _score_suite_v8(sname, items, ps_s)
            res["stage3_1"][sname] = sc_s
            extra_s = f" QB={sc_s.get('quiet_bass_rec')}({sc_s.get('quiet_bass_tp_gt')})" if "quiet_bass_rec" in sc_s else ""
            print(
                f"  {sname:24s}: M50={sc_s['m50']:.4f} Off50={sc_s['off50']:.4f} OffSgn={sc_s['off_sgn_ms']:+.1f}ms "
                f"ARI={sc_s['ari']} ExK={sc_s['exact_k']} meanK={sc_s['mean_k_hat']:.2f}{extra_s}",
                flush=True,
            )

    # Group E: All `16` New `D-E125-2` Stress + Paired Positive-Control Sub-Suites
    print(f"\n=== [{tag}] NEW D-E125-2 STRESS + PAIRED POSITIVE-CONTROL SUITES (16 SUB-SUITES) ===", flush=True)
    for sname, items in bundle["new_d125"].items():
        ps2_n: List[List[Dict[str, Any]]] = []
        ps1_n: List[List[Dict[str, Any]]] = []
        for it in items:
            ev2, ev1 = predict_fn(it["wav"], int(it["sr"]))
            ps2_n.append(ev2)
            ps1_n.append(ev1)
        sc_n = _score_suite_v8(sname, items, ps2_n)
        sp_n = _score_special_new_suite_metrics(sname, items, ps2_n, preds_p1=(ps1_n if sname == "Offline_OctDoubled_01_08" else None))
        sc_n["special"] = sp_n
        res["new_d125"][sname] = sc_n
        print(
            f"  {sname:34s}: M50={sc_n['m50']:.4f} Off50={sc_n['off50']:.4f} OffSgn={sc_n['off_sgn_ms']:+.1f}ms "
            f"ARI={sc_n['ari']} ExK={sc_n['exact_k']} meanK={sc_n['mean_k_hat']:.2f} "
            f"EC={sc_n['exact_chord_frame_rate']:.4f} sp={json.dumps(sp_n)}",
            flush=True,
        )

    # Exact `31/31` `D-E121-G1` Gate Check vs frozen `V6_UNIVERSAL` & `V72_REF`
    s6 = v74_ref_json["suites"]["V6_UNIVERSAL"]
    s72 = v74_ref_json["suites"]["V72_REF"]
    l6 = v74_ref_json["le100_r24_d4"]["V6_UNIVERSAL"]
    sc_c = res["core"]
    sp1_c = res["core_pass1"]
    sn = res["safety_nulls"]
    l_cur = res["le100_r24_d4"]

    checks: Dict[str, bool] = {}
    for sname in bundle["core"].keys():
        checks[f"{sname}_m50_ge_v6"] = bool(sc_c[sname]["m50"] >= s6[sname]["m50"])
        checks[f"{sname}_off50_ge_v6_m005"] = bool(sc_c[sname]["off50"] >= s6[sname]["off50"] - 0.005)
        checks[f"{sname}_fr100_ge_v6"] = bool(sc_c[sname]["fr100"] >= s6[sname]["fr100"])
    checks["Dense4Trk_ARI_ge_0760"] = bool((sc_c["Dense4Trk_E09_16"]["ari"] or 0.0) >= 0.760)
    checks["TimGM6mb_ARI_ge_0875"] = bool((sc_c["TimGM6mb_R24"]["ari"] or 0.0) >= 0.875)
    checks["RealHuman_ARI_ge_0940"] = bool((sc_c["RealHuman_01_16"]["ari"] or 0.0) >= 0.940)
    checks["TimGM6mb_abs_lag_le_2p5"] = bool(abs(sc_c["TimGM6mb_R24"]["lag_ms"]) <= 2.5)
    checks["Dense4Trk_abs_lag_le_2p5"] = bool(abs(sc_c["Dense4Trk_E09_16"]["lag_ms"]) <= 2.5)
    checks["safety_all_4_nulls_zero"] = bool(
        sn["reverb_rest_fp"] == 0 and sn["noise_null_fp"] == 0 and sn["bloom_null_fp"] == 0 and sn["bloom_null_exact_fp"] == 0 and sn["oct_null_fp"] == 0
    )
    checks["c28_le100_off50_ge_v6"] = bool(l_cur["rec_off50"] >= l6["rec_off50"] and l_cur["sub_f1_off50"] >= l6["sub_f1_off50"])
    poly_ok = (
        sc_c["WetDense7Plus_01_12"]["mean_pred_poly"] <= 1.15 * s6["WetDense7Plus_01_12"]["mean_pred_poly"]
        and sc_c["Dense4Trk_E09_16"]["mean_pred_poly"] <= 1.15 * s6["Dense4Trk_E09_16"]["mean_pred_poly"]
    )
    off4_ok = all(
        sc_c[snm]["off50"] >= s6[snm]["off50"] + 0.015
        for snm in ("TimGM6mb_R24", "Dense4Trk_E09_16", "SlowSwell_01_08", "WetDense7Plus_01_12")
    )
    checks["c29_poly_le_1p15x_and_off50_ge_v6_p015"] = bool(poly_ok and off4_ok)
    checks["c30_clustering_recovery_and_exk_ge_v72"] = bool(
        (sc_c["Dense4Trk_E09_16"]["ari"] or 0.0) >= 0.820
        and (sc_c["WetDense7Plus_01_12"]["ari"] or 0.0) >= 0.720
        and (sc_c["TimGM6mb_R24"]["ari"] or 0.0) >= 0.895
        and sc_c["Dense4Trk_E09_16"]["exact_k_n"] >= s72["Dense4Trk_E09_16"]["exact_k_n"]
        and sc_c["TimGM6mb_R24"]["exact_k_n"] >= s72["TimGM6mb_R24"]["exact_k_n"]
    )
    checks["c31_pass2_ge_pass1_slow_and_wetdense"] = bool(
        sc_c["SlowSwell_01_08"]["m50"] >= sp1_c["SlowSwell_01_08"]["m50"]
        and sc_c["SlowSwell_01_08"]["off50"] >= sp1_c["SlowSwell_01_08"]["off50"]
        and sc_c["WetDense7Plus_01_12"]["m50"] >= sp1_c["WetDense7Plus_01_12"]["m50"]
        and sc_c["WetDense7Plus_01_12"]["off50"] >= sp1_c["WetDense7Plus_01_12"]["off50"]
    )
    assert len(checks) == 31
    res["d_e121_g1_checks"] = checks
    res["D_E121_G1_ALL_PASS"] = bool(all(checks.values()))
    failed_31 = [k for k, v in checks.items() if not v]
    print(f"\n[D-E121-G1] {sum(checks.values())}/31 ALL_PASS={res['D_E121_G1_ALL_PASS']} failed={failed_31}", flush=True)

    # Paired stats + `§6.2` promotion scorecard + `D-S32A-P1..P3` readout against `Rung 0` (`B4`)
    if baseline_json is not None:
        for grp in ("core", "stage3_1", "new_d125"):
            res["paired_vs_rung0"][grp] = {}
            for sname, cur_d in res[grp].items():
                base_d = baseline_json.get(grp, {}).get(sname)
                if base_d is None:
                    continue
                if cur_d.get("per_clip_m50") and base_d.get("per_clip_m50") and len(cur_d["per_clip_m50"]) == len(base_d["per_clip_m50"]):
                    res["paired_vs_rung0"][grp][sname] = {
                        "m50": os8.paired_stats_summary(cur_d["per_clip_m50"], base_d["per_clip_m50"]),
                        "off50": os8.paired_stats_summary(cur_d["per_clip_off50"], base_d["per_clip_off50"]),
                    }

        b_core = baseline_json["core"]
        b_s31 = baseline_json["stage3_1"]
        b_new = baseline_json["new_d125"]
        c_s31 = res["stage3_1"]
        c_new = res["new_d125"]

        promo: Dict[str, bool] = {}
        promo["g1_d_e121_g1_31_of_31"] = bool(res["D_E121_G1_ALL_PASS"])
        promo["g1_clean_non_reg_m005"] = all(
            sc_c[snm]["m50"] >= b_core[snm]["m50"] - 0.005
            for snm in ("TimGM6mb_R24", "Dense4Trk_E09_16", "RealHuman_01_16", "SlowSwell_01_08", "WetDense7Plus_01_12")
        )
        promo["g1_zero_nulls_and_symmetries"] = bool(
            sn["reverb_rest_fp"] == 0 and sn["noise_null_fp"] == 0 and sn["bloom_null_exact_fp"] == 0
            and sn["oct_null_fp"] == 0 and sn["digital_silence_fp"] == 0
            and res["invariants"]["r1_counts"] == [0, 0, 0]
            and res["invariants"]["c0_2x_max_diff"] == 0.0 and res["invariants"]["c0_2x_min_ari"] == 1.0
            and res["invariants"]["lr_swap_max_diff"] == 0.0 and res["invariants"]["lr_swap_min_ari"] == 1.0
        )
        promo["g1_d_e127_5_exact_chord_non_reg"] = bool(
            sc_c["Dense4Trk_E09_16"]["exact_chord_frame_rate"] >= b_core["Dense4Trk_E09_16"]["exact_chord_frame_rate"] - 0.005
            and sc_c["WetDense7Plus_01_12"]["exact_chord_frame_rate"] >= b_core["WetDense7Plus_01_12"]["exact_chord_frame_rate"] - 0.005
            and c_new["Offline_5to6Trk_01_08"]["exact_chord_frame_rate"] >= b_new["Offline_5to6Trk_01_08"]["exact_chord_frame_rate"] - 0.005
        )
        promo["g2_undamped_cl"] = bool(c_s31["Offline_Undamped_CL"]["off50"] >= 0.48 and abs(c_s31["Offline_Undamped_CL"]["off_sgn_ms"]) <= 45.0)
        promo["g2_undamped_lpf_and_ctrls"] = bool(
            c_new["Offline_Undamped_LPF_01_08"]["off50"] >= b_new["Offline_Undamped_LPF_01_08"]["off50"] + 0.12
            and abs(c_new["Offline_Undamped_LPF_01_08"]["off_sgn_ms"]) <= 50.0
            and c_new["Offline_M204_HoldUnderRelease_01_06"]["off50"] >= b_new["Offline_M204_HoldUnderRelease_01_06"]["off50"] - 0.020
            and c_new["Offline_M805_VibratoNoChatter_01_06"]["special"]["chatter_fp"] == 0
        )
        promo["g2_m909_quiet_bass"] = bool(
            (c_s31["Offline_M909_QuietBass"].get("quiet_bass_rec") or 0.0) >= 0.50
            and c_s31["Offline_M909_QuietBass"]["m50"] >= 0.80
        )
        m911_sp = c_new["Offline_M911_SubA0_01_08"]["special"]
        m710_sp = c_new["Offline_M710_PercBleed_01_08"]["special"]
        promo["g2_m911_suba0_and_m710_perc"] = bool(
            m911_sp["sub_a0_rec_clean_h1"] >= 0.70 and m911_sp["sub_a0_rec_harm_rich"] >= 0.70
            and m911_sp["sub_a0_lag50_abs_med_ms"] <= 20.0
            and m710_sp["total_fp"] <= 1 and m710_sp["sub_a0_perc_fp"] == 0
        )
        oct_sp = c_new["Offline_OctDoubled_01_08"]["special"]
        b_oct_sp = b_new["Offline_OctDoubled_01_08"]["special"]
        promo["g2_oct_doubled_and_m908"] = bool(
            oct_sp.get("pass2_ge_pass1_m50", False) and oct_sp.get("pass2_ge_pass1_upper_oct", False)
            and oct_sp["upper_oct_rec_p2"] >= b_oct_sp["upper_oct_rec_p2"] + 0.04
            and c_new["Offline_M908_UnisonCrossing_01_04"]["special"]["id_switches"] == 0
        )
        b_slap_fp = max(1, b_new["Offline_M5_Slapback_01_08"]["special"]["echo_fp"])
        promo["g2_m5_slapback_and_m706"] = bool(
            c_new["Offline_M5_Slapback_01_08"]["m50"] >= b_new["Offline_M5_Slapback_01_08"]["m50"] + 0.10
            and c_new["Offline_M5_Slapback_01_08"]["special"]["echo_fp"] <= 0.5 * b_slap_fp
            and c_new["Offline_M706_FastRestrike_01_06"]["m50"] >= b_new["Offline_M706_FastRestrike_01_06"]["m50"] - 0.015
        )
        b_imd_fp = max(1, b_new["Offline_R005_FifthIMD_01_08"]["special"]["ghost_p12_fp"])
        promo["g2_r005_imd_and_bass5th"] = bool(
            c_new["Offline_R005_FifthIMD_01_08"]["special"]["ghost_p12_fp"] <= 0.3 * b_imd_fp
            and c_new["Offline_BassPlusFifth_01_06"]["special"]["bass_root_rec"] >= max(0.90, b_new["Offline_BassPlusFifth_01_06"]["special"]["bass_root_rec"] - 0.02)
        )
        promo["g2_varispeed_and_5to6trk"] = bool(
            (c_new["Offline_Varispeed_Signed_01_08"]["special"]["vs_neg"]["ari"] or 0.0) >= (b_new["Offline_Varispeed_Signed_01_08"]["special"]["vs_neg"]["ari"] or 0.0) + 0.06
            and c_new["Offline_Varispeed_Signed_01_08"]["special"]["vs_neg"]["m50"] >= b_new["Offline_Varispeed_Signed_01_08"]["special"]["vs_neg"]["m50"]
            and c_new["Offline_5to6Trk_01_08"]["m50"] >= b_new["Offline_5to6Trk_01_08"]["m50"] + 0.03
            and (c_new["Offline_5to6Trk_01_08"]["ari"] or 0.0) >= (b_new["Offline_5to6Trk_01_08"]["ari"] or 0.0) + 0.05
        )
        promo["g2_copan_amfm_single_and_antioversplit"] = bool(
            c_s31["Offline_SingleTrk_2Hand"]["exact_k_n"] >= 4
            and (c_s31["Offline_CoPan_2Trk"]["ari"] or 0.0) >= 0.70
            and c_new["Offline_M904_CoPanAMFM_01_04"]["exact_k_n"] >= 3
            and c_new["Offline_M305_LinkedStack_01_04"]["exact_k_n"] == c_new["Offline_M305_LinkedStack_01_04"]["exact_k_den"]
            and c_new["Offline_M906_RolledChord_01_04"]["exact_k_n"] == c_new["Offline_M906_RolledChord_01_04"]["exact_k_den"]
            and c_new["Offline_2TrkWide_01_08"]["mean_k_hat"] <= 2.30
            and sc_c["TimGM6mb_R24"]["exact_k_n"] >= b_core["TimGM6mb_R24"]["exact_k_n"]
        )
        promo["g2_longsong60s"] = bool(
            c_s31["Offline_LongSong60s"]["m50"] >= 0.86
            and (c_s31["Offline_LongSong60s"]["ari"] or 0.0) >= 0.86
            and c_s31["Offline_LongSong60s"]["bass_reentry_n"] == 4
        )
        res["stage3_2a_promotion_checks"] = promo
        res["d_s32a_predictions"] = {
            "P1_m909_qb_rec": c_s31["Offline_M909_QuietBass"].get("quiet_bass_rec"),
            "P1_m909_m50": c_s31["Offline_M909_QuietBass"]["m50"],
            "P1_ucl_off50": c_s31["Offline_Undamped_CL"]["off50"],
            "P1_ucl_off_sgn_ms": c_s31["Offline_Undamped_CL"]["off_sgn_ms"],
            "P1_oct_p2_ge_p1_m50": oct_sp.get("pass2_ge_pass1_m50"),
            "P1_m911_harm_minus_clean": m911_sp["harm_minus_clean_rec"],
            "P1_real_human_d_m50": round(sc_c["RealHuman_01_16"]["m50"] - b_core["RealHuman_01_16"]["m50"], 4),
            "P2_5to6_ari": c_new["Offline_5to6Trk_01_08"]["ari"],
            "P2_ucl_lpf_off50": c_new["Offline_Undamped_LPF_01_08"]["off50"],
            "P2_m204_d_off50": round(c_new["Offline_M204_HoldUnderRelease_01_06"]["off50"] - b_new["Offline_M204_HoldUnderRelease_01_06"]["off50"], 4),
            "P2_m805_chatter_fp": c_new["Offline_M805_VibratoNoChatter_01_06"]["special"]["chatter_fp"],
            "P2_2trk_wide_mean_k": c_new["Offline_2TrkWide_01_08"]["mean_k_hat"],
            "P2_timgm_exk_n": sc_c["TimGM6mb_R24"]["exact_k_n"],
            "P3_single2hand_exk": c_s31["Offline_SingleTrk_2Hand"]["exact_k"],
            "P3_copan_ari": c_s31["Offline_CoPan_2Trk"]["ari"],
            "P3_m904_exk": c_new["Offline_M904_CoPanAMFM_01_04"]["exact_k"],
            "P3_m305_exk": c_new["Offline_M305_LinkedStack_01_04"]["exact_k"],
            "P3_m906_exk": c_new["Offline_M906_RolledChord_01_04"]["exact_k"],
        }
        print(f"\n[STAGE 3.2A PROMO] {sum(promo.values())}/{len(promo)} failed={[k for k, v in promo.items() if not v]}", flush=True)

    res["wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("rung0_preflight", "eval_ckpt"), required=True)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--tag", type=str, default="H1_V8_EVAL")
    ap.add_argument("--baseline", type=str, default=str(_THIS_DIR / "rung0_b4_baseline.json"))
    ap.add_argument("--guarded-off-vf-cap", type=float, default=None)
    ap.add_argument("--off-drop-db", type=float, default=2.0)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--clust-mode", choices=("v74_merged", "dual_pan_v126"), default="v74_merged")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--multi-spec", type=str, default="", help="Optional JSON list of eval specs sharing the in-memory bundle.")
    args = ap.parse_args()

    pre_shas = og126.verify_frozen_b4()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVAL-V8] mode={args.mode} dev={dev} B4_PRE={ {k: v[:8] for k, v in pre_shas.items()} }", flush=True)

    v74_ref_json = json.loads((_V74_DIR / "v74_exp35_offline_benchmark.json").read_text("utf-8"))
    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    real_cat_eval = v8d.RealCorpusCatalogV8(allow_eval_corpora=True)
    bundle = build_all_stage3_2a_eval_suites(val_bank, real_cat_eval)

    if args.mode == "rung0_preflight":
        # 1. Pre-flight unit tests + train-only real corpus disjointness receipt + Epoch-0 unmasked 92-key R24 parity
        unit_rep = run_v8_model_unit_tests(dev)
        assert unit_rep["all_unit_gates_pass"], f"V8 model unit tests failed: {unit_rep}"
        rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
        disj_rec = rc_train.disjointness_receipt()
        assert disj_rec["train_disjoint_from_real_human_eval"] and disj_rec["musicnet_in_train"] == 0

        # Epoch-0 unmasked 92-key `StereoHarmNetV8Core(step=0)` baseline on TimGM6mb_R24 (`D-E127-6`)
        b4_ckpt_p = _V74_DIR / "h1_v74_d256_best.pt"
        ck74 = torch.load(str(b4_ckpt_p), map_location=dev, weights_only=False)
        m_e0 = StereoHarmNetV8Core(d_model=256, n_heads=8, use_sym_conv=False).to(dev).eval()
        m_e0.load_from_frozen_b4(ck74["model_state"])
        r24_items = bundle["core"]["TimGM6mb_R24"]
        e0_preds = [transcribe_v8_waveform(m_e0, it["wav"], dev, sr=int(it["sr"])) for it in r24_items]
        e0_r24_sc = _score_suite_v8("Epoch0_92key_TimGM6mb_R24", r24_items, e0_preds)
        e0_sub_fp = sum(1 for ev in e0_preds for e in ev if int(e["pitch_midi"]) < 21)
        print(
            f"[EPOCH-0 92-KEY R24] M50={e0_r24_sc['m50']:.4f} Off50={e0_r24_sc['off50']:.4f} "
            f"ARI={e0_r24_sc['ari']} ExK={e0_r24_sc['exact_k']} subA0_fp={e0_sub_fp}",
            flush=True,
        )

        # 2. Full `Rung 0` (`B4_FROZEN_REF`) baseline across ALL suites
        m74 = StereoHarmNetV7Universal(d_model=int(ck74["d_model"]), n_heads=int(ck74["n_heads"])).to(dev).eval()
        m74.load_state_dict(ck74["model_state"])

        def _pred_b4(w: np.ndarray, sr: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            em, _, _, _, ep1 = transcribe_v74_single_pass_all(m74, w, device=dev, sr=sr, tau_frames=EMB_DECAY_TAU_FRAMES_V74)
            return em, ep1

        def _pred_b4_long(it: Dict[str, Any]) -> List[Dict[str, Any]]:
            _, ev_st = tsb.emit_track_scene_bundle(m74, it["wav"], dev, audio_path=it["clip_id"], sr=int(it["sr"]), b4_shas=pre_shas)
            return ev_st

        r0_res = _evaluate_predictor_full("RUNG0_B4_FROZEN_REF", _pred_b4, _pred_b4_long, bundle, v74_ref_json, baseline_json=None)
        post_shas = og126.verify_frozen_b4()
        assert pre_shas == post_shas
        r0_res["frozen_b4_pre_eq_post"] = True
        r0_res["frozen_b4_shas"] = post_shas

        base_out = _THIS_DIR / "rung0_b4_baseline.json"
        base_out.write_bytes((json.dumps(r0_res, indent=2) + "\n").encode("utf-8"))

        # Check explicit non-vacuity of ALL new D-E125-2 failure baselines & healthy controls (`D-E127-6`)
        n_d = r0_res["new_d125"]
        s31_d = r0_res["stage3_1"]
        non_vacuity = {
            "b4_31_of_31_pass": bool(r0_res["D_E121_G1_ALL_PASS"]),
            "m911_suba0_zero_on_b4": bool(n_d["Offline_M911_SubA0_01_08"]["special"]["sub_a0_rec_all"] == 0.0),
            "m5_slapback_echo_fp_gt_0": bool(n_d["Offline_M5_Slapback_01_08"]["special"]["echo_fp"] > 0),
            "m706_restrike_healthy_m50_ge_075": bool(n_d["Offline_M706_FastRestrike_01_06"]["m50"] >= 0.75),
            "ucl_lpf_late_bias_gt_35ms": bool(n_d["Offline_Undamped_LPF_01_08"]["off_sgn_ms"] > 35.0),
            "m204_hold_healthy_off50_ge_055": bool(n_d["Offline_M204_HoldUnderRelease_01_06"]["off50"] >= 0.55),
            "m805_vib_healthy_m50_ge_085": bool(n_d["Offline_M805_VibratoNoChatter_01_06"]["m50"] >= 0.85),
            "r005_imd_ghost_fp_gt_0": bool(n_d["Offline_R005_FifthIMD_01_08"]["special"]["ghost_p12_fp"] > 0),
            "bass_plus_fifth_healthy_rec_ge_070": bool(n_d["Offline_BassPlusFifth_01_06"]["special"]["bass_root_rec"] >= 0.70),
            "m904_amfm_fails_on_b4": bool(n_d["Offline_M904_CoPanAMFM_01_04"]["exact_k_n"] < 3),
            "m305_linked_healthy_k1": bool(n_d["Offline_M305_LinkedStack_01_04"]["exact_k_n"] >= 3),
            "m906_rolled_healthy_k1": bool(n_d["Offline_M906_RolledChord_01_04"]["exact_k_n"] >= 3),
            "m909_quiet_bass_fails_on_b4": bool((s31_d["Offline_M909_QuietBass"].get("quiet_bass_rec") or 0.0) < 0.30),
        }
        preflight = {
            "schema": "stage3_2a_rung0_preflight_receipt_v1.0",
            "directive": "D-E127-6",
            "v8_model_unit_tests": unit_rep,
            "real_corpus_disjointness": disj_rec,
            "disjoint_param_spec": v8d.DISJOINT_PARAM_SPEC,
            "epoch0_unmasked_92key_r24": {
                "m50": e0_r24_sc["m50"],
                "off50": e0_r24_sc["off50"],
                "fr100": e0_r24_sc["fr100"],
                "ari": e0_r24_sc["ari"],
                "exact_k": e0_r24_sc["exact_k"],
                "sub_a0_fp": int(e0_sub_fp),
                "b4_r24_m50": r0_res["core"]["TimGM6mb_R24"]["m50"],
                "delta_m50_vs_b4": round(e0_r24_sc["m50"] - r0_res["core"]["TimGM6mb_R24"]["m50"], 4),
            },
            "rung0_non_vacuity_checks": non_vacuity,
            "rung0_baseline_sha256": hashlib.sha256(base_out.read_bytes()).hexdigest(),
            "frozen_b4_pre_eq_post": True,
        }
        rec_out = _THIS_DIR / "rung0_preflight_receipt.json"
        rec_out.write_bytes((json.dumps(preflight, indent=2) + "\n").encode("utf-8"))
        print(f"\n[RUNG 0 PRE-FLIGHT NON-VACUITY] {sum(non_vacuity.values())}/{len(non_vacuity)}: {json.dumps(non_vacuity)}", flush=True)
        print(f"[SAVED] {base_out.name} & {rec_out.name}", flush=True)
        return 0

    # `--mode eval_ckpt` (supports single checkpoint OR bit-exact in-memory `--multi-spec` list!)
    baseline_json = json.loads(Path(args.baseline).read_text("utf-8")) if args.baseline and Path(args.baseline).exists() else None
    if args.multi_spec:
        specs = json.loads(args.multi_spec)
    else:
        specs = [{
            "ckpt": args.ckpt,
            "tag": args.tag,
            "max_k": int(args.max_k),
            "clust_mode": str(args.clust_mode),
            "guarded_off_vf_cap": args.guarded_off_vf_cap,
            "off_drop_db": float(args.off_drop_db),
            "out": args.out,
        }]

    for sp in specs:
        ckpt_p = Path(sp["ckpt"])
        assert ckpt_p.exists(), f"Missing ckpt: {ckpt_p}"
        ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
        use_sym_conv = bool(ck.get("use_sym_conv", False))
        m_v8 = StereoHarmNetV8Core(
            d_model=int(ck.get("d_model", 256)),
            n_heads=int(ck.get("n_heads", 8)),
            n_emb_sym=int(ck.get("n_emb_sym", 16)),
            n_emb_anti=int(ck.get("n_emb_anti", 12)),
            use_sym_conv=use_sym_conv,
        ).to(dev).eval()
        m_v8.load_state_dict(ck["model_state"])

        mk = int(sp.get("max_k", 6))
        cm = str(sp.get("clust_mode", "v74_merged"))
        gv = sp.get("guarded_off_vf_cap", None)
        od = float(sp.get("off_drop_db", 2.0))
        tg = str(sp.get("tag", "H1_V8_EVAL"))

        def _pred_v8(w: np.ndarray, sr: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            return transcribe_v8_waveform(
                m_v8, w, dev, sr=sr,
                tau_frames=EMB_DECAY_TAU_FRAMES_V8,
                max_k=mk, clust_mode=cm, guarded_off_vf_cap=gv, off_drop_db=od,
                return_pass1_too=True,
            )

        def _pred_v8_long(it: Dict[str, Any]) -> List[Dict[str, Any]]:
            return transcribe_v8_waveform(
                m_v8, it["wav"], dev, sr=int(it["sr"]),
                tau_frames=EMB_DECAY_TAU_FRAMES_V8,
                max_k=mk, clust_mode=cm, guarded_off_vf_cap=gv, off_drop_db=od,
                return_pass1_too=False, chunk_s=12.0,
            )

        ev_res = _evaluate_predictor_full(tg, _pred_v8, _pred_v8_long, bundle, v74_ref_json, baseline_json=baseline_json)
        post_shas = og126.verify_frozen_b4()
        assert pre_shas == post_shas
        ev_res["ckpt_name"] = ckpt_p.name
        ev_res["ckpt_step"] = int(ck.get("step", -1))
        ev_res["ckpt_sha256"] = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        ev_res["use_sym_conv"] = use_sym_conv
        ev_res["decode_config"] = {
            "guarded_off_vf_cap": gv,
            "off_drop_db": od,
            "max_k": mk,
            "clust_mode": cm,
        }
        ev_res["frozen_b4_pre_eq_post"] = True
        ev_res["frozen_b4_shas"] = post_shas

        out_p = Path(sp["out"]) if sp.get("out") else (_THIS_DIR / f"eval_{tg.lower()}.json")
        out_p.write_bytes((json.dumps(ev_res, indent=2) + "\n").encode("utf-8"))
        print(f"[SAVED] {out_p} (SHA={hashlib.sha256(out_p.read_bytes()).hexdigest()[:12]}, wall={ev_res['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
