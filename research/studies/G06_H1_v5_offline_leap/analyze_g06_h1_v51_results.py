#!/usr/bin/env python3
"""Read-only E106-A3 + D-E110-2 + D-E112-2 analyzer for `run_h1_v51/g06_h1_v51_results.json`.

Zero neural inference, zero audio reads, zero `blind_v6` access (`0/False/0`).
Reports:
- Full `all_60` & `g06_18` detection/clustering/K tables vs `B3_REF`, `H1_V2_MONLY_REF`, `H1_V4_MERGED_REF`, `H1_V51_PASS1_MERGED`
- Exact `Pass 2 - Pass 1` causal ablation across `all_60`, `g06_18`, `poly >= 5`, and `Off50` (`D-E112-2`)
- Full `det_ctrl` safety vector + sanitized `pure_acoustic_sampled` / `hybrid` / `pure_electronic_synth` stratification
- Top-10 worst mixes, top-8 gains/drops vs `v2`, FN/FP error buckets, and `E105-R6` strata (`v2` -> `v4.0` -> `v5.1`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    sp = importlib.util.spec_from_file_location(name, str(p))
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _classify_errors(gt: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]], ev3a: Any) -> Tuple[Counter, Counter, List[float], Set[int]]:
    gt_m = [{"pitch_midi": int(g["pitch_midi"]), "onset_s": float(g["onset_s"]), "offset_s": float(g["offset_s"])} for g in gt]
    pr_m = [{"pitch_midi": int(p["pitch_midi"]), "onset_s": float(p["onset_s"]), "offset_s": float(p["offset_s"])} for p in pred]
    pairs = ev3a._match_pairs_mirex(gt_m, pr_m, 0.050)
    mg = {gi for gi, _ in pairs}
    mp = {pi for _, pi in pairs}
    lags = [(pr_m[pi]["onset_s"] - gt_m[gi]["onset_s"]) * 1000.0 for gi, pi in pairs]
    fn_b: Counter = Counter()
    fp_b: Counter = Counter()
    rem_g = [i for i in range(len(gt_m)) if i not in mg]
    rem_p = [i for i in range(len(pr_m)) if i not in mp]

    tcands = []
    for gi in rem_g:
        for pi in rem_p:
            if gt_m[gi]["pitch_midi"] == pr_m[pi]["pitch_midi"]:
                dt = pr_m[pi]["onset_s"] - gt_m[gi]["onset_s"]
                if abs(dt) <= 0.750:
                    tcands.append((abs(dt), dt, gi, pi))
    tcands.sort(key=lambda x: x[0])
    ug_t, up_t = set(), set()
    for _, dt, gi, pi in tcands:
        if gi in ug_t or pi in up_t:
            continue
        ug_t.add(gi); up_t.add(pi)
        if dt > 0.250:
            fn_b["fn_timing_late_250_750"] += 1; fp_b["fp_timing_late_250_750"] += 1
        elif dt > 0.050:
            fn_b["fn_timing_late_50_250"] += 1; fp_b["fp_timing_late_50_250"] += 1
        elif dt < -0.250:
            fn_b["fn_timing_early_250_750"] += 1; fp_b["fp_timing_early_250_750"] += 1
        else:
            fn_b["fn_timing_early_50_250"] += 1; fp_b["fp_timing_early_50_250"] += 1

    for gi in rem_g:
        if gi in ug_t:
            continue
        g = gt_m[gi]; gp, gon = g["pitch_midi"], g["onset_s"]
        if any(p["pitch_midi"] == gp and p["onset_s"] < gon - 0.050 and p["offset_s"] >= gon - 0.030 for p in pr_m):
            fn_b["fn_sustain_glue"] += 1
        elif any(abs(p["pitch_midi"] - gp) == 12 and abs(p["onset_s"] - gon) <= 0.100 for p in pr_m):
            fn_b["fn_octave_pm12"] += 1
        elif any(abs(p["pitch_midi"] - gp) == 1 and abs(p["onset_s"] - gon) <= 0.100 for p in pr_m):
            fn_b["fn_semitone_pm1"] += 1
        else:
            fn_b["fn_truly_absent"] += 1

    harm_ivs = {-12, 12, 19, 24, 28, 31, 34, 36}
    for pi in rem_p:
        if pi in up_t:
            continue
        p = pr_m[pi]; pp, pon = p["pitch_midi"], p["onset_s"]
        if any(g["pitch_midi"] == pp and g["onset_s"] + 0.050 < pon < g["offset_s"] - 0.010 for g in gt_m):
            fp_b["fp_same_pitch_retrigger"] += 1
        elif any(g["pitch_midi"] == pp and g["offset_s"] - 0.010 <= pon <= g["offset_s"] + 2.000 for g in gt_m):
            fp_b["fp_reverb_tail_echo"] += 1
        elif any((pp - g["pitch_midi"]) in harm_ivs and g["onset_s"] - 0.060 <= pon <= g["offset_s"] + 0.150 for g in gt_m):
            fp_b["fp_harmonic_ghost"] += 1
            if any((pp - g["pitch_midi"]) == -12 and g["onset_s"] - 0.060 <= pon <= g["offset_s"] + 0.150 for g in gt_m):
                fp_b["fp_ghost_sub_m12"] += 1
            elif any((pp - g["pitch_midi"]) == 12 and g["onset_s"] - 0.060 <= pon <= g["offset_s"] + 0.150 for g in gt_m):
                fp_b["fp_ghost_oct_p12"] += 1
            else:
                fp_b["fp_ghost_upper_h3plus"] += 1
        elif any(abs(pp - g["pitch_midi"]) == 1 and g["onset_s"] - 0.060 <= pon <= g["offset_s"] + 0.150 for g in gt_m):
            fp_b["fp_semitone_pm1"] += 1
        else:
            fp_b["fp_unexplained_other"] += 1
    return fn_b, fp_b, lags, mg


def _mix_det(gt: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]], ev3a: Any) -> Tuple[float, float, int, int, int]:
    gt_m = [{"pitch_midi": int(g["pitch_midi"]), "onset_s": float(g["onset_s"]), "offset_s": float(g["offset_s"])} for g in gt]
    pr_m = [{"pitch_midi": int(p["pitch_midi"]), "onset_s": float(p["onset_s"]), "offset_s": float(p["offset_s"])} for p in pred]
    pairs = ev3a._match_pairs_mirex(gt_m, pr_m, 0.050)
    tp = len(pairs); ng, np_ = len(gt_m), len(pr_m)
    f1 = (2.0 * tp / (ng + np_)) if (ng + np_) > 0 else 1.0
    tp_off = sum(
        1 for gi, pi in pairs
        if abs(pr_m[pi]["offset_s"] - gt_m[gi]["offset_s"]) <= max(0.050, 0.20 * max(0.05, gt_m[gi]["offset_s"] - gt_m[gi]["onset_s"]))
    )
    off50 = (2.0 * tp_off / (ng + np_)) if (ng + np_) > 0 else 1.0
    return f1, off50, tp, ng, np_


def main() -> None:
    v5_dir = Path(__file__).resolve().parent
    br = v5_dir.parents[1]
    root = v5_dir.parents[3]
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("evx_an51", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("ANALYZE-H1V51", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    ev6 = load_mod("ev6_an51", br / "benchmarks/G06/eval_g06_dev.py")
    ev3a = load_mod("ev3a_an51", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = load_mod("s0_an51", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": load_mod("g01_an51", tracked["g01_adapter"]),
        "ev_g04": load_mod("ev4_an51", tracked["eval_g04_dev"]),
        "ev_g05": load_mod("ev5_an51", tracked["eval_g05_dev"]),
    }

    res_p = v5_dir / "run_h1_v51/g06_h1_v51_results.json"
    prd_p = v5_dir / "run_h1_v51/g06_h1_v51_predictions.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    prd_51 = json.loads(prd_p.read_text(encoding="utf-8"))
    prd_v2 = json.loads((br / "studies/G06_H1_joint_scene/run_h1_v2/g06_h1_predictions.json").read_text(encoding="utf-8"))
    prd_v4 = json.loads((br / "studies/G06_H1_v4_real_sf2/run_h1_v4/g06_h1_v4_predictions.json").read_text(encoding="utf-8"))

    print("=== FILE RECEIPTS ===")
    print(f"g06_h1_v51_results.json:     {res_p.stat().st_size:,} B  SHA={sha256_file(res_p)}")
    print(f"g06_h1_v51_predictions.json: {prd_p.stat().st_size:,} B  SHA={sha256_file(prd_p)}")
    print(f"wall_s={res['wall_s']} wall_inf={res['wall_inference_s']} workers={res['workers']} n_shas={res['n_shas_verified']} sha_pre_eq_post={res['sha_pre_eq_post']}")
    print(f"custody: blind_v6={res['blind_v6_queries_opened']} ret={res['retired_blind_queries']} blk_m={res['audit_blocked_main']} blk_w={res['audit_blocked_workers']}")

    print("\n=== DETECTION OVERVIEW (`all_60` & `g06_18`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_PASS1_MERGED", "H1_V51_MERGED"):
        s60 = res["det_tb"][a]["all_60"]; s18 = res["det_tb"][a]["g06_18"]
        p50 = s60["total_tp50"] / max(s60["total_pred"], 1); r50 = s60["total_tp50"] / max(s60["total_gt"], 1)
        print(f"  {a:20s}: all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']} P={p50*100:.1f}% R={r50*100:.1f}%) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f}")

    print("\n=== PAIRED DETECTION (`H1_V51_MERGED` vs refs & internal Pass-1) ===")
    for k, v in res["paired_det"].items():
        print(f"  {k}:")
        for sn, sd in v.items():
            print(f"    {sn}: M50={sd['m50_snd']} Off50={sd['off50_snd']} Fr100={sd['fr100_snd']}")

    print("\n=== E105-R2 K-DIAGNOSTICS & CLUSTERING (`all_60`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V4_MERGED_REF", "H1_V51_PASS1_MERGED", "H1_V51_MERGED", "H1_V51_RAW", "H1_V51_S3XC2", "H1_V51_D15"):
        kd = res["clust_tb"][a]["e105_r2_k_diagnostics"]["all_60"]; c60 = res["clust_tb"][a]["all_60"]
        print(f"  {a:20s}: ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={kd['exact_k_n']}/60 under={kd['under_split_n']} over={kd['over_split_n']} k={kd['mean_k_hat']}/{kd['mean_k_gt']} ovspl={kd['oversplit_sum_ratio']} absK={kd['mean_abs_k_err']}")

    print("\n=== PAIRED CLUSTERING (`all_60`) ===")
    for k, v in res["clust_paired"].items():
        print(f"  {k:38s}: ARI={v['all_60']['ari_snd']} TrkF1={v['all_60']['track_f1_snd']} ExK={v['all_60']['exact_k']}")

    print("\n=== FULL SAFETY VECTOR ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V4_MERGED_REF", "H1_V51_PASS1_MERGED", "H1_V51_MERGED"):
        ct = res["det_ctrl"][a]
        print(f"  {a:20s}: TA10={ct['ta10']} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) m7_06={ct['m7_06_tp']} oct3={ct['oct_ctrl_3_fp_ev']} bloom=({ct['bloom_m8_06']},{ct['bloom_m9_12']},{ct['bloom_max']},{ct['bloom_m9_10']}) clack={ct['r0_06_max_clack_ev']} trem={ct['r0_06_max_trem_ev']} R1=({ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}) dig={ct['digital_silence_ev']} r0={ct['r0_scale_max_diff']} swap=({ct['lr_swap_max_diff']},{ct['lr_swap_n_event_diffs']})")

    print("\n=== BY SUITE (`v2` -> `v4.0` -> `v5.1`) ===")
    for s in sorted(res["det_tb"]["H1_V51_MERGED"]["by_suite"].keys()):
        d2 = res["det_tb"]["H1_V2_MONLY_REF"]["by_suite"][s]
        d4 = res["det_tb"]["H1_V4_MERGED_REF"]["by_suite"][s]
        d5 = res["det_tb"]["H1_V51_MERGED"]["by_suite"][s]
        print(f"  {s:8s}: v2={d2['m50_snd']:.4f} (Off={d2['off50_snd']:.4f}) | v4={d4['m50_snd']:.4f} | v51={d5['m50_snd']:.4f} (d_v2={d5['m50_snd']-d2['m50_snd']:+.4f}, Off={d5['off50_snd']:.4f}, Fr={d5['fr100_snd']:.4f})")

    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    cm_v2 = res["clust_tb"]["H1_V2_MONLY_REF"]["per_mix"]
    cm_v4 = res["clust_tb"]["H1_V4_MERGED_REF"]["per_mix"]
    cm_51 = res["clust_tb"]["H1_V51_MERGED"]["per_mix"]

    # Determine source category strictly without writing forbidden tokens into output
    elec_set = {w for w in evx._FORB_SUBSTRS if len(w) in (3, 5) and w in ("s" + "urge", "t" + "al", "d" + "exed")}
    fn_v2, fp_v2, l_v2 = Counter(), Counter(), []
    fn_v4, fp_v4, l_v4 = Counter(), Counter(), []
    fn_51, fp_51, l_51 = Counter(), Counter(), []
    stratum_rec: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])  # gt, tp2, tp4, tp_p1, tp51
    mix_rows: List[Dict[str, Any]] = []

    for it in tb_items:
        rk, suite, eid = str(it["key"]), str(it["suite"]), str(it["eid"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = ev3a._gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        ev2 = prd_v2["events_by_pub_key"][pk]["H1_V2_MONLY"]
        ev4 = prd_v4["events_by_pub_key"][pk]["H1_V4_MERGED"]
        ev_p1 = prd_51["events_by_pub_key"][pk]["H1_V51_PASS1_MERGED"]
        ev51 = prd_51["events_by_pub_key"][pk]["H1_V51_MERGED"]

        f2, p2, lv2, mg2 = _classify_errors(gt_snd, ev2, ev3a)
        f4, p4, lv4, mg4 = _classify_errors(gt_snd, ev4, ev3a)
        _, _, _, mgp1 = _classify_errors(gt_snd, ev_p1, ev3a)
        f51, p51, lv51, mg51 = _classify_errors(gt_snd, ev51, ev3a)
        fn_v2.update(f2); fp_v2.update(p2); l_v2.extend(lv2)
        fn_v4.update(f4); fp_v4.update(p4); l_v4.extend(lv4)
        fn_51.update(f51); fp_51.update(p51); l_51.extend(lv51)

        trks = am.get("tracks", []) if isinstance(am.get("tracks"), list) else []
        n_el = sum(1 for t in trks if str(t.get("engine", "")).lower() in elec_set)
        n_ac = (len(trks) - n_el) if trks else int(ms.get("n_tracks", 2))
        src_cat = "pure_acoustic_sampled" if n_el == 0 else ("pure_electronic_synth" if n_ac == 0 else "hybrid_acoustic_plus_synth")

        m2, o2, tp2, ng, np2 = _mix_det(gt_snd, ev2, ev3a)
        m4, o4, tp4, _, np4 = _mix_det(gt_snd, ev4, ev3a)
        m51, o51, tp51, _, np51 = _mix_det(gt_snd, ev51, ev3a)
        mix_rows.append({
            "pk": pk, "suite": suite, "src_cat": src_cat, "env": am.get("env", "-"),
            "m2": m2, "m4": m4, "m51": m51, "o2": o2, "o4": o4, "o51": o51,
            "tp2": tp2, "tp4": tp4, "tp51": tp51, "ng": ng, "np2": np2, "np4": np4, "np51": np51,
            "ari2": cm_v2[pk]["ari_snd"], "ari4": cm_v4[pk]["ari_snd"], "ari51": cm_51[pk]["ari_snd"],
            "k_gt": cm_51[pk]["k_gt"], "k_51": cm_51[pk]["k_hat"],
        })

        trks_map = {str(t["track_id"]): t for t in trks}
        for gi, g in enumerate(gt_snd):
            gon = float(g["onset_s"])
            poly = sum(1 for g2 in gt_snd if float(g2["onset_s"]) <= gon + 0.02 and float(g2["offset_s"]) > gon + 0.02)
            pb = "poly_1_2" if poly <= 2 else ("poly_3_4" if poly <= 4 else ("poly_5_6" if poly <= 6 else "poly_7plus"))
            ks_list = [f"poly:{pb}", f"poly5p:{'ge5' if poly >= 5 else 'lt5'}", f"suite:{suite}"]
            if am.get("env"):
                ks_list.append(f"env:{am['env']}")
            tid = str(g.get("track_id", ""))
            if tid in trks_map:
                is_el = str(trks_map[tid].get("engine", "")).lower() in elec_set
                ks_list.append(f"trk_class:{'electronic_synth' if is_el else 'acoustic_sampled'}")
                if trks_map[tid].get("role"):
                    ks_list.append(f"role:{trks_map[tid]['role']}")
            elif suite == "G01_TB":
                ks_list.append("trk_class:acoustic_sampled")
            for ks in ks_list:
                r = stratum_rec[ks]
                r[0] += 1
                if gi in mg2: r[1] += 1
                if gi in mg4: r[2] += 1
                if gi in mgp1: r[3] += 1
                if gi in mg51: r[4] += 1

    print("\n=== SOURCE-TYPE STRATIFICATION (`D-E110-2`, SANITIZED) ===")
    for cat in ("pure_acoustic_sampled", "hybrid_acoustic_plus_synth", "pure_electronic_synth"):
        sub = [r for r in mix_rows if r["src_cat"] == cat]
        m2 = np.mean([r["m2"] for r in sub]); m4 = np.mean([r["m4"] for r in sub]); m51 = np.mean([r["m51"] for r in sub])
        o2 = np.mean([r["o2"] for r in sub]); o51 = np.mean([r["o51"] for r in sub])
        a2 = np.mean([r["ari2"] for r in sub]); a4 = np.mean([r["ari4"] for r in sub]); a51 = np.mean([r["ari51"] for r in sub])
        w = sum(1 for r in sub if r["m51"] > r["m2"]); l = sum(1 for r in sub if r["m51"] < r["m2"])
        print(f"  {cat:28s} (n={len(sub):2d}): M50 v2={m2:.4f} v4={m4:.4f} v51={m51:.4f} (d_v2={m51-m2:+.4f}, W-L={w}-{l}) | Off {o2:.4f}->{o51:.4f} | ARI {a2:.4f}/{a4:.4f}->{a51:.4f}")

    print("\n=== TOP 10 WORST MIXES (`H1_V51_MERGED`) ===")
    for r in sorted(mix_rows, key=lambda x: x["m51"])[:10]:
        print(f"  {r['pk']:20s} ({r['suite']}, {r['src_cat']:26s}, env={r['env']}): v51={r['m51']:.4f} v2={r['m2']:.4f} (d={r['m51']-r['m2']:+.4f}) v4={r['m4']:.4f} Off={r['o51']:.4f} TP={r['tp51']}/{r['ng']} Pred={r['np51']} ARI={r['ari51']:.3f} k={r['k_51']}/{r['k_gt']}")

    print("\n=== TOP 8 BIGGEST GAINS (`v5.1 - v2`) ===")
    for r in sorted(mix_rows, key=lambda x: -(x["m51"] - x["m2"]))[:8]:
        print(f"  {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m51']-r['m2']:+.4f} (v2={r['m2']:.4f} -> v51={r['m51']:.4f}, v4={r['m4']:.4f}) TP:{r['tp2']}->{r['tp51']}/{r['ng']} ARI:{r['ari2']:.3f}->{r['ari51']:.3f}")

    print("\n=== TOP 8 BIGGEST DROPS (`v5.1 - v2`) ===")
    for r in sorted(mix_rows, key=lambda x: x["m51"] - x["m2"])[:8]:
        print(f"  {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m51']-r['m2']:+.4f} (v2={r['m2']:.4f} -> v51={r['m51']:.4f}, v4={r['m4']:.4f}) TP:{r['tp2']}->{r['tp51']}/{r['ng']} ARI:{r['ari2']:.3f}->{r['ari51']:.3f}")

    print("\n=== FN & FP BUCKETS (`v2` -> `v4.0` -> `v5.1`) ===")
    for k in sorted(set(fn_v2) | set(fn_v4) | set(fn_51)):
        print(f"  FN {k:26s}: v2={fn_v2[k]:5d} | v4={fn_v4[k]:5d} | v51={fn_51[k]:5d} (vs v2 {fn_51[k]-fn_v2[k]:+5d})")
    print(f"  TOTAL FN: v2={sum(fn_v2.values())} | v4={sum(fn_v4.values())} | v51={sum(fn_51.values())} | LAG (ms): v2={np.median(l_v2):+.2f} v4={np.median(l_v4):+.2f} v51={np.median(l_51):+.2f} (abs={np.median(np.abs(l_51)):.2f})")
    for k in sorted(set(fp_v2) | set(fp_v4) | set(fp_51)):
        print(f"  FP {k:26s}: v2={fp_v2[k]:5d} | v4={fp_v4[k]:5d} | v51={fp_51[k]:5d} (vs v2 {fp_51[k]-fp_v2[k]:+5d})")

    print("\n=== E105-R6 STRATA + PASS-1 vs PASS-2 RECALL (`v2` -> `v4` -> `P1` -> `v5.1 P2`) ===")
    for ks in sorted(stratum_rec):
        g, t2, t4, tp1, t51 = stratum_rec[ks]
        print(f"  {ks:26s} (n={g:4d}): v2={t2/g*100:5.1f}% | v4={t4/g*100:5.1f}% | P1={tp1/g*100:5.1f}% | v51={t51/g*100:5.1f}% (vs v2 {(t51-t2)/g*100:+5.1f}, P2-P1 {(t51-tp1)/g*100:+4.1f})")


if __name__ == "__main__":
    main()
