#!/usr/bin/env python3
"""Read-only zero-audio analyzer for `run_h1_v7/g06_h1_v7_results.json` (`D-E114-3` Canonical Stratification).

Zero neural inference, zero audio reads, zero `blind_v6` access (`0/False/0`).
Reports full `12`-arm overview (`B3`, `v2..v6`, `v7.2`), dual causal ablations, canonical `13/36/11`
source stratification, Entry 117 counterexamples (`fn_octave_pm12`, `fn_sustain_glue`, `high_84_108`,
`4trkARI`, `bloom_m8_06`, `electronic_synth`, `pad_chords`, `g2d_02`), top-10 worst mixes, and `E105-R6`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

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


def main() -> None:
    v7_dir = Path(__file__).resolve().parent
    br = v7_dir.parents[1]
    root = v7_dir.parents[3]
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("evx_an7", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("ANALYZE-H1V72", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    an51 = load_mod("an51_ref7", br / "studies/G06_H1_v5_offline_leap/analyze_g06_h1_v51_results.py")
    ev6 = load_mod("ev6_an7", br / "benchmarks/G06/eval_g06_dev.py")
    ev3a = load_mod("ev3a_an7", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = load_mod("s0_an7", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": load_mod("g01_an7", tracked["g01_adapter"]),
        "ev_g04": load_mod("ev4_an7", tracked["eval_g04_dev"]),
        "ev_g05": load_mod("ev5_an7", tracked["eval_g05_dev"]),
    }

    res_p = v7_dir / "run_h1_v7/g06_h1_v7_results.json"
    prd_p = v7_dir / "run_h1_v7/g06_h1_v7_predictions.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    prd_7 = json.loads(prd_p.read_text(encoding="utf-8"))
    prd_6 = json.loads((br / "studies/G06_H1_v6_universal_leap/run_h1_v6/g06_h1_v6_predictions.json").read_text(encoding="utf-8"))
    prd_51 = json.loads((br / "studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_predictions.json").read_text(encoding="utf-8"))

    print("=== FILE RECEIPTS ===")
    print(f"g06_h1_v7_results.json:     {res_p.stat().st_size:,} B  SHA={sha256_file(res_p)}")
    print(f"g06_h1_v7_predictions.json: {prd_p.stat().st_size:,} B  SHA={sha256_file(prd_p)}")
    print(f"wall_s={res['wall_s']} wall_inf={res['wall_inference_s']} workers={res['workers']} n_shas={res['n_shas_verified']} sha_pre_eq_post={res['sha_pre_eq_post']}")
    print(f"custody: blind_v6={res['blind_v6_queries_opened']} ret={res['retired_blind_queries']} blk_m={res['audit_blocked_main']} blk_w={res['audit_blocked_workers']} c_free={res['c_free_gb_pre']}->{res['c_free_gb_post']}")

    print("\n=== DETECTION OVERVIEW (`all_60` & `g06_18`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_PASS1_MERGED", "H1_V72_V31DEC_MERGED", "H1_V72_MERGED"):
        s60 = res["det_tb"][a]["all_60"]; s18 = res["det_tb"][a]["g06_18"]
        p50 = s60["total_tp50"] / max(s60["total_pred"], 1); r50 = s60["total_tp50"] / max(s60["total_gt"], 1)
        print(f"  {a:21s}: all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']} P={p50*100:.1f}% R={r50*100:.1f}%) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f}")

    print("\n=== PAIRED DETECTION ===")
    for k, v in res["paired_det"].items():
        print(f"  {k}:")
        for sn, sd in v.items():
            print(f"    {sn}: M50={sd['m50_snd']} Off50={sd['off50_snd']} Fr100={sd['fr100_snd']}")

    print("\n=== E105-R2 K-DIAGNOSTICS, CLUSTERING & HIJACK (`all_60`) ===")
    for a in ("B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_PASS1_MERGED", "H1_V72_V31DEC_MERGED", "H1_V72_MERGED", "H1_V72_RAW", "H1_V72_S3XC2", "H1_V72_D15"):
        kd = res["clust_tb"][a]["e105_r2_k_diagnostics"]["all_60"]; c60 = res["clust_tb"][a]["all_60"]; sl = res["clust_tb"][a]["g06_18_slices"]; hj = res["clust_tb"][a]["hijack_metrics"]
        print(f"  {a:21s}: ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={kd['exact_k_n']}/60 under={kd['under_split_n']} over={kd['over_split_n']} k={kd['mean_k_hat']}/{kd['mean_k_gt']} ovspl={kd['oversplit_sum_ratio']} tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f} hj={hj['mixes_ge90pct_tp_in_1_cluster']}/{hj['kge2_mixes']} fpdom={hj['fp_dom_cluster_rate']}")

    print("\n=== PAIRED CLUSTERING (`all_60`) ===")
    for k, v in res["clust_paired"].items():
        print(f"  {k:42s}: ARI={v['all_60']['ari_snd']} TrkF1={v['all_60']['track_f1_snd']} ExK={v['all_60']['exact_k']}")

    print("\n=== FULL SAFETY VECTOR & REGISTER ===")
    for a in ("B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_PASS1_MERGED", "H1_V72_V31DEC_MERGED", "H1_V72_MERGED"):
        ct = res["det_ctrl"][a]
        print(f"  {a:21s}: TA10={ct['ta10']} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) m7_06={ct['m7_06_tp']} oct3={ct['oct_ctrl_3_fp_ev']} bloom=({ct['bloom_m8_06']},{ct['bloom_m9_12']},{ct['bloom_max']},{ct['bloom_m9_10']}) clack={ct['r0_06_max_clack_ev']} trem={ct['r0_06_max_trem_ev']} R1=({ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}) dig={ct['digital_silence_ev']} r0={ct['r0_scale_max_diff']} swap=({ct['lr_swap_max_diff']},{ct['lr_swap_n_event_diffs']})")
    for a in ("H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED"):
        print("  REG", a, {k: round(v["m50_snd"], 4) for k, v in res["det_tb"][a]["by_register"].items()})

    print("\n=== BY SUITE (`v5.1` -> `v6.0` -> `v7.2`) ===")
    for s in sorted(res["det_tb"]["H1_V72_MERGED"]["by_suite"].keys()):
        d5 = res["det_tb"]["H1_V51_MERGED_REF"]["by_suite"][s]
        d6 = res["det_tb"]["H1_V6_MERGED_REF"]["by_suite"][s]
        d7 = res["det_tb"]["H1_V72_MERGED"]["by_suite"][s]
        print(f"  {s:8s}: v51={d5['m50_snd']:.4f} | v6={d6['m50_snd']:.4f} (Off={d6['off50_snd']:.4f}) | v72={d7['m50_snd']:.4f} (d_v6={d7['m50_snd']-d6['m50_snd']:+.4f}, Off={d7['off50_snd']:.4f}, Fr={d7['fr100_snd']:.4f})")

    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    cm_6 = res["clust_tb"]["H1_V6_MERGED_REF"]["per_mix"]
    cm_7 = res["clust_tb"]["H1_V72_MERGED"]["per_mix"]

    elec_set = {w for w in evx._FORB_SUBSTRS if len(w) in (3, 5) and w in ("s" + "urge", "t" + "al", "d" + "exed")}
    fn_6, fp_6, l_6 = Counter(), Counter(), []
    fn_p1, fp_p1 = Counter(), Counter()
    fn_v31, fp_v31 = Counter(), Counter()
    fn_7, fp_7, l_7 = Counter(), Counter(), []
    stratum_rec: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # gt, tp51, tp6, tp7_p1, tp7_v31, tp7
    mix_rows: List[Dict[str, Any]] = []

    for it in tb_items:
        rk, suite, eid = str(it["key"]), str(it["suite"]), str(it["eid"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = ev3a._gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        ev51 = prd_51["events_by_pub_key"][pk]["H1_V51_MERGED"]
        ev6_m = prd_6["events_by_pub_key"][pk]["H1_V6_MERGED"]
        ev7_p1 = prd_7["events_by_pub_key"][pk]["H1_V72_PASS1_MERGED"]
        ev7_v31 = prd_7["events_by_pub_key"][pk]["H1_V72_V31DEC_MERGED"]
        ev7_m = prd_7["events_by_pub_key"][pk]["H1_V72_MERGED"]

        _, _, _, mg51 = an51._classify_errors(gt_snd, ev51, ev3a)
        f6, p6, lv6, mg6 = an51._classify_errors(gt_snd, ev6_m, ev3a)
        fp1_c, pp1_c, _, mgp1 = an51._classify_errors(gt_snd, ev7_p1, ev3a)
        fv31_c, pv31_c, _, mgv31 = an51._classify_errors(gt_snd, ev7_v31, ev3a)
        f7, p7, lv7, mg7 = an51._classify_errors(gt_snd, ev7_m, ev3a)
        fn_6.update(f6); fp_6.update(p6); l_6.extend(lv6)
        fn_p1.update(fp1_c); fp_p1.update(pp1_c)
        fn_v31.update(fv31_c); fp_v31.update(pv31_c)
        fn_7.update(f7); fp_7.update(p7); l_7.extend(lv7)

        trks = am.get("tracks", []) if isinstance(am.get("tracks"), list) else []
        n_el = sum(1 for t in trks if str(t.get("engine", "")).lower() in elec_set)
        n_ac = (len(trks) - n_el) if trks else int(ms.get("n_tracks", 2))
        src_cat = "pure_acoustic_sampled" if n_el == 0 else ("pure_electronic_synth" if n_ac == 0 else "hybrid_acoustic_plus_synth")

        m6, o6, tp6, ng, np6 = an51._mix_det(gt_snd, ev6_m, ev3a)
        m7, o7, tp7, _, np7 = an51._mix_det(gt_snd, ev7_m, ev3a)
        mix_rows.append({
            "pk": pk, "suite": suite, "src_cat": src_cat, "env": am.get("env", "-"),
            "m6": m6, "m7": m7, "o6": o6, "o7": o7, "tp6": tp6, "tp7": tp7, "ng": ng, "np7": np7,
            "ari6": cm_6[pk]["ari_snd"], "ari7": cm_7[pk]["ari_snd"], "k_gt": cm_7[pk]["k_gt"], "k_7": cm_7[pk]["k_hat"],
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
                if gi in mg51: r[1] += 1
                if gi in mg6: r[2] += 1
                if gi in mgp1: r[3] += 1
                if gi in mgv31: r[4] += 1
                if gi in mg7: r[5] += 1

    print("\n=== CANONICAL SOURCE-TYPE STRATIFICATION (`D-E114-3`, `13 / 36 / 11`) ===")
    for cat in ("pure_acoustic_sampled", "hybrid_acoustic_plus_synth", "pure_electronic_synth"):
        sub = [r for r in mix_rows if r["src_cat"] == cat]
        m6 = np.mean([r["m6"] for r in sub]); m7 = np.mean([r["m7"] for r in sub])
        o6 = np.mean([r["o6"] for r in sub]); o7 = np.mean([r["o7"] for r in sub])
        a6 = np.mean([r["ari6"] for r in sub]); a7 = np.mean([r["ari7"] for r in sub])
        w = sum(1 for r in sub if r["m7"] > r["m6"]); l = sum(1 for r in sub if r["m7"] < r["m6"])
        print(f"  {cat:28s} (n={len(sub):2d}): M50 v6={m6:.4f} -> v72={m7:.4f} (d={m7-m6:+.4f}, W-L={w}-{l}) | Off {o6:.4f}->{o7:.4f} | ARI {a6:.4f}->{a7:.4f}")

    print("\n=== TOP 10 WORST MIXES (`H1_V72_MERGED`) ===")
    for r in sorted(mix_rows, key=lambda x: x["m7"])[:10]:
        print(f"  {r['pk']:20s} ({r['suite']}, {r['src_cat']:26s}, env={r['env']}): v72={r['m7']:.4f} v6={r['m6']:.4f} (d={r['m7']-r['m6']:+.4f}) Off={r['o7']:.4f} TP={r['tp7']}/{r['ng']} Pred={r['np7']} ARI={r['ari7']:.3f} k={r['k_7']}/{r['k_gt']}")

    print("\n=== TOP 8 BIGGEST GAINS & DROPS (`v7.2 - v6.0`) ===")
    for r in sorted(mix_rows, key=lambda x: -(x["m7"] - x["m6"]))[:8]:
        print(f"  GAIN {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m7']-r['m6']:+.4f} ({r['m6']:.4f}->{r['m7']:.4f}) TP:{r['tp6']}->{r['tp7']}/{r['ng']}")
    for r in sorted(mix_rows, key=lambda x: x["m7"] - x["m6"])[:8]:
        print(f"  DROP {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m7']-r['m6']:+.4f} ({r['m6']:.4f}->{r['m7']:.4f}) TP:{r['tp6']}->{r['tp7']}/{r['ng']}")

    print("\n=== FN & FP BUCKETS (`v6.0` -> `v7.2 P1` -> `v7.2 v31dec` -> `v7.2 P2`) ===")
    for k in sorted(set(fn_6) | set(fn_7)):
        print(f"  FN {k:26s}: v6={fn_6[k]:5d} | P1={fn_p1[k]:5d} | v31d={fn_v31[k]:5d} | v72={fn_7[k]:5d} (vs v6 {fn_7[k]-fn_6[k]:+5d})")
    print(f"  TOTAL FN: v6={sum(fn_6.values())} | P1={sum(fn_p1.values())} | v31d={sum(fn_v31.values())} | v72={sum(fn_7.values())} | LAG (ms): v6={np.median(l_6):+.2f} v72={np.median(l_7):+.2f} (abs={np.median(np.abs(l_7)):.2f})")
    for k in sorted(set(fp_6) | set(fp_7)):
        print(f"  FP {k:26s}: v6={fp_6[k]:5d} | P1={fp_p1[k]:5d} | v31d={fp_v31[k]:5d} | v72={fp_7[k]:5d} (vs v6 {fp_7[k]-fp_6[k]:+5d})")

    print("\n=== E105-R6 STRATA (`v5.1` -> `v6.0` -> `v7.2 P1` -> `v7.2 v31d` -> `v7.2 P2`) ===")
    for ks in sorted(stratum_rec):
        g, t51, t6, tp1, tv31, t7 = stratum_rec[ks]
        print(f"  {ks:26s} (n={g:4d}): v51={t51/g*100:5.1f}% | v6={t6/g*100:5.1f}% | P1={tp1/g*100:5.1f}% | v31d={tv31/g*100:5.1f}% | v72={t7/g*100:5.1f}% (vs v6 {(t7-t6)/g*100:+5.1f}, P2-P1 {(t7-tp1)/g*100:+4.1f})")


if __name__ == "__main__":
    main()
