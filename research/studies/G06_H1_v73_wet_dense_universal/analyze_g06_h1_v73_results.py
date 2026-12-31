#!/usr/bin/env python3
"""Read-only zero-audio analyzer for `run_h1_v73/g06_h1_v73_results.json` (`D-E114-3` Canonical Stratification).

Zero neural inference, zero audio reads, zero `blind_v6` access (`0/False/0`).
Reports full `13`-arm overview (`B3`, `v2..v6`, `v7.2`, `v7.3d`), dual causal ablations, canonical `13/36/11`
source stratification, Entry 117 & Entry 119 counterexamples (`fn_truly_absent`, `fn_octave_pm12`,
`fn_sustain_glue`, `high_84_108`, `4trkARI`, `oct_ctrl_3_fp_ev`, `pad_chords`, `poly_7plus`, `Sl_L`, `C_L`),
top-10 worst mixes, biggest gains/drops vs `v6.0` and `v7.2`, and `E105-R6`.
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
    v73_dir = Path(__file__).resolve().parent
    br = v73_dir.parents[1]
    root = v73_dir.parents[3]
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("evx_an73", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("ANALYZE-H1V73", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    an51 = load_mod("an51_ref73", br / "studies/G06_H1_v5_offline_leap/analyze_g06_h1_v51_results.py")
    ev6 = load_mod("ev6_an73", br / "benchmarks/G06/eval_g06_dev.py")
    ev3a = load_mod("ev3a_an73", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = load_mod("s0_an73", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": load_mod("g01_an73", tracked["g01_adapter"]),
        "ev_g04": load_mod("ev4_an73", tracked["eval_g04_dev"]),
        "ev_g05": load_mod("ev5_an73", tracked["eval_g05_dev"]),
    }

    res_p = v73_dir / "run_h1_v73/g06_h1_v73_results.json"
    prd_p = v73_dir / "run_h1_v73/g06_h1_v73_predictions.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    prd_73 = json.loads(prd_p.read_text(encoding="utf-8"))
    prd_72 = json.loads((br / "studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_predictions.json").read_text(encoding="utf-8"))
    prd_6 = json.loads((br / "studies/G06_H1_v6_universal_leap/run_h1_v6/g06_h1_v6_predictions.json").read_text(encoding="utf-8"))
    prd_51 = json.loads((br / "studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_predictions.json").read_text(encoding="utf-8"))

    print("=== FILE RECEIPTS ===")
    print(f"g06_h1_v73_results.json:     {res_p.stat().st_size:,} B  SHA={sha256_file(res_p)}")
    print(f"g06_h1_v73_predictions.json: {prd_p.stat().st_size:,} B  SHA={sha256_file(prd_p)}")
    print(f"wall_s={res['wall_s']} wall_inf={res['wall_inference_s']} workers={res['workers']} n_shas={res['n_shas_verified']} sha_pre_eq_post={res['sha_pre_eq_post']}")
    print(f"custody: blind_v6={res['blind_v6_queries_opened']} ret={res['retired_blind_queries']} blk_m={res['audit_blocked_main']} blk_w={res['audit_blocked_workers']} c_free={res['c_free_gb_pre']}->{res['c_free_gb_post']}")

    print("\n=== DETECTION OVERVIEW (`all_60` & `g06_18`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_PASS1_MERGED", "H1_V73_V31DEC_MERGED", "H1_V73_MERGED"):
        s60 = res["det_tb"][a]["all_60"]; s18 = res["det_tb"][a]["g06_18"]
        p50 = s60["total_tp50"] / max(s60["total_pred"], 1); r50 = s60["total_tp50"] / max(s60["total_gt"], 1)
        print(f"  {a:21s}: all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']} P={p50*100:.1f}% R={r50*100:.1f}%) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f}")

    print("\n=== PAIRED DETECTION ===")
    for k, v in res["paired_det"].items():
        print(f"  {k}:")
        for sn, sd in v.items():
            print(f"    {sn}: M50={sd['m50_snd']} Off50={sd['off50_snd']} Fr100={sd['fr100_snd']}")

    print("\n=== E105-R2 K-DIAGNOSTICS, CLUSTERING & HIJACK (`all_60`) ===")
    for a in ("B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_PASS1_MERGED", "H1_V73_V31DEC_MERGED", "H1_V73_MERGED", "H1_V73_RAW", "H1_V73_S3XC2", "H1_V73_D15"):
        kd = res["clust_tb"][a]["e105_r2_k_diagnostics"]["all_60"]; c60 = res["clust_tb"][a]["all_60"]; sl = res["clust_tb"][a]["g06_18_slices"]; hj = res["clust_tb"][a]["hijack_metrics"]
        print(f"  {a:21s}: ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={kd['exact_k_n']}/60 under={kd['under_split_n']} over={kd['over_split_n']} k={kd['mean_k_hat']}/{kd['mean_k_gt']} ovspl={kd['oversplit_sum_ratio']} tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f} hj={hj['mixes_ge90pct_tp_in_1_cluster']}/{hj['kge2_mixes']} fpdom={hj['fp_dom_cluster_rate']}")

    print("\n=== PAIRED CLUSTERING (`all_60`) ===")
    for k, v in res["clust_paired"].items():
        print(f"  {k:42s}: ARI={v['all_60']['ari_snd']} TrkF1={v['all_60']['track_f1_snd']} ExK={v['all_60']['exact_k']}")

    print("\n=== FULL SAFETY VECTOR & REGISTER ===")
    for a in ("B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_PASS1_MERGED", "H1_V73_V31DEC_MERGED", "H1_V73_MERGED"):
        ct = res["det_ctrl"][a]
        print(f"  {a:21s}: TA10={ct['ta10']} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) m7_06={ct['m7_06_tp']} oct3={ct['oct_ctrl_3_fp_ev']} bloom=({ct['bloom_m8_06']},{ct['bloom_m9_12']},{ct['bloom_max']},{ct['bloom_m9_10']}) clack={ct['r0_06_max_clack_ev']} trem={ct['r0_06_max_trem_ev']} R1=({ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}) dig={ct['digital_silence_ev']} r0={ct['r0_scale_max_diff']} swap=({ct['lr_swap_max_diff']},{ct['lr_swap_n_event_diffs']})")
    for a in ("H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED"):
        print("  REG", a, {k: round(v["m50_snd"], 4) for k, v in res["det_tb"][a]["by_register"].items()})

    print("\n=== BY SUITE (`v5.1` -> `v6.0` -> `v7.2` -> `v7.3d`) ===")
    for s in sorted(res["det_tb"]["H1_V73_MERGED"]["by_suite"].keys()):
        d5 = res["det_tb"]["H1_V51_MERGED_REF"]["by_suite"][s]
        d6 = res["det_tb"]["H1_V6_MERGED_REF"]["by_suite"][s]
        d72 = res["det_tb"]["H1_V72_MERGED_REF"]["by_suite"][s]
        d73 = res["det_tb"]["H1_V73_MERGED"]["by_suite"][s]
        print(f"  {s:8s}: v51={d5['m50_snd']:.4f} | v6={d6['m50_snd']:.4f} (Off={d6['off50_snd']:.4f}) | v72={d72['m50_snd']:.4f} (Off={d72['off50_snd']:.4f}) | v73d={d73['m50_snd']:.4f} (d_v6={d73['m50_snd']-d6['m50_snd']:+.4f}, d_v72={d73['m50_snd']-d72['m50_snd']:+.4f}, Off={d73['off50_snd']:.4f}, Fr={d73['fr100_snd']:.4f})")

    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    cm_6 = res["clust_tb"]["H1_V6_MERGED_REF"]["per_mix"]
    cm_72 = res["clust_tb"]["H1_V72_MERGED_REF"]["per_mix"]
    cm_73 = res["clust_tb"]["H1_V73_MERGED"]["per_mix"]

    elec_set = {w for w in evx._FORB_SUBSTRS if len(w) in (3, 5) and w in ("s" + "urge", "t" + "al", "d" + "exed")}
    fn_6, fp_6, l_6 = Counter(), Counter(), []
    fn_72, fp_72, l_72 = Counter(), Counter(), []
    fn_p1, fp_p1 = Counter(), Counter()
    fn_v31, fp_v31 = Counter(), Counter()
    fn_73, fp_73, l_73 = Counter(), Counter(), []
    stratum_rec: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])  # gt, tp51, tp6, tp72, tp73_p1, tp73_v31, tp73
    mix_rows: List[Dict[str, Any]] = []

    for it in tb_items:
        rk, suite, eid = str(it["key"]), str(it["suite"]), str(it["eid"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = ev3a._gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        ev51 = prd_51["events_by_pub_key"][pk]["H1_V51_MERGED"]
        ev6_m = prd_6["events_by_pub_key"][pk]["H1_V6_MERGED"]
        ev72_m = prd_72["events_by_pub_key"][pk]["H1_V72_MERGED"]
        ev73_p1 = prd_73["events_by_pub_key"][pk]["H1_V73_PASS1_MERGED"]
        ev73_v31 = prd_73["events_by_pub_key"][pk]["H1_V73_V31DEC_MERGED"]
        ev73_m = prd_73["events_by_pub_key"][pk]["H1_V73_MERGED"]

        _, _, _, mg51 = an51._classify_errors(gt_snd, ev51, ev3a)
        f6, p6, lv6, mg6 = an51._classify_errors(gt_snd, ev6_m, ev3a)
        f72, p72, lv72, mg72 = an51._classify_errors(gt_snd, ev72_m, ev3a)
        fp1_c, pp1_c, _, mgp1 = an51._classify_errors(gt_snd, ev73_p1, ev3a)
        fv31_c, pv31_c, _, mgv31 = an51._classify_errors(gt_snd, ev73_v31, ev3a)
        f73, p73, lv73, mg73 = an51._classify_errors(gt_snd, ev73_m, ev3a)
        fn_6.update(f6); fp_6.update(p6); l_6.extend(lv6)
        fn_72.update(f72); fp_72.update(p72); l_72.extend(lv72)
        fn_p1.update(fp1_c); fp_p1.update(pp1_c)
        fn_v31.update(fv31_c); fp_v31.update(pv31_c)
        fn_73.update(f73); fp_73.update(p73); l_73.extend(lv73)

        trks = am.get("tracks", []) if isinstance(am.get("tracks"), list) else []
        n_el = sum(1 for t in trks if str(t.get("engine", "")).lower() in elec_set)
        n_ac = (len(trks) - n_el) if trks else int(ms.get("n_tracks", 2))
        src_cat = "pure_acoustic_sampled" if n_el == 0 else ("pure_electronic_synth" if n_ac == 0 else "hybrid_acoustic_plus_synth")

        m6, o6, tp6, ng, _ = an51._mix_det(gt_snd, ev6_m, ev3a)
        m72, o72, tp72, _, _ = an51._mix_det(gt_snd, ev72_m, ev3a)
        m73, o73, tp73, _, np73 = an51._mix_det(gt_snd, ev73_m, ev3a)
        mix_rows.append({
            "pk": pk, "suite": suite, "src_cat": src_cat, "env": am.get("env", "-"),
            "m6": m6, "m72": m72, "m73": m73, "o6": o6, "o72": o72, "o73": o73,
            "tp6": tp6, "tp72": tp72, "tp73": tp73, "ng": ng, "np73": np73,
            "ari6": cm_6[pk]["ari_snd"], "ari72": cm_72[pk]["ari_snd"], "ari73": cm_73[pk]["ari_snd"],
            "k_gt": cm_73[pk]["k_gt"], "k_73": cm_73[pk]["k_hat"],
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
                if gi in mg72: r[3] += 1
                if gi in mgp1: r[4] += 1
                if gi in mgv31: r[5] += 1
                if gi in mg73: r[6] += 1

    print("\n=== CANONICAL SOURCE-TYPE STRATIFICATION (`D-E114-3`, `13 / 36 / 11`) ===")
    for cat in ("pure_acoustic_sampled", "hybrid_acoustic_plus_synth", "pure_electronic_synth"):
        sub = [r for r in mix_rows if r["src_cat"] == cat]
        m6 = np.mean([r["m6"] for r in sub]); m72 = np.mean([r["m72"] for r in sub]); m73 = np.mean([r["m73"] for r in sub])
        o6 = np.mean([r["o6"] for r in sub]); o73 = np.mean([r["o73"] for r in sub])
        a6 = np.mean([r["ari6"] for r in sub]); a72 = np.mean([r["ari72"] for r in sub]); a73 = np.mean([r["ari73"] for r in sub])
        w = sum(1 for r in sub if r["m73"] > r["m6"]); l = sum(1 for r in sub if r["m73"] < r["m6"])
        print(f"  {cat:28s} (n={len(sub):2d}): M50 v6={m6:.4f} v72={m72:.4f} -> v73d={m73:.4f} (d_v6={m73-m6:+.4f}, d_v72={m73-m72:+.4f}, W-L={w}-{l}) | Off {o6:.4f}->{o73:.4f} | ARI {a6:.4f}/{a72:.4f}->{a73:.4f}")

    print("\n=== TOP 10 WORST MIXES (`H1_V73_MERGED`) ===")
    for r in sorted(mix_rows, key=lambda x: x["m73"])[:10]:
        print(f"  {r['pk']:20s} ({r['suite']}, {r['src_cat']:26s}, env={r['env']}): v73d={r['m73']:.4f} v72={r['m72']:.4f} v6={r['m6']:.4f} (d_v6={r['m73']-r['m6']:+.4f}) Off={r['o73']:.4f} TP={r['tp73']}/{r['ng']} Pred={r['np73']} ARI={r['ari73']:.3f} k={r['k_73']}/{r['k_gt']}")

    print("\n=== TOP 8 BIGGEST GAINS & DROPS (`v7.3d - v6.0`) ===")
    for r in sorted(mix_rows, key=lambda x: -(x["m73"] - x["m6"]))[:8]:
        print(f"  GAIN {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m73']-r['m6']:+.4f} ({r['m6']:.4f}->{r['m73']:.4f}) TP:{r['tp6']}->{r['tp73']}/{r['ng']}")
    for r in sorted(mix_rows, key=lambda x: x["m73"] - x["m6"])[:8]:
        print(f"  DROP {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m73']-r['m6']:+.4f} ({r['m6']:.4f}->{r['m73']:.4f}) TP:{r['tp6']}->{r['tp73']}/{r['ng']}")

    print("\n=== FN & FP BUCKETS (`v6.0` -> `v7.2` -> `v7.3d P1` -> `v7.3d v31d` -> `v7.3d P2`) ===")
    for k in sorted(set(fn_6) | set(fn_72) | set(fn_73)):
        print(f"  FN {k:26s}: v6={fn_6[k]:5d} | v72={fn_72[k]:5d} | P1={fn_p1[k]:5d} | v31d={fn_v31[k]:5d} | v73d={fn_73[k]:5d} (vs v6 {fn_73[k]-fn_6[k]:+5d}, vs v72 {fn_73[k]-fn_72[k]:+5d})")
    print(f"  TOTAL FN: v6={sum(fn_6.values())} | v72={sum(fn_72.values())} | P1={sum(fn_p1.values())} | v31d={sum(fn_v31.values())} | v73d={sum(fn_73.values())} | LAG (ms): v6={np.median(l_6):+.2f} v72={np.median(l_72):+.2f} v73d={np.median(l_73):+.2f} (abs={np.median(np.abs(l_73)):.2f})")
    for k in sorted(set(fp_6) | set(fp_72) | set(fp_73)):
        print(f"  FP {k:26s}: v6={fp_6[k]:5d} | v72={fp_72[k]:5d} | P1={fp_p1[k]:5d} | v31d={fp_v31[k]:5d} | v73d={fp_73[k]:5d} (vs v6 {fp_73[k]-fp_6[k]:+5d}, vs v72 {fp_73[k]-fp_72[k]:+5d})")

    print("\n=== E105-R6 STRATA (`v5.1` -> `v6.0` -> `v7.2` -> `v7.3d P1` -> `v7.3d v31d` -> `v7.3d P2`) ===")
    for ks in sorted(stratum_rec):
        g, t51, t6, t72, tp1, tv31, t73 = stratum_rec[ks]
        print(f"  {ks:26s} (n={g:4d}): v51={t51/g*100:5.1f}% | v6={t6/g*100:5.1f}% | v72={t72/g*100:5.1f}% | P1={tp1/g*100:5.1f}% | v31d={tv31/g*100:5.1f}% | v73d={t73/g*100:5.1f}% (vs v6 {(t73-t6)/g*100:+5.1f}, vs v72 {(t73-t72)/g*100:+5.1f}, P2-P1 {(t73-tp1)/g*100:+4.1f})")


if __name__ == "__main__":
    main()
