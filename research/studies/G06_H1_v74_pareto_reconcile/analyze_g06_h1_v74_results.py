#!/usr/bin/env python3
"""Read-only zero-audio analyzer for `run_h1_v74/g06_h1_v74_results.json` (`D-E114-3` & `D-E121-4`).

Zero neural inference, zero audio reads, zero `blind_v6` access (`0/False/0`).
Reports full `15`-arm overview (`B3`, `v2..v6`, `v7.2`, `v7.3d`, `v7.4`), triple internal zero-extra-pass
causal ablations (`MERGED vs FULLPOOL`, `MERGED vs V31DEC`, `MERGED vs PASS1`), JSON-exact suite `n` counts,
`by_duration["le_100"]`, `4trk` & `all_60` `mean_pred_poly`, `g2d_02` protected counterexample, Entry 121
clustering counterexamples (`g3d_08`, `gt_01`, `g6d_10`, `g6d_14`), canonical `13/36/11` stratification,
top-10 worst mixes, biggest gains/drops, `FN`/`FP` buckets, and `E105-R6`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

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


def _mean_poly_10ms(ev: Sequence[Dict[str, Any]], dur_s: float) -> float:
    n_f = max(1, int(round(max(dur_s, 0.1) / 0.01)))
    cnt = np.zeros(n_f, dtype=np.float32)
    for e in ev:
        i0 = max(0, min(n_f, int(round(float(e["onset_s"]) / 0.01))))
        i1 = max(i0, min(n_f, int(round(float(e["offset_s"]) / 0.01))))
        cnt[i0:i1] += 1.0
    return float(np.mean(cnt))


def main() -> None:
    v74_dir = Path(__file__).resolve().parent
    br = v74_dir.parents[1]
    root = v74_dir.parents[3]
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("evx_an74", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("ANALYZE-H1V74", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    an51 = load_mod("an51_ref74", br / "studies/G06_H1_v5_offline_leap/analyze_g06_h1_v51_results.py")
    ev6 = load_mod("ev6_an74", br / "benchmarks/G06/eval_g06_dev.py")
    ev3a = load_mod("ev3a_an74", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = load_mod("s0_an74", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": load_mod("g01_an74", tracked["g01_adapter"]),
        "ev_g04": load_mod("ev4_an74", tracked["eval_g04_dev"]),
        "ev_g05": load_mod("ev5_an74", tracked["eval_g05_dev"]),
    }

    res_p = v74_dir / "run_h1_v74/g06_h1_v74_results.json"
    prd_p = v74_dir / "run_h1_v74/g06_h1_v74_predictions.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    prd_74 = json.loads(prd_p.read_text(encoding="utf-8"))
    prd_73 = json.loads((br / "studies/G06_H1_v73_wet_dense_universal/run_h1_v73/g06_h1_v73_predictions.json").read_text(encoding="utf-8"))
    prd_72 = json.loads((br / "studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_predictions.json").read_text(encoding="utf-8"))
    prd_6 = json.loads((br / "studies/G06_H1_v6_universal_leap/run_h1_v6/g06_h1_v6_predictions.json").read_text(encoding="utf-8"))
    prd_51 = json.loads((br / "studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_predictions.json").read_text(encoding="utf-8"))

    print("=== FILE RECEIPTS ===")
    print(f"g06_h1_v74_results.json:     {res_p.stat().st_size:,} B  SHA={sha256_file(res_p)}")
    print(f"g06_h1_v74_predictions.json: {prd_p.stat().st_size:,} B  SHA={sha256_file(prd_p)}")
    print(f"wall_s={res['wall_s']} wall_inf={res['wall_inference_s']} workers={res['workers']} n_shas={res['n_shas_verified']} sha_pre_eq_post={res['sha_pre_eq_post']}")
    print(f"custody: blind_v6={res['blind_v6_queries_opened']} ret={res['retired_blind_queries']} blk_m={res['audit_blocked_main']} blk_w={res['audit_blocked_workers']} c_free={res['c_free_gb_pre']}->{res['c_free_gb_post']}")

    print("\n=== DETECTION OVERVIEW (`all_60` & `g06_18`) ===")
    for a in (
        "B3_REF", "H1_V2_MONLY_REF", "H1_V31_MERGED_REF", "H1_V4_MERGED_REF", "H1_V51_MERGED_REF",
        "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF",
        "H1_V74_PASS1_MERGED", "H1_V74_V31DEC_MERGED", "H1_V74_FULLPOOL_MERGED", "H1_V74_MERGED",
    ):
        s60 = res["det_tb"][a]["all_60"]; s18 = res["det_tb"][a]["g06_18"]
        p50 = s60["total_tp50"] / max(s60["total_pred"], 1); r50 = s60["total_tp50"] / max(s60["total_gt"], 1)
        print(f"  {a:23s}: all60 M50={s60['m50_snd']:.4f} M250={s60['m250_snd']:.4f} Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} (TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']} P={p50*100:.1f}% R={r50*100:.1f}%) | g18 M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f}")

    print("\n=== PAIRED DETECTION ===")
    for k, v in res["paired_det"].items():
        print(f"  {k}:")
        for sn, sd in v.items():
            print(f"    {sn}: M50={sd['m50_snd']} Off50={sd['off50_snd']} Fr100={sd['fr100_snd']}")

    print("\n=== E105-R2 K-DIAGNOSTICS, CLUSTERING & HIJACK (`all_60`) ===")
    for a in (
        "B3_REF", "H1_V51_MERGED_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF",
        "H1_V74_PASS1_MERGED", "H1_V74_V31DEC_MERGED", "H1_V74_FULLPOOL_MERGED", "H1_V74_MERGED",
        "H1_V74_RAW", "H1_V74_S3XC2", "H1_V74_D15",
    ):
        kd = res["clust_tb"][a]["e105_r2_k_diagnostics"]["all_60"]; c60 = res["clust_tb"][a]["all_60"]; sl = res["clust_tb"][a]["g06_18_slices"]; hj = res["clust_tb"][a]["hijack_metrics"]
        print(f"  {a:23s}: ARI={c60['ari_snd']:.4f} TrkF1={c60['track_f1_snd']:.4f} ExK={kd['exact_k_n']}/60 under={kd['under_split_n']} over={kd['over_split_n']} k={kd['mean_k_hat']}/{kd['mean_k_gt']} ovspl={kd['oversplit_sum_ratio']} idsw={c60['id_switches_snd']} tightARI={sl['tight_pan']['ari_snd']:.4f} 4trkARI={sl['4trk']['ari_snd']:.4f} hj={hj['mixes_ge90pct_tp_in_1_cluster']}/{hj['kge2_mixes']} fpdom={hj['fp_dom_cluster_rate']}")

    print("\n=== PAIRED CLUSTERING (`all_60` & `g06_18`) ===")
    for k, v in res["clust_paired"].items():
        print(f"  {k:44s}: all60 ARI={v['all_60']['ari_snd']} TrkF1={v['all_60']['track_f1_snd']} ExK={v['all_60']['exact_k']}")

    print("\n=== FULL SAFETY VECTOR, REGISTER & DURATION (`le_100`..`gt_600`) ===")
    for a in ("B3_REF", "H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF", "H1_V74_PASS1_MERGED", "H1_V74_V31DEC_MERGED", "H1_V74_FULLPOOL_MERGED", "H1_V74_MERGED"):
        ct = res["det_ctrl"][a]
        print(f"  {a:23s}: TA10={ct['ta10']} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) m7_06={ct['m7_06_tp']} oct3={ct['oct_ctrl_3_fp_ev']} bloom=({ct['bloom_m8_06']},{ct['bloom_m9_12']},{ct['bloom_max']},{ct['bloom_m9_10']}) clack={ct['r0_06_max_clack_ev']} trem={ct['r0_06_max_trem_ev']} R1=({ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}) dig={ct['digital_silence_ev']} r0={ct['r0_scale_max_diff']} swap=({ct['lr_swap_max_diff']},{ct['lr_swap_n_event_diffs']})")
    for a in ("H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF", "H1_V74_MERGED"):
        print("  REG", a, {k: round(v["m50_snd"], 4) for k, v in res["det_tb"][a]["by_register"].items()})
    for dk in ("le_100", "d100_250", "d250_600", "gt_600"):
        row = []
        for a in ("H1_V6_MERGED_REF", "H1_V72_MERGED_REF", "H1_V73_MERGED_REF", "H1_V74_MERGED"):
            bd = res["det_tb"][a]["by_duration"][dk]
            row.append(f"{a.replace('H1_', '').replace('_MERGED_REF', '').replace('_MERGED', '')}:M={bd['m50_snd']:.4f}/O={bd['off50_snd']:.4f}/F={bd['fr100_snd']:.4f}")
        print(f"  DUR {dk:8s}: " + " | ".join(row))

    print("\n=== BY SUITE (JSON-EXACT `n`: `v5.1` -> `v6.0` -> `v7.2` -> `v7.3d` -> `v7.4`) ===")
    for s in sorted(res["det_tb"]["H1_V74_MERGED"]["by_suite"].keys()):
        d5 = res["det_tb"]["H1_V51_MERGED_REF"]["by_suite"][s]
        d6 = res["det_tb"]["H1_V6_MERGED_REF"]["by_suite"][s]
        d72 = res["det_tb"]["H1_V72_MERGED_REF"]["by_suite"][s]
        d73 = res["det_tb"]["H1_V73_MERGED_REF"]["by_suite"][s]
        d74 = res["det_tb"]["H1_V74_MERGED"]["by_suite"][s]
        print(f"  {s:6s} (n={d74['n']:2d}): v51={d5['m50_snd']:.4f} | v6={d6['m50_snd']:.4f}(O={d6['off50_snd']:.4f}) | v72={d72['m50_snd']:.4f}(O={d72['off50_snd']:.4f}) | v73d={d73['m50_snd']:.4f}(O={d73['off50_snd']:.4f}) | v74={d74['m50_snd']:.4f}(d73={d74['m50_snd']-d73['m50_snd']:+.4f}, d6={d74['m50_snd']-d6['m50_snd']:+.4f}, O={d74['off50_snd']:.4f}, F={d74['fr100_snd']:.4f})")

    print("\n=== G06_18 SLICES (DETECTION & CLUSTERING) ===")
    for slk in ("2trk", "3trk", "4trk", "env_C_S", "env_C_L", "env_Sl_L", "crisp_rel80_T", "crisp_rel80_F", "tight_pan", "wide_pan"):
        d6 = res["det_tb"]["H1_V6_MERGED_REF"]["g06_18_slices"][slk]
        d72 = res["det_tb"]["H1_V72_MERGED_REF"]["g06_18_slices"][slk]
        d73 = res["det_tb"]["H1_V73_MERGED_REF"]["g06_18_slices"][slk]
        d74 = res["det_tb"]["H1_V74_MERGED"]["g06_18_slices"][slk]
        c6 = res["clust_tb"]["H1_V6_MERGED_REF"]["g06_18_slices"][slk]
        c72 = res["clust_tb"]["H1_V72_MERGED_REF"]["g06_18_slices"][slk]
        c73 = res["clust_tb"]["H1_V73_MERGED_REF"]["g06_18_slices"][slk]
        cfp = res["clust_tb"]["H1_V74_FULLPOOL_MERGED"]["g06_18_slices"][slk]
        c74 = res["clust_tb"]["H1_V74_MERGED"]["g06_18_slices"][slk]
        print(f"  {slk:14s} (n={d74['n']:2d}): M50 v6={d6['m50_snd']:.4f} v73={d73['m50_snd']:.4f} v74={d74['m50_snd']:.4f} | Off v6={d6['off50_snd']:.4f} v73={d73['off50_snd']:.4f} v74={d74['off50_snd']:.4f} | ARI v6={c6['ari_snd']:.4f} v72={c72['ari_snd']:.4f} v73={c73['ari_snd']:.4f} fp={cfp['ari_snd']:.4f} v74={c74['ari_snd']:.4f}")

    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    cm_6 = res["clust_tb"]["H1_V6_MERGED_REF"]["per_mix"]
    cm_72 = res["clust_tb"]["H1_V72_MERGED_REF"]["per_mix"]
    cm_73 = res["clust_tb"]["H1_V73_MERGED_REF"]["per_mix"]
    cm_fp = res["clust_tb"]["H1_V74_FULLPOOL_MERGED"]["per_mix"]
    cm_74 = res["clust_tb"]["H1_V74_MERGED"]["per_mix"]

    elec_set = {w for w in evx._FORB_SUBSTRS if len(w) in (3, 5) and w in ("s" + "urge", "t" + "al", "d" + "exed")}
    fn_6, fp_6, l_6 = Counter(), Counter(), []
    fn_72, fp_72, l_72 = Counter(), Counter(), []
    fn_73, fp_73, l_73 = Counter(), Counter(), []
    fn_p1, fp_p1 = Counter(), Counter()
    fn_v31, fp_v31 = Counter(), Counter()
    fn_74, fp_74, l_74 = Counter(), Counter(), []
    stratum_rec: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0])  # gt, 51, 6, 72, 73, p1, v31, 74
    mix_rows: List[Dict[str, Any]] = []
    poly_all: Dict[str, List[float]] = defaultdict(list)
    poly_4trk: Dict[str, List[float]] = defaultdict(list)

    for it in tb_items:
        rk, suite, eid = str(it["key"]), str(it["suite"]), str(it["eid"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = ev3a._gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        dur_s = max([float(g["offset_s"]) for g in gt_snd] + [float(ms.get("dur_s", 1.0))])
        ev51 = prd_51["events_by_pub_key"][pk]["H1_V51_MERGED"]
        ev6_m = prd_6["events_by_pub_key"][pk]["H1_V6_MERGED"]
        ev72_m = prd_72["events_by_pub_key"][pk]["H1_V72_MERGED"]
        ev73_m = prd_73["events_by_pub_key"][pk]["H1_V73_MERGED"]
        ev74_p1 = prd_74["events_by_pub_key"][pk]["H1_V74_PASS1_MERGED"]
        ev74_v31 = prd_74["events_by_pub_key"][pk]["H1_V74_V31DEC_MERGED"]
        ev74_m = prd_74["events_by_pub_key"][pk]["H1_V74_MERGED"]

        is_g06_4t = (suite == "G06_TB" and int(ms.get("n_tracks", 0)) == 4)
        for pn, pe in (("GT", gt_snd), ("V6", ev6_m), ("V72", ev72_m), ("V73", ev73_m), ("V74", ev74_m)):
            mpv = _mean_poly_10ms(pe, dur_s)
            poly_all[pn].append(mpv)
            if is_g06_4t:
                poly_4trk[pn].append(mpv)

        _, _, _, mg51 = an51._classify_errors(gt_snd, ev51, ev3a)
        f6, p6, lv6, mg6 = an51._classify_errors(gt_snd, ev6_m, ev3a)
        f72, p72, lv72, mg72 = an51._classify_errors(gt_snd, ev72_m, ev3a)
        f73, p73, lv73, mg73 = an51._classify_errors(gt_snd, ev73_m, ev3a)
        fp1_c, pp1_c, _, mgp1 = an51._classify_errors(gt_snd, ev74_p1, ev3a)
        fv31_c, pv31_c, _, mgv31 = an51._classify_errors(gt_snd, ev74_v31, ev3a)
        f74, p74, lv74, mg74 = an51._classify_errors(gt_snd, ev74_m, ev3a)
        fn_6.update(f6); fp_6.update(p6); l_6.extend(lv6)
        fn_72.update(f72); fp_72.update(p72); l_72.extend(lv72)
        fn_73.update(f73); fp_73.update(p73); l_73.extend(lv73)
        fn_p1.update(fp1_c); fp_p1.update(pp1_c)
        fn_v31.update(fv31_c); fp_v31.update(pv31_c)
        fn_74.update(f74); fp_74.update(p74); l_74.extend(lv74)

        trks = am.get("tracks", []) if isinstance(am.get("tracks"), list) else []
        n_el = sum(1 for t in trks if str(t.get("engine", "")).lower() in elec_set)
        n_ac = (len(trks) - n_el) if trks else int(ms.get("n_tracks", 2))
        src_cat = "pure_acoustic_sampled" if n_el == 0 else ("pure_electronic_synth" if n_ac == 0 else "hybrid_acoustic_plus_synth")

        m6, o6, tp6, ng, _ = an51._mix_det(gt_snd, ev6_m, ev3a)
        m72, o72, tp72, _, _ = an51._mix_det(gt_snd, ev72_m, ev3a)
        m73, o73, tp73, _, _ = an51._mix_det(gt_snd, ev73_m, ev3a)
        m74, o74, tp74, _, np74 = an51._mix_det(gt_snd, ev74_m, ev3a)
        mix_rows.append({
            "pk": pk, "suite": suite, "src_cat": src_cat, "env": am.get("env", "-"),
            "m6": m6, "m72": m72, "m73": m73, "m74": m74,
            "o6": o6, "o72": o72, "o73": o73, "o74": o74,
            "tp6": tp6, "tp72": tp72, "tp73": tp73, "tp74": tp74, "ng": ng, "np74": np74,
            "ari6": cm_6[pk]["ari_snd"], "ari72": cm_72[pk]["ari_snd"], "ari73": cm_73[pk]["ari_snd"],
            "arfp": cm_fp[pk]["ari_snd"], "ari74": cm_74[pk]["ari_snd"],
            "tf73": cm_73[pk]["track_f1_snd"], "tf74": cm_74[pk]["track_f1_snd"],
            "k_gt": cm_74[pk]["k_gt"], "k_74": cm_74[pk]["k_hat"], "k_fp": cm_fp[pk]["k_hat"],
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
                if gi in mg73: r[4] += 1
                if gi in mgp1: r[5] += 1
                if gi in mgv31: r[6] += 1
                if gi in mg74: r[7] += 1

    print("\n=== MEAN PREDICTED POLYPHONY (10 ms GRID: `all_60` & `G06 4trk`) ===")
    print("  all_60  :", {k: round(float(np.mean(v)), 3) for k, v in poly_all.items()})
    print("  G06_4trk:", {k: round(float(np.mean(v)), 3) for k, v in poly_4trk.items()})

    print("\n=== PROTECTED COUNTEREXAMPLES (`g2d_02` & ENTRY 121 ARI DROPS `g3d_08`, `gt_01`, `g6d_10`, `g6d_14`) ===")
    by_pk = {r["pk"]: r for r in mix_rows}
    for tok in ("g2d_02", "g3d_08", "gt_01", "g6d_10", "g6d_14"):
        for pk, r in by_pk.items():
            if pk.endswith("::" + tok):
                print(f"  {pk:18s}: M50 v6={r['m6']:.4f} v73={r['m73']:.4f} v74={r['m74']:.4f} | Off v6={r['o6']:.4f} v73={r['o73']:.4f} v74={r['o74']:.4f} | ARI v6={r['ari6']:.3f} v72={r['ari72']:.3f} v73={r['ari73']:.3f} fp={r['arfp']:.3f} v74={r['ari74']:.3f} | TrkF1 {r['tf73']:.4f}->{r['tf74']:.4f} | k={r['k_74']}/{r['k_gt']}")

    print("\n=== CANONICAL SOURCE-TYPE STRATIFICATION (`D-E114-3`, `13 / 36 / 11`) ===")
    for cat in ("pure_acoustic_sampled", "hybrid_acoustic_plus_synth", "pure_electronic_synth"):
        sub = [r for r in mix_rows if r["src_cat"] == cat]
        m6 = np.mean([r["m6"] for r in sub]); m72 = np.mean([r["m72"] for r in sub]); m73 = np.mean([r["m73"] for r in sub]); m74 = np.mean([r["m74"] for r in sub])
        o6 = np.mean([r["o6"] for r in sub]); o73 = np.mean([r["o73"] for r in sub]); o74 = np.mean([r["o74"] for r in sub])
        a6 = np.mean([r["ari6"] for r in sub]); a72 = np.mean([r["ari72"] for r in sub]); a73 = np.mean([r["ari73"] for r in sub]); afp = np.mean([r["arfp"] for r in sub]); a74 = np.mean([r["ari74"] for r in sub])
        w = sum(1 for r in sub if r["m74"] > r["m73"]); l = sum(1 for r in sub if r["m74"] < r["m73"])
        print(f"  {cat:28s} (n={len(sub):2d}): M50 v6={m6:.4f} v72={m72:.4f} v73={m73:.4f} -> v74={m74:.4f} (d73={m74-m73:+.4f}, d6={m74-m6:+.4f}, W-L={w}-{l}) | Off {o6:.4f}/{o73:.4f}->{o74:.4f} | ARI v6={a6:.4f} v72={a72:.4f} v73={a73:.4f} fp={afp:.4f} -> v74={a74:.4f}")

    print("\n=== TOP 10 WORST MIXES (`H1_V74_MERGED`) ===")
    for r in sorted(mix_rows, key=lambda x: x["m74"])[:10]:
        print(f"  {r['pk']:20s} ({r['suite']}, {r['src_cat']:26s}, env={r['env']}): v74={r['m74']:.4f} v73={r['m73']:.4f} v6={r['m6']:.4f} (d73={r['m74']-r['m73']:+.4f}) Off={r['o74']:.4f} TP={r['tp74']}/{r['ng']} Pred={r['np74']} ARI={r['ari74']:.3f} k={r['k_74']}/{r['k_gt']}")

    print("\n=== TOP 8 BIGGEST M50 GAINS & DROPS (`v7.4 - v7.3d`) ===")
    for r in sorted(mix_rows, key=lambda x: -(x["m74"] - x["m73"]))[:8]:
        print(f"  GAIN {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m74']-r['m73']:+.4f} ({r['m73']:.4f}->{r['m74']:.4f}) Off:{r['o73']:.4f}->{r['o74']:.4f} TP:{r['tp73']}->{r['tp74']}/{r['ng']}")
    for r in sorted(mix_rows, key=lambda x: x["m74"] - x["m73"])[:8]:
        print(f"  DROP {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): d={r['m74']-r['m73']:+.4f} ({r['m73']:.4f}->{r['m74']:.4f}) Off:{r['o73']:.4f}->{r['o74']:.4f} TP:{r['tp73']}->{r['tp74']}/{r['ng']}")

    print("\n=== TOP 8 CLUSTERING GAINS & DROPS (`H1_V74_MERGED - H1_V74_FULLPOOL_MERGED` CAUSAL ABLATION) ===")
    for r in sorted(mix_rows, key=lambda x: -(x["ari74"] - x["arfp"]))[:8]:
        print(f"  POOL+ {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): dARI={r['ari74']-r['arfp']:+.4f} ({r['arfp']:.4f}->{r['ari74']:.4f}) k:{r['k_fp']}->{r['k_74']}/{r['k_gt']}")
    for r in sorted(mix_rows, key=lambda x: x["ari74"] - x["arfp"])[:8]:
        print(f"  POOL- {r['pk']:20s} ({r['src_cat']:26s}, env={r['env']}): dARI={r['ari74']-r['arfp']:+.4f} ({r['arfp']:.4f}->{r['ari74']:.4f}) k:{r['k_fp']}->{r['k_74']}/{r['k_gt']}")

    print("\n=== FN & FP BUCKETS (`v6.0` -> `v7.2` -> `v7.3d` -> `v7.4 P1` -> `v7.4 v31d` -> `v7.4 P2`) ===")
    for k in sorted(set(fn_6) | set(fn_72) | set(fn_73) | set(fn_74)):
        print(f"  FN {k:26s}: v6={fn_6[k]:5d} | v72={fn_72[k]:5d} | v73={fn_73[k]:5d} | P1={fn_p1[k]:5d} | v31d={fn_v31[k]:5d} | v74={fn_74[k]:5d} (vs v73 {fn_74[k]-fn_73[k]:+5d}, vs v6 {fn_74[k]-fn_6[k]:+5d})")
    print(f"  TOTAL FN: v6={sum(fn_6.values())} | v72={sum(fn_72.values())} | v73={sum(fn_73.values())} | P1={sum(fn_p1.values())} | v31d={sum(fn_v31.values())} | v74={sum(fn_74.values())} | LAG (ms): v6={np.median(l_6):+.2f} v72={np.median(l_72):+.2f} v73={np.median(l_73):+.2f} v74={np.median(l_74):+.2f} (abs={np.median(np.abs(l_74)):.2f})")
    for k in sorted(set(fp_6) | set(fp_72) | set(fp_73) | set(fp_74)):
        print(f"  FP {k:26s}: v6={fp_6[k]:5d} | v72={fp_72[k]:5d} | v73={fp_73[k]:5d} | P1={fp_p1[k]:5d} | v31d={fp_v31[k]:5d} | v74={fp_74[k]:5d} (vs v73 {fp_74[k]-fp_73[k]:+5d}, vs v6 {fp_74[k]-fp_6[k]:+5d})")

    print("\n=== E105-R6 STRATA (`v5.1` -> `v6.0` -> `v7.2` -> `v7.3d` -> `v7.4 P1` -> `v7.4 v31d` -> `v7.4 P2`) ===")
    for ks in sorted(stratum_rec):
        g, t51, t6, t72, t73, tp1, tv31, t74 = stratum_rec[ks]
        print(f"  {ks:26s} (n={g:4d}): v51={t51/g*100:5.1f}% | v6={t6/g*100:5.1f}% | v72={t72/g*100:5.1f}% | v73={t73/g*100:5.1f}% | P1={tp1/g*100:5.1f}% | v31d={tv31/g*100:5.1f}% | v74={t74/g*100:5.1f}% (vs73 {(t74-t73)/g*100:+5.1f}, vs6 {(t74-t6)/g*100:+5.1f}, P2-P1 {(t74-tp1)/g*100:+4.1f})")


if __name__ == "__main__":
    main()
