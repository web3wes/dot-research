#!/usr/bin/env python3
"""Read-only E104-A4 exhaustive report generator for `run_h1_v2/g06_h1_results.json`."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict


def main() -> int:
    res_p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "run_h1_v2" / "g06_h1_results.json"
    d: Dict[str, Any] = json.loads(res_p.read_text(encoding="utf-8"))

    print(f"=== G06-H1 RESULTS: {res_p} ===")
    print(
        f"wall={d['wall_s']}s (inf={d['wall_inference_s']}s) | n_shas={d['n_shas_verified']} pre==post={d['sha_pre_eq_post']} | "
        f"blind_v6={d['blind_v6_queries_opened']} audit_blk={d['audit_blocked_main']}/{d['audit_blocked_workers']} | "
        f"P8_inferred_TB={d['p8_total_inferred_tb_notes']}"
    )

    print("\n--- 1. DETECTION SUMMARY (all_60 / prior_42 / g06_18) ---")
    for a in ("B3_REF", "H1_V2_EMB", "H1_V2_MONLY"):
        s60 = d["det_tb"][a]["all_60"]
        s42 = d["det_tb"][a]["prior_42"]
        s18 = d["det_tb"][a]["g06_18"]
        print(
            f"{a:12s} | all60: M50={s60['m50_snd']:.4f} M100={s60['m100_snd']:.4f} M250={s60['m250_snd']:.4f} "
            f"Off50={s60['off50_snd']:.4f} Fr100={s60['fr100_snd']:.4f} TP={s60['total_tp50']}/{s60['total_gt']} Pred={s60['total_pred']}"
        )
        print(
            f"{'':12s} | pr42:  M50={s42['m50_snd']:.4f} Off50={s42['off50_snd']:.4f} Fr100={s42['fr100_snd']:.4f} | "
            f"g18: M50={s18['m50_snd']:.4f} Off50={s18['off50_snd']:.4f} Fr100={s18['fr100_snd']:.4f} TP={s18['total_tp50']}/{s18['total_gt']} Pred={s18['total_pred']}"
        )

    print("\n--- 2. PAIRED STATS vs B3_REF (E104-A1 significance test) ---")
    for a in ("H1_V2_EMB", "H1_V2_MONLY"):
        for sp in ("all_60", "g06_18"):
            ps = d["paired_vs_b3"][a][sp]
            print(
                f"{a:12s} {sp:6s} | "
                + " | ".join(f"{mk}: {ps[mk]['mean_diff']:+.4f} p1={ps[mk]['p1_t']} WTL={ps[mk]['wtl']}" for mk in ("m50_snd", "off50_snd", "fr100_snd"))
            )

    print("\n--- 3. BY SUITE (G01..G06) ---")
    for ss in ("G01", "G02", "G03", "G04", "G05", "G06"):
        b = d["det_tb"]["B3_REF"]["by_suite"][ss]
        h = d["det_tb"]["H1_V2_EMB"]["by_suite"][ss]
        print(
            f"  {ss}: B3 M50={b['m50_snd']:.4f} Off={b['off50_snd']:.4f} Fr={b['fr100_snd']:.4f} (P={b['total_pred']}/{b['total_gt']}) | "
            f"H1 M50={h['m50_snd']:.4f} ({h['m50_snd']-b['m50_snd']:+.4f}) Off={h['off50_snd']:.4f} Fr={h['fr100_snd']:.4f} (P={h['total_pred']}/{h['total_gt']})"
        )

    print("\n--- 4. BY REGISTER (E104-A4) ---")
    for rk in ("low_21_47", "mid_48_83", "high_84_108"):
        if rk in d["det_tb"]["B3_REF"]["by_register"]:
            b = d["det_tb"]["B3_REF"]["by_register"][rk]
            h = d["det_tb"]["H1_V2_EMB"]["by_register"][rk]
            print(
                f"  {rk:12s}: B3 M50={b['m50_snd']:.4f} Off={b['off50_snd']:.4f} (TP={b['total_tp50']}/{b['total_gt']} P={b['total_pred']}) | "
                f"H1 M50={h['m50_snd']:.4f} ({h['m50_snd']-b['m50_snd']:+.4f}) Off={h['off50_snd']:.4f} (TP={h['total_tp50']}/{h['total_gt']} P={h['total_pred']})"
            )

    print("\n--- 5. G06_18 SLICES (E104-A4) ---")
    for sk, bv in d["det_tb"]["B3_REF"]["g06_18_slices"].items():
        hv = d["det_tb"]["H1_V2_EMB"]["g06_18_slices"][sk]
        print(
            f"  {sk:14s}: B3 M50={bv['m50_snd']:.4f} Off={bv['off50_snd']:.4f} | "
            f"H1 M50={hv['m50_snd']:.4f} ({hv['m50_snd']-bv['m50_snd']:+.4f}) Off={hv['off50_snd']:.4f}"
        )

    print("\n--- 6. FULL SAFETY / CONTROL VECTOR det_ctrl (E104-A4) ---")
    for a in ("B3_REF", "H1_V2_EMB", "H1_V2_MONLY"):
        print(f"  {a}: {json.dumps(d['det_ctrl'][a])}")

    print("\n--- 7. TRACK CLUSTERING 1-FACTOR CONTRASTS (E104-A4) ---")
    for ca in ("B3_REF", "H1_V2_EMB", "H1_V2_S3XC2", "H1_V2_D15"):
        c60 = d["clust_tb"][ca]["all_60"]
        c42 = d["clust_tb"][ca]["prior_42"]
        c18 = d["clust_tb"][ca]["g06_18"]
        sl = d["clust_tb"][ca]["g06_18_slices"]
        hj = d["clust_tb"][ca]["hijack_metrics"]
        print(
            f"{ca:12s} | all60 ARI={c60['ari_snd']:.4f} ExK={c60['exact_k_n']}/60 k1={c60['k1_collapse_count']} "
            f"TrkF1={c60['track_f1_snd']:.4f} | pr42 ARI={c42['ari_snd']:.4f} | "
            f"g18 ARI={c18['ari_snd']:.4f} tight={sl['tight_pan']['ari_snd']:.4f} 4trk={sl['4trk']['ari_snd']:.4f} | hj={hj}"
        )
    print("  Paired ARI vs B3:", json.dumps(d["clust_paired"]))
    print(f"  Symmetry: dig={d['digital_silence_events']} r0_diff={d['r0_scale_max_note_diff']} r0_ari={d['r0_scale_clust_ari']} swap_diff={d['swap_max_note_diff']} swap_ari={d['swap_min_clust_ari']} drift={d['max_clust_note_drift']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
