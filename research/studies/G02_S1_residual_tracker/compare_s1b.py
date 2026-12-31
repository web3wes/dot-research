#!/usr/bin/env python3
"""Read-only `B1` vs `S1` vs `S1b` summary printer (no audio reads, 0 blind reads)."""
import json
from pathlib import Path

BR = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch")
b = json.loads((BR / "benchmarks/G02/step0b_b1_baseline/g02_b1_dev_baseline.json").read_text(encoding="utf-8"))
s1 = json.loads((BR / "studies/G02_S1_residual_tracker/dev_run_s1/g02_s1_dev_results.json").read_text(encoding="utf-8"))
s2 = json.loads((BR / "studies/G02_S1_residual_tracker/dev_run_s1b/g02_s1b_dev_results.json").read_text(encoding="utf-8"))

print("=== TIER B-G02 (B1 -> S1 -> S1b) ===")
bm = {r["slug"]: r for r in b["tier_b_rows"]}
s1m = {r["slug"]: r for r in s1["tier_b_rows"]}
for r in s2["tier_b_rows"]:
    sl = r["slug"]
    print(
        f"{sl:38s} atk={r['median_attack_lag_ms']:5.1f} rel={r['median_release_lag_ms']:5.1f} | "
        f"M50 {bm[sl]['m50_f1']:.3f}->{s1m[sl]['m50_f1']:.3f}->{r['m50_f1']:.3f} | "
        f"M100 {bm[sl]['m100_f1']:.3f}->{r['m100_f1']:.3f} (d={r['m100_f1']-r['m50_f1']:+.3f}) | "
        f"Off {bm[sl]['off50_f1']:.3f}->{r['off50_f1']:.3f} | "
        f"Fr {bm[sl]['fr100_f1']:.3f}->{r['fr100_f1']:.3f} | "
        f"ev {bm[sl]['n_pred']}->{r['n_pred']}/{r['n_gt']}"
    )

print("\n=== TIER A-G02 (M1, M2, M5, R0) ===")
bam = {r["excerpt_id"]: r for r in b["tier_a_rows"]}
s1am = {r["excerpt_id"]: r for r in s1["tier_a_rows"]}
for r in s2["tier_a_rows"]:
    if r["tier"] not in ("M1", "M2", "M5", "R0"):
        continue
    eid = r["excerpt_id"]
    print(
        f"{eid:36s} Ora={r['s3a_oracle']['f1']:.3f} | "
        f"M50 {bam[eid]['m50_f1']:.3f}->{s1am[eid]['m50_f1']:.3f}->{r['m50_f1']:.3f} (M100 {r['m100_f1']:.3f}) | "
        f"Off {bam[eid]['off50_f1']:.3f}->{r['off50_f1']:.3f} | "
        f"Fr {bam[eid]['fr100_f1']:.3f}->{r['fr100_f1']:.3f} | "
        f"ev {bam[eid]['n_pred']:2d}->{r['n_pred']:2d}/{r['n_gt']:2d}"
    )

print("\n=== G01 SHIELD PER-ROW DELTA (S1b vs B1, |d| >= 0.05) ===")
g1b = json.loads((BR / "studies/G01_S3_unified_tracker/dev_run_s3b/g01_s3_dev_results.json").read_text(encoding="utf-8"))
g1s = json.loads((BR / "studies/G02_S1_residual_tracker/dev_run_s1b/g01_shield_results.json").read_text(encoding="utf-8"))
g1bm = {r["excerpt_id"]: r["s3b"] for r in g1b["s3_v1_results"]}
rows = []
for r in g1s["tier_a_rows"]:
    br = g1bm[r["excerpt_id"]]
    dm = r["m50_f1"] - br["mirex_50ms"]["f1"]
    do = r["off50_f1"] - br["mirex_50ms_off"]["f1"]
    if abs(dm) >= 0.05 or abs(do) >= 0.10:
        rows.append((dm, r["excerpt_id"], br["mirex_50ms"]["f1"], r["m50_f1"], br["mirex_50ms_off"]["f1"], r["off50_f1"], br["n_pred_events"], r["n_pred"], r["n_gt"]))
rows.sort()
for dm, eid, bm50, sm50, bo, so, bp, sp, ng in rows:
    print(f"  {eid:30s} M50 {bm50:.3f}->{sm50:.3f} ({dm:+.3f}) | Off {bo:.3f}->{so:.3f} | ev {bp}->{sp}/{ng}")

print("\n=== G01 TIER B (B1 -> S1b) ===")
g1tbm = {r["slug"]: r for r in g1b["s3_tier_b"]}
for r in g1s["tier_b_shield"]:
    sl = r["slug"]
    br = g1tbm[sl]
    print(f"  {sl:30s} M50 {br['s3b_mirex50_f1']:.4f}->{r['m50_f1']:.4f} | Off {r['off50_f1']:.4f} | Fr {br['s3b_frame100_f1']:.4f}->{r['fr100_f1']:.4f} | ev {br['s3b_n_pred']}->{r['n_pred']}/{r['n_gt']}")
