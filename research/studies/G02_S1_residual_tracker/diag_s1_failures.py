#!/usr/bin/env python3
"""Read-only forensic attribution of `G02-S1` `dev_run_s1` (NO edits to observer, 0 blind reads)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

BRANCH = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch")
B1_JSON = BRANCH / "benchmarks" / "G02" / "step0b_b1_baseline" / "g02_b1_dev_baseline.json"
S1_JSON = BRANCH / "studies" / "G02_S1_residual_tracker" / "dev_run_s1" / "g02_s1_dev_results.json"
G01_S1_JSON = BRANCH / "studies" / "G02_S1_residual_tracker" / "dev_run_s1" / "g01_shield_results.json"
G01_B1_JSON = BRANCH / "studies" / "G01_S3_unified_tracker" / "dev_run_s3b" / "g01_s3_dev_results.json"

b1 = json.loads(B1_JSON.read_text(encoding="utf-8"))
s1 = json.loads(S1_JSON.read_text(encoding="utf-8"))
print("=== TIER A-G02 PER-ROW DELTA (S1 vs B1) ===")
b1_map = {r["excerpt_id"]: r for r in b1["tier_a_rows"]}
for r in s1["tier_a_rows"]:
    eid = r["excerpt_id"]
    br = b1_map[eid]
    print(
        f"{eid:36s} | Ora={r['s3a_oracle']['f1']:.3f} | "
        f"M50 {br['m50_f1']:.3f}->{r['m50_f1']:.3f} ({r['m50_f1']-br['m50_f1']:+.3f}) | "
        f"Off {br['off50_f1']:.3f}->{r['off50_f1']:.3f} ({r['off50_f1']-br['off50_f1']:+.3f}) | "
        f"Fr {br['fr100_f1']:.3f}->{r['fr100_f1']:.3f} | "
        f"ev {br['n_pred']:2d}->{r['n_pred']:2d}/{r['n_gt']:2d} | "
        f"rest {br['rest_fp']}/{br['rest_tot']}->{r['rest_fp']}/{r['rest_tot']} | {r.get('ctrl_diag', {})}"
    )

print("\n=== G01 SHIELD PER-ROW WORST REGRESSIONS ===")
g1s = json.loads(G01_S1_JSON.read_text(encoding="utf-8"))
g1b = json.loads(G01_B1_JSON.read_text(encoding="utf-8"))
g1b_map = {r["excerpt_id"]: r for r in g1b["s3_v1_results"]}
diffs = []
for r in g1s["tier_a_rows"]:
    br = g1b_map[r["excerpt_id"]]["s3b"]
    bm = br["mirex_50ms"]["f1"]
    dm = r["m50_f1"] - bm
    diffs.append((dm, r["excerpt_id"], bm, r["m50_f1"], br["n_pred_events"], r["n_pred"], r["n_gt"], r["rest_fp"]))
diffs.sort()
for dm, eid, bm, sm, bp, sp, ng, rf in diffs[:15]:
    print(f"  {eid:32s} M50 {bm:.3f}->{sm:.3f} ({dm:+.3f}) ev {bp:2d}->{sp:2d}/{ng:2d} rest={rf}")

# Instrument event-source attribution by printing actual events on 7 canonical failure excerpts
spec = importlib.util.spec_from_file_location("g02s1", str(BRANCH / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules["g02s1"] = mod
spec.loader.exec_module(mod)
bank48 = mod.MultiResParsevalBankS3(48000)
cal48 = mod.calibrate_s3_zero_shot(bank48)

ma = json.loads((BRANCH / "benchmarks" / "G02" / "tier_a_dev" / "manifest.json").read_text(encoding="utf-8"))
rec_map = {r["excerpt_id"]: r for r in ma["records"]}
print("\n=== ACTUAL EVENTS ON KEY G02-DEV DIAGNOSTIC ROWS ===")
for eid in ("M1_08_ctrl_2trk_mod_bed_only", "R0_06_trap_clack_and_tremolo", "M5_03_restrike_dry_250ms", "R0_01_scale_05x_3trk_plate", "M2_04_ctrl_hold_under_release", "M2_01_short_rel_under_pad", "M1_02_3trk_binaural_m12db"):
    # fuzzy match exact key
    matches = [k for k in rec_map if k.startswith(eid[:10])]
    if not matches:
        continue
    rk = matches[0]
    rec = rec_map[rk]
    wav = np.load(BRANCH / "benchmarks" / "G02" / "tier_a_dev" / rec["audio_relpath"], allow_pickle=False)
    ev, _ = mod.track_notes_g02s1(wav, bank48, cal48)
    print(f"\n[{rk}] GT={[(n['pitch_midi'], round(n['onset_s'],3), round(n['offset_s'],3)) for n in rec['notes']]}")
    print(f"  S1 ({len(ev)})={[(e['pitch_midi'], round(e['onset_s'],3), round(e['offset_s'],3)) for e in ev]}")

# Also check A5_01 and A5_12 from G01 dev
ma1 = json.loads((BRANCH / "benchmarks" / "G01" / "dev" / "manifest.json").read_text(encoding="utf-8"))
rm1 = {r["excerpt_id"]: r for r in ma1["records"]}
print("\n=== ACTUAL EVENTS ON KEY G01-DEV REGRESSIONS ===")
for pfx in ("A5_01", "A5_12", "A5_17", "A4_07", "A4_08"):
    rk = [k for k in rm1 if k.startswith(pfx)][0]
    rec = rm1[rk]
    wav = np.load(BRANCH / "benchmarks" / "G01" / "dev" / rec["audio_path"], allow_pickle=False)
    ev, _ = mod.track_notes_g02s1(wav, bank48, cal48)
    print(f"[{rk}] GT={[(n['pitch_midi'], round(n['onset_s'],3), round(n['offset_s'],3)) for n in rec['notes']]}")
    print(f"  S1 ({len(ev)})={[(e['pitch_midi'], round(e['onset_s'],3), round(e['offset_s'],3)) for e in ev]}")
