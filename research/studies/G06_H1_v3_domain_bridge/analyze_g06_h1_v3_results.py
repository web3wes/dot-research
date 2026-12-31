#!/usr/bin/env python3
"""Read-only E106-A3 analyzer for frozen `run_h1_v3/g06_h1_v3_results.json` & `g06_h1_v3_predictions.json`.

Zero neural inference, zero audio reads, zero `blind_v6` access (`0/False/0`).
Computes every Entry 106 Amendment A3 table:
- Paired stats vs BOTH `B3_REF` and `H1_V2_MONLY_REF`
- `E105-R6` targeted vs untargeted strata side by side (`v2` vs `v3`)
- Exact FN/FP bucket decomposition (`v2` vs `v3`) exposing the exact source of the `+4,996` extra predictions
- Full `E105-R2` `K` diagnostics & `MERGED vs RAW` paired contrast
- Full safety vector & exact Director prediction grading values (`D-G06H1V3-P1..P3`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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


def _classify_errors(
    gt: Sequence[Mapping[str, Any]],
    pred: Sequence[Mapping[str, Any]],
    ev3a: Any,
) -> Tuple[Counter, Counter, List[float], Set[int]]:
    gt_m = [{"pitch_midi": int(g["pitch_midi"]), "onset_s": float(g["onset_s"]), "offset_s": float(g["offset_s"])} for g in gt]
    pr_m = [{"pitch_midi": int(p["pitch_midi"]), "onset_s": float(p["onset_s"]), "offset_s": float(p["offset_s"])} for p in pred]
    pairs = ev3a._match_pairs_mirex(gt_m, pr_m, 0.050)
    mg = {gi for gi, _ in pairs}
    mp = {pi for _, pi in pairs}
    lags = [(pr_m[pi]["onset_s"] - gt_m[gi]["onset_s"]) * 1000.0 for gi, pi in pairs]

    # Match unmatched same-pitch timing errors (50-250ms, 250-750ms) greedily
    fn_b: Counter = Counter()
    fp_b: Counter = Counter()
    rem_g = [i for i in range(len(gt_m)) if i not in mg]
    rem_p = [i for i in range(len(pr_m)) if i not in mp]

    # Timing pairings (same pitch, |dt| <= 0.750)
    tcands = []
    for gi in rem_g:
        for pi in rem_p:
            if gt_m[gi]["pitch_midi"] == pr_m[pi]["pitch_midi"]:
                dt = pr_m[pi]["onset_s"] - gt_m[gi]["onset_s"]
                if abs(dt) <= 0.750:
                    tcands.append((abs(dt), dt, gi, pi))
    tcands.sort(key=lambda x: x[0])
    ug_t, up_t = set(), set()
    for adt, dt, gi, pi in tcands:
        if gi in ug_t or pi in up_t:
            continue
        ug_t.add(gi)
        up_t.add(pi)
        if dt > 0.250:
            fn_b["fn_timing_late_250_750"] += 1
            fp_b["fp_timing_late_250_750"] += 1
        elif dt > 0.050:
            fn_b["fn_timing_late_50_250"] += 1
            fp_b["fp_timing_late_50_250"] += 1
        elif dt < -0.250:
            fn_b["fn_timing_early_250_750"] += 1
            fp_b["fp_timing_early_250_750"] += 1
        else:
            fn_b["fn_timing_early_50_250"] += 1
            fp_b["fp_timing_early_50_250"] += 1

    # Remaining FNs
    for gi in rem_g:
        if gi in ug_t:
            continue
        g = gt_m[gi]
        gp, gon = g["pitch_midi"], g["onset_s"]
        if any(p["pitch_midi"] == gp and p["onset_s"] < gon - 0.050 and p["offset_s"] >= gon - 0.030 for p in pr_m):
            fn_b["fn_sustain_glue"] += 1
        elif any(abs(p["pitch_midi"] - gp) == 12 and abs(p["onset_s"] - gon) <= 0.100 for p in pr_m):
            fn_b["fn_octave_pm12"] += 1
        elif any(abs(p["pitch_midi"] - gp) == 1 and abs(p["onset_s"] - gon) <= 0.100 for p in pr_m):
            fn_b["fn_semitone_pm1"] += 1
        else:
            fn_b["fn_truly_absent"] += 1

    # Remaining FPs
    harm_ivs = {-12, 12, 19, 24, 28, 31, 34, 36}
    for pi in rem_p:
        if pi in up_t:
            continue
        p = pr_m[pi]
        pp, pon = p["pitch_midi"], p["onset_s"]
        # Check same-pitch active GT (retrigger inside held note)
        if any(g["pitch_midi"] == pp and g["onset_s"] + 0.050 < pon < g["offset_s"] - 0.010 for g in gt_m):
            fp_b["fp_same_pitch_retrigger"] += 1
        # Check reverb tail echo (0..2.0 s after GT same-pitch offset)
        elif any(g["pitch_midi"] == pp and g["offset_s"] - 0.010 <= pon <= g["offset_s"] + 2.000 for g in gt_m):
            fp_b["fp_reverb_tail_echo"] += 1
        # Check harmonic ghost relative to any active GT note (`onset - 0.06 <= pon <= offset + 0.15`)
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


def main() -> None:
    v3_dir = Path(__file__).resolve().parent
    br = v3_dir.parents[1]
    root = v3_dir.parents[3]
    s3x_dir = br / "studies/G06_S3X_coupled_precision_clust"
    evx = load_mod("evx_an3", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("ANALYZE-H1V3", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    ev6 = load_mod("ev6_an3", br / "benchmarks/G06/eval_g06_dev.py")
    ev3a = load_mod("ev3a_an3", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = load_mod("s0_an3", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": load_mod("g01_an3", tracked["g01_adapter"]),
        "ev_g04": load_mod("ev4_an3", tracked["eval_g04_dev"]),
        "ev_g05": load_mod("ev5_an3", tracked["eval_g05_dev"]),
    }

    res_p = v3_dir / "run_h1_v3/g06_h1_v3_results.json"
    prd_p = v3_dir / "run_h1_v3/g06_h1_v3_predictions.json"
    v2_prd_p = br / "studies/G06_H1_joint_scene/run_h1_v2/g06_h1_predictions.json"

    res = json.loads(res_p.read_text(encoding="utf-8"))
    prd_v3 = json.loads(prd_p.read_text(encoding="utf-8"))
    prd_v2 = json.loads(v2_prd_p.read_text(encoding="utf-8"))

    print("=== FILE RECEIPTS ===")
    print(f"g06_h1_v3_results.json:     {res_p.stat().st_size:,} B  SHA={sha256_file(res_p)}")
    print(f"g06_h1_v3_predictions.json: {prd_p.stat().st_size:,} B  SHA={sha256_file(prd_p)}")
    print(f"wall_s={res['wall_s']} wall_inf={res['wall_inference_s']} workers={res['workers']} n_shas={res['n_shas_verified']} sha_pre_eq_post={res['sha_pre_eq_post']}")
    print(f"custody: blind_v6={res['blind_v6_queries_opened']} ret={res['retired_blind_queries']} blk_m={res['audit_blocked_main']} blk_w={res['audit_blocked_workers']}")

    print("\n=== PAIRED DETECTION (`H1_V3_MERGED` vs `B3_REF` & `H1_V2_MONLY_REF`) ===")
    for k, v in res["paired_det"].items():
        print(f"  {k}:")
        for sn, sd in v.items():
            print(f"    {sn}: M50={sd['m50_snd']} Off50={sd['off50_snd']} Fr100={sd['fr100_snd']}")

    print("\n=== PAIRED CLUSTERING (`E105-R2` `MERGED vs RAW` & refs) ===")
    for k in ("H1_V3_MERGED_vs_H1_V3_RAW", "H1_V3_MERGED_vs_H1_V2_MONLY_REF", "H1_V3_MERGED_vs_B3_REF", "H1_V3_MERGED_vs_H1_V3_S3XC2"):
        v = res["clust_paired"][k]
        print(f"  {k}: all60 ARI={v['all_60']['ari_snd']} TrkF1={v['all_60']['track_f1_snd']} ExK={v['all_60']['exact_k']} absK={v['all_60']['abs_k_err']}")

    print("\n=== E105-R2 K-DIAGNOSTICS (`all_60`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V3_MERGED", "H1_V3_RAW", "H1_V3_S3XC2", "H1_V3_D15"):
        kd = res["clust_tb"][a]["e105_r2_k_diagnostics"]["all_60"]
        print(f"  {a:16s}: ExK={kd['exact_k_n']}/60 under={kd['under_split_n']} over={kd['over_split_n']} k={kd['mean_k_hat']}/{kd['mean_k_gt']} ovspl_sum={kd['oversplit_sum_ratio']} mean_abs_err={kd['mean_abs_k_err']} hist={kd['k_hat_hist']}")

    print("\n=== FULL SAFETY VECTOR ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V3_MERGED"):
        ct = res["det_ctrl"][a]
        print(f"  {a:16s}: TA10={ct['ta10']} swFP={ct['sweep_rest_fp']} rest=({ct['rest_dedicated_fp']},{ct['rest_mixed_dedup_fp']},{ct['rest_total_raw_fp']}) m7_06={ct['m7_06_tp']} oct3={ct['oct_ctrl_3_fp_ev']} bloom=({ct['bloom_m8_06']},{ct['bloom_m9_12']},{ct['bloom_max']},{ct['bloom_m9_10']}) clack={ct['r0_06_max_clack_ev']} trem={ct['r0_06_max_trem_ev']} R1=({ct['same_pitch_overlaps']},{ct['short_lt_40ms']},{ct['nonpos_dur']}) dig={ct['digital_silence_ev']} r0={ct['r0_scale_max_diff']} swap=({ct['lr_swap_max_diff']},{ct['lr_swap_n_event_diffs']})")

    print("\n=== BY REGISTER (`all_60`) ===")
    for a in ("B3_REF", "H1_V2_MONLY_REF", "H1_V3_MERGED"):
        print(f"  {a:16s}: {res['det_tb'][a]['by_register']}")

    print("\n=== G06_18 SLICES (`M50` / `Off50`) ===")
    for sk in ("2trk", "3trk", "4trk", "env_C_S", "env_C_L", "env_Sl_L", "crisp_rel80_T", "crisp_rel80_F", "tight_pan", "wide_pan"):
        v2s = res["det_tb"]["H1_V2_MONLY_REF"]["g06_18_slices"][sk]
        v3s = res["det_tb"]["H1_V3_MERGED"]["g06_18_slices"][sk]
        print(f"  {sk:14s}: v2 M50={v2s['m50_snd']:.4f} Off50={v2s['off50_snd']:.4f} | v3 M50={v3s['m50_snd']:.4f} Off50={v3s['off50_snd']:.4f} (dM50={v3s['m50_snd']-v2s['m50_snd']:+.4f})")

    # Director predictions P1, P2, P3 exact check
    pv = res["paired_det"]["H1_V3_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]
    dm_p2 = pv["m50_snd"]["mean_diff"] - pv["fr100_snd"]["mean_diff"]
    dk_p3 = (
        res["clust_tb"]["H1_V3_MERGED"]["e105_r2_k_diagnostics"]["all_60"]["exact_k_n"]
        - res["clust_tb"]["H1_V3_RAW"]["e105_r2_k_diagnostics"]["all_60"]["exact_k_n"]
    )
    da_p3 = res["clust_paired"]["H1_V3_MERGED_vs_H1_V3_RAW"]["all_60"]["ari_snd"]["mean_diff"]
    da_v2 = res["clust_paired"]["H1_V3_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]["ari_snd"]["mean_diff"]
    print("\n=== DIRECTOR PREDICTIONS & E106-A1 CHECK ===")
    print(f"  P1: pv M50 mean_diff={pv['m50_snd']['mean_diff']:+.6f}, p1_t={pv['m50_snd']['p1_t']}, wtl={pv['m50_snd']['wtl']}")
    print(f"  P2: dm = M50_diff - Fr100_diff = {pv['m50_snd']['mean_diff']:+.6f} - ({pv['fr100_snd']['mean_diff']:+.6f}) = {dm_p2:+.6f}")
    print(f"  P3: dK = {dk_p3:+d} (29 - 1), dA(MERGED-RAW) = {da_p3:+.6f}")
    print(f"  E106-A1 material reg check: TA10={res['det_ctrl']['H1_V3_MERGED']['ta10']} (<0.8755?), ARI_vs_v2={da_v2:+.6f} (<-0.02?)")

    # Zero-new-inference FN/FP bucket comparison & E105-R6 strata breakdown (`v2` vs `v3`)
    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], include_shield=True, include_sweep=True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    assert len(tb_items) == 60, f"Expected 60 TB mixes, got {len(tb_items)}"

    fn_v2, fp_v2, lags_v2 = Counter(), Counter(), []
    fn_v3, fp_v3, lags_v3 = Counter(), Counter(), []
    stratum_rec: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"gt": [0], "tp2": [0], "tp3": [0]})
    per_mix_fp_delta: List[Tuple[int, str, int, int, float, float]] = []

    for it in tb_items:
        rk, suite, eid = str(it["key"]), str(it["suite"]), str(it["eid"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = ev3a._gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        ev2 = prd_v2["events_by_pub_key"][pk]["H1_V2_MONLY"]
        ev3 = prd_v3["events_by_pub_key"][pk]["H1_V3_MERGED"]

        f2, p2, l2, mg2 = _classify_errors(gt_snd, ev2, ev3a)
        f3, p3, l3, mg3 = _classify_errors(gt_snd, ev3, ev3a)
        fn_v2.update(f2); fp_v2.update(p2); lags_v2.extend(l2)
        fn_v3.update(f3); fp_v3.update(p3); lags_v3.extend(l3)

        # Per-mix FP jump
        per_mix_fp_delta.append((
            len(ev3) - len(ev2), pk, len(ev2), len(ev3),
            res["det_tb"]["H1_V2_MONLY_REF"]["per_mix"][pk]["m50_snd"] if "per_mix" in res["det_tb"]["H1_V2_MONLY_REF"] else 0.0,
            res["det_tb"]["H1_V3_MERGED"]["per_mix"][pk]["m50_snd"] if "per_mix" in res["det_tb"]["H1_V3_MERGED"] else 0.0,
        ))

        # Polyphony & role/env strata per note
        trks_meta = {str(t["track_id"]): t for t in (am.get("tracks", []) if isinstance(am.get("tracks"), list) else [])}
        for gi, g in enumerate(gt_snd):
            gon = float(g["onset_s"])
            poly = sum(1 for g2 in gt_snd if float(g2["onset_s"]) <= gon + 0.02 and float(g2["offset_s"]) > gon + 0.02)
            pb = "poly_1_2" if poly <= 2 else ("poly_3_4" if poly <= 4 else ("poly_5_6" if poly <= 6 else "poly_7plus"))
            keys_s = [f"suite:{suite}", f"poly:{pb}"]
            if am.get("env"):
                keys_s.append(f"env:{am['env']}")
            if am.get("is_tight_pan") is not None:
                keys_s.append(f"pan:{'tight' if am['is_tight_pan'] else 'wide'}")
            tid = str(g.get("track_id", ""))
            if tid in trks_meta:
                tm = trks_meta[tid]
                if tm.get("role"):
                    keys_s.append(f"role:{tm['role']}")
                eng = str(tm.get("engine") or tm.get("plugin") or "").lower()
                if eng:
                    keys_s.append(f"eng:{eng.split()[0][:10]}")
            sc_c = str(g.get("snd_cls") or "")
            if sc_c:
                keys_s.append(f"snd:{sc_c}")
            for ks in keys_s:
                stratum_rec[ks]["gt"][0] += 1
                if gi in mg2:
                    stratum_rec[ks]["tp2"][0] += 1
                if gi in mg3:
                    stratum_rec[ks]["tp3"][0] += 1

    print("\n=== FN BUCKET COMPARISON (`v2` vs `v3`, zero-new-inference) ===")
    for k in sorted(set(fn_v2) | set(fn_v3)):
        print(f"  {k:28s}: v2={fn_v2[k]:5d} -> v3={fn_v3[k]:5d} ({fn_v3[k]-fn_v2[k]:+5d})")
    print(f"  TOTAL FN: v2={sum(fn_v2.values())} -> v3={sum(fn_v3.values())} ({sum(fn_v3.values())-sum(fn_v2.values()):+d})")
    print(f"  MEDIAN SIGNED LAG (ms): v2={np.median(lags_v2):+.2f} (abs={np.median(np.abs(lags_v2)):.2f}) -> v3={np.median(lags_v3):+.2f} (abs={np.median(np.abs(lags_v3)):.2f})")

    print("\n=== FP BUCKET COMPARISON (`v2` vs `v3`, zero-new-inference) ===")
    for k in sorted(set(fp_v2) | set(fp_v3)):
        print(f"  {k:28s}: v2={fp_v2[k]:5d} -> v3={fp_v3[k]:5d} ({fp_v3[k]-fp_v2[k]:+5d})")
    tot_fp2 = sum(v for k, v in fp_v2.items() if not k.startswith("fp_ghost_"))
    tot_fp3 = sum(v for k, v in fp_v3.items() if not k.startswith("fp_ghost_"))
    print(f"  TOTAL FP: v2={tot_fp2} -> v3={tot_fp3} ({tot_fp3-tot_fp2:+d})")

    print("\n=== E105-R6 TARGETED VS UNTARGETED STRATA RECALL (`v2` vs `v3`, E106-A3) ===")
    for ks in sorted(stratum_rec):
        g = stratum_rec[ks]["gt"][0]
        r2 = stratum_rec[ks]["tp2"][0] / max(g, 1)
        r3 = stratum_rec[ks]["tp3"][0] / max(g, 1)
        print(f"  {ks:24s} (n={g:4d}): v2={r2*100:5.1f}% -> v3={r3*100:5.1f}% ({(r3-r2)*100:+5.1f} pts)")

    print("\n=== TOP 10 MIXES BY EXTRA PREDICTIONS (`Pred_v3 - Pred_v2`) ===")
    per_mix_fp_delta.sort(reverse=True)
    for dpr, pk, p2n, p3n, _, _ in per_mix_fp_delta[:10]:
        print(f"  {pk:24s}: Pred v2={p2n:4d} -> v3={p3n:4d} ({dpr:+4d})")


if __name__ == "__main__":
    main()
