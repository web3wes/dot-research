#!/usr/bin/env python3
"""Read-only `G03-S1` (`F3`) Oracle Error Anatomy & Exact Gate-Death Probe (`R71-Branch-G`, `dev` ONLY).

Consumes `studies/G03_F3_representation/phase0b_baseline/g03_dev_oracle_scores.npz` and
`benchmarks/G03/tier_b_dev/` (+ `tier_a_dev/` `M6`) with ZERO access to private directories or bank.
Measures:
  1. Complete FN breakdown (octave-above-GT, octave-above-pred, same-PC octave flip, polyphony `|GT|`,
     track role, sounding_class, native vs varispeed, fresh onset vs sustaining note age).
  2. Complete FP breakdown (octave `±12/±24`, fifth/12th `+7/+19/-19`, major-3rd `+16/+28`,
     semitone `±1`, recent-GT release tail `<= 0.5 s`, other).
  3. Exact acoustic front-end & gate-death trace on missed `faithful_0` / `snd` GT notes (no audio
     resampling; inspects `p_raw_db`, `tbcr_db`, `u_excl`, `bmask_guard` fill, `_is_harmonic_subset_r234`,
     and `s3a` `score` margin histogram).
"""
from __future__ import annotations

import collections
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import soundfile as sf

FORBIDDEN = ("custodian_" + "private", "external_eval", "general_separator_bank", "pairing.json", "composition.json")
FS_G03 = 8388608.0


def guard() -> None:
    def _h(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(s)
    sys.addaudithook(_h)


def load_mod(n: str, p: Path) -> Any:
    sp = importlib.util.spec_from_file_location(n, str(p))
    m = importlib.util.module_from_spec(sp); sys.modules[n] = m; sp.loader.exec_module(m); return m


def main() -> int:
    guard()
    br = Path(__file__).resolve().parents[2]
    tb_dir = br / "benchmarks/G03/tier_b_dev"
    npz_p = br / "studies/G03_F3_representation/phase0b_baseline/g03_dev_oracle_scores.npz"
    out_p = br / "studies/G03_F3_representation/phase0b_baseline/g03_f3_error_anatomy.json"
    npz = np.load(npz_p, allow_pickle=False)
    mb = json.loads((tb_dir / "manifest.json").read_text(encoding="utf-8"))

    # Load frozen B1 bank for exact front-end inspection on missed notes
    b1 = load_mod("b1_ro", br / "studies/G01_S3_unified_tracker/g01_s3_observer.py")
    bank441 = b1.MultiResParsevalBankS3(sr=44100)
    basis = b1.build_parametric_88key_basis_s3(bank441)
    cal = b1.calibrate_s3_zero_shot(bank441)
    bmask_harm = basis["bmask_harm"]
    bmask_guard = basis["bmask_guard"]
    h1_band = basis["h1_band"]
    N_B = int(b1.N_B)
    flat_h1 = float(cal["flat_floor_h1"])

    fn_stats = {m: collections.Counter() for m in ("C0", "C1")}
    fp_stats = {m: collections.Counter() for m in ("C0", "C1")}
    by_poly = {m: collections.defaultdict(lambda: [0, 0, 0]) for m in ("C0", "C1")}  # tp, fp, fn
    by_role = {m: collections.defaultdict(lambda: [0, 0]) for m in ("C0", "C1")}     # tp, fn
    by_scls = {m: collections.defaultdict(lambda: [0, 0]) for m in ("C0", "C1")}     # tp, fn
    by_age = {m: collections.defaultdict(lambda: [0, 0]) for m in ("C0", "C1")}      # tp, fn
    gate_deaths_c0 = collections.Counter()
    fn_rel_db_c0: List[float] = []
    fn_tb1_c0: List[float] = []
    fn_uexcl_c0: List[int] = []
    tp_rel_db_c0: List[float] = []
    tp_tb1_c0: List[float] = []
    tp_uexcl_c0: List[int] = []
    n_clusters_tot = 0
    n_sparse_1 = 0
    n_sparse_2 = 0
    n_dense_3p = 0
    exposed_by_track = collections.Counter()

    # Track sparse-frame availability per mix (crucial for unsupervised song-level templates!)
    sparse_mix_info: List[Dict[str, Any]] = []
    per_mix_rows: List[Dict[str, Any]] = []

    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        aid = hdr["arrangement_id"]
        am = json.loads((tb_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        tr_by_id = {int(t["track_id"]): t for t in am["tracks"]}
        notes = am["notes"]
        key = f"TB::{aid}"
        sc0 = npz[f"{key}__c0"].astype(np.float64)
        sc1 = npz[f"{key}__c1"].astype(np.float64)
        clusters = npz[f"{key}__clusters"].astype(np.float64)
        n_cl = len(clusters)
        n_clusters_tot += n_cl

        w_raw, sr = sf.read(str(tb_dir / am["audio_relpath"]), dtype="float64", always_2d=True)
        wav = w_raw[:, :2] * FS_G03
        dur_total = len(wav) / float(sr)

        m_c0_tp = m_c0_fp = m_c0_fn = 0
        m_c1_tp = m_c1_fp = m_c1_fn = 0
        trk_solo_frames = collections.Counter()
        trk_pred_solo_frames = 0
        trk_pred_le2_frames = 0

        for ci, tc in enumerate(clusters):
            tc = float(tc)
            act_notes = [n for n in notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030]
            rec_notes = [n for n in notes if float(n["offset_s"]) <= tc + 0.030 and float(n["offset_s"]) >= tc - 0.50]
            gt_snd_map: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
            for n in act_notes:
                gt_snd_map[int(n["sounding_pitch_midi"])].append(n)
            gt_snd = set(gt_snd_map.keys())
            rec_snd = {int(n["sounding_pitch_midi"]) for n in rec_notes}
            gt_pc = {p % 12 for p in gt_snd}
            poly = len(gt_snd)
            pb = str(poly) if poly <= 4 else "5+"
            if poly == 1:
                n_sparse_1 += 1
                for n in act_notes:
                    trk_solo_frames[int(n["track_id"])] += 1
            elif poly == 2:
                n_sparse_2 += 1
            elif poly >= 3:
                n_dense_3p += 1

            p0 = {21 + i for i in range(88) if sc0[ci, i] > 0.0}
            p1 = {21 + i for i in range(88) if sc1[ci, i] > 0.0}
            if len(p0) == 1:
                trk_pred_solo_frames += 1
            if 1 <= len(p0) <= 2:
                trk_pred_le2_frames += 1

            for mname, pred in (("C0", p0), ("C1", p1)):
                tp_s = pred & gt_snd
                fp_s = pred - gt_snd
                fn_s = gt_snd - pred
                if mname == "C0":
                    m_c0_tp += len(tp_s); m_c0_fp += len(fp_s); m_c0_fn += len(fn_s)
                else:
                    m_c1_tp += len(tp_s); m_c1_fp += len(fp_s); m_c1_fn += len(fn_s)
                by_poly[mname][pb][0] += len(tp_s)
                by_poly[mname][pb][1] += len(fp_s)
                by_poly[mname][pb][2] += len(fn_s)

                for p in gt_snd:
                    n0 = gt_snd_map[p][0]
                    role = str(tr_by_id[int(n0["track_id"])]["role"])
                    scls = str(n0["sounding_class"])
                    age = tc - float(n0["onset_s"])
                    ab = "fresh_le50ms" if age <= 0.05 else ("mid_50_300ms" if age <= 0.30 else "sustain_gt300ms")
                    hit = p in tp_s
                    by_role[mname][role][0 if hit else 1] += 1
                    by_scls[mname][scls][0 if hit else 1] += 1
                    by_age[mname][ab][0 if hit else 1] += 1
                    if not hit:
                        fn_stats[mname]["total"] += 1
                        if any((p - g) in (12, 19, 24) for g in gt_snd if g != p):
                            fn_stats[mname]["harm_above_gt_12_19_24"] += 1
                        if any((p - q) in (12, 19, 24) for q in pred):
                            fn_stats[mname]["harm_above_pred_12_19_24"] += 1
                        if any((p - q) == 12 for q in pred):
                            fn_stats[mname]["oct_above_pred_p12"] += 1
                        if any((q - p) == 12 for q in pred):
                            fn_stats[mname]["oct_below_pred_m12"] += 1
                        if (p % 12) in {q % 12 for q in pred}:
                            fn_stats[mname]["same_pc_in_pred_oct_flip"] += 1
                        else:
                            fn_stats[mname]["completely_missing_pc"] += 1
                        if any(abs(p - q) == 1 for q in pred):
                            fn_stats[mname]["semi_adj_in_pred"] += 1
                        if any((p - q) in (7, 16, 28) for q in pred):
                            fn_stats[mname]["other_harm_above_pred_7_16_28"] += 1

                for q in fp_s:
                    fp_stats[mname]["total"] += 1
                    if (q % 12) in gt_pc:
                        d_oct = min((q - g for g in gt_snd if (q % 12) == (g % 12)), key=abs)
                        fp_stats[mname][f"oct_flip_{d_oct:+d}"] += 1
                        fp_stats[mname]["any_oct_same_pc"] += 1
                    elif any((q - g) == 19 for g in gt_snd):
                        fp_stats[mname]["overtone_p19"] += 1
                    elif any((q - g) == 7 for g in gt_snd):
                        fp_stats[mname]["overtone_p7"] += 1
                    elif any((q - g) == 16 for g in gt_snd):
                        fp_stats[mname]["overtone_p16"] += 1
                    elif any((q - g) == 28 for g in gt_snd):
                        fp_stats[mname]["overtone_p28"] += 1
                    elif any((g - q) in (7, 19) for g in gt_snd):
                        fp_stats[mname]["subharm_m7_m19"] += 1
                    elif any(abs(q - g) == 1 for g in gt_snd):
                        fp_stats[mname]["semi_adj_pm1"] += 1
                    elif q in rec_snd:
                        fp_stats[mname]["recent_gt_tail_le05s"] += 1
                    else:
                        fp_stats[mname]["other_unrelated"] += 1

            # Exact gate-death trace on EVERY cluster for C0 (fast: just bank.extract!)
            fn_c0 = gt_snd - p0
            tp_c0 = gt_snd & p0
            if fn_c0 or tp_c0:
                t_nxt = float(clusters[ci + 1]) if (ci + 1 < n_cl) else dur_total
                dur = max(0.05, t_nxt - tc)
                t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
                c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_total - 0.01) * sr).astype(np.int64)
                wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
                ex = bank441.extract(wav, centers_samp=c_pts, win_bounds=wb)
                p_raw_db = np.median(ex["P_raw_db"], axis=0)
                tbcr_db = np.median(ex["TBCR_db"], axis=0)
                p_fmax = float(np.max(p_raw_db[:, :4]))
                s_guard = np.zeros(N_B, dtype=bool)
                for q in p0:
                    s_guard |= bmask_guard[q][:N_B]
                for p in tp_c0:
                    ki = p - 21
                    s_g_other = np.zeros(N_B, dtype=bool)
                    for q in p0:
                        if q != p: s_g_other |= bmask_guard[q][:N_B]
                    tp_rel_db_c0.append(float(p_raw_db[ki, 0] - p_fmax))
                    tp_tb1_c0.append(float(tbcr_db[ki, 0]))
                    tp_uexcl_c0.append(int(np.sum(bmask_harm[p][:N_B] & (~s_g_other))))
                for p in fn_c0:
                    ki = p - 21
                    rel = float(p_raw_db[ki, 0] - p_fmax)
                    tb1 = float(tbcr_db[ki, 0])
                    ue = int(np.sum(bmask_harm[p][:N_B] & (~s_guard)))
                    fn_rel_db_c0.append(rel)
                    fn_tb1_c0.append(tb1)
                    fn_uexcl_c0.append(ue)
                    p_ref = float(np.max(p_raw_db[ki, 1:4]))
                    h1_rel = float(p_raw_db[ki, 0] - p_ref) if p_ref > -190.0 else 0.0
                    is_sub = any((p - q) in (12, 19, 24) for q in p0)
                    b1i = h1_band[p]
                    h1_masked = bool(s_guard[b1i])
                    sc_val = float(sc0[ci, ki])
                    if len(p0) >= 8:
                        gate_deaths_c0["hit_max_poly_8"] += 1
                    elif is_sub and rel >= -34.0 and tb1 >= 3.5:
                        gate_deaths_c0["blocked_r234_subset_witness"] += 1
                    elif rel < -34.0:
                        gate_deaths_c0["killed_rel_lt_m34dB"] += 1
                    elif tb1 < 3.5 and h1_masked:
                        gate_deaths_c0["killed_tb1_lt_3p5_AND_h1_masked"] += 1
                    elif tb1 < 3.5:
                        gate_deaths_c0["killed_tb1_lt_3p5_unmasked"] += 1
                    elif h1_rel < flat_h1:
                        gate_deaths_c0["killed_flat_h1_ratio"] += 1
                    elif ue == 0:
                        gate_deaths_c0["killed_u_excl_empty"] += 1
                    elif ue == 1:
                        gate_deaths_c0["u_excl_1_rejected_or_single"] += 1
                    elif abs(sc_val + 0.5) < 1e-6:
                        gate_deaths_c0["pruned_step3_4_5"] += 1
                    elif abs(sc_val + 1.0) < 1e-6:
                        gate_deaths_c0["never_evaluated_shortlist_or_gate"] += 1
                    else:
                        gate_deaths_c0["evaluated_failed_dj_df_dt_margin"] += 1

        sparse_mix_info.append({
            "aid": aid, "n_cl": n_cl, "n_tracks": am["n_tracks"],
            "n_tracks_with_gt_solo": sum(1 for v in trk_solo_frames.values() if v >= 1),
            "gt_solo_by_trk": dict(sorted(trk_solo_frames.items())),
            "pred_c0_solo_cl": trk_pred_solo_frames,
            "pred_c0_le2_cl": trk_pred_le2_frames,
        })
        def _f1(tp, fp, fn):
            return round(2*tp/max(2*tp+fp+fn,1), 4)
        per_mix_rows.append({
            "aid": aid, "arch": am["archetype"], "s": am["shift_semis"], "n_trk": am["n_tracks"],
            "faith": f"{am['n_faithful_tracks']}/{am['n_tracks']}",
            "c0_f1": _f1(m_c0_tp, m_c0_fp, m_c0_fn), "c0_tp_fp_fn": [m_c0_tp, m_c0_fp, m_c0_fn],
            "c1_f1": _f1(m_c1_tp, m_c1_fp, m_c1_fn), "c1_tp_fp_fn": [m_c1_tp, m_c1_fp, m_c1_fn],
        })

    def _q(arr):
        if not arr: return {}
        a = np.asarray(arr)
        return {k: round(float(np.percentile(a, p)), 2) for k, p in (("p10",10),("p25",25),("p50",50),("p75",75),("p90",90))}

    out = {
        "n_clusters_tot": n_clusters_tot,
        "gt_poly_clusters": {"1": n_sparse_1, "2": n_sparse_2, "3+": n_dense_3p},
        "flat_floor_h1": flat_h1,
        "fn_stats": {k: dict(v) for k, v in fn_stats.items()},
        "fp_stats": {k: dict(v) for k, v in fp_stats.items()},
        "by_poly": {k: {pk: list(pv) for pk, pv in sorted(v.items())} for k, v in by_poly.items()},
        "by_role": {k: {rk: {"tp": rv[0], "fn": rv[1], "rec": round(rv[0]/max(rv[0]+rv[1],1), 3)} for rk, rv in sorted(v.items())} for k, v in by_role.items()},
        "by_sounding_class": {k: {sk: {"tp": sv[0], "fn": sv[1], "rec": round(sv[0]/max(sv[0]+sv[1],1), 3)} for sk, sv in sorted(v.items())} for k, v in by_scls.items()},
        "by_note_age": {k: {ak: {"tp": av[0], "fn": av[1], "rec": round(av[0]/max(av[0]+av[1],1), 3)} for ak, av in sorted(v.items())} for k, v in by_age.items()},
        "gate_deaths_c0": dict(gate_deaths_c0.most_common()),
        "tp_vs_fn_dist_c0": {
            "tp_rel_db": _q(tp_rel_db_c0), "fn_rel_db": _q(fn_rel_db_c0),
            "tp_tb1_db": _q(tp_tb1_c0), "fn_tb1_db": _q(fn_tb1_c0),
            "tp_uexcl": _q(tp_uexcl_c0), "fn_uexcl": _q(fn_uexcl_c0),
        },
        "sparse_mix_info": sparse_mix_info,
        "per_mix": per_mix_rows,
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p.name} | clusters={n_clusters_tot} (poly1={n_sparse_1}, poly2={n_sparse_2}, poly3+={n_dense_3p})")
    print("\n--- C0 GATE DEATHS (FN on snd) ---")
    for k, v in gate_deaths_c0.most_common():
        print(f"  {k:36s}: {v:4d} ({100*v/max(fn_stats['C0']['total'],1):5.1f}%)")
    print("\n--- FN STATS C0 ---")
    for k, v in sorted(fn_stats["C0"].items(), key=lambda x: -x[1]):
        print(f"  {k:32s}: {v:4d}")
    print("\n--- FP STATS C0 ---")
    for k, v in sorted(fp_stats["C0"].items(), key=lambda x: -x[1]):
        print(f"  {k:32s}: {v:4d}")
    print("\n--- BY POLY (C0: tp/fp/fn -> P/R/F1) ---")
    for pk, (tp, fp, fn) in sorted(by_poly["C0"].items()):
        p = tp/max(tp+fp,1); r = tp/max(tp+fn,1); f1 = 2*p*r/max(p+r,1e-9)
        print(f"  |GT|={pk}: tp={tp:4d} fp={fp:4d} fn={fn:4d}  P={p:.3f} R={r:.3f} F1={f1:.3f}")
    print("\n--- BY ROLE (C0) ---")
    for rk, d in out["by_role"]["C0"].items():
        print(f"  {rk:14s}: rec={d['rec']:.3f} ({d['tp']}/{d['tp']+d['fn']})")
    print("\n--- BY AGE (C0) ---")
    for ak, d in out["by_note_age"]["C0"].items():
        print(f"  {ak:16s}: rec={d['rec']:.3f} ({d['tp']}/{d['tp']+d['fn']})")
    print("\n--- TP vs FN DIST (C0) ---")
    for k, v in out["tp_vs_fn_dist_c0"].items():
        print(f"  {k:12s}: {v}")
    print("\n--- PER MIX (C0 vs C1) ---")
    for r in per_mix_rows:
        print(f"  {r['aid']} a{r['arch']} s={r['s']:+d} k={r['n_trk']} faith={r['faith']} | C0={r['c0_f1']:.4f} {r['c0_tp_fp_fn']} | C1={r['c1_f1']:.4f} {r['c1_tp_fp_fn']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
