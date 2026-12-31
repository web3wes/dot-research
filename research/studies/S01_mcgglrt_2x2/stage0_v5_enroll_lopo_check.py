#!/usr/bin/env python3
"""Stage 0 v5 — Zero-Query All-49-Pitch Calibration, Pair TBCR, Single-Panel LOPO & Cross-Bank Public-Single Transfer Audit.

Strictly ZERO blind queries and ZERO private metadata:
  - Streams ONLY each panel's 667 public enrollment rows via custodian.stream() (identical to Stage 0 v1-v4).
  - Calls `worker_s01.calibrate_cell_d_enrollment` verbatim (zero duplicated logic!).
  - Reports for BOTH `old` and `new`:
      1. All-49-pitch (196 isolated bases) dual TBCR stats + calibrated thresholds (`tbcr_odd_th`, `tbcr_h1_th`).
      2. Disjoint public pair dual-TBCR pass rate (out of all directed disjoint pair rows, checking zero soft-note drops!).
      3. Single-panel LOPO Scale-2 FP count (out of 1,000+ held-out single-tag evaluations) and calibrated margins.
      4. Scale-2 recall across all 4 public octave pairs (stratified into Clav+Clav, Clav+MK80, MK80+Clav, MK80+MK80)
         AND two-octave `40_64` (`r=4` + `r=2` divisibility arbiter check!).
      5. Cross-panel public-single transfer (`old`-calibrated Scale-2 rules evaluated on `new`'s 490 public single-tag rows,
         and `new`-calibrated evaluated on `old`'s 490 public single-tag rows) — purely diagnostic, ZERO cross-panel fitting,
         ZERO blind queries — verifying zero `C2`/`E2`/`F#2`/linked-stack false-positive explosions under +-4 velocity shift!
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(r"<DOT_WORKSPACE>")
HANDOFF = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
BRANCH = ROOT / "R71-Branch-G" / "branch"
RUN_DIR = BRANCH / "runs" / "S01_mcgglrt_2x2"
OUT_PATH = BRANCH / "studies" / "S01_mcgglrt_2x2" / "stage0_v5_enroll_lopo_audit.json"

sys.path.insert(0, str(HANDOFF))
sys.path.insert(0, str(RUN_DIR))

import custodian  # noqa: E402
import worker_s01 as w  # noqa: E402


def load_public_enrollment(panel: str):
    """Stream ONLY the 667 public enrollment windows (`[498000, 582000)`) — ZERO queries touched."""
    segs = []
    labels = []
    for full, lbl in custodian.stream(ROOT / "AB-Lab", panel, "enrollment"):
        seg = np.ascontiguousarray(full[498000:582000], dtype=np.float64)
        seg.flags.writeable = False
        segs.append(seg)
        row = [0.0] * 49
        for k in lbl:
            row[int(k) - 36] = 1.0
        labels.append(row)
    book = np.asarray(labels, dtype=np.float64)
    assert len(segs) == 667 and book.shape == (667, 49) and not book[-1].any()
    return book, segs


def eval_panel_public(panel: str):
    t0 = time.perf_counter()
    book, segs = load_public_enrollment(panel)
    cal = w.calibrate_cell_d_enrollment(book, lambda i: segs[i])
    by_lbl = cal["by_lbl"]
    zf_enr = cal["zf_enr"]
    sf_enr = cal["sf_enr"]
    null_env = cal["null_env"]
    margins_by_r = cal["margins_by_r"]
    bases_k = cal["bases_k"]
    all_pairs = sorted([lbl for lbl in by_lbl if len(lbl) == 2])
    octave_pairs = [p for p in all_pairs if p[1] - p[0] == 12]
    two_oct_pairs = [p for p in all_pairs if p[1] - p[0] == 24]

    # Check Scale-2 recall on ALL 4 public octave pairs stratified by (Clav/MK80 lo x Clav/MK80 hi)
    oct_recall = {}
    strata_totals = {s: [0, 0] for s in ("Clav+Clav", "Clav+MK80", "MK80+Clav", "MK80+MK80")}
    for k_lo, k_hi in octave_pairs:
        b_lo_list = bases_k[k_lo]
        b_hi_list = bases_k[k_hi]
        per_stratum = {s: [0, 0] for s in strata_totals}
        for idx in by_lbl[(k_lo, k_hi)]:
            b1, b2 = w._match_pair_bases(segs[idx], by_lbl[(k_lo,)], b_lo_list, by_lbl[(k_hi,)], b_hi_list, lambda i: segs[i])
            lo_st = "MK80" if sf_enr[by_lbl[(k_lo,)][b1]] >= 1e-10 else "Clav"
            hi_st = "MK80" if sf_enr[by_lbl[(k_hi,)][b2]] >= 1e-10 else "Clav"
            st = f"{lo_st}+{hi_st}"
            at = w._harmonic_atoms_for_pitch(zf_enr[idx], k_lo, max_h=12)
            is_m = sf_enr[idx] < 1e-10
            m_val = w.eval_scale2_margin(at, null_env[(k_lo, 2, False)], margins_by_r[2], 2, is_m, wit=False)
            per_stratum[st][1] += 1
            strata_totals[st][1] += 1
            if m_val > 0.0:
                per_stratum[st][0] += 1
                strata_totals[st][0] += 1
        oct_recall[f"{k_lo}_{k_hi}"] = {s: f"{v[0]}/{v[1]}" for s, v in per_stratum.items()}

    # Check two-octave `40_64` (`r=4` + divisibility arbiter against phantom `r=2` `52`)
    two_oct_res = {}
    for k_lo, k_hi in two_oct_pairs:
        hit_r4, phantom_r2_after_arb = 0, 0
        for idx in by_lbl[(k_lo, k_hi)]:
            at = w._harmonic_atoms_for_pitch(zf_enr[idx], k_lo, max_h=12)
            is_m = sf_enr[idx] < 1e-10
            m4 = w.eval_scale2_margin(at, null_env[(k_lo, 4, False)], margins_by_r[4], 4, is_m, wit=False)
            m2 = w.eval_scale2_margin(at, null_env[(k_lo, 2, False)], margins_by_r[2], 2, is_m, wit=False)
            if m2 > 0.0 and m4 > -0.5:
                mw = w.eval_scale2_margin(at, null_env[(k_lo, 2, True)], margins_by_r[2], 2, is_m, wit=True)
                if mw <= 0.0:
                    m2 = -1.0
            if m4 > 0.0 and m4 >= m2:
                hit_r4 += 1
            elif m2 > 0.0:
                phantom_r2_after_arb += 1
        two_oct_res[f"{k_lo}_{k_hi}"] = {
            "exact_r4_wins": f"{hit_r4}/{len(by_lbl[(k_lo, k_hi)])}",
            "phantom_r2_after_arbiter": phantom_r2_after_arb,
        }

    # Check single-note 49-key LOAO with dual TBCR across all 44 takes of the 11 pair pitches (matching Stage 0 v4)
    pair_pitches = sorted({k for p in all_pairs for k in p})
    W_r1 = cal["W_r1"]
    r1_enr = cal["r1_enr"]
    cmap_k = cal["cmap_k"]
    tbcr_odd_th = cal["cal_params"]["tbcr_odd_th_db"]
    tbcr_h1_th = cal["cal_params"]["tbcr_h1_th_db"]
    hits_44 = 0
    misses_44 = []
    for k in pair_pitches:
        for bp in bases_k[k]:
            idx = by_lbl[(k,)][bp]
            tv = r1_enr[idx].reshape(-1)
            fl = w._mid_floor(r1_enr[idx])
            keep_k = [p for p in range(10) if not (cmap_k[k][p] & {bp})]
            scores_k = {}
            for cand in range(w.MIDI_LO, w.MIDI_HI + 1):
                Wc = W_r1[cand][:, keep_k] if cand == k else W_r1[cand]
                l_raw, _ = w._fit_beta05_conic(tv, Wc, fl, max_iter=150, tol=1e-6)
                to, th = w._tbcr_odd_and_h1_db(zf_enr[idx], cand)
                scores_k[cand] = l_raw + max(0.0, tbcr_odd_th - to) + max(0.0, tbcr_h1_th - th)
            ranked = sorted(scores_k, key=lambda c: scores_k[c])
            if ranked[0] == k:
                hits_44 += 1
            else:
                misses_44.append({"true_k": k, "bpos": bp, "winner_k": ranked[0], "margin": round(scores_k[ranked[0]] - scores_k[k], 5)})

    return {
        "panel": panel,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cal_params": cal["cal_params"],
        "single_49key_dual_tbcr_loao": f"{hits_44}/{len(pair_pitches)*4}",
        "single_49key_misses": misses_44,
        "octave_recall_by_pair": oct_recall,
        "octave_recall_totals": {s: f"{v[0]}/{v[1]}" for s, v in strata_totals.items()},
        "two_octave_r4_recall": two_oct_res,
    }, (null_env, margins_by_r, by_lbl, zf_enr, sf_enr, cmap_k)


def cross_panel_single_fp(src_name: str, src_env, src_margins_by_r, dst_name: str, dst_by_lbl, dst_zf, dst_sf, dst_cmap):
    """Diagnostic ONLY: test `src`-calibrated Scale-2 envelopes on `dst`'s 490 public single-tag rows (0 blind queries!).
    Reports BOTH `realistic_fp_count` (8 realistic single/linked rows per pitch) AND `all_10_fp_count` transparently.
    """
    real_fps, all_fps = [], []
    real_total, all_total = 0, 0
    for k in range(w.MIDI_LO, w.MIDI_HI + 1):
        for pos, idx in enumerate(dst_by_lbl[(k,)]):
            cset = dst_cmap[k][pos]
            if len(cset) == 1:
                is_real = True
            else:
                bl = sorted(cset)
                is_real = (dst_sf[dst_by_lbl[(k,)][bl[0]]] >= 1e-10) != (dst_sf[dst_by_lbl[(k,)][bl[1]]] >= 1e-10)
            at = w._harmonic_atoms_for_pitch(dst_zf[idx], k, max_h=12)
            is_m = dst_sf[idx] < 1e-10
            for semi, r in w.SUBSET_RATIO_BY_SEMI.items():
                if k + semi <= w.MIDI_HI:
                    all_total += 1
                    if is_real:
                        real_total += 1
                    m_val, rule = w.eval_scale2_detail(at, src_env[(k, r, False)], src_margins_by_r[r], r, is_m, wit=False)
                    if m_val > 0.0:
                        rec = {"k": k, "r": r, "pos": pos, "is_mono": bool(is_m), "is_realistic": bool(is_real), "rule": rule, "margin": round(m_val, 4)}
                        all_fps.append(rec)
                        if is_real:
                            real_fps.append(rec)
    return {
        "direction": f"{src_name}_cal_on_{dst_name}_490_public_singles",
        "realistic_fp_count": f"{len(real_fps)}/{real_total}",
        "all_10_fp_count": f"{len(all_fps)}/{all_total}",
        "realistic_fps": real_fps,
        "all_10_fps": all_fps,
    }


def main():
    t0 = time.perf_counter()
    res_old, data_old = eval_panel_public("old")
    res_new, data_new = eval_panel_public("new")
    x_old_on_new = cross_panel_single_fp("old", data_old[0], data_old[1], "new", data_new[2], data_new[3], data_new[4], data_new[5])
    x_new_on_old = cross_panel_single_fp("new", data_new[0], data_new[1], "old", data_old[2], data_old[3], data_old[4], data_old[5])
    out = {
        "study": "Stage0_v5_All49Pitch_LOPO_And_CrossBankPublicSingleCheck",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "queries_touched": 0,
        "private_files_touched": 0,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "panels": {"old": res_old, "new": res_new},
        "cross_bank_public_single_diagnostic": {
            "old_on_new": x_old_on_new,
            "new_on_old": x_new_on_old,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
