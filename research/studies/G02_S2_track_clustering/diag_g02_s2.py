#!/usr/bin/env python3
"""Read-only per-item & feature-level diagnostic script for `G02-S2` (`dev_run_s2/` + `dev_cache/`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

D = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch\studies\G02_S2_track_clustering")
res = json.loads((D / "dev_run_s2" / "g02_s2_eval_results.json").read_text(encoding="utf-8"))
meta = json.loads((D / "dev_cache" / "g02_s2_event_cache.json").read_text(encoding="utf-8"))
npz = np.load(D / "dev_cache" / "g02_s2_event_cache.npz", allow_pickle=False)
fnames = meta["feature_names_d13"]

def _by_sid(arm, m):
    return {r["short_id"]: r for r in res["per_item"][arm].get(m, [])}

print("=== G02_TIER_B PER MIX ===")
for arm in ("b1", "s1b", "gt"):
    print(f"--- {arm} ---")
    m_s2, m_k1, m_s3, m_ok, m_adm = (_by_sid(arm, k) for k in ("g02s2", "k1", "s3b", "g02s2_oracle_k", "g02s2_adm"))
    for sid, r in m_s2.items():
        if r["suite"] != "G02_TIER_B":
            continue
        rk, ro, ra = m_k1[sid], m_ok[sid], m_adm[sid]
        rs = m_s3.get(sid)
        s3_str = f"s3b={rs['track_f1']:.3f}(K={rs['k_hat']:2d})" if rs else "s3b=  N/A       "
        dg = r["diag"]
        print(
            f"  {sid:38s} K={r['k_hat']}/{r['k_gt']} bic={dg.get('k_bic')} deff={dg.get('d_eff'):.2f} "
            f"stdi={dg.get('std_ild'):.2f} cl={dg.get('n_cl_edges')} | "
            f"k1={rk['track_f1']:.3f}(ari={rk['ari']:+.2f}) {s3_str} | "
            f"s2={r['track_f1']:.3f}(R={r['ratio']:.2f},ari={r['ari']:+.2f},sw={r['id_switches']:2d}) | "
            f"ok={ro['track_f1']:.3f}(R={ro['ratio']:.2f}) adm={ra['track_f1']:.3f}(K={ra['k_hat']})"
        )

print("\n=== G01_TIER_B PER MIX ===")
for arm in ("b1", "s1b", "gt"):
    print(f"--- {arm} ---")
    m_s2, m_k1, m_s3, m_ok, m_adm = (_by_sid(arm, k) for k in ("g02s2", "k1", "s3b", "g02s2_oracle_k", "g02s2_adm"))
    for sid, r in m_s2.items():
        if r["suite"] != "G01_TIER_B":
            continue
        rk, ro, ra = m_k1[sid], m_ok[sid], m_adm[sid]
        rs = m_s3.get(sid)
        s3_str = f"s3b={rs['track_f1']:.3f}(K={rs['k_hat']:2d})" if rs else "s3b=  N/A       "
        dg = r["diag"]
        print(
            f"  {sid:30s} K={r['k_hat']}/{r['k_gt']} bic={dg.get('k_bic')} deff={dg.get('d_eff'):.2f} "
            f"stdi={dg.get('std_ild'):.2f} bm={dg.get('b_mono'):.2f} cl={dg.get('n_cl_edges')} | "
            f"k1={rk['track_f1']:.3f} {s3_str} | "
            f"s2={r['track_f1']:.3f}(R={r['ratio']:.2f},ari={r['ari']:+.2f},sw={r['id_switches']:2d}) | "
            f"ok={ro['track_f1']:.3f}(R={ro['ratio']:.2f},ari={ro['ari']:+.2f},K={ro['k_hat']})"
        )

print("\n=== ALL UNDER/OVER-SPLIT TIER A + A6B (gt arm) ===")
m_ok = _by_sid("gt", "g02s2_oracle_k")
for r in res["per_item"]["gt"]["g02s2"]:
    if r["suite"] in ("G02_TIER_A", "G01_A6B") and r["k_hat"] != r["k_gt"]:
        ro = m_ok[r["short_id"]]
        dg = r["diag"]
        print(
            f"  {r['short_id']:38s} K={r['k_hat']}/{r['k_gt']} bic={dg.get('k_bic')} "
            f"m={dg.get('m_nodes'):2d} meff={dg.get('m_eff'):4.1f} deff={dg.get('d_eff'):4.2f} "
            f"bm={dg.get('b_mono'):.2f} stdi={dg.get('std_ild'):.2f} cl={dg.get('n_cl_edges')} "
            f"| s2_R={r['ratio']:.2f} ok_R={ro['ratio']:.2f}"
        )

print("\n=== PER-TRACK FEATURE MEANS ON KEY MISSES (gt arm) ===")
targets = ("M3_02", "M3_03", "M3_04", "M4_02", "M2_03", "A6b_03", "A6b_04", "gt_01", "gt_02", "gt_06", "gt_11", "g2d_01", "g2d_05", "g2d_06")
for it in meta["items"]:
    sid = it["short_id"]
    if not any(sid.startswith(t) for t in targets):
        continue
    ainfo = it["arms"]["gt"]
    pfx = ainfo["npz_prefix"]
    raw = npz[f"{pfx}_raw"]
    msk = npz[f"{pfx}_mask"]
    evs = ainfo["events"]
    tids = sorted({e["gt_track_id"] for e in evs})
    print(f"\n[{sid}] K_gt={len(tids)} N={len(evs)}")
    for tid in tids:
        idx = [i for i, e in enumerate(evs) if e["gt_track_id"] == tid]
        vals = []
        for d in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12):
            v = [raw[i, d] for i in idx if msk[i, d] > 0.5]
            s = f"{np.mean(v):+.2f}({len(v)})" if v else "  -- "
            vals.append(f"{fnames[d][:4]}={s}")
        print(f"  {tid:20s} n={len(idx):3d} | " + " ".join(vals))
