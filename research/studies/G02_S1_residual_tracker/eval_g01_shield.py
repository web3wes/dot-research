#!/usr/bin/env python3
"""Compact `G01 dev` Non-Regression Shield (`A3, A4, A5`, `Tier B gt_01/02/06/11` + `S3a` bit-exact `0.000e+00` check).

Strictly `dev`-only (`sys.addaudithook` blocks `custodian_private`, `external_eval`, `general_separator_bank`,
`pairing.json`, `composition.json`, `waves.npz`). Zero real audio enrolled.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
B1_SCORES_NPZ = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "dev_run_s3b" / "g01_s3_scores.npz"
TIER_A_DEV = BRANCH_ROOT / "benchmarks" / "G01" / "dev"
TIER_B_DEV = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
SHIELD_TIERS = ("A3", "A4", "A5")
SHIELD_TIER_B = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
FORBIDDEN = ("custodian_private", "external_eval", "build_external_eval", "general_separator_bank", "pairing.json", "waves.npz")


def install_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(f"[G01 SHIELD GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    install_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", type=Path, required=True)
    ap.add_argument("--expected-sha", type=str, required=True)
    ap.add_argument("--track-fn", type=str, default="track_notes_g02s1")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    obs_sha = sha256_file(args.observer)
    assert obs_sha == args.expected_sha.lower(), f"SHA mismatch: {obs_sha} != {args.expected_sha}"
    t0 = time.perf_counter()

    obs = load_mod("g02_s1_obs_shield", args.observer)
    helpers = load_mod("g01_adapter", BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py")
    track_fn = getattr(obs, args.track_fn)
    FS_REF = float(obs.FS_REF)

    bank48 = obs.MultiResParsevalBankS3(48000)
    cal = obs.calibrate_s3_zero_shot(bank48)
    bank441 = obs.MultiResParsevalBankS3(44100)
    cal441 = {**cal, **obs.build_parametric_88key_basis_s3(bank441)}

    ref_npz = np.load(B1_SCORES_NPZ, allow_pickle=False) if B1_SCORES_NPZ.exists() else None
    max_s3a_diff = 0.0
    n_s3a_checked = 0

    man = json.loads((TIER_A_DEV / "manifest.json").read_text(encoding="utf-8"))
    ta_rows: List[Dict[str, Any]] = []
    for r in man["records"]:
        if r["tier"] not in SHIELD_TIERS:
            continue
        eid = r["excerpt_id"]
        wav = np.load(TIER_A_DEV / r["audio_path"], allow_pickle=False)
        gt = r["notes"]
        is_sync = (
            r["num_frames"] == 84000
            and r["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
            and len({round(float(n["onset_s"]), 3) for n in gt}) == 1
        )
        if is_sync:
            c_pts = np.array([int(tt * 48000) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
            ex = bank48.extract(wav, centers_samp=c_pts)
            _, sc_sync, _ = obs.infer_frame_s3a(
                np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
                ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
            )
            key_npz = f"s3a_v1_{eid}"
            if ref_npz is not None and key_npz in ref_npz.files:
                max_s3a_diff = max(max_s3a_diff, float(np.max(np.abs(sc_sync - ref_npz[key_npz]))))
                n_s3a_checked += 1

        ev, grid100 = track_fn(wav, bank48, cal, return_frame_grid_100ms=True)
        m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
        m50_off = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=True)
        fr100 = obs._score_frame_grid_100ms(grid100, gt, hop_s=0.10) if grid100 is not None else {}
        rest_fp = rest_tot = None
        if eid.endswith("_rest") and grid100 is not None:
            sl = grid100[14:]
            rest_tot = int(len(sl))
            rest_fp = int(np.sum(np.any(sl > 0.0, axis=1)))
        sync_exact = None
        if is_sync:
            sync_exact = (len(ev) == len(gt) and sorted({e["pitch_midi"] for e in ev}) == sorted({int(n["pitch_midi"]) for n in gt}))
        ta_rows.append({
            "excerpt_id": eid, "tier": r["tier"], "is_sync": is_sync, "is_control": bool(r["is_control"]),
            "n_gt": len(gt), "n_pred": len(ev),
            "m50_f1": round(float(m50["f1"]), 4), "off50_f1": round(float(m50_off["f1"]), 4),
            "fr100_f1": round(float(fr100.get("frame_f1", 0.0)), 4),
            "sync_exact": sync_exact, "rest_fp": rest_fp, "rest_tot": rest_tot,
        })

    ta_sum: Dict[str, Any] = {}
    for tier in SHIELD_TIERS:
        sub = [x for x in ta_rows if x["tier"] == tier]
        co = [x for x in sub if not x["is_sync"]]
        sy = [x for x in sub if x["is_sync"]]
        ta_sum[tier] = {
            "n": len(sub),
            "sync_m50_f1": round(float(np.mean([x["m50_f1"] for x in sy])), 4) if sy else None,
            "sync_ctrl_fp": round(float(np.mean([not x["sync_exact"] for x in sy if x["is_control"]])), 4) if any(x["is_control"] for x in sy) else None,
            "cont_m50_f1": round(float(np.mean([x["m50_f1"] for x in co])), 4) if co else None,
            "cont_off50_f1": round(float(np.mean([x["off50_f1"] for x in co])), 4) if co else None,
            "rest_fp": int(sum(x["rest_fp"] for x in sub if x["rest_fp"] is not None)),
            "rest_tot": int(sum(x["rest_tot"] for x in sub if x["rest_tot"] is not None)),
        }

    tb_rows: List[Dict[str, Any]] = []
    for slug in SHIELD_TIER_B:
        gdir = TIER_B_DEV / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        x441, sr_in = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
        assert sr_in == 44100
        gt: List[Dict[str, Any]] = []
        for tname, tinfo in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gdir / tinfo["midi"], tname))
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        ev, grid100 = track_fn(x441 * FS_REF, bank441, cal441, return_frame_grid_100ms=True)
        m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
        m50_off = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=True)
        fr100 = obs._score_frame_grid_100ms(grid100, gt, hop_s=0.10) if grid100 is not None else {}
        tb_rows.append({
            "slug": slug, "n_gt": len(gt), "n_pred": len(ev),
            "m50_f1": round(float(m50["f1"]), 4), "off50_f1": round(float(m50_off["f1"]), 4),
            "fr100_f1": round(float(fr100.get("frame_f1", 0.0)), 4),
        })

    out = {
        "schema": "g01_dev_shield_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_sha256": obs_sha,
        "track_fn": args.track_fn,
        "s3a_n_checked_vs_b1": n_s3a_checked,
        "s3a_max_abs_diff_vs_b1": max_s3a_diff,
        "s3a_bit_exact_vs_b1": bool(n_s3a_checked > 0 and max_s3a_diff == 0.0),
        "tier_a_shield": ta_sum,
        "tier_b_shield": tb_rows,
        "tier_b_m50_mean": round(float(np.mean([x["m50_f1"] for x in tb_rows])), 4),
        "tier_b_off50_mean": round(float(np.mean([x["off50_f1"] for x in tb_rows])), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "tier_a_rows": ta_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[g01_shield] DONE wall={out['wall_s']}s s3a_diff={max_s3a_diff:.3e} ({n_s3a_checked} checked) sha={sha256_file(args.out_json)}")
    print(f"  Tier A: {ta_sum}")
    print(f"  Tier B mean: M50={out['tier_b_m50_mean']:.4f} Off50={out['tier_b_off50_mean']:.4f}")
    for r in tb_rows:
        print(f"    {r['slug']:30s} M50={r['m50_f1']:.4f} Off50={r['off50_f1']:.4f} Fr100={r['fr100_f1']:.4f} ({r['n_pred']}/{r['n_gt']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
