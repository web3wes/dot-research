#!/usr/bin/env python3
"""Zero-`G06-dev`-Read `D-E117-G1` Offline 7-Suite Gate: `V6_UNIVERSAL` vs `V7_REAL_UNIV`.

Evaluates head-to-head on ALL `7` disjoint offline suites (`0` `G06 dev`, `0` `blind_v6`, `0` train-real splits):
  1. `TimGM6mb R01..R24` (unseen multi-sampled SF2)
  2. `Dense4Trk E09..E16` (unseen 4-track hybrid + explicit `ARI` check)
  3. `SlowSwell_01..08` (unseen `380-920 ms` buried slow pads)
  4. `UnivPhys_01..12` (unseen bends, rolls, overdrive, pumping, distractors, `+-30 ct`)
  5. `E_pitched_01..12` (unseen dense electronic)
  6. `RealHuman_01..16` (held-out unseen `GuitarSet` player `05`, unseen `URMP` `38..44`, `MusicNet test_data`, `MAESTRO val`)
  7. Safety Nulls (`ReverbRest E17..E24` `swFP == 0/8` & `NoiseNull_01..04` `nzFP == 0/4`)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
import eval_v51_pitched_elec_audit as ep_aud
from h1_v6_model import StereoHarmNetV6Universal, transcribe_waveform_v6
from h1_v7_model import StereoHarmNetV7Universal, transcribe_waveform_v7
from stereo_frontend_v31 import SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1

_BLOCK_TOKENS = (
    "slakh", ".sfz", "soundfonts", "general_separator_bank", "expansion_bank",
    "custodian_" + "private", "blind_v", "tier_a_dev", "tier_b_dev",
    "benchmarks/g0", "benchmarks\\g0", "ab-lab", "immutable_export",
)


def install_eval_v7_guard() -> None:
    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[EVAL-V7-OFFLINE] blocked forbidden access: {args[0]}")
    sys.addaudithook(_hook)


def _score_suite(name: str, items: Sequence[Dict[str, Any]], fn_predict: Any) -> Dict[str, Any]:
    m50s, offs, frs, aris, precs, recs = [], [], [], [], [], []
    ex_k = k_cnt = 0
    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = fn_predict(wav, sr)
        f50, pr, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        tp = len(p50)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        precs.append(tp / max(1, len(ev))); recs.append(tp / max(1, len(gt)))
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        if k_gt >= 1:
            k_cnt += 1
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev, p50)
            if a is not None:
                aris.append(a)
    return {
        "suite": name, "n": len(items),
        "m50": round(float(np.mean(m50s)), 4) if m50s else 0.0,
        "off50": round(float(np.mean(offs)), 4) if offs else 0.0,
        "fr100": round(float(np.mean(frs)), 4) if frs else 0.0,
        "prec": round(float(np.mean(precs)), 4) if precs else 0.0,
        "rec": round(float(np.mean(recs)), 4) if recs else 0.0,
        "ari": round(float(np.mean(aris)), 4) if aris else 0.0,
        "exact_k": f"{ex_k}/{k_cnt}",
    }


def main() -> int:
    install_eval_v7_guard()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    real_cat = v7r.RealCorpusCatalog()
    e24 = v5d.build_unseen_e_suite(val_bank, sr=SR_DEFAULT)
    pitched_profs = ep_aud.audit_unseen_synth_profiles(sr=SR_DEFAULT)["passed"]
    epitched_items = []
    for i in range(12):
        w_ep, gt_ep, m_ep = v5d.generate_v5_mix(
            val_bank, pitched_profs, seed=97001 + i, dur_s=6.0, sr=SR_DEFAULT,
            mode="electronic", n_tracks_override=(3 if i < 6 else 4), force_rest_tail=False, dense_poly=True,
        )
        epitched_items.append({"clip_id": f"E_pitched_{i+1:02d}", "wav": w_ep, "gt": gt_ep, "sr": SR_DEFAULT, "meta": m_ep})
    v6_suites = v6d.build_v6_unseen_stress_suites(val_bank, sr=SR_DEFAULT)
    suites: Dict[str, List[Dict[str, Any]]] = {
        "TimGM6mb_R24": sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R"),
        "Dense4Trk_E09_16": [it for it in e24 if it["group"] == "dense_4trk"],
        "E_pitched_01_12": epitched_items,
        "SlowSwell_01_08": v6_suites["slow_swell"],
        "UnivPhys_01_12": v6_suites["univ_phys"],
        "RealHuman_01_16": v7d.build_real_human_heldout_suite(real_cat, sr=SR_DEFAULT),
    }
    rest_items = [it for it in e24 if it["group"] == "rest_ctrl"]
    noise_items = v6_suites["noise_null"]

    ck6 = torch.load(str(_V6_DIR / "h1_v6_universal_best.pt"), map_location=dev, weights_only=False)
    m6 = StereoHarmNetV6Universal().to(dev).eval()
    m6.load_state_dict(ck6["model_state"])

    ck7_p = Path(sys.argv[1]) if len(sys.argv) > 1 else (_THIS_DIR / "h1_v7_real_univ_best.pt")
    ck7 = torch.load(str(ck7_p), map_location=dev, weights_only=False)
    m7 = StereoHarmNetV7Universal(d_model=int(ck7.get("d_model", 192)), n_heads=int(ck7.get("n_heads", 6))).to(dev).eval()
    m7.load_state_dict(ck7["model_state"])

    arms = {
        "V6_UNIVERSAL": lambda w, sr: transcribe_waveform_v6(m6, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V7_REAL_UNIV": lambda w, sr: transcribe_waveform_v7(m7, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V7_V31DEC": lambda w, sr: transcribe_waveform_v7(m7, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=False),
        "V7_PASS1": lambda w, sr: transcribe_waveform_v7(m7, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True, return_pass1_too=True)[2],
    }

    results: Dict[str, Any] = {
        "schema": "h1_v7_offline_7suite_v1.0",
        "v7_ckpt_sha256": hashlib.sha256(ck7_p.read_bytes()).hexdigest(),
        "real_corpora_summary": real_cat.summary(),
        "suites": {},
        "safety_nulls": {},
    }
    for aname, fn in arms.items():
        results["suites"][aname] = {}
        print(f"\n=== {aname} ===", flush=True)
        for sname, sitems in suites.items():
            sc = _score_suite(sname, sitems, fn)
            results["suites"][aname][sname] = sc
            print(f"  {sname:18s} (n={sc['n']:2d}): M50={sc['m50']:.4f} Off50={sc['off50']:.4f} Fr100={sc['fr100']:.4f} P={sc['prec']*100:.1f}% R={sc['rec']*100:.1f}% ARI={sc['ari']:.4f} ExK={sc['exact_k']}", flush=True)
        sw_fp = sum(v5d.count_rest_fp_97(fn(it["wav"], int(it["sr"])), it["meta"].get("rest_windows_s", []), float(it["wav"].shape[0]) / float(it["sr"])) for it in rest_items)
        nz_fp = sum(len(fn(it["wav"], int(it["sr"]))) for it in noise_items)
        results["safety_nulls"][aname] = {"reverb_rest_fp": int(sw_fp), "n_rest": len(rest_items), "noise_null_fp": int(nz_fp), "n_noise": len(noise_items)}
        print(f"  SAFETY NULLS: swFP={sw_fp}/{len(rest_items)} nzFP={nz_fp}/{len(noise_items)}", flush=True)

    results["wall_s"] = round(time.perf_counter() - t0, 2)
    out_p = _THIS_DIR / "v7_offline_benchmark.json"
    out_p.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    print(f"\n[DONE] Saved {out_p} (SHA={hashlib.sha256(out_p.read_bytes()).hexdigest()}, wall={results['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
