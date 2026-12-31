#!/usr/bin/env python3
"""Strict Non-Averaging `D-E119-G1` Offline 8-Suite + 4-Null + Lag Gate (`0` `G06 dev` Reads).

Evaluates `V6_UNIVERSAL`, `V72_REF`, `V73_MERGED`, `V73_V31DEC`, and `V73_PASS1` across EVERY
INDIVIDUAL unseen offline suite (zero macro-averaging exemptions):
  1. `TimGM6mb_R24` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`, `ARI >= 0.875`, `|lag| <= 2.5 ms`)
  2. `Dense4Trk_E09_16` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`, `ARI >= 0.760`, `|lag| <= 2.5 ms`)
  3. `E_pitched_01_12` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`)
  4. `SlowSwell_01_08` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`)
  5. `UnivPhys_01_12` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`)
  6. `RealHuman_01_16` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`, `ARI >= 0.940`)
  7. `WetDense7Plus_01_12` (`M50 >= V6`, `Off50 >= V6 - 0.005`, `Fr100 >= V6`)
  8. ALL 4 Safety Nulls == `0`: `ReverbRest (0/8)`, `NoiseNull (0/4)`, `BloomNull (0/4)`, `OctNull (0/6)`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch

import eval_v51_pitched_elec_audit as ep_aud
import eval_v7_offline_suite as ev7o
import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v7_real_corpus_loader as v7r
import v73_data_lab as v73d
from h1_v6_model import StereoHarmNetV6Universal, transcribe_waveform_v6
from h1_v7_model import StereoHarmNetV7Universal, transcribe_waveform_v7
from stereo_frontend_v31 import SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


def _score_suite_v73(name: str, items: Sequence[Dict[str, Any]], fn_predict: Any) -> Dict[str, Any]:
    m50s, offs, frs, aris, precs, recs, lags_ms = [], [], [], [], [], [], []
    ex_k = k_cnt = 0
    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = fn_predict(wav, sr)
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        tp = len(p50)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        precs.append(tp / max(1, len(ev))); recs.append(tp / max(1, len(gt)))
        for gi, pi in p50:
            lags_ms.append((float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0)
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
        "lag_ms": round(float(np.median(lags_ms)), 2) if lags_ms else 0.0,
    }


def main() -> int:
    ev7o.install_eval_v7_guard()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    real_cat = v7r.RealCorpusCatalog(include_musicnet_train=False)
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
    v73_extra = v73d.build_v73_extra_unseen_suites(val_bank, sr=SR_DEFAULT)

    suites: Dict[str, List[Dict[str, Any]]] = {
        "TimGM6mb_R24": sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R"),
        "Dense4Trk_E09_16": [it for it in e24 if it["group"] == "dense_4trk"],
        "E_pitched_01_12": epitched_items,
        "SlowSwell_01_08": v6_suites["slow_swell"],
        "UnivPhys_01_12": v6_suites["univ_phys"],
        "RealHuman_01_16": v7d.build_real_human_heldout_suite(real_cat, sr=SR_DEFAULT),
        "WetDense7Plus_01_12": v73_extra["wet_dense_7p"],
    }
    rest_items = [it for it in e24 if it["group"] == "rest_ctrl"]
    noise_items = v6_suites["noise_null"]
    bloom_items = v73_extra["bloom_null"]
    oct_items = v73_extra["oct_null"]

    ck6 = torch.load(str(_V6_DIR / "h1_v6_universal_best.pt"), map_location=dev, weights_only=False)
    m6 = StereoHarmNetV6Universal().to(dev).eval(); m6.load_state_dict(ck6["model_state"])

    ck72 = torch.load(str(_V7_DIR / "h1_v72_d256_best.pt"), map_location=dev, weights_only=False)
    m72 = StereoHarmNetV7Universal(d_model=int(ck72["d_model"]), n_heads=int(ck72["n_heads"])).to(dev).eval()
    m72.load_state_dict(ck72["model_state"])

    ck73_p = Path(sys.argv[1]) if len(sys.argv) > 1 else (_THIS_DIR / "h1_v73b_d256_best.pt")
    ck73 = torch.load(str(ck73_p), map_location=dev, weights_only=False)
    m73 = StereoHarmNetV7Universal(d_model=int(ck73["d_model"]), n_heads=int(ck73["n_heads"])).to(dev).eval()
    m73.load_state_dict(ck73["model_state"])

    arms = {
        "V6_UNIVERSAL": lambda w, sr: transcribe_waveform_v6(m6, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V72_REF": lambda w, sr: transcribe_waveform_v7(m72, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V73_MERGED": lambda w, sr: transcribe_waveform_v7(m73, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V73_V31DEC": lambda w, sr: transcribe_waveform_v7(m73, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=False),
        "V73_PASS1": lambda w, sr: transcribe_waveform_v7(m73, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True, return_pass1_too=True)[2],
    }

    results: Dict[str, Any] = {
        "schema": "h1_v73_offline_d_e119_g1_v1.0",
        "v73_ckpt_sha256": hashlib.sha256(ck73_p.read_bytes()).hexdigest(),
        "suites": {},
        "safety_nulls": {},
        "d_e119_g1_checks": {},
    }
    for aname, fn in arms.items():
        results["suites"][aname] = {}
        print(f"\n=== {aname} ===", flush=True)
        for sname, sitems in suites.items():
            sc = _score_suite_v73(sname, sitems, fn)
            results["suites"][aname][sname] = sc
            print(f"  {sname:20s} (n={sc['n']:2d}): M50={sc['m50']:.4f} Off50={sc['off50']:.4f} Fr100={sc['fr100']:.4f} P={sc['prec']*100:.1f}% R={sc['rec']*100:.1f}% ARI={sc['ari']:.4f} ExK={sc['exact_k']} lag={sc['lag_ms']:+.2f}ms", flush=True)
        sw_fp = sum(v5d.count_rest_fp_97(fn(it["wav"], int(it["sr"])), it["meta"].get("rest_windows_s", []), it["wav"].shape[0] / float(it["sr"])) for it in rest_items)
        nz_fp = sum(len(fn(it["wav"], int(it["sr"]))) for it in noise_items)
        blm_fp = sum(max(0, len(fn(it["wav"], int(it["sr"]))) - len(it["gt"])) for it in bloom_items)
        oct_fp = sum(v73d.count_octave_null_fp(fn(it["wav"], int(it["sr"])), it["gt"]) for it in oct_items)
        results["safety_nulls"][aname] = {
            "reverb_rest_fp": int(sw_fp), "n_rest": len(rest_items),
            "noise_null_fp": int(nz_fp), "n_noise": len(noise_items),
            "bloom_null_fp": int(blm_fp), "n_bloom": len(bloom_items),
            "oct_null_fp": int(oct_fp), "n_oct": len(oct_items),
        }
        print(f"  SAFETY NULLS: swFP={sw_fp}/8 nzFP={nz_fp}/4 blmFP={blm_fp}/4 octFP={oct_fp}/6", flush=True)

    # Strict non-averaging `D-E119-G1` check on `V73_MERGED` vs `V6_UNIVERSAL`
    checks: Dict[str, bool] = {}
    s6 = results["suites"]["V6_UNIVERSAL"]
    s73 = results["suites"]["V73_MERGED"]
    for sn in suites.keys():
        checks[f"{sn}_m50_ge_v6"] = bool(s73[sn]["m50"] >= s6[sn]["m50"])
        checks[f"{sn}_off50_ge_v6_m005"] = bool(s73[sn]["off50"] >= s6[sn]["off50"] - 0.005)
        checks[f"{sn}_fr100_ge_v6"] = bool(s73[sn]["fr100"] >= s6[sn]["fr100"])
    checks["Dense4Trk_ARI_ge_0760"] = bool(s73["Dense4Trk_E09_16"]["ari"] >= 0.760)
    checks["TimGM6mb_ARI_ge_0875"] = bool(s73["TimGM6mb_R24"]["ari"] >= 0.875)
    checks["RealHuman_ARI_ge_0940"] = bool(s73["RealHuman_01_16"]["ari"] >= 0.940)
    checks["TimGM6mb_abs_lag_le_2p5"] = bool(abs(s73["TimGM6mb_R24"]["lag_ms"]) <= 2.5)
    checks["Dense4Trk_abs_lag_le_2p5"] = bool(abs(s73["Dense4Trk_E09_16"]["lag_ms"]) <= 2.5)
    sn73 = results["safety_nulls"]["V73_MERGED"]
    checks["safety_all_4_nulls_zero"] = bool(
        sn73["reverb_rest_fp"] == 0 and sn73["noise_null_fp"] == 0 and sn73["bloom_null_fp"] == 0 and sn73["oct_null_fp"] == 0
    )
    all_pass = all(checks.values())
    results["d_e119_g1_checks"] = checks
    results["D_E119_G1_ALL_PASS"] = bool(all_pass)
    results["wall_s"] = round(time.perf_counter() - t0, 2)

    out_p = Path(sys.argv[2]) if len(sys.argv) > 2 else (_THIS_DIR / "v73b_offline_benchmark.json")
    out_p.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    failed = [k for k, v in checks.items() if not v]
    print(f"\n[D-E119-G1] ALL_PASS={all_pass} ({sum(checks.values())}/{len(checks)}) failed={failed}", flush=True)
    print(f"[DONE] Saved {out_p} (SHA={hashlib.sha256(out_p.read_bytes()).hexdigest()}, wall={results['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
