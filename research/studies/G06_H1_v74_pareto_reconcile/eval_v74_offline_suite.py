#!/usr/bin/env python3
"""Strict Non-Averaging `D-E121-G1` (`31/31`) Offline Gate + Additive Diagnostics (`0` `G06 dev` Reads).

Evaluates `V6_UNIVERSAL`, `V72_REF`, `V73D_REF`, `V74_MERGED`, `V74_V31DEC`, and `V74_PASS1` across EVERY
INDIVIDUAL unseen offline suite (100% bit-exact identical to `D-E119-G1`) with ALL `31` checks of `D-E121-G1`:
- Checks `1..27` (`D-E119-G1` verbatim): `7` suites x `{M50 >= V6, Off50 >= V6 - 0.005, Fr100 >= V6}` (`21`),
  `Dense4Trk ARI >= 0.760`, `TimGM6mb ARI >= 0.875`, `RealHuman ARI >= 0.940`, `|TimGM6mb lag| <= 2.5 ms`,
  `|Dense4Trk lag| <= 2.5 ms`, and all `4` safety nulls `== 0` (`ReverbRest 0/8`, `Noise 0/4`, `Bloom 0/4`, `Oct 0/6`).
- Check `(28)`: `le_100` (`<= 100 ms`) `Off50 >= V6_UNIVERSAL` across `TimGM6mb_R24 + Dense4Trk_E09_16` (both `recOff` & `subF1`).
- Check `(29)`: `mean_pred_poly <= 1.15x V6` on BOTH `WetDense7Plus` & `Dense4Trk`, AND `Off50 >= V6 + 0.015` on ALL `4` of
  `TimGM6mb_R24`, `Dense4Trk_E09_16`, `SlowSwell_01_08`, and `WetDense7Plus_01_12`.
- Check `(30)`: `Dense4Trk ARI >= 0.82`, `WetDense7Plus ARI >= 0.72`, `TimGM6mb ARI >= 0.895`, AND `ExactK >= V7.2` on
  `Dense4Trk` & `TimGM6mb`.
- Check `(31)`: `Pass 2 M50 >= Pass 1 M50` AND `Pass 2 Off50 >= Pass 1 Off50` on BOTH `SlowSwell_01_08` & `WetDense7Plus_01_12`.

Also logs additive non-gating diagnostics on `StaccatoWet_01_08` & `TightEl_01_08`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V73_DIR = _THIS_DIR.parent / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V73_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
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
import v74_data_lab as v74d
from h1_v6_model import StereoHarmNetV6Universal, transcribe_waveform_v6
from h1_v74_decoder import EMB_DECAY_TAU_FRAMES_V74, transcribe_v74_single_pass_all
from h1_v7_model import StereoHarmNetV7Universal, transcribe_waveform_v7
from stereo_frontend_v31 import SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


def _mean_poly_10ms(ev: Sequence[Dict[str, Any]], dur_s: float) -> float:
    n_f = max(1, int(round(dur_s / 0.01)))
    cnt = np.zeros(n_f, dtype=np.float32)
    for e in ev:
        i0 = max(0, min(n_f, int(round(float(e["onset_s"]) / 0.01))))
        i1 = max(i0, min(n_f, int(round(float(e["offset_s"]) / 0.01))))
        cnt[i0:i1] += 1.0
    return float(np.mean(cnt))


def _score_suite_v74(name: str, items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    m50s, offs, frs, aris, precs, recs, lags_ms, polys = [], [], [], [], [], [], [], []
    ex_k = k_cnt = 0
    for it, ev in zip(items, preds):
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        tp = len(p50)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        precs.append(tp / max(1, len(ev))); recs.append(tp / max(1, len(gt)))
        polys.append(_mean_poly_10ms(ev, dur_s))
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
        "exact_k_n": int(ex_k),
        "exact_k_den": int(k_cnt),
        "lag_ms": round(float(np.median(lags_ms)), 2) if lags_ms else 0.0,
        "mean_pred_poly": round(float(np.mean(polys)), 3) if polys else 0.0,
    }


def _score_le100_off50(items: Sequence[Dict[str, Any]], preds: Sequence[List[Dict[str, Any]]]) -> Dict[str, Any]:
    tp_on = tp_off = n_gt = n_pred_s = 0
    for it, ev in zip(items, preds):
        gt_s = [g for g in it["gt"] if (float(g["offset_s"]) - float(g["onset_s"])) <= 0.1005]
        if not gt_s:
            continue
        ev_s = [e for e in ev if (float(e["offset_s"]) - float(e["onset_s"])) <= 0.1005]
        _, _, p_on = _greedy_match_f1(gt_s, ev, 0.050, False)
        _, _, p_off = _greedy_match_f1(gt_s, ev, 0.050, True)
        tp_on += len(p_on); tp_off += len(p_off); n_gt += len(gt_s); n_pred_s += len(ev_s)
    rec_off = tp_off / max(1, n_gt)
    sub_f1 = (2.0 * tp_off) / max(1, n_gt + n_pred_s)
    return {
        "rec_off50": round(float(rec_off), 4),
        "sub_f1_off50": round(float(sub_f1), 4),
        "tp_off": int(tp_off),
        "tp_on": int(tp_on),
        "n_gt_le100": int(n_gt),
        "n_pred_le100": int(n_pred_s),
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
    v74_diag = v74d.build_v74_diagnostic_suites(val_bank, sr=SR_DEFAULT)

    suites: Dict[str, List[Dict[str, Any]]] = {
        "TimGM6mb_R24": sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R"),
        "Dense4Trk_E09_16": [it for it in e24 if it["group"] == "dense_4trk"],
        "E_pitched_01_12": epitched_items,
        "SlowSwell_01_08": v6_suites["slow_swell"],
        "UnivPhys_01_12": v6_suites["univ_phys"],
        "RealHuman_01_16": v7d.build_real_human_heldout_suite(real_cat, sr=SR_DEFAULT),
        "WetDense7Plus_01_12": v73_extra["wet_dense_7p"],
    }
    diag_suites: Dict[str, List[Dict[str, Any]]] = {
        "StaccatoWet_01_08": v74_diag["staccato_wet"],
        "TightEl_01_08": v74_diag["tight_el"],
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

    ck73 = torch.load(str(_V73_DIR / "h1_v73d_d256_best.pt"), map_location=dev, weights_only=False)
    m73 = StereoHarmNetV7Universal(d_model=int(ck73["d_model"]), n_heads=int(ck73["n_heads"])).to(dev).eval()
    m73.load_state_dict(ck73["model_state"])

    ck74_p = Path(sys.argv[1]) if len(sys.argv) > 1 else (_THIS_DIR / "h1_v74_d256_best.pt")
    ck74 = torch.load(str(ck74_p), map_location=dev, weights_only=False)
    m74 = StereoHarmNetV7Universal(d_model=int(ck74["d_model"]), n_heads=int(ck74["n_heads"])).to(dev).eval()
    m74.load_state_dict(ck74["model_state"])

    v74_sp_cache: Dict[Tuple[int, int], Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    def _v74_cached(w: np.ndarray, sr: int, slot: int) -> List[Dict[str, Any]]:
        ck = (id(w), int(sr))
        hit = v74_sp_cache.get(ck)
        if hit is None:
            em, _, ef, ev31, ep1 = transcribe_v74_single_pass_all(
                m74, w, device=dev, sr=sr, tau_frames=EMB_DECAY_TAU_FRAMES_V74
            )
            hit = (em, ef, ev31, ep1)
            v74_sp_cache[ck] = hit
        return hit[slot]

    arms = {
        "V6_UNIVERSAL": lambda w, sr: transcribe_waveform_v6(m6, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V72_REF": lambda w, sr: transcribe_waveform_v7(m72, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V73D_REF": lambda w, sr: transcribe_waveform_v7(m73, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
        "V74_MERGED": lambda w, sr: _v74_cached(w, sr, 0),
        "V74_FULLPOOL": lambda w, sr: _v74_cached(w, sr, 1),
        "V74_V31DEC": lambda w, sr: _v74_cached(w, sr, 2),
        "V74_PASS1": lambda w, sr: _v74_cached(w, sr, 3),
    }

    results: Dict[str, Any] = {
        "schema": "h1_v74_offline_d_e121_g1_v1.0",
        "v74_ckpt_name": ck74_p.name,
        "v74_ckpt_step": int(ck74.get("step", -1)),
        "v74_ckpt_sha256": hashlib.sha256(ck74_p.read_bytes()).hexdigest(),
        "suites": {},
        "diagnostics": {},
        "le100_r24_d4": {},
        "safety_nulls": {},
        "d_e121_g1_checks": {},
    }

    for aname, fn in arms.items():
        results["suites"][aname] = {}
        results["diagnostics"][aname] = {}
        print(f"\n=== {aname} ===", flush=True)
        preds_cache: Dict[str, List[List[Dict[str, Any]]]] = {}
        for sname, sitems in suites.items():
            ps = [fn(it["wav"], int(it["sr"])) for it in sitems]
            preds_cache[sname] = ps
            sc = _score_suite_v74(sname, sitems, ps)
            results["suites"][aname][sname] = sc
            print(
                f"  {sname:20s} (n={sc['n']:2d}): M50={sc['m50']:.4f} Off50={sc['off50']:.4f} Fr100={sc['fr100']:.4f} "
                f"P={sc['prec']*100:.1f}% R={sc['rec']*100:.1f}% ARI={sc['ari']:.4f} ExK={sc['exact_k']} "
                f"lag={sc['lag_ms']:+.2f}ms poly={sc['mean_pred_poly']:.2f}",
                flush=True,
            )
        le100_d = _score_le100_off50(
            suites["TimGM6mb_R24"] + suites["Dense4Trk_E09_16"],
            preds_cache["TimGM6mb_R24"] + preds_cache["Dense4Trk_E09_16"],
        )
        results["le100_r24_d4"][aname] = le100_d
        print(
            f"  le100(R24+D4)        : recOff={le100_d['rec_off50']:.4f} subF1={le100_d['sub_f1_off50']:.4f} "
            f"[{le100_d['tp_off']}/{le100_d['n_gt_le100']} on={le100_d['tp_on']} pred={le100_d['n_pred_le100']}]",
            flush=True,
        )
        for dname, ditems in diag_suites.items():
            ps_d = [fn(it["wav"], int(it["sr"])) for it in ditems]
            sc_d = _score_suite_v74(dname, ditems, ps_d)
            if dname == "StaccatoWet_01_08":
                sc_d["le100"] = _score_le100_off50(ditems, ps_d)
            results["diagnostics"][aname][dname] = sc_d
            extra = f" le100_recOff={sc_d['le100']['rec_off50']:.4f}" if "le100" in sc_d else ""
            print(
                f"  [DIAG] {dname:14s}: M50={sc_d['m50']:.4f} Off50={sc_d['off50']:.4f} ARI={sc_d['ari']:.4f} "
                f"ExK={sc_d['exact_k']} poly={sc_d['mean_pred_poly']:.2f}{extra}",
                flush=True,
            )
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

    # Strict non-averaging `D-E121-G1` (`31/31`) checks on `V74_MERGED`
    checks: Dict[str, bool] = {}
    s6 = results["suites"]["V6_UNIVERSAL"]
    s72 = results["suites"]["V72_REF"]
    s74 = results["suites"]["V74_MERGED"]
    sp1 = results["suites"]["V74_PASS1"]

    # Checks 1..21 (7 suites x M50 / Off50 / Fr100)
    for sn in suites.keys():
        checks[f"{sn}_m50_ge_v6"] = bool(s74[sn]["m50"] >= s6[sn]["m50"])
        checks[f"{sn}_off50_ge_v6_m005"] = bool(s74[sn]["off50"] >= s6[sn]["off50"] - 0.005)
        checks[f"{sn}_fr100_ge_v6"] = bool(s74[sn]["fr100"] >= s6[sn]["fr100"])
    # Checks 22..27 (`D-E119-G1` ARI, lag, & 4 safety nulls)
    checks["Dense4Trk_ARI_ge_0760"] = bool(s74["Dense4Trk_E09_16"]["ari"] >= 0.760)
    checks["TimGM6mb_ARI_ge_0875"] = bool(s74["TimGM6mb_R24"]["ari"] >= 0.875)
    checks["RealHuman_ARI_ge_0940"] = bool(s74["RealHuman_01_16"]["ari"] >= 0.940)
    checks["TimGM6mb_abs_lag_le_2p5"] = bool(abs(s74["TimGM6mb_R24"]["lag_ms"]) <= 2.5)
    checks["Dense4Trk_abs_lag_le_2p5"] = bool(abs(s74["Dense4Trk_E09_16"]["lag_ms"]) <= 2.5)
    sn74 = results["safety_nulls"]["V74_MERGED"]
    checks["safety_all_4_nulls_zero"] = bool(
        sn74["reverb_rest_fp"] == 0 and sn74["noise_null_fp"] == 0 and sn74["bloom_null_fp"] == 0 and sn74["oct_null_fp"] == 0
    )

    # Check 28: `le_100` (`<= 100 ms`) `Off50 >= V6` across `TimGM6mb_R24 + Dense4Trk_E09_16`
    l6 = results["le100_r24_d4"]["V6_UNIVERSAL"]
    l74 = results["le100_r24_d4"]["V74_MERGED"]
    checks["c28_le100_off50_ge_v6"] = bool(l74["rec_off50"] >= l6["rec_off50"] and l74["sub_f1_off50"] >= l6["sub_f1_off50"])

    # Check 29: `mean_pred_poly <= 1.15x V6` on `WetDense7Plus` & `Dense4Trk` AND `Off50 >= V6 + 0.015` on all 4 suites
    poly_ok = (
        s74["WetDense7Plus_01_12"]["mean_pred_poly"] <= 1.15 * s6["WetDense7Plus_01_12"]["mean_pred_poly"]
        and s74["Dense4Trk_E09_16"]["mean_pred_poly"] <= 1.15 * s6["Dense4Trk_E09_16"]["mean_pred_poly"]
    )
    off4_ok = all(
        s74[sn]["off50"] >= s6[sn]["off50"] + 0.015
        for sn in ("TimGM6mb_R24", "Dense4Trk_E09_16", "SlowSwell_01_08", "WetDense7Plus_01_12")
    )
    checks["c29_poly_le_1p15x_and_off50_ge_v6_p015"] = bool(poly_ok and off4_ok)

    # Check 30: Clustering recovery (`Dense4Trk >= 0.82`, `WetDense7Plus >= 0.72`, `TimGM6mb >= 0.895`, `ExK >= V7.2` on D4+R24)
    checks["c30_clustering_recovery_and_exk_ge_v72"] = bool(
        s74["Dense4Trk_E09_16"]["ari"] >= 0.820
        and s74["WetDense7Plus_01_12"]["ari"] >= 0.720
        and s74["TimGM6mb_R24"]["ari"] >= 0.895
        and s74["Dense4Trk_E09_16"]["exact_k_n"] >= s72["Dense4Trk_E09_16"]["exact_k_n"]
        and s74["TimGM6mb_R24"]["exact_k_n"] >= s72["TimGM6mb_R24"]["exact_k_n"]
    )

    # Check 31: Pass-2 non-regression on `SlowSwell_01_08` & `WetDense7Plus_01_12` (`M50 >= P1` AND `Off50 >= P1`)
    checks["c31_pass2_ge_pass1_slow_and_wetdense"] = bool(
        s74["SlowSwell_01_08"]["m50"] >= sp1["SlowSwell_01_08"]["m50"]
        and s74["SlowSwell_01_08"]["off50"] >= sp1["SlowSwell_01_08"]["off50"]
        and s74["WetDense7Plus_01_12"]["m50"] >= sp1["WetDense7Plus_01_12"]["m50"]
        and s74["WetDense7Plus_01_12"]["off50"] >= sp1["WetDense7Plus_01_12"]["off50"]
    )

    assert len(checks) == 31, f"Expected 31 checks, got {len(checks)}"
    all_pass = all(checks.values())
    results["d_e121_g1_checks"] = checks
    results["D_E121_G1_ALL_PASS"] = bool(all_pass)
    results["wall_s"] = round(time.perf_counter() - t0, 2)

    out_p = Path(sys.argv[2]) if len(sys.argv) > 2 else (_THIS_DIR / "v74_offline_benchmark.json")
    out_p.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    failed = [k for k, v in checks.items() if not v]
    print(f"\n[D-E121-G1] ALL_PASS={all_pass} ({sum(checks.values())}/{len(checks)}) failed={failed}", flush=True)
    print(f"[DONE] Saved {out_p} (SHA={hashlib.sha256(out_p.read_bytes()).hexdigest()}, wall={results['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
