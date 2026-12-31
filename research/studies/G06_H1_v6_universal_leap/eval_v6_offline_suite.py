#!/usr/bin/env python3
"""Offline 6-Suite Unseen Benchmark Comparing `H1_V51_RES2PASS` vs `H1_V51+V6Dec` vs `H1_V6_UNIVERSAL` (`0` `G06 dev` Reads).

Strictly ZERO reads of `G01..G06`, `blind_v*`, private banks, `.sfz`, or `AB-Lab` (OS `sys.addaudithook` enforced).
Evaluates ALL `6` unseen offline validation suites:
  1. `TimGM6mb R01..R24` (unseen real multi-sampled SoundFont 2)
  2. `E_pitched_01..12` (unseen pitch-audited dense electronic synths — exact `D-E112-1` suite)
  3. `Dense4Trk E09..E16` (unseen dense 4-track hybrid mixes)
  4. `SlowSwell_01..08` (NEW unseen `380..920 ms` buried slow-pad mixes!)
  5. `UnivPhys_01..12` (NEW unseen universal physics stress: bends, rolls, overdrive/IMD, pumping, repeats, distractors, `+-30 ct`)
  6. `ReverbRest E17..E24` (`swFP_val == 0`) & `NoiseNull_01..04` (`noise_fp == 0`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V5_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch

import eval_v51_pitched_elec_audit as ep_aud
import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
import v6_data_lab as v6d
from h1_v31_model import transcribe_waveform_v31
from h1_v5_res2pass_model import StereoHarmNetV5Res2Pass
from h1_v6_model import StereoHarmNetV6Universal, decode_v6_probs, transcribe_waveform_v6
from stereo_frontend_v31 import HOP_S, SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1

_BLOCK_TOKENS = (
    "general_separator_bank",
    "expansion_bank",
    "custodian_" + "private",
    "blind_v",
    "tier_a_dev",
    "tier_b_dev",
    "benchmarks/g0",
    "benchmarks\\g0",
    "ab-lab",
    "immutable_export",
    ".sfz",
)


def _install_eval_guard() -> None:
    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[EVAL-V6-OFFLINE] Blocked forbidden access: {args[0]}")
    sys.addaudithook(_hook)


def _eval_note_suite(items: Sequence[Dict[str, Any]], fn: Callable[[np.ndarray, int], List[Dict[str, Any]]]) -> Dict[str, Any]:
    m50s, m250s, offs, frs, aris, lags = [], [], [], [], [], []
    tot_tp = tot_gt = tot_pr = ex_k = k_cnt = 0
    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = fn(wav, sr)
        f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        f250, _, _ = _greedy_match_f1(gt, ev, 0.250, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        m50s.append(f50); m250s.append(f250); offs.append(foff); frs.append(ffr)
        tot_tp += len(p50); tot_gt += len(gt); tot_pr += len(ev)
        for gi, pi in p50:
            lags.append((float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0)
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
        "n": len(items),
        "m50": round(float(np.mean(m50s)), 4),
        "m250": round(float(np.mean(m250s)), 4),
        "off50": round(float(np.mean(offs)), 4),
        "fr100": round(float(np.mean(frs)), 4),
        "prec": round(float(tot_tp) / max(1, tot_pr), 4),
        "rec": round(float(tot_tp) / max(1, tot_gt), 4),
        "ari": round(float(np.mean(aris)) if aris else 0.0, 4),
        "exact_k": f"{ex_k}/{k_cnt}",
        "lag_ms": round(float(np.median(lags)) if lags else 0.0, 2),
    }


def _v51_with_v6_decoder(model: StereoHarmNetV5Res2Pass, wav: np.ndarray, sr: int, dev: torch.device) -> List[Dict[str, Any]]:
    w = np.asarray(wav, dtype=np.float64)
    if w.ndim != 2 or float(np.max(np.abs(w))) <= 1e-10:
        return []
    rms = float(np.sqrt(0.5 * (np.mean(w[:, 0] ** 2) + np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return []
    with torch.no_grad():
        wt = torch.from_numpy((w / rms).astype(np.float32)).unsqueeze(0).to(dev)
        xs, xa, s0a = model.frontend.extract(wt)
        out = model.forward_features(xs, xa)
        p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
        p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
        p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
        emb_t = out["track_emb"][0].cpu().numpy()
        s0_m = s0a[0, 1].cpu().numpy()
        s0_l = s0a[0, 2].cpu().numpy()
    return decode_v6_probs(
        p_on, p_off, p_fr, emb_t, s0_m, s0_l,
        float(w.shape[0]) / float(sr),
        use_merge=True,
        use_v6_slow_body=True,
    )


def main() -> None:
    _install_eval_guard()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    # 1. Existing unseen suites (`TimGM6mb`, `E_pitched`, `Dense4Trk`, `ReverbRest`)
    timgm_items = sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R")
    e24 = v5d.build_unseen_e_suite(val_bank, sr=SR_DEFAULT)
    dense4_items = [it for it in e24 if it["group"] == "dense_4trk"]
    rest_items = [it for it in e24 if it["group"] == "rest_ctrl"]
    pitched_profs = ep_aud.audit_unseen_synth_profiles(sr=SR_DEFAULT)["passed"]
    epitched_items = []
    for i in range(12):
        w_ep, gt_ep, m_ep = v5d.generate_v5_mix(
            val_bank, pitched_profs, seed=97001 + i, dur_s=6.0, sr=SR_DEFAULT,
            mode="electronic", n_tracks_override=(3 if i < 6 else 4), force_rest_tail=False, dense_poly=True,
        )
        epitched_items.append({"clip_id": f"E_pitched_{i+1:02d}", "wav": w_ep, "gt": gt_ep, "sr": SR_DEFAULT, "meta": m_ep})
    # 2. New unseen v6 universal-physics suites (`SlowSwell`, `UnivPhys`, `NoiseNull`)
    v6_suites = v6d.build_v6_unseen_stress_suites(val_bank, sr=SR_DEFAULT)

    m51 = StereoHarmNetV5Res2Pass().to(dev).eval()
    m51.load_state_dict(torch.load(_V5_DIR / "h1_v51_res2pass_best.pt", map_location=dev, weights_only=True)["model_state"])

    ckpt6_p = _THIS_DIR / "h1_v6_universal_best.pt"
    m6 = StereoHarmNetV6Universal().to(dev).eval()
    sd6 = torch.load(ckpt6_p, map_location=dev, weights_only=True)
    m6.load_state_dict(sd6["model_state"])

    arms: Dict[str, Callable[[np.ndarray, int], List[Dict[str, Any]]]] = {
        "V51_RES2PASS": lambda w, sr: transcribe_waveform_v31(m51, w, device=dev, sr=sr, use_merge=True),
        "V51_PLUS_V6DEC": lambda w, sr: _v51_with_v6_decoder(m51, w, sr, dev),
        "V6_PASS1": lambda w, sr: transcribe_waveform_v6(m6, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True, return_pass1_too=True)[2],
        "V6_UNIVERSAL": lambda w, sr: transcribe_waveform_v6(m6, w, device=dev, sr=sr, use_merge=True, use_v6_slow_body=True),
    }

    results: Dict[str, Any] = {
        "schema": "v6_offline_benchmark_v1.0",
        "g06_dev_reads": 0,
        "blind_v6_reads": 0,
        "v6_ckpt_sha256": hashlib.sha256(ckpt6_p.read_bytes()).hexdigest(),
        "v6_step": int(sd6.get("step", -1)),
        "arms": {},
    }

    print(f"\n=== H1 v6 OFFLINE 6-SUITE UNSEEN BENCHMARK (0 G06 reads, v6 step={sd6.get('step')}) ===")
    for aname, fn in arms.items():
        r_tm = _eval_note_suite(timgm_items, fn)
        r_ep = _eval_note_suite(epitched_items, fn)
        r_d4 = _eval_note_suite(dense4_items, fn)
        r_sw = _eval_note_suite(v6_suites["slow_swell"], fn)
        r_up = _eval_note_suite(v6_suites["univ_phys"], fn)
        sw_fp = sum(v5d.count_rest_fp_97(fn(it["wav"], int(it["sr"])), it["meta"].get("rest_windows_s", []), float(it["wav"].shape[0]) / float(it["sr"])) for it in rest_items)
        nz_fp = sum(len(fn(it["wav"], int(it["sr"]))) for it in v6_suites["noise_null"])
        results["arms"][aname] = {
            "timgm6mb_r24": r_tm,
            "e_pitched_12": r_ep,
            "dense_4trk_8": r_d4,
            "slow_swell_8": r_sw,
            "univ_phys_12": r_up,
            "reverb_rest_fp_8": int(sw_fp),
            "noise_null_fp_4": int(nz_fp),
        }
        print(
            f"  {aname:16s} | TimGM={r_tm['m50']:.4f}(Off={r_tm['off50']:.4f},ARI={r_tm['ari']:.3f}) "
            f"| EPitch={r_ep['m50']:.4f} | D4={r_d4['m50']:.4f}(R={r_d4['rec']*100:.1f}%,ARI={r_d4['ari']:.3f}) "
            f"| SlowPad={r_sw['m50']:.4f}(R={r_sw['rec']*100:.1f}%,Off={r_sw['off50']:.4f}) "
            f"| UnivPhys={r_up['m50']:.4f}(R={r_up['rec']*100:.1f}%,ARI={r_up['ari']:.3f}) | swFP={sw_fp} nzFP={nz_fp}"
        )

    out_p = _THIS_DIR / "v6_offline_benchmark.json"
    out_p.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    print(f"SAVED {out_p.name} sha={hashlib.sha256(out_p.read_bytes()).hexdigest()} wall={time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
