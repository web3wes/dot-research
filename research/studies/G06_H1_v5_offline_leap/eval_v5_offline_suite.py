#!/usr/bin/env python3
"""Offline Stage 1+2 Unseen Cross-Engine Benchmark & `D-E111-G1` 4-Bar Gate Verifier (ZERO `G06 dev` Reads).

Evaluates frozen anchors (`H1_V2`, `H1_V4`) and Stage 2 candidates (`V5_DATA_ONLY`, `V5_RES2PASS`)
on BOTH completely unseen cross-engine offline suites:
1. `TimGM6mb.sf2 R01..R24` (`1,016` GT notes, untouched real acoustic SoundFont) -> `D-E111-G1` Bar (b)
2. `E01..E24` (`UNSEEN_VAL_SYNTH_PROFILES` + `TimGM6mb.sf2`):
   - `E01..E08` Unseen Electronic Synths -> `D-E111-G1` Bar (c) (`M50 >= +0.15` vs `v2` & `v4.0`)
   - `E09..E16` Dense `4`-Track Mixed Polyphony -> `D-E111-G1` Bar (d) (`recall >= +0.08` vs `v4.0`)
   - `E17..E24` `RT60 = 1.4 s` Reverb-Tail Rest Controls -> `D-E111-G1` Bar (a) (`swFP_val == 0`)

Also checks bit-exact CPU symmetries (`2x` scaling == `0.0`, `L <-> R` notes & IDs exact, `digital_silence == 0`)
and `E105-R1 = [0, 0, 0]`, `E105-R2` `MERGED vs RAW`. OS audit hook blocks ALL `G01..G06`, `blind_v*`,
private banks, private custody partitions, `AB-Lab`, and `immutable_export`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from h1_v5_res2pass_model import StereoHarmNetV5Res2Pass
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1

_BLOCK_EVAL_TOKENS = (
    ".sfz",
    "soundfonts",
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
)


def install_offline_eval_guard() -> None:
    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_EVAL_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[EVAL-V5-OFFLINE] Blocked forbidden access: {args[0]}")

    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _check_r1(events: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    ov = short = nonpos = 0
    by_p: Dict[int, List[Tuple[float, float]]] = {}
    for e in events:
        on_s = float(e["onset_s"]); off_s = float(e["offset_s"])
        dur = off_s - on_s
        if dur <= 0.0:
            nonpos += 1
        elif dur < 0.03999:
            short += 1
        by_p.setdefault(int(e["pitch_midi"]), []).append((on_s, off_s))
    for segs in by_p.values():
        segs.sort()
        for i in range(len(segs) - 1):
            if segs[i][1] > segs[i + 1][0] + 1e-6:
                ov += 1
    return ov, short, nonpos


def _score_events_on_items(
    items: Sequence[Dict[str, Any]],
    transcribe_fn: Any,
    include_raw_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    m50s, offs, frs, aris, lags = [], [], [], [], []
    tp_s = gt_s = pr_s = 0
    exk = k_cnt = 0
    k_hat_sum = k_gt_sum = 0
    r1 = [0, 0, 0]
    rest_fp_tot = 0
    rest_per_clip: Dict[str, int] = {}
    raw_aris: List[float] = []
    raw_exk = 0

    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = transcribe_fn(wav, sr)
        ov, sh, np_ = _check_r1(ev)
        r1[0] += ov; r1[1] += sh; r1[2] += np_
        rw = it.get("meta", {}).get("rest_windows_s", [])
        if it.get("group") == "rest_ctrl":
            rfp = v5d.count_rest_fp_97(ev, rw, dur_s)
            rest_fp_tot += rfp
            rest_per_clip[str(it["id"])] = int(rfp)
            continue
        f50, tp50, p50 = _greedy_match_f1(gt, ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        tp_s += tp50; gt_s += len(gt); pr_s += len(ev)
        for gi, pi in p50:
            lags.append((float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])) * 1000.0)
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev}) if ev else 0
        if k_gt >= 1:
            k_cnt += 1
            k_gt_sum += k_gt
            k_hat_sum += k_hat
            if k_hat == k_gt:
                exk += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev, p50)
            if a is not None:
                aris.append(a)
        if include_raw_fn is not None and k_gt >= 1:
            ev_r = include_raw_fn(wav, sr)
            k_hr = len({int(e["track_id"]) for e in ev_r}) if ev_r else 0
            if k_hr == k_gt:
                raw_exk += 1
            if k_gt >= 2:
                _, _, p50r = _greedy_match_f1(gt, ev_r, 0.050, False)
                ar = _ari_from_pairs(gt, ev_r, p50r)
                if ar is not None:
                    raw_aris.append(ar)

    out: Dict[str, Any] = {
        "n_clips": len(m50s) if m50s else len(rest_per_clip),
        "r1": r1,
    }
    if m50s:
        out.update({
            "m50": round(float(np.mean(m50s)), 4),
            "off50": round(float(np.mean(offs)), 4),
            "fr100": round(float(np.mean(frs)), 4),
            "tp50": int(tp_s),
            "gt": int(gt_s),
            "pred": int(pr_s),
            "prec50": round(float(tp_s) / max(pr_s, 1), 4),
            "rec50": round(float(tp_s) / max(gt_s, 1), 4),
            "ari": round(float(np.mean(aris)), 4) if aris else 0.0,
            "exact_k": f"{exk}/{k_cnt}",
            "oversplit": round(float(k_hat_sum) / max(1, k_gt_sum), 3),
            "med_signed_lag_ms": round(float(np.median(lags)), 2) if lags else 0.0,
            "med_abs_lag_ms": round(float(np.median(np.abs(lags))), 2) if lags else 0.0,
        })
        if include_raw_fn is not None:
            out["ari_raw"] = round(float(np.mean(raw_aris)), 4) if raw_aris else 0.0
            out["exact_k_raw"] = f"{raw_exk}/{k_cnt}"
    if rest_per_clip:
        out["rest_fp_total"] = int(rest_fp_tot)
        out["rest_per_clip"] = rest_per_clip
    return out


def _check_cpu_symmetries(model: torch.nn.Module, sample_wav: np.ndarray, sr: int) -> Dict[str, Any]:
    """Verify exact CPU `0.0` `2x` scaling, `L <-> R` swap invariance, and `digital_silence == 0`."""
    cpu = torch.device("cpu")
    m_cpu = model.to(cpu).eval()
    e_base = transcribe_waveform_v31(m_cpu, sample_wav, device=cpu, sr=sr, use_merge=True)
    e_2x = transcribe_waveform_v31(m_cpu, (sample_wav * 2.0).astype(np.float32), device=cpu, sr=sr, use_merge=True)
    e_sw = transcribe_waveform_v31(m_cpu, np.ascontiguousarray(sample_wav[:, ::-1]), device=cpu, sr=sr, use_merge=True)
    e_sil = transcribe_waveform_v31(m_cpu, np.zeros((sr * 2, 2), dtype=np.float32), device=cpu, sr=sr, use_merge=True)
    notes_eq_2x = [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in e_base] == [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in e_2x]
    ids_eq_2x = [e["track_id"] for e in e_base] == [e["track_id"] for e in e_2x]
    notes_eq_sw = [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in e_base] == [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in e_sw]
    ids_eq_sw = [e["track_id"] for e in e_base] == [e["track_id"] for e in e_sw]
    return {
        "n_events": len(e_base),
        "exact_2x": bool(notes_eq_2x and ids_eq_2x),
        "exact_swap_notes": bool(notes_eq_sw),
        "exact_swap_ids": bool(ids_eq_sw),
        "digital_silence_ev": len(e_sil),
    }


def _load_model_from_ckpt(ckpt_path: Path, dev: torch.device) -> Tuple[str, torch.nn.Module]:
    ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    arch_name = str(ck.get("arch_name", "v31"))
    if arch_name == "res2pass":
        m: torch.nn.Module = StereoHarmNetV5Res2Pass(**ck["arch"]).to(dev).eval()
    else:
        m = StereoHarmNetV31(**ck["arch"]).to(dev).eval()
    m.load_state_dict(ck["model_state"])
    return arch_name, m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["H1_V2", "H1_V4"])
    ap.add_argument("--v5-data-ckpt", type=str, default=str(_THIS_DIR / "h1_v5_data_only_best.pt"))
    ap.add_argument("--v5-res2-ckpt", type=str, default=str(_THIS_DIR / "h1_v5_res2pass_best.pt"))
    ap.add_argument("--v51-res2-ckpt", type=str, default=str(_THIS_DIR / "h1_v51_res2pass_best.pt"))
    ap.add_argument("--out-json", type=str, default=str(_THIS_DIR / "v5_offline_benchmark.json"))
    ap.add_argument("--check-sym", action="store_true")
    args = ap.parse_args()

    install_offline_eval_guard()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[eval_v5_offline] Loading unseen TimGM6mb.sf2 & building R01..R24 + E01..E24 (device={dev})...", flush=True)
    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    r_suite = sfl.build_real_sf2_suite(val_bank, base_seed=94001, prefix="R")
    e_suite = v5d.build_unseen_e_suite(val_bank, sr=44100)
    e_elec = [it for it in e_suite if it["group"] == "unseen_electronic"]
    e_4trk = [it for it in e_suite if it["group"] == "dense_4trk"]
    e_rest = [it for it in e_suite if it["group"] == "rest_ctrl"]

    results: Dict[str, Any] = {
        "schema": "g06_h1_v5_offline_d_e111_g1_v1",
        "g06_dev_reads": 0,
        "blind_v6_queries_opened": 0,
        "timgm6mb_sha256": sfl.VAL_SF2_SHA,
        "suite_sizes": {
            "timgm6mb_R": len(r_suite),
            "unseen_electronic_E01_E08": len(e_elec),
            "dense_4trk_E09_E16": len(e_4trk),
            "rest_ctrl_E17_E24": len(e_rest),
        },
        "arms": {},
        "d_e111_g1_gate": {},
    }

    for arm in args.arms:
        ta = time.time()
        print(f"\n--- Evaluating arm={arm} ---", flush=True)
        sym_res: Optional[Dict[str, Any]] = None
        if arm == "H1_V2":
            import h1_stereo_harmnet as m2mod
            ck2 = torch.load(str(_V2_DIR / "h1_v2_best.pt"), map_location=dev, weights_only=False)
            m2 = m2mod.StereoHarmNet(**ck2.get("arch", {})).to(dev).eval()
            m2.load_state_dict(ck2["state_dict"])
            tfn = lambda w, s: m2mod.transcribe_waveform_h1(m2, w, device=dev, sr=s, include_inferred=False)
            rfn = None
            arm_rec = {
                "ckpt_sha256": sha256_file(_V2_DIR / "h1_v2_best.pt"),
                "timgm6mb_R": _score_events_on_items(r_suite, tfn, rfn),
                "unseen_electronic": _score_events_on_items(e_elec, tfn, rfn),
                "dense_4trk": _score_events_on_items(e_4trk, tfn, rfn),
                "rest_ctrl": _score_events_on_items(e_rest, tfn, rfn),
            }
            del m2
        else:
            if arm == "H1_V4":
                cp = _V4_DIR / "h1_v4_best.pt"
            elif arm == "V5_DATA_ONLY":
                cp = Path(args.v5_data_ckpt)
            elif arm == "V5_RES2PASS":
                cp = Path(args.v5_res2_ckpt)
            elif arm == "V51_RES2PASS":
                cp = Path(args.v51_res2_ckpt)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            arch_name, mod = _load_model_from_ckpt(cp, dev)
            tfn = lambda w, s, _m=mod: transcribe_waveform_v31(_m, w, device=dev, sr=s, use_merge=True)
            rfn = lambda w, s, _m=mod: transcribe_waveform_v31(_m, w, device=dev, sr=s, use_merge=False)
            arm_rec = {
                "arch_name": arch_name,
                "ckpt_sha256": sha256_file(cp),
                "timgm6mb_R": _score_events_on_items(r_suite, tfn, rfn),
                "unseen_electronic": _score_events_on_items(e_elec, tfn, rfn),
                "dense_4trk": _score_events_on_items(e_4trk, tfn, rfn),
                "rest_ctrl": _score_events_on_items(e_rest, tfn, rfn),
            }
            if args.check_sym:
                sym_res = _check_cpu_symmetries(mod, e_4trk[0]["wav"], int(e_4trk[0]["sr"]))
                arm_rec["cpu_symmetries"] = sym_res
            del mod
        results["arms"][arm] = arm_rec
        r_m = arm_rec["timgm6mb_R"]
        ee_m = arm_rec["unseen_electronic"]
        d4_m = arm_rec["dense_4trk"]
        rc_m = arm_rec["rest_ctrl"]
        print(
            f"  {arm:14s} ({time.time() - ta:.1f}s): "
            f"TimGM6mb M50={r_m['m50']:.4f} Off={r_m['off50']:.4f} ARI={r_m['ari']:.4f} ExK={r_m['exact_k']} | "
            f"UnseenElec M50={ee_m['m50']:.4f} P={ee_m['prec50']*100:.1f}% R={ee_m['rec50']*100:.1f}% | "
            f"Dense4Trk M50={d4_m['m50']:.4f} Rec={d4_m['rec50']*100:.1f}% ARI={d4_m['ari']:.4f} | "
            f"swFP_val={rc_m['rest_fp_total']} | R1={r_m['r1']}"
            + (f" | sym={sym_res}" if sym_res else ""),
            flush=True,
        )

    # Evaluate exact D-E111-G1 4-bar gate for any candidate present alongside H1_V2 & H1_V4
    if "H1_V2" in results["arms"] and "H1_V4" in results["arms"]:
        v2_ee = results["arms"]["H1_V2"]["unseen_electronic"]["m50"]
        v4_ee = results["arms"]["H1_V4"]["unseen_electronic"]["m50"]
        v4_d4r = results["arms"]["H1_V4"]["dense_4trk"]["rec50"]
        for cand in ("V5_DATA_ONLY", "V5_RES2PASS", "V51_RES2PASS"):
            if cand not in results["arms"]:
                continue
            ca = results["arms"][cand]
            bar_a = int(ca["rest_ctrl"]["rest_fp_total"]) == 0
            bar_b = (float(ca["timgm6mb_R"]["m50"]) >= 0.82) and (float(ca["timgm6mb_R"]["ari"]) >= 0.82)
            ee_gain_v2 = float(ca["unseen_electronic"]["m50"]) - float(v2_ee)
            ee_gain_v4 = float(ca["unseen_electronic"]["m50"]) - float(v4_ee)
            bar_c = (ee_gain_v2 >= 0.15) and (ee_gain_v4 >= 0.15)
            d4_rec_gain = float(ca["dense_4trk"]["rec50"]) - float(v4_d4r)
            bar_d = d4_rec_gain >= 0.08
            sym_ok = True
            if "cpu_symmetries" in ca:
                cs = ca["cpu_symmetries"]
                sym_ok = bool(cs["exact_2x"] and cs["exact_swap_notes"] and cs["exact_swap_ids"] and cs["digital_silence_ev"] == 0)
            r1_ok = (ca["timgm6mb_R"]["r1"] == [0, 0, 0]) and (ca["unseen_electronic"]["r1"] == [0, 0, 0]) and (ca["dense_4trk"]["r1"] == [0, 0, 0])
            results["d_e111_g1_gate"][cand] = {
                "bar_a_swFP_eq_0": {"pass": bar_a, "val": int(ca["rest_ctrl"]["rest_fp_total"])},
                "bar_b_timgm6mb_ge_082": {"pass": bar_b, "m50": ca["timgm6mb_R"]["m50"], "ari": ca["timgm6mb_R"]["ari"]},
                "bar_c_unseen_elec_ge_p15": {"pass": bar_c, "m50": ca["unseen_electronic"]["m50"], "vs_v2": round(ee_gain_v2, 4), "vs_v4": round(ee_gain_v4, 4)},
                "bar_d_dense4trk_rec_ge_p08": {"pass": bar_d, "rec50": ca["dense_4trk"]["rec50"], "vs_v4": round(d4_rec_gain, 4)},
                "sym_and_r1_ok": bool(sym_ok and r1_ok),
                "ALL_4_BARS_PASS": bool(bar_a and bar_b and bar_c and bar_d and sym_ok and r1_ok),
            }
            print(f"\n=== D-E111-G1 GATE [{cand}] ===", flush=True)
            print(json.dumps(results["d_e111_g1_gate"][cand], indent=2), flush=True)

    results["wall_s"] = round(time.time() - t0, 2)
    out_p = Path(args.out_json)
    out_p.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))
    print(f"\nSaved {out_p.name} ({out_p.stat().st_size:,} B, SHA={sha256_file(out_p)[:16]}, wall={results['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
