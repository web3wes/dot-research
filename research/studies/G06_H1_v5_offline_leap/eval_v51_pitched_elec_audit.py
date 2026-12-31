#!/usr/bin/env python3
"""Entry 112 (`D-E112-1`) Automated Pitch-Audited Electronic Validator (`E_pitched_01..12`, ZERO `G06 dev` Reads).

Strictly enforces `D-E112-1`:
- Runs automated FFT pitch audit (`h1..3 >= 50%` energy share on isolated `0.10 s A4 = 440 Hz` note) across
  all `8` `UNSEEN_VAL_SYNTH_PROFILES` to filter out pitch-defective Bessel-null FM clang profiles (`10-12%`
  `h1..3`) with zero hand-picking.
- Generates `12` fresh unseen dense (`3-4`-track) electronic mixes (`E_pitched_01..12`, seeds `97001..97012`,
  `6.0 s`, `44.1 kHz`, excluding trivial `2`-track solos) strictly from the pitch-audited unseen val profiles.
- Preserves untouched `E01..E24` & `v51_offline_benchmark.json` verbatim.
- Evaluates `H1_V2`, `H1_V4`, `V5_DATA_ONLY`, `V5_RES2PASS`, and `V51_RES2PASS` identically (zero retraining!)
  and writes `v51_pitched_elec_audit.json` checking literal `>= +0.1500 M50` over BOTH `H1_V2` & `H1_V4`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

import eval_v5_offline_suite as ev5
import h1_stereo_harmnet as m2mod
import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from h1_v5_res2pass_model import StereoHarmNetV5Res2Pass
from train_h1_v31 import _greedy_match_f1


def audit_unseen_synth_profiles(sr: int = 44100) -> Dict[str, Any]:
    """Automated FFT harmonicity audit (`h1..3 >= 50%` on `0.10 s A4 = 440 Hz`, `vel = 0.85`)."""
    rng = np.random.default_rng(11201)
    passed: List[str] = []
    rejected: List[str] = []
    details: Dict[str, Any] = {}
    for prof in v5d.UNSEEN_VAL_SYNTH_PROFILES:
        seg, _ = v5d.render_electronic_note_v5(prof, 69, 0.10, 0.85, sr, rng)
        mono = 0.5 * (seg[:4410, 0] + seg[:4410, 1])
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
        freqs = np.fft.rfftfreq(len(mono), 1.0 / float(sr))
        tot = float(np.sum(spec)) + 1e-12
        h13 = sum(float(np.sum(spec[np.abs(freqs - h * 440.0) <= 25.0])) for h in (1, 2, 3))
        share = h13 / tot
        pk_hz = float(freqs[int(np.argmax(spec))])
        ok = bool(share >= 0.50)
        details[prof] = {"h13_share": round(share, 4), "peak_hz": round(pk_hz, 1), "pass": ok}
        if ok:
            passed.append(prof)
        else:
            rejected.append(prof)
    return {"passed": passed, "rejected": rejected, "details": details}


def main() -> None:
    ev5.install_offline_eval_guard()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit = audit_unseen_synth_profiles(sr=44100)
    print(f"[D-E112-1] Automated FFT pitch audit: passed={len(audit['passed'])}/{len(v5d.UNSEEN_VAL_SYNTH_PROFILES)} -> {audit['passed']}", flush=True)
    print(f"[D-E112-1] Rejected pitch-defective FM clangs: {audit['rejected']}", flush=True)

    # Build 12 dense (3-4 track) unseen pitched electronic mixes (`seeds 97001..97012`)
    val_bank = sfl.load_val_sf2_bank(_ROOT_DIR)
    items: List[Dict[str, Any]] = []
    for i in range(12):
        n_trk = 3 if (i < 6) else 4
        wav, gt, meta = v5d.generate_v5_mix(
            val_bank, audit["passed"], seed=97001 + i, dur_s=6.0, sr=44100,
            mode="electronic", n_tracks_override=n_trk, force_rest_tail=False, dense_poly=True,
        )
        items.append({"id": f"E_pitched_{i + 1:02d}", "group": "unseen_pitched_elec", "wav": wav, "gt": gt, "sr": 44100, "meta": meta})

    arms_out: Dict[str, Any] = {}
    per_clip: Dict[str, Dict[str, float]] = {it["id"]: {} for it in items}

    # Evaluate H1_V2
    ck2 = torch.load(str(_V2_DIR / "h1_v2_best.pt"), map_location=dev, weights_only=False)
    m2 = m2mod.StereoHarmNet(**ck2.get("arch", {})).to(dev).eval()
    m2.load_state_dict(ck2["state_dict"])
    tfn2 = lambda w, s: m2mod.transcribe_waveform_h1(m2, w, device=dev, sr=s, include_inferred=False)
    arms_out["H1_V2"] = ev5._score_events_on_items(items, tfn2, None)
    for it in items:
        f50, _, _ = _greedy_match_f1(it["gt"], tfn2(it["wav"], it["sr"]), 0.050, False)
        per_clip[it["id"]]["H1_V2"] = round(f50, 4)
    del m2

    # Evaluate H1_V4, V5_DATA_ONLY, V5_RES2PASS, V51_RES2PASS
    specs = [
        ("H1_V4", _V4_DIR / "h1_v4_best.pt"),
        ("V5_DATA_ONLY", _THIS_DIR / "h1_v5_data_only_best.pt"),
        ("V5_RES2PASS", _THIS_DIR / "h1_v5_res2pass_best.pt"),
        ("V51_RES2PASS", _THIS_DIR / "h1_v51_res2pass_best.pt"),
    ]
    for name, cp in specs:
        _, mod = ev5._load_model_from_ckpt(cp, dev)
        tfn = lambda w, s, _m=mod: transcribe_waveform_v31(_m, w, device=dev, sr=s, use_merge=True)
        rfn = lambda w, s, _m=mod: transcribe_waveform_v31(_m, w, device=dev, sr=s, use_merge=False)
        arms_out[name] = ev5._score_events_on_items(items, tfn, rfn)
        arms_out[name]["ckpt_sha256"] = ev5.sha256_file(cp)
        for it in items:
            f50, _, _ = _greedy_match_f1(it["gt"], tfn(it["wav"], it["sr"]), 0.050, False)
            per_clip[it["id"]][name] = round(f50, 4)
        del mod

    # Verify zero trivial ceiling clips (v4 > 0.95)
    v4_max = max(per_clip[cid]["H1_V4"] for cid in per_clip)
    v2_m50 = arms_out["H1_V2"]["m50"]
    v4_m50 = arms_out["H1_V4"]["m50"]
    v51_m50 = arms_out["V51_RES2PASS"]["m50"]
    d_v2 = round(v51_m50 - v2_m50, 4)
    d_v4 = round(v51_m50 - v4_m50, 4)
    pass_c = bool(d_v2 >= 0.1500 and d_v4 >= 0.1500)

    # Cross-check preserved v51_offline_benchmark.json verbatim
    prev_p = _THIS_DIR / "v51_offline_benchmark.json"
    prev_d = json.loads(prev_p.read_text(encoding="utf-8"))
    swfp = int(prev_d["arms"]["V51_RES2PASS"]["rest_ctrl"]["rest_fp_total"])

    out = {
        "schema": "g06_h1_v51_d_e112_1_pitched_elec_audit_v1",
        "g06_dev_reads": 0,
        "blind_v6_queries_opened": 0,
        "preserved_v51_offline_benchmark_sha256": ev5.sha256_file(prev_p),
        "fft_pitch_audit": audit,
        "n_clips": len(items),
        "max_v4_clip_m50": v4_max,
        "arms": arms_out,
        "per_clip_m50": per_clip,
        "d_e112_1_verdict": {
            "v51_m50": v51_m50,
            "v2_m50": v2_m50,
            "v4_m50": v4_m50,
            "d_vs_v2": d_v2,
            "d_vs_v4": d_v4,
            "swFP_val": swfp,
            "bar_c_pitched_pass": pass_c,
            "D_E111_G1_CLEARED_IN_FULL": bool(pass_c and swfp == 0),
        },
        "wall_s": round(time.time() - t0, 2),
    }
    out_p = _THIS_DIR / "v51_pitched_elec_audit.json"
    out_p.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))

    print("\n=== D-E112-1 E_pitched_01..12 RESULTS (ZERO RETRAINING, ZERO G06 DEV READS) ===", flush=True)
    for nm in ("H1_V2", "H1_V4", "V5_DATA_ONLY", "V5_RES2PASS", "V51_RES2PASS"):
        a = arms_out[nm]
        print(
            f"  {nm:14s}: M50={a['m50']:.4f} Off50={a['off50']:.4f} Fr100={a['fr100']:.4f} "
            f"P={a['prec50']*100:.1f}% R={a['rec50']*100:.1f}% ARI={a['ari']:.4f} ExK={a['exact_k']} lag={a['med_signed_lag_ms']:+.1f}ms",
            flush=True,
        )
    print(f"  max_v4_clip_m50 = {v4_max:.4f} (trivial >0.95 check)", flush=True)
    print(f"  VERDICT: {json.dumps(out['d_e112_1_verdict'])}", flush=True)
    print(f"  Saved {out_p.name} ({out_p.stat().st_size:,} B, SHA={ev5.sha256_file(out_p)[:16]}, wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
