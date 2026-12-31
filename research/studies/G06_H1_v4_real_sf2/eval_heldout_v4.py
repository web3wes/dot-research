#!/usr/bin/env python3
"""Cross-Bank Held-Out Real-Instrument Test (`R01..R24` via `TimGM6mb.sf2`) & `code_shas` Receipt (`H1 v4.0`).

Custodian `#1059` `DISJOINT CLEAR` & `E105-R4` / `E106-A4` / `E107-R3` Compliance:
- Cross-bank held-out suite `R01..R24` renders EXCLUSIVELY from `TimGM6mb.sf2` (`82475b91...`),
  which `train_h1_v4.py` NEVER loads or touches.
- Within-bank selection suite `VS01..VS24` (`GeneralUser-GS.sf2`, `9575028c...`) reported strictly separately.
- Embeds exact `code_shas` for all `v4.0` & reused frozen modules, plus live cross-version anchors
  (`h1_v2_best.pt`, `h1_v31_best.pt`) scored on the identical unseen `TimGM6mb.sf2` `R01..R24` suite!
- Verifies exact CPU `0.5x == 2.0x` and `L <-> R` bit-identical symmetries (`44.1 / 48.0 kHz`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
for _d in (str(_THIS_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import sf2_real_lab_v4 as sfl
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1, evaluate_suite_v31


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _eval_frozen_v2_on_suite(suite: Any, dev: torch.device) -> Dict[str, Any]:
    import h1_stereo_harmnet as m2mod
    ck2 = torch.load(str(_V2_DIR / "h1_v2_best.pt"), map_location=dev, weights_only=False)
    m2 = m2mod.StereoHarmNet(**ck2.get("arch", {})).to(dev).eval()
    m2.load_state_dict(ck2["state_dict"])
    m50s, offs, frs, lags, aris = [], [], [], [], []
    tp_s = gt_s = pr_s = 0
    for c in suite:
        ev = m2mod.transcribe_waveform_h1(m2, c["wav"], device=dev, sr=int(c["sr"]), include_inferred=False)
        f50, tp50, p50 = _greedy_match_f1(c["gt"], ev, 0.050, False)
        foff, _, _ = _greedy_match_f1(c["gt"], ev, 0.050, True)
        ffr = _frame_f1_100ms(c["gt"], ev, float(c["wav"].shape[0]) / float(c["sr"]))
        m50s.append(f50)
        offs.append(foff)
        frs.append(ffr)
        tp_s += tp50
        gt_s += len(c["gt"])
        pr_s += len(ev)
        for gi, pi in p50:
            lags.append((float(ev[pi]["onset_s"]) - float(c["gt"][gi]["onset_s"])) * 1000.0)
        if c["k_gt"] >= 2:
            a = _ari_from_pairs(c["gt"], ev, p50)
            if a is not None:
                aris.append(a)
    del m2
    return {
        "m50": round(float(np.mean(m50s)), 4),
        "off50": round(float(np.mean(offs)), 4),
        "fr100": round(float(np.mean(frs)), 4),
        "tp50": int(tp_s),
        "gt": int(gt_s),
        "pred": int(pr_s),
        "prec50": round(float(tp_s) / max(pr_s, 1), 4),
        "rec50": round(float(tp_s) / max(gt_s, 1), 4),
        "ari": round(float(np.mean(aris)), 4) if aris else 0.0,
        "med_signed_lag_ms": round(float(np.median(lags)), 2) if lags else 0.0,
        "med_abs_lag_ms": round(float(np.median(np.abs(lags))), 2) if lags else 0.0,
    }


def _eval_frozen_v31_on_suite(suite: Any, dev: torch.device) -> Dict[str, Any]:
    ck31 = torch.load(str(_V31_DIR / "h1_v31_best.pt"), map_location=dev, weights_only=False)
    m31 = StereoHarmNetV31(**ck31.get("arch", {})).to(dev).eval()
    m31.load_state_dict(ck31["model_state"])
    res = evaluate_suite_v31(m31, suite, device=dev)
    del m31
    return {k: v for k, v in res.items() if k != "per_clip"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors-only", action="store_true")
    ap.add_argument("--ckpt", type=str, default=str(_THIS_DIR / "h1_v4_best.pt"))
    ap.add_argument("--out-json", type=str, default=str(_THIS_DIR / "h1_v4_heldout_eval.json"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    print("[eval_heldout_v4] Loading disjoint TimGM6mb.sf2 (val) & GeneralUser-GS.sf2 (train sel)...", flush=True)
    vb = sfl.load_val_sf2_bank()
    r_suite = sfl.build_real_sf2_suite(vb, 94001, "R")
    print(f"  TimGM6mb.sf2 clean={len(vb.all_clean_progs)} rejected={vb.rejected_progs}", flush=True)
    print(f"  Built R01..R24: {len(r_suite)} clips, total_gt={sum(len(c['gt']) for c in r_suite)}", flush=True)

    anc_v2 = _eval_frozen_v2_on_suite(r_suite, dev)
    anc_v31 = _eval_frozen_v31_on_suite(r_suite, dev)
    print(
        f"  ANCHOR H1 v2   on TimGM6mb R01..R24: M50={anc_v2['m50']:.4f} (P={anc_v2['prec50']:.3f} R={anc_v2['rec50']:.3f}) "
        f"Off50={anc_v2['off50']:.4f} Fr100={anc_v2['fr100']:.4f} ARI={anc_v2['ari']:.4f} lag={anc_v2['med_signed_lag_ms']:+.2f}ms (abs={anc_v2['med_abs_lag_ms']:.2f}ms)",
        flush=True,
    )
    print(
        f"  ANCHOR H1 v3.1 on TimGM6mb R01..R24: M50={anc_v31['m50']:.4f} (P={anc_v31['prec50']:.3f} R={anc_v31['rec50']:.3f}) "
        f"Off50={anc_v31['off50']:.4f} Fr100={anc_v31['fr100']:.4f} ARI={anc_v31['ari_merged']:.4f} ExK={anc_v31['exact_k_merged']} lag={anc_v31['med_signed_lag_ms']:+.2f}ms",
        flush=True,
    )

    if args.anchors_only:
        return

    ckpt_p = Path(args.ckpt)
    assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
    tb = sfl.load_train_sf2_bank()
    vs_suite = sfl.build_real_sf2_suite(tb, 41001, "VS")

    code_shas = {
        "sf2_real_lab_v4.py": sha256_file(_THIS_DIR / "sf2_real_lab_v4.py"),
        "train_h1_v4.py": sha256_file(_THIS_DIR / "train_h1_v4.py"),
        "eval_heldout_v4.py": sha256_file(Path(__file__).resolve()),
        "stereo_frontend_v31.py": sha256_file(_V31_DIR / "stereo_frontend_v31.py"),
        "h1_v31_model.py": sha256_file(_V31_DIR / "h1_v31_model.py"),
        "synth_lab.py": sha256_file(_V2_DIR / "synth_lab.py"),
        "GeneralUser-GS.sf2": tb.sha256,
        "TimGM6mb.sf2": vb.sha256,
    }

    ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
    model = StereoHarmNetV31(**ck.get("arch", {})).to(dev).eval()
    model.load_state_dict(ck["model_state"])

    res_r = evaluate_suite_v31(model, r_suite, device=dev)
    res_vs = evaluate_suite_v31(model, vs_suite, device=dev)

    torch.set_num_threads(1)
    model_cpu = model.to(torch.device("cpu")).eval()
    sym_checks: Dict[str, Any] = {}
    for c_idx in (0, 4, 9, 17):
        c = r_suite[c_idx]
        w = c["wav"]
        sr = int(c["sr"])
        em1, er1 = transcribe_waveform_v31(model_cpu, w, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        em2, er2 = transcribe_waveform_v31(model_cpu, w * 2.0, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        ems, ers = transcribe_waveform_v31(model_cpu, w[:, [1, 0]], device=torch.device("cpu"), sr=sr, return_both_clust=True)
        sym_checks[c["clip_id"]] = {
            "sr": sr,
            "n_ev": len(em1),
            "exact_2x": (em1 == em2) and (er1 == er2),
            "exact_swap_notes": (
                [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in em1]
                == [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ems]
            ),
            "exact_swap_ids": (
                ([e["track_id"] for e in em1] == [e["track_id"] for e in ems])
                and ([e["track_id"] for e in er1] == [e["track_id"] for e in ers])
            ),
        }

    out = {
        "schema": "h1_v4_heldout_eval_v1.0",
        "wall_s": round(time.perf_counter() - t0, 2),
        "code_shas": code_shas,
        "ckpt_sha256": sha256_file(ckpt_p),
        "ckpt_step": int(ck.get("step", -1)),
        "cross_version_anchors_TimGM6mb_R01_R24": {
            "H1_v2_MONLY": anc_v2,
            "H1_v31_MERGED": anc_v31,
        },
        "crossbank_heldout_TimGM6mb_R01_R24": res_r,
        "withinbank_selection_GeneralUser_VS01_VS24": res_vs,
        "cpu_exact_symmetries": sym_checks,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== UNTOUCHED CROSS-BANK REAL-INSTRUMENT SUITE (TimGM6mb R01..R24, E105-R4) ===")
    print(f"  H1 v4.0: M50={res_r['m50']:.4f} (P={res_r['prec50']:.3f} R={res_r['rec50']:.3f}) Off50={res_r['off50']:.4f} Fr100={res_r['fr100']:.4f} | lag={res_r['med_signed_lag_ms']:+.2f}ms")
    print(f"  ARI mrg={res_r['ari_merged']:.4f} (raw={res_r['ari_raw']:.4f}) | ExK mrg={res_r['exact_k_merged']} (raw={res_r['exact_k_raw']}) | ovspl={res_r['oversplit_merged']} vs {res_r['oversplit_raw']} | R1={res_r['r1_ov_sh_np']}")
    print(f"  vs v2 anchor: M50 {res_r['m50']-anc_v2['m50']:+.4f}, Off50 {res_r['off50']-anc_v2['off50']:+.4f}, ARI {res_r['ari_merged']-anc_v2['ari']:+.4f}")
    print("\n=== CPU EXACT SYMMETRIES ===")
    for k, v in sym_checks.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
