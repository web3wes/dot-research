#!/usr/bin/env python3
"""Exhaustive Error Autopsy for `H1-StereoHarmNet` on the `20`-Clip Zero-Leak Synthetic Torture Suite."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from h1_stereo_harmnet import StereoHarmNet, transcribe_waveform_h1
from synth_lab import _greedy_bipartite_match, build_hard_torture_suite, score_events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(_THIS_DIR / "h1_v2_best.pt"))
    ap.add_argument("--on-thr", type=float, default=0.52)
    ap.add_argument("--fr-thr", type=float, default=0.38)
    ap.add_argument("--off-thr", type=float, default=0.48)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    model = StereoHarmNet(
        d_model=int(cfg.get("d_model", 160)),
        n_emb_sym=int(cfg.get("n_emb_sym", 10)),
        n_emb_anti=int(cfg.get("n_emb_anti", 8)),
        sr=int(cfg.get("sr", 44100)),
    ).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    print(f"Autopsy on {args.ckpt} (step={ck.get('step')}, d_model={cfg.get('d_model')}) on {dev}")

    suite = build_hard_torture_suite()
    tot_gt = tot_pred = tot_tp50 = tot_off50 = 0
    tot_harm_fp = tot_echo_fp = tot_other_fp = 0
    tot_on_lag_fn = tot_miss_fn = 0
    on_errs_ms: List[float] = []
    off_errs_ms: List[float] = []
    tot_inferred = tot_inferred_tp = 0

    for it in suite:
        gt = it["gt"]
        ev = transcribe_waveform_h1(
            model, it["wav"], device=dev,
            on_thr=args.on_thr, fr_thr=args.fr_thr, off_thr=args.off_thr,
            include_inferred=True,
        )
        sc = score_events(gt, ev, float(it["dur_s"]))
        ev_m = [e for e in ev if e.get("p8_layer") == "measured"]
        sc_m = score_events(gt, ev_m, float(it["dur_s"]))

        p50 = _greedy_bipartite_match(gt, ev, on_tol=0.050, check_offset=False)
        poff = _greedy_bipartite_match(gt, ev, on_tol=0.050, check_offset=True)
        mg = {g for g, _ in p50}
        mp = {p for _, p in p50}

        for gi, pi in p50:
            on_errs_ms.append(1000.0 * (float(ev[pi]["onset_s"]) - float(gt[gi]["onset_s"])))
            off_errs_ms.append(1000.0 * (float(ev[pi]["offset_s"]) - float(gt[gi]["offset_s"])))
        for pi, e in enumerate(ev):
            if e.get("p8_layer") == "inferred":
                tot_inferred += 1
                if pi in mp:
                    tot_inferred_tp += 1

        # Classify unmatched FPs (harmonic ghost vs same-pitch echo/re-fire vs other)
        c_harm = c_echo = c_oth = 0
        fp_notes = []
        for pi, e in enumerate(ev):
            if pi in mp:
                continue
            p_m = int(e["pitch_midi"])
            on_s = float(e["onset_s"])
            is_harm = any(
                (p_m - int(g["pitch_midi"])) in (12, 19, 24, 28, -12, -19)
                and float(g["onset_s"]) - 0.08 <= on_s <= float(g["offset_s"]) + 0.15
                for g in gt
            )
            is_echo = any(
                int(g["pitch_midi"]) == p_m and float(g["onset_s"]) - 0.15 <= on_s <= float(g["offset_s"]) + 0.60
                for g in gt
            )
            if is_harm:
                c_harm += 1
            elif is_echo:
                c_echo += 1
            else:
                c_oth += 1
            fp_notes.append(f"{p_m}@{on_s:.2f}")

        # Classify unmatched FNs (timing lag 50..250 ms vs true miss)
        c_lag = c_miss = 0
        fn_notes = []
        for gi, g in enumerate(gt):
            if gi in mg:
                continue
            p_m = int(g["pitch_midi"])
            on_s = float(g["onset_s"])
            near = any(int(e["pitch_midi"]) == p_m and abs(float(e["onset_s"]) - on_s) <= 0.250 for e in ev)
            if near:
                c_lag += 1
            else:
                c_miss += 1
            fn_notes.append(f"{p_m}@{on_s:.2f}")

        tot_gt += len(gt)
        tot_pred += len(ev)
        tot_tp50 += len(p50)
        tot_off50 += len(poff)
        tot_harm_fp += c_harm
        tot_echo_fp += c_echo
        tot_other_fp += c_oth
        tot_on_lag_fn += c_lag
        tot_miss_fn += c_miss

        print(
            f"{it['id']:28s} | M50={sc['m50']:.3f} Off50={sc['off50']:.3f} Fr={sc['fr100']:.3f} "
            f"ARI={sc['ari']:.2f} k={sc['k_hat']}/{sc['k_gt']} | M_only={sc_m['m50']:.3f} | "
            f"FP(h={c_harm},e={c_echo},o={c_oth}) FN(lag={c_lag},miss={c_miss})"
        )
        if fp_notes or fn_notes:
            print(f"    FP={fp_notes[:6]}  FN={fn_notes[:6]}")

    print("-" * 108)
    micro_p = tot_tp50 / max(1, tot_pred)
    micro_r = tot_tp50 / max(1, tot_gt)
    micro_f1 = 2 * micro_p * micro_r / max(1e-9, micro_p + micro_r)
    print(
        f"TOTAL MICRO: TP50={tot_tp50}/{tot_gt} Pred={tot_pred} | P={micro_p:.4f} R={micro_r:.4f} F1={micro_f1:.4f} | Off50_TP={tot_off50}/{tot_gt}"
    )
    print(
        f"FP breakdown: harmonic_ghost={tot_harm_fp}, same_pitch_echo={tot_echo_fp}, other={tot_other_fp}"
    )
    print(
        f"FN breakdown: onset_lag_50_250ms={tot_on_lag_fn}, true_miss={tot_miss_fn}"
    )
    if on_errs_ms:
        print(
            f"Timing residuals (ms): onset med={np.median(on_errs_ms):+.1f} |abs_med|={np.median(np.abs(on_errs_ms)):.1f} p90={np.percentile(np.abs(on_errs_ms), 90):.1f} | "
            f"offset med={np.median(off_errs_ms):+.1f} |abs_med|={np.median(np.abs(off_errs_ms)):.1f} p90={np.percentile(np.abs(off_errs_ms), 90):.1f}"
        )
    print(f"Principle-8 inferred layer: total={tot_inferred} (TP={tot_inferred_tp}, FP={tot_inferred - tot_inferred_tp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
