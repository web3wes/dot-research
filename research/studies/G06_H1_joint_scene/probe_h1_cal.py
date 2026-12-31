#!/usr/bin/env python3
"""Read-only probe of H1 probability calibration (TP vs FP conf) and track-embedding similarity margins."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from h1_stereo_harmnet import StereoHarmNet, transcribe_waveform_h1
from synth_lab import _greedy_bipartite_match, build_hard_torture_suite, score_events


def main() -> int:
    ckpt = _THIS_DIR / "h1_v1_best.pt"
    dev = torch.device("cpu")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    model = StereoHarmNet(d_model=int(cfg.get("d_model", 160)), sr=int(cfg.get("sr", 44100))).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    suite = build_hard_torture_suite()

    # 1. Inspect raw TP vs FP confidence distributions and threshold sweep
    print("=== 1. ONSET THRESHOLD SWEEP (zero retraining) ===")
    for thr in (0.42, 0.55, 0.65, 0.72, 0.78, 0.84):
        m50s, off50s, frs, aris = [], [], [], []
        tp_tot = pr_tot = gt_tot = 0
        for it in suite:
            ev = transcribe_waveform_h1(model, it["wav"], device=dev, on_thr=thr, fr_thr=0.40, off_thr=0.55)
            sc = score_events(it["gt"], ev, float(it["dur_s"]))
            if it["category"] != "silence":
                m50s.append(sc["m50"]); off50s.append(sc["off50"]); frs.append(sc["fr100"]); aris.append(sc["ari"])
                tp_tot += sc["tp50"]; pr_tot += sc["pred"]; gt_tot += sc["gt"]
        mp = tp_tot / max(1, pr_tot); mr = tp_tot / max(1, gt_tot)
        mf1 = 2 * mp * mr / max(1e-9, mp + mr)
        print(f"on_thr={thr:.2f} | 20-clip mean M50={np.mean(m50s):.4f} Off50={np.mean(off50s):.4f} Fr={np.mean(frs):.4f} ARI={np.mean(aris):.3f} | micro P={mp:.4f} R={mr:.4f} F1={mf1:.4f} ({tp_tot}/{pr_tot}/{gt_tot})")

    # 2. Inspect embedding cosine similarities (within-track vs cross-track) on multi-track & solo clips!
    print("\n=== 2. EMBEDDING COSINE SIMILARITY AUDIT (e_full, e_sym_only, e_anti_only) ===")
    with torch.no_grad():
        for it in suite:
            if it["category"] == "silence":
                continue
            w = it["wav"]
            rms = float(np.sqrt(np.mean(w * w)))
            wt = torch.from_numpy((w / rms).astype(np.float32)).unsqueeze(0)
            out = model(wt)
            emb = out["track_emb"][0].numpy()  # (T, 88, 16)
            gt = it["gt"]
            vecs = []
            tids = []
            for g in gt:
                k = int(g["pitch_midi"]) - 21
                f0 = max(0, int(round(float(g["onset_s"]) / 0.010)))
                f1 = min(emb.shape[0], max(f0 + 1, int(round(float(g["offset_s"]) / 0.010))))
                v = emb[f0:f1, k, :].mean(axis=0)
                vecs.append(v / max(float(np.linalg.norm(v)), 1e-8))
                tids.append(int(g["track_id"]))
            U = np.stack(vecs, axis=0)
            sim = U @ U.T
            e_sym_norm = float(np.mean(np.linalg.norm(U[:, :10], axis=1)))
            e_anti_norm = float(np.mean(np.linalg.norm(U[:, 10:], axis=1)))
            same_s, diff_s = [], []
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    if tids[i] == tids[j]:
                        same_s.append(float(sim[i, j]))
                    else:
                        diff_s.append(float(sim[i, j]))
            k_gt = len(set(tids))
            if k_gt >= 2 or it["id"] == "T14_2hand_solo_36st":
                sm = f"{np.median(same_s):+.3f} (min {np.min(same_s):+.3f})" if same_s else "n/a"
                dm = f"{np.median(diff_s):+.3f} (max {np.max(diff_s):+.3f})" if diff_s else "n/a"
                print(f"{it['id']:28s} k={k_gt} | ||sym||={e_sym_norm:.2f} ||anti||={e_anti_norm:.2f} | same_cos={sm:20s} | diff_cos={dm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
