#!/usr/bin/env python3
"""Verify H1 v2 exact 48 kHz native parity, exact 2x/L<->R symmetry, and track-embedding ARI margins."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from h1_stereo_harmnet import StereoHarmNet, transcribe_waveform_h1
from synth_lab import build_hard_torture_suite, score_events


def main() -> int:
    ckpt = _THIS_DIR / (sys.argv[1] if len(sys.argv) > 1 else "h1_v2_best.pt")
    dev = torch.device("cpu")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    model = StereoHarmNet(
        d_model=int(cfg.get("d_model", 160)),
        n_emb_sym=int(cfg.get("n_emb_sym", 10)),
        n_emb_anti=int(cfg.get("n_emb_anti", 8)),
        sr=int(cfg.get("sr", 44100)),
    ).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    print(f"Loaded {ckpt.name} (step={ck.get('step')}, d_model={cfg.get('d_model')}, emb={cfg.get('n_emb_sym')}+{cfg.get('n_emb_anti')})")

    # 1. Exact 48 kHz vs 44.1 kHz native parity check on T06 & T18
    suite44 = build_hard_torture_suite(sr=44100)
    suite48 = build_hard_torture_suite(sr=48000)
    print("\n=== 1. NATIVE 48 kHz vs 44.1 kHz PARITY ===")
    for idx in (5, 17, 18):
        it44, it48 = suite44[idx], suite48[idx]
        ev44 = transcribe_waveform_h1(model, it44["wav"], device=dev, sr=44100)
        ev48 = transcribe_waveform_h1(model, it48["wav"], device=dev, sr=48000)
        s44 = score_events(it44["gt"], ev44, float(it44["dur_s"]))
        s48 = score_events(it48["gt"], ev48, float(it48["dur_s"]))
        print(f"  {it44['id']:28s} | 44.1k M50={s44['m50']:.4f} Off={s44['off50']:.4f} ARI={s44['ari']:.3f} | 48.0k M50={s48['m50']:.4f} Off={s48['off50']:.4f} ARI={s48['ari']:.3f}")

    # 2. Exact 2x scale & L <-> R channel swap symmetry on T06 (44.1k) & T18 (48k)
    print("\n=== 2. EXACT SCALE & L<->R SWAP SYMMETRY ===")
    for lbl, it, sr_v in (("T06@44.1k", suite44[5], 44100), ("T18@48.0k", suite48[17], 48000)):
        w = it["wav"]
        eb = transcribe_waveform_h1(model, w, device=dev, sr=sr_v)
        e2 = transcribe_waveform_h1(model, w * 2.0, device=dev, sr=sr_v)
        es = transcribe_waveform_h1(model, w[:, [1, 0]], device=dev, sr=sr_v)
        kb = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in eb]
        k2 = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in e2]
        ks = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in es]
        print(f"  {lbl}: n={len(eb)} exact_2x={kb == k2} exact_swap={kb == ks}")

    # 3. Embedding cosine similarity audit & dist_thr sweep
    print("\n=== 3. EMBEDDING COSINE SIMILARITY AUDIT (v2 unbottlenecked odd RMS) ===")
    cached_embs = []
    with torch.no_grad():
        for it in suite44:
            if it["category"] == "silence":
                continue
            w = it["wav"]
            rms = float(np.sqrt(np.mean(w * w)))
            wt = torch.from_numpy((w / rms).astype(np.float32)).unsqueeze(0)
            out = model(wt)
            emb = out["track_emb"][0].numpy()
            gt = it["gt"]
            vecs, tids = [], []
            for g in gt:
                k = int(g["pitch_midi"]) - 21
                f0 = max(0, int(round(float(g["onset_s"]) / 0.010)))
                f1 = min(emb.shape[0], max(f0 + 1, int(round(float(g["offset_s"]) / 0.010))))
                v = emb[f0:f1, k, :].mean(axis=0)
                vecs.append(v / max(float(np.linalg.norm(v)), 1e-8))
                tids.append(int(g["track_id"]))
            U = np.stack(vecs, axis=0)
            sim = U @ U.T
            ns = int(model.n_emb_sym)
            sn = float(np.mean(np.linalg.norm(U[:, :ns], axis=1)))
            an = float(np.mean(np.linalg.norm(U[:, ns:], axis=1)))
            same_s, diff_s = [], []
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    (same_s if tids[i] == tids[j] else diff_s).append(float(sim[i, j]))
            k_gt = len(set(tids))
            if k_gt >= 2 or it["id"] == "T14_2hand_solo_36st":
                sm = f"{np.median(same_s):+.3f} (min {np.min(same_s):+.3f})" if same_s else "n/a"
                dm = f"{np.median(diff_s):+.3f} (max {np.max(diff_s):+.3f})" if diff_s else "n/a"
                print(f"  {it['id']:28s} k={k_gt} | ||sym||={sn:.2f} ||anti||={an:.2f} | same={sm:20s} | diff={dm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
