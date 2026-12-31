#!/usr/bin/env python3
"""Independent Held-Out Synthetic Test Suite (`H01..H24`, `E105-R4`) & Exact Symmetry Verifier for `H1 v3`.

Strictly zero-leak (`0` real audio, `0` benchmark files, `0` blind files).
Evaluates `h1_v3_best.pt` on:
1. Untouched `Held-Out Synthetic Test Suite H01..H24` (seeds `99001..99024`, NEVER seen during training).
2. `Selection Dev Suite S01..S24` (seeds `19001..19024`, reported strictly separately per `E105-R4`).
3. Exact `E105-R1` structural invariants (`0` overlaps, `0` `<40 ms`, `0` nonpos),
   `E105-R2` `1`-factor `EMB_RAW` vs `EMB_MERGED` contrast (`ExactK`, `k_hat`, over-split ratio, `ARI`),
   and exact CPU `0.5x == 2.0x` & `L <-> R` bit-identical event symmetries at `44.1` and `48.0 kHz`.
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch

from synth_lab_v3 import build_heldout_test_suite_v3, build_selection_suite_v3
from h1_v3_model import StereoHarmNetV3, transcribe_waveform_v3
from train_h1_v3 import evaluate_suite_v3


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(Path(_THIS_DIR) / "h1_v3_best.pt"))
    ap.add_argument("--out-json", type=str, default=str(Path(_THIS_DIR) / "h1_v3_synthetic_eval.json"))
    ap.add_argument("--cpu-sym", action="store_true", default=True)
    args = ap.parse_args()

    ckpt_p = Path(args.ckpt)
    assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
    ckpt_sha = sha256_file(ckpt_p)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
    arch = ck.get("arch", {})
    model = StereoHarmNetV3(
        d_model=int(arch.get("d_model", 224)),
        n_heads=int(arch.get("n_heads", 8)),
        n_emb_sym=int(arch.get("n_emb_sym", 12)),
        n_emb_anti=int(arch.get("n_emb_anti", 12)),
    ).to(dev).eval()
    model.load_state_dict(ck["model_state"])

    t0 = time.perf_counter()
    print("[eval_heldout_v3] Building untouched Held-Out Test Suite H01..H24...", flush=True)
    h_suite = build_heldout_test_suite_v3()
    s_suite = build_selection_suite_v3()

    res_h = evaluate_suite_v3(model, h_suite, device=dev)
    res_s = evaluate_suite_v3(model, s_suite, device=dev)

    # Exact CPU-mode symmetries (`0.5x == 2.0x` and `L <-> R` at both 44.1 kHz & 48.0 kHz!)
    torch.set_num_threads(1)
    model_cpu = model.to(torch.device("cpu")).eval()
    sym_checks: Dict[str, Any] = {}
    for c_idx in (0, 2, 10, 17):  # ST-9c, slow pad, tight-pan 3trk, native 48 kHz!
        c = h_suite[c_idx]
        w = c["wav"]
        sr = int(c["sr"])
        em1, er1 = transcribe_waveform_v3(model_cpu, w, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        em2, er2 = transcribe_waveform_v3(model_cpu, w * 2.0, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        ems, ers = transcribe_waveform_v3(model_cpu, w[:, [1, 0]], device=torch.device("cpu"), sr=sr, return_both_clust=True)
        eq_2x = (em1 == em2) and (er1 == er2)
        eq_sw_notes = (
            [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in em1]
            == [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ems]
        )
        eq_sw_ids = ([e["track_id"] for e in em1] == [e["track_id"] for e in ems]) and ([e["track_id"] for e in er1] == [e["track_id"] for e in ers])
        sym_checks[c["clip_id"]] = {"sr": sr, "n_ev": len(em1), "exact_2x": eq_2x, "exact_swap_notes": eq_sw_notes, "exact_swap_ids": eq_sw_ids}

    out = {
        "schema": "h1_v3_synthetic_eval_v1.0",
        "wall_s": round(time.perf_counter() - t0, 2),
        "ckpt_sha256": ckpt_sha,
        "ckpt_step": int(ck.get("step", -1)),
        "heldout_test_H01_H24": res_h,
        "selection_dev_S01_S24": res_s,
        "cpu_exact_symmetries": sym_checks,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== UNTOUCHED HELD-OUT SYNTHETIC TEST SUITE (H01..H24, E105-R4) ===")
    print(f"  M50={res_h['m50']:.4f} Off50={res_h['off50']:.4f} Fr100={res_h['fr100']:.4f} | lag={res_h['med_signed_lag_ms']:+.2f}ms (abs={res_h['med_abs_lag_ms']:.2f}ms)")
    print(f"  ARI merged={res_h['ari_merged']:.4f} vs raw={res_h['ari_raw']:.4f} | ExactK merged={res_h['exact_k_merged']} vs raw={res_h['exact_k_raw']} | oversplit mrg={res_h['oversplit_merged']} vs raw={res_h['oversplit_raw']}")
    print(f"  E105-R1 invariants [ov, <40ms, nonpos]: {res_h['r1_ov_sh_np']}")
    print("\n=== SELECTION DEV SUITE (S01..S24, reported separately per E105-R4) ===")
    print(f"  M50={res_s['m50']:.4f} Off50={res_s['off50']:.4f} Fr100={res_s['fr100']:.4f} | ARI mrg={res_s['ari_merged']:.4f} (raw={res_s['ari_raw']:.4f}) ExK mrg={res_s['exact_k_merged']} (raw={res_s['exact_k_raw']})")
    print("\n=== CPU EXACT SYMMETRIES ===")
    for k, v in sym_checks.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
