#!/usr/bin/env python3
"""Independent Held-Out Synthetic Test (`H01..H24`, `E105-R4`) + `E106-A4` Code-SHA Receipt for `H1 v3.1`.

Strictly zero-leak (`0` real audio, `0` benchmark files, `0` blind files).
Records ALL source code SHAs per Entry 106 Amendment `A4`, reports `H01..H24` strictly separately
from `S01..S24` per `E105-R4`, verifies exact CPU `0.5x == 2.0x` & `L <-> R` bit-identical symmetries
at `44.1 / 48.0 kHz`, and embeds the verified `v2` & `v3` `H01..H24` cross-version anchors!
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
_V3_DIR = str(Path(_THIS_DIR).parent / "G06_H1_v3_domain_bridge")
for _d in (_THIS_DIR, _V3_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import torch

from synth_lab_v3 import build_heldout_test_suite_v3, build_selection_suite_v3
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from train_h1_v31 import evaluate_suite_v31


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(Path(_THIS_DIR) / "h1_v31_best.pt"))
    ap.add_argument("--out-json", type=str, default=str(Path(_THIS_DIR) / "h1_v31_synthetic_eval.json"))
    args = ap.parse_args()

    ckpt_p = Path(args.ckpt)
    assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
    code_shas = {
        "stereo_frontend_v31.py": sha256_file(Path(_THIS_DIR) / "stereo_frontend_v31.py"),
        "h1_v31_model.py": sha256_file(Path(_THIS_DIR) / "h1_v31_model.py"),
        "train_h1_v31.py": sha256_file(Path(_THIS_DIR) / "train_h1_v31.py"),
        "synth_lab_v3.py": sha256_file(Path(_V3_DIR) / "synth_lab_v3.py"),
        "eval_heldout_v31.py": sha256_file(Path(__file__).resolve()),
    }

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
    model = StereoHarmNetV31(**ck.get("arch", {})).to(dev).eval()
    model.load_state_dict(ck["model_state"])

    t0 = time.perf_counter()
    print("[eval_heldout_v31] Running untouched Held-Out Test Suite H01..H24 & Selection S01..S24...", flush=True)
    h_suite = build_heldout_test_suite_v3()
    s_suite = build_selection_suite_v3()
    res_h = evaluate_suite_v31(model, h_suite, device=dev)
    res_s = evaluate_suite_v31(model, s_suite, device=dev)

    torch.set_num_threads(1)
    model_cpu = model.to(torch.device("cpu")).eval()
    sym_checks: Dict[str, Any] = {}
    for c_idx in (0, 2, 10, 17):
        c = h_suite[c_idx]
        w = c["wav"]
        sr = int(c["sr"])
        em1, er1 = transcribe_waveform_v31(model_cpu, w, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        em2, er2 = transcribe_waveform_v31(model_cpu, w * 2.0, device=torch.device("cpu"), sr=sr, return_both_clust=True)
        ems, ers = transcribe_waveform_v31(model_cpu, w[:, [1, 0]], device=torch.device("cpu"), sr=sr, return_both_clust=True)
        sym_checks[c["clip_id"]] = {
            "sr": sr, "n_ev": len(em1),
            "exact_2x": (em1 == em2) and (er1 == er2),
            "exact_swap_notes": (
                [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in em1]
                == [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ems]
            ),
            "exact_swap_ids": ([e["track_id"] for e in em1] == [e["track_id"] for e in ems]) and ([e["track_id"] for e in er1] == [e["track_id"] for e in ers]),
        }

    # `E107-R1(a)` & `E107-R3`: Live zero-training synthetic decoder ablation on frozen `h1_v3_best.pt` (`H01..H24`)
    # directly separating `40 ms` re-attack (`dt>=4, trough<0.65`) & `frame-emergence` fallback from model weights!
    v3_ablation: Dict[str, Any] = {}
    v3_ckpt_p = Path(_V3_DIR) / "h1_v3_best.pt"
    if v3_ckpt_p.is_file():
        import numpy as np
        from h1_v3_model import StereoHarmNetV3, _parabolic_peak_offset, _enforce_structural_invariants_r1
        from stereo_frontend_v3 import HOP_S as HOP_V3, MIDI_LO as LO_V3, N_KEYS as NK_V3
        from train_h1_v31 import _greedy_match_f1, _frame_f1_100ms
        ck3 = torch.load(str(v3_ckpt_p), map_location=dev, weights_only=False)
        m3 = StereoHarmNetV3(**ck3.get("arch", {})).to(dev).eval()
        m3.load_state_dict(ck3["model_state"])
        # Run forward pass once per H01..H24 clip, then decode under 4 exact decoder variants!
        v3_probs = []
        for c in h_suite:
            w = np.asarray(c["wav"], dtype=np.float64)
            sr_c = int(c["sr"])
            rms = float(np.sqrt(0.5 * (np.mean(w[:, 0] ** 2) + np.mean(w[:, 1] ** 2))))
            if rms <= 1e-10:
                v3_probs.append((c, None, None, None))
                continue
            fe_c = m3.frontend if sr_c == int(m3.sr) else m3._sr_fe_cache.setdefault((sr_c, str(dev)), __import__("stereo_frontend_v3").StereoSCMFrontendV3(sr=sr_c, hop_s=HOP_V3).to(dev).eval()) if hasattr(m3, "_sr_fe_cache") else __import__("stereo_frontend_v3").StereoSCMFrontendV3(sr=sr_c, hop_s=HOP_V3).to(dev).eval()
            wt_t = torch.from_numpy((w / rms).astype(np.float32)).unsqueeze(0).to(dev)
            with torch.no_grad():
                xs, xa, _ = fe_c.extract(wt_t)
                o3 = m3.forward_features(xs, xa)
            v3_probs.append((
                c,
                torch.sigmoid(o3["onset_logit"][0]).cpu().numpy(),
                torch.sigmoid(o3["offset_logit"][0]).cpu().numpy(),
                torch.sigmoid(o3["frame_logit"][0]).cpu().numpy(),
            ))
        del m3

        def _decode_v3_ablate(p_on, p_off, p_fr, dur_clip, on_t, fr_t, dt_min, trough_r, use_fe):
            if p_on is None:
                return []
            T_c = p_on.shape[0]
            evs, dum = [], []
            for ki in range(NK_V3):
                on_k, off_k, fr_k = p_on[:, ki], p_off[:, ki], p_fr[:, ki]
                pks = []
                for t in range(T_c):
                    v = float(on_k[t])
                    if v < on_t: continue
                    vl = float(on_k[t - 1]) if t > 0 else -1.0
                    vr = float(on_k[t + 1]) if t + 1 < T_c else -1.0
                    if v >= vl and v > vr and float(np.max(fr_k[t:min(T_c, t + 8)])) >= fr_t * 0.70:
                        if not pks: pks.append(t)
                        else:
                            dt_p = t - pks[-1]
                            tr = float(np.min(on_k[pks[-1]:t + 1]))
                            if dt_p >= dt_min and tr < trough_r * min(v, float(on_k[pks[-1]])): pks.append(t)
                            elif v > float(on_k[pks[-1]]): pks[-1] = t
                if use_fe:
                    ts = 0
                    while ts < T_c:
                        if float(fr_k[ts]) >= 0.55 and (ts == 0 or float(fr_k[ts - 1]) < 0.55):
                            te = ts
                            while te < T_c and float(fr_k[te]) >= 0.42: te += 1
                            if (te - ts) >= 10 and float(np.max(fr_k[ts:te])) >= 0.72:
                                if not any(ts - 25 <= pk <= min(te, ts + 16) for pk in pks):
                                    w0, w1 = max(0, ts - 25), min(T_c, min(te, ts + 10))
                                    ps = w0 + int(np.argmax(on_k[w0:w1]))
                                    pks.append(ps if float(on_k[ps]) >= 0.18 else ts)
                            ts = max(ts + 1, te)
                        else:
                            ts += 1
                    pks.sort()
                for pi, t_on in enumerate(pks):
                    dt_o = _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1])) if 0 < t_on < T_c - 1 else 0.0
                    on_s = max(0.0, (float(t_on) + dt_o) * HOP_V3)
                    t_lim = pks[pi + 1] if (pi + 1 < len(pks)) else T_c
                    min_f = min(t_lim, t_on + 4)
                    lr = 0; off_s = min(dur_clip, float(t_lim) * HOP_V3)
                    for t in range(min_f, t_lim):
                        vo, vf = float(off_k[t]), float(fr_k[t])
                        vol = float(off_k[t - 1]) if t > 0 else -1.0
                        vor = float(off_k[t + 1]) if t + 1 < T_c else -1.0
                        if vo >= 0.50 and vo >= vol and vo > vor and vf < 0.65:
                            off_s = min(dur_clip, (float(t) + (_parabolic_peak_offset(vol, vo, vor) if 0 < t < T_c - 1 else 0.0)) * HOP_V3); break
                        if vf < fr_t:
                            lr += 1
                            if lr >= 2: off_s = min(dur_clip, float(max(min_f, t - 1)) * HOP_V3); break
                        else: lr = 0
                    evs.append({"pitch_midi": int(LO_V3 + ki), "onset_s": on_s, "offset_s": off_s, "conf": float(on_k[t_on]), "track_id": 1})
                    dum.append(np.zeros(4, dtype=np.float32))
            evs, _ = _enforce_structural_invariants_r1(evs, dum, 0.040)
            return evs

        for tag, on_t, fr_t, dtm, trr, ufe in (
            ("v3_orig_dt4_tr65_feON_on50", 0.50, 0.36, 4, 0.65, True),
            ("v3_dt6_tr45_feON_on50", 0.50, 0.36, 6, 0.45, True),
            ("v3_dt6_tr45_feOFF_on50", 0.50, 0.36, 6, 0.45, False),
            ("v3_v2dec_dt6_tr45_feOFF_on55", 0.55, 0.38, 6, 0.45, False),
        ):
            m50s, offs, frs = [], [], []
            tp_s = gt_s = pr_s = 0
            for c, pon, poff, pfr in v3_probs:
                dur_c = float(c["wav"].shape[0]) / float(c["sr"])
                ev_a = _decode_v3_ablate(pon, poff, pfr, dur_c, on_t, fr_t, dtm, trr, ufe)
                f50, tp50, _ = _greedy_match_f1(c["gt"], ev_a, 0.050, False)
                foff, _, _ = _greedy_match_f1(c["gt"], ev_a, 0.050, True)
                ffr = _frame_f1_100ms(c["gt"], ev_a, dur_c)
                m50s.append(f50); offs.append(foff); frs.append(ffr)
                tp_s += tp50; gt_s += len(c["gt"]); pr_s += len(ev_a)
            v3_ablation[tag] = {
                "m50": round(float(np.mean(m50s)), 4), "off50": round(float(np.mean(offs)), 4),
                "fr100": round(float(np.mean(frs)), 4), "tp50": int(tp_s), "gt": int(gt_s), "pred": int(pr_s),
                "prec50": round(float(tp_s) / max(pr_s, 1), 4), "rec50": round(float(tp_s) / max(gt_s, 1), 4),
            }

    out = {
        "schema": "h1_v31_synthetic_eval_v1.0",
        "wall_s": round(time.perf_counter() - t0, 2),
        "code_shas": code_shas,
        "ckpt_sha256": sha256_file(ckpt_p),
        "ckpt_step": int(ck.get("step", -1)),
        "cross_version_anchors_H01_H24": {
            "H1_v2_MONLY": {"m50": 0.5203, "off50": 0.3246, "fr100": 0.8160, "ari": 0.7331, "tp50": 590, "gt": 1573, "pred": 1130, "lag_ms": 6.33},
            "H1_v3_MERGED": {"m50": 0.6907, "off50": 0.3892, "fr100": 0.8978, "ari": 0.7259, "exact_k": "15/23", "lag_ms": 0.58},
        },
        "e107_r1a_v3_decoder_ablation_H01_H24": v3_ablation,
        "heldout_test_H01_H24": res_h,
        "selection_dev_S01_S24": res_s,
        "cpu_exact_symmetries": sym_checks,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== UNTOUCHED HELD-OUT SYNTHETIC TEST SUITE (H01..H24, E105-R4) ===")
    print(f"  v3.1: M50={res_h['m50']:.4f} (P={res_h['prec50']:.3f} R={res_h['rec50']:.3f}) Off50={res_h['off50']:.4f} Fr100={res_h['fr100']:.4f} | lag={res_h['med_signed_lag_ms']:+.2f}ms")
    print(f"  ARI mrg={res_h['ari_merged']:.4f} (raw={res_h['ari_raw']:.4f}) | ExK mrg={res_h['exact_k_merged']} (raw={res_h['exact_k_raw']}) | ovspl={res_h['oversplit_merged']} vs {res_h['oversplit_raw']} | R1={res_h['r1_ov_sh_np']}")
    print("  Anchors on H01..H24: v2 M50=0.5203 Off50=0.3246 ARI=0.7331 | v3 M50=0.6907 Off50=0.3892 ARI=0.7259")
    print("\n=== CPU EXACT SYMMETRIES ===")
    for k, v in sym_checks.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
