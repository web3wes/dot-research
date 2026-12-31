#!/usr/bin/env python3
"""Head-to-head synthetic torture benchmark (`20` clips): Frozen `B3` vs `H0-JointSCM` vs `H1-StereoHarmNet`."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

BRANCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(BRANCH / "studies" / "G06_S3X_coupled_precision_clust"))

import eval_g06_s3x as evx
from h0_joint_scm import JointStereoSCMSolver
from h1_stereo_harmnet import StereoHarmNet, transcribe_waveform_h1
from synth_lab import build_hard_torture_suite, score_events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-idx", type=int, default=0)
    ap.add_argument("--skip-b3", action="store_true")
    ap.add_argument("--skip-h0", action="store_true")
    ap.add_argument("--h1-ckpt", type=str, default="")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    suite = build_hard_torture_suite()[args.from_idx :]

    b3_ctx = None
    if not args.skip_b3:
        ev6 = evx.load_mod("ev6_b", BRANCH / "benchmarks/G06/eval_g06_dev.py", evx.EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        tr, es = evx._all_tracked_paths(BRANCH, ev6, BRANCH / "studies/G06_S3X_coupled_precision_clust/eval_g06_s3x.py")
        ev3a = evx.load_mod("ev3a_b", tr["eval_g06_s3a"], es["eval_g06_s3a"])
        det_m = evx.load_mod("det_b", tr["g06_s3x_det"], es["g06_s3x_det"])
        s3a_det = evx.load_mod("s3a_det_b", tr["g06_s3a_det_arms"], es["g06_s3a_det_arms"])
        obs = evx.load_mod("obs_b", tr["G05_S3"], es["G05_S3"])
        cal_pack, s3_par, par_full, _ = ev3a._build_cal_pack(BRANCH, obs, ev6)
        b1_m = par_full["b1"]
        s1b_m = par_full["s1b"]
        s3b_m = par_full["s3b"]
        bank = par_full["s3a"].MultiResParsevalBankS3(sr=44100)
        cal = cal_pack["cal441_g4"]
        n_b = int(b1_m.N_B)
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(par_full["g04_s3"], s3_par)
        f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
        b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)
        b3_ctx = (det_m, bank, cal, s1b_m, s3b_m, b1_m, n_b, s3_par, par_full, ev6, s3a_det, b3_cfgs)

    h0 = None if args.skip_h0 else JointStereoSCMSolver(sr=44100)

    h1_model = None
    h1_dev = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")
    if args.h1_ckpt:
        ck = torch.load(args.h1_ckpt, map_location=h1_dev, weights_only=False)
        cfg = ck.get("config", {})
        h1_model = StereoHarmNet(
            d_model=int(cfg.get("d_model", 160)),
            n_emb_sym=int(cfg.get("n_emb_sym", 10)),
            n_emb_anti=int(cfg.get("n_emb_anti", 8)),
            sr=int(cfg.get("sr", 44100)),
        ).to(h1_dev).eval()
        h1_model.load_state_dict(ck["state_dict"])
        print(f"Loaded H1 checkpoint {args.h1_ckpt} (step={ck.get('step')}, d_model={cfg.get('d_model')}) on {h1_dev}")

    hdr = f"{'Clip':28s}"
    if b3_ctx:
        hdr += f" | {'B3 M50':>6s} {'Off50':>6s} {'Fr100':>6s} {'ARI':>5s} {'P/G':>6s}"
    if h0:
        hdr += f" | {'H0 M50':>6s} {'Off50':>6s} {'Fr100':>6s} {'ARI':>5s} {'P/G':>6s}"
    if h1_model:
        hdr += f" | {'H1 M50':>6s} {'Off50':>6s} {'Fr100':>6s} {'ARI':>5s} {'P/G':>6s} {'k':>3s} | {'M_only':>6s}"
    print(hdr)
    print("-" * len(hdr))

    b3_s, h0_s, h1_s, h1m_s = [], [], [], []
    t_b3 = t_h0 = t_h1 = 0.0

    for it in suite:
        w = it["wav"]
        gt = it["gt"]
        dur = float(it["dur_s"])
        line = f"{it['id']:28s}"

        if b3_ctx:
            det_m, bank, cal, s1b_m, s3b_m, b1_m, n_b, s3_par, par_full, ev6, s3a_det, b3_cfgs = b3_ctx
            t0 = time.perf_counter()
            fe = s1b_m.extract_bloch6_temporal_front_end(bank, w, hop_s=0.020)
            fe10 = s3b_m.extract_10ms_stereo_front_end(bank, w, b1_m._bloch6_from_z, n_b, hop_s=0.010)
            ev_b3, _, _ = det_m.run_g06s3x_track_clustered(
                w, bank, cal, fe, fe10, "S3X-0", True, s3_par, par_full, ev6, s3a_det, proxy_cache={}, b3_cfgs=b3_cfgs,
            )
            t_b3 += time.perf_counter() - t0
            sb = score_events(gt, ev_b3, dur)
            if it["category"] != "silence":
                b3_s.append(sb)
            line += f" | {sb['m50']:6.4f} {sb['off50']:6.4f} {sb['fr100']:6.4f} {sb['ari']:5.3f} {sb['pred']:2d}/{sb['gt']:<3d}"

        if h0:
            t0 = time.perf_counter()
            ev_h0 = h0.transcribe(w)
            t_h0 += time.perf_counter() - t0
            sh = score_events(gt, ev_h0, dur)
            if it["category"] != "silence":
                h0_s.append(sh)
            line += f" | {sh['m50']:6.4f} {sh['off50']:6.4f} {sh['fr100']:6.4f} {sh['ari']:5.3f} {sh['pred']:2d}/{sh['gt']:<3d}"

        if h1_model:
            t0 = time.perf_counter()
            ev_h1 = transcribe_waveform_h1(h1_model, w, device=h1_dev, include_inferred=True)
            t_h1 += time.perf_counter() - t0
            ev_h1m = [e for e in ev_h1 if e.get("p8_layer") == "measured"]
            s1 = score_events(gt, ev_h1, dur)
            s1m = score_events(gt, ev_h1m, dur)
            if it["category"] != "silence":
                h1_s.append(s1)
                h1m_s.append(s1m)
            line += f" | {s1['m50']:6.4f} {s1['off50']:6.4f} {s1['fr100']:6.4f} {s1['ari']:5.3f} {s1['pred']:2d}/{s1['gt']:<3d} {s1['k_hat']}/{s1['k_gt']} | {s1m['m50']:6.4f}"
        print(line)

    def _avg(lst: list[dict], k: str) -> float:
        return float(np.mean([x[k] for x in lst])) if lst else 0.0

    print("-" * len(hdr))
    ns_n = len(h1_s or b3_s or h0_s)
    foot = f"{f'MEAN ({ns_n} non-silent)':28s}"
    if b3_ctx:
        foot += f" | {_avg(b3_s,'m50'):6.4f} {_avg(b3_s,'off50'):6.4f} {_avg(b3_s,'fr100'):6.4f} {_avg(b3_s,'ari'):5.3f}       "
    if h0:
        foot += f" | {_avg(h0_s,'m50'):6.4f} {_avg(h0_s,'off50'):6.4f} {_avg(h0_s,'fr100'):6.4f} {_avg(h0_s,'ari'):5.3f}       "
    if h1_model:
        foot += f" | {_avg(h1_s,'m50'):6.4f} {_avg(h1_s,'off50'):6.4f} {_avg(h1_s,'fr100'):6.4f} {_avg(h1_s,'ari'):5.3f}            | {_avg(h1m_s,'m50'):6.4f}"
    print(foot)
    print(f"Wall time: B3={t_b3:.2f}s | H0={t_h0:.2f}s | H1={t_h1:.2f}s")

    if h1_model and len(suite) > 5:
        w6 = suite[5]["wav"]
        e_base = transcribe_waveform_h1(h1_model, w6, device=h1_dev)
        e_2x = transcribe_waveform_h1(h1_model, w6 * 2.0, device=h1_dev)
        e_sw = transcribe_waveform_h1(h1_model, w6[:, [1, 0]], device=h1_dev)
        k_base = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in e_base]
        k_2x = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in e_2x]
        k_sw = [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in e_sw]
        print(f"H1 exact symmetry on {suite[5]['id']}: n={len(e_base)} exact_2x={k_base == k_2x} exact_swap={k_base == k_sw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
