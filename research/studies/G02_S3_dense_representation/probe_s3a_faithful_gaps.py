#!/usr/bin/env python3
"""Read-Only 25-s Probe on Pitch-Faithful `S3a` Gaps (`g2d_01/02`, `gt_01/02`, `M1_01..03`, `M2_04`)
+ Single-Note Synthetic Null Calibration Distribution (`stiff_chorus`, `stiff_stereo`, `b3_4gt8`, `pickup_comb`).

Measures:
1. Overtone FPs (`+12/+19/+24`) on `gt_01` & `g2d_02` (which `dk`, `d_pol_eo`, `mod_eo`, `h1_rel`, `tb1`, `dSt`).
2. `tb1_low_both_ears` & `n_tonal_lt2` FNs on `g2d_02` & `gt_01` (raw `tb1..tb4` vs post-sub `h1_post..h4_post`, `h1_rel_max`, track!).
3. Generalized `r in {2,3,4}` subset witness on `M1_01..03` TRUE cross-pan notes vs `26` synthetic single-note nulls!
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH = ROOT / "R71-Branch-G" / "branch"
B1_PATH = BRANCH / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
G01_ADAPTER = BRANCH / "benchmarks" / "G01" / "g01_s04_adapter.py"
G02_TA = BRANCH / "benchmarks" / "G02" / "tier_a_dev"
G02_TB = BRANCH / "benchmarks" / "G02" / "tier_b_dev"
G01_TB = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
FS_REF = 8388608.0

FORBIDDEN = ("custodian_private", "external_eval", "build_external_eval", "general_separator_bank", "pairing.json", "composition.json", "waves.npz")


def install_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(f"[GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _ild(v6: np.ndarray, bj: int) -> float:
    if bj < 0: return 0.0
    l, r = float(v6[0, bj]), float(v6[1, bj])
    return (l - r) / max(l + r, 1e-30)


def _stokes3(v6: np.ndarray, bj: int) -> np.ndarray:
    if bj < 0: return np.zeros(3)
    v = v6[:, bj]; t = max(float(v[0] + v[1]), 1e-30)
    return np.array([(v[0] - v[1]) / t, (v[2] - v[3]) / t, (v[4] - v[5]) / t])


def _ch_subset_witness(v6: np.ndarray, vh_base: np.ndarray, fl: float, ka: int, k_sub: int, S: List[int], cal: Dict[str, Any], b1: Any) -> Dict[str, float]:
    """Compare ILD/Stokes contrast & best-channel (L/R) residual gain for `(ka, k_sub)`."""
    N_B = int(b1.N_B); MLO = int(b1.MIDI_LO)
    khb = cal["key_h_band"]
    b_lo = int(khb[ka - MLO, 0]); b_hi = int(khb[k_sub - MLO, 0])
    # Collect non-shared harmonics of ka (exclude multiples of r = round(f_sub/f_lo))
    r = {12: 2, 19: 3, 24: 4}[k_sub - ka]
    non_sh = [int(khb[ka - MLO, h - 1]) for h in range(1, 9) if h % r != 0 and khb[ka - MLO, h - 1] >= 0]
    sh = [int(khb[ka - MLO, h - 1]) for h in range(r, 13, r) if khb[ka - MLO, h - 1] >= 0]
    ild_lo = _ild(v6, b_lo); ild_hi = _ild(v6, b_hi)
    # Power-weighted mean ILD of non-shared harmonics of ka
    if non_sh:
        ws = np.array([float(v6[0, b] + v6[1, b]) for b in non_sh])
        ild_ns = sum(ws[i] * _ild(v6, non_sh[i]) for i in range(len(non_sh))) / max(float(np.sum(ws)), 1e-30)
        st_ns = sum(ws[i] * _stokes3(v6, non_sh[i]) for i in range(len(non_sh))) / max(float(np.sum(ws)), 1e-30)
    else:
        ild_ns = ild_lo; st_ns = _stokes3(v6, b_lo)
    # Best-channel (L vs R) excess on k_sub h=1,2 vs noise
    res_l = max(float(v6[0, b_hi] - vh_base[0, b_hi]), 0.0)
    res_r = max(float(v6[1, b_hi] - vh_base[1, b_hi]), 0.0)
    bg_l = max(float(v6[0, N_B + b_hi]), fl)
    bg_r = max(float(v6[1, N_B + b_hi]), fl)
    # Also check k_sub's ratio of power in the OPPOSITE ear of ka vs ka's own h1!
    opp_c = 1 if ild_ns > 0 else 0
    same_c = 1 - opp_c
    # Normalized ILD shift on shared harmonic h1(k_sub)
    d_ild_h1 = abs(ild_hi - ild_ns)
    d_st_h1 = float(np.linalg.norm(_stokes3(v6, b_hi) - st_ns))
    # Max single-channel (L/R) fractional residual power on b_hi
    frac_opp = max(float(v6[opp_c, b_hi] - vh_base[opp_c, b_hi]), 0.0) / max(float(v6[opp_c, b_hi]) + fl, 1e-30)
    snr_opp = max(float(v6[opp_c, b_hi] - vh_base[opp_c, b_hi]), 0.0) / max(max(float(v6[opp_c, N_B + b_hi] - vh_base[opp_c, N_B + b_hi]), 0.02 * float(v6[opp_c, N_B + b_hi])), fl)
    snr_best = max(res_l / bg_l, res_r / bg_r)
    return {"d_ild": d_ild_h1, "d_st": d_st_h1, "frac_opp": frac_opp, "snr_opp": snr_opp, "snr_best": snr_best}


def main() -> int:
    install_guard()
    t0 = time.perf_counter()
    b1 = load_mod("b1_fg", B1_PATH)
    helpers = load_mod("h_fg", G01_ADAPTER)
    bank441 = b1.MultiResParsevalBankS3(44100)
    cal441 = b1.calibrate_s3_zero_shot(bank441)
    bank48 = b1.MultiResParsevalBankS3(48000)
    cal48 = b1.calibrate_s3_zero_shot(bank48)
    MLO = int(b1.MIDI_LO); N_B = int(b1.N_B)

    # 1. Measure null distributions of `_ch_subset_witness` across all 26 synthetic single-note nulls!
    rng = np.random.default_rng(20261218)
    null_specs = [
        ("dark", 24), ("dark", 40), ("dark", 72), ("dark", 108),
        ("bright_saw", 36), ("bright_saw", 45), ("bright_saw", 57),
        ("pickup_comb", 40), ("pickup_comb", 45), ("pickup_comb", 52),
        ("stiff_chorus", 40), ("stiff_chorus", 52),
        ("pwm_sweep", 52), ("tube5_single", 52),
        ("mallet_thump", 64),
        ("stiff_stereo", 28), ("stiff_stereo", 40), ("stiff_stereo", 48),
        ("b3_4gt8", 40), ("b3_4gt8", 45), ("b3_4gt8", 52),
        ("vibrato35", 48), ("vibrato35", 62),
        ("pick_noise", 45), ("formant_h3", 48), ("hollow", 43),
    ]
    c_pts = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    null_dild = []; null_dst = []; null_snro = []; null_top = []
    for kind, k1 in null_specs:
        w = b1._synth_null_note_s3(kind, k1, 48000, rng)
        ex = bank48.extract(w, centers_samp=c_pts)
        v6 = np.mean(ex["V_mr"], axis=0); tb = np.median(ex["TBCR_db"], axis=0)
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        fit1 = b1.fit_kronecker_m1_cos6(v6, [k1], cal48["A_k"], b1._build_frame_w_noise(v6), fl, n_outer=3, mm_per_outer=10)
        for dk in (12, 19, 24):
            ks = k1 + dk
            if ks > 108 or float(tb[ks - MLO, 0]) < 3.5: continue
            m = _ch_subset_witness(v6, fit1["V_hat"], fl, k1, ks, [k1], cal48, b1)
            null_dild.append(m["d_ild"]); null_dst.append(m["d_st"]); null_snro.append(m["snr_opp"])
            null_top.append((m["d_ild"], kind, k1, dk, m))
    null_top.sort(reverse=True, key=lambda x: x[0])
    print(f"=== NULL SINGLE-NOTE SUBSET WITNESS (n={len(null_dild)}) ===")
    print(f"  max d_ild={max(null_dild):.3f} | p95={np.percentile(null_dild,95):.3f} | max d_st={max(null_dst):.3f} | max snr_opp={max(null_snro):.1f}")
    for _, kind, k1, dk, m in null_top[:6]:
        print(f"    {kind:13s} k={k1}+{dk}: d_ild={m['d_ild']:.3f} d_st={m['d_st']:.3f} frac_opp={m['frac_opp']:.2f} snr_opp={m['snr_opp']:.1f}")

    # 2. Check M1_01..03 TRUE missed r234 notes!
    ma = json.loads((G02_TA / "manifest.json").read_text(encoding="utf-8"))
    print("\n=== M1_01..03 MISSED R234 NOTES ===")
    for rec in ma["records"]:
        if not rec["excerpt_id"].startswith(("M1_01", "M1_02", "M1_03")): continue
        w = np.load(G02_TA / rec["audio_relpath"], allow_pickle=False)
        gt = rec["notes"]
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt})
        clusters = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > 0.008: clusters.append(on)
        dur_tot = len(w) / 48000.0
        for ci, tc in enumerate(clusters):
            t_nxt = clusters[ci + 1] if ci + 1 < len(clusters) else dur_tot
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * 48000).astype(np.int64)
            ex = bank48.extract(w, centers_samp=c_pts)
            v6 = np.mean(ex["V_mr"], axis=0); pr = np.median(ex["P_raw_db"], axis=0); tb = np.median(ex["TBCR_db"], axis=0)
            S, _, fit_S = b1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"])
            fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
            gt_act = sorted({int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030})
            for g in gt_act:
                if g in S: continue
                pars = [ka for ka in S if (g - ka) in (12, 19, 24)]
                if not pars: continue
                ka = pars[0]
                m = _ch_subset_witness(v6, fit_S["V_hat"], fl, ka, g, S, cal48, b1)
                print(f"  {rec['excerpt_id'][:5]} c{ci} {ka}+{g-ka}->{g} (par_gt={ka in gt_act}): d_ild={m['d_ild']:.3f} d_st={m['d_st']:.3f} frac_opp={m['frac_opp']:.2f} snr_opp={m['snr_opp']:.1f} tb1={tb[g-MLO,0]:.1f}")

    # 3. Check g2d_02 & gt_01 overtone FPs AND tb1_low FNs (15 clusters each)
    for slug in ("g2d_02_2trk_synth_pad_pluck_plate", "gt_01_same_synth_pad_arp_1"):
        if slug.startswith("g2d_"):
            am = json.loads((G02_TB / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            w, _ = sf.read(str(G02_TB / am["audio_relpath"]), dtype="float64", always_2d=True)
            gt = am["notes"]
        else:
            gdir = G01_TB / slug
            pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
            w, _ = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
            gt = [n for tn, ti in pg["tracks"].items() for n in helpers.parse_midi_notes(gdir / ti["midi"], tn)]
        w = w * FS_REF
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt})
        clusters = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > 0.015: clusters.append(on)
        sel = [clusters[int(i * len(clusters) / 15.0)] for i in range(15)]
        dur_tot = len(w) / 44100.0
        ov_dk = collections.Counter(); ov_ex = []; tb_ex = []
        for tc in sel:
            idx = clusters.index(tc)
            t_nxt = clusters[idx + 1] if idx + 1 < len(clusters) else dur_tot
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * 44100).astype(np.int64)
            wb = (int(tc * 44100), int(min(len(w), t_nxt * 44100))) if dur < 0.65 else None
            ex = bank441.extract(w, centers_samp=c_pts, win_bounds=wb)
            v6 = np.mean(ex["V_mr"], axis=0); pr = np.median(ex["P_raw_db"], axis=0); tb = np.median(ex["TBCR_db"], axis=0)
            S, _, fit_S = b1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal441, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"])
            gt_act = sorted({int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030})
            gt_trk = {int(n["pitch_midi"]): n.get("track_id", n.get("track", "?")) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
            p_max = float(np.max(pr[:, :4]))
            for k in S:
                if k in gt_act: continue
                pars = [g for g in gt_act if (k - g) in (12, 19, 24, 28, 31, 36)]
                if pars:
                    dk = k - pars[0]; ov_dk[dk] += 1
                    if len(ov_ex) < 6:
                        dpol, mod_eo = b1._compute_eo_witnesses(v6, pars[0], cal441["key_h_band"], ex["mod_band_db"])
                        ov_ex.append((round(tc, 2), f"{pars[0]}+{dk}->{k}", f"h1_rel={pr[k-MLO,0]-pr[pars[0]-MLO,0]:+.1f}dB", f"tb1={tb[k-MLO,0]:.1f}", f"dpol={dpol:.2f}", f"mod={mod_eo:.2f}"))
            for g in gt_act:
                if g in S: continue
                ki = g - MLO
                if float(tb[ki, 0]) < 3.5 and float(pr[ki, 0]) >= p_max - 34.0 and len(tb_ex) < 6:
                    tb_ex.append((round(tc, 2), g, gt_trk.get(g), f"rel_max={pr[ki,0]-p_max:+.1f}dB", f"tb1..4={[round(float(tb[ki,h]),1) for h in range(4)]}"))
        print(f"\n=== {slug} ===")
        print("  OVERTONE FP dk:", sorted(ov_dk.items()))
        for e in ov_ex: print("    OV:", e)
        print("  TB1_LOW FN samples:")
        for e in tb_ex: print("    TB:", e)

    print(f"\nDONE wall={time.perf_counter()-t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
