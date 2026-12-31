#!/usr/bin/env python3
"""Targeted 30-s diagnostic on `g2d_01/03/04/06`, `gt_06`, `M1_01..03`:
1. Split `subset_r234_rejected` into `parent_is_FP_subharm` vs `parent_is_GT_same_pan` vs `parent_is_GT_cross_pan`.
2. For `subharm(-12/-19/-24)` FPs, measure real `P_raw_db` & `TBCR_db` on `H1..H5`, odd-vs-even `pol6` distance,
   and whether `k_fp` is in the **isolated GT stems** (true VST sub-oscillator/octave-down patch) vs purely synthesized
   by `infer_frame_s3a` (`Step 1` vs `Step 2`)!
3. Also report exact timing breakdown (`basis`, `cal`, `extract`, `infer_frame_s3a`) so we know where `328 s` went.
"""
from __future__ import annotations

import collections
import importlib.util
import json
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
                        raise PermissionError(f"[PROBE GUARD] Blocked {ev} on {s}")
    sys.addaudithook(_hook)


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _stokes3(v6: np.ndarray, bj: int) -> np.ndarray:
    v = v6[:, bj]
    tot = float(v[0] + v[1])
    if tot < 1e-30:
        return np.zeros(3)
    return np.array([(v[0] - v[1]) / tot, (v[2] - v[3]) / tot, (v[4] - v[5]) / tot])


def main() -> int:
    install_guard()
    t0 = time.perf_counter()
    b1 = load_mod("b1_p2", B1_PATH)
    helpers = load_mod("h_p2", G01_ADAPTER)
    t_b = time.perf_counter()
    bank441 = b1.MultiResParsevalBankS3(44100)
    cal441 = b1.calibrate_s3_zero_shot(bank441)
    t_c = time.perf_counter()
    print(f"cal441_wall={t_c - t_b:.2f}s", flush=True)

    bank48 = b1.MultiResParsevalBankS3(48000)
    cal48 = b1.calibrate_s3_zero_shot(bank48)
    print(f"cal48_wall={time.perf_counter() - t_c:.2f}s", flush=True)

    khb441 = cal441["key_h_band"]
    MLO = int(b1.MIDI_LO)

    t_ext = 0.0
    t_inf = 0.0

    # Check 15 evenly spaced clusters on g2d_01, g2d_03, g2d_04, g2d_06, gt_06
    for slug in ("g2d_01_2trk_keyscape_trilian_clean", "g2d_03_3trk_continuous_bed_lead_reentry", "g2d_04_3trk_acoustic_keys_bass_fm", "g2d_06_4trk_fullband_plate_comp", "gt_06_doubled_pluck_lead_2"):
        if slug.startswith("g2d_"):
            am = json.loads((G02_TB / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            wav, _ = sf.read(str(G02_TB / am["audio_relpath"]), dtype="float64", always_2d=True)
            wav = wav * FS_REF
            gt = am["notes"]
            # Check if isolated dry stems exist in dir or parent!
            sdir = G02_TB / "arrangements" / slug
        else:
            sdir = G01_TB / slug
            pg = json.loads((sdir / "production_graph.json").read_text(encoding="utf-8"))
            wav, _ = sf.read(str(sdir / "mix.wav"), dtype="float64", always_2d=True)
            wav = wav * FS_REF
            gt = []
            for tn, ti in pg["tracks"].items():
                gt.extend(helpers.parse_midi_notes(sdir / ti["midi"], tn))
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt})
        clusters = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > 0.015:
                clusters.append(on)
        sel = [clusters[int(i * len(clusters) / 15.0)] for i in range(15)]
        dur_tot = len(wav) / 44100.0
        sub_stats = collections.Counter()
        sub_h1_tb = []
        sub_h1_rel_p = []
        sub_h3_tb = []
        sub_h3_rel_p = []
        sub_dpol_eo = []
        sub_examples = []
        r234_stats = collections.Counter()
        r234_examples = []
        oth_dk = collections.Counter()
        oth_examples = []

        for tc in sel:
            idx = clusters.index(tc)
            t_nxt = clusters[idx + 1] if idx + 1 < len(clusters) else dur_tot
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * 44100).astype(np.int64)
            wb = (int(tc * 44100), int(min(len(wav), t_nxt * 44100))) if dur < 0.65 else None
            te0 = time.perf_counter()
            ex = bank441.extract(wav, centers_samp=c_pts, win_bounds=wb)
            t_ext += time.perf_counter() - te0
            v6 = np.mean(ex["V_mr"], axis=0)
            pr = np.median(ex["P_raw_db"], axis=0)
            tb = np.median(ex["TBCR_db"], axis=0)
            ti0 = time.perf_counter()
            S, sc, fit_S = b1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal441, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"])
            t_inf += time.perf_counter() - ti0
            gt_act = sorted({int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030})
            gt_set = set(gt_act)
            gt_trk = {int(n["pitch_midi"]): n.get("track_id", n.get("track", "?")) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
            S_set = set(S)

            # Inspect subharm FPs
            for k in S:
                if k in gt_set: continue
                children = [g for g in gt_act if (g - k) in (12, 19, 24)]
                if children:
                    dk_min = children[0] - k
                    sub_stats[f"dk=-{dk_min}"] += 1
                    ki = k - MLO
                    ci_g = children[0] - MLO
                    p_child = float(pr[ci_g, 0])
                    p_h1 = float(pr[ki, 0]); tb_h1 = float(tb[ki, 0])
                    p_h2 = float(pr[ki, 1]); tb_h2 = float(tb[ki, 1])
                    p_h3 = float(pr[ki, 2]); tb_h3 = float(tb[ki, 2])
                    p_h4 = float(pr[ki, 3]); tb_h4 = float(tb[ki, 3])
                    p_h5 = float(pr[ki, 4]); tb_h5 = float(tb[ki, 4])
                    dpol, mod_eo = b1._compute_eo_witnesses(v6, k, khb441, ex["mod_band_db"])
                    # Also check if k has STRONG h1 (>-12 dB rel child, tb>10) -> real octave-down sound!
                    if p_h1 >= p_child - 10.0 and tb_h1 >= 10.0:
                        sub_stats["STRONG_H1_REAL_AUDIO"] += 1
                    elif tb_h1 >= 6.0 and p_h1 >= p_child - 22.0:
                        sub_stats["MOD_H1"] += 1
                    else:
                        sub_stats["WEAK_OR_MISSING_H1_GHOST"] += 1
                    # Check if odd harmonics h1,h3,h5 are all weak
                    if tb_h3 < 4.0 and tb_h5 < 4.0:
                        sub_stats["NO_ODD_H3_H5"] += 1
                    # Check if ALL children are from same track
                    sub_h1_tb.append(tb_h1); sub_h1_rel_p.append(p_h1 - p_child)
                    sub_h3_tb.append(tb_h3); sub_h3_rel_p.append(p_h3 - p_child)
                    sub_dpol_eo.append(dpol)
                    if len(sub_examples) < 5:
                        sub_examples.append((round(tc, 2), k, children, [gt_trk[c] for c in children],
                                             f"h1={p_h1-p_child:+.1f}(tb={tb_h1:.1f})",
                                             f"h2={p_h2-p_child:+.1f}(tb={tb_h2:.1f})",
                                             f"h3={p_h3-p_child:+.1f}(tb={tb_h3:.1f})",
                                             f"h5={p_h5-p_child:+.1f}(tb={tb_h5:.1f})",
                                             f"dpol={dpol:.2f}"))
                else:
                    # Non-subharm FP
                    if not any((k - g) in (12, 19, 24) for g in gt_act):
                        for g in gt_act:
                            oth_dk[k - g] += 1
                        if len(oth_examples) < 4:
                            ki = k - MLO
                            oth_examples.append((round(tc, 2), k, gt_act, f"h1={pr[ki,0]:.1f}(tb={tb[ki,0]:.1f}) h2={pr[ki,1]:.1f}(tb={tb[ki,1]:.1f})"))

            # Inspect r234-blocked FNs
            for g in gt_act:
                if g in S_set: continue
                pars = [ka for ka in S if (g - ka) in (12, 19, 24)]
                if pars:
                    ka = pars[0]
                    dk = g - ka
                    if ka not in gt_set:
                        r234_stats[f"blocked_by_FP(+{dk})"] += 1
                    else:
                        # Measure Stokes distance between H1(ka) and H1(g)
                        b_lo = int(khb441[ka - MLO, 0]); b_hi = int(khb441[g - MLO, 0])
                        d_st = float(np.linalg.norm(_stokes3(v6, b_lo) - _stokes3(v6, b_hi))) if (b_lo >= 0 and b_hi >= 0) else 0.0
                        same_trk = (gt_trk.get(ka) == gt_trk.get(g))
                        tag = "same_trk" if same_trk else "diff_trk"
                        r234_stats[f"blocked_by_GT(+{dk},{tag},dSt={'>0.35' if d_st>0.35 else '<=0.35'})"] += 1
                        if len(r234_examples) < 4:
                            dpol, mod_eo = b1._compute_eo_witnesses(v6, ka, khb441, ex["mod_band_db"])
                            r234_examples.append((round(tc, 2), ka, g, f"+{dk}", tag, f"dSt={d_st:.2f}", f"dpol={dpol:.2f}", f"tb_g={tb[g-MLO,0]:.1f}"))

        print(f"\n=== {slug} ===", flush=True)
        print("  SUBHARM stats:", dict(sub_stats), flush=True)
        if sub_h1_rel_p:
            print(f"  SUBHARM med h1_rel={np.median(sub_h1_rel_p):+.1f}dB tb1={np.median(sub_h1_tb):.1f} | h3_rel={np.median(sub_h3_rel_p):+.1f}dB tb3={np.median(sub_h3_tb):.1f} | dpol_eo={np.median(sub_dpol_eo):.2f}", flush=True)
        for e in sub_examples:
            print("    SUB:", e, flush=True)
        print("  R234 FN stats:", dict(r234_stats), flush=True)
        for e in r234_examples:
            print("    R234:", e, flush=True)
        if slug in ("gt_06_doubled_pluck_lead_2", "g2d_01_2trk_keyscape_trilian_clean"):
            print("  OTH top dk:", oth_dk.most_common(10), flush=True)
            for e in oth_examples:
                print("    OTH:", e, flush=True)

    # Also check M1_01..03 and M2_04 r234 rejections with Stokes distance!
    ma = json.loads((G02_TA / "manifest.json").read_text(encoding="utf-8"))
    khb48 = cal48["key_h_band"]
    print("\n=== M1_01..03 & M2_04 R234 ===", flush=True)
    for rec in ma["records"]:
        if not rec["excerpt_id"].startswith(("M1_01", "M1_02", "M1_03", "M2_04")):
            continue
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
            S, _, _ = b1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"])
            gt_act = sorted({int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030})
            if set(S) != set(gt_act):
                # check d_stokes for missed
                miss = [g for g in gt_act if g not in S]
                info = []
                for g in miss:
                    pars = [ka for ka in S if (g - ka) in (12, 19, 24)]
                    if pars:
                        ka = pars[0]
                        d_st = float(np.linalg.norm(_stokes3(v6, int(khb48[ka - MLO, 0])) - _stokes3(v6, int(khb48[g - MLO, 0]))))
                        dpol, _ = b1._compute_eo_witnesses(v6, ka, khb48, ex["mod_band_db"])
                        info.append(f"{g}(+{g-ka} from {ka}, dSt={d_st:.2f}, dpol={dpol:.2f}, h1={pr[g-MLO,0]-pr[ka-MLO,0]:+.1f}dB)")
                    else:
                        info.append(f"{g}(free)")
                print(f"  {rec['excerpt_id'][:5]} c{ci} t={tc:.2f} GT={gt_act} S={S} MISS={info}", flush=True)

    print(f"\nTIMING: t_ext={t_ext:.2f}s t_inf={t_inf:.2f}s total={time.perf_counter()-t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
