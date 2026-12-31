#!/usr/bin/env python3
"""Read-Only `S3a Oracle` Failure-Anatomy Probe (`G02-S3`, Entry 046 Guardrail #1).

Strictly `dev`-only (`sys.addaudithook` blocks `custodian_private`, `external_eval`,
`build_external_eval`, `general_separator_bank`, `pairing.json`, `composition.json`, `waves.npz`).
ZERO edits to frozen `B1` (`8a042700...`), `S1b` (`c659c0b3...`), or `S2b` (`cc7f49fa...`).
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH = ROOT / "R71-Branch-G" / "branch"
B1_PATH = BRANCH / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
B1_SHA = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def diagnose_fn(k: int, S: List[int], fit_S: Dict[str, Any], v6: np.ndarray, p_raw_db: np.ndarray, tbcr_db: np.ndarray, f_peak_h1: np.ndarray, h1_is_peak: np.ndarray, cal: Dict[str, Any], b1: Any, max_poly: int = 8) -> Tuple[str, Dict[str, Any]]:
    """Classify the EXACT gate inside `infer_frame_s3a` (`L1352–1554`) that blocked missing GT note `k`."""
    MIDI_LO = int(b1.MIDI_LO)
    N_B = int(b1.N_B)
    ki = k - MIDI_LO
    if len(S) >= max_poly:
        return "max_poly_cap", {}
    if not S or fit_S is None:
        return "empty_S_step1", {}
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
    vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
    res_pos = np.maximum(tot_h - vh_tot, 0.0)
    bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
    s_harm_mask = np.zeros(2 * N_B, dtype=bool)
    for ka in S:
        s_harm_mask |= cal["bmask_guard"][ka]
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
    b1_idx = cal["h1_band"][k]
    h1_free = not bool(s_harm_mask[b1_idx])
    h1_p = float(p_raw_db[ki, 0])
    tb1 = float(tbcr_db[ki, 0])
    h1_post = float(res_pos[b1_idx] / float(bg_post[b1_idx]))
    # Also check best single-channel (L vs R) residual SNR on `b1`!
    best_ch_post = max(
        float(max(v6[c, b1_idx] - fit_S["V_hat"][c, b1_idx], 0.0) / max(max(v6[c, N_B + b1_idx] - fit_S["V_hat"][c, N_B + b1_idx], 0.02 * v6[c, N_B + b1_idx]), fl))
        for c in (0, 1)
    )
    info = {"h1_rel_max": round(h1_p - p_frame_max, 1), "tb1": round(tb1, 1), "h1_post": round(h1_post, 1), "ch_post": round(best_ch_post, 1), "L_data": round(float(fit_S["L_data"]), 2)}
    if h1_p < p_frame_max - 34.0:
        return "buried_h1_gt34dB", info
    if b1._is_harmonic_subset_r234(k, S):
        # Check if opposite-ear vs parent
        parents = [ka for ka in S if (k - ka) in (12, 19, 24)]
        return f"subset_r234_rejected(+{k-parents[0]})", info
    if tb1 < 3.5 and h1_post < 3.5:
        if best_ch_post >= 5.0:
            return "tb1_low_MONAURAL_MASKED", info
        return "tb1_low_both_ears", info
    if k >= 97 and ((not h1_free) or h1_p < p_frame_max - 18.0):
        return "ultra_hi_k97_guard", info
    p_ref = float(np.max(p_raw_db[ki, 1:4]))
    h1_rel = float(h1_p - p_ref) if p_ref > -190.0 else 0.0
    h1_pass = (h1_rel >= float(cal["flat_floor_h1"])) and (tb1 >= 6.0)
    if h1_free and (not h1_pass) and (not bool(h1_is_peak[ki])):
        return "not_interior_peak", info
    upper_act = ((k + 12) in S) or ((k + 19) in S)
    h1_ok_post = (h1_rel >= float(cal["flat_floor_h1"])) and (h1_post >= 4.0)
    if not (h1_pass or h1_ok_post):
        if not (upper_act and h1_p >= s_p_h1_max - 30.0 and (tb1 >= 8.0 or h1_post >= 6.0)):
            return "flat_h1_or_post_fail", info
    u_excl = cal["bmask_harm"][k][:N_B] & (~s_harm_mask[:N_B])
    if not np.any(u_excl):
        return "u_excl_empty", info
    ratios = np.sort(res_pos[u_excl] / bg_post[u_excl])[::-1]
    n_tonal = int(np.sum(ratios >= 3.0))
    u_upper = u_excl.copy(); u_upper[b1_idx] = False
    n_tonal_up = int(np.sum((res_pos[u_upper] / bg_post[u_upper]) >= 3.0)) if np.any(u_upper) else 0
    # ct_err check
    fp_k = float(f_peak_h1[ki])
    ct_k = 1200.0 * math.log2(max(fp_k, 1.0) / b1.midi_to_hz(k)) if fp_k > 0 else 0.0
    ct_s = [1200.0 * math.log2(max(float(f_peak_h1[ka - MIDI_LO]), 1.0) / b1.midi_to_hz(ka)) for ka in S if float(f_peak_h1[ka - MIDI_LO]) > 0]
    ct_ref = float(np.clip(np.median(ct_s), -35.0, 35.0)) if ct_s else 0.0
    near_stiff = (not h1_free) or (b1_idx > 0 and bool(s_harm_mask[b1_idx - 1])) or (b1_idx + 1 < N_B and bool(s_harm_mask[b1_idx + 1]))
    susp = (k >= max(S) + 18) or (n_tonal_up == 0) or near_stiff
    if susp and k > 35 and abs(ct_k - ct_ref) > 25.0:
        return "ct_err_gt25ct", info
    has_up = any((float(p_raw_db[ki, hi]) >= h1_p - 25.0) and (float(tbcr_db[ki, hi]) >= 6.0) for hi in (1, 2, 3))
    allow_single = h1_free and h1_post >= 10.0 and h1_p >= s_p_h1_max - 24.0 and (k >= 97 or has_up or (k <= max(S) + 12 and h1_p >= p_ref - 6.0))
    if not (n_tonal >= 2 or allow_single):
        # Check if binaural channel has >=2 tonal exclusive bands!
        b_all = np.flatnonzero(cal["bmask_harm"][k][:N_B])
        n_ch_max = 0
        for c in (0, 1):
            # exclude only active notes strong on channel c
            cmask = np.zeros(N_B, dtype=bool)
            for ka in S:
                pk = fit_S["pol6_by_k"][ka]
                if pk[c] > 0.20 * max(pk[0] + pk[1], 1e-30):
                    cmask |= cal["bmask_guard"][ka][:N_B]
            uc = b_all[~cmask[b_all]]
            if len(uc) > 0:
                rc = np.maximum(v6[c, uc] - fit_S["V_hat"][c, uc], 0.0) / np.maximum(np.maximum(v6[c, N_B + uc] - fit_S["V_hat"][c, N_B + uc], 0.02 * v6[c, N_B + uc]), fl)
                n_ch_max = max(n_ch_max, int(np.sum(rc >= 3.0)))
        if n_ch_max >= 2:
            return "n_tonal_lt2_BINAURAL_RESCUABLE", info
        return "n_tonal_lt2", info
    if not h1_free:
        return "kronecker_gate_h1_stiff", info
    return "kronecker_gate_dj_df_dt", info


def main() -> int:
    install_guard()
    t0 = time.perf_counter()
    assert sha256_file(B1_PATH) == B1_SHA
    b1 = load_mod("b1_probe", B1_PATH)
    helpers = load_mod("h_probe", G01_ADAPTER)
    bank48 = b1.MultiResParsevalBankS3(48000)
    cal48 = b1.calibrate_s3_zero_shot(bank48)
    bank441 = b1.MultiResParsevalBankS3(44100)
    cal441 = b1.calibrate_s3_zero_shot(bank441)
    cal441_g01 = {**cal48, **b1.build_parametric_88key_basis_s3(bank441)}
    print("=== CAL441 THRESHOLDS ===")
    for k in ("flat_floor_h1", "tau_card", "tau_foc_soft", "tau_trim_soft", "tau_r2_s1", "tau_r2_w2", "tau_r34_s1", "tau_r34_w2", "tau_pol_eo", "tau_mod_eo"):
        print(f"  {k:16s} = {cal441[k]}")

    fn_tot = collections.Counter()
    fp_tot = collections.Counter()
    ldata_all: List[float] = []
    # Also compute exact oracle F1 if we ONLY sweep `tau` on `scores` (oracle threshold check!)
    tasks: List[Tuple[str, np.ndarray, int, List[Dict[str, Any]], float, Any, Dict[str, Any]]] = []
    mb = json.loads((G02_TB / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        am = json.loads((G02_TB / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        w, sr = sf.read(str(G02_TB / am["audio_relpath"]), dtype="float64", always_2d=True)
        tasks.append((slug, w * FS_REF, 44100, am["notes"], 0.015, bank441, cal441))
    for slug in ("gt_01_same_synth_pad_arp_1", "gt_06_doubled_pluck_lead_2", "gt_11_nonlinear_bus_comp_1"):
        gdir = G01_TB / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        w, sr = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gdir / ti["midi"], tn))
        tasks.append((slug, w * FS_REF, 44100, gt, 0.015, bank441, cal441_g01))
    ma = json.loads((G02_TA / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma["records"]:
        if rec["excerpt_id"].startswith(("M1_01", "M1_02", "M1_03", "M2_04")):
            w = np.load(G02_TA / rec["audio_relpath"], allow_pickle=False)
            tasks.append((rec["excerpt_id"], w, 48000, rec["notes"], 0.008, bank48, cal48))

    out_summary = {}
    for name, wav, sr, gt, gap, bank, cal in tasks:
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt})
        clusters: List[float] = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > gap:
                clusters.append(on)
        # Sample up to 60 clusters evenly on Tier B for fast (~45 s) exact anatomy
        if len(clusters) > 60:
            step = len(clusters) / 60.0
            sel_cl = [clusters[int(i * step)] for i in range(60)]
        else:
            sel_cl = clusters
        dur_tot = len(wav) / float(sr)
        fn_c = collections.Counter()
        fp_c = collections.Counter()
        ld_c = []
        tp = fp = fn = 0
        for ci, tc in enumerate(sel_cl):
            idx_orig = clusters.index(tc)
            t_nxt = clusters[idx_orig + 1] if (idx_orig + 1 < len(clusters)) else dur_tot
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_tot - 0.01) * sr).astype(np.int64)
            wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
            ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
            v6 = np.mean(ex["V_mr"], axis=0)
            pr = np.median(ex["P_raw_db"], axis=0)
            tb = np.median(ex["TBCR_db"], axis=0)
            S, sc, fit_S = b1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"])
            if fit_S is not None:
                ld_c.append(float(fit_S["L_data"]))
            gt_act = {int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
            S_set = set(S)
            tp += len(gt_act & S_set)
            for k in sorted(gt_act - S_set):
                fn += 1
                reason, _ = diagnose_fn(k, S, fit_S, v6, pr, tb, ex["f_peak_h1"], ex["h1_is_peak"], cal, b1)
                fn_c[reason] += 1
                fn_tot[reason] += 1
            for k in sorted(S_set - gt_act):
                fp += 1
                # Classify FP against gt_act
                diffs = [k - g for g in gt_act]
                if any(d in (-12, -19, -24, -28, -31, -36) for d in diffs):
                    tag = "subharm(-12/-19/-24)"
                elif any(d in (12, 19, 24, 28, 31, 36) for d in diffs):
                    tag = "overtone(+12/+19/+24)"
                elif any(abs(d) == 1 for d in diffs):
                    tag = "adj_semitone(±1)"
                elif any(abs(d) == 2 for d in diffs):
                    tag = "adj_whole(±2)"
                elif any(d in (7, -7, 5, -5) for d in diffs):
                    tag = "fifth_fourth(±5/±7)"
                else:
                    tag = "other_nonharm"
                fp_c[tag] += 1
                fp_tot[tag] += 1
        ldata_all.extend(ld_c)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        med_ld = float(np.median(ld_c)) if ld_c else 0.0
        print(f"\n[{name}] cl={len(sel_cl)}/{len(clusters)} F1={f1:.3f} (TP={tp} FP={fp} FN={fn}) med_Ldata={med_ld:.2f}")
        print("  FN:", fn_c.most_common(6))
        print("  FP:", fp_c.most_common(6))
        out_summary[name] = {"f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "med_Ldata": round(med_ld, 2), "fn_reasons": dict(fn_c), "fp_reasons": dict(fp_c)}

    print("\n=== AGGREGATE FN REASONS ===")
    for k, v in fn_tot.most_common():
        print(f"  {k:34s}: {v:4d} ({100.0*v/max(sum(fn_tot.values()),1):5.1f}%)")
    print("\n=== AGGREGATE FP REASONS ===")
    for k, v in fp_tot.most_common():
        print(f"  {k:34s}: {v:4d} ({100.0*v/max(sum(fp_tot.values()),1):5.1f}%)")
    print(f"\nL_data percentiles [10,50,90]: {np.percentile(ldata_all, [10,50,90]).round(2)}")
    out_p = Path(__file__).parent / "s3a_failure_anatomy.json"
    out_p.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "fn_tot": dict(fn_tot), "fp_tot": dict(fp_tot), "items": out_summary}, indent=2), encoding="utf-8")
    print(f"DONE wall={time.perf_counter()-t0:.1f}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
