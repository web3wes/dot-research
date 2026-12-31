#!/usr/bin/env python3
"""Verify ACTUAL production `wkr._decode_v6_survival_bond_k1` & `amp.verify_fundamental_subharmonic_and_overtones`
against all 11 disjoint `Stage4A-Val` suites AND audit `prune_acoustic_midi_ghosts` `rest_thr_db` vs `Ctrl_ReverbRest_06`."""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
STUDIES = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"

for _p in (
    ASS_ROOT,
    STUDIES / "G07_stage4a_pathc_b4da_production_realism",
    STUDIES / "G07_stage3_4a_b4_step3_compat",
    STUDIES / "G07_stage3_1_infra",
    STUDIES / "G06_H1_v74_pareto_reconcile",
    STUDIES / "G06_H1_v73_wet_dense_universal",
    STUDIES / "G06_H1_v7_real_stems_universal",
    STUDIES / "G06_H1_v6_universal_leap",
    STUDIES / "G06_H1_v5_offline_leap",
    STUDIES / "G06_H1_v4_real_sf2",
    STUDIES / "G06_H1_v31_clean_bridge",
    STUDIES / "G06_H1_joint_scene",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import soundfile as sf
import torch

import audio_midi_pro as amp
import b4_step3_bridge as b4_mod
import eval_stage4a_gate as ev4a
import hybrid_b4_step3_bridge as hbr
import hybrid_b4_step3_worker as wkr
import sf2_real_lab_v4 as sfl
import stage4a_pathc_data_lab as s4d
from train_h1_v31 import _frame_f1_100ms, _greedy_match_f1

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def _avg_list(xs: List[float]) -> float:
    return (sum(xs) / float(len(xs))) if xs else 0.0


def eval_decoder_on_suites(
    bridge: Any,
    suites: Dict[str, List[Dict[str, Any]]],
    suite_names: Sequence[str],
    decode_fn,
    cache_raw: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    out = {}
    for sname in suite_names:
        items = suites.get(sname) or []
        m50s, frs, precs, recs = [], [], [], []
        rest_fp = sc_retrig = oct_fp = n_pred = n_gt = 0
        for idx, it in enumerate(items):
            cid = f"{sname}_{idx:02d}"
            wav = it["wav"]
            gt = it["gt"]
            sr = int(it["sr"])
            dur_s = float(wav.shape[0]) / float(sr)
            if cid not in cache_raw:
                cache_raw[cid] = wkr._run_b4_raw_prob_pass(bridge, wav, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
            raw = cache_raw[cid]
            if raw is None:
                ev = []
            else:
                ev = decode_fn(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
            n_pred += len(ev)
            n_gt += len(gt)
            meta = it.get("meta") or {}
            if meta.get("rest_windows_s"):
                rest_fp += ev4a._count_rest_fps(ev, meta["rest_windows_s"])
            if sname == "Ctrl_SidechainRetrig_06":
                sc_retrig += ev4a._count_sidechain_interior_reonsets(gt, ev)
            if gt:
                f50, _, p50 = _greedy_match_f1(gt, ev, 0.050, False)
                ffr = _frame_f1_100ms(gt, ev, dur_s)
                tp = len(p50)
                m50s.append(f50)
                frs.append(ffr)
                precs.append(tp / max(1, len(ev)))
                recs.append(tp / max(1, len(gt)))
                oct_fp += ev4a._count_oct_ghost_fps(gt, ev)["fp_oct_total"]
        out[sname] = {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "m50": round(_avg_list(m50s), 4),
            "m50_min": round(min(m50s), 4) if m50s else 0.0,
            "fr100": round(_avg_list(frs), 4),
            "prec": round(_avg_list(precs), 4),
            "rec": round(_avg_list(recs), 4),
            "rest_fp": rest_fp,
            "sc_retrig": sc_retrig,
            "oct_fp": oct_fp,
        }
    return out


def audit_rest_pruner_on_wav(
    bridge: Any,
    label: str,
    wav_stereo: np.ndarray,
    sr: int,
    pre_tune_cents: float = 0.0,
) -> Dict[str, Any]:
    """Run prod `v6_survival_bond` + inspect EVERY note pruned by `prune_acoustic_midi_ghosts` Step 1 (`rest_thr_db`)."""
    arr = np.asarray(wav_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr]).astype(np.float32)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1).astype(np.float32)
    seg_440, r_tune = hbr.varispeed_center_audio_to_a440(arr, pre_tune_cents, sr=sr)
    # Run in 36s macro windows if > 60s
    dur_s = float(len(seg_440)) / float(sr)
    evs: List[Dict[str, Any]] = []
    if dur_s <= 60.0:
        raw = wkr._run_b4_raw_prob_pass(bridge, seg_440, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        if raw is not None:
            evs = wkr._decode_v6_survival_bond_k1(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
    else:
        win_n = int(round(36.0 * sr))
        ov_n = int(round(3.0 * sr))
        step_n = win_n - ov_n
        win_lists, win_bounds = [], []
        pos = 0
        while pos < len(seg_440):
            end = min(len(seg_440), pos + win_n)
            if (len(seg_440) - end) < int(round(4.0 * sr)) and end < len(seg_440):
                end = len(seg_440)
            t_off, t_end = float(pos) / float(sr), float(end) / float(sr)
            raw = wkr._run_b4_raw_prob_pass(bridge, seg_440[pos:end], sr=sr, chunk_s=12.0, long_chunk_s=6.0)
            w_ev = []
            if raw is not None:
                for e in wkr._decode_v6_survival_bond_k1(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])):
                    w_ev.append({"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]) + t_off, "offset_s": float(e["offset_s"]) + t_off, "track_id": 1})
            win_lists.append(w_ev)
            win_bounds.append((t_off, t_end))
            if end >= len(seg_440):
                break
            pos += step_n
        evs = wkr.stitch_overlapped_b4_events(win_lists, win_bounds, overlap_s=3.0)

    notes = []
    for e in evs:
        st = float(e["onset_s"]) / r_tune
        en = float(e["offset_s"]) / r_tune
        if (en - st) >= 0.035:
            notes.append({"pitch": int(e["pitch_midi"]), "start": st, "end": en, "vel": 96})

    # Replicate Step 1 math exactly
    st_pow = 0.5 * (arr[:, 0].astype(np.float64) ** 2 + arr[:, 1].astype(np.float64) ** 2)
    hop25 = max(64, int(round(0.025 * sr)))
    n25 = len(arr) // hop25
    # REDUCTION_OK: axis=25ms_frame_power_rms | risk=none_diagnostics_mirror_of_amp_L10537 | preserved=full_per_frame_array
    st_rms25 = 10.0 * np.log10(np.mean(st_pow[: n25 * hop25].reshape(n25, hop25), axis=1, dtype=np.float64) + 1e-18)
    act25 = st_rms25 > -56.0
    p95_db = float(np.percentile(st_rms25[act25], 95)) if np.any(act25) else -120.0
    p50_db = float(np.percentile(st_rms25[act25], 50)) if np.any(act25) else -120.0
    p10_db = float(np.percentile(st_rms25[act25], 10)) if np.any(act25) else -120.0
    rest_thr_db = min(-50.0, p95_db - 21.0)
    tun_st = float(pre_tune_cents) / 100.0

    pruned_details = []
    for n in notes:
        i0 = max(0, int(math.floor((n["start"] - 0.02) * sr / hop25)))
        i1 = min(n25, max(i0 + 1, int(math.ceil((n["end"] + 0.02) * sr / hop25))))
        pk_db = float(np.max(st_rms25[i0:i1]))
        if pk_db < rest_thr_db:
            h1_db, h2_db = amp._nb_f0_h2_signal_db(arr, sr, int(n["pitch"]), float(n["start"]), float(n["end"]), tun_st)
            # Measure local spectral background around f0 (`+-1..2.5 st`) using same narrowband helper
            nb_lo, _ = amp._nb_f0_h2_signal_db(arr, sr, max(21, int(n["pitch"]) - 2), float(n["start"]), float(n["end"]), tun_st)
            nb_hi, _ = amp._nb_f0_h2_signal_db(arr, sr, min(108, int(n["pitch"]) + 2), float(n["start"]), float(n["end"]), tun_st)
            h1_rel = max(h1_db, h2_db) - pk_db
            h1_contrast = h1_db - min(nb_lo, nb_hi)
            pruned_details.append({
                "pitch": nn(int(n["pitch"])),
                "t0": round(float(n["start"]), 2),
                "t1": round(float(n["end"]), 2),
                "dur": round(float(n["end"] - n["start"]), 2),
                "pk_db": round(pk_db, 1),
                "h1_db": round(h1_db, 1),
                "h2_db": round(h2_db, 1),
                "h1_vs_pk": round(h1_rel, 1),
                "h1_contrast": round(h1_contrast, 1),
            })

    strong_tonal = [d for d in pruned_details if d["h1_vs_pk"] >= -14.0 and d["pk_db"] >= -65.0]
    very_quiet = [d for d in pruned_details if d["pk_db"] < -65.0]
    return {
        "label": label,
        "n_notes_raw": len(notes),
        "p95_db": round(p95_db, 1),
        "p50_db": round(p50_db, 1),
        "p10_db": round(p10_db, 1),
        "rest_thr_db": round(rest_thr_db, 1),
        "n_rest_pruned": len(pruned_details),
        "n_strong_tonal_gt_m65": len(strong_tonal),
        "n_very_quiet_lt_m65": len(very_quiet),
        "pk_db_min": min((d["pk_db"] for d in pruned_details), default=None),
        "pk_db_max": max((d["pk_db"] for d in pruned_details), default=None),
        "sample_strong": strong_tonal[:12],
        "sample_weak": [d for d in pruned_details if d not in strong_tonal][:8],
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = b4_mod.HybridB4Step3Bridge(device=device)
    swapper = wkr._B4CheckpointSwapper(bridge)
    swapper.select("b4_sepfree_6b")

    val_bank = sfl.load_val_sf2_bank(DOT_ROOT)
    suites = s4d.build_disjoint_stage4a_val_suites(val_bank, sr=44100)
    target_suites = [
        "Ctrl_ReverbRest_06",
        "Ctrl_SidechainRetrig_06",
        "Ctrl_NoisePerc_04",
        "Ctrl_OctNull_08",
        "Clean_TimGM6mb_R24",
        "Clean_SlowSwell_01_08",
        "ProdReal_DarkLPFKeys_16",
        "ProdReal_SidechainPad_16",
        "ProdReal_BreathySwell_16",
        "Prot_DoubledOctaves_08",
        "Prot_JazzMinor2nd_08",
    ]
    cache_raw: Dict[str, Dict[str, Any]] = {}
    res_base = eval_decoder_on_suites(bridge, suites, target_suites, wkr._decode_v6_guarded_soft_k1, cache_raw)
    res_prod = eval_decoder_on_suites(bridge, suites, target_suites, wkr._decode_v6_survival_bond_k1, cache_raw)

    print("=== PART 1: PRODUCTION `wkr._decode_v6_survival_bond_k1` (WITH pk_fr<0.78) VS BASE ===", flush=True)
    print(f"{'Suite':26s} | {'Base m50(min)/fr100/P/R':28s} | {'Prod m50(min)/fr100/P/R':28s} | {'FP_ctrl (base->prod)'}", flush=True)
    for sn in target_suites:
        b, f = res_base[sn], res_prod[sn]
        fp_s = f"rest={b['rest_fp']}->{f['rest_fp']} sc={b['sc_retrig']}->{f['sc_retrig']} oct={b['oct_fp']}->{f['oct_fp']} n={b['n_pred']}->{f['n_pred']}"
        print(
            f"{sn:26s} | {b['m50']:.3f}({b['m50_min']:.2f})/{b['fr100']:.3f}/{b['prec']:.3f}/{b['rec']:.3f} | "
            f"{f['m50']:.3f}({f['m50_min']:.2f})/{f['fr100']:.3f}/{f['prec']:.3f}/{f['rec']:.3f} | {fp_s}",
            flush=True,
        )

    print("\n=== PART 2: PRODUCTION `amp.verify_fundamental_subharmonic_and_overtones` (WITH COPRIME H2/H3) ===", flush=True)
    x_h, sr_h = sf.read(str(SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav"), dtype="float32", always_2d=True)
    seg_h = x_h[int(1.0 * sr_h) : int(14.0 * sr_h)]
    raw_h = wkr._run_b4_raw_prob_pass(bridge, seg_h, sr=sr_h, chunk_s=12.0, long_chunk_s=6.0)
    ev_h = wkr._decode_v6_survival_bond_k1(raw_h["p_on"], raw_h["p_off"], raw_h["p_fr"], raw_h["s0_med"], raw_h["s0_long"], float(raw_h["dur_s"]))
    daw_h = [{"pitch": int(e["pitch_midi"]), "start": float(e["onset_s"]), "end": float(e["offset_s"]), "vel": 96} for e in ev_h if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035]
    out_h_prod, st_hp = amp.verify_fundamental_subharmonic_and_overtones(daw_h, seg_h, sr=sr_h)
    print("  GIRL_1B raw  :", dict(sorted((nn(k), v) for k, v in Counter(n["pitch"] for n in daw_h).items())), flush=True)
    print("  GIRL_1B prod :", dict(sorted((nn(k), v) for k, v in Counter(n["pitch"] for n in out_h_prod).items())), "| stats=", st_hp, flush=True)

    for sn in ("Ctrl_OctNull_08", "Prot_DoubledOctaves_08", "Clean_TimGM6mb_R24", "ProdReal_DarkLPFKeys_16"):
        items = suites[sn]
        m50_raw, m50_hyg, oct_raw, oct_hyg = [], [], 0, 0
        for idx, it in enumerate(items):
            cid = f"{sn}_{idx:02d}"
            raw = cache_raw[cid]
            if raw is None or (not it["gt"]):
                continue
            ev = wkr._decode_v6_survival_bond_k1(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
            daw = [{"pitch": int(e["pitch_midi"]), "start": float(e["onset_s"]), "end": float(e["offset_s"]), "vel": 96} for e in ev if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035]
            oh, _ = amp.verify_fundamental_subharmonic_and_overtones(daw, it["wav"], sr=int(it["sr"]))
            eh_c = [{"pitch_midi": n["pitch"], "onset_s": n["start"], "offset_s": n["end"], "track_id": 1} for n in oh]
            f_r, _, _ = _greedy_match_f1(it["gt"], ev, 0.050, False)
            f_h, _, _ = _greedy_match_f1(it["gt"], eh_c, 0.050, False)
            m50_raw.append(f_r); m50_hyg.append(f_h)
            oct_raw += ev4a._count_oct_ghost_fps(it["gt"], ev)["fp_oct_total"]
            oct_hyg += ev4a._count_oct_ghost_fps(it["gt"], eh_c)["fp_oct_total"]
        print(f"  {sn:24s}: raw->prod_hyg m50={_avg_list(m50_raw):.4f}->{_avg_list(m50_hyg):.4f} (min {min(m50_raw):.3f}->{min(m50_hyg):.3f}) | oct_fp={oct_raw}->{oct_hyg}", flush=True)

    print("\n=== PART 3: `prune_acoustic_midi_ghosts` STEP-1 `rest_thr_db` AUDIT ===", flush=True)
    # 3A. Ctrl_ReverbRest_06 rest window RMS vs active note RMS
    rr_stats = []
    for idx, it in enumerate(suites["Ctrl_ReverbRest_06"]):
        arr = np.asarray(it["wav"], dtype=np.float32)
        sr = int(it["sr"])
        st_pow = 0.5 * (arr[:, 0].astype(np.float64) ** 2 + arr[:, 1].astype(np.float64) ** 2)
        hop25 = max(64, int(round(0.025 * sr)))
        n25 = len(arr) // hop25
        # REDUCTION_OK: axis=25ms_frame_power_rms | risk=none_per_clip_rest_floor_check | preserved=per_clip_rest_and_active_stats
        st_rms25 = 10.0 * np.log10(np.mean(st_pow[: n25 * hop25].reshape(n25, hop25), axis=1, dtype=np.float64) + 1e-18)
        act25 = st_rms25 > -56.0
        p95 = float(np.percentile(st_rms25[act25], 95)) if np.any(act25) else -120.0
        rest_maxs = []
        for rw0, rw1 in (it.get("meta") or {}).get("rest_windows_s", []):
            i0 = max(0, int(math.floor(rw0 * sr / hop25)))
            i1 = min(n25, max(i0 + 1, int(math.ceil(rw1 * sr / hop25))))
            rest_maxs.append(round(float(np.max(st_rms25[i0:i1])), 1))
        rr_stats.append({"clip": idx, "p95_db": round(p95, 1), "rest_thr": round(min(-50.0, p95 - 21.0), 1), "rest_max_dbs": rest_maxs})
    print("  Ctrl_ReverbRest_06 RMS:", json.dumps(rr_stats), flush=True)

    # 3B. Real songs rest-pruner audit
    rest_audits = []
    for lbl, rel, pt in [
        ("NOT_FAIR_08_pad", "handoff_not_fair_real_v6/stems_wet/08_other_synth_pad.wav", +41.6),
        ("NOT_FAIR_07_ep", "handoff_not_fair_real_v6/stems_wet/07_piano_rhodes_ep.wav", +41.6),
        ("GIRL_10_warm_pad", "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav", 0.0),
        ("ORD_TORO_06_piano", "handoff_ordinary_toro_v6/stems_wet/06_piano_acoustic_keys.wav", 0.0),
    ]:
        wp = SMP_ROOT / rel
        if not wp.is_file():
            continue
        x_w, sr_w = sf.read(str(wp), dtype="float32", always_2d=True)
        ra = audit_rest_pruner_on_wav(bridge, lbl, x_w, sr_w, pre_tune_cents=pt)
        rest_audits.append(ra)
        print(
            f"  {lbl:20s}: raw={ra['n_notes_raw']} p95={ra['p95_db']} p50={ra['p50_db']} p10={ra['p10_db']} "
            f"rest_thr={ra['rest_thr_db']} | pruned={ra['n_rest_pruned']} "
            f"(strong_tonal_gt_-65={ra['n_strong_tonal_gt_m65']}, lt_-65={ra['n_very_quiet_lt_m65']}, "
            f"pk_range=[{ra['pk_db_min']}, {ra['pk_db_max']}])",
            flush=True,
        )
        if ra["sample_strong"]:
            print("    sample_strong:", ra["sample_strong"][:6], flush=True)
        if ra["sample_weak"]:
            print("    sample_weak  :", ra["sample_weak"][:4], flush=True)

    out_p = Path(__file__).resolve().parent / "g08_prod_verify_and_rest_audit.json"
    out_p.write_text(
        json.dumps({"part1_base": res_base, "part1_prod": res_prod, "rest_audits": rest_audits, "rr_stats": rr_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
