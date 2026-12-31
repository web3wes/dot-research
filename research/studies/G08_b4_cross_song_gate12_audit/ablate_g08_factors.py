#!/usr/bin/env python3
"""G08 Factor-1 (Survival-Threshold Sustained Bond) & Factor-2 (Coprime H1..H5 Odd-Harmonic Consensus) Ablation.

Tests BOTH factors strictly one-at-a-time on:
  1. Disjoint frozen `Stage4A-Val` adversarial FP controls & clean/prod-real/protected voicing suites
     (`Ctrl_ReverbRest_06`, `Ctrl_SidechainRetrig_06`, `Ctrl_NoisePerc_04`, `Ctrl_OctNull_08`,
      `Clean_TimGM6mb_R24`, `Clean_SlowSwell_01_08`, `ProdReal_DarkLPFKeys_16`, `ProdReal_SidechainPad_16`,
      `ProdReal_BreathySwell_16`, `Prot_DoubledOctaves_08`, `Prot_JazzMinor2nd_08`).
  2. Real commercial stems across 3 songs (`the_internet_girl`, `ordinary_toro`, `not_fair_real`).
Zero edits to `main` or any frozen R71 file.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

DOT_ROOT = Path(__file__).resolve().parents[4]
ASS_ROOT = DOT_ROOT / "agent-sound-search"
SMP_ROOT = DOT_ROOT / "soul-midi-pipeline"
STUDIES = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
S4A_DIR = STUDIES / "G07_stage4a_pathc_b4da_production_realism"
S34A_DIR = STUDIES / "G07_stage3_4a_b4_step3_compat"

for _p in (
    ASS_ROOT,
    S4A_DIR,
    S34A_DIR,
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
from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset
from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db
from train_h1_v31 import _frame_f1_100ms, _greedy_match_f1

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nn(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def decode_v6_with_survival_bond(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    *,
    bond_hold: float = 0.30,
    bond_peak: float = 0.46,
    bond_p75: float = 0.38,
    bond_min_frames: int = 24,
    bond_valley_rise: float = 0.22,
    bond_valley_lookback: int = 80,
    bond_snr_min_db: float = 6.5,
    bond_max_decay_db: float = -4.5,
    bond_active_margin_db: float = 2.0,
) -> List[Dict[str, Any]]:
    """Baseline `_decode_v6_guarded_soft_k1` PLUS Step 3C: Living Survival-Threshold Sustained Bond."""
    base_ev = wkr._decode_v6_guarded_soft_k1(p_on, p_off, p_fr, s0_med, s0_long, dur_clip)
    T, n_keys = int(p_fr.shape[0]), int(p_fr.shape[1])

    cov_by_ki: Dict[int, List[Tuple[int, int]]] = {}
    for ev in base_ev:
        ki = int(ev["pitch_midi"]) - MIDI_LO
        t0 = max(0, int(round(float(ev["onset_s"]) / HOP_S)))
        t1 = min(T, int(round(float(ev["offset_s"]) / HOP_S)))
        cov_by_ki.setdefault(ki, []).append((t0, t1))

    added_ev: List[Dict[str, Any]] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        fr_k = p_fr[:, ki]
        on_k = p_on[:, ki]
        s0_k = s0_med[:, ki]
        covs = cov_by_ki.get(ki, [])

        t = 0
        while t < T:
            if float(fr_k[t]) < bond_hold:
                t += 1
                continue
            t_lo = t
            while t < T and float(fr_k[t]) >= bond_hold:
                t += 1
            t_hi = t
            span = t_hi - t_lo
            if span < bond_min_frames:
                continue

            overlaps_existing = False
            just_after_ended = False
            prev_end_t = -999
            for c0, c1 in covs:
                if min(t_hi, c1) > max(t_lo, c0) - 8:
                    overlaps_existing = True
                    break
                if c1 <= t_lo and (t_lo - c1) <= 45:
                    just_after_ended = True
                    prev_end_t = max(prev_end_t, c1)
            if overlaps_existing:
                continue

            sl_fr = fr_k[t_lo:t_hi]
            pk_fr = float(np.max(sl_fr))
            p75_fr = float(np.percentile(sl_fr, 75))
            if pk_fr < bond_peak or p75_fr < bond_p75:
                continue

            lb_start = max(0, t_lo - bond_valley_lookback)
            if just_after_ended:
                lb_start = max(lb_start, prev_end_t)
            if t_lo > lb_start:
                pre_sl = fr_k[lb_start:t_lo]
                valley_fr = float(np.min(pre_sl))
                valley_idx = lb_start + int(np.argmin(pre_sl))
                if (pk_fr - valley_fr) < bond_valley_rise:
                    continue
                if just_after_ended:
                    e_val = 10.0 * math.log10(max(float(s0_k[valley_idx]), 1e-12))
                    e_plat = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                    if (e_plat - e_val) < 1.5:
                        continue
            elif t_lo == 0:
                if pk_fr < max(bond_peak, 0.55):
                    continue
            else:
                continue

            snr_db = float(compute_body_measured_snr_db(s0_med, s0_long, ki, t_lo, t_hi))
            if snr_db < bond_snr_min_db:
                continue

            half = max(3, span // 2)
            e_early = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo : t_lo + half], 75)), 1e-12))
            e_late = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo + half : t_hi], 75)), 1e-12))
            if (e_late - e_early) < bond_max_decay_db:
                continue

            if t_lo > lb_start:
                e_pre_min = 10.0 * math.log10(max(float(np.percentile(s0_k[lb_start:t_lo], 25)), 1e-12))
                e_body_p75 = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                if (e_body_p75 - e_pre_min) < bond_active_margin_db:
                    continue

            # 4. Harmonic-Echo Exclusion (Living-Bond cross-key inhibition):
            #    Suppress soft survival bonds that are harmonic echoes (+12, +19, +24, -12) of an ALREADY-ACTIVE
            #    stronger note covering this exact span (prevents octave/12th ghost FPs on clean/LPF stems while
            #    preserving genuine independent chord tones like E4, F#4, A4, B4, D5, D3, F4, G#4, A#4!).
            is_harm_echo = False
            s0_self_p75 = float(np.percentile(s0_k[t_lo:t_hi], 75))
            pk_on_self = float(np.max(on_k[max(0, t_lo - 10) : min(T, t_lo + 12)]))
            for d_rel in (-12, -19, -24, +12):
                p_ki = ki + d_rel
                if not (0 <= p_ki < n_keys):
                    continue
                p_covs = cov_by_ki.get(p_ki)
                if not p_covs:
                    continue
                # Check if an existing decoded note on `p_ki` substantially covers `[t_lo, t_hi]`
                for c0, c1 in p_covs:
                    ov = min(t_hi, c1) - max(t_lo, c0)
                    if ov >= max(12, int(0.45 * span)):
                        s0_par_p75 = float(np.percentile(s0_med[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                        fr_par_p75 = float(np.percentile(p_fr[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                        # For upper overtone (+12, +19, +24, i.e. d_rel < 0): reject if parent is stronger/comparable
                        # and this key lacks a strong independent onset (`pk_on_self < 0.42`)
                        if d_rel < 0 and fr_par_p75 >= p75_fr - 0.05 and s0_par_p75 >= s0_self_p75 * 0.25 and pk_on_self < 0.42:
                            is_harm_echo = True
                            break
                        # For subharmonic (-12, i.e. d_rel == +12): reject if octave-above is much stronger in s0_med
                        if d_rel > 0 and s0_par_p75 >= s0_self_p75 * 2.5 and pk_on_self < 0.42:
                            is_harm_echo = True
                            break
                if is_harm_echo:
                    break
            if is_harm_echo:
                continue

            w0 = max(lb_start, t_lo - 18)
            w1 = min(t_hi, t_lo + 10)
            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
            if float(on_k[pk_sub]) >= 0.16:
                t_on = pk_sub
            else:
                bt = t_lo
                while bt > w0 and float(fr_k[bt - 1]) >= 0.22:
                    bt -= 1
                t_on = bt

            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            off_s = min(dur_clip, float(t_hi) * HOP_S)
            if (off_s - on_s) < float(DECODE_PARAMS_V6["min_dur_s"]):
                continue

            added_ev.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(pk_fr), 4),
                "track_id": 1,
                "kind": "survival_bond",
            })
            covs.append((t_on, t_hi))

    if not added_ev:
        return base_ev
    all_ev = list(base_ev) + added_ev
    clean_ev, _ = _enforce_structural_invariants_r1(all_ev, [z_emb] * len(all_ev), min_dur_s=float(DECODE_PARAMS_V6["min_dur_s"]))
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def verify_overtones_with_coprime_h3_consensus(
    notes: List[Dict[str, Any]],
    ref_wet_audio: np.ndarray,
    sr: int = 44100,
    a4_ref_hz: float = 440.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Prototype Factor 2: Coprime `{H2, H3}` Odd-Harmonic Subset Consensus across ALL registers."""
    if not notes:
        return [], {"protected_hpf_fund": 0, "pruned_hpf_child_overtone": 0}

    arr = np.asarray(ref_wet_audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 2:
        ch_l, ch_r = arr[:, 0], arr[:, 1]
    else:
        ch_l = ch_r = arr.reshape(-1)
    nfft = 16384
    win_n = 4096
    hop_n = int(round(0.025 * sr))
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    df = float(sr) / float(nfft)
    hann = np.hanning(win_n).astype(np.float32)
    n_fr = max(1, 1 + (len(ch_l) - win_n) // hop_n)
    c_lo, c_hi = 2.0 ** (-38.0 / 1200.0), 2.0 ** (+38.0 / 1200.0)

    needed = set()
    for n in notes:
        p = int(n["pitch"])
        for d in (0, 12, 19, 24):
            if 21 <= p + d <= 108:
                needed.add(p + d)
    needed_list = sorted(needed)
    p2i = {p: idx for idx, p in enumerate(needed_list)}
    db_mat = np.full((len(needed_list), n_fr), -160.0, dtype=np.float32)
    snr_mat = np.zeros((len(needed_list), n_fr), dtype=np.float32)
    for fi in range(n_fr):
        s0 = fi * hop_n
        segL = ch_l[s0 : s0 + win_n]
        segR = ch_r[s0 : s0 + win_n]
        if len(segL) < win_n:
            pL = np.zeros(win_n, dtype=np.float32); pL[:len(segL)] = segL; segL = pL
            pR = np.zeros(win_n, dtype=np.float32); pR[:len(segR)] = segR; segR = pR
        p_st = 0.5 * (np.abs(np.fft.rfft(segL * hann, n=nfft)) ** 2 + np.abs(np.fft.rfft(segR * hann, n=nfft)) ** 2)
        for pi, p in enumerate(needed_list):
            f0 = a4_ref_hz * (2.0 ** ((p - 69.0) / 12.0))
            b0 = max(1, int(math.floor(f0 * c_lo / df)))
            b1 = min(len(freqs) - 1, int(math.ceil(f0 * c_hi / df)))
            es = float(np.max(p_st[b0 : b1 + 1])) if b1 >= b0 else 1e-16
            db_mat[pi, fi] = 10.0 * math.log10(max(es, 1e-16))
            sl0 = max(1, int(math.floor(f0 * (2.0 ** (-2.6 / 12.0)) / df)))
            sl1 = max(sl0, int(math.floor(f0 * (2.0 ** (-0.8 / 12.0)) / df)))
            sr0 = min(len(freqs) - 1, int(math.ceil(f0 * (2.0 ** (+0.8 / 12.0)) / df)))
            sr1 = min(len(freqs) - 1, int(math.ceil(f0 * (2.0 ** (+2.6 / 12.0)) / df)))
            bg = float(np.percentile(np.concatenate([p_st[sl0:sl1+1], p_st[sr0:sr1+1]]), 35))
            snr_mat[pi, fi] = 10.0 * math.log10(max(es, 1e-16) / max(bg, 1e-16))

    def pstat(p: int, t0: float, t1: float) -> Tuple[float, float]:
        if p not in p2i:
            return -160.0, 0.0
        fa = max(0, min(n_fr - 1, int(math.floor(t0 * sr / hop_n))))
        fb = max(fa + 1, min(n_fr, int(math.ceil(t1 * sr / hop_n)) + 1))
        pi = p2i[p]
        return float(np.percentile(db_mat[pi, fa:fb], 75)), float(np.percentile(snr_mat[pi, fa:fb], 75))

    hpf_verified_indices = set()
    hpf_strict_child_prune_indices = set()
    for idx, n in enumerate(notes):
        p = int(n["pitch"])
        st, en = float(n["start"]), float(n["end"])
        be = min(en, st + 0.45)
        if (p + 12) not in p2i or (p + 19) not in p2i:
            continue
        db1, snr1 = pstat(p, st, be)
        db2, snr2 = pstat(p + 12, st, be)
        db3, snr3 = pstat(p + 19, st, be)
        if db2 >= db1 + 10.0 and (db2 - db1) <= 28.0 and snr2 >= 7.0 and snr3 >= 7.0 and db3 >= db2 - 6.0 and snr1 >= 3.5:
            has_p7 = any(
                int(o["pitch"]) == p + 7 and (min(en, float(o["end"])) - max(st, float(o["start"])) >= 0.04)
                for j, o in enumerate(notes) if j != idx
            )
            if not has_p7:
                hpf_verified_indices.add(idx)
                # Strict missing-fundamental signature (`H2 >= H1 + 14 dB` AND `H3 >= H2 - 4 dB`):
                # distinguishes a true HPF'd single instrument (like muted horn) from a real doubled octave!
                if db2 >= db1 + 14.0 and db3 >= db2 - 4.0:
                    hpf_strict_child_prune_indices.add(idx)

    surv_base, st_base = amp.verify_fundamental_subharmonic_and_overtones(notes, ref_wet_audio, sr=sr, a4_ref_hz=a4_ref_hz)

    def key_sig(n):
        return (int(n["pitch"]), round(float(n["start"]), 3))

    surv_sigs = {key_sig(n) for n in surv_base}
    restored = list(surv_base)
    n_prot = 0
    for idx in sorted(hpf_verified_indices):
        orig_n = notes[idx]
        if key_sig(orig_n) not in surv_sigs:
            restored.append(dict(orig_n))
            surv_sigs.add(key_sig(orig_n))
            n_prot += 1

    hpf_funds = [notes[idx] for idx in hpf_strict_child_prune_indices]
    final_out = []
    n_pruned_child = 0
    for n in restored:
        p = int(n["pitch"])
        st, en = float(n["start"]), float(n["end"])
        is_child = False
        for f in hpf_funds:
            fp = int(f["pitch"])
            fst, fen = float(f["start"]), float(f["end"])
            if (p - fp) in (12, 19) and abs(st - fst) <= 0.065 and en <= fen + 0.12 and (min(en, fen) - max(st, fst)) >= 0.035:
                is_child = True
                break
        if is_child:
            n_pruned_child += 1
        else:
            final_out.append(n)
    final_out.sort(key=lambda z: (float(z["start"]), int(z["pitch"])))
    return final_out, {**st_base, "protected_hpf_fund": n_prot, "pruned_hpf_child_overtone": n_pruned_child}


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


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = b4_mod.HybridB4Step3Bridge(device=device)
    swapper = wkr._B4CheckpointSwapper(bridge)
    swapper.select("b4_sepfree_6b")

    print("=== PART 1: FACTOR 1 (SURVIVAL BOND) ON DISJOINT STAGE4A-VAL CONTROLS ===", flush=True)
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
    res_f1 = eval_decoder_on_suites(bridge, suites, target_suites, decode_v6_with_survival_bond, cache_raw)

    print(f"{'Suite':26s} | {'Base m50(min)/fr100/P/R':28s} | {'F1   m50(min)/fr100/P/R':28s} | {'FP_ctrl (base->F1)'}", flush=True)
    for sn in target_suites:
        b, f = res_base[sn], res_f1[sn]
        fp_s = f"rest={b['rest_fp']}->{f['rest_fp']} sc={b['sc_retrig']}->{f['sc_retrig']} oct={b['oct_fp']}->{f['oct_fp']} n={b['n_pred']}->{f['n_pred']}"
        print(
            f"{sn:26s} | {b['m50']:.3f}({b['m50_min']:.2f})/{b['fr100']:.3f}/{b['prec']:.3f}/{b['rec']:.3f} | "
            f"{f['m50']:.3f}({f['m50_min']:.2f})/{f['fr100']:.3f}/{f['prec']:.3f}/{f['rec']:.3f} | {fp_s}",
            flush=True,
        )

    print("\n=== PART 2: FACTOR 1 ON ALL 3 REAL SONGS (RECOVERED MISSING NOTES) ===", flush=True)
    real_cases = [
        ("GIRL_warm_pad_57_62s", SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav", 0.0, 52.0, 68.0, 57.0, 62.0, [64, 66, 68, 69]),
        ("GIRL_warm_pad_127_133s", SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/10_other_warm_pad.wav", 0.0, 122.0, 136.0, 127.5, 132.5, [64, 66, 68]),
        ("ORD_TORO_piano_64_80s", SMP_ROOT / "handoff_ordinary_toro_v6/stems_wet/06_piano_acoustic_keys.wav", 0.0, 62.0, 82.0, 64.0, 80.0, [59, 71, 74]),
        ("NOT_FAIR_synth_pad_0_16s", SMP_ROOT / "handoff_not_fair_real_v6/stems_wet/08_other_synth_pad.wav", +42.0, 0.0, 18.0, 1.0, 15.0, [50, 65, 68, 70, 73, 74]),
    ]
    for label, wp, pt_ct, c0, c1, f0_s, f1_s, watch in real_cases:
        x_full, sr = sf.read(str(wp), dtype="float32", always_2d=True)
        if x_full.shape[1] == 1:
            x_full = np.repeat(x_full, 2, axis=1)
        seg, r_tune = hbr.varispeed_center_audio_to_a440(x_full[int(c0*sr):int(c1*sr)], pt_ct, sr=sr)
        raw = wkr._run_b4_raw_prob_pass(bridge, seg, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        eb = wkr._decode_v6_guarded_soft_k1(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
        ef = decode_v6_with_survival_bond(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
        t_lo, t_hi = (f0_s - c0) * r_tune, (f1_s - c0) * r_tune
        cb = {p: sum(1 for e in eb if int(e["pitch_midi"]) == p and float(e["offset_s"]) > t_lo and float(e["onset_s"]) < t_hi) for p in watch}
        cf = {p: sum(1 for e in ef if int(e["pitch_midi"]) == p and float(e["offset_s"]) > t_lo and float(e["onset_s"]) < t_hi) for p in watch}
        tb = sum(1 for e in eb if float(e["offset_s"]) > t_lo and float(e["onset_s"]) < t_hi)
        tf = sum(1 for e in ef if float(e["offset_s"]) > t_lo and float(e["onset_s"]) < t_hi)
        print(f"  {label:26s}: total {tb}->{tf} | watched: " + ", ".join(f"{nn(p)}:{cb[p]}->{cf[p]}" for p in watch), flush=True)

    print("\n=== PART 3: FACTOR 2 (COPRIME H2+H3 CONSENSUS HYGIENE) ON GIRL HORN + OCTNULL + DOUBLEDOCT ===", flush=True)
    x_h, sr_h = sf.read(str(SMP_ROOT / "handoff_the_internet_girl_macro4/stems_wet/09_other_lead_hook.wav"), dtype="float32", always_2d=True)
    seg_h = x_h[int(1.0*sr_h):int(14.0*sr_h)]
    raw_h = wkr._run_b4_raw_prob_pass(bridge, seg_h, sr=sr_h, chunk_s=12.0, long_chunk_s=6.0)
    ev_h = wkr._decode_v6_guarded_soft_k1(raw_h["p_on"], raw_h["p_off"], raw_h["p_fr"], raw_h["s0_med"], raw_h["s0_long"], float(raw_h["dur_s"]))
    daw_h = [{"pitch": int(e["pitch_midi"]), "start": float(e["onset_s"]), "end": float(e["offset_s"]), "vel": 96} for e in ev_h if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035]
    out_h_base, st_hb = amp.verify_fundamental_subharmonic_and_overtones(daw_h, seg_h, sr=sr_h)
    out_h_f2, st_hf2 = verify_overtones_with_coprime_h3_consensus(daw_h, seg_h, sr=sr_h)
    print("  GIRL_1B raw  :", dict(sorted((nn(k), v) for k, v in Counter(n["pitch"] for n in daw_h).items())), flush=True)
    print("  GIRL_1B base :", dict(sorted((nn(k), v) for k, v in Counter(n["pitch"] for n in out_h_base).items())), "| stats=", st_hb, flush=True)
    print("  GIRL_1B F2   :", dict(sorted((nn(k), v) for k, v in Counter(n["pitch"] for n in out_h_f2).items())), "| prot=", st_hf2["protected_hpf_fund"], "pruned_child=", st_hf2["pruned_hpf_child_overtone"], flush=True)

    for sn in ("Ctrl_OctNull_08", "Prot_DoubledOctaves_08"):
        items = suites[sn]
        m50_b, m50_f2, oct_b, oct_f2 = [], [], 0, 0
        for idx, it in enumerate(items):
            cid = f"{sn}_{idx:02d}"
            raw = cache_raw[cid]
            ev = wkr._decode_v6_guarded_soft_k1(raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"]))
            daw = [{"pitch": int(e["pitch_midi"]), "start": float(e["onset_s"]), "end": float(e["offset_s"]), "vel": 96} for e in ev if (float(e["offset_s"]) - float(e["onset_s"])) >= 0.035]
            ob, _ = amp.verify_fundamental_subharmonic_and_overtones(daw, it["wav"], sr=int(it["sr"]))
            of2, _ = verify_overtones_with_coprime_h3_consensus(daw, it["wav"], sr=int(it["sr"]))
            eb_c = [{"pitch_midi": n["pitch"], "onset_s": n["start"], "offset_s": n["end"], "track_id": 1} for n in ob]
            ef_c = [{"pitch_midi": n["pitch"], "onset_s": n["start"], "offset_s": n["end"], "track_id": 1} for n in of2]
            f_b, _, _ = _greedy_match_f1(it["gt"], eb_c, 0.050, False)
            f_2, _, _ = _greedy_match_f1(it["gt"], ef_c, 0.050, False)
            m50_b.append(f_b); m50_f2.append(f_2)
            oct_b += ev4a._count_oct_ghost_fps(it["gt"], eb_c)["fp_oct_total"]
            oct_f2 += ev4a._count_oct_ghost_fps(it["gt"], ef_c)["fp_oct_total"]
        print(f"  {sn:24s}: m50 {_avg_list(m50_b):.4f}->{_avg_list(m50_f2):.4f} (min {min(m50_b):.3f}->{min(m50_f2):.3f}) | oct_fp {oct_b}->{oct_f2}", flush=True)

    out_p = Path(__file__).resolve().parent / "g08_ablation_results.json"
    out_p.write_text(json.dumps({"part1_base": res_base, "part1_f1": res_f1}, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
