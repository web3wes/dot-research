#!/usr/bin/env python3
"""Frozen `worker_s04.py` Unmodified `G01` Phase 0b Empirical Baseline Adapter & Dual-Layer Scorer (`R71-Branch-G`).

STRICT GOVERNANCE & ENTRY 028 GUARDRAILS:
1. Verifies `worker_s04.py` SHA-256 == `b9c60e438e852df2e8dc3050afa686d3651ce1639b672a18e49de881da7c826d` (ZERO edits!).
2. Installs `sys.addaudithook` blocking read/stat/listdir of `external_eval`, `build_external_eval.py`,
   `custodian_private`, `pairing.json`, `composition.json`, and `waves.npz` (`0` blind_test queries!).
3. Enforces strict cross-bank evaluation on Tier A (`enroll_bank != source_bank`), including `A2.0` LOIO
   via `worker_s04.infer_query_s04(..., keep_override=...)`.
4. Preserves native `44,100 Hz` Tier B `gt_01..gt_12` untouched on disk; resamples ONLY inside this frozen-S04
   adapter via `scipy.signal.resample_poly(x, 160, 147, axis=0)` with logged `44.1->48->44.1 kHz` round-trip provenance.
5. Runs BOTH Oracle-Onset-Aligned AND Blind `100 ms`-Hop Sliding Windows on all continuous tracks.
6. Preserves full `49`-key `float64` continuous scores (`step0b_scores.npz`) + `(d_true_min, max_non_gt, margin)`,
   splits `A2.1a` (`MIDI 36-84`) vs `A2.1b` (`MIDI 23-35/85-96`), isolates every trapdoor FP, and logs
   `A6b` `track_f1 = "N/A (no voice tracker in frozen worker_s04)"`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
WORKER_S04_PATH = BRANCH_ROOT / "runs" / "S04_non_tbcr_residual" / "worker_s04.py"
EXPECTED_S04_SHA = "b9c60e438e852df2e8dc3050afa686d3651ce1639b672a18e49de881da7c826d"
TIER_B_DEV_ROOT = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"

SR = 48000
SEG_LEN = 84000
MIDI_LO = 36
MIDI_HI = 84
N_KEYS = 49
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard() -> None:
    """Block ANY access to blind_test / private / external_eval paths via `sys.addaudithook`."""
    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[G01 BLIND GUARD] Blocked {event} on forbidden path: {s}")
    sys.addaudithook(_hook)


def load_frozen_worker_s04():
    actual = sha256_file(WORKER_S04_PATH)
    assert actual == EXPECTED_S04_SHA, f"worker_s04.py SHA mismatch! expected {EXPECTED_S04_SHA}, got {actual}"
    spec = importlib.util.spec_from_file_location("frozen_worker_s04", str(WORKER_S04_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, actual


def resample_441_to_48_with_provenance(x441: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert native 44.1 kHz stereo to 48 kHz strictly inside frozen-S04 adapter with >120 dB FIR round-trip provenance."""
    h_fir = signal.firwin(2 * 32 * 160 + 1, 0.96 / 160.0, window=("kaiser", 12.0))
    u_test = signal.resample_poly(np.ones(2048, dtype=np.float64), 160, 147, window=h_fir)
    scale_up = float(np.median(u_test[512:-512]))
    x48 = signal.resample_poly(x441.astype(np.float64), 160, 147, axis=0, window=h_fir / scale_up)
    # Round-trip check on first 2.0 s (interior to avoid edge ringing)
    n_chk = min(len(x441), 88200)
    u_dn = signal.resample_poly(np.ones(2048, dtype=np.float64), 147, 160, window=h_fir)
    scale_dn = float(np.median(u_dn[512:-512]))
    rt = signal.resample_poly(x48[: int(round(n_chk * 160 / 147))], 147, 160, axis=0, window=h_fir / scale_dn)
    m = min(n_chk, len(rt))
    sl = slice(4410, max(4411, m - 4410))
    ref = x441[sl]
    err = rt[sl] - ref
    sig_p = max(float(np.mean(ref ** 2)), 1e-30)
    err_p = max(float(np.mean(err ** 2)), 1e-30)
    prov = {
        "method": "scipy.signal.resample_poly(up=160, down=147, firwin_half_len=32*160, cutoff=0.96/160, kaiser_beta=12.0)",
        "src_sr": 44100,
        "dst_sr": 48000,
        "roundtrip_interior_snr_db": round(10.0 * math.log10(sig_p / err_p), 2),
        "roundtrip_max_abs_err": float(f"{float(np.max(np.abs(err))):.4e}"),
    }
    return x48, prov


def parse_midi_notes(mid_path: Path, track_id: str) -> List[Dict[str, Any]]:
    import pretty_midi  # type: ignore

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    out: List[Dict[str, Any]] = []
    nid = 1
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for nt in inst.notes:
            out.append({
                "note_id": f"{track_id}_n{nid:04d}",
                "pitch_midi": int(nt.pitch),
                "onset_s": round(float(nt.start), 6),
                "offset_s": round(float(nt.end), 6),
                "velocity": int(nt.velocity),
                "track_id": track_id,
            })
            nid += 1
    return sorted(out, key=lambda d: (d["onset_s"], d["pitch_midi"]))


def scores_to_pitches_and_margins(scores: np.ndarray, gt_pitches: Set[int]) -> Dict[str, Any]:
    pred = [MIDI_LO + j for j in range(N_KEYS) if float(scores[j]) > 1e-10]
    ties = [MIDI_LO + j for j in range(N_KEYS) if abs(float(scores[j])) <= 1e-10]
    gt_in = sorted([p for p in gt_pitches if MIDI_LO <= p <= MIDI_HI])
    non_gt_idx = [j for j in range(N_KEYS) if (MIDI_LO + j) not in gt_pitches]
    d_true_vals = [float(scores[p - MIDI_LO]) for p in gt_in]
    d_true_min = min(d_true_vals) if d_true_vals else None
    d_true_mean = float(np.mean(d_true_vals)) if d_true_vals else None
    max_non_gt = max([float(scores[j]) for j in non_gt_idx]) if non_gt_idx else -1.0
    margin = (d_true_min - max_non_gt) if d_true_min is not None else (-max_non_gt)

    pred_set = set(pred)
    tp = len(pred_set & gt_pitches)
    fp = len(pred_set - gt_pitches)
    fn = len(gt_pitches - pred_set)
    prec = tp / len(pred_set) if pred_set else (1.0 if not gt_pitches else 0.0)
    rec = tp / len(gt_pitches) if gt_pitches else (1.0 if not pred_set else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = (pred_set == gt_pitches) and (len(ties) == 0)
    return {
        "pred_pitches": pred,
        "tied_pitches": ties,
        "gt_pitches": sorted(gt_pitches),
        "exact_match": bool(exact),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "card_err": len(pred_set) - len(gt_pitches),
        "pure_add": bool(len(pred_set) > len(gt_pitches) and gt_pitches.issubset(pred_set)),
        "d_true_min": round(d_true_min, 5) if d_true_min is not None else None,
        "d_true_mean": round(d_true_mean, 5) if d_true_mean is not None else None,
        "max_non_gt": round(max_non_gt, 5),
        "margin": round(margin, 5),
    }


def extract_window_84k(wav: np.ndarray, start_samp: int) -> np.ndarray:
    n = len(wav)
    if start_samp + SEG_LEN <= n:
        return np.array(wav[start_samp : start_samp + SEG_LEN], dtype=np.float64, copy=True)
    out = np.zeros((SEG_LEN, 2), dtype=np.float64)
    avail = max(0, min(SEG_LEN, n - start_samp))
    if avail > 0:
        out[:avail] = wav[start_samp : start_samp + avail]
    return out


def match_mirex_events(
    gt_notes: List[Dict[str, Any]],
    pred_events: List[Dict[str, Any]],
    onset_tol_s: float = 0.050,
    check_offset: bool = False,
) -> Dict[str, Any]:
    """Greedy bipartite matching per pitch for MIREX Note-Onset (and optional Onset+Offset) Precision/Recall/F1."""
    used_pred: Set[int] = set()
    tp = 0
    onset_errs_ms: List[float] = []
    for g in gt_notes:
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        gdur = max(goff - gon, 0.05)
        off_tol = max(0.050, 0.20 * gdur)
        best_j = -1
        best_err = 1e9
        for j, p in enumerate(pred_events):
            if j in used_pred or int(p["pitch_midi"]) != gp:
                continue
            err = abs(float(p["onset_s"]) - gon)
            if err <= onset_tol_s:
                if check_offset and abs(float(p["offset_s"]) - goff) > off_tol:
                    continue
                if err < best_err:
                    best_err = err
                    best_j = j
        if best_j >= 0:
            used_pred.add(best_j)
            tp += 1
            onset_errs_ms.append(best_err * 1000.0)
    fp = len(pred_events) - tp
    fn = len(gt_notes) - tp
    prec = tp / len(pred_events) if pred_events else (1.0 if not gt_notes else 0.0)
    rec = tp / len(gt_notes) if gt_notes else (1.0 if not pred_events else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "mean_onset_err_ms": round(float(np.mean(onset_errs_ms)), 2) if onset_errs_ms else None,
    }


def frame_grid_to_events(scores_mat: np.ndarray, hop_s: float) -> List[Dict[str, Any]]:
    """Convert `(T, 49)` sliding-window scores into contiguous discrete note events."""
    T = scores_mat.shape[0]
    events: List[Dict[str, Any]] = []
    for j in range(N_KEYS):
        pitch = MIDI_LO + j
        active = scores_mat[:, j] > 1e-10
        in_run = False
        st = 0
        for t in range(T):
            if active[t] and not in_run:
                st = t
                in_run = True
            elif not active[t] and in_run:
                events.append({"pitch_midi": pitch, "onset_s": round(st * hop_s, 4), "offset_s": round(t * hop_s, 4)})
                in_run = False
        if in_run:
            events.append({"pitch_midi": pitch, "onset_s": round(st * hop_s, 4), "offset_s": round(T * hop_s, 4)})
    return sorted(events, key=lambda d: (d["onset_s"], d["pitch_midi"]))


def calibrate_public_panels(wmod) -> Dict[str, Dict[str, Any]]:
    """Calibrate frozen `worker_s04` on public `old` & `new` AB-Lab enrollment banks ONLY (`0` blind queries!)."""
    sys.path.insert(0, str(HANDOFF_ROOT))
    import custodian  # type: ignore

    out: Dict[str, Dict[str, Any]] = {}
    for panel in ("old", "new"):
        t0 = time.perf_counter()
        segs: List[np.ndarray] = []
        labels: List[List[float]] = []
        for full, lbl in custodian.stream(ROOT / "AB-Lab", panel, "enrollment"):
            segs.append(wmod.readonly(np.array(full[wmod.REG_START:wmod.REG_END], dtype=np.float64, copy=True)))
            row = [0.0] * N_KEYS
            for k in lbl:
                row[int(k) - MIDI_LO] = 1.0
            labels.append(row)
            del full
        book = wmod.readonly(np.asarray(labels, dtype=np.float64))
        gc.collect()
        cal = wmod.calibrate_cell_d(lambda i, _s=segs: _s[i], book)
        cal_s03 = wmod.calibrate_s03_m1_cos6(cal)
        cal_s04 = wmod.calibrate_s04_non_tbcr(cal)

        # Build exact LOIO `keep_override` maps (`clav_only` vs `mk80_only`) using ONLY enrollment stereo side-fraction
        by_lbl = cal["by_lbl"]
        cmap_k = cal["cmap_k"]
        sf_enr = cal["sf_enr"]
        ko_clav: Dict[int, List[int]] = {}
        ko_mk80: Dict[int, List[int]] = {}
        for k in ALL_PITCHES:
            c_cols, m_cols = [], []
            for pos, idx in enumerate(by_lbl[(k,)]):
                cset = cmap_k[k][pos]
                if len(cset) == 1:
                    if sf_enr[idx] < 1e-10:
                        c_cols.append(pos)
                    else:
                        m_cols.append(pos)
                else:
                    bl = sorted(cset)
                    s0 = sf_enr[by_lbl[(k,)][bl[0]]] >= 1e-10
                    s1 = sf_enr[by_lbl[(k,)][bl[1]]] >= 1e-10
                    if (not s0) and (not s1):
                        c_cols.append(pos)
                    elif s0 and s1:
                        m_cols.append(pos)
            assert len(c_cols) == 3 and len(m_cols) == 3, f"LOIO cols mismatch at k={k}: {len(c_cols)}, {len(m_cols)}"
            ko_clav[k] = c_cols
            ko_mk80[k] = m_cols

        # Free raw enrollment segments after views/templates are built
        del segs
        gc.collect()
        out[panel] = {
            "cal": cal,
            "cal_s03": cal_s03,
            "cal_s04": cal_s04,
            "keep_override": {"full": None, "clav_only": ko_clav, "mk80_only": ko_mk80},
            "cal_wall_s": round(time.perf_counter() - t0, 2),
        }
        print(f"[adapter] calibrated panel={panel} in {out[panel]['cal_wall_s']}s (tau_glob={cal_s04['tau_glob']:.4f}, tau_foc={cal_s04['tau_foc']:.4f})", flush=True)
    return out


def eval_continuous_track(
    wmod,
    wav48: np.ndarray,
    gt_notes: List[Dict[str, Any]],
    pcal: Dict[str, Any],
    ko: Optional[Dict[int, List[int]]],
    hop_s: float = 0.10,
    silence_rest_s: Optional[List[float]] = None,
    extra_probe_times: Optional[List[float]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Run BOTH Oracle-Onset-Aligned AND Blind `hop_s` (`<= 100 ms`) Sliding Windows on a continuous track."""
    dur_s = len(wav48) / SR

    # 1. Oracle-Onset-Aligned Mode: cluster onsets within 8 ms + optional silence/clack probes
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    clusters: List[float] = []
    for on in onsets:
        if not clusters or (on - clusters[-1]) > 0.008:
            clusters.append(on)
    probe_times = [(t, "onset") for t in clusters]
    if silence_rest_s is not None:
        r0, r1 = float(silence_rest_s[0]), float(silence_rest_s[1])
        probe_times.append((0.5 * (r0 + r1), "silence_rest"))
    if extra_probe_times:
        for tp in extra_probe_times:
            probe_times.append((tp, "trap_probe"))

    oracle_rows: List[Dict[str, Any]] = []
    oracle_scores_list: List[np.ndarray] = []
    for t_p, pkind in probe_times:
        seg = extract_window_84k(wav48, int(round(t_p * SR)))
        sc, _ = wmod.infer_query_s04(seg, pcal["cal"], pcal["cal_s03"], pcal["cal_s04"], keep_override=ko, check_inv=False)
        oracle_scores_list.append(sc)
        gt_active = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= t_p + 0.015 and float(n["offset_s"]) > t_p + 0.030}
        gt_new = {int(n["pitch_midi"]) for n in gt_notes if abs(float(n["onset_s"]) - t_p) <= 0.015}
        m_act = scores_to_pitches_and_margins(sc, gt_active)
        m_new = scores_to_pitches_and_margins(sc, gt_new) if pkind == "onset" else None
        oracle_rows.append({"t_s": round(t_p, 4), "kind": pkind, "vs_active": m_act, "vs_new_onset": m_new})

    # Aggregate Oracle onset summary
    on_rows = [r for r in oracle_rows if r["kind"] == "onset"]
    o_tp = sum(r["vs_active"]["tp"] for r in on_rows)
    o_fp = sum(r["vs_active"]["fp"] for r in on_rows)
    o_fn = sum(r["vs_active"]["fn"] for r in on_rows)
    o_p = o_tp / max(o_tp + o_fp, 1) if (o_tp + o_fp) > 0 else 0.0
    o_r = o_tp / max(o_tp + o_fn, 1) if (o_tp + o_fn) > 0 else 0.0
    o_f1 = (2 * o_p * o_r / (o_p + o_r)) if (o_p + o_r) > 0 else 0.0
    o_exact = sum(1 for r in on_rows if r["vs_active"]["exact_match"]) / max(len(on_rows), 1)
    rest_rows = [r for r in oracle_rows if r["kind"] in ("silence_rest", "trap_probe")]
    rest_fp_windows = sum(1 for r in rest_rows if len(r["vs_active"]["pred_pitches"]) > 0)

    # 2. Blind `<= 100 ms`-Hop Sliding-Window Mode
    hop_samp = int(round(hop_s * SR))
    n_frames = max(1, int(math.floor(max(0, len(wav48) - 1) / hop_samp)) + 1)
    # Cap window starts to audio duration - 50 ms so we don't scan empty post-end zeros
    win_starts = [t_i * hop_samp for t_i in range(n_frames) if (t_i * hop_samp) < len(wav48) - int(0.05 * SR)]
    T = len(win_starts)
    blind_scores = np.empty((T, N_KEYS), dtype=np.float64)
    f_tp = f_fp = f_fn = 0
    rest_blind_tot = 0
    rest_blind_fp = 0
    frame_margins: List[float] = []

    for ti, st in enumerate(win_starts):
        t_cur = st / SR
        seg = extract_window_84k(wav48, st)
        sc, _ = wmod.infer_query_s04(seg, pcal["cal"], pcal["cal_s03"], pcal["cal_s04"], keep_override=ko, check_inv=False)
        blind_scores[ti] = sc
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= t_cur + 0.05 and float(n["offset_s"]) > t_cur + 0.05}
        m = scores_to_pitches_and_margins(sc, gt_act)
        f_tp += m["tp"]
        f_fp += m["fp"]
        f_fn += m["fn"]
        frame_margins.append(m["margin"])
        if silence_rest_s is not None and silence_rest_s[0] <= t_cur <= silence_rest_s[1]:
            rest_blind_tot += 1
            if len(m["pred_pitches"]) > 0:
                rest_blind_fp += 1

    fp_prec = f_tp / max(f_tp + f_fp, 1) if (f_tp + f_fp) > 0 else 0.0
    fp_rec = f_tp / max(f_tp + f_fn, 1) if (f_tp + f_fn) > 0 else 0.0
    fp_f1 = (2 * fp_prec * fp_rec / (fp_prec + fp_rec)) if (fp_prec + fp_rec) > 0 else 0.0

    pred_events = frame_grid_to_events(blind_scores, hop_s)
    ev_50 = match_mirex_events(gt_notes, pred_events, onset_tol_s=0.050, check_offset=False)
    ev_25 = match_mirex_events(gt_notes, pred_events, onset_tol_s=0.025, check_offset=False)
    ev_50_off = match_mirex_events(gt_notes, pred_events, onset_tol_s=0.050, check_offset=True)

    summary = {
        "duration_s": round(dur_s, 3),
        "n_gt_notes": len(gt_notes),
        "oracle_onset": {
            "n_onset_probes": len(on_rows),
            "exact_rate": round(o_exact, 4),
            "prec": round(o_p, 4),
            "rec": round(o_r, 4),
            "f1": round(o_f1, 4),
            "rest_or_trap_fp_windows": rest_fp_windows,
            "n_rest_or_trap_probes": len(rest_rows),
            "probes": oracle_rows,
        },
        "blind_hop100ms": {
            "hop_s": hop_s,
            "n_windows": T,
            "frame_prec": round(fp_prec, 4),
            "frame_rec": round(fp_rec, 4),
            "frame_f1": round(fp_f1, 4),
            "n_pred_events": len(pred_events),
            "mirex_onset_50ms": ev_50,
            "mirex_onset_25ms": ev_25,
            "mirex_onset_offset_50ms": ev_50_off,
            "rest_blind_fp_windows": rest_blind_fp,
            "rest_blind_total_windows": rest_blind_tot,
            "median_margin": round(float(np.median(frame_margins)), 5) if frame_margins else 0.0,
        },
    }
    return summary, np.asarray(oracle_scores_list, dtype=np.float64), blind_scores


def run_selftest() -> None:
    install_blind_guard()
    wmod, s04_sha = load_frozen_worker_s04()
    print(f"[selftest] frozen worker_s04 SHA verified: {s04_sha}", flush=True)
    # 1. Verify sys.addaudithook blocks forbidden paths
    for bad in [
        ROOT / "agent-sound-search" / "gt_benchmark" / "external_eval" / "foo.txt",
        ROOT / "agent-sound-search" / "gt_benchmark" / "build_external_eval.py",
        BRANCH_ROOT / "custodian_private" / "G01" / "tier_b_blind_seal.json",
    ]:
        blocked = False
        try:
            open(bad, "rb")
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = False
        assert blocked, f"Blind guard FAILED to block {bad}!"
    print("[selftest] sys.addaudithook blind guard verified on all 3 forbidden path classes.", flush=True)
    # 2. Verify 44.1 -> 48 -> 44.1 resample provenance on 2 s chirp
    t = np.arange(88200, dtype=np.float64) / 44100.0
    x = np.column_stack([np.sin(2 * math.pi * 440.0 * t), np.sin(2 * math.pi * 660.0 * t)])
    _, prov = resample_441_to_48_with_provenance(x)
    assert prov["roundtrip_interior_snr_db"] > 80.0, f"Resample SNR too low: {prov}"
    print(f"[selftest] resample_poly provenance PASS: {prov}", flush=True)
    # 3. Verify Tier B dev gt_01 MIDI parsing (public dev ONLY)
    gt01_mid = TIER_B_DEV_ROOT / "gt_01_same_synth_pad_arp_1" / "midi" / "sustained_pad.mid"
    nts = parse_midi_notes(gt01_mid, "sustained_pad")
    assert len(nts) > 0, "Failed to parse gt_01 sustained_pad.mid"
    print(f"[selftest] Tier B dev MIDI parse PASS (gt_01 sustained_pad: {len(nts)} notes). ALL SELFTESTS PASS.", flush=True)


def run_step0b(tier_a_dev_dir: Path, out_dir: Path, hop_s: float = 0.10, tier_b_limit: int = 12) -> None:
    t_all = time.perf_counter()
    install_blind_guard()
    wmod, s04_sha = load_frozen_worker_s04()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrate frozen worker_s04 on public AB-Lab enrollment panels (`old` and `new`)
    pcals = calibrate_public_panels(wmod)

    # 2. Evaluate ALL Tier A `dev` excerpts
    man = json.loads((tier_a_dev_dir / "manifest.json").read_text(encoding="utf-8"))
    recs = man["records"]
    scores_store: Dict[str, np.ndarray] = {}
    tier_a_results: List[Dict[str, Any]] = []

    print(f"[step0b] Running frozen worker_s04 on {len(recs)} Tier A dev excerpts...", flush=True)
    for idx, r in enumerate(recs):
        eid = r["excerpt_id"]
        wav = np.load(tier_a_dev_dir / r["audio_path"], allow_pickle=False)
        eb = r["enroll_bank"]
        emode = r["enroll_mode"]
        pcal = pcals[eb]
        ko = pcal["keep_override"][emode]
        is_sync = (r["num_frames"] == SEG_LEN) and (r["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a")) and (len({round(n["onset_s"], 3) for n in r["notes"]}) == 1)

        entry: Dict[str, Any] = {
            "excerpt_id": eid,
            "tier": r["tier"],
            "axis_level": r["axis_level"],
            "register_group": r["register_group"],
            "enroll_bank": eb,
            "enroll_mode": emode,
            "source_bank": r["source_bank"],
            "is_control": r["is_control"],
            "control_tag": r["control_tag"],
            "dbfs_rms": r["dbfs_rms"],
            "dbfs_peak": r["dbfs_peak"],
            "side_frac": r["side_frac"],
            "mode": "sync_1.75s" if is_sync else "continuous",
        }
        if is_sync:
            sc, _ = wmod.infer_query_s04(wav, pcal["cal"], pcal["cal_s03"], pcal["cal_s04"], keep_override=ko, check_inv=False)
            scores_store[f"ta_{eid}_sync"] = sc
            gt_set = {int(n["pitch_midi"]) for n in r["notes"]}
            entry["sync_metrics"] = scores_to_pitches_and_margins(sc, gt_set)
        else:
            sil_rest = r["processing_graph"].get("silence_rest_s")
            extra_p = [0.85] if r["control_tag"] == "T-A3-3" else None
            csum, osc, bsc = eval_continuous_track(
                wmod, wav, r["notes"], pcal, ko, hop_s=hop_s, silence_rest_s=sil_rest, extra_probe_times=extra_p
            )
            scores_store[f"ta_{eid}_oracle"] = osc
            scores_store[f"ta_{eid}_blind"] = bsc
            entry["cont_metrics"] = csum
            if r["tier"] == "A6b":
                entry["a6b_streaming"] = {
                    "track_f1": "N/A (no voice tracker in frozen worker_s04)",
                    "id_switches": "N/A (no voice tracker in frozen worker_s04)",
                }
        tier_a_results.append(entry)
        if (idx + 1) % 15 == 0 or (idx + 1) == len(recs):
            print(f"[step0b] Tier A progress: {idx+1}/{len(recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # 3. Evaluate Tier B `dev` (`gt_01..gt_12`, read-only native 44.1 kHz -> 48 kHz inside adapter)
    gt_dirs = sorted([d for d in TIER_B_DEV_ROOT.iterdir() if d.is_dir()])[:tier_b_limit]
    tier_b_results: List[Dict[str, Any]] = []
    print(f"[step0b] Running frozen worker_s04 on {len(gt_dirs)} Tier B dev arrangements (gt_01..gt_{len(gt_dirs):02d})...", flush=True)
    # Use `old` bank full calibration as fixed enrolled reference on unseen Keyscape/Surge mixes
    pcal_b = pcals["old"]
    for gi, gdir in enumerate(gt_dirs):
        t_g = time.perf_counter()
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        x441, sr_in = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
        assert sr_in == 44100, f"Unexpected SR {sr_in} in {gdir.name}"
        # Scale [-1, 1] float32 WAV to FS_REF (24-bit PCM float64 reference) cleanly; record native dBFS!
        x441_fs = x441 * (8388608.0)
        x48, rprov = resample_441_to_48_with_provenance(x441_fs)
        gt_notes: List[Dict[str, Any]] = []
        for tname, tinfo in pg["tracks"].items():
            gt_notes.extend(parse_midi_notes(gdir / tinfo["midi"], tname))
        gt_notes.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        # Separate in-range vs total note counts transparently
        n_total = len(gt_notes)
        n_in_range = sum(1 for n in gt_notes if MIDI_LO <= n["pitch_midi"] <= MIDI_HI)
        csum, osc, bsc = eval_continuous_track(wmod, x48, gt_notes, pcal_b, None, hop_s=hop_s)
        scores_store[f"tb_{gdir.name}_oracle"] = osc
        scores_store[f"tb_{gdir.name}_blind"] = bsc
        # Strip massive per-probe list from Tier B JSON summary (keep aggregates + full arrays in npz!)
        csum_slim = {
            "duration_s": csum["duration_s"],
            "n_gt_notes": n_total,
            "n_gt_notes_in_36_84": n_in_range,
            "oracle_onset": {k: v for k, v in csum["oracle_onset"].items() if k != "probes"},
            "blind_hop100ms": csum["blind_hop100ms"],
        }
        tier_b_results.append({
            "slug": gdir.name,
            "regime": pg.get("regime", ""),
            "bpm": pg.get("bpm"),
            "n_tracks": len(pg["tracks"]),
            "has_bus_comp": pg.get("bus", {}).get("bus_comp") is not None,
            "native_sr": sr_in,
            "resample_provenance": rprov,
            "dbfs_rms": round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(x441 ** 2))), 1e-30))), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(x441))), 1e-30))), 3),
            "cont_metrics": csum_slim,
            "wall_s": round(time.perf_counter() - t_g, 2),
        })
        print(
            f"[step0b] Tier B {gi+1}/{len(gt_dirs)} {gdir.name}: "
            f"oracle_F1={csum_slim['oracle_onset']['f1']:.3f} | "
            f"blind_frame_F1={csum_slim['blind_hop100ms']['frame_f1']:.3f} | "
            f"MIREX50_F1={csum_slim['blind_hop100ms']['mirex_onset_50ms']['f1']:.3f} ({tier_b_results[-1]['wall_s']}s)",
            flush=True,
        )

    # 4. Aggregate 6-Axis Empirical Collapse Matrix & Trapdoor Summary
    def _agg_tier(tname: str) -> Dict[str, Any]:
        sub = [e for e in tier_a_results if e["tier"] == tname]
        sync_e = [e for e in sub if e["mode"] == "sync_1.75s"]
        cont_e = [e for e in sub if e["mode"] == "continuous"]
        out_t: Dict[str, Any] = {"tier": tname, "n_excerpts": len(sub), "n_sync": len(sync_e), "n_cont": len(cont_e)}
        if sync_e:
            non_ctrl = [e for e in sync_e if not e["is_control"]]
            ctrls = [e for e in sync_e if e["is_control"]]
            out_t["sync_all_exact_rate"] = round(float(np.mean([e["sync_metrics"]["exact_match"] for e in sync_e])), 4)
            out_t["sync_all_mean_f1"] = round(float(np.mean([e["sync_metrics"]["f1"] for e in sync_e])), 4)
            out_t["sync_all_median_margin"] = round(float(np.median([e["sync_metrics"]["margin"] for e in sync_e])), 4)
            if non_ctrl:
                out_t["sync_stress_exact_rate"] = round(float(np.mean([e["sync_metrics"]["exact_match"] for e in non_ctrl])), 4)
                out_t["sync_stress_mean_f1"] = round(float(np.mean([e["sync_metrics"]["f1"] for e in non_ctrl])), 4)
                out_t["sync_stress_mean_rec"] = round(float(np.mean([e["sync_metrics"]["rec"] for e in non_ctrl])), 4)
                out_t["sync_stress_mean_prec"] = round(float(np.mean([e["sync_metrics"]["prec"] for e in non_ctrl])), 4)
                out_t["sync_stress_median_margin"] = round(float(np.median([e["sync_metrics"]["margin"] for e in non_ctrl])), 4)
            if ctrls:
                out_t["sync_ctrl_exact_rate"] = round(float(np.mean([e["sync_metrics"]["exact_match"] for e in ctrls])), 4)
                out_t["sync_ctrl_fp_rate"] = round(float(np.mean([e["sync_metrics"]["fp"] > 0 for e in ctrls])), 4)
        if cont_e:
            out_t["cont_oracle_mean_f1"] = round(float(np.mean([e["cont_metrics"]["oracle_onset"]["f1"] for e in cont_e])), 4)
            out_t["cont_oracle_mean_exact"] = round(float(np.mean([e["cont_metrics"]["oracle_onset"]["exact_rate"] for e in cont_e])), 4)
            out_t["cont_blind_frame_f1"] = round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["frame_f1"] for e in cont_e])), 4)
            out_t["cont_blind_mirex50_f1"] = round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["mirex_onset_50ms"]["f1"] for e in cont_e])), 4)
            out_t["cont_blind_mirex25_f1"] = round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["mirex_onset_25ms"]["f1"] for e in cont_e])), 4)
            out_t["cont_blind_mirex50_off_f1"] = round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["mirex_onset_offset_50ms"]["f1"] for e in cont_e])), 4)
        if tname == "A6b":
            out_t["track_f1"] = "N/A (no voice tracker in frozen worker_s04)"
            out_t["id_switches"] = "N/A (no voice tracker in frozen worker_s04)"
        return out_t

    collapse_matrix = [_agg_tier(t) for t in ("A1", "A2.0", "A2.1a", "A2.1b", "A3", "A4", "A5", "A6a", "A6b")]
    trapdoors = []
    for e in tier_a_results:
        if e["is_control"] or e["control_tag"].startswith("T-"):
            trow = {"excerpt_id": e["excerpt_id"], "tier": e["tier"], "control_tag": e["control_tag"], "mode": e["mode"]}
            if e["mode"] == "sync_1.75s":
                sm = e["sync_metrics"]
                trow.update({"gt": sm["gt_pitches"], "pred": sm["pred_pitches"], "exact": sm["exact_match"], "fp": sm["fp"], "fn": sm["fn"], "margin": sm["margin"]})
            else:
                cm = e["cont_metrics"]
                trow.update({
                    "oracle_f1": cm["oracle_onset"]["f1"],
                    "oracle_exact": cm["oracle_onset"]["exact_rate"],
                    "oracle_rest_fp": cm["oracle_onset"]["rest_or_trap_fp_windows"],
                    "blind_frame_f1": cm["blind_hop100ms"]["frame_f1"],
                    "blind_n_pred_events": cm["blind_hop100ms"]["n_pred_events"],
                    "n_gt_notes": cm["n_gt_notes"],
                    "blind_rest_fp": cm["blind_hop100ms"]["rest_blind_fp_windows"],
                    "blind_rest_tot": cm["blind_hop100ms"]["rest_blind_total_windows"],
                })
            trapdoors.append(trow)

    tier_b_agg = {
        "n_arrangements": len(tier_b_results),
        "oracle_mean_f1": round(float(np.mean([e["cont_metrics"]["oracle_onset"]["f1"] for e in tier_b_results])), 4) if tier_b_results else 0.0,
        "blind_frame_mean_f1": round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["frame_f1"] for e in tier_b_results])), 4) if tier_b_results else 0.0,
        "blind_mirex50_mean_f1": round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["mirex_onset_50ms"]["f1"] for e in tier_b_results])), 4) if tier_b_results else 0.0,
        "blind_mirex25_mean_f1": round(float(np.mean([e["cont_metrics"]["blind_hop100ms"]["mirex_onset_25ms"]["f1"] for e in tier_b_results])), 4) if tier_b_results else 0.0,
    }

    npz_path = out_dir / "step0b_scores.npz"
    np.savez_compressed(npz_path, **scores_store)
    out_obj = {
        "schema": "g01_step0b_baseline_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_worker_s04_sha256": s04_sha,
        "blind_test_queries_touched": 0,
        "hop_s": hop_s,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "scores_npz_sha256": sha256_file(npz_path),
        "calibration": {p: {"cal_wall_s": pcals[p]["cal_wall_s"], "tau_glob": pcals[p]["cal_s04"]["tau_glob"], "tau_foc": pcals[p]["cal_s04"]["tau_foc"]} for p in ("old", "new")},
        "collapse_matrix": collapse_matrix,
        "trapdoors": trapdoors,
        "tier_b_dev_summary": tier_b_agg,
        "tier_a_results": tier_a_results,
        "tier_b_results": tier_b_results,
    }
    res_path = out_dir / "step0b_results.json"
    res_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[step0b] DONE in {out_obj['wall_s']}s! Saved -> {res_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tier-a-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev")
    ap.add_argument("--out-dir", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "step0b_baseline")
    ap.add_argument("--hop-s", type=float, default=0.10)
    ap.add_argument("--tier-b-limit", type=int, default=12)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    assert args.hop_s <= 0.10 + 1e-9, f"Entry 028 Guardrail #3 requires hop_s <= 0.10 s, got {args.hop_s}"
    run_step0b(args.tier_a_dev, args.out_dir, hop_s=args.hop_s, tier_b_limit=args.tier_b_limit)


if __name__ == "__main__":
    main()
