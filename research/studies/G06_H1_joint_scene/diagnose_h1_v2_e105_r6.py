"""E105-R6 Zero-New-Inference Error Autopsy & [D-H1-F5] Representation-vs-Synthesis Probe.

Strictly read-only against frozen `run_h1_v2/g06_h1_predictions.json` (`H1_V2_MONLY`) and
public `G01..G06` `dev` audio/labels (`0` new neural inference, `0` `blind_v6`, `0` private paths).
Outputs strictly to `studies/G06_H1_joint_scene/e105_r6_diagnosis/` (leaves `run_h1_v2/` untouched).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import stereo_frontend as sf_mod

MIDI_LO = 21
MIDI_HI = 108
HARM_INTERVALS = {
    12: "+12(oct)",
    19: "+19(12th)",
    24: "+24(2oct)",
    28: "+28(h5)",
    31: "+31(h6)",
    34: "+34(h7)",
    36: "+36(h8)",
    -12: "-12(sub)",
}


def _load_mod(name: str, path: Path) -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _quantiles(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 3),
        "p10": round(float(np.percentile(a, 10)), 3),
        "p25": round(float(np.percentile(a, 25)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p75": round(float(np.percentile(a, 75)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
    }


def _shadow_class(gt_note: Mapping[str, Any], all_gt: Sequence[Mapping[str, Any]]) -> str:
    p = int(gt_note["pitch_midi"])
    t0 = float(gt_note["onset_s"])
    has_lower_parent = False
    has_upper_child = False
    for o in all_gt:
        if o is gt_note:
            continue
        if float(o["onset_s"]) - 0.050 <= t0 <= float(o["offset_s"]) + 0.020:
            dp = p - int(o["pitch_midi"])
            if dp in (12, 19, 24, 28, 31, 34, 36):
                has_lower_parent = True
            elif -dp in (12, 19, 24):
                has_upper_child = True
    if has_lower_parent and has_upper_child:
        return "both_shadow"
    if has_lower_parent:
        return "upper_shadow"
    if has_upper_child:
        return "lower_only"
    return "none"


def _poly_bucket(n_conc: int) -> str:
    if n_conc <= 2:
        return "poly_1_2"
    if n_conc <= 4:
        return "poly_3_4"
    if n_conc <= 6:
        return "poly_5_6"
    return "poly_7plus"


def _dur_bucket(dur_ms: float) -> str:
    if dur_ms <= 100.0:
        return "le_100"
    if dur_ms <= 250.0:
        return "d100_250"
    if dur_ms <= 600.0:
        return "d250_600"
    return "gt_600"


def _compute_frontend_visibility(
    wav: np.ndarray,
    sr: int,
    fe: sf_mod.StereoSCMFrontend,
    notes: Sequence[Mapping[str, Any]],
) -> List[Dict[str, float]]:
    """Measure exact visibility inside H1's StereoSCMFrontend + high-harmonic h=9..16 raw FFT."""
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=-1)
    with torch.no_grad():
        x_sym, x_anti, s0_all = fe.extract(torch.from_numpy(wav.astype(np.float32)))
    # s0_all: (3, T, 336), log power dB
    s0_np = s0_all.numpy()  # (3, T, 336)
    s0_db = 10.0 * np.log10(np.maximum(s0_np, 1e-12))
    # Median across time per bin is not right; we want local frequency background per frame:
    # Use scale 1 (93 ms, index 1) and max over 3 scales
    T = s0_np.shape[1]
    F = s0_np.shape[2]
    hop_s = sf_mod.HOP_S  # 0.010 s

    # Precompute local frequency floor (median over +-12 bins = +-4 st) for scale 1 (93 ms)
    from scipy.ndimage import median_filter
    s0_mid_db = s0_db[1]  # (T, 336)
    s0_long_db = s0_db[2]  # (T, 336)
    s0_short_db = s0_db[0]  # (T, 336)
    bg_mid = median_filter(s0_mid_db, size=(1, 25))
    prom_mid = s0_mid_db - bg_mid  # (T, 336)
    bg_long = median_filter(s0_long_db, size=(1, 25))
    prom_long = s0_long_db - bg_long
    prom_max3 = np.maximum(prom_mid, prom_long)
    # Flux channel in X_sym (indices 2, 7, 12 are flux_pos for short/mid/long)
    flux_mid = x_sym[7].numpy()  # (T, 336)
    u1_mid = x_anti[2].numpy()   # (T, 336) L-R ILD at mid scale
    u2_mid = x_sym[6].numpy()    # (T, 336) Re(L*R) at mid scale

    # Raw FFT parameters for h=9..16 check (outside H1's h<=8 gatherer)
    n_fft = 8192
    win = np.hanning(n_fft).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    df_hz = float(sr) / float(n_fft)

    # Also compute clip global RMS in dB for relative level check
    rms_clip = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
    harm_offsets = sf_mod.HARM_BIN_OFFSETS  # [h=0.5, 1, 2, 3, 4, 5, 6, 7, 8] -> indices 1..8 are h=1..8

    out: List[Dict[str, float]] = []
    for n in notes:
        p = int(n["pitch_midi"])
        t0 = float(n["onset_s"])
        t1 = float(n["offset_s"])
        # Window covering onset to min(onset + 180 ms, offset) for steady-note visibility
        # plus onset-tight window [t0 - 10 ms, t0 + 60 ms] for attack flux visibility
        f0_idx = max(0, min(T - 1, int(round(t0 / hop_s))))
        f1_idx = max(f0_idx + 1, min(T, int(round(min(t0 + 0.180, max(t1, t0 + 0.050)) / hop_s))))
        fa0 = max(0, min(T - 1, int(round((t0 - 0.010) / hop_s))))
        fa1 = max(fa0 + 1, min(T, int(round((t0 + 0.060) / hop_s))))

        base_bin = 3 * (p - MIDI_LO) + 1  # symmetric exact pitch center bin!
        # h=1 prominence (take max over [center-1, center, center+1] to handle +-33 ct)
        b_lo = max(0, base_bin - 1)
        b_hi = min(F, base_bin + 2)
        h1_slice = prom_max3[f0_idx:f1_idx, b_lo:b_hi]
        h1_prom = float(np.max(h1_slice)) if h1_slice.size else -30.0
        h1_s0_db = float(np.max(s0_mid_db[f0_idx:f1_idx, b_lo:b_hi])) if h1_slice.size else -120.0
        h1_flux = float(np.max(flux_mid[fa0:fa1, b_lo:b_hi])) if (fa1 > fa0 and b_hi > b_lo) else 0.0

        # Check center vs flank bin peak offset (tuning mismatch inside 3-bin/st grid)
        if base_bin - 1 >= 0 and base_bin + 1 < F:
            col_means = np.mean(s0_mid_db[f0_idx:f1_idx, base_bin - 1 : base_bin + 2], axis=0)
            peak_off = int(np.argmax(col_means)) - 1  # -1, 0, +1
            center_gap_db = float(np.max(col_means) - col_means[1])
        else:
            peak_off = 0
            center_gap_db = 0.0

        # h=1..8 prominence inside H1's exact harmonic stack
        h_proms: List[float] = []
        h_fluxes: List[float] = []
        h_s0s: List[float] = []
        for off in harm_offsets[1:]:  # h = 1..8
            hb = base_bin + int(off)
            if 0 <= hb < F:
                bl = max(0, hb - 1)
                bh = min(F, hb + 2)
                h_proms.append(float(np.max(prom_max3[f0_idx:f1_idx, bl:bh])))
                h_fluxes.append(float(np.max(flux_mid[fa0:fa1, bl:bh])))
                h_s0s.append(float(np.max(s0_mid_db[f0_idx:f1_idx, bl:bh])))
        h_proms_sorted = sorted(h_proms, reverse=True)
        h1_8_max = h_proms_sorted[0] if h_proms_sorted else -30.0
        h1_8_top3 = float(np.mean(h_proms_sorted[:3])) if h_proms_sorted else -30.0
        h1_8_n_ge6 = int(sum(1 for v in h_proms if v >= 6.0))
        h1_8_max_flux = max(h_fluxes) if h_fluxes else 0.0
        h1_8_max_s0 = max(h_s0s) if h_s0s else -120.0

        # Also check h=9..16 OUTSIDE H1's harmonic gatherer via raw 8192-pt FFT centered at t0 + 60 ms
        c_samp = int(round(min(t0 + 0.060, 0.5 * (t0 + t1)) * sr))
        s_start = max(0, c_samp - n_fft // 2)
        seg = wav[s_start : s_start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, ((0, n_fft - len(seg)), (0, 0)))
        seg_n = (seg.astype(np.float64) / rms_clip) * win[:, None]
        spec = np.abs(np.fft.rfft(seg_n, axis=0)) ** 2
        spec_tot = np.mean(spec, axis=1) + 1e-18
        spec_db = 10.0 * np.log10(spec_tot)
        f0_hz = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
        h9_16_proms: List[float] = []
        for h_num in range(9, 17):
            fh = f0_hz * h_num
            if fh >= 0.45 * sr:
                continue
            bi = int(round(fh / df_hz))
            if bi < 4 or bi + 4 >= len(spec_db):
                continue
            pk_v = float(np.max(spec_db[bi - 2 : bi + 3]))
            bg_lo = max(0, bi - 30)
            bg_hi = min(len(spec_db), bi + 31)
            bg_v = float(np.median(spec_db[bg_lo:bg_hi]))
            h9_16_proms.append(pk_v - bg_v)
        h9_16_max = max(h9_16_proms) if h9_16_proms else -30.0

        out.append({
            "h1_prom_db": h1_prom,
            "h1_s0_db": h1_s0_db,
            "h1_flux": h1_flux,
            "peak_off_bin": float(peak_off),
            "center_gap_db": center_gap_db,
            "h1_8_max_prom_db": h1_8_max,
            "h1_8_top3_prom_db": h1_8_top3,
            "h1_8_n_ge6": float(h1_8_n_ge6),
            "h1_8_max_flux": h1_8_max_flux,
            "h1_8_max_s0_db": h1_8_max_s0,
            "h9_16_max_prom_db": h9_16_max,
        })
    return out


def main() -> None:
    t0_all = time.perf_counter()
    torch.set_num_threads(1)
    root = Path(r"<DOT_WORKSPACE>")
    br = root / "R71-Branch-G" / "branch"
    h1_dir = br / "studies" / "G06_H1_joint_scene"
    out_dir = h1_dir / "e105_r6_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen evaluators strictly read-only + install OS audit guard (zero blind_v6 / bank access!)
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    evx = _load_mod("evx_r6", s3x_dir / "eval_g06_s3x.py")
    evx.install_audit_guard("E105-R6-DIAG", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)
    ev6 = _load_mod("ev6_r6", br / "benchmarks" / "G06" / "eval_g06_dev.py")
    ev1 = _load_mod("ev1_r6", br / "studies" / "G06_S1_upstream_rep" / "eval_g06_s1.py")
    ev3a = _load_mod("ev3a_r6", br / "studies" / "G06_S3_attribution_clustering" / "eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x_dir / "eval_g06_s3x.py")
    s0_mod = _load_mod("s0_r6", tracked["run_g06_s0_funnel"])

    mods = {
        "helpers": _load_mod("helpers_r6", tracked["g01_adapter"]),
        "ev_g02": _load_mod("ev_g02_r6", tracked["eval_g02_dev"]),
        "ev_g04": _load_mod("ev_g04_r6", tracked["eval_g04_dev"]),
        "ev_g05": _load_mod("ev_g05_r6", tracked["eval_g05_dev"]),
        "ev_g02_s3b": _load_mod("ev_g02_s3b_r6", tracked["eval_g02_s3b"]),
        "ev_s2": _load_mod("ev_s2_r6", tracked["eval_g02_s2"]),
    }

    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}

    jobs_s1, meta_s1, _ = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
    job_by_pk = {}
    for j in jobs_s1:
        mm = meta_s1[str(j["mix_id"])]
        pk_j = ev3a._public_item_key(str(mm["suite"]), str(mm["eid"]), s0_mod)
        job_by_pk[pk_j] = j

    all_items_g6, meta_g6, _ = ev6._build_catalog_g06(
        br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
        include_shield=True, include_sweep=True,
    )
    tb_items = [it for it in all_items_g6 if str(it["suite"]).endswith("_TB")]
    assert len(tb_items) == 60, f"Expected 60 TB items, got {len(tb_items)}"

    preds = json.loads((h1_dir / "run_h1_v2" / "g06_h1_predictions.json").read_text(encoding="utf-8"))
    ev_by_pk = preds["events_by_pub_key"]

    fes: Dict[int, sf_mod.StereoSCMFrontend] = {}

    # Counters
    tot_gt = tot_pred = tot_tp50 = 0
    fn_cat = Counter()
    fp_cat = Counter()
    fp_harm_detail = Counter()
    fn_oct_detail = Counter()
    timing_lags_50_250: List[float] = []
    timing_lags_250_750: List[float] = []

    by_poly = defaultdict(lambda: Counter())
    by_shadow = defaultdict(lambda: Counter())
    by_dur = defaultdict(lambda: Counter())
    by_env = defaultdict(lambda: Counter())
    by_pan = defaultdict(lambda: Counter())
    by_snd_cls = defaultdict(lambda: Counter())
    by_role = defaultdict(lambda: Counter())
    by_engine = defaultdict(lambda: Counter())
    by_cents = defaultdict(lambda: Counter())

    # Frontend visibility accumulators
    vis_tp: List[Dict[str, float]] = []
    vis_fn_absent: List[Dict[str, float]] = []
    vis_fn_lag: List[Dict[str, float]] = []
    vis_fn_glue: List[Dict[str, float]] = []
    vis_fp_harm: List[Dict[str, float]] = []
    vis_fp_other: List[Dict[str, float]] = []

    per_mix_rows: List[Dict[str, Any]] = []

    for idx_m, it in enumerate(tb_items):
        suite = str(it["suite"])
        eid = str(it["eid"])
        rk = str(it["key"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_raw = ms["gt"]
        ev_all = ev_by_pk[pk]["H1_V2_MONLY"]

        # Exact sounding-pitch GT and primary events matching eval_g06_s3a._score_det_tb_item
        if suite == "G01_TB":
            gt_snd = [dict(n) for n in gt_raw if MIDI_LO <= int(n["pitch_midi"]) <= MIDI_HI]
            ev_pri = list(ev_all)
        elif suite == "G02_TB":
            gt2_annot = ev6._g02_annotate_snd(gt_raw, cls_map, eid)
            gt_snd = ev6._g02_notes_snd(gt_raw, cls_map, eid)
            ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev_all, tol_s=0.050)
        else:
            ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt_raw, ev_all, tol_s=0.050)
            gt_snd = ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)

        gt_in = [n for n in gt_snd if MIDI_LO <= int(n["pitch_midi"]) <= MIDI_HI]
        ev_in = [e for e in ev_pri if MIDI_LO <= int(e["pitch_midi"]) <= MIDI_HI]

        pairs_50 = ev3a._match_pairs_mirex(gt_in, ev_in, 0.050, False)
        matched_g = {gi for gi, _ in pairs_50}
        matched_p = {pi for _, pi in pairs_50}

        tot_gt += len(gt_in)
        tot_pred += len(ev_in)
        tot_tp50 += len(pairs_50)

        # Build track metadata lookup from `am["tracks"]` if available
        trk_meta: Dict[int, Mapping[str, Any]] = {}
        for tr in am.get("tracks", []):
            tid_raw = tr.get("track_id", tr.get("id"))
            if tid_raw is not None:
                try:
                    trk_meta[int(tid_raw)] = tr
                except Exception:
                    pass
        env_tag = str(am.get("env", "unk"))
        pan_tag = "tight_pan" if am.get("is_tight_pan") is True else ("wide_pan" if am.get("is_tight_pan") is False else "unk")
        cents_val = am.get("cents_err")
        if cents_val is not None:
            ac = abs(float(cents_val))
            cents_tag = "ct_le5" if ac <= 5.0 else ("ct_5_15" if ac <= 15.0 else "ct_gt15")
        else:
            cents_tag = "ct_unk"

        # Load public dev audio & run StereoSCMFrontend ONLY (zero neural inference!)
        jb = job_by_pk[pk]
        sr = int(jb["sr"])
        scale = float(jb["scale"])
        wav = ev1._load_audio(Path(str(jb["audio_abs"])), sr, scale)
        if sr not in fes:
            fes[sr] = sf_mod.StereoSCMFrontend(sr=sr)
        fe_sr = fes[sr]
        vis_gt = _compute_frontend_visibility(wav, int(sr), fe_sr, gt_in)
        unmatched_p_list = [ev_in[pi] for pi in range(len(ev_in)) if pi not in matched_p]
        vis_unm_p = _compute_frontend_visibility(wav, int(sr), fe_sr, unmatched_p_list)
        unm_p_to_vis = {pi: vis_unm_p[k] for k, pi in enumerate([i for i in range(len(ev_in)) if i not in matched_p])}

        # Unmatched prediction matching at wider windows (50..250 ms, 250..750 ms)
        unm_g_idxs = [gi for gi in range(len(gt_in)) if gi not in matched_g]
        unm_p_idxs = [pi for pi in range(len(ev_in)) if pi not in matched_p]

        # Match remaining GT vs remaining Pred within 250 ms, then 750 ms
        rem_g_250 = [gt_in[i] for i in unm_g_idxs]
        rem_p_250 = [ev_in[i] for i in unm_p_idxs]
        p_250_rel = ev3a._match_pairs_mirex(rem_g_250, rem_p_250, 0.250, False)
        lag250_g = {}
        lag250_p = {}
        for rg, rp in p_250_rel:
            gi = unm_g_idxs[rg]
            pi = unm_p_idxs[rp]
            dt_ms = (float(ev_in[pi]["onset_s"]) - float(gt_in[gi]["onset_s"])) * 1000.0
            lag250_g[gi] = dt_ms
            lag250_p[pi] = dt_ms

        unm_g_idxs2 = [gi for gi in unm_g_idxs if gi not in lag250_g]
        unm_p_idxs2 = [pi for pi in unm_p_idxs if pi not in lag250_p]
        rem_g_750 = [gt_in[i] for i in unm_g_idxs2]
        rem_p_750 = [ev_in[i] for i in unm_p_idxs2]
        p_750_rel = ev3a._match_pairs_mirex(rem_g_750, rem_p_750, 0.750, False)
        lag750_g = {}
        lag750_p = {}
        for rg, rp in p_750_rel:
            gi = unm_g_idxs2[rg]
            pi = unm_p_idxs2[rp]
            dt_ms = (float(ev_in[pi]["onset_s"]) - float(gt_in[gi]["onset_s"])) * 1000.0
            lag750_g[gi] = dt_ms
            lag750_p[pi] = dt_ms

        # Classify every GT note
        mix_fn = Counter()
        mix_fp = Counter()
        for gi, g in enumerate(gt_in):
            p = int(g["pitch_midi"])
            t0 = float(g["onset_s"])
            t1 = float(g["offset_s"])
            dur_ms = (t1 - t0) * 1000.0
            n_conc = sum(1 for o in gt_in if float(o["onset_s"]) - 0.020 <= t0 <= float(o["offset_s"]) - 0.010)
            pb = _poly_bucket(n_conc)
            sh = _shadow_class(g, gt_in)
            db = _dur_bucket(dur_ms)
            scls = str(g.get("sounding_class", "unk"))
            tid = g.get("track_id")
            tm = trk_meta.get(int(tid), {}) if (tid is not None and str(tid).isdigit()) else {}
            role = str(tm.get("role", "unk"))
            eng = str(tm.get("engine", tm.get("synth", "unk")))

            is_tp = gi in matched_g
            for dct, key in (
                (by_poly, pb), (by_shadow, sh), (by_dur, db), (by_env, env_tag),
                (by_pan, pan_tag), (by_snd_cls, scls), (by_role, role),
                (by_engine, eng), (by_cents, cents_tag),
            ):
                dct[key]["gt"] += 1
                if is_tp:
                    dct[key]["tp50"] += 1

            if is_tp:
                vis_tp.append(vis_gt[gi])
                continue

            # Classify FN
            if gi in lag250_g:
                dt = lag250_g[gi]
                timing_lags_50_250.append(dt)
                cat = "fn_timing_late_50_250" if dt > 0 else "fn_timing_early_50_250"
                vis_fn_lag.append(vis_gt[gi])
            elif gi in lag750_g:
                dt = lag750_g[gi]
                timing_lags_250_750.append(dt)
                cat = "fn_timing_250_750"
                vis_fn_lag.append(vis_gt[gi])
            else:
                # Sustain-glue: already active pred of same pitch spanning t0
                is_glue = any(
                    int(e["pitch_midi"]) == p and float(e["onset_s"]) < t0 - 0.050 and float(e["offset_s"]) >= t0 - 0.020
                    for e in ev_in
                )
                if is_glue:
                    cat = "fn_sustain_glue"
                    vis_fn_glue.append(vis_gt[gi])
                else:
                    # Octave confused within +-50 ms?
                    oct_hits = [
                        int(e["pitch_midi"]) - p for e in ev_in
                        if abs(float(e["onset_s"]) - t0) <= 0.050 and abs(int(e["pitch_midi"]) - p) == 12
                    ]
                    if oct_hits:
                        cat = "fn_octave_pm12"
                        fn_oct_detail["+12" if 12 in oct_hits else "-12"] += 1
                    else:
                        semi_hits = [
                            e for e in ev_in
                            if abs(float(e["onset_s"]) - t0) <= 0.050 and abs(int(e["pitch_midi"]) - p) == 1
                        ]
                        if semi_hits:
                            cat = "fn_semitone_pm1"
                        else:
                            cat = "fn_truly_absent"
                            vis_fn_absent.append(vis_gt[gi])
            fn_cat[cat] += 1
            mix_fn[cat] += 1
            for dct, key in ((by_poly, pb), (by_shadow, sh), (by_dur, db), (by_env, env_tag), (by_role, role), (by_engine, eng)):
                dct[key][cat] += 1

        # Classify every FP
        for pi in unm_p_idxs:
            e = ev_in[pi]
            p = int(e["pitch_midi"])
            t0 = float(e["onset_s"])
            if pi in lag250_p:
                dt = lag250_p[pi]
                cat = "fp_timing_late_50_250" if dt > 0 else "fp_timing_early_50_250"
            elif pi in lag750_p:
                cat = "fp_timing_250_750"
            else:
                # Same-pitch retrigger inside an active GT note
                is_retrig = any(
                    int(g["pitch_midi"]) == p and float(g["onset_s"]) + 0.050 < t0 <= float(g["offset_s"]) + 0.020
                    for g in gt_in
                )
                if is_retrig:
                    cat = "fp_same_pitch_retrigger"
                else:
                    # Reverb tail echo within (0, 1.5s] after same-pitch GT offset
                    is_tail = any(
                        int(g["pitch_midi"]) == p and 0.020 < (t0 - float(g["offset_s"])) <= 1.500
                        for g in gt_in
                    )
                    if is_tail:
                        cat = "fp_reverb_tail_echo"
                    else:
                        # Exact harmonic / sub-harmonic ghost of any co-active GT note
                        h_matches = []
                        for g in gt_in:
                            if float(g["onset_s"]) - 0.050 <= t0 <= float(g["offset_s"]) + 0.050:
                                dp = p - int(g["pitch_midi"])
                                if dp in HARM_INTERVALS:
                                    h_matches.append(dp)
                        if h_matches:
                            cat = "fp_harmonic_ghost"
                            # Prefer closest interval by |dp|
                            best_dp = min(h_matches, key=lambda x: abs(x))
                            fp_harm_detail[HARM_INTERVALS[best_dp]] += 1
                            vis_fp_harm.append(unm_p_to_vis[pi])
                        else:
                            is_semi = any(
                                abs(p - int(g["pitch_midi"])) == 1
                                and float(g["onset_s"]) - 0.050 <= t0 <= float(g["offset_s"]) + 0.050
                                for g in gt_in
                            )
                            if is_semi:
                                cat = "fp_semitone_pm1"
                            else:
                                cat = "fp_unexplained_other"
                                vis_fp_other.append(unm_p_to_vis[pi])
            fp_cat[cat] += 1
            mix_fp[cat] += 1

        tp_m = len(pairs_50)
        f1_m = (2.0 * tp_m / (len(gt_in) + len(ev_in))) if (len(gt_in) + len(ev_in)) > 0 else 1.0
        per_mix_rows.append({
            "pub_key": pk,
            "suite": suite,
            "env": env_tag,
            "pan": pan_tag,
            "n_tracks": int(am.get("n_tracks", 0)),
            "archetype": str(am.get("archetype", "")),
            "gt": len(gt_in),
            "pred": len(ev_in),
            "tp50": tp_m,
            "r50": round(tp_m / max(len(gt_in), 1), 4),
            "p50": round(tp_m / max(len(ev_in), 1), 4),
            "f1_50": round(f1_m, 4),
            "top_fn": mix_fn.most_common(3),
            "top_fp": mix_fp.most_common(3),
        })

    # Verify exact parity with frozen g06_h1_results.json!
    res_frozen = json.loads((h1_dir / "run_h1_v2" / "g06_h1_results.json").read_text(encoding="utf-8"))
    f_all = res_frozen["det_tb"]["H1_V2_MONLY"]["all_60"]
    print(f"PARITY CHECK (H1_V2_MONLY all_60): computed TP={tot_tp50}/GT={tot_gt}/Pred={tot_pred} vs frozen TP={f_all['total_tp50']}/GT={f_all['total_gt']}/Pred={f_all['total_pred']}")

    def _summarize_vis(vlist: List[Dict[str, float]]) -> Dict[str, Any]:
        if not vlist:
            return {"n": 0}
        n = len(vlist)
        h1_8 = [x["h1_8_max_prom_db"] for x in vlist]
        h1 = [x["h1_prom_db"] for x in vlist]
        h9_16 = [x["h9_16_max_prom_db"] for x in vlist]
        s0_max = [x["h1_8_max_s0_db"] for x in vlist]
        flx = [x["h1_8_max_flux"] for x in vlist]
        cgap = [x["center_gap_db"] for x in vlist]
        off_nz = sum(1 for x in vlist if x["peak_off_bin"] != 0.0)
        vis_ge6 = sum(1 for v in h1_8 if v >= 6.0)
        vis_ge3 = sum(1 for v in h1_8 if v >= 3.0)
        weak_h1_8_strong_h9_16 = sum(1 for x in vlist if x["h1_8_max_prom_db"] < 3.0 and x["h9_16_max_prom_db"] >= 6.0)
        very_quiet = sum(1 for v in s0_max if v < -40.0)
        return {
            "n": n,
            "frac_h1_8_ge_6db": round(vis_ge6 / n, 4),
            "frac_h1_8_ge_3db": round(vis_ge3 / n, 4),
            "frac_weak_h1_8_but_strong_h9_16": round(weak_h1_8_strong_h9_16 / n, 4),
            "frac_s0_lt_m40db": round(very_quiet / n, 4),
            "frac_peak_off_center_bin": round(off_nz / n, 4),
            "h1_prom_db": _quantiles(h1),
            "h1_8_max_prom_db": _quantiles(h1_8),
            "h9_16_max_prom_db": _quantiles(h9_16),
            "h1_8_max_s0_db": _quantiles(s0_max),
            "h1_8_max_flux": _quantiles(flx),
            "center_gap_db": _quantiles(cgap),
        }

    def _strata_rates(d: Mapping[str, Counter]) -> Dict[str, Any]:
        res = {}
        for k, c in sorted(d.items(), key=lambda kv: -kv[1]["gt"]):
            gt_n = c["gt"]
            tp_n = c["tp50"]
            if gt_n == 0:
                continue
            res[k] = {
                "gt": gt_n,
                "tp50": tp_n,
                "r50": round(tp_n / gt_n, 4),
                "fn_absent_rate": round(c["fn_truly_absent"] / gt_n, 4),
                "fn_lag_rate": round((c["fn_timing_late_50_250"] + c["fn_timing_early_50_250"] + c["fn_timing_250_750"]) / gt_n, 4),
                "fn_glue_rate": round(c["fn_sustain_glue"] / gt_n, 4),
            }
        return res

    summary = {
        "schema": "e105_r6_autopsy_v1.0",
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "parity": {
            "computed": {"tp50": tot_tp50, "gt": tot_gt, "pred": tot_pred, "fn50": tot_gt - tot_tp50, "fp50": tot_pred - tot_tp50},
            "frozen": {"tp50": f_all["total_tp50"], "gt": f_all["total_gt"], "pred": f_all["total_pred"]},
        },
        "fn_breakdown": dict(fn_cat.most_common()),
        "fn_oct_detail": dict(fn_oct_detail),
        "timing_lags_50_250_ms": _quantiles(timing_lags_50_250),
        "timing_lags_250_750_ms": _quantiles(timing_lags_250_750),
        "fp_breakdown": dict(fp_cat.most_common()),
        "fp_harm_detail": dict(fp_harm_detail.most_common()),
        "strata": {
            "by_poly": _strata_rates(by_poly),
            "by_shadow": _strata_rates(by_shadow),
            "by_dur": _strata_rates(by_dur),
            "by_env": _strata_rates(by_env),
            "by_pan": _strata_rates(by_pan),
            "by_snd_cls": _strata_rates(by_snd_cls),
            "by_role": _strata_rates(by_role),
            "by_engine": _strata_rates(by_engine),
            "by_cents": _strata_rates(by_cents),
        },
        "d_h1_f5_representation_probe": {
            "tp50": _summarize_vis(vis_tp),
            "fn_truly_absent": _summarize_vis(vis_fn_absent),
            "fn_timing_lag": _summarize_vis(vis_fn_lag),
            "fn_sustain_glue": _summarize_vis(vis_fn_glue),
            "fp_harmonic_ghost": _summarize_vis(vis_fp_harm),
            "fp_unexplained_other": _summarize_vis(vis_fp_other),
        },
        "worst_10_mixes": sorted(per_mix_rows, key=lambda r: r["f1_50"])[:10],
        "best_10_mixes": sorted(per_mix_rows, key=lambda r: -r["f1_50"])[:10],
    }

    out_p = out_dir / "e105_r6_autopsy.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"\nSaved {out_p} in {summary['wall_s']}s")
    print("\n=== FN50 BREAKDOWN (total =", tot_gt - tot_tp50, ") ===")
    for k, v in summary["fn_breakdown"].items():
        print(f"  {k:28s}: {v:5d} ({100.0*v/max(tot_gt-tot_tp50,1):5.1f}% of FN, {100.0*v/tot_gt:5.1f}% of GT)")
    print("  FN oct detail:", summary["fn_oct_detail"])
    print("  Timing lag 50-250ms:", summary["timing_lags_50_250_ms"])
    print("  Timing lag 250-750ms:", summary["timing_lags_250_750_ms"])

    print("\n=== FP50 BREAKDOWN (total =", tot_pred - tot_tp50, ") ===")
    for k, v in summary["fp_breakdown"].items():
        print(f"  {k:28s}: {v:5d} ({100.0*v/max(tot_pred-tot_tp50,1):5.1f}% of FP, {100.0*v/tot_pred:5.1f}% of Pred)")
    print("  FP harm detail:", summary["fp_harm_detail"])

    print("\n=== STRATA RECALL SPLITS ===")
    for sname in ("by_poly", "by_shadow", "by_dur", "by_env", "by_pan", "by_snd_cls", "by_role", "by_engine", "by_cents"):
        print(f"  [{sname}]")
        for k, v in summary["strata"][sname].items():
            print(f"    {k:24s}: GT={v['gt']:4d} R50={v['r50']:.4f} absent={v['fn_absent_rate']:.3f} lag={v['fn_lag_rate']:.3f} glue={v['fn_glue_rate']:.3f}")

    print("\n=== [D-H1-F5] FRONTEND REPRESENTATION PROBE (StereoSCMFrontend ONLY) ===")
    for grp, st in summary["d_h1_f5_representation_probe"].items():
        if st["n"] == 0:
            continue
        print(
            f"  {grp:22s} (n={st['n']:4d}): h1_8>=6dB={100*st['frac_h1_8_ge_6db']:5.1f}% "
            f"h1_8>=3dB={100*st['frac_h1_8_ge_3db']:5.1f}% "
            f"h9_16_only={100*st['frac_weak_h1_8_but_strong_h9_16']:4.1f}% "
            f"s0<-40dB={100*st['frac_s0_lt_m40db']:4.1f}% "
            f"med_h1={st['h1_prom_db']['p50']:5.1f}dB med_h1_8={st['h1_8_max_prom_db']['p50']:5.1f}dB "
            f"med_flux={st['h1_8_max_flux']['p50']:.3f} off_ctr={100*st['frac_peak_off_center_bin']:4.1f}%"
        )

    print("\n=== WORST 8 MIXES ===")
    for r in summary["worst_10_mixes"][:8]:
        print(f"  {r['pub_key']:16s} ({r['env']:4s},{r['n_tracks']}t,{r['archetype'][:22]:22s}): F1={r['f1_50']:.4f} R={r['r50']:.3f} P={r['p50']:.3f} topFN={r['top_fn'][:2]} topFP={r['top_fp'][:2]}")


if __name__ == "__main__":
    main()
