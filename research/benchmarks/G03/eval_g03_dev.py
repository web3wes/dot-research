#!/usr/bin/env python3
"""`G03` Phase 0b Dev Baseline & Oracle Evaluator (`R71-Branch-G`, Zero-Bank, CPU-Only).

Implements Entry 054 (`G03_CONTRACT.md` v1.0, `R5`):
- Zero access to private directories, `external_eval`, or `general_separator_bank` (enforced via `sys.addaudithook`
  installed strictly inside `main()` and `_worker_loop()` — `AST top_expr == []`).
- Zero edits to frozen `B1 (8a042700...)`, `S1b (c659c0b3...)`, `S2b (cc7f49fa...)`, `S3a (4fcab754...)`, `S3b (552908cc...)`.
- Explicitly passes `WINNER_CFG` (`use_s3b2_lockout=False, f1_variant="D15", max_poly=8`) for both `C0` (`use_s3a_c1=False`)
  and `C1_v2` (`use_s3a_c1=True`) with hard runtime assertions.
- Never hardcodes `16.0 s` (handles exact `12.70–20.16 s` varispeed durations).
- Scores distinct, never-mixed pitch columns (`raw`, `snd`, `snd_dbl`, `oct` secondary, plus `R50_faithful_trk` recall-only
  and mix-level `M50_faithful` strictly on `100%`-`faithful_0` mixes) across `all_12`, `native_s0`, `varispeed_s_ne0`,
  `native_excl_arch5`, `varispeed_excl_arch5`, `crisp_atk`, `crisp_rel`, `tight_pan`, `faithful_mixes`, `2trk/3trk/4trk`.
- Persists `g03_dev_baseline_results.json` and `g03_dev_oracle_scores.npz` for read-only `G03-S1` error anatomy.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_G03 = 8388608.0
MIDI_KEYS = list(range(21, 109))
FORBIDDEN_TOKENS = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
)

EXPECTED_SHAS = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
}

WINNER_BASE_CFG = {
    "use_s3b1_anchor": True,
    "use_s3b2_lockout": False,
    "use_fp1_trem_oct": True,
    "use_fp2_am_hall": True,
    "use_fp3_wallach": True,
    "use_fp4_order": True,
    "use_fp5_bass_rel": True,
    "max_poly": 8,
    "f1_variant": "D15",
}


def install_audit_guard(tag: str) -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {s}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, str(p))
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _strip_events(evs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
            "track_id": str(e.get("track_id", "track_1")),
        }
        for e in evs
    ]


def _events_to_grid100(events: Sequence[Dict[str, Any]], dur_s: float) -> np.ndarray:
    n_100 = max(1, int(math.floor(dur_s / 0.10)))
    grid = np.full((n_100, 88), -1.0, dtype=np.float64)
    for ev in events:
        ki = int(ev["pitch_midi"]) - 21
        if 0 <= ki < 88:
            i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
            if i1 > i0:
                grid[i0:i1, ki] = 1.0
    return grid


def _clusters_from_notes(gt_notes: Sequence[Dict[str, Any]], cluster_gap_s: float) -> List[float]:
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    clusters: List[float] = []
    for on in onsets:
        if not clusters or (on - clusters[-1]) > cluster_gap_s:
            clusters.append(on)
    return clusters


def _eval_oracle_c1v2_mat(
    wav_fs: np.ndarray,
    sr: int,
    clusters: Sequence[float],
    bank: Any,
    cal: Dict[str, Any],
    s3a_mod: Any,
) -> np.ndarray:
    dur_total = len(wav_fs) / float(sr)
    cfg_c1 = s3a_mod.DEFAULT_CFG
    assert bool(cfg_c1.use_c1) and (not bool(cfg_c1.use_c3))
    sc_list: List[np.ndarray] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_total - 0.01) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav_fs), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav_fs, centers_samp=c_pts, win_bounds=wb)
        n_f = max(1, int(len(c_pts)))
        t_sp = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
        _, sc, _ = s3a_mod.infer_frame_g02s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
            cfg=cfg_c1, n_frames=n_f, t_span=t_sp,
        )
        sc_list.append(sc.astype(np.float64))
    return np.vstack(sc_list) if sc_list else np.zeros((0, 88), dtype=np.float64)


def _eval_oracle_c0_mat(
    wav_fs: np.ndarray,
    sr: int,
    clusters: Sequence[float],
    bank: Any,
    cal: Dict[str, Any],
    b1_mod: Any,
) -> np.ndarray:
    dur_total = len(wav_fs) / float(sr)
    sc_list: List[np.ndarray] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, dur_total - 0.01) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav_fs), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav_fs, centers_samp=c_pts, win_bounds=wb)
        _, sc, _ = b1_mod.infer_frame_s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
        )
        sc_list.append(sc.astype(np.float64))
    return np.vstack(sc_list) if sc_list else np.zeros((0, 88), dtype=np.float64)


def _worker_fn(
    wid: int,
    br_str: str,
    items: List[Dict[str, Any]],
    arms: List[str],
    oracle_only: bool,
    out_q: Any,
) -> None:
    install_audit_guard(f"G03_DEV_W{wid}")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    br = Path(br_str)
    obs = load_mod("g02_s3b_w", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py")
    par = obs.load_parents(verify_sha=True)
    b1, s1b, s2b, s3a = par["b1"], par["s1b"], par["s2b"], par["s3a"]

    cfg_c0 = obs.S3bConfig(use_s3a_c1=False, **WINNER_BASE_CFG)
    cfg_c1 = obs.S3bConfig(use_s3a_c1=True, **WINNER_BASE_CFG)
    assert (not cfg_c0.use_s3b2_lockout) and (not cfg_c0.use_s3a_c1) and cfg_c0.f1_variant == "D15"
    assert (not cfg_c1.use_s3b2_lockout) and cfg_c1.use_s3a_c1 and cfg_c1.f1_variant == "D15"

    bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1.calibrate_s3_zero_shot(bank441_b1)

    cals_s3 = obs.build_calibrations(par)
    bank48_s3, cal48_s3 = cals_s3["bank48"], cals_s3["cal48"]
    bank441_s3, cal441_s3 = cals_s3["bank441"], cals_s3["cal441"]
    N_B = int(b1.N_B)
    centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)

    out_rows: List[Tuple[str, Dict[str, Any]]] = []
    for it in items:
        key = str(it["key"])
        ap = Path(it["audio_abs"])
        sr = int(it["sr"])
        scale = float(it["scale"])
        if ap.suffix.lower() == ".npy":
            wav = np.load(ap, allow_pickle=False).astype(np.float64, copy=False) * scale
        else:
            w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
            assert int(sr_in) == sr
            wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale
        bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
        bs3, cs3 = (bank48_s3, cal48_s3) if sr == 48000 else (bank441_s3, cal441_s3)

        clusters = it["clusters"]
        sc_c0 = _eval_oracle_c0_mat(wav, sr, clusters, bb1, cb1, b1)
        sc_c1 = _eval_oracle_c1v2_mat(wav, sr, clusters, bs3, cs3, s3a)

        rec: Dict[str, Any] = {
            "sc_c0": sc_c0,
            "sc_c1": sc_c1,
            "events": {},
            "wall_s": {},
            "f1_inv_delta": 0.0,
        }
        if not oracle_only:
            if "b1" in arms:
                t0 = time.perf_counter()
                ev_b1, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
                rec["events"]["b1"] = _strip_events(ev_b1)
                rec["wall_s"]["b1"] = round(time.perf_counter() - t0, 2)

            need_s3 = ("b2_c0" in arms) or ("b2_c1v2" in arms)
            if need_s3:
                fe_s3 = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                fe10_s3 = obs.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
                for tag, cfg_use in (("b2_c0", cfg_c0), ("b2_c1v2", cfg_c1)):
                    if tag not in arms:
                        continue
                    t0 = time.perf_counter()
                    ev_raw, _ = obs.track_notes_g02s3b(
                        wav, bs3, cs3, cfg=cfg_use,
                        return_frame_grid_100ms=False, parents=par,
                        fe_in=fe_s3, fe10_in=fe10_s3, s3a_cache={},
                    )
                    ev_raw_c = _strip_events(ev_raw)
                    feats = s2b.extract_event_features(
                        wav=wav, sr=sr, events=ev_raw_c, bank=bs3, cal=cs3,
                        centers_hz=centers_hz, fe=fe_s3,
                        extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                        hop_s=0.020, also_admission=True,
                    )
                    ev_d15, _ = obs.run_s2b_variant(ev_raw_c, feats, "D15", s2b, forced_k=None)
                    ev_ild, _ = obs.run_s2b_variant(ev_raw_c, feats, "ild_blend", s2b, forced_k=None)
                    rec["events"][f"{tag}_d15"] = _strip_events(ev_d15)
                    rec["events"][f"{tag}_ild"] = _strip_events(ev_ild)
                    rec["wall_s"][tag] = round(time.perf_counter() - t0, 2)
                    # Event invariance check
                    s_base = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev_raw_c)
                    for ev_v in (rec["events"][f"{tag}_d15"], rec["events"][f"{tag}_ild"]):
                        sv = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev_v)
                        if len(sv) != len(s_base):
                            rec["f1_inv_delta"] = float("inf")
                        else:
                            for a, b in zip(s_base, sv):
                                rec["f1_inv_delta"] = max(rec["f1_inv_delta"], abs(a[0]-b[0]), abs(a[1]-b[1]), abs(a[2]-b[2]))
                del fe_s3, fe10_s3
        out_rows.append((key, rec))
    out_q.put(out_rows)


def _active_sets_at(gt_notes: Sequence[Dict[str, Any]], tc: float) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    raw: Set[int] = set()
    snd: Set[int] = set()
    dbl: Set[int] = set()
    faith: Set[int] = set()
    for n in gt_notes:
        if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            raw.add(kp)
            snd.add(ks)
            dbl.add(ks)
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                dbl.add(kp - 12)
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                dbl.add(kp - 24)
            if sc == "faithful_0":
                faith.add(kp)
    return raw, snd, dbl, faith


def _score_oracle_matrix(
    sc_mat: np.ndarray,
    clusters: Sequence[float],
    gt_notes: Sequence[Dict[str, Any]],
    auroc_fn: Any,
) -> Dict[str, Any]:
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}  # tp, fp, fn, exact
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys = []
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci]
        pred = {21 + i for i in range(88) if sc[i] > 0.0}
        raw, snd, dbl, faith = _active_sets_at(gt_notes, tc)
        for m, gset in (("raw", raw), ("snd", snd), ("snd_dbl", dbl)):
            tp = len(pred & gset)
            fp = len(pred - gset)
            fn = len(gset - pred)
            counts[m][0] += tp; counts[m][1] += fp; counts[m][2] += fn
            if pred == gset:
                counts[m][3] += 1
            yt[m].append(np.array([1 if k in gset else 0 for k in MIDI_KEYS], dtype=np.int32))
        ys.append(sc.astype(np.float64))
        # Octave-folded pitch class (12-dim)
        p_pc = {p % 12 for p in pred}
        g_pc = {p % 12 for p in raw}
        counts["oct"][0] += len(p_pc & g_pc)
        counts["oct"][1] += len(p_pc - g_pc)
        counts["oct"][2] += len(g_pc - p_pc)
        if p_pc == g_pc:
            counts["oct"][3] += 1
        # Faithful-track recall only
        f_tp += len(pred & faith)
        f_fn += len(faith - pred)

    out: Dict[str, Any] = {"n_clusters": len(clusters)}
    ys_cat = np.concatenate(ys) if ys else np.zeros(0)
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        d = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if m != "oct" and ys:
            au, pr = auroc_fn(np.concatenate(yt[m]), ys_cat)
            d["auroc"] = round(float(au), 4)
            d["pr_auc"] = round(float(pr), 4)
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
    out["faithful_trk_n"] = f_tp + f_fn
    return out


def _notes_variant(gt_notes: Sequence[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in gt_notes:
        kp = int(n["pitch_midi"])
        ks = int(n.get("sounding_pitch_midi", kp))
        sc = str(n.get("sounding_class", "faithful_0"))
        if mode == "raw":
            out.append(dict(n))
        elif mode == "snd":
            out.append({**n, "pitch_midi": ks})
        elif mode == "snd_dbl":
            out.append({**n, "pitch_midi": ks})
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                out.append({**n, "pitch_midi": kp - 12})
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                out.append({**n, "pitch_midi": kp - 24})
        elif mode == "faithful_only":
            if sc == "faithful_0":
                out.append(dict(n))
        else:
            raise ValueError(mode)
    return out


def _match_oct_folded(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> Dict[str, Any]:
    pairs: List[Tuple[int, float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            pp = int(p["pitch_midi"])
            if (pp % 12) == (gp % 12):
                don = abs(float(p["onset_s"]) - gon)
                if don <= tol_s + 1e-9:
                    pairs.append((0 if pp == gp else 1, don, gi, pi))
    pairs.sort()
    ug: Set[int] = set(); up: Set[int] = set()
    for _, _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi)
    tp = len(ug)
    fp = len(pred_events) - tp
    fn = len(gt_notes) - tp
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4)}


def _octave_hallucinations(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    gt_p = {int(n["pitch_midi"]) for n in gt_notes}
    gt_pc = {p % 12 for p in gt_p}
    oct_fp = 0
    other_wp = 0
    for e in pred_events:
        pp = int(e["pitch_midi"])
        if pp not in gt_p:
            if (pp % 12) in gt_pc:
                oct_fp += 1
            else:
                other_wp += 1
    return {"oct_halluc_ev": oct_fp, "other_wrong_pitch_ev": other_wp}


def _agg_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    def _m(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None
    out: Dict[str, Any] = {
        "n": len(rows),
        "total_gt": int(sum(r["n_gt"] for r in rows)),
        "total_pred": int(sum(r["n_pred"] for r in rows)),
        "m50_raw": _m("m50_raw"),
        "m50_snd": _m("m50_snd"),
        "m50_snd_dbl": _m("m50_snd_dbl"),
        "m50_oct_sec": _m("m50_oct_sec"),
        "r50_faithful_trk": _m("r50_faithful_trk"),
        "m100_snd": _m("m100_snd"),
        "off50_snd": _m("off50_snd"),
        "fr100_snd": _m("fr100_snd"),
        "track_f1_raw": _m("track_f1_raw"),
        "track_f1_snd": _m("track_f1_snd"),
        "id_switches_snd": int(sum(r["id_switches_snd"] for r in rows)),
        "ari_snd": _m("ari_snd"),
        "exact_k": f"{sum(int(r['exact_k']) for r in rows)}/{len(rows)}",
        "mean_k_hat": round(float(np.mean([r["k_hat"] for r in rows])), 2),
        "mean_k_gt": round(float(np.mean([r["k_gt"] for r in rows])), 2),
        "dens_min": round(float(min(r["density"] for r in rows)), 3),
        "dens_max": round(float(max(r["density"] for r in rows)), 3),
        "cap_own_ora_snd": _m("cap_own_ora_snd"),
    }
    return out


def _agg_ora_slice(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for m in ("raw", "snd", "snd_dbl", "oct"):
        out[f"{m}_f1"] = round(float(np.mean([r[m]["f1"] for r in rows])), 4)
        out[f"{m}_p"] = round(float(np.mean([r[m]["prec"] for r in rows])), 4)
        out[f"{m}_r"] = round(float(np.mean([r[m]["rec"] for r in rows])), 4)
        if m != "oct":
            out[f"{m}_auroc"] = round(float(np.mean([r[m]["auroc"] for r in rows])), 4)
            out[f"{m}_prauc"] = round(float(np.mean([r[m]["pr_auc"] for r in rows])), 4)
    fvs = [r["faithful_trk_rec"] for r in rows if r.get("faithful_trk_rec") is not None]
    out["faithful_trk_rec"] = round(float(np.mean(fvs)), 4) if fvs else None
    return out


def _paired_wtl(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x - y > eps)
    l = sum(1 for x, y in zip(a, b) if y - x > eps)
    t = len(a) - w - l
    n = w + l
    p1 = round(sum(math.comb(n, i) for i in range(w, n + 1)) / float(1 << n), 6) if n > 0 else None
    return {"w": w, "t": t, "l": l, "p1_notie": p1}


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_check_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def main() -> int:
    install_audit_guard("G03_DEV_MAIN")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"

    br = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier-a-dir", type=Path, default=br / "benchmarks/G03/tier_a_dev")
    ap.add_argument("--tier-b-dir", type=Path, default=br / "benchmarks/G03/tier_b_dev")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G03_F3_representation/phase0b_baseline")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", type=str, default="b1,b2_c0,b2_c1v2")
    ap.add_argument("--oracle-only", action="store_true")
    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    # Verify frozen parent SHAs
    paths = {
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
    }
    for k, exp in EXPECTED_SHAS.items():
        got = sha256_file(paths[k])
        assert got == exp, f"SHA drift on {k}: {got} != {exp}"

    ev_g02 = load_mod("evg02_m", paths["eval_g02_dev"])
    ev_s2 = load_mod("evs2_m", paths["eval_g02_s2"])
    b1_m = load_mod("b1_m", paths["B1"])

    ma_p = args.tier_a_dir / "manifest.json"
    mb_p = args.tier_b_dir / "manifest.json"
    ma = json.loads(ma_p.read_text(encoding="utf-8"))
    mb = json.loads(mb_p.read_text(encoding="utf-8"))
    assert ma.get("split") == "dev" and mb.get("split") == "dev", "eval_g03_dev.py is for dev split only!"

    items: List[Dict[str, Any]] = []
    ta_meta: Dict[str, Dict[str, Any]] = {}
    tb_meta: Dict[str, Dict[str, Any]] = {}
    gt_store: Dict[str, Dict[str, Any]] = {}
    clusters_store: Dict[str, List[float]] = {}

    for rec in ma["records"]:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        gt = list(rec["notes"])
        cl = _clusters_from_notes(gt, 0.008)
        items.append({"key": key, "suite": "TA", "sr": int(rec["sample_rate"]), "scale": 1.0,
                      "audio_abs": str((args.tier_a_dir / rec["audio_relpath"]).resolve()), "clusters": cl})
        ta_meta[key] = rec
        gt_store[key] = {"gt": gt, "rest": list(rec.get("rest_windows_s", []))}
        clusters_store[key] = cl

    p12_audit: List[Dict[str, Any]] = []
    for hdr in mb["arrangements"]:
        slug = str(hdr["slug"])
        aid = str(hdr["arrangement_id"])
        key = f"TB::{aid}"
        am = json.loads((args.tier_b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        gt = list(am["notes"])
        cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "TB", "sr": int(am["native_sr"]), "scale": FS_G03,
                      "audio_abs": str((args.tier_b_dir / am["audio_relpath"]).resolve()), "clusters": cl})
        tb_meta[key] = am
        gt_store[key] = {"gt": gt, "rest": []}
        clusters_store[key] = cl
        for tr in am["tracks"]:
            if tr["sounding_class"] in ("transposed_p12", "transposed_p24", "transposed_m24", "octave_doubled_0_m24"):
                sp = tr.get("sounding_profile", {})
                p12_audit.append({
                    "arrangement_id": aid, "track_id": tr["track_id"], "role": tr["role"], "engine": tr["engine"],
                    "sounding_class": tr["sounding_class"], "reason": tr["sounding_reason"],
                    "s0": sp.get("med_snr_db", {}).get("0"), "sp12": sp.get("med_snr_db", {}).get("12"),
                    "sp19": sp.get("med_snr_db", {}).get("19"), "dp19": sp.get("med_p_minus_p0_db", {}).get("19"),
                    "sm24": sp.get("med_snr_db", {}).get("-24"), "dm24": sp.get("med_p_minus_p0_db", {}).get("-24"),
                })

    # Balance Tier B first across workers
    tb_its = sorted([x for x in items if x["suite"] == "TB"], key=lambda d: d["key"])
    ta_its = sorted([x for x in items if x["suite"] == "TA"], key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    for i, x in enumerate(tb_its): shards[i % nw].append(x)
    for i, x in enumerate(ta_its): shards[i % nw].append(x)

    print(f"[eval_g03_dev] items={len(items)} (TA={len(ta_its)}, TB={len(tb_its)}) workers={nw} arms={arms} oracle_only={args.oracle_only}", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), shards[wid], arms, args.oracle_only, q)) for wid in range(nw)]
    for p in procs: p.start()
    raw_res: Dict[str, Dict[str, Any]] = {}
    for _ in procs:
        for k, v in q.get():
            raw_res[k] = v
    for p in procs: p.join(timeout=60)
    wall_total = round(time.perf_counter() - t0, 2)
    print(f"[eval_g03_dev] workers done in {wall_total}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save oracle score matrices for read-only G03-S1 anatomy
    npz_dict: Dict[str, np.ndarray] = {}
    for k in sorted(raw_res.keys()):
        npz_dict[f"{k}__c0"] = raw_res[k]["sc_c0"].astype(np.float32)
        npz_dict[f"{k}__c1"] = raw_res[k]["sc_c1"].astype(np.float32)
        npz_dict[f"{k}__clusters"] = np.asarray(clusters_store[k], dtype=np.float64)
    npz_p = args.out_dir / "g03_dev_oracle_scores.npz"
    np.savez_compressed(npz_p, **npz_dict)

    # Score S3a Oracles
    ora_out: Dict[str, Any] = {}
    ora_tb_rows_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for oname, sfld in (("C0_B1", "sc_c0"), ("C1_v2", "sc_c1")):
        ta_o: Dict[str, Any] = {}
        for k in sorted(ta_meta.keys()):
            o = _score_oracle_matrix(raw_res[k][sfld], clusters_store[k], gt_store[k]["gt"], ev_g02.auroc_and_prauc)
            o["tier"] = ta_meta[k]["tier"]
            if ta_meta[k]["excerpt_id"] in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
                gt_p = {int(n["pitch_midi"]) for n in gt_store[k]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = raw_res[k][sfld]
                o["oct_halluc_frames"] = int(sum(1 for r in range(len(scm)) if any(scm[r, i] > 0 and (21+i) not in gt_p and ((21+i)%12) in gt_pc for i in range(88))))
            ta_o[ta_meta[k]["excerpt_id"]] = o
        ta_tier_o = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "R0"):
            sub = [v for v in ta_o.values() if v["tier"] == tr]
            if sub:
                ta_tier_o[tr] = {"n": len(sub), "f1": round(float(np.mean([x["raw"]["f1"] for x in sub])), 4),
                                 "auroc": round(float(np.mean([x["raw"]["auroc"] for x in sub])), 4),
                                 "prauc": round(float(np.mean([x["raw"]["pr_auc"] for x in sub])), 4)}
        tb_o: Dict[str, Dict[str, Any]] = {}
        for k in sorted(tb_meta.keys()):
            am = tb_meta[k]
            o = _score_oracle_matrix(raw_res[k][sfld], clusters_store[k], gt_store[k]["gt"], ev_g02.auroc_and_prauc)
            o["arrangement_id"] = am["arrangement_id"]
            o["archetype"] = am["archetype"]
            o["is_native_s0"] = am["is_native_s0"]
            o["is_tight_pan"] = am["is_tight_pan"]
            o["is_faithful_mix"] = bool(am["n_faithful_tracks"] == am["n_tracks"])
            o["n_tracks"] = am["n_tracks"]
            tb_o[am["arrangement_id"]] = o
        ora_tb_rows_by_name[oname] = tb_o
        vals = list(tb_o.values())
        slices = {
            "all_12": _agg_ora_slice(vals),
            "native_s0": _agg_ora_slice([v for v in vals if v["is_native_s0"]]),
            "varispeed_s_ne0": _agg_ora_slice([v for v in vals if not v["is_native_s0"]]),
            "native_excl_arch5": _agg_ora_slice([v for v in vals if v["is_native_s0"] and v["archetype"] != 5]),
            "varispeed_excl_arch5": _agg_ora_slice([v for v in vals if (not v["is_native_s0"]) and v["archetype"] != 5]),
            "faithful_mixes": _agg_ora_slice([v for v in vals if v["is_faithful_mix"]]),
            "tight_pan": _agg_ora_slice([v for v in vals if v["is_tight_pan"]]),
            "2trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 2]),
            "3trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 3]),
            "4trk": _agg_ora_slice([v for v in vals if v["n_tracks"] == 4]),
        }
        ora_out[oname] = {"tier_a_by_tier": ta_tier_o, "tier_a_m6": {k: v for k, v in ta_o.items() if k.startswith("M6_")},
                          "tier_b_slices": slices, "tier_b_per_item": tb_o}

    # Oracle R0_01 == R0_02 scale invariance
    ora_scale = {}
    k01, k02 = "TA::R0_01_scale_05x_3trk_plate", "TA::R0_02_scale_20x_3trk_plate"
    if k01 in raw_res and k02 in raw_res:
        for oname, sfld in (("C0_B1", "sc_c0"), ("C1_v2", "sc_c1")):
            d = float(np.max(np.abs(raw_res[k01][sfld] - raw_res[k02][sfld])))
            ora_scale[oname] = {"max_abs_diff": d, "bit_exact": bool(d == 0.0)}

    # Pre-registered reversal rule
    c0_snd = float(ora_out["C0_B1"]["tier_b_slices"]["all_12"]["snd_f1"])
    c1_snd = float(ora_out["C1_v2"]["tier_b_slices"]["all_12"]["snd_f1"])
    max_snd = max(c0_snd, c1_snd)
    reversal = {
        "c0_ora_snd_all12": c0_snd, "c1_ora_snd_all12": c1_snd,
        "max_ora_snd_all12": max_snd, "threshold": 0.70,
        "triggered": bool(max_snd >= 0.70),
        "direction": "PIVOT_TO_F1_F2_F4" if max_snd >= 0.70 else "PROCEED_G03_S1_F3",
    }

    # Closed-loop arms
    f1_max_inv = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)
    cl_arm_list = []
    if not args.oracle_only:
        if "b1" in arms: cl_arm_list.append(("b1", "C0_B1"))
        if "b2_c0" in arms: cl_arm_list.extend([("b2_c0_d15", "C0_B1"), ("b2_c0_ild", "C0_B1")])
        if "b2_c1v2" in arms: cl_arm_list.extend([("b2_c1v2_d15", "C1_v2"), ("b2_c1v2_ild", "C1_v2")])

    arms_out: Dict[str, Any] = {}
    for arm_id, own_ora in cl_arm_list:
        ta_rows = []
        for k in sorted(ta_meta.keys()):
            rec = ta_meta[k]
            eid = rec["excerpt_id"]
            gt = gt_store[k]["gt"]
            ev = raw_res[k]["events"][arm_id]
            dur = float(rec["duration_s"])
            g100 = _events_to_grid100(ev, dur)
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp = rtot = 0
            for t0r, t1r in gt_store[k]["rest"]:
                f0 = int(math.ceil(t0r / 0.10))
                f1i = min(len(g100), int(math.floor(t1r / 0.10)))
                if f1i > f0:
                    rtot += (f1i - f0)
                    rfp += int(np.sum(np.any(g100[f0:f1i] > 0.0, axis=1)))
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
                extra.update(_octave_hallucinations(gt, ev))
            elif eid == "R0_06_trap_clack_and_tremolo":
                extra["clack_ev"] = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                extra["trem_ev"] = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
            ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"], "is_control": bool(rec["is_control"]),
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": det["k_gt"], "k_hat": det["k_hat"], "id_switches": det["id_switches"],
                "rest_fp": rfp, "rest_tot": rtot, "extra": extra,
            })
        ta_by_tier = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "R0"):
            sub = [r for r in ta_rows if r["tier"] == tr]
            if sub:
                ta_by_tier[tr] = {
                    "n": len(sub),
                    "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                    "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                    "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                    "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                    "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                }
        g_tiers = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in ta_by_tier]
        ta_macro_7 = round(float(np.mean([ta_by_tier[t]["m50"] for t in g_tiers])), 4) if g_tiers else 0.0
        g6_tiers = [t for t in ("M1", "M2", "M3", "M4", "M5", "R0") if t in ta_by_tier]
        ta_macro_6 = round(float(np.mean([ta_by_tier[t]["m50"] for t in g6_tiers])), 4) if g6_tiers else 0.0

        # Scale invariance R0_01 == R0_02
        r0_inv = {"identical": False}
        if k01 in raw_res and k02 in raw_res:
            ea = sorted(raw_res[k01]["events"][arm_id], key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
            eb = sorted(raw_res[k02]["events"][arm_id], key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
            if len(ea) == len(eb) and [e["pitch_midi"] for e in ea] == [e["pitch_midi"] for e in eb]:
                don = max((abs(x["onset_s"]-y["onset_s"]) for x, y in zip(ea, eb)), default=0.0)
                dof = max((abs(x["offset_s"]-y["offset_s"]) for x, y in zip(ea, eb)), default=0.0)
                r0_inv = {"identical": bool(don < 1e-12 and dof < 1e-12), "max_dt_on": don, "max_dt_off": dof,
                          "tracks_exact": [e["track_id"] for e in ea] == [e["track_id"] for e in eb], "n": len(ea)}
            else:
                r0_inv = {"identical": False, "n_05x": len(ea), "n_20x": len(eb)}

        tb_rows = []
        for k in sorted(tb_meta.keys()):
            am = tb_meta[k]
            aid = am["arrangement_id"]
            gt_raw = gt_store[k]["gt"]
            gt_snd = _notes_variant(gt_raw, "snd")
            gt_dbl = _notes_variant(gt_raw, "snd_dbl")
            gt_f = _notes_variant(gt_raw, "faithful_only")
            ev = raw_res[k]["events"][arm_id]
            dur = float(am["duration_s"])
            g100 = _events_to_grid100(ev, dur)
            m50_r = ev_g02.match_mirex_events(gt_raw, ev, 0.050, False)
            m50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)
            m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
            m50_o = _match_oct_folded(gt_raw, ev, 0.050)
            m100_s = ev_g02.match_mirex_events(gt_snd, ev, 0.100, False)
            off50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)
            fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
            det_r = ev_s2.score_track_detailed(gt_raw, ev, tol_s=0.060)
            det_s = ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)
            r50_f = round(float(ev_g02.match_mirex_events(gt_f, ev, 0.050, False)["rec"]), 4) if gt_f else None
            o_snd_f1 = float(ora_tb_rows_by_name[own_ora][aid]["snd"]["f1"])
            tb_rows.append({
                "arrangement_id": aid, "archetype": am["archetype"], "shift_semis": am["shift_semis"],
                "bpm": am["bpm"], "duration_s": am["duration_s"], "n_tracks": am["n_tracks"],
                "n_faithful_tracks": am["n_faithful_tracks"], "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
                "is_native_s0": am["is_native_s0"], "is_tight_pan": am["is_tight_pan"],
                "is_crisp_attack": am["is_crisp_attack"], "is_crisp_release": am["is_crisp_release"],
                "n_gt": len(gt_raw), "n_pred": len(ev), "density": round(len(ev) / max(len(gt_raw), 1), 3),
                "m50_raw": round(float(m50_r["f1"]), 4),
                "m50_snd": round(float(m50_s["f1"]), 4),
                "m50_snd_p": round(float(m50_s["prec"]), 4), "m50_snd_r": round(float(m50_s["rec"]), 4),
                "m50_snd_dbl": round(float(m50_d["f1"]), 4),
                "m50_oct_sec": m50_o["f1"],
                "r50_faithful_trk": r50_f,
                "m100_snd": round(float(m100_s["f1"]), 4),
                "off50_snd": round(float(off50_s["f1"]), 4),
                "fr100_snd": round(float(fr_s.get("frame_f1", 0.0)), 4),
                "track_f1_raw": det_r["track_f1"],
                "track_f1_snd": det_s["track_f1"],
                "id_switches_snd": det_s["id_switches"],
                "ari_snd": det_s["ari"],
                "k_gt": det_s["k_gt"], "k_hat": det_s["k_hat"], "exact_k": det_s["exact_k"],
                "cap_own_ora_snd": round(float(m50_s["f1"]) / max(o_snd_f1, 1e-6), 4) if o_snd_f1 > 0 else 0.0,
            })
        tb_slices = {
            "all_12": _agg_slice(tb_rows),
            "native_s0": _agg_slice([r for r in tb_rows if r["is_native_s0"]]),
            "varispeed_s_ne0": _agg_slice([r for r in tb_rows if not r["is_native_s0"]]),
            "native_excl_arch5": _agg_slice([r for r in tb_rows if r["is_native_s0"] and r["archetype"] != 5]),
            "varispeed_excl_arch5": _agg_slice([r for r in tb_rows if (not r["is_native_s0"]) and r["archetype"] != 5]),
            "faithful_mixes": _agg_slice([r for r in tb_rows if r["is_faithful_mix"]]),
            "crisp_atk": _agg_slice([r for r in tb_rows if r["is_crisp_attack"]]),
            "crisp_rel": _agg_slice([r for r in tb_rows if r["is_crisp_release"]]),
            "tight_pan": _agg_slice([r for r in tb_rows if r["is_tight_pan"]]),
            "2trk": _agg_slice([r for r in tb_rows if r["n_tracks"] == 2]),
            "3trk": _agg_slice([r for r in tb_rows if r["n_tracks"] == 3]),
            "4trk": _agg_slice([r for r in tb_rows if r["n_tracks"] == 4]),
        }
        arms_out[arm_id] = {
            "tier_a_macro_7": ta_macro_7, "tier_a_macro_6": ta_macro_6,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_rest_fp": int(sum(r["rest_fp"] for r in ta_rows)),
            "tier_a_rest_tot": int(sum(r["rest_tot"] for r in ta_rows)),
            "r0_scale_inv": r0_inv,
            "tier_a_m6_rows": [r for r in ta_rows if r["tier"] == "M6"],
            "tier_a_key_ctrls": [r for r in ta_rows if r["excerpt_id"] in ("M1_08_ctrl", "M2_04_ctrl_hold_under_release", "M3_02_center_pan_2trk", "M3_05_linked_stack_2trk", "R0_06_trap_clack_and_tremolo") or "M1_08" in r["excerpt_id"] or "M3_02" in r["excerpt_id"] or "M3_05" in r["excerpt_id"]],
            "tier_b_slices": tb_slices,
            "tier_b_per_item": tb_rows,
        }

    # Paired W/T/L contrasts
    paired: Dict[str, Any] = {}
    aids = sorted(tb_meta[k]["arrangement_id"] for k in tb_meta)
    paired["ora_c1_vs_c0_snd"] = _paired_wtl(
        [ora_tb_rows_by_name["C1_v2"][a]["snd"]["f1"] for a in aids],
        [ora_tb_rows_by_name["C0_B1"][a]["snd"]["f1"] for a in aids],
    )
    if "b2_c1v2_d15" in arms_out and "b2_c0_d15" in arms_out:
        m_c1 = {r["arrangement_id"]: r for r in arms_out["b2_c1v2_d15"]["tier_b_per_item"]}
        m_c0 = {r["arrangement_id"]: r for r in arms_out["b2_c0_d15"]["tier_b_per_item"]}
        paired["cl_c1_vs_c0_m50_snd"] = _paired_wtl([m_c1[a]["m50_snd"] for a in aids], [m_c0[a]["m50_snd"] for a in aids])
        paired["cl_c1_vs_c0_tf1_snd"] = _paired_wtl([m_c1[a]["track_f1_snd"] for a in aids], [m_c0[a]["track_f1_snd"] for a in aids])
    if "b2_c1v2_d15" in arms_out and "b1" in arms_out:
        m_c1 = {r["arrangement_id"]: r for r in arms_out["b2_c1v2_d15"]["tier_b_per_item"]}
        m_b1 = {r["arrangement_id"]: r for r in arms_out["b1"]["tier_b_per_item"]}
        paired["cl_b2c1_vs_b1_m50_snd"] = _paired_wtl([m_c1[a]["m50_snd"] for a in aids], [m_b1[a]["m50_snd"] for a in aids])
        paired["cl_b2c1_vs_b1_tf1_snd"] = _paired_wtl([m_c1[a]["track_f1_snd"] for a in aids], [m_b1[a]["track_f1_snd"] for a in aids])

    payload = {
        "schema": "g03_dev_baseline_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": wall_total,
        "manifest_a_sha": sha256_file(ma_p),
        "manifest_b_sha": sha256_file(mb_p),
        "oracle_scores_npz_sha": sha256_file(npz_p),
        "f1_max_inv_delta": f1_max_inv,
        "non_faithful_dev_tracks_audit": p12_audit,
        "dev_sounding_class_counts": mb.get("sounding_class_counts"),
        "ora_scale_inv": ora_scale,
        "reversal_rule": reversal,
        "paired_wtl": paired,
        "oracles": ora_out,
        "arms": arms_out,
    }
    nf = _check_nonfinite(payload)
    assert nf == 0, f"Found {nf} non-finite values in results!"
    out_p = args.out_dir / "g03_dev_baseline_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_sha = sha256_file(out_p)
    print(f"\n[SAVED] {out_p.name} ({out_p.stat().st_size} B, sha={out_sha})")
    print(f"[REVERSAL] C0_snd={c0_snd:.4f} C1_snd={c1_snd:.4f} max={max_snd:.4f} vs 0.70 -> {reversal['direction']}")
    print(f"[F1_INV] max_delta={f1_max_inv} | [ORA_SCALE] {ora_scale}")
    print("\n=== S3a ORACLE (Tier B-G03 dev) ===")
    for sl in ("all_12", "native_s0", "varispeed_s_ne0", "native_excl_arch5", "varispeed_excl_arch5", "faithful_mixes", "tight_pan", "2trk", "3trk", "4trk"):
        s0 = ora_out["C0_B1"]["tier_b_slices"][sl]
        s1 = ora_out["C1_v2"]["tier_b_slices"][sl]
        if s0["n"] == 0: continue
        print(f"  {sl:20s} (n={s0['n']:2d}) | C0: raw={s0['raw_f1']:.4f} snd={s0['snd_f1']:.4f} dbl={s0['snd_dbl_f1']:.4f} oct={s0['oct_f1']:.4f} fRec={s0['faithful_trk_rec']} | C1: raw={s1['raw_f1']:.4f} snd={s1['snd_f1']:.4f} dbl={s1['snd_dbl_f1']:.4f} oct={s1['oct_f1']:.4f} fRec={s1['faithful_trk_rec']}")
    print("\n=== CLOSED-LOOP ARMS (Tier B-G03 dev all_12 & Tier A) ===")
    for aid_arm, ad in arms_out.items():
        s = ad["tier_b_slices"]["all_12"]
        sn = ad["tier_b_slices"]["native_s0"]
        sv = ad["tier_b_slices"]["varispeed_s_ne0"]
        sfm = ad["tier_b_slices"]["faithful_mixes"]
        print(f"  {aid_arm:12s} | M50 raw={s['m50_raw']:.4f} snd={s['m50_snd']:.4f} (nat={sn['m50_snd']:.4f} vs={sv['m50_snd']:.4f}) dbl={s['m50_snd_dbl']:.4f} oct={s['m50_oct_sec']:.4f} faithMix(n={sfm['n']})={sfm.get('m50_snd')} fRec={s['r50_faithful_trk']} | Off={s['off50_snd']:.4f} Fr={s['fr100_snd']:.4f} TF1s={s['track_f1_snd']:.4f} sw={s['id_switches_snd']:3d} k={s['exact_k']} | TA7={ad['tier_a_macro_7']:.4f} M6={ad['tier_a_by_tier'].get('M6',{}).get('m50')} rest={ad['tier_a_rest_fp']}/{ad['tier_a_rest_tot']} R0eq={ad['r0_scale_inv'].get('identical')}")
    print("\n=== M6 CONTROLS (M6_07 / M6_08) ===")
    for oname in ("C0_B1", "C1_v2"):
        for cid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
            r = ora_out[oname]["tier_a_m6"][cid]
            print(f"  ORA {oname:5s} {cid[:5]}: f1={r['raw']['f1']:.4f} fp={r['raw']['fp']} oct_halluc_frames={r.get('oct_halluc_frames')}")
    for aid_arm, ad in arms_out.items():
        for r in ad["tier_a_m6_rows"]:
            if r["is_control"]:
                print(f"  CL  {aid_arm:12s} {r['excerpt_id'][:5]}: m50={r['m50']:.4f} n={r['n_pred']}/{r['n_gt']} {r['extra']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
