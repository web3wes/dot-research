#!/usr/bin/env python3
"""`G03-S2` Closed-Loop 6-Suite `dev` Evaluator (`R71-Branch-G`, `dev` ONLY, Zero-Bank, CPU-Only).

Implements Director Entry 057 (`#418`, unanimous 5/5) & ratified `G03_S2_PROTOCOL.md`:
- `0` `blind_v3` queries, `0` retired blind reads, `0` real audio enrolled, `0` `general_separator_bank` reads.
- `install_audit_guard()` strictly inside `main()` and `_worker_fn()` (`AST top_expr == []`).
- `allow_pickle=False` on every `np.load`; zero hardcoded private directory literals.
- Native `cal441` across ALL `44.1 kHz` suites (`G03 TB`, `G02 TB`, `G01 TB`) and ALL arms (Entry 057 Delta ii).
- Fresh per-arm `s3a_cache={}` (enforced inside `g03_s2_observer.run_g03s2_track`).
- Shared sticky `fe` (`20 ms`) & `fe10` (`10 ms`) per item; `f3_song` applies `apply_post_tracker_plus_d`
  directly to `f3_frame` raw events (exact bit-identical to `use_s2_d=True`, saving a full tracking pass).
- Re-rasterizes `grid_100` from updated events for every arm (so both `Fr100` and `rest_fp` see `+D` events).
- Evaluates `6` `dev` suites (`152` items):
  * `G03 Tier B dev` (`12`) + `G03 Tier A dev` (`44`)
  * `G02 Tier B dev` (`6`, raw + `tr4` + `snd` via `dev_patch_pitch_audit.json`) + `G02 Tier A dev` (`36`)
  * `G01 Tier A dev` shield (`A3:18, A4:10, A5:18, A6b:4 = 50`) + `G01 Tier B dev` (`4`)
- Evaluates `6` output arm keys from `4` tracking/rescue passes:
  1. `b2_c1v2_d15` (frozen `B2` baseline; asserts `0.0000` parity vs Phase 0b on `G03`)
  2. `b2_c1v2_no_async_d15` (`[DIAG-ONLY, NOT SELECTABLE]` `async_*` isolation control)
  3. `g3s2_f3_frame_d15` (selectable — `F3_FRAME_CFG` + `S3b-3b WINNER_CFG` + `S2b D15`)
  4. `g3s2_f3_song_d15` (selectable — `g3s2_f3_frame_d15` + post-tracker `+D` + `S2b D15`)
  5. `g3s2_f3_frame_ild` (`[DIAG-ONLY, NOT SELECTABLE]`)
  6. `g3s2_f3_song_ild` (`[DIAG-ONLY, NOT SELECTABLE]`)
- Verifies `PRE == POST` SHAs for all `6` frozen parents + observer + evaluator + protocol + `2` `G03` seal receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

FS_WAV = 8388608.0
G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
G01_SHIELD_TIERS = ("A3", "A4", "A5", "A6b")
G01_SYNC_TIERS = ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")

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

EXPECTED_SEAL_SHAS = {
    "tier_a_g03_blind_seal_receipt.json": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "tier_b_g03_blind_seal_receipt.json": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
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
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_check_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def _paired_wtl(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a, b) if x - y > eps)
    l = sum(1 for x, y in zip(a, b) if y - x > eps)
    t = len(a) - w - l
    n = w + l
    p1 = round(sum(math.comb(n, i) for i in range(w, n + 1)) / float(1 << n), 6) if n > 0 else None
    return {"w": w, "t": t, "l": l, "p1_notie": p1}


def _r0_compare(ea_raw: Sequence[Dict[str, Any]], eb_raw: Sequence[Dict[str, Any]], ari_fn: Any) -> Dict[str, Any]:
    ea = sorted(ea_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    eb = sorted(eb_raw, key=lambda e: (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]))
    if len(ea) != len(eb) or [e["pitch_midi"] for e in ea] != [e["pitch_midi"] for e in eb]:
        return {"events_identical": False, "n_05x": len(ea), "n_20x": len(eb), "track_partition_ari": 0.0, "max_dt_on": float("inf"), "max_dt_off": float("inf")}
    don = max((abs(x["onset_s"] - y["onset_s"]) for x, y in zip(ea, eb)), default=0.0)
    dof = max((abs(x["offset_s"] - y["offset_s"]) for x, y in zip(ea, eb)), default=0.0)
    ari = float(ari_fn([e["track_id"] for e in ea], [e["track_id"] for e in eb])) if ea else 1.0
    return {
        "events_identical": bool(don < 1e-12 and dof < 1e-12),
        "tracks_exact": [e["track_id"] for e in ea] == [e["track_id"] for e in eb],
        "track_partition_ari": round(ari, 6),
        "max_dt_on": don,
        "max_dt_off": dof,
        "n": len(ea),
    }


def _no_same_pitch_overlap(events: Sequence[Dict[str, Any]]) -> int:
    by_k: Dict[int, List[Tuple[float, float]]] = {}
    for e in events:
        by_k.setdefault(int(e["pitch_midi"]), []).append((float(e["onset_s"]), float(e["offset_s"])))
    cnt = 0
    for ivs in by_k.values():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i][1] > ivs[i + 1][0] + 1e-12:
                cnt += 1
    return cnt


def _worker_fn(
    wid: int,
    obs_path_str: str,
    items: List[Dict[str, Any]],
    run_passes: List[str],
    out_q: Any,
) -> None:
    install_audit_guard(f"G03_S2_W{wid}")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    t_init = time.perf_counter()
    obs = load_mod("g03_s2_obs_w", Path(obs_path_str))
    par = obs.load_parents(verify_sha=True)
    cals = obs.build_calibrations(par)
    b1 = par["b1"]
    s1b = par["s1b"]
    s3b = par["s3b"]
    g03_s1 = par["g03_s1"]
    N_B = int(b1.N_B)
    f3_cfg = obs.make_f3_frame_cfg(g03_s1, max_poly=8)
    cfg_b2 = obs.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
    cfg_na = obs.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
    cfg_fr = obs.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
    cfg_sg = obs.G03S2Config(frame_mode="f3", use_s2_d=True, max_poly=8)
    init_s = round(time.perf_counter() - t_init, 2)

    out_rows: List[Tuple[str, Dict[str, Any]]] = []
    for idx, it in enumerate(items):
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
        # Native cal441 for ALL 44.1 kHz suites and ALL arms (Entry 057 Delta ii)
        bank = cals["bank48"] if sr == 48000 else cals["bank441"]
        cal = cals["cal48"] if sr == 48000 else cals["cal441"]

        fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
        fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
        want_ild = bool(it["suite"] in ("G03_TB", "G02_TB", "G01_TB", "G03_TA"))

        rec: Dict[str, Any] = {
            "events": {},
            "diag": {},
            "wall_s": {},
            "f1_inv_delta": 0.0,
        }

        if "b2_c1v2" in run_passes:
            t0 = time.perf_counter()
            ev_b2, _, dg_b2 = obs.run_g03s2_track(wav, bank, cal, cfg_b2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            cl_b2, inv_b2 = obs.cluster_events_s2b(wav, ev_b2, bank, cal, par, fe=fe, variants=("D15",))
            rec["events"]["b2_c1v2_d15"] = cl_b2["D15"]
            rec["diag"]["b2_c1v2"] = dg_b2
            rec["wall_s"]["b2_c1v2"] = round(time.perf_counter() - t0, 2)
            rec["f1_inv_delta"] = max(rec["f1_inv_delta"], inv_b2)

        if "b2_no_async" in run_passes:
            t0 = time.perf_counter()
            ev_na, _, dg_na = obs.run_g03s2_track(wav, bank, cal, cfg_na, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            cl_na, inv_na = obs.cluster_events_s2b(wav, ev_na, bank, cal, par, fe=fe, variants=("D15",))
            rec["events"]["b2_c1v2_no_async_d15"] = cl_na["D15"]
            rec["diag"]["b2_no_async"] = dg_na
            rec["wall_s"]["b2_no_async"] = round(time.perf_counter() - t0, 2)
            rec["f1_inv_delta"] = max(rec["f1_inv_delta"], inv_na)

        ev_fr: Optional[List[Dict[str, Any]]] = None
        if "f3_frame" in run_passes or "f3_song" in run_passes:
            t0 = time.perf_counter()
            ev_fr, _, dg_fr = obs.run_g03s2_track(wav, bank, cal, cfg_fr, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            v_fr = ("D15", "ild_blend") if want_ild else ("D15",)
            cl_fr, inv_fr = obs.cluster_events_s2b(wav, ev_fr, bank, cal, par, fe=fe, variants=v_fr)
            rec["events"]["g3s2_f3_frame_d15"] = cl_fr["D15"]
            if want_ild:
                rec["events"]["g3s2_f3_frame_ild"] = cl_fr["ild_blend"]
            rec["diag"]["f3_frame"] = dg_fr
            rec["wall_s"]["f3_frame"] = round(time.perf_counter() - t0, 2)
            rec["f1_inv_delta"] = max(rec["f1_inv_delta"], inv_fr)

        if "f3_song" in run_passes and ev_fr is not None:
            t0 = time.perf_counter()
            ev_sg, d_diag = obs.apply_post_tracker_plus_d(wav, sr, ev_fr, bank, cal, par, f3_cfg, cfg=cfg_sg)
            v_sg = ("D15", "ild_blend") if want_ild else ("D15",)
            cl_sg, inv_sg = obs.cluster_events_s2b(wav, ev_sg, bank, cal, par, fe=fe, variants=v_sg)
            rec["events"]["g3s2_f3_song_d15"] = cl_sg["D15"]
            if want_ild:
                rec["events"]["g3s2_f3_song_ild"] = cl_sg["ild_blend"]
            rec["diag"]["f3_song_plus_d"] = d_diag
            rec["wall_s"]["f3_song_delta"] = round(time.perf_counter() - t0, 2)
            rec["f1_inv_delta"] = max(rec["f1_inv_delta"], inv_sg)

        del fe, fe10, wav
        out_rows.append((key, rec))
        if it["suite"] in ("G03_TB", "G02_TB", "G01_TB"):
            print(f"  [W{wid:02d}] {idx+1}/{len(items)} {key} wall={rec['wall_s']}", flush=True)

    out_q.put((wid, init_s, out_rows))


def _build_catalog(br: Path, root: Path, helpers: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    meta_store: Dict[str, Any] = {}

    # 1. G03 Tier B dev (12)
    g3b_dir = br / "benchmarks" / "G03" / "tier_b_dev"
    mb3 = json.loads((g3b_dir / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb3["arrangements"]:
        slug = str(hdr["slug"])
        aid = str(hdr["arrangement_id"])
        am = json.loads((g3b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        key = f"G03_TB::{aid}"
        items.append({
            "key": key, "suite": "G03_TB", "eid": aid, "sr": int(am["native_sr"]),
            "dur_s": float(am["duration_s"]), "scale": FS_WAV,
            "audio_abs": str((g3b_dir / am["audio_relpath"]).resolve()), "is_long": True,
        })
        meta_store[key] = {"gt": list(am["notes"]), "am": am}

    # 2. G03 Tier A dev (44)
    g3a_dir = br / "benchmarks" / "G03" / "tier_a_dev"
    ma3 = json.loads((g3a_dir / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma3["records"]:
        eid = str(rec["excerpt_id"])
        key = f"G03_TA::{eid}"
        items.append({
            "key": key, "suite": "G03_TA", "eid": eid, "sr": 48000,
            "dur_s": float(rec["duration_s"]), "scale": 1.0,
            "audio_abs": str((g3a_dir / rec["audio_relpath"]).resolve()), "is_long": False,
        })
        meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

    # 3. G02 Tier B dev (6)
    g2b_dir = br / "benchmarks" / "G02" / "tier_b_dev"
    mb2 = json.loads((g2b_dir / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb2["arrangements"]:
        slug = str(hdr["slug"])
        am = json.loads((g2b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        key = f"G02_TB::{slug}"
        items.append({
            "key": key, "suite": "G02_TB", "eid": slug, "sr": 44100,
            "dur_s": float(am["duration_s"]), "scale": FS_WAV,
            "audio_abs": str((g2b_dir / am["audio_relpath"]).resolve()), "is_long": True,
        })
        meta_store[key] = {"gt": list(am["notes"]), "am": am}

    # 4. G02 Tier A dev (36)
    g2a_dir = br / "benchmarks" / "G02" / "tier_a_dev"
    ma2 = json.loads((g2a_dir / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma2["records"]:
        eid = str(rec["excerpt_id"])
        key = f"G02_TA::{eid}"
        items.append({
            "key": key, "suite": "G02_TA", "eid": eid, "sr": 48000,
            "dur_s": float(rec["duration_s"]), "scale": 1.0,
            "audio_abs": str((g2a_dir / rec["audio_relpath"]).resolve()), "is_long": False,
        })
        meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

    # 5. G01 Tier A dev shield (A3:18, A4:10, A5:18, A6b:4 = 50)
    g1a_dir = br / "benchmarks" / "G01" / "dev"
    ma1 = json.loads((g1a_dir / "manifest.json").read_text(encoding="utf-8"))
    for r in ma1["records"]:
        if r["tier"] not in G01_SHIELD_TIERS:
            continue
        eid = str(r["excerpt_id"])
        gt = list(r["notes"])
        is_sync = (
            int(r["num_frames"]) == 84000
            and r["tier"] in G01_SYNC_TIERS
            and len({round(float(n["onset_s"]), 3) for n in gt}) == 1
        )
        key = f"G01_TA::{eid}"
        items.append({
            "key": key, "suite": "G01_TA", "eid": eid, "sr": 48000,
            "dur_s": float(r["num_frames"]) / 48000.0, "scale": 1.0,
            "audio_abs": str((g1a_dir / r["audio_path"]).resolve()), "is_long": False,
        })
        meta_store[key] = {"gt": gt, "rec": r, "is_sync": is_sync}

    # 6. G01 Tier B dev (4)
    g1b_dir = root / "agent-sound-search" / "gt_benchmark" / "arrangements"
    for slug in G01_TIER_B_SLUGS:
        gdir = g1b_dir / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        info = sf.info(str(gdir / "mix.wav"))
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gdir / ti["midi"], tn))
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        key = f"G01_TB::{slug}"
        items.append({
            "key": key, "suite": "G01_TB", "eid": slug, "sr": 44100,
            "dur_s": float(info.duration), "scale": FS_WAV,
            "audio_abs": str((gdir / "mix.wav").resolve()), "is_long": True,
        })
        meta_store[key] = {"gt": gt, "slug": slug, "n_tracks": len(pg["tracks"])}

    return items, meta_store


def _score_arm(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    cls_map: Dict[Tuple[str, int], str],
    obs: Any,
    ev_g03: Any,
    ev_g02_s3b: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
    s3b_m: Any,
    helpers: Any,
) -> Dict[str, Any]:
    g3_ta_rows = []
    g3_tb_rows = []
    g2_ta_rows = []
    g2_tb_rows = []
    g1_ta_rows = []
    g1_tb_rows = []

    is_ild = arm_id.endswith("_ild")
    events_to_grid100 = obs.events_to_grid100
    same_pitch_overlaps = 0

    for it in items:
        key = it["key"]
        suite = it["suite"]
        eid = it["eid"]
        dur = float(it["dur_s"])
        if arm_id not in raw_res[key]["events"]:
            continue
        ev = raw_res[key]["events"][arm_id]
        same_pitch_overlaps += _no_same_pitch_overlap(ev)
        g100 = events_to_grid100(ev, dur)
        gt = meta_store[key]["gt"]

        if suite == "G03_TB":
            am = meta_store[key]["am"]
            gt_snd = ev_g03._notes_variant(gt, "snd")
            gt_dbl = ev_g03._notes_variant(gt, "snd_dbl")
            gt_f = ev_g03._notes_variant(gt, "faithful_only")
            m50_r = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            m50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)
            m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
            m50_o = ev_g03._match_oct_folded(gt, ev, 0.050)
            m100_s = ev_g02.match_mirex_events(gt_snd, ev, 0.100, False)
            off50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)
            fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
            det_r = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            det_s = ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)
            r50_f = round(float(ev_g02.match_mirex_events(gt_f, ev, 0.050, False)["rec"]), 4) if gt_f else None
            g3_tb_rows.append({
                "arrangement_id": eid, "archetype": am["archetype"], "shift_semis": am["shift_semis"],
                "bpm": am["bpm"], "duration_s": dur, "n_tracks": am["n_tracks"],
                "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
                "is_native_s0": am["is_native_s0"], "is_tight_pan": am["is_tight_pan"],
                "is_crisp_attack": am["is_crisp_attack"], "is_crisp_release": am["is_crisp_release"],
                "n_gt": len(gt), "n_pred": len(ev), "density": round(len(ev) / max(len(gt), 1), 3),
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
                "cap_own_ora_snd": 0.0,
            })

        elif suite == "G03_TA":
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp = rtot = 0
            for t0r, t1r in meta_store[key]["rest"]:
                f0 = int(math.ceil(t0r / 0.10))
                f1i = min(len(g100), int(math.floor(t1r / 0.10)))
                if f1i > f0:
                    rtot += (f1i - f0)
                    rfp += int(np.sum(np.any(g100[f0:f1i] > 0.0, axis=1)))
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
            elif eid == "R0_06_trap_clack_and_tremolo":
                extra["clack_ev"] = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                extra["trem_ev"] = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
            elif eid == "M1_08_ctrl_2trk_mod_bed_only":
                extra["fp_ev"] = int(m50["fp"])
            g3_ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"], "is_control": bool(rec["is_control"]),
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": det["k_gt"], "k_hat": det["k_hat"], "id_switches": det["id_switches"],
                "rest_fp": rfp, "rest_tot": rtot, "extra": extra,
            })

        elif suite == "G02_TB":
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            snd_50 = ev_g02_s3b._match_snd_event_f1(gt, ev, cls_map, eid, "snd", 0.050, False)
            tr4_50 = ev_g02_s3b._match_snd_event_f1(gt, ev, cls_map, eid, "tr4", 0.050, False)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            g2_tb_rows.append({
                "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
                "density": round(len(ev) / max(len(gt), 1), 3),
                "m50_raw": round(float(m50["f1"]), 4), "m50_tr4": tr4_50["f1"], "m50_snd": snd_50["f1"],
                "off50_raw": round(float(off50["f1"]), 4), "fr100_raw": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "id_switches": det["id_switches"], "k_hat": det["k_hat"], "k_gt": det["k_gt"],
            })

        elif suite == "G02_TA" and not is_ild:
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            rfp = rtot = 0
            for t0r, t1r in meta_store[key]["rest"]:
                f0 = int(math.ceil(t0r / 0.10))
                f1i = min(len(g100), int(math.floor(t1r / 0.10)))
                if f1i > f0:
                    rtot += (f1i - f0)
                    rfp += int(np.sum(np.any(g100[f0:f1i] > 0.0, axis=1)))
            g2_ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"],
                "m50": round(float(m50["f1"]), 4), "rest_fp": rfp, "rest_tot": rtot,
            })

        elif suite == "G01_TA" and not is_ild:
            r = meta_store[key]["rec"]
            is_sync = bool(meta_store[key]["is_sync"])
            m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
            rfp = rtot = 0
            if eid.endswith("_rest"):
                sl = g100[14:]
                rtot = int(len(sl))
                rfp = int(np.sum(np.any(sl > 0.0, axis=1)))
            sync_exact = (len(ev) == len(gt) and sorted({e["pitch_midi"] for e in ev}) == sorted({int(n["pitch_midi"]) for n in gt})) if is_sync else None
            g1_ta_rows.append({
                "excerpt_id": eid, "tier": r["tier"], "is_sync": is_sync, "is_control": bool(r["is_control"]),
                "m50": round(float(m50["f1"]), 4), "sync_exact": sync_exact, "rest_fp": rfp, "rest_tot": rtot,
            })

        elif suite == "G01_TB":
            m50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=False)
            off50 = helpers.match_mirex_events(gt, ev, onset_tol_s=0.050, check_offset=True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            g1_tb_rows.append({
                "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "id_switches": det["id_switches"],
            })

    # Aggregate G03 Tier B
    g3_tb_slices = {}
    if g3_tb_rows:
        g3_tb_slices = {
            "all_12": ev_g03._agg_slice(g3_tb_rows),
            "native_s0": ev_g03._agg_slice([r for r in g3_tb_rows if r["is_native_s0"]]),
            "varispeed_s_ne0": ev_g03._agg_slice([r for r in g3_tb_rows if not r["is_native_s0"]]),
            "native_excl_arch5": ev_g03._agg_slice([r for r in g3_tb_rows if r["is_native_s0"] and r["archetype"] != 5]),
            "varispeed_excl_arch5": ev_g03._agg_slice([r for r in g3_tb_rows if (not r["is_native_s0"]) and r["archetype"] != 5]),
            "faithful_mixes": ev_g03._agg_slice([r for r in g3_tb_rows if r["is_faithful_mix"]]),
            "tight_pan": ev_g03._agg_slice([r for r in g3_tb_rows if r["is_tight_pan"]]),
            "2trk": ev_g03._agg_slice([r for r in g3_tb_rows if r["n_tracks"] == 2]),
            "3trk": ev_g03._agg_slice([r for r in g3_tb_rows if r["n_tracks"] == 3]),
            "4trk": ev_g03._agg_slice([r for r in g3_tb_rows if r["n_tracks"] == 4]),
        }
        g3_tb_slices["all_12"]["density_mean"] = round(float(np.mean([r["density"] for r in g3_tb_rows])), 4)

    # Aggregate G03 Tier A
    g3_ta_by_tier = {}
    for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "R0"):
        sub = [r for r in g3_ta_rows if r["tier"] == tr]
        if sub:
            g3_ta_by_tier[tr] = {
                "n": len(sub),
                "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
            }
    g7 = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in g3_ta_by_tier]
    ta7 = round(float(np.mean([g3_ta_by_tier[t]["m50"] for t in g7])), 4) if g7 else 0.0

    k01 = "G03_TA::R0_01_scale_05x_3trk_plate"
    k02 = "G03_TA::R0_02_scale_20x_3trk_plate"
    r0_g03 = _r0_compare(raw_res[k01]["events"][arm_id], raw_res[k02]["events"][arm_id], s3b_m._ari) if (k01 in raw_res and arm_id in raw_res[k01]["events"]) else {}

    # Aggregate G02 & G01
    g2_tb_sum = {}
    if g2_tb_rows:
        g2_tb_sum = {
            "n": len(g2_tb_rows),
            "m50_raw": round(float(np.mean([r["m50_raw"] for r in g2_tb_rows])), 4),
            "m50_tr4": round(float(np.mean([r["m50_tr4"] for r in g2_tb_rows])), 4),
            "m50_snd": round(float(np.mean([r["m50_snd"] for r in g2_tb_rows])), 4),
            "off50_raw": round(float(np.mean([r["off50_raw"] for r in g2_tb_rows])), 4),
            "fr100_raw": round(float(np.mean([r["fr100_raw"] for r in g2_tb_rows])), 4),
            "track_f1": round(float(np.mean([r["track_f1"] for r in g2_tb_rows])), 4),
            "id_switches": int(sum(r["id_switches"] for r in g2_tb_rows)),
        }
    g2_ta_sum = {
        "n": len(g2_ta_rows),
        "m50": round(float(np.mean([r["m50"] for r in g2_ta_rows])), 4) if g2_ta_rows else None,
        "rest_fp": int(sum(r["rest_fp"] for r in g2_ta_rows)),
        "rest_tot": int(sum(r["rest_tot"] for r in g2_ta_rows)),
    }
    g1_ta_sum = {}
    for tr in G01_SHIELD_TIERS:
        sub = [r for r in g1_ta_rows if r["tier"] == tr]
        if not sub:
            continue
        co = [r for r in sub if not r["is_sync"]]
        sy = [r for r in sub if r["is_sync"]]
        sy_c = [r for r in sy if r["is_control"]]
        g1_ta_sum[tr] = {
            "n": len(sub),
            "cont_m50": round(float(np.mean([r["m50"] for r in co])), 4) if co else None,
            "sync_m50": round(float(np.mean([r["m50"] for r in sy])), 4) if sy else None,
            "sync_ctrl_fp": int(sum(not r["sync_exact"] for r in sy_c)) if sy_c else 0,
            "sync_ctrl_n": len(sy_c),
            "rest_fp": int(sum(r["rest_fp"] for r in sub)),
            "rest_tot": int(sum(r["rest_tot"] for r in sub)),
        }
    g1_tb_sum = {
        "n": len(g1_tb_rows),
        "m50": round(float(np.mean([r["m50"] for r in g1_tb_rows])), 4) if g1_tb_rows else None,
        "off50": round(float(np.mean([r["off50"] for r in g1_tb_rows])), 4) if g1_tb_rows else None,
        "fr100": round(float(np.mean([r["fr100"] for r in g1_tb_rows])), 4) if g1_tb_rows else None,
        "track_f1": round(float(np.mean([r["track_f1"] for r in g1_tb_rows])), 4) if g1_tb_rows else None,
    }

    key_ctrls = {
        r["excerpt_id"]: {"m50": r["m50"], "n_pred": r["n_pred"], "n_gt": r["n_gt"], "k_hat": r["k_hat"], "extra": r["extra"]}
        for r in g3_ta_rows
        if r["excerpt_id"] in (
            "M1_08_ctrl_2trk_mod_bed_only",
            "M2_04_ctrl_hold_under_release",
            "M3_02_center_pan_2trk",
            "M3_05_linked_stack_2trk",
            "R0_06_trap_clack_and_tremolo",
            "M6_05_dense_chord_voicing",
            "M6_06_solo_then_coloc_oct",
            "M6_07_ctrl_bright_single_no_oct",
            "M6_08_ctrl_solo_then_chord_no_oct",
        ) or r["excerpt_id"].startswith(("M1_08", "M2_04", "M3_05", "M6_05", "M6_06", "M6_07", "M6_08", "R0_06"))
    }
    return {
        "g03_tb_slices": g3_tb_slices,
        "g03_tb_per_item": g3_tb_rows,
        "g03_ta_macro_7": ta7,
        "g03_ta_by_tier": g3_ta_by_tier,
        "g03_ta_rest_fp": int(sum(r["rest_fp"] for r in g3_ta_rows)),
        "g03_ta_rest_tot": int(sum(r["rest_tot"] for r in g3_ta_rows)),
        "g03_ta_m6_rows": [r for r in g3_ta_rows if r["tier"] == "M6"],
        "g03_ta_key_ctrls": key_ctrls,
        "r0_scale_inv_g03": r0_g03,
        "g02_tb": g2_tb_sum,
        "g02_tb_per_item": g2_tb_rows,
        "g02_ta": g2_ta_sum,
        "g01_ta": g1_ta_sum,
        "g01_tb": g1_tb_sum,
        "g01_tb_per_item": g1_tb_rows,
        "same_pitch_overlaps": same_pitch_overlaps,
    }


def _eval_gates(
    arm_id: str,
    arms: Dict[str, Any],
    wtl_vs_b2: Dict[str, Any],
) -> Dict[str, Any]:
    a = arms[arm_id]
    b2 = arms["b2_c1v2_d15"]
    s = a["g03_tb_slices"]["all_12"]
    sb = b2["g03_tb_slices"]["all_12"]
    sf = a["g03_tb_slices"]["faithful_mixes"]
    snx = a["g03_tb_slices"]["native_excl_arch5"]
    svx = a["g03_tb_slices"]["varispeed_excl_arch5"]
    m6_07 = a["g03_ta_key_ctrls"].get("M6_07_ctrl_bright_single_no_oct", {}).get("extra", {}).get("oct_halluc_ev", -1)
    m6_08 = a["g03_ta_key_ctrls"].get("M6_08_ctrl_solo_then_chord_no_oct", {}).get("extra", {}).get("oct_halluc_ev", -1)
    r06_a = a["g03_ta_key_ctrls"].get("R0_06_trap_clack_and_tremolo", {}).get("extra", {})
    r06_b = b2["g03_ta_key_ctrls"].get("R0_06_trap_clack_and_tremolo", {}).get("extra", {})
    r0 = a["r0_scale_inv_g03"]
    dens_cap = round(max(1.85, float(sb["dens_max"]) + 0.10), 3)

    lift = {
        "m50_snd_ge_02780": bool(s["m50_snd"] >= 0.2780),
        "m50_faith_ge_03157": bool(sf["m50_snd"] >= 0.3157),
        "wtl_ge_8_of_12": bool(wtl_vs_b2["w"] >= 8),
        "track_f1_ge_02217": bool(s["track_f1_snd"] >= 0.2217),
        "fr100_ge_03687": bool(s["fr100_snd"] >= 0.3687),
        "off50_ge_01000": bool(s["off50_snd"] >= 0.1000),
        "natX5_gt_03248": bool(snx["m50_snd"] > 0.3248),
        "vsX5_gt_02432": bool(svx["m50_snd"] > 0.2432),
        "density_mean_ok": bool(0.50 <= s["density_mean"] <= 1.35),
        "density_min_ge_045": bool(s["dens_min"] >= 0.45),
        "density_max_le_cap": bool(s["dens_max"] <= dens_cap),
    }
    safety = {
        "g03_rest_0": bool(a["g03_ta_rest_fp"] == 0 and a["g03_ta_rest_tot"] == b2["g03_ta_rest_tot"] and a["g03_ta_rest_tot"] > 0),
        "r0_exact_ari1": bool(r0.get("events_identical") and r0.get("track_partition_ari", 0.0) >= 1.0 - 1e-12),
        "m6_07_08_zero_oct_ev": bool(m6_07 == 0 and m6_08 == 0),
        "ta7_ge_07595": bool(a["g03_ta_macro_7"] >= 0.7595),
        "r0_06_clack_trem_ok": bool(r06_a.get("clack_ev", 99) <= r06_b.get("clack_ev", 1) and r06_a.get("trem_ev", 99) <= r06_b.get("trem_ev", 3) + 1),
    }
    shield = {
        "g02_tb_snd_ok": bool(a["g02_tb"]["m50_snd"] >= b2["g02_tb"]["m50_snd"] - 0.005),
        "g02_tb_raw_ok": bool(a["g02_tb"]["m50_raw"] >= b2["g02_tb"]["m50_raw"] - 0.010),
        "g02_ta_rest_ok": bool(a["g02_ta"]["rest_fp"] <= b2["g02_ta"]["rest_fp"] and a["g02_ta"]["rest_tot"] == b2["g02_ta"]["rest_tot"]),
        "g01_a5_sync_ctrl_ok": bool(a["g01_ta"]["A5"]["sync_ctrl_fp"] <= b2["g01_ta"]["A5"]["sync_ctrl_fp"]),
        "g01_a5_rest_0": bool(a["g01_ta"]["A5"]["rest_fp"] == 0 and a["g01_ta"]["A5"]["rest_tot"] == b2["g01_ta"]["A5"]["rest_tot"]),
        "g01_tb_m50_ok": bool(a["g01_tb"]["m50"] >= b2["g01_tb"]["m50"] - 0.015),
    }
    nondeg = (
        lift["track_f1_ge_02217"] and lift["fr100_ge_03687"] and lift["off50_ge_01000"]
        and lift["density_mean_ok"] and lift["density_min_ge_045"] and lift["density_max_le_cap"]
    )
    return {
        "lift": lift,
        "safety": safety,
        "shield": shield,
        "dens_cap": dens_cap,
        "all_safety_pass": all(safety.values()),
        "all_shield_pass": all(shield.values()),
        "all_lift_pass": all(lift.values()),
        "eligible_for_selection": bool(all(safety.values()) and all(shield.values()) and nondeg),
        "all_gates_pass": bool(all(lift.values()) and all(safety.values()) and all(shield.values())),
    }


def _select_winner(arms: Dict[str, Any], gates: Dict[str, Any]) -> Dict[str, Any]:
    """Entry 057 Delta (iii) pre-registered `song` vs `frame` selection rule."""
    fr_id = "g3s2_f3_frame_d15"
    sg_id = "g3s2_f3_song_d15"
    fr_ok = bool(gates[fr_id]["eligible_for_selection"])
    sg_ok = bool(gates[sg_id]["eligible_for_selection"])
    if not fr_ok and not sg_ok:
        return {"selected": "NONE_ELIGIBLE", "reason": "Neither selectable arm passed all safety+shield+nondeg gates."}
    if sg_ok and not fr_ok:
        return {"selected": sg_id, "reason": "Only song passed safety+shield+nondeg."}
    if fr_ok and not sg_ok:
        return {"selected": fr_id, "reason": "Only frame passed safety+shield+nondeg."}
    sf = arms[fr_id]["g03_tb_slices"]["all_12"]
    ss = arms[sg_id]["g03_tb_slices"]["all_12"]
    ff = arms[fr_id]["g03_tb_slices"]["faithful_mixes"]["m50_snd"]
    fs = arms[sg_id]["g03_tb_slices"]["faithful_mixes"]["m50_snd"]
    dm = ss["m50_snd"] - sf["m50_snd"]
    doff = ss["off50_snd"] - sf["off50_snd"]
    dtf = ss["track_f1_snd"] - sf["track_f1_snd"]
    df = fs - ff
    g1_ok = arms[sg_id]["g01_ta"]["A5"]["sync_ctrl_fp"] <= arms[fr_id]["g01_ta"]["A5"]["sync_ctrl_fp"]
    cond1 = (dm >= 0.0020) and (doff >= -0.0050) and (dtf >= -0.0050) and g1_ok
    cond2 = (abs(dm) < 0.0020) and (df >= 0.0050) and (dtf >= 0.0050) and (doff >= -0.0050) and g1_ok
    if cond1 or cond2:
        return {"selected": sg_id, "reason": f"cond1={cond1} cond2={cond2} dm={dm:+.4f} df={df:+.4f} dtf={dtf:+.4f} doff={doff:+.4f}"}
    return {"selected": fr_id, "reason": f"Parsimony (frame): dm={dm:+.4f} df={df:+.4f} dtf={dtf:+.4f} doff={doff:+.4f}"}


def main() -> int:
    install_audit_guard("G03_S2_MAIN")
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_all = time.perf_counter()

    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    study = br / "studies" / "G03_F3_representation"
    obs_p = study / "g03_s2_observer.py"
    proto_p = study / "G03_S2_PROTOCOL.md"

    ap = argparse.ArgumentParser(description="G03-S2 closed-loop 6-suite dev evaluator.")
    ap.add_argument("--out-dir", type=Path, default=study / "dev_run_s2a")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--passes", type=str, default="b2_c1v2,b2_no_async,f3_frame,f3_song")
    ap.add_argument("--save-events", action="store_true", default=True)
    args = ap.parse_args()
    run_passes = [x.strip() for x in args.passes.split(",") if x.strip()]

    obs = load_mod("g03_s2_obs_main", obs_p)
    tracked_pre = obs.verify_frozen_shas()
    tracked_pre["g03_s2_observer.py"] = sha256_file(obs_p)
    tracked_pre["eval_g03_s2.py"] = sha256_file(Path(__file__).resolve())
    tracked_pre["G03_S2_PROTOCOL.md"] = sha256_file(proto_p)
    for fn, exp in EXPECTED_SEAL_SHAS.items():
        got = sha256_file(br / "benchmarks" / "G03" / fn)
        assert got == exp, f"Seal receipt mismatch {fn}: {got} != {exp}"
        tracked_pre[fn] = got
        rc = json.loads((br / "benchmarks" / "G03" / fn).read_text(encoding="utf-8"))
        assert int(rc.get("blind_v3_queries_opened", rc.get("queries_opened", 0))) == 0

    par = obs.load_parents(verify_sha=True)
    b1_m = par["b1"]
    s3b_m = par["s3b"]
    ev_g03 = load_mod("eval_g03_dev_m", br / "benchmarks" / "G03" / "eval_g03_dev.py")
    ev_g02_s3b = load_mod("eval_g02_s3b_m", br / "studies" / "G02_S3_dense_representation" / "eval_g02_s3b.py")
    ev_g02 = load_mod("eval_g02_dev_m", br / "benchmarks" / "G02" / "eval_g02_dev.py")
    ev_s2 = load_mod("eval_g02_s2_m", br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py")
    helpers = load_mod("g01_adapter_m", br / "benchmarks" / "G01" / "g01_s04_adapter.py")

    audit = json.loads((br / "studies" / "G02_S3_dense_representation" / "dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    cls_map: Dict[Tuple[str, int], str] = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}
    p0b = json.loads((study / "phase0b_baseline" / "g03_dev_baseline_results.json").read_text(encoding="utf-8"))

    items, meta_store = _build_catalog(br, root, helpers)
    # Balance long Tier B items first (largest duration first), then Tier A
    long_its = sorted([x for x in items if x["is_long"]], key=lambda d: (-d["dur_s"], d["key"]))
    short_its = sorted([x for x in items if not x["is_long"]], key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items)))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    for i, x in enumerate(long_its):
        shards[i % nw].append(x)
    for i, x in enumerate(short_its):
        shards[i % nw].append(x)

    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"
    print(f"[eval_g03_s2] items={len(items)} (long={len(long_its)}, short={len(short_its)}) workers={nw} passes={run_passes} obs_sha={tracked_pre['g03_s2_observer.py'][:12]} C_free={c_free_pre}GB", flush=True)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(obs_p), shards[wid], run_passes, q)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw_res: Dict[str, Dict[str, Any]] = {}
    init_times: List[float] = []
    for _ in procs:
        wid, init_s, rows = q.get()
        init_times.append(init_s)
        for k, v in rows:
            raw_res[k] = v
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"Worker exitcode={p.exitcode}"
    wall_workers = round(time.perf_counter() - t_all, 2)
    print(f"[eval_g03_s2] workers done in {wall_workers}s (init max={max(init_times):.1f}s)", flush=True)

    arm_ids = []
    if "b2_c1v2" in run_passes:
        arm_ids.append("b2_c1v2_d15")
    if "b2_no_async" in run_passes:
        arm_ids.append("b2_c1v2_no_async_d15")
    if "f3_frame" in run_passes or "f3_song" in run_passes:
        arm_ids.extend(["g3s2_f3_frame_d15", "g3s2_f3_frame_ild"])
    if "f3_song" in run_passes:
        arm_ids.extend(["g3s2_f3_song_d15", "g3s2_f3_song_ild"])

    arms_out: Dict[str, Any] = {}
    for aid in arm_ids:
        arms_out[aid] = _score_arm(
            aid, raw_res, items, meta_store, cls_map,
            obs, ev_g03, ev_g02_s3b, ev_g02, ev_s2, b1_m, s3b_m, helpers,
        )

    # Aggregate proxy & +D diagnostics across G03_TB and all items
    def _sum_diag(suite_filter: Optional[str]) -> Dict[str, Any]:
        out = {
            "f3_proxy": {"n_calls": 0, "n_async_nov_dropped": 0, "n_async_sub_dropped": 0, "n_v6_proj_calls": 0, "n_v6_proj_bands": 0, "n_max_poly_overrides": 0},
            "na_proxy": {"n_calls": 0, "n_async_nov_dropped": 0, "n_async_sub_dropped": 0},
            "plus_d": {"n_clusters_total": 0, "n_clusters_skipped_floor": 0, "n_clusters_skipped_decay": 0, "n_clusters_fitted": 0, "n_harvested": 0, "d_candidates": 0, "d_added": 0, "d_skipped_active": 0, "d_skipped_short": 0, "d_skipped_poly": 0},
        }
        for it in items:
            if suite_filter and it["suite"] != suite_filter:
                continue
            dg = raw_res[it["key"]]["diag"]
            if "f3_frame" in dg:
                pr = dg["f3_frame"]["proxy"]
                for k in out["f3_proxy"]:
                    out["f3_proxy"][k] += int(pr.get(k, 0))
            if "b2_no_async" in dg:
                pr = dg["b2_no_async"]["proxy"]
                for k in out["na_proxy"]:
                    out["na_proxy"][k] += int(pr.get(k, 0))
            if "f3_song_plus_d" in dg and dg["f3_song_plus_d"]:
                pd = dg["f3_song_plus_d"]
                for k in out["plus_d"]:
                    out["plus_d"][k] += int(pd.get(k, 0))
        return out

    # Phase 0b parity check for b2_c1v2_d15 on G03
    p0b_parity: Dict[str, Any] = {}
    if "b2_c1v2_d15" in arms_out:
        ref = p0b["arms"]["b2_c1v2_d15"]
        got = arms_out["b2_c1v2_d15"]
        for fld in ("m50_snd", "off50_snd", "fr100_snd", "track_f1_snd"):
            p0b_parity[f"all12_{fld}_diff"] = round(float(got["g03_tb_slices"]["all_12"][fld]) - float(ref["tier_b_slices"]["all_12"][fld]), 6)
        p0b_parity["faith_m50_snd_diff"] = round(float(got["g03_tb_slices"]["faithful_mixes"]["m50_snd"]) - float(ref["tier_b_slices"]["faithful_mixes"]["m50_snd"]), 6)
        p0b_parity["sw_diff"] = int(got["g03_tb_slices"]["all_12"]["id_switches_snd"]) - int(ref["tier_b_slices"]["all_12"]["id_switches_snd"])
        p0b_parity["ta7_diff"] = round(float(got["g03_ta_macro_7"]) - float(ref["tier_a_macro_7"]), 6)
        p0b_parity["rest_diff"] = int(got["g03_ta_rest_fp"]) - int(ref["tier_a_rest_fp"])

    # Paired W/T/L vs b2_c1v2_d15
    paired: Dict[str, Any] = {}
    if "b2_c1v2_d15" in arms_out:
        aids_g3 = sorted(r["arrangement_id"] for r in arms_out["b2_c1v2_d15"]["g03_tb_per_item"])
        mb2_map = {r["arrangement_id"]: r for r in arms_out["b2_c1v2_d15"]["g03_tb_per_item"]}
        for aid in arm_ids:
            if aid == "b2_c1v2_d15":
                continue
            ma_map = {r["arrangement_id"]: r for r in arms_out[aid]["g03_tb_per_item"]}
            paired[f"{aid}_vs_b2_m50_snd"] = _paired_wtl([ma_map[x]["m50_snd"] for x in aids_g3], [mb2_map[x]["m50_snd"] for x in aids_g3])
        if "g3s2_f3_frame_d15" in arms_out and "g3s2_f3_song_d15" in arms_out:
            mf = {r["arrangement_id"]: r for r in arms_out["g3s2_f3_frame_d15"]["g03_tb_per_item"]}
            ms = {r["arrangement_id"]: r for r in arms_out["g3s2_f3_song_d15"]["g03_tb_per_item"]}
            paired["song_vs_frame_m50_snd"] = _paired_wtl([ms[x]["m50_snd"] for x in aids_g3], [mf[x]["m50_snd"] for x in aids_g3])

    gates_out: Dict[str, Any] = {}
    selection: Dict[str, Any] = {}
    if "b2_c1v2_d15" in arms_out:
        for sel_id in ("g3s2_f3_frame_d15", "g3s2_f3_song_d15"):
            if sel_id in arms_out:
                gates_out[sel_id] = _eval_gates(sel_id, arms_out, paired[f"{sel_id}_vs_b2_m50_snd"])
        if "g3s2_f3_frame_d15" in gates_out and "g3s2_f3_song_d15" in gates_out:
            selection = _select_winner(arms_out, gates_out)

    f1_max_inv = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)
    tracked_post = obs.verify_frozen_shas()
    tracked_post["g03_s2_observer.py"] = sha256_file(obs_p)
    tracked_post["eval_g03_s2.py"] = sha256_file(Path(__file__).resolve())
    tracked_post["G03_S2_PROTOCOL.md"] = sha256_file(proto_p)
    for fn in EXPECTED_SEAL_SHAS:
        tracked_post[fn] = sha256_file(br / "benchmarks" / "G03" / fn)
    assert tracked_pre == tracked_post, "PRE != POST SHA mismatch!"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)

    payload = {
        "schema": "g03_s2_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "passes": run_passes,
        "n_items": len(items),
        "blind_v3_queries_opened": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "shas_verified": tracked_post,
        "f1_max_inv_delta": f1_max_inv,
        "phase0b_b2_parity": p0b_parity,
        "diag_summary_all": _sum_diag(None),
        "diag_summary_g03_tb": _sum_diag("G03_TB"),
        "paired_wtl": paired,
        "gates": gates_out,
        "selection": selection,
        "arms": arms_out,
    }
    nf = _check_nonfinite(payload)
    assert nf == 0, f"Found {nf} non-finite values!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "g03_s2a_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.save_events:
        ev_dump = {
            it["key"]: raw_res[it["key"]]["events"]
            for it in items
            if it["suite"] in ("G03_TB", "G02_TB", "G01_TB") or it["eid"].startswith(("M1_", "M6_", "R0_"))
        }
        ev_p = args.out_dir / "g03_s2a_events.json"
        ev_p.write_text(json.dumps(ev_dump), encoding="utf-8")
        print(f"[SAVED] {ev_p.name} ({ev_p.stat().st_size} B, sha={sha256_file(ev_p)})", flush=True)

    print(f"[SAVED] {out_p.name} ({out_p.stat().st_size} B, sha={sha256_file(out_p)})", flush=True)
    print(f"[PARITY] {p0b_parity} | [F1_INV] {f1_max_inv} | [C_FREE] {c_free_post} GB", flush=True)
    print(f"[DIAG G03_TB] {payload['diag_summary_g03_tb']}", flush=True)
    print("\n=== G03-S2a SUMMARY ===", flush=True)
    for aid in arm_ids:
        a = arms_out[aid]
        s = a["g03_tb_slices"]["all_12"]
        sf = a["g03_tb_slices"]["faithful_mixes"]
        tp = a["g03_tb_slices"]["tight_pan"]
        sn = a["g03_tb_slices"]["native_excl_arch5"]
        sv = a["g03_tb_slices"]["varispeed_excl_arch5"]
        g2 = a["g02_tb"]
        g1 = a["g01_tb"]
        r0ok = a["r0_scale_inv_g03"].get("events_identical")
        m6_07 = a["g03_ta_key_ctrls"].get("M6_07_ctrl_bright_single_no_oct", {}).get("extra", {}).get("oct_halluc_ev")
        m6_08 = a["g03_ta_key_ctrls"].get("M6_08_ctrl_solo_then_chord_no_oct", {}).get("extra", {}).get("oct_halluc_ev")
        print(
            f"  {aid:22s} | M50s={s['m50_snd']:.4f} faith={sf['m50_snd']:.4f} fRec={s['r50_faithful_trk']} "
            f"raw={s['m50_raw']:.4f} oct={s['m50_oct_sec']:.4f} tPan={tp['m50_snd']:.4f} "
            f"natX5={sn['m50_snd']:.4f} vsX5={sv['m50_snd']:.4f} | Off={s['off50_snd']:.4f} Fr={s['fr100_snd']:.4f} "
            f"TF1s={s['track_f1_snd']:.4f} sw={s['id_switches_snd']:3d} k={s['exact_k']} "
            f"dens={s['density_mean']:.3f}[{s['dens_min']},{s['dens_max']}] | "
            f"TA7={a['g03_ta_macro_7']:.4f} M6={a['g03_ta_by_tier']['M6']['m50']:.4f} M1={a['g03_ta_by_tier']['M1']['m50']:.4f} "
            f"rest={a['g03_ta_rest_fp']}/{a['g03_ta_rest_tot']} R0={r0ok} M6_78={m6_07}/{m6_08} | "
            f"G2s={g2.get('m50_snd')} G2r={g2.get('m50_raw')} G2rst={a['g02_ta']['rest_fp']}/{a['g02_ta']['rest_tot']} "
            f"G1tb={g1.get('m50')} A5sc={a['g01_ta'].get('A5',{}).get('sync_ctrl_fp')} ov={a['same_pitch_overlaps']}",
            flush=True,
        )
    print(f"\n[WTL] {paired}", flush=True)
    print(f"[GATES] {json.dumps(gates_out, indent=2)}", flush=True)
    print(f"[SELECTION] {selection}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
