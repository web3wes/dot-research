#!/usr/bin/env python3
"""One-Time Audited Read-Only Event & Mixture-Only Feature Cache Builder (`G02-S2`, `S2-1`).

GOVERNANCE & ENTRY 044 (`#303` #7) BINDING GUARDRAILS:
1. Run ONCE by `@custodian` strictly on `dev` (`50` items: `G02 Tier A [36]`, `G02 Tier B [6]`,
   `G01 A6b [4]`, `G01 Tier B [4]`). Skips `eval_oracle_s3a` for speed.
2. Installs `sys.addaudithook` blocking `custodian_private`, `external_eval`, `build_external_eval`,
   `general_separator_bank`, `pairing.json`, `composition.json`, and `waves.npz` (`0` `blind_v2` queries,
   `0` real audio enrolled!).
3. Wraps BOTH `b1_mod.assign_tracks_s3b` AND `s1b_mod.assign_tracks_s3b` (`S1b L119` rebinds `_B1`!)
   inside `try/finally`, deep-copying `_pol6` & `_aspec` before calling the untouched original function,
   asserting `captured is not None and len(captured) == len(ev)` (empty-list safe), and verifying
   exact `PRE == POST` SHA-256 on frozen `B1` (`8a042700...`) and archived `S1b` (`c659c0b3...`).
4. Computes ONE identical mixture-only degree-`0` `extract_bloch6_temporal_front_end` pass per item and
   runs `extract_event_features` identically across all 3 arms (`B1`, `S1b`, `GT-oracle`) without ever
   reading isolated stems or passing GT track labels into feature extraction!
5. Uses `cal441_g02 = calibrate_s3_zero_shot(bank441)` on `G02 Tier B` (matching `eval_g02_dev.py`) and
   `cal441_g01 = {**cal48, **build_parametric_88key_basis_s3(bank441)}` on `G01 Tier B` (matching
   `eval_g01_shield.py`), with `FS_REF = 8388608.0` on all `44.1 kHz` `Tier B` mixes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
STUDY_DIR = BRANCH_ROOT / "studies" / "G02_S2_track_clustering"
B1_PATH = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
S1B_PATH = BRANCH_ROOT / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py"
CLUSTERER_PATH = STUDY_DIR / "g02_s2_clusterer.py"
EVAL_G02_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "eval_g02_dev.py"
G01_ADAPTER_PATH = BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py"

G02_TIER_A_DIR = BRANCH_ROOT / "benchmarks" / "G02" / "tier_a_dev"
G02_TIER_B_DIR = BRANCH_ROOT / "benchmarks" / "G02" / "tier_b_dev"
G01_TIER_A_DIR = BRANCH_ROOT / "benchmarks" / "G01" / "dev"
G01_TIER_B_DIR = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"

G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)

B1_EXPECTED_SHA = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"
S1B_EXPECTED_SHA = "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"
FS_REF = 8388608.0

FORBIDDEN = (
    "custodian_private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


def install_guard() -> None:
    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for b in FORBIDDEN:
                    if b in s:
                        raise PermissionError(f"[G02-S2 CACHE GUARD] Blocked {ev} on forbidden path: {s}")
    sys.addaudithook(_hook)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path):
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _pack_raw_arrays(snaps: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(snaps)
    pol6 = np.zeros((n, 6), dtype=np.float64)
    aspec = np.zeros((n, 8), dtype=np.float64)
    alen = np.zeros((n,), dtype=np.int32)
    for i, s in enumerate(snaps):
        p = np.asarray(s["pol6"], dtype=np.float64).ravel()
        mp = min(len(p), 6)
        pol6[i, :mp] = p[:mp]
        a = np.asarray(s["aspec"], dtype=np.float64).ravel()
        ma = min(len(a), 8)
        aspec[i, :ma] = a[:ma]
        alen[i] = ma
    return pol6, aspec, alen


def _run_with_capture(
    b1_mod: Any,
    s1b_mod: Any,
    track_fn: Any,
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Wrap BOTH `b1_mod.assign_tracks_s3b` & `s1b_mod.assign_tracks_s3b` inside `try/finally`, deep-copying `_pol6/_aspec`."""
    orig_b1 = b1_mod.assign_tracks_s3b
    orig_s1b = s1b_mod.assign_tracks_s3b
    captured: Optional[List[Dict[str, Any]]] = None

    def _make_wrap(orig_fn):
        def _wrap(evs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            nonlocal captured
            snap: List[Dict[str, Any]] = []
            for e in evs:
                snap.append({
                    "pitch_midi": int(e["pitch_midi"]),
                    "onset_s": float(e["onset_s"]),
                    "offset_s": float(e["offset_s"]),
                    "pol6": np.asarray(e.get("_pol6", np.ones(6) / 6.0), dtype=np.float64).copy(),
                    "aspec": np.asarray(e.get("_aspec", np.ones(7) / 7.0), dtype=np.float64).copy(),
                })
            captured = snap
            return orig_fn(evs)
        return _wrap

    b1_mod.assign_tracks_s3b = _make_wrap(orig_b1)
    s1b_mod.assign_tracks_s3b = _make_wrap(orig_s1b)
    try:
        ev, grid100 = track_fn(wav, bank, cal, return_frame_grid_100ms=True)
    finally:
        b1_mod.assign_tracks_s3b = orig_b1
        s1b_mod.assign_tracks_s3b = orig_s1b

    assert captured is not None, "Hook `assign_tracks_s3b` was NOT invoked!"
    assert len(captured) == len(ev), f"Captured len {len(captured)} != returned len {len(ev)}"
    # Exact same stable sort key as `assign_tracks_s3b` (`B1 L1664`)
    cap_sorted = sorted(captured, key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"])))
    for i, (ce, oe) in enumerate(zip(cap_sorted, ev)):
        assert ce["pitch_midi"] == int(oe["pitch_midi"]), f"Align pitch mismatch @{i}: {ce} vs {oe}"
        assert abs(round(ce["onset_s"], 4) - round(float(oe["onset_s"]), 4)) <= 1e-6, f"Align onset mismatch @{i}: {ce} vs {oe}"
        assert abs(round(ce["offset_s"], 4) - round(float(oe["offset_s"]), 4)) <= 1e-6, f"Align offset mismatch @{i}: {ce} vs {oe}"
    pol6, aspec, alen = _pack_raw_arrays(cap_sorted)
    return ev, grid100, pol6, aspec, alen


def _build_item_list(helpers: Any) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    # 1. G02 Tier A dev (36)
    ma = json.loads((G02_TIER_A_DIR / "manifest.json").read_text(encoding="utf-8"))
    for rec in ma["records"]:
        gt = [
            {
                "pitch_midi": int(n["pitch_midi"]),
                "onset_s": float(n["onset_s"]),
                "offset_s": float(n["offset_s"]),
                "track_id": str(n.get("track_id", 0)),
            }
            for n in rec["notes"]
        ]
        items.append({
            "item_id": f"g02_a::{rec['excerpt_id']}",
            "short_id": rec["excerpt_id"],
            "suite": "G02_TIER_A",
            "tier": str(rec["tier"]),
            "sr": 48000,
            "kind": "npy",
            "path": str(G02_TIER_A_DIR / rec["audio_relpath"]),
            "scale": 1.0,
            "is_control": bool(rec.get("is_control", False)),
            "is_gating": bool(rec.get("is_gating", True)),
            "gt_notes": gt,
        })

    # 2. G02 Tier B dev (6)
    mb = json.loads((G02_TIER_B_DIR / "manifest.json").read_text(encoding="utf-8"))
    for hdr in mb["arrangements"]:
        slug = hdr["slug"]
        ameta = json.loads((G02_TIER_B_DIR / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        gt = [
            {
                "pitch_midi": int(n["pitch_midi"]),
                "onset_s": float(n["onset_s"]),
                "offset_s": float(n["offset_s"]),
                "track_id": str(n.get("track_id", 0)),
            }
            for n in ameta["notes"]
        ]
        items.append({
            "item_id": f"g02_b::{slug}",
            "short_id": slug,
            "suite": "G02_TIER_B",
            "tier": "G02_B",
            "sr": 44100,
            "kind": "wav",
            "path": str(G02_TIER_B_DIR / ameta["audio_relpath"]),
            "scale": FS_REF,
            "is_control": False,
            "is_gating": True,
            "gt_notes": gt,
        })

    # 3. G01 A6b dev (4)
    m1 = json.loads((G01_TIER_A_DIR / "manifest.json").read_text(encoding="utf-8"))
    for rec in m1["records"]:
        if rec["tier"] != "A6b":
            continue
        gt = [
            {
                "pitch_midi": int(n["pitch_midi"]),
                "onset_s": float(n["onset_s"]),
                "offset_s": float(n["offset_s"]),
                "track_id": str(n.get("track_id", "track_1")),
            }
            for n in rec["notes"]
        ]
        items.append({
            "item_id": f"g01_a6b::{rec['excerpt_id']}",
            "short_id": rec["excerpt_id"],
            "suite": "G01_A6B",
            "tier": "A6b",
            "sr": 48000,
            "kind": "npy",
            "path": str(G01_TIER_A_DIR / rec["audio_path"]),
            "scale": 1.0,
            "is_control": bool(rec.get("is_control", False)),
            "is_gating": True,
            "gt_notes": gt,
        })

    # 4. G01 Tier B dev (4)
    for slug in G01_TIER_B_SLUGS:
        gdir = G01_TIER_B_DIR / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        gt: List[Dict[str, Any]] = []
        for tname, tinfo in pg["tracks"].items():
            for nt in helpers.parse_midi_notes(gdir / tinfo["midi"], str(tname)):
                gt.append({
                    "pitch_midi": int(nt["pitch_midi"]),
                    "onset_s": float(nt["onset_s"]),
                    "offset_s": float(nt["offset_s"]),
                    "track_id": str(tname),
                })
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        items.append({
            "item_id": f"g01_b::{slug}",
            "short_id": slug,
            "suite": "G01_TIER_B",
            "tier": "G01_B",
            "sr": 44100,
            "kind": "wav",
            "path": str(gdir / "mix.wav"),
            "scale": FS_REF,
            "is_control": False,
            "is_gating": True,
            "gt_notes": gt,
        })

    return items


def main() -> int:
    install_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=STUDY_DIR / "dev_cache")
    ap.add_argument("--limit", type=int, default=0, help="Optional smoke-test item limit (0 = all 50)")
    args = ap.parse_args()

    t_all = time.perf_counter()
    b1_pre = sha256_file(B1_PATH)
    s1b_pre = sha256_file(S1B_PATH)
    clu_sha = sha256_file(CLUSTERER_PATH)
    assert b1_pre == B1_EXPECTED_SHA, f"B1 SHA mismatch: {b1_pre}"
    assert s1b_pre == S1B_EXPECTED_SHA, f"S1b SHA mismatch: {s1b_pre}"

    # Load `s1b` (which also registers frozen `g01_s3_frozen_b1` and rebinds `assign_tracks_s3b`!)
    s1b_mod = load_mod("g02_s1b_cache", S1B_PATH)
    b1_mod = sys.modules["g01_s3_frozen_b1"]
    assert b1_mod is s1b_mod._B1
    clu = load_mod("g02_s2_clusterer_cache", CLUSTERER_PATH)
    eval_g02 = load_mod("eval_g02_helpers", EVAL_G02_PATH)
    helpers = load_mod("g01_adapter_cache", G01_ADAPTER_PATH)

    print(f"[cache] Loaded B1={b1_pre[:12]} S1b={s1b_pre[:12]} clu={clu_sha[:12]}", flush=True)
    bank48 = b1_mod.MultiResParsevalBankS3(48000)
    cal48 = b1_mod.calibrate_s3_zero_shot(bank48)
    bank441 = b1_mod.MultiResParsevalBankS3(44100)
    cal441_g02 = b1_mod.calibrate_s3_zero_shot(bank441)
    cal441_g01 = {**cal48, **b1_mod.build_parametric_88key_basis_s3(bank441)}
    centers = np.asarray(s1b_mod.S3_CENTERS, dtype=np.float64)
    print(f"[cache] Calibrated 48k + 44.1k (0 real audio enrolled) in {time.perf_counter() - t_all:.1f}s", flush=True)

    items = _build_item_list(helpers)
    if args.limit > 0:
        items = items[: args.limit]
    assert args.limit > 0 or len(items) == 50, f"Expected 50 items, got {len(items)}"

    npz_dict: Dict[str, np.ndarray] = {}
    meta_rows: List[Dict[str, Any]] = []

    for idx, it in enumerate(items, start=1):
        t0 = time.perf_counter()
        iid = it["item_id"]
        sr = int(it["sr"])
        if it["kind"] == "npy":
            wav = np.load(it["path"], allow_pickle=False).astype(np.float64, copy=False)
        else:
            w_in, sr_in = sf.read(it["path"], dtype="float64", always_2d=True)
            assert sr_in == sr, f"sr mismatch {sr_in} != {sr} on {iid}"
            wav = w_in * float(it["scale"])
        dur_s = float(len(wav)) / float(sr)
        bank = bank48 if sr == 48000 else bank441
        cal = cal48 if sr == 48000 else (cal441_g02 if it["suite"] == "G02_TIER_B" else cal441_g01)

        # ONE identical mixture-only degree-0 front-end pass shared across all 3 arms!
        fe = s1b_mod.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)

        # Arm 1: Frozen B1
        ev_b1, g100_b1, p6_b1, as_b1, al_b1 = _run_with_capture(b1_mod, s1b_mod, b1_mod.track_notes_s3b, wav, bank, cal)
        # Arm 2: Archived S1b
        ev_s1b, g100_s1b, p6_s1b, as_s1b, al_s1b = _run_with_capture(b1_mod, s1b_mod, s1b_mod.track_notes_g02s1, wav, bank, cal)
        # Arm 3: GT-oracle events (stripped of track_id before passing into feature extractor!)
        gt_notes = it["gt_notes"]
        gt_blind = [{"pitch_midi": n["pitch_midi"], "onset_s": n["onset_s"], "offset_s": n["offset_s"]} for n in gt_notes]

        arms_meta: Dict[str, Any] = {}
        for arm_name, ev_list, g100, p6, asp, aln in (
            ("b1", ev_b1, g100_b1, p6_b1, as_b1, al_b1),
            ("s1b", ev_s1b, g100_s1b, p6_s1b, as_s1b, al_s1b),
            ("gt", gt_blind, None, None, None, None),
        ):
            ev_in = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in ev_list]
            feats = clu.extract_event_features(None, sr, ev_in, bank, cal, centers, fe=fe, also_admission=True)
            key_pfx = f"i{idx:02d}_{arm_name}"
            npz_dict[f"{key_pfx}_raw"] = feats["raw"]
            npz_dict[f"{key_pfx}_mask"] = feats["mask"]
            npz_dict[f"{key_pfx}_conf"] = feats["conf"]
            npz_dict[f"{key_pfx}_aux"] = feats["aux_spatial"]
            npz_dict[f"{key_pfx}_raw_adm"] = feats["raw_adm"]
            npz_dict[f"{key_pfx}_mask_adm"] = feats["mask_adm"]
            if p6 is not None:
                npz_dict[f"{key_pfx}_pol6"] = p6
                npz_dict[f"{key_pfx}_aspec"] = asp
                npz_dict[f"{key_pfx}_alen"] = aln

            # Baseline metrics on untouched events
            if arm_name != "gt":
                m50 = eval_g02.match_mirex_events(gt_notes, ev_list, 0.050, False)["f1"]
                m100 = eval_g02.match_mirex_events(gt_notes, ev_list, 0.100, False)["f1"]
                off50 = eval_g02.match_mirex_events(gt_notes, ev_list, 0.050, True)["f1"]
                fr100 = round(float(b1_mod._score_frame_grid_100ms(g100, gt_notes, hop_s=0.10).get("frame_f1", 0.0)), 4) if g100 is not None else 0.0
                tf1, sw = b1_mod._score_track_f1(gt_notes, ev_list, tol_s=0.060)
                base_scores = {"m50": m50, "m100": m100, "off50": off50, "fr100": fr100, "s3b_tf1": round(float(tf1), 4), "s3b_sw": int(sw)}
                ev_saved = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "s3b_track_id": str(e.get("track_id", "track_1")),
                    }
                    for e in ev_list
                ]
            else:
                base_scores = {}
                ev_saved = [
                    {
                        "pitch_midi": int(n["pitch_midi"]),
                        "onset_s": float(n["onset_s"]),
                        "offset_s": float(n["offset_s"]),
                        "gt_track_id": str(n["track_id"]),
                    }
                    for n in gt_notes
                ]
            arms_meta[arm_name] = {
                "npz_prefix": key_pfx,
                "n_events": len(ev_saved),
                "base_scores": base_scores,
                "events": ev_saved,
            }

        k_gt = len({str(n["track_id"]) for n in gt_notes})
        ws = round(time.perf_counter() - t0, 2)
        meta_rows.append({
            "index": idx,
            "item_id": iid,
            "short_id": it["short_id"],
            "suite": it["suite"],
            "tier": it["tier"],
            "sr": sr,
            "dur_s": round(dur_s, 6),
            "is_control": it["is_control"],
            "is_gating": it["is_gating"],
            "n_gt": len(gt_notes),
            "k_gt": k_gt,
            "gt_notes": gt_notes,
            "arms": arms_meta,
            "wall_s": ws,
        })
        print(
            f"[{idx:02d}/{len(items):02d}] {iid:48s} dur={dur_s:5.1f}s K={k_gt} "
            f"B1={len(ev_b1):3d}/{len(gt_notes):3d} (tf1={arms_meta['b1']['base_scores']['s3b_tf1']:.3f}) "
            f"S1b={len(ev_s1b):3d}/{len(gt_notes):3d} (tf1={arms_meta['s1b']['base_scores']['s3b_tf1']:.3f}) "
            f"w={ws:5.1f}s",
            flush=True,
        )

    b1_post = sha256_file(B1_PATH)
    s1b_post = sha256_file(S1B_PATH)
    assert b1_pre == b1_post == B1_EXPECTED_SHA, "B1 SHA mutated during cache build!"
    assert s1b_pre == s1b_post == S1B_EXPECTED_SHA, "S1b SHA mutated during cache build!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / "g02_s2_event_cache.npz"
    json_path = args.out_dir / "g02_s2_event_cache.json"
    np.savez_compressed(npz_path, **npz_dict)
    npz_sha = sha256_file(npz_path)

    payload = {
        "schema": "g02_s2_event_cache_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_items": len(meta_rows),
        "blind_v2_queries_touched": 0,
        "enrollment_files_touched": 0,
        "b1_sha256_pre": b1_pre,
        "b1_sha256_post": b1_post,
        "s1b_sha256_pre": s1b_pre,
        "s1b_sha256_post": s1b_post,
        "clusterer_sha256": clu_sha,
        "npz_file": npz_path.name,
        "npz_sha256": npz_sha,
        "npz_bytes": npz_path.stat().st_size,
        "feature_names_d13": list(clu.FEATURE_NAMES_D13),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "free_disk_gb": round(shutil.disk_usage(args.out_dir).free / 1e9, 3),
        "items": meta_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    json_sha = sha256_file(json_path)
    print(
        f"\n[cache] DONE items={len(meta_rows)} wall={payload['wall_s']}s "
        f"npz={npz_path.stat().st_size/1e6:.2f}MB ({npz_sha[:12]}) "
        f"json={json_path.stat().st_size/1e6:.2f}MB ({json_sha[:12]}) "
        f"B1/S1b PRE==POST VERIFIED!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
