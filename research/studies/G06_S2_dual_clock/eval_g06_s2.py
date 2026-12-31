#!/usr/bin/env python3
"""`G06-S2` Single-Shot Dual-Clock & Bounded `S1R-RC` Evaluator (`R71-Branch-G`, `dev` ONLY).

Implements certified byte-frozen `G06_S2_PROTOCOL.md v1.1` (SHA-256 `c0ffa485...`) and
Director Entry 092 (`DIRECTOR_LOG.md:L7608-L7762`, `D-E092-2`, `E92-G1..G8`):
- Strictly `dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero-bank, `1`-run budget
  (`0` `S2b`, `0` retries, `0` waivers), `0` `blind_v6` queries (`0 / False / 0`),
  `0` retired blind reads (`G01-G05`), `0` Principle 8 inferred-layer arms (`measured_only`).
- Standalone `21`-event `FS_AUDIT_EVENTS` + explicit CPython 3.11 `os.stat`/`os.lstat`
  wrapping, all-`args` inspection, `branch_prefix` anchoring in `main()`,
  `allow_public_receipts = False` in workers, `--out-dir` strictly inside
  `studies/G06_S2_dual_clock/`, `out_res.mkdir` strictly AFTER verifying `board.json`
  `cpu` slot is free.
- `78` hardcoded `64`-hex `EXPECTED_SHAS` (`53` from `eval_g06_dev.py` + `18` from
  `eval_g06_s1r.py` + `7` `G06-S2` frozen anchors), plus `2` pinned companion modules
  (`g06_s2_observer.py`, `g06_s2_rc_gates.py`), self (`eval_g06_s2.py`, `PRE == POST`),
  and all catalog manifests, partitioned into strictly pairwise-disjoint
  `n_shas_breakdown.{hardcoded_anchors|self_and_modules|manifests|seals}` summing to
  `n_shas_verified >= 75`.
- Two-phase execution on a single persistent worker pool (true wall-clock separation,
  zero double startup, zero raw `eid` or GT notes in worker job dicts):
  - Phase 1 (Track A, `209` temporal items + `4` digital-silence clips): `10` closed-loop
    arms (`S2-0`, `S2-REF-S2B`, `S2-T1..S2-T8`), sharing `fe`, `fe10`, and `proxy_cache`
    strictly within each dev item (fresh `s3a_cache = {}` per `(item, arm)`).
  - Phase 2 (Track B, `227` items + `24` digital-silence probes): `5` open-loop arms
    (`S2-OL0`, `S2-RC-REF`, `S2-RC1..S2-RC3`), single-pass untruncated `rfft` (`0` extra
    FFTs), plus non-promoted `rc_combo_counterfactuals`, `e91_g7_sub_a0_diag`, and
    `g01_sc_escape_trace`.
- Pinned schemas: `g06_s2_results_v1.0` and `g06_s2_predictions_v1.0` (`track_id: int` parsed
  from `assign_tracks_s3b` trailing integer; `track_b_frames`: `list[{frame_idx, pitches}]`;
  sanitized anonymous item keys across `G01_SC`, `G06_TA`, `G06_SW`, `G01..G06_TB`).
- `_check_json_hygiene` runs on BOTH output JSONs (zero legacy folder-label keys, zero
  transient post-clustering keys, zero leading-`_` keys, zero non-finite floats/strings,
  zero vendor/hardware substrings).
- `--selftest` (`ST-1..ST-8`, `8/8` PASS): zero real audio, zero `board.json`, zero
  `run_s2/` writes, zero recursive `__pycache__` across `4` watched trees.
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import posixpath
import queue
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats

RESULTS_SCHEMA = "g06_s2_results_v1.0"
PREDS_SCHEMA = "g06_s2_predictions_v1.0"
BOOT_SEED = 20260612
BOOT_B = 10000
MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88

# Exact pinned companion module hashes (`D-E092-2`)
OBSERVER_SHA = "eedd249e86584737c26f7055e1b06913ab78a4869eea9561fe4c55e2fb231b03"
RC_GATES_SHA = "d6cda1e00bdc5f81a40e9f30bea9d09287ddcced2aa46bc5c6f4a8c441dc4640"

# Exact cross-study parity anchors (Phase 0c & `G06-S1R`)
P0C_S2_0_ANCHOR: Dict[str, Any] = {
    "all_60_m50_snd": 0.2904,
    "prior_42_m50_snd": 0.3100,
    "g06_18_m50_snd": 0.2448,
    "g06_18_off50_snd": 0.0560,
    "g06_18_fr100_snd": 0.4036,
    "g06_18_total_tp50": 614,
    "g06_18_total_pred": 1999,
    "g06_18_total_gt": 2996,
    "ta10": 0.7931,
    "sweep_rest_fp": 1,
}
P0C_S2B_ANCHOR: Dict[str, Any] = {
    "all_60_m50_snd": 0.2961,
    "prior_42_m50_snd": 0.3165,
    "g06_18_m50_snd": 0.2484,
    "g06_18_off50_snd": 0.0964,
    "g06_18_fr100_snd": 0.4058,
    "g06_18_total_tp50": 614,
    "g06_18_total_pred": 1948,
    "g06_18_total_gt": 2996,
    "ta10": 0.8118,
    "sweep_rest_fp": 0,
}
S1R_OL0_ANCHOR: Dict[str, Any] = {
    "all_60_macro_f1_6dp": 0.458665,
    "g06_18_macro_f1_6dp": 0.450879,
    "all_60_tp": 17508,
    "all_60_fp": 14299,
    "all_60_fn": 28391,
    "g01_sc_fp_cnt_18": 1,
}
S1R_RC_ANCHOR: Dict[str, Any] = {
    "all_60_macro_f1_6dp": 0.495129,
    "g06_18_macro_f1_6dp": 0.479202,
    "all_60_tp": 22697,
    "all_60_fp": 22826,
    "all_60_fn": 23202,
    "g01_sc_fp_cnt_18": 7,
}

SWAP_AUDIT_KEYS: Tuple[str, ...] = (
    "G06_TA::M1_08_ctrl_2trk_mod_bed_only",
    "G06_TA::M6_07_ctrl_bright_single_no_oct",
    "G06_TA::M8_09_ctrl_2trk_simul_oct_double",
    "G06_TA::M9_01_ctrl_clean_4trk_wide",
)
TRACE_G01_SC_PREFIXES: Tuple[str, ...] = (
    "A1_02", "A1_05", "A21a_03", "A5_16", "A5_17", "A6a_11", "A6a_12",
)
OCT_CTRL_3: Tuple[str, ...] = (
    "M6_07_ctrl_bright_single_no_oct",
    "M6_08_ctrl_solo_then_chord_no_oct",
    "M7_08_ctrl_single_pluck_no_oct_async",
)
BLOOM_CTRL_3: Tuple[str, ...] = (
    "M8_06_ctrl_dry_fm_harm_bloom_no_oct",
    "M9_10_ctrl_wet_fm_bloom_no_oct",
    "M9_12_ctrl_m8_06_shift_p1",
)
SILENCE_CTRL_2_PREF: Tuple[str, ...] = ("R0_03", "R0_04")
R0_SCALE_05X_KEY = "G06_TA::R0_01_scale_05x_3trk_plate"
R0_SCALE_20X_KEY = "G06_TA::R0_02_scale_20x_3trk_plate"
M9_11_KEY = "G06_TA::M9_11_sub_a0_bass"

REG_BOUNDS_4: Tuple[Tuple[str, int, int], ...] = (
    ("sub_low", 21, 35),
    ("mid_36_71", 36, 71),
    ("mid_72_83", 72, 83),
    ("high_84_108", 84, 108),
)
COMBO_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("rc1_or_rc2", ("rc1", "rc2")),
    ("rc1_or_rc3", ("rc1", "rc3")),
    ("rc2_or_rc3", ("rc2", "rc3")),
    ("rc1_or_rc2_or_rc3", ("rc1", "rc2", "rc3")),
)
G06_18_SLICE_KEYS: Tuple[str, ...] = (
    "2trk", "3trk", "4trk",
    "env_C_S", "env_C_L", "env_Sl_L",
    "crisp_rel80_T", "crisp_rel80_F",
    "tight_pan", "wide_pan",
)

_PRIV_TOK = "custodian_" + "private"
_FORB_KEY_SL = "sl" + "ug"
_FORB_KEY_PD = "_post" + "_d15"
# Constructed via short splits so source contains zero contiguous vendor/instrument tokens
_FORB_SUBSTRS: Tuple[str, ...] = (
    "mk" + "80",
    "cl" + "av",
    "rho" + "des",
    "wur" + "li",
    "d" + "x7",
    "rol" + "and",
    "yam" + "aha",
    "ko" + "rg",
    "fen" + "der",
    "stein" + "way",
    "mo" + "og",
    "ham" + "mond",
    "hoh" + "ner",
    "artu" + "ria",
    "kurz" + "weil",
    "kon" + "takt",
    "spit" + "fire",
    "cp" + "70",
    "cp" + "80",
    "mks" + "20",
    _PRIV_TOK,
)

_OPEN_WRITE_FLAGS = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_CREAT", 0x100)
    | getattr(os, "O_TRUNC", 0x200)
    | getattr(os, "O_APPEND", 0x400)
)
NONFINITE_STRINGS: Set[str] = {
    "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
}

FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.walk", "os.fwalk", "pathlib.Path.glob", "pathlib.Path.rglob",
    "glob.glob", "glob.glob/2", "glob.iglob", "os.rename", "os.replace", "os.remove",
    "os.unlink", "os.link", "os.symlink", "shutil.copyfile", "shutil.rmtree",
)

_HARD_FORBIDDEN_ALWAYS: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "expansion_bank_v2",
    "external_eval",
    "ab-lab",
    "immutable_export",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
)

FORBIDDEN_DEV: Tuple[str, ...] = _HARD_FORBIDDEN_ALWAYS + (
    "build_external_eval",
    "g01/tier_a_blind", "g01/tier_b", "g01/blind_eval",
    "tier_a_blind", "tier_b_blind",
    "tier_a_blind_v2", "tier_b_blind_v2", "blind_eval_g02_v2",
    "tier_a_blind_v3", "tier_b_blind_v3", "blind_eval_g03_v3",
    "tier_a_blind_v4", "tier_b_blind_v4", "blind_eval_g04_v4",
    "tier_a_blind_v5", "tier_b_blind_v5", "blind_eval_g05_v5",
    "tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6",
    "blind_eval_s3b",
    "blind_v2", "blind_v3", "blind_v4", "blind_v5", "blind_v6",
    "pairing.json", "composition.json", "waves.npz",
    "render_handoff", "run_song_pipeline",
    "seal_receipt", "retirement_receipt", "recount_receipt",
    "private_seal", "seal_private", "pre_grade_seal", "exclude_hashes",
)

ALLOWED_PUBLIC_RECEIPT_SUFFIXES: Tuple[str, ...] = (
    "/benchmarks/g01/tier_a_blind_seal_receipt.json",
    "/benchmarks/g01/tier_b_seal_receipt.json",
    "/benchmarks/g02/tier_a_g02_blind_seal_receipt.json",
    "/benchmarks/g02/tier_b_g02_blind_seal_receipt.json",
    "/benchmarks/g03/tier_a_g03_blind_seal_receipt.json",
    "/benchmarks/g03/tier_b_g03_blind_seal_receipt.json",
    "/benchmarks/g04/tier_a_g04_blind_seal_receipt.json",
    "/benchmarks/g04/tier_b_g04_blind_seal_receipt.json",
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "/studies/g04_s3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    "/benchmarks/g05/tier_a_g05_blind_seal_receipt.json",
    "/benchmarks/g05/tier_b_g05_blind_seal_receipt.json",
    "/studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
    "/studies/g05_s3_clustering_rep/eval_g05_blind_v5.py",
    "/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",
    "/benchmarks/g06/tier_b_g06_blind_seal_receipt.json",
)

# `25` hardcoded `64`-hex anchors (`18` from `eval_g06_s1r.py` + `7` `G06-S2`; `+ 53` `ev6` = `78`)
EXTRA_EXPECTED_SHAS: Dict[str, str] = {
    "eval_g06_dev": "8be2fdb2fb88bc45963354f77210e043cf269f01fb79834f7c3df81e2fe2b353",
    "g06_expansion_summary_public": "74dd18ec67af4a8d8f1c71e62eb27424a83c9ba37b0f9d63ec9b62b611904c57",
    "g06_seal_a": "63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945",
    "g06_seal_b": "b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8",
    "g06_ta_dev_manifest": "d555a850dea516883d74e01efd54999cd626952d0c5fa23733eed959e9667e3c",
    "g06_ta_dev_physics": "34e5b1f331a6cad8301f1dd34c9950c46b5c7333fc05566e7a434050facb2006",
    "g06_sw_dev_manifest": "11c179f43d6432c93f122317b939e215fd2cc2996492765070717024652c8db5",
    "g06_tb_dev_manifest": "153fa6e665dff01d3e6f3c22a9be105880b9278c6ecd580bf7d016eaac1fb5cc",
    "g06_tb_dev_physics": "49033886c660efa964be75351cbaad550415f7815757eba2226e23371eef73eb",
    "G06_PHASE0B_REPORT": "c2512419ffe2235d98c5b6f64ddc908e89d2b824be7b1d9af8b0cdd1038969c4",
    "G06_S1_PROTOCOL": "2b63fdec4810b0f9d822bcd7437457cb50d97e854be34eb36ee00e84e75d7de7",
    "g01_dev_manifest": "c299b3ad2c79c936fb9eddad90acf7981e0e2ead4d4f2ee7c2040a9ce5bd9c20",
    "g06_s1_frontend": "bfdfce9811b12a746d7adb32fe574f3ffd4248710cd4f770ea7437f1cfb95069",
    "g06_s1_solvers": "0f56235293519b0675f22f2e880efd6619b742086a1ad3ca1ac1ec375c070a32",
    "eval_g06_s1": "b39e2dd778415d9181f5f417ce483ea488372e0441c8c09e10ec7eb443968d68",
    "G06_S1R_PROTOCOL": "9849320daf64e669b19aaf0002c9f3f7a9899d1033f8a177404e1598c7d0ce03",
    "g06_s1r_frontend": "31047957d3ec4c2e4e89c29f9f3cc8ad1147a717ccc5efe1fbc9b76456693ddb",
    "g06_s1r_solvers": "d2b8155c15a53ccdf0a8bc44a0cb64bf2ef1194ecb7f247ce986a261c2b8bd9d",
    "eval_g06_s1r": "5be0705e9da0688e2c1e13aa901e6b21506d8f2317e5fcfcb38084b1fa69cec5",
    "G06_S1R_REPORT": "5f44b49e849b615ef1b7362e31b20d040330360b9d0670a222784fb9cfd2f505",
    "g06_s1r_results": "f8cbb3b3c551645cad6030ae6139d5cca0f784092312ab454fc85598b023fa7f",
    "g06_s1r_predictions": "4f8caac96084ab677d65cbe97e1836ec08cf75375458d160b3399294f24c116c",
    "g06_dev_baseline_results": "8d283d99e4498f9c5f77bbcc29ea196e7ddb0dc26a61ac527060967157366cd3",
    "g06_dev_baseline_events": "5cbcf89ef9190a3a38f0d4372b8fdb4982b40c35cf6852e0b8d6278ec0c98695",
    "G06_S2_PROTOCOL": "c0ffa4859fd420f5075f47dc9152a66733326f2a285e7b3494a4d78f019cc5d9",
}

SEAL_SHA_KEYS: Set[str] = {
    "g01_seal_a", "g01_seal_b",
    "g02_seal_a", "g02_seal_b", "g02_ret",
    "g03_seal_a", "g03_seal_b", "g03_ret",
    "g04_seal_a", "g04_seal_b", "g04_ret",
    "g05_seal_a", "g05_seal_b", "g05_ret",
    "g06_seal_a", "g06_seal_b",
}
STATIC_MANIFEST_KEYS: Set[str] = {
    "g06_ta_dev_manifest", "g06_sw_dev_manifest", "g06_tb_dev_manifest", "g01_dev_manifest",
}
SELF_AND_MOD_KEYS: Set[str] = {"eval_g06_s2", "g06_s2_observer", "g06_s2_rc_gates"}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# =============================================================================
# 1. Standalone Audit Guard, Hashing, Key Sanitization & JSON Hygiene
# =============================================================================
def _is_open_ro(ev: str, args: Tuple[Any, ...]) -> bool:
    if ev in ("os.stat", "os.lstat"):
        return True
    if ev == "open":
        if len(args) >= 2 and isinstance(args[1], str):
            return not any(ch in args[1].lower() for ch in ("w", "a", "x", "+"))
        if len(args) >= 3 and isinstance(args[2], int) and not isinstance(args[2], bool):
            return (args[2] & _OPEN_WRITE_FLAGS) == 0
        return False
    if ev == "os.open":
        if len(args) >= 2 and isinstance(args[1], int) and not isinstance(args[1], bool):
            return (args[1] & _OPEN_WRITE_FLAGS) == 0
        return False
    return False


def _make_audit_hook(tag: str, allow_public_receipts: bool, state: Dict[str, Any], branch_prefix: str = "") -> Any:
    forb = FORBIDDEN_DEV
    hard = _HARD_FORBIDDEN_ALWAYS
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES
    br_pref = posixpath.normpath(branch_prefix.replace("\\", "/").lower()).rstrip("/") if branch_prefix else ""

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for idx, raw in enumerate(args):
            if raw is None or isinstance(raw, (int, float, bool)):
                continue
            if ev == "open" and idx == 1 and isinstance(raw, str) and len(raw) <= 5 and set(raw.lower()) <= set("rwxabt+u"):
                continue
            try:
                s = os.fsdecode(raw).replace("\\", "/").lower()
            except Exception:
                continue
            if not s:
                continue
            sn = posixpath.normpath(s)
            if any((ht in s or ht in sn) for ht in hard):
                state["blocked"] += 1
                if len(state["blocked_events"]) < 50:
                    state["blocked_events"].append(f"{tag}:{ev}:hard")
                raise PermissionError(f"[{tag}] Blocked {ev} on hard-forbidden path")
            has_dotdot = ".." in s.split("/")
            if allow_public_receipts and _is_open_ro(ev, args) and not has_dotdot:
                if br_pref:
                    if any(sn == br_pref + sf for sf in sufs):
                        continue
                elif any(sn.endswith(sf) for sf in sufs):
                    continue
            for bad in forb:
                if bad in s or bad in sn:
                    state["blocked"] += 1
                    if len(state["blocked_events"]) < 50:
                        state["blocked_events"].append(f"{tag}:{ev}:{bad}")
                    raise PermissionError(f"[{tag}] Blocked {ev} on forbidden token: {bad}")

    return _hook


def install_audit_guard(tag: str, allow_public_receipts: bool = False, branch_prefix: str = "") -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(tag, allow_public_receipts=allow_public_receipts, state=_AUDIT_STATE, branch_prefix=branch_prefix)
    sys.addaudithook(hook)
    orig_stat = os.stat
    orig_lstat = os.lstat

    def _wrap(orig_fn: Any, ev_name: str) -> Any:
        def _wrapped(path: Any, *a: Any, **kw: Any) -> Any:
            hook(ev_name, (path,))
            return orig_fn(path, *a, **kw)
        return _wrapped

    os.stat = _wrap(orig_stat, "os.stat")
    os.lstat = _wrap(orig_lstat, "os.lstat")
    _AUDIT_STATE["installed"] = True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    if exp_sha is not None:
        got = sha256_file(p)
        assert got == exp_sha, f"SHA mismatch on {p}: {got} != {exp_sha}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _check_seal_receipt(rc: Dict[str, Any], label: str) -> None:
    """Verify `G06` public seal receipt (`retries` default `-1`, both `file_sha256` & `file_hashes`)."""
    qo_raw = rc.get("blind_v6_queries_opened", rc.get("queries_opened", -1))
    assert type(qo_raw) is int and qo_raw == 0, f"{label}: queries_opened={qo_raw!r} != 0 (int)!"
    assert rc.get("permanently_retired") is False, f"{label}: permanently_retired != False!"
    ret_raw = rc.get("retries", -1)
    assert type(ret_raw) is int and ret_raw == 0, f"{label}: retries={ret_raw!r} != 0 (int)!"
    found_any = False
    for key in ("file_sha256", "file_hashes"):
        fh = rc.get(key)
        if fh is not None:
            found_any = True
            assert isinstance(fh, (dict, list)), f"{label}: {key} must be dict or list"
            assert len(fh) > 0, f"{label}: {key} is empty!"
    assert found_any, f"{label}: missing both file_sha256 and file_hashes!"


def _prefix2(eid: str) -> str:
    parts = str(eid).split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else str(eid)


def _public_item_key(suite: str, eid: str, s0_mod: Any) -> str:
    """Anonymous descriptor-free `suite::id` key across all `227` items (`E92-G2`, `#906 [M-R2-N7]`)."""
    if suite in ("G01_SC", "G06_TA"):
        return f"{suite}::{_prefix2(eid)}"
    if suite == "G06_SW":
        return f"G06_SW::{eid}"
    return str(s0_mod.sanitize_mix_id(suite, eid))


def _parse_track_id_int(raw_tid: Any) -> int:
    """Parse trailing integer `track_id` from `assign_tracks_s3b` (e.g. `'track_1'` -> `1`)."""
    if type(raw_tid) is int:
        return int(raw_tid)
    if isinstance(raw_tid, np.integer):
        return int(raw_tid)
    s = str(raw_tid).strip()
    m = re.search(r"(\d+)$", s)
    if m is None:
        raise ValueError(f"Cannot parse integer track_id from {raw_tid!r}")
    return int(m.group(1))


def _check_json_hygiene(obj: Any, path: str = "$") -> None:
    """Assert zero forbidden keys/substrings, zero non-finite values, and zero literal at-signs."""
    if obj is None or isinstance(obj, (bool, int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite float at {path}: {obj!r}"
        return
    if isinstance(obj, str):
        lo = obj.strip().lower()
        assert lo not in NONFINITE_STRINGS, f"Non-finite string at {path}: {obj!r}"
        assert "\x40" not in obj, f"Literal at-sign string at {path}: {obj!r}"
        for tok in _FORB_SUBSTRS:
            assert tok not in lo, f"Forbidden substring {tok!r} in string at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string key at {path}: {k!r}"
            assert k != _FORB_KEY_SL, f"Forbidden legacy label key at {path}"
            assert k != _FORB_KEY_PD, f"Forbidden post-d15 key at {path}"
            assert not k.startswith("_"), f"Forbidden private key '{k}' at {path}"
            assert "\x40" not in k, f"Literal at-sign key '{k}' at {path}"
            kl = k.lower()
            for tok in _FORB_SUBSTRS:
                assert tok not in kl, f"Forbidden substring {tok!r} in key '{k}' at {path}"
            _check_json_hygiene(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_json_hygiene(v, f"{path}[{i}]")
        return
    raise TypeError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def _validate_out_dir(br: Path, out_dir: Path) -> Path:
    out_res = out_dir.resolve()
    s2_dir_res = (br / "studies/G06_S2_dual_clock").resolve()
    if s2_dir_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {s2_dir_res}")
    if "blind" in str(out_res).lower() or _PRIV_TOK in str(out_res).lower():
        raise ValueError("--out-dir cannot target a blind or private path!")
    return out_res


def _assert_no_pycache_4trees(br: Path) -> None:
    """Recursively verify `0` `__pycache__`/`.pyc`/`.pyo` across all `4` watched `G06` trees (`v1.1 L236`)."""
    trees = (
        br / "benchmarks/G06",
        br / "studies/G06_S1_upstream_rep",
        br / "studies/G06_S1R_matched_res",
        br / "studies/G06_S2_dual_clock",
    )
    pycs: List[Path] = []
    for d in trees:
        if not d.exists():
            continue
        for root_d, dirs, files in os.walk(d):
            if "__pycache__" in dirs:
                pycs.append(Path(root_d) / "__pycache__")
            for fn in files:
                if fn.endswith((".pyc", ".pyo")):
                    pycs.append(Path(root_d) / fn)
    assert not pycs, f"Found __pycache__/.pyc in watched trees: {pycs}"


def _all_tracked_paths(
    br: Path, ev6: Any, self_p: Path,
) -> Tuple[Dict[str, Path], Dict[str, str]]:
    ev6_p = br / "benchmarks/G06/eval_g06_dev.py"
    tp = dict(ev6._tracked_paths(br, ev6_p))
    exp = dict(ev6.EXPECTED_SHAS)
    tp.update({
        "eval_g06_s2": self_p,
        "g06_s2_observer": br / "studies/G06_S2_dual_clock/g06_s2_observer.py",
        "g06_s2_rc_gates": br / "studies/G06_S2_dual_clock/g06_s2_rc_gates.py",
        "eval_g06_dev": ev6_p,
        "g06_expansion_summary_public": br / "benchmarks/G06/g06_expansion_summary_public.json",
        "g06_seal_a": br / "benchmarks/G06/tier_a_g06_blind_seal_receipt.json",
        "g06_seal_b": br / "benchmarks/G06/tier_b_g06_blind_seal_receipt.json",
        "g06_ta_dev_manifest": br / "benchmarks/G06/tier_a_dev/manifest.json",
        "g06_ta_dev_physics": br / "benchmarks/G06/tier_a_dev/physics_verify_receipt.json",
        "g06_sw_dev_manifest": br / "benchmarks/G06/tier_a_dev_reverb_sweep/manifest.json",
        "g06_tb_dev_manifest": br / "benchmarks/G06/tier_b_dev/manifest.json",
        "g06_tb_dev_physics": br / "benchmarks/G06/tier_b_dev/physics_verify_receipt.json",
        "G06_PHASE0B_REPORT": br / "benchmarks/G06/G06_PHASE0B_REPORT.md",
        "G06_S1_PROTOCOL": br / "studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md",
        "g01_dev_manifest": br / "benchmarks/G01/dev/manifest.json",
        "g06_s1_frontend": br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py",
        "g06_s1_solvers": br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py",
        "eval_g06_s1": br / "studies/G06_S1_upstream_rep/eval_g06_s1.py",
        "G06_S1R_PROTOCOL": br / "studies/G06_S1R_matched_res/G06_S1R_PROTOCOL.md",
        "g06_s1r_frontend": br / "studies/G06_S1R_matched_res/g06_s1r_frontend.py",
        "g06_s1r_solvers": br / "studies/G06_S1R_matched_res/g06_s1r_solvers.py",
        "eval_g06_s1r": br / "studies/G06_S1R_matched_res/eval_g06_s1r.py",
        "G06_S1R_REPORT": br / "studies/G06_S1R_matched_res/G06_S1R_REPORT.md",
        "g06_s1r_results": br / "studies/G06_S1R_matched_res/run_s1r/g06_s1r_results.json",
        "g06_s1r_predictions": br / "studies/G06_S1R_matched_res/run_s1r/g06_s1r_predictions.json",
        "g06_dev_baseline_results": br / "benchmarks/G06/phase0c_baseline/g06_dev_baseline_results.json",
        "g06_dev_baseline_events": br / "benchmarks/G06/phase0c_baseline/g06_dev_baseline_events.json",
        "G06_S2_PROTOCOL": br / "studies/G06_S2_dual_clock/G06_S2_PROTOCOL.md",
    })
    exp.update(EXTRA_EXPECTED_SHAS)
    assert len(exp) == 78, f"Expected 78 hardcoded EXPECTED_SHAS, got {len(exp)}"
    for k, h in exp.items():
        assert len(h) == 64 and re.fullmatch(r"[0-9a-f]{64}", h), f"Bad hex64 for {k}: {h}"
    return tp, exp


def _partition_sha_breakdown(keys: Sequence[str], dyn_manifest_keys: Set[str]) -> Dict[str, int]:
    """Strictly pairwise-disjoint partition summing to `len(keys) >= 75` (`v1.1 L163`)."""
    all_k = set(keys)
    assert len(all_k) == len(keys), "Duplicate keys in shas_verified!"
    b_sm = all_k & SELF_AND_MOD_KEYS
    b_seals = (all_k & SEAL_SHA_KEYS) - b_sm
    b_man = (all_k & (STATIC_MANIFEST_KEYS | dyn_manifest_keys)) - b_sm - b_seals
    b_hard = all_k - b_sm - b_seals - b_man
    buckets = (b_hard, b_sm, b_man, b_seals)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (buckets[i] & buckets[j]), f"SHA bucket overlap: {buckets[i] & buckets[j]}"
    assert (b_hard | b_sm | b_man | b_seals) == all_k
    bd = {
        "hardcoded_anchors": len(b_hard),
        "self_and_modules": len(b_sm),
        "manifests": len(b_man),
        "seals": len(b_seals),
    }
    assert sum(bd.values()) == len(all_k) and len(all_k) >= 75, f"Bad SHA count: {bd}"
    return bd


def _sf(x: Any, nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


def _fmt_sci(p: Optional[float]) -> Optional[str]:
    if p is None:
        return None
    v = float(p)
    return format(v, ".3e") if math.isfinite(v) else None


def _write_json_lf_strict(p: Path, obj: Any) -> str:
    txt = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    raw = txt.encode("utf-8")
    assert b"\r" not in raw, f"CR found in {p}"
    assert b"\x40" not in raw, f"Literal at-sign found in {p}"
    tmp = p.with_suffix(p.suffix + ".tmp")
    delays = iter((0.025, 0.05, 0.1, 0.2, 0.4, 0.8))
    try:
        while True:
            try:
                tmp.write_bytes(raw)
                os.replace(tmp, p)
                break
            except PermissionError as exc:
                dly = next(delays, None)
                if dly is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                time.sleep(dly)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 2. Statistics (`v1.1 L159`, `#906 [M-R2-N3]`) & Polyphony (`v1.1 L26`)
# =============================================================================
def _paired_summary_s2(diffs: np.ndarray, seed: int = BOOT_SEED, n_boot: int = BOOT_B) -> Dict[str, Any]:
    """Paired stats on unrounded `float64` `diffs = cand - ref` with exact `sd == 0` corner rules."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0, "mean": None, "mean_6dp": None, "p1_t": None, "p1_t_sci": None,
            "_p1_t_raw": None, "p2_wilc": None, "d_z": None, "boot_ci95": [None, None], "wtl": [0, 0, 0],
        }
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    d_r = np.round(arr, 12) + 0.0
    w = int(np.sum(d_r > 0.0))
    t_cnt = int(np.sum(d_r == 0.0))
    l = int(np.sum(d_r < 0.0))

    if bool(np.all(arr == 0.0)):
        return {
            "n": n, "mean": 0.0, "mean_6dp": 0.0,
            "p1_t": 1.0, "p1_t_sci": "1.000e+00", "_p1_t_raw": 1.0,
            "p2_wilc": 1.0, "d_z": 0.0, "boot_ci95": [0.0, 0.0], "wtl": [w, t_cnt, l],
        }

    if n <= 1 or sd <= 1e-15:
        if abs(mu) <= 1e-15:
            p1_raw = 1.0
            dz_out: Optional[float] = 0.0
            ci_out = [0.0, 0.0]
            p2_out: Optional[float] = 1.0
        else:
            p1_raw = 0.0 if mu > 0.0 else 1.0
            dz_out = None
            mc = round(mu, 4)
            ci_out = [mc, mc]
            nz = d_r[d_r != 0.0]
            if len(nz) >= 1:
                try:
                    mode = "exact" if len(nz) <= 25 else "auto"
                    p2_out = _sf(float(stats.wilcoxon(nz, alternative="two-sided", method=mode).pvalue), 6)
                except Exception:
                    p2_out = None
            else:
                p2_out = 1.0
        return {
            "n": n, "mean": _sf(mu, 4), "mean_6dp": _sf(mu, 6),
            "p1_t": _sf(p1_raw, 6), "p1_t_sci": _fmt_sci(p1_raw), "_p1_t_raw": float(p1_raw),
            "p2_wilc": p2_out, "d_z": dz_out, "boot_ci95": ci_out, "wtl": [w, t_cnt, l],
        }

    t_stat = mu / (sd / math.sqrt(float(n)))
    p1_raw = float(stats.t.sf(t_stat, df=n - 1))
    dz_val = mu / sd
    nz = d_r[d_r != 0.0]
    if len(nz) >= 1:
        try:
            mode = "exact" if len(nz) <= 25 else "auto"
            p2_out = _sf(float(stats.wilcoxon(nz, alternative="two-sided", method=mode).pvalue), 6)
        except Exception:
            p2_out = None
    else:
        p2_out = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(arr[idx], axis=1)
    ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
    return {
        "n": n, "mean": _sf(mu, 4), "mean_6dp": _sf(mu, 6),
        "p1_t": _sf(p1_raw, 6), "p1_t_sci": _fmt_sci(p1_raw), "_p1_t_raw": float(p1_raw),
        "p2_wilc": p2_out, "d_z": _sf(dz_val, 4),
        "boot_ci95": [_sf(float(ci_lo), 4), _sf(float(ci_hi), 4)],
        "wtl": [w, t_cnt, l],
    }


def _holm_adjust_raw(pvals: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    valid = [(k, float(v)) for k, v in pvals.items() if v is not None and math.isfinite(float(v))]
    valid.sort(key=lambda x: (x[1], x[0]))
    m = len(valid)
    out: Dict[str, Optional[float]] = {k: None for k in pvals}
    running_max = 0.0
    for i, (k, pv) in enumerate(valid):
        adj = min(1.0, pv * float(m - i))
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out


def compute_poly_stats_20ms(events: Sequence[Mapping[str, Any]], dur_s: float) -> Tuple[float, int, float]:
    """Symmetric `20 ms` closed-bin unique-pitch `set` active-only polyphony (`v1.1 L26`)."""
    n_bins = max(1, int(math.ceil(max(float(dur_s), 0.0) / 0.020)))
    bins: List[Set[int]] = [set() for _ in range(n_bins)]
    for ev in events:
        kp = int(ev.get("pitch_midi", -1))
        if not (MIDI_LO_88 <= kp <= MIDI_HI_97):
            continue
        on = float(ev["onset_s"])
        off = float(ev["offset_s"])
        i0 = max(0, int(on / 0.020))
        i1 = min(n_bins, int(off / 0.020) + 1)
        for bi in range(i0, i1):
            bins[bi].add(kp)
    act_cnts = [len(s) for s in bins if s]
    if not act_cnts:
        return 0.0, 0, 0.0
    arr = np.asarray(act_cnts, dtype=np.float64)
    return float(np.mean(arr)), int(np.max(act_cnts)), float(np.mean(arr >= 8.0))


def _event_sym_diff_count(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> int:
    ca = collections.Counter((int(e["pitch_midi"]), round(float(e["onset_s"]), 6), round(float(e["offset_s"]), 6)) for e in a)
    cb = collections.Counter((int(e["pitch_midi"]), round(float(e["onset_s"]), 6), round(float(e["offset_s"]), 6)) for e in b)
    return int(sum(((ca - cb) + (cb - ca)).values()))


def _events_exact_equal(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], tol: float = 0.0) -> Tuple[bool, float]:
    sa = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in a)
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in b)
    if len(sa) != len(sb):
        return False, float("inf")
    md = 0.0
    for (pa, oa, fa), (pb, ob, fb) in zip(sa, sb):
        if pa != pb:
            return False, float("inf")
        md = max(md, abs(oa - ob), abs(fa - fb))
    return bool(md <= tol), md


# =============================================================================
# 3. Track B Per-Waveform Evaluation (`5` Arms, Single-Pass Untruncated `rfft`)
# =============================================================================
def _eval_wav_track_b(
    wav: np.ndarray, sr: int, dur_s: float, clusters: Sequence[float],
    rest_windows: Sequence[Sequence[float]], is_g01_sync: bool,
    banks: Dict[str, Any], cal_g4: Dict[str, Any], cfgs_b: Tuple[Any, Any],
    par_b: Dict[str, Any], ev4: Any, fe: Any, sv: Any, fr: Any, srm: Any, rcg: Any,
    record_trace: bool = False,
) -> Dict[str, Any]:
    n_cl = len(clusters)
    arm_names = list(rcg.ALL_TRACK_B_ARMS)
    sc_mats: Dict[str, np.ndarray] = {a: np.full((n_cl, N_KEYS_97), -1.0, dtype=np.float64) for a in arm_names}
    p_ref = float(fe.signal_power_ref(wav)) if len(wav) > 0 else 0.0
    b1_bank = banks["b1"]
    s3_bank = banks["s3_bank"]
    geom = banks["geom"]
    span_bank = banks["span_bank"]
    g04_s3 = par_b["g04_s3"]
    s2_skirt_cfg, f3_cfg_8 = cfgs_b
    n_b_s3 = int(s3_bank.n_b)

    frs_s1: List[Dict[str, Any]] = []
    if n_cl > 0 and len(wav) > 0:
        if is_g01_sync:
            c_sync = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
            ex_s = b1_bank.extract(wav, centers_samp=c_sync)
            frs_s1 = [{
                "v6": np.mean(ex_s["V_mr"], axis=0), "p_raw_db": np.median(ex_s["P_raw_db"], axis=0),
                "tbcr_db": np.median(ex_s["TBCR_db"], axis=0), "f_peak_h1": ex_s["f_peak_h1"],
                "h1_is_peak": ex_s["h1_is_peak"], "mod_band_db": ex_s["mod_band_db"],
                "n_frames": int(len(c_sync)), "t_span": float(c_sync[-1] - c_sync[0]) / float(sr),
            }]
        else:
            frs_s1 = ev4._extract_oracle_frames(wav, sr, clusters, b1_bank)

    combo_preds: Dict[str, List[List[int]]] = {ck: [] for ck, _ in COMBO_SPECS}
    sub_a0_bypass_off_preds: Dict[str, List[List[int]]] = {a: [] for a in ("S2-RC-REF", "S2-RC1", "S2-RC2", "S2-RC3")}
    trace_all: List[Dict[str, Any]] = []

    for ci, tc in enumerate(clusters):
        tcf = float(tc)
        t_nxt = float(clusters[ci + 1]) if (ci + 1 < n_cl) else float(dur_s)
        if is_g01_sync:
            c_pts = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
            wb: Optional[Tuple[int, int]] = None
        else:
            c_pts = fe.cluster_probe_centers(tcf, t_nxt, float(dur_s), sr, n_frames=5)
            dur_c = max(0.05, t_nxt - tcf)
            wb = (int(tcf * sr), int(min(len(wav), t_nxt * sr))) if dur_c < 0.65 else None

        sc0 = sv.solve_s1_0(frs_s1[ci], cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par_b) if frs_s1 else np.full(N_KEYS_97, -1.0, dtype=np.float64)
        sc_mats["S2-OL0"][ci] = sc0

        ex_s3, _, _, keep_stft = rcg.extract_cluster_both_keep(s3_bank, fr, wav, c_pts, p_ref, win_bounds=wb)
        rc_fix = srm.solve_s1r_c_var(ex_s3, geom, fe, sv, use_f1=True, use_f2=True, use_f3=True)
        base_s0 = srm.build_s1r0_mvdr_base(sc0, ex_s3, geom, sv)
        mw_ext = rcg.ProbeMatchedExtractor(span_bank, keep_stft, p_ref) if keep_stft else None
        rc_pack = rcg.solve_s2_rc_all(
            sc0, rc_fix, ex_s3, base_s0, mw_ext, fe, sv, srm,
            modes=rcg.RC_MODES, record_trace=bool(record_trace),
        )
        for a, arr in rc_pack["scores"].items():
            sc_mats[a][ci] = arr

        sel_s0 = list(base_s0["selected"])
        rc_cands = rc_pack["rc_cands"]
        vmasks = rc_pack["veto_masks"]
        for ck, cmodes in COMBO_SPECS:
            combo_preds[ck].append(rcg.combine_rc_veto_masks(sel_s0, rc_cands, vmasks, cmodes))

        # `E91-G7` `bypass_off`: only `k < 21` that survive Step (a)+(b) are added from `rc_cands`
        kept_sub_set = set(rc_pack["sub_a0_bypass_off_kept"])
        for a in sub_a0_bypass_off_preds:
            sc_a = rc_pack["scores"][a]
            ps_off = [
                int(MIDI_LO_97 + i) for i in range(N_KEYS_97)
                if sc_a[i] > 0.0 and ((MIDI_LO_97 + i) >= MIDI_LO_88 or (MIDI_LO_97 + i) in kept_sub_set or (MIDI_LO_97 + i) in sel_s0)
            ]
            sub_a0_bypass_off_preds[a].append(ps_off)

        if record_trace and rc_pack["trace"]:
            trace_all.extend(rc_pack["trace"])
        del keep_stft, mw_ext

    # Unified full-`wav` rest-probe gate (exact `eval_g06_s1r.py:L494-L568` parity)
    r_probes = fe.rest_probe_centers(rest_windows, float(dur_s), sr) if rest_windows else []
    rest_tot = 0
    dig_zero_tot = 0
    rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    dig_zero_fp: Dict[str, int] = {a: 0 for a in arm_names}
    sub_rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    rising_rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    silent_thr = 1e-6
    s_ref_v6 = (
        max(float(np.percentile([float(np.mean(fr_i["v6"][:, :n_b_s3])) for fr_i in frs_s1], 90.0)), 1e-300)
        if frs_s1 else 1e-300
    )

    for t0r, t1r, c_pts in r_probes:
        w0 = max(0, int(t0r * sr))
        w1 = min(len(wav), int(t1r * sr))
        is_zero_win = bool(w1 <= w0 or len(wav) == 0 or float(np.max(np.abs(wav[w0:w1]))) == 0.0)
        if is_zero_win:
            dig_zero_tot += 1
            continue
        rest_tot += 1
        wb_r = (w0, w1)
        ex_r, _, v6_s3_r, keep_r = rcg.extract_cluster_both_keep(s3_bank, fr, wav, c_pts, p_ref, win_bounds=wb_r)
        if not (p_ref > 0.0 and float(np.mean(v6_s3_r[:, :n_b_s3])) > silent_thr * s_ref_v6):
            del keep_r
            continue
        ex_r1 = b1_bank.extract(wav, centers_samp=c_pts, win_bounds=wb_r)
        fr_r1 = {
            "v6": np.mean(ex_r1["V_mr"], axis=0),
            "p_raw_db": np.median(ex_r1["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex_r1["TBCR_db"], axis=0),
            "f_peak_h1": ex_r1["f_peak_h1"],
            "h1_is_peak": ex_r1["h1_is_peak"],
            "mod_band_db": ex_r1["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
        }
        sr0 = sv.solve_s1_0(fr_r1, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par_b)
        rc_fix_r = srm.solve_s1r_c_var(ex_r, geom, fe, sv, use_f1=True, use_f2=True, use_f3=True)
        base_r = srm.build_s1r0_mvdr_base(sr0, ex_r, geom, sv)
        mw_r = rcg.ProbeMatchedExtractor(span_bank, keep_r, p_ref) if keep_r else None
        rc_r_pack = rcg.solve_s2_rc_all(sr0, rc_fix_r, ex_r, base_r, mw_r, fe, sv, srm, modes=rcg.RC_MODES, record_trace=False)
        r_map = {"S2-OL0": sr0, **rc_r_pack["scores"]}
        has_m2 = len(c_pts) >= 2
        pe_r = ex_r["P_early"]
        pl_r = ex_r["P_late"]
        for a, scv in r_map.items():
            pos_i = np.flatnonzero(scv > 0.0)
            if len(pos_i) > 0:
                rest_fp[a] += 1
                if np.any(pos_i < 9):
                    sub_rest_fp[a] += 1
                if has_m2 and any(float(pl_r[int(ki), 0]) > 1.5 * float(pe_r[int(ki), 0]) for ki in pos_i):
                    rising_rest_fp[a] += 1
        del keep_r, mw_r

    return {
        "scores": sc_mats,
        "combo_preds": combo_preds,
        "sub_a0_bypass_off_preds": sub_a0_bypass_off_preds,
        "trace": trace_all,
        "rest_tot": rest_tot,
        "dig_zero_tot": dig_zero_tot,
        "rest_fp": rest_fp,
        "dig_zero_fp": dig_zero_fp,
        "sub_rest_fp": sub_rest_fp,
        "rising_rest_fp": rising_rest_fp,
    }


def _eval_digital_silence_both(
    banks_by_sr: Dict[int, Dict[str, Any]], cal_pack: Dict[str, Any],
    b3_cfgs_by_mp: Mapping[int, Tuple[Any, Any, Any, Any, Any]],
    s2b_up6: Tuple[Any, Any, Any, Any, Any, Any],
    cfgs_b: Tuple[Any, Any],
    s3_par: Dict[str, Any], par_full: Dict[str, Any], par_b: Dict[str, Any],
    ev6: Any, ev4: Any, fe: Any, sv: Any, fr: Any, srm: Any, obs: Any, rcg: Any,
) -> Tuple[Dict[str, int], int, Dict[str, int]]:
    """`4` deterministic in-memory exact-zero clips (`2x 44.1 kHz`, `2x 48 kHz`, `2.5 s`)."""
    ta_ev_cnt: Dict[str, int] = {a: 0 for a in obs.ALL_TRACK_A_ARMS}
    tb_tot = 0
    tb_fp_cnt: Dict[str, int] = {a: 0 for a in rcg.ALL_TRACK_B_ARMS}
    s1b = par_full["s1b"]
    s3b = par_full["s3b"]
    b1 = par_full["b1"]
    n_b = int(b1.N_B)
    for sr in (44100, 44100, 48000, 48000):
        wav = np.zeros((int(round(2.5 * sr)), 2), dtype=np.float64)
        cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
        b1_b = banks_by_sr[sr]["b1"]
        fe_t = s1b.extract_bloch6_temporal_front_end(b1_b, wav, hop_s=0.020)
        fe10_t = s3b.extract_10ms_stereo_front_end(b1_b, wav, b1._bloch6_from_z, n_b, hop_s=0.010)
        pcache: Dict[bytes, Any] = {}
        for a in obs.ALL_TRACK_A_ARMS:
            evs, _, _ = obs.run_g06s2_track_clustered(
                wav, b1_b, cal_g4, fe_t, fe10_t, a, False,
                s3_par, par_full, ev6, proxy_cache=pcache,
                b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6,
            )
            ta_ev_cnt[a] += len(evs)
        res_b = _eval_wav_track_b(
            wav, sr, 2.5, [], [[0.95, 2.45]], False,
            banks_by_sr[sr], cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, record_trace=False,
        )
        assert res_b["dig_zero_tot"] == 6, f"Expected 6 digital-silence probes, got {res_b['dig_zero_tot']}"
        tb_tot += int(res_b["dig_zero_tot"])
        for a in rcg.ALL_TRACK_B_ARMS:
            tb_fp_cnt[a] += int(res_b["dig_zero_fp"][a]) + int(res_b["rest_fp"][a])
    assert tb_tot == 24, f"Expected 24 total digital-silence probes, got {tb_tot}"
    return ta_ev_cnt, tb_tot, tb_fp_cnt


# =============================================================================
# 4. Persistent Worker (`allow_public_receipts=False`, Zero Raw `eid` / GT)
# =============================================================================
def _compact_ta_diag(dg: Mapping[str, Any]) -> Dict[str, Any]:
    tr = dg.get("tracker", {}) if isinstance(dg.get("tracker"), dict) else {}
    pr = dg.get("proxy", {}) if isinstance(dg.get("proxy"), dict) else {}
    pbs = [round(float(x), 4) for x in tr.get("dc_bt_pullback_ms", []) if math.isfinite(float(x))]
    return {
        "n_proxy_cache_hits": int(pr.get("n_proxy_cache_hits", 0)),
        "n_proxy_calls": int(pr.get("n_calls", 0)),
        "n_dc_bt_fire": int(tr.get("n_dc_bt_fire", 0)),
        "n_dc_bt_skip_rise": int(tr.get("n_dc_bt_skip_rise", 0)),
        "n_dc_bt_skip_steep": int(tr.get("n_dc_bt_skip_steep", 0)),
        "dc_bt_pullback_ms": pbs,
        "n_ckpt_calls": int(tr.get("n_ckpt_calls", 0)),
        "n_ckpt_closes": int(tr.get("n_ckpt_closes", 0)),
        "n_hinge_fires": int(tr.get("n_a2_hinge_fire", 0)),
        "n_slope120_closes": int(tr.get("n_slope120_closes", 0)),
        "n_s50_snaps": int(tr.get("n_s50_snaps", 0)),
    }


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    t_init = time.perf_counter()
    try:
        assert __debug__, "Worker must NOT run with -O!"
        install_audit_guard(f"G06_S2_W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        s2d = br / "studies/G06_S2_dual_clock"
        ev6 = load_mod("eval_g06_dev_w", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev4 = load_mod("eval_g04_dev_w", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
        ev1 = load_mod("eval_g06_s1_w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        fe = load_mod("g06_s1_frontend_w", br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_w", br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_w", br / "studies/G06_S1R_matched_res/g06_s1r_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_w", br / "studies/G06_S1R_matched_res/g06_s1r_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1r_solvers"])
        obs_g5s3 = load_mod("g05_s3_w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        obs = load_mod("g06_s2_observer_w", s2d / "g06_s2_observer.py", OBSERVER_SHA)
        rcg = load_mod("g06_s2_rc_gates_w", s2d / "g06_s2_rc_gates.py", RC_GATES_SHA)

        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        par_full = dict(par_raw)
        par_full["g05_s3"] = obs_g5s3
        s3_par = {k: par_raw[k] for k in par_raw if k not in ("g04_s3", "g05_s1", "g05_s2")}
        par_b = dict(s3_par)
        par_b["g04_s3"] = par_raw["g04_s3"]

        b3_cfgs_by_mp = {mp_v: obs.make_g06s2_b3_cfgs(ev6, par_raw["g04_s3"], s3_par, max_poly=mp_v) for mp_v in (8, 12, 16)}
        s2b_up6 = obs.make_g06s2_s2b_ref_cfgs(obs_g5s3, par_full)
        cfgs_b = (b3_cfgs_by_mp[8][2], b3_cfgs_by_mp[8][4])
        obs.get_track_notes_g06s2(par_full)

        b1_m = par_raw["b1"]
        s1b_m = par_raw["s1b"]
        s3b_m = par_raw["s3b"]
        n_b = int(b1_m.N_B)

        banks_by_sr: Dict[int, Dict[str, Any]] = {}
        for sr in (44100, 48000):
            b1_b = par_raw["s3a"].MultiResParsevalBankS3(sr=sr)
            s3_b = fr.S3SCMMatchedBank(sr=sr, b1_mod=b1_m, b1_bank=b1_b, fe_mod=fe)
            geom = sv.CombGeometry(sr=sr, bank10=s3_b)
            span_b = rcg.MatchedWindowSpanBank(s3_b, fr, fe, sv)
            banks_by_sr[sr] = {"b1": b1_b, "s3_bank": s3_b, "geom": geom, "span_bank": span_b}

        out_q.put(("INIT", wid, round(time.perf_counter() - t_init, 2)))
        t_work = time.perf_counter()

        while True:
            job = work_q.get()
            if job is None:
                break
            assert "eid" not in job and "notes" not in job, "Worker job must omit raw eid and GT notes!"
            phase = str(job["phase"])
            pub_key = str(job["pub_key"])
            sr = int(job["sr"])
            dur_s = float(job["dur_s"])
            wav = ev1._load_audio(Path(job["audio_abs"]), sr, float(job["scale"]))
            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
            banks = banks_by_sr[sr]

            if phase == "A":
                events_out: Dict[str, List[Dict[str, Any]]] = {}
                diag_out: Dict[str, Dict[str, Any]] = {}
                swap_diffs_a: Dict[str, int] = {}
                inv_max = 0.0
                if not (skip_flags["empty_wav"] or skip_flags["wav_too_short"]):
                    bs3 = banks["b1"]
                    fe_t = s1b_m.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                    fe10_t = s3b_m.extract_10ms_stereo_front_end(bs3, wav, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                    pcache: Dict[bytes, Any] = {}
                    need_cl = bool(job["need_cluster"])
                    for a in obs.ALL_TRACK_A_ARMS:
                        evs, dg, inv_d = obs.run_g06s2_track_clustered(
                            wav, bs3, cal_g4, fe_t, fe10_t, a, need_cl,
                            s3_par, par_full, ev6, proxy_cache=pcache,
                            b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6,
                        )
                        events_out[a] = evs
                        diag_out[a] = _compact_ta_diag(dg)
                        inv_max = max(inv_max, float(inv_d))
                    if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                        w_sw = wav[:, ::-1].copy()
                        fe_sw = s1b_m.extract_bloch6_temporal_front_end(bs3, w_sw, hop_s=0.020)
                        fe10_sw = s3b_m.extract_10ms_stereo_front_end(bs3, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                        pc_sw: Dict[bytes, Any] = {}
                        for a in obs.ALL_TRACK_A_ARMS:
                            evs_sw, _, _ = obs.run_g06s2_track_clustered(
                                w_sw, bs3, cal_g4, fe_sw, fe10_sw, a, need_cl,
                                s3_par, par_full, ev6, proxy_cache=pc_sw,
                                b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6,
                            )
                            swap_diffs_a[a] = _event_sym_diff_count(events_out[a], evs_sw)
                        del fe_sw, fe10_sw, pc_sw
                    del fe_t, fe10_t, pcache
                else:
                    for a in obs.ALL_TRACK_A_ARMS:
                        events_out[a] = []
                        diag_out[a] = _compact_ta_diag({})
                out_q.put(("ITEM_A", wid, pub_key, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "skip_flags": skip_flags,
                    "events": events_out,
                    "diag": diag_out,
                    "f1_inv_delta": inv_max,
                    "swap_diffs": swap_diffs_a,
                }))
            elif phase == "B":
                clusters = list(job["clusters"])
                rest_wins = list(job["rest_windows"])
                is_g01_sc = bool(job["is_g01_sync"])
                res_b = _eval_wav_track_b(
                    wav, sr, dur_s, clusters, rest_wins, is_g01_sc,
                    banks, cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg,
                    record_trace=bool(job.get("record_trace", False)),
                )
                swap_diffs_b: Dict[str, float] = {}
                swap_set_diffs_b: Dict[str, int] = {}
                if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                    res_sw = _eval_wav_track_b(
                        wav[:, ::-1].copy(), sr, dur_s, clusters, rest_wins, False,
                        banks, cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, record_trace=False,
                    )
                    for a in rcg.ALL_TRACK_B_ARMS:
                        if len(clusters) > 0:
                            m0, m1 = res_b["scores"][a], res_sw["scores"][a]
                            d_cl = float(np.max(np.abs(m0 - m1)))
                            n_sd = sum(1 for ci in range(len(clusters)) if not np.array_equal(m0[ci] > 0.0, m1[ci] > 0.0))
                        else:
                            d_cl, n_sd = 0.0, 0
                        rf_diff = int(res_b["rest_fp"][a]) != int(res_sw["rest_fp"][a])
                        if rf_diff:
                            n_sd += abs(int(res_b["rest_fp"][a]) - int(res_sw["rest_fp"][a]))
                        swap_diffs_b[a] = max(d_cl, 1.0 if rf_diff else 0.0)
                        swap_set_diffs_b[a] = int(n_sd)
                pred_b: Dict[str, List[List[int]]] = {
                    a: [[int(MIDI_LO_97 + i) for i in range(N_KEYS_97) if mat[ci, i] > 0.0] for ci in range(len(clusters))]
                    for a, mat in res_b["scores"].items()
                }
                full_sc = (
                    {a: res_b["scores"][a].tolist() for a in rcg.ALL_TRACK_B_ARMS}
                    if bool(job.get("keep_full_scores", False)) else None
                )
                out_q.put(("ITEM_B", wid, pub_key, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "skip_flags": skip_flags,
                    "pred": pred_b,
                    "combo_preds": res_b["combo_preds"],
                    "sub_a0_bypass_off_preds": res_b["sub_a0_bypass_off_preds"],
                    "trace": res_b["trace"],
                    "full_scores": full_sc,
                    "rest_tot": res_b["rest_tot"],
                    "dig_zero_tot": res_b["dig_zero_tot"],
                    "rest_fp": res_b["rest_fp"],
                    "dig_zero_fp": res_b["dig_zero_fp"],
                    "sub_rest_fp": res_b["sub_rest_fp"],
                    "rising_rest_fp": res_b["rising_rest_fp"],
                    "swap_diffs": swap_diffs_b,
                    "swap_set_diffs": swap_set_diffs_b,
                }))
            else:
                raise ValueError(f"Unknown worker phase: {phase!r}")

        out_q.put(("DONE", wid, round(time.perf_counter() - t_work, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


def _collect_phase(
    procs: Sequence[Any], oq: Any, expected_tag: str, n_expected: int,
    timeout_s: float, prog_p: Path, t_start: float, phase_lbl: str,
    ev1: Any, inits_out: Optional[List[float]] = None,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    t_phase = time.perf_counter()
    n_init = 0
    nw = len(procs)
    while len(res) < n_expected or (inits_out is not None and n_init < nw):
        if time.perf_counter() - t_phase > timeout_s:
            raise TimeoutError(f"Phase {phase_lbl} timed out after {timeout_s}s ({len(res)}/{n_expected})")
        try:
            msg = oq.get(timeout=2.0)
        except queue.Empty:
            dead = [p.pid for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
            if dead:
                raise RuntimeError(f"Worker(s) crashed during {phase_lbl}: pids={dead}")
            continue
        tag = msg[0]
        if tag == "INIT":
            n_init += 1
            if inits_out is not None:
                inits_out.append(float(msg[2]))
        elif tag == expected_tag:
            _, _, pk, payload = msg
            res[pk] = payload
            ev1._write_progress_atomic(prog_p, phase_lbl, len(res), n_expected, nw, t_start, payload.get("opaque_idx"))
        elif tag == "ERR":
            raise RuntimeError(f"Worker {msg[1]} error in {phase_lbl}:\n{msg[2]}")
        else:
            raise RuntimeError(f"Unexpected worker message tag {tag!r} in {phase_lbl}")
    return res


def _finish_workers(procs: Sequence[Any], oq: Any, timeout_s: float) -> Tuple[Dict[int, float], int]:
    nw = len(procs)
    wt: Dict[int, float] = {}
    w_blocked = 0
    t0 = time.perf_counter()
    while len(wt) < nw:
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError("Timed out waiting for worker DONE messages")
        try:
            msg = oq.get(timeout=5.0)
        except queue.Empty:
            continue
        if msg[0] == "DONE":
            wt[int(msg[1])] = float(msg[2])
            w_blocked += int(msg[3])
        elif msg[0] == "ERR":
            raise RuntimeError(f"Worker {msg[1]} error on shutdown:\n{msg[2]}")
    for p in procs:
        p.join(timeout=30.0)
        if p.exitcode != 0:
            raise RuntimeError(f"Worker pid={p.pid} exited with code {p.exitcode}")
    return wt, w_blocked


# =============================================================================
# 5. Track A Scoring (`v1.1 L164-L175`) — Exact Phase 0c Parity on `G06` + `prior_42`
# =============================================================================
def _score_tb_item_unified(
    suite: str, eid: str, dur_s: float, am: Mapping[str, Any],
    gt_raw: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]],
    cls_map: Dict[Tuple[str, int], str],
    ev6: Any, mods: Dict[str, Any],
) -> Dict[str, Any]:
    """Uniform Track A per-mix metrics (both unrounded raw floats & Phase 0c-exact `G06` fields)."""
    ev_g05 = mods["ev_g05"]
    ev_g04 = mods["ev_g04"]
    ev_g02_s3b = mods["ev_g02_s3b"]
    ev_g02 = mods["ev_g02"]
    ev_s2 = mods["ev_s2"]
    helpers = mods["helpers"]
    b1_m = mods["b1_m"]
    e2g = mods["g03_s2"].events_to_grid100

    ev_88 = [e for e in ev if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_97]
    g100 = e2g(ev_88, dur_s)

    if suite == "G01_TB":
        gt_snd = [n for n in gt_raw if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_97]
        ev_pri = list(ev)
        ev_100 = list(ev)
        m50 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.050, check_offset=False)
        m100 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.100, check_offset=False)
        m150 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.150, check_offset=False)
        m200 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.200, check_offset=False)
        m250 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.250, check_offset=False)
        off50 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.050, check_offset=True)
        off100 = ev_g05._match_off_tol(gt_raw, ev, 0.100, 0.100, 0.20)
        gt_for_lags = gt_raw
        n_gt = len(gt_raw)
        n_pred = len(ev)
    elif suite == "G02_TB":
        gt2_annot = ev6._g02_annotate_snd(gt_raw, cls_map, eid)
        gt_snd = ev6._g02_notes_snd(gt_raw, cls_map, eid)
        ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.050)
        ev_100, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.100)
        m50 = ev_g02_s3b._match_snd_event_f1(gt_raw, ev_pri, cls_map, eid, "snd", 0.050, False)
        m100 = ev_g02.match_mirex_events(gt_snd, ev_100, 0.100, False)
        m150 = ev_g02.match_mirex_events(gt_snd, ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.150)[0], 0.150, False)
        m200 = ev_g02.match_mirex_events(gt_snd, ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.200)[0], 0.200, False)
        m250 = ev_g02.match_mirex_events(gt_snd, ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.250)[0], 0.250, False)
        off50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, True)
        off100 = ev_g05._match_off_tol(gt_snd, ev_100, 0.100, 0.100, 0.20)
        gt_for_lags = gt_snd
        n_gt = len(gt_snd)
        n_pred = len(ev_pri)
    else:
        ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.050)
        gt_snd = ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)
        has_sub = any(int(e["pitch_midi"]) < MIDI_LO_88 for e in ev)
        ev_100 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.100)[0] if has_sub else ev_pri
        ev_150 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.150)[0] if has_sub else ev_pri
        ev_200 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.200)[0] if has_sub else ev_pri
        ev_250 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.250)[0] if has_sub else ev_pri
        m50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, False)
        m100 = ev_g02.match_mirex_events(gt_snd, ev_100, 0.100, False)
        m150 = ev_g02.match_mirex_events(gt_snd, ev_150, 0.150, False)
        m200 = ev_g02.match_mirex_events(gt_snd, ev_200, 0.200, False)
        m250 = ev_g02.match_mirex_events(gt_snd, ev_250, 0.250, False)
        off50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, True)
        off100 = ev_g05._match_off_tol(gt_snd, ev_100, 0.100, 0.100, 0.20)
        gt_for_lags = gt_raw if suite == "G06_TB" else gt_snd
        n_gt = len(gt_raw) if suite in ("G05_TB", "G06_TB") else len(gt_snd)
        n_pred = len(ev_pri)

    fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
    ev_60 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.060)[0] if suite != "G01_TB" else ev_pri
    det_s = ev_s2.score_track_detailed(gt_snd, ev_60, tol_s=0.060)
    oc50 = ev6._onset_conditioned_offsets(gt_snd, ev_pri, 0.050, 0.050, 0.20)
    oa50 = ev6._onset_agnostic_offsets(gt_snd, ev_pri, 0.050, 0.20)
    lags50, _ = ev_g04._match_lags_and_sc(gt_for_lags, ev_pri, 0.050)
    lags100, _ = ev_g04._match_lags_and_sc(gt_for_lags, ev_100, 0.100)
    lags250, _ = ev_g04._match_lags_and_sc(gt_for_lags, ev_pri, 0.250)
    q50 = ev_g05._lag_quantiles_ms(lags50)
    q100 = ev_g05._lag_quantiles_ms(lags100)
    q250 = ev_g05._lag_quantiles_ms(lags250)
    m50_clk, _ = ev6._compute_m50_snd_clock(dict(am), gt_snd, ev_pri, ev_g02.match_mirex_events) if am else (None, 0)
    dur_cnts, _ = ev6._duration_and_collision_counts(gt_snd, ev_pri, tol_s=0.050)
    pm_mean, pm_max, pm_ge8 = compute_poly_stats_20ms(ev, dur_s)

    return {
        "suite": suite,
        "suite_short": suite[:3],
        "eid": eid,
        "n_tracks": int(am.get("n_tracks", 0)) if am else 0,
        "env": am.get("env") if am else None,
        "is_crisp_release": am.get("is_crisp_release") if am else None,
        "is_tight_pan": am.get("is_tight_pan") if am else None,
        "m50_raw_f": float(m50["f1"]),
        "m100_raw_f": float(m100["f1"]),
        "m150_raw_f": float(m150["f1"]),
        "m200_raw_f": float(m200["f1"]),
        "m250_raw_f": float(m250["f1"]),
        "off50_raw_f": float(off50["f1"]),
        "off100_raw_f": float(off100["f1"]),
        "fr100_raw_f": float(fr_s.get("frame_f1", 0.0)),
        "m50_snd_clock": m50_clk,
        "off50_given_on": oc50["off_given_on"],
        "off50_agnostic_f1": oa50["f1"],
        "off50_err_signed_med_ms": oc50["signed_med_ms"],
        "off50_err_abs_med_ms": oc50["abs_med_ms"],
        "lag50_signed_med_ms": q50["p50"],
        "lag100_sgn_p50_ms": q100["p50"],
        "lag250_sgn_p90_ms": q250["p90"],
        "tp50": int(m50["tp"]),
        "n_pred": int(n_pred),
        "n_gt": int(n_gt),
        "density": float(n_pred) / max(float(n_gt), 1.0),
        "track_f1_snd": float(det_s["track_f1"]),
        "id_switches_snd": int(det_s["id_switches"]),
        "mean_pred_poly": pm_mean,
        "max_pred_poly": pm_max,
        "frac_pred_ge8": pm_ge8,
        "dur_counts": dur_cnts,
    }


def _agg_ta_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Exact `v1.1 L165` Track A metric dict over a slice of unified TB rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def _m(k: str, nd: int = 4) -> Optional[float]:
        vs = [float(r[k]) for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), nd) if vs else None

    def _med(k: str, nd: int = 2) -> Optional[float]:
        vs = [float(r[k]) for r in rows if r.get(k) is not None]
        return round(float(np.median(vs)), nd) if vs else None

    tp50 = int(sum(int(r["tp50"]) for r in rows))
    n_pr = int(sum(int(r["n_pred"]) for r in rows))
    n_gt = int(sum(int(r["n_gt"]) for r in rows))
    mr = tp50 / max(n_gt, 1)
    mp_v = tp50 / max(n_pr, 1)
    return {
        "m50_snd": _m("m50_raw_f", 4),
        "m50_snd_6dp": _m("m50_raw_f", 6),
        "m50_snd_clock": _m("m50_snd_clock", 4),
        "m100_snd": _m("m100_raw_f", 4),
        "m150_snd": _m("m150_raw_f", 4),
        "m200_snd": _m("m200_raw_f", 4),
        "m250_snd": _m("m250_raw_f", 4),
        "fr100_snd": _m("fr100_raw_f", 4),
        "off50_snd": _m("off50_raw_f", 4),
        "off100_snd": _m("off100_raw_f", 4),
        "off50_given_on": _m("off50_given_on", 4),
        "off50_agnostic_f1": _m("off50_agnostic_f1", 4),
        "off50_err_signed_med_ms": _med("off50_err_signed_med_ms", 2),
        "off50_err_abs_med_ms": _med("off50_err_abs_med_ms", 2),
        "lag50_signed_med_ms": _med("lag50_signed_med_ms", 2),
        "lag100_sgn_p50_ms": _med("lag100_sgn_p50_ms", 2),
        "lag250_sgn_p90_ms": _med("lag250_sgn_p90_ms", 2),
        "total_tp50": tp50,
        "total_pred": n_pr,
        "total_gt": n_gt,
        "micro_r_snd": round(mr, 4),
        "micro_p_snd": round(mp_v, 4),
        "density_micro": round(n_pr / max(n_gt, 1), 4),
        "density_macro": _m("density", 4),
        "track_f1_snd": _m("track_f1_snd", 4),
        "id_switches_snd": int(sum(int(r["id_switches_snd"]) for r in rows)),
        "mean_pred_poly": _m("mean_pred_poly", 4),
        "max_pred_poly": int(max(int(r["max_pred_poly"]) for r in rows)),
        "frac_pred_ge8": _m("frac_pred_ge8", 4),
        "n": n,
    }


def _score_track_a_arm(
    arm: str, raw_a: Mapping[str, Mapping[str, Any]],
    items_g6: Sequence[Mapping[str, Any]], meta_g6: Mapping[str, Any],
    raw_to_pub: Mapping[str, str],
    cls_map: Dict[Tuple[str, int], str],
    dig_sil_ev: int, ev6: Any, mods: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, float]], int]:
    """Score one Track A arm; return `(tb_out, ctrl_out, raw_maps, total_proxy_hits)`."""
    ev_g04 = mods["ev_g04"]
    tb_rows: List[Dict[str, Any]] = []
    tb_raw_maps: Dict[str, Dict[str, float]] = {"m50_snd": {}, "off50_snd": {}, "fr100_snd": {}}

    tot_ov = tot_nonpos = tot_short = 0
    tot_hits = 0
    n_dc_fire = n_dc_sr = n_dc_ss = 0
    n_ckpt_c = n_ckpt_cl = n_hinge = n_s120 = 0
    pullbacks_all: List[float] = []
    swap_diff_tot = 0

    # Prepare `raw_res_ev6` strictly for `G06_*` items to invoke frozen `ev6._score_arm_g06`
    raw_res_ev6: Dict[str, Dict[str, Any]] = {}
    g6_only_items: List[Dict[str, Any]] = []

    for it in items_g6:
        rk = str(it["key"])
        suite = str(it["suite"])
        eid = str(it["eid"])
        pk = raw_to_pub[rk]
        rec = raw_a[pk]
        evs = rec["events"][arm]
        dg = rec["diag"][arm]
        tot_hits += int(dg.get("n_proxy_cache_hits", 0))
        n_dc_fire += int(dg.get("n_dc_bt_fire", 0))
        n_dc_sr += int(dg.get("n_dc_bt_skip_rise", 0))
        n_dc_ss += int(dg.get("n_dc_bt_skip_steep", 0))
        pullbacks_all.extend(float(x) for x in dg.get("dc_bt_pullback_ms", []))
        n_ckpt_c += int(dg.get("n_ckpt_calls", 0))
        n_ckpt_cl += int(dg.get("n_ckpt_closes", 0))
        n_hinge += int(dg.get("n_hinge_fires", 0))
        n_s120 += int(dg.get("n_slope120_closes", 0))
        if rk in SWAP_AUDIT_KEYS and arm in rec.get("swap_diffs", {}):
            swap_diff_tot += int(rec["swap_diffs"][arm])

        ov, np_d, sh_d = ev_g04._same_pitch_overlaps_and_dur(evs)
        tot_ov += int(ov)
        tot_nonpos += int(np_d)
        tot_short += int(sh_d)

        if suite.startswith("G06_"):
            g6_only_items.append(dict(it))
            raw_res_ev6[rk] = {
                "events": {arm: evs},
                "diag": {arm: {"proxy": {"n_proxy_cache_hits": dg["n_proxy_cache_hits"], "n_calls": dg["n_proxy_calls"]}, "tracker": {}}},
            }

        if suite.endswith("_TB"):
            ms = meta_g6[rk]
            am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
            row = _score_tb_item_unified(suite, eid, float(it["dur_s"]), am, ms["gt"], evs, cls_map, ev6, mods)
            tb_rows.append(row)
            tb_raw_maps["m50_snd"][pk] = row["m50_raw_f"]
            tb_raw_maps["off50_snd"][pk] = row["off50_raw_f"]
            tb_raw_maps["fr100_snd"][pk] = row["fr100_raw_f"]

    # Reuse frozen `ev6._score_arm_g06` on `G06_*` for exact Phase 0c `TA10`, rest, sweep, bloom, `R0`
    sc_g6 = ev6._score_arm_g06(arm, raw_res_ev6, g6_only_items, meta_g6, None, None, cls_map, mods)

    prior_rows = [r for r in tb_rows if r["suite"] != "G06_TB"]
    g06_rows = [r for r in tb_rows if r["suite"] == "G06_TB"]
    assert len(tb_rows) == 60 and len(prior_rows) == 42 and len(g06_rows) == 18

    # Overwrite `g06_18` scalar fields directly from frozen `sc_g6` where rounding can differ by 1 ULP,
    # keeping exact Phase 0c parity while using `_agg_ta_rows` for polyphony & full uniform keys.
    g06_agg = _agg_ta_rows(g06_rows)
    p0_g6 = sc_g6["g06_tb_slices"]["all_18"]
    for fk_dst, fk_src in (
        ("m50_snd", "m50_snd"), ("m50_snd_clock", "m50_snd_clock"),
        ("m100_snd", "m100_snd"), ("m150_snd", "m150_snd"), ("m200_snd", "m200_snd"), ("m250_snd", "m250_snd"),
        ("fr100_snd", "fr100_snd"), ("off50_snd", "off50_snd"), ("off100_snd", "off100_snd"),
        ("off50_given_on", "off50_given_on"), ("off50_agnostic_f1", "off50_agnostic_f1"),
        ("off50_err_signed_med_ms", "off50_err_signed_med_ms"), ("off50_err_abs_med_ms", "off50_err_abs_med_ms"),
        ("lag50_signed_med_ms", "lag50_signed_med_ms"), ("lag100_sgn_p50_ms", "lag100_sgn_p50_ms"),
        ("lag250_sgn_p90_ms", "lag250_sgn_p90_ms"),
        ("total_tp50", "total_tp50_snd"), ("total_pred", "total_pred"), ("total_gt", "total_gt"),
        ("micro_r_snd", "micro_r_snd"), ("micro_p_snd", "micro_p_snd"),
        ("density_micro", "density_micro"), ("density_macro", "density_macro"),
        ("track_f1_snd", "track_f1_snd"), ("id_switches_snd", "id_switches_snd"),
    ):
        if fk_src in p0_g6:
            g06_agg[fk_dst] = p0_g6[fk_src]

    all_agg = _agg_ta_rows(tb_rows)
    prior_agg = _agg_ta_rows(prior_rows)

    g06_slice_pred: Dict[str, List[Dict[str, Any]]] = {
        "2trk": [r for r in g06_rows if r["n_tracks"] == 2],
        "3trk": [r for r in g06_rows if r["n_tracks"] == 3],
        "4trk": [r for r in g06_rows if r["n_tracks"] == 4],
        "env_C_S": [r for r in g06_rows if r["env"] == "C_S"],
        "env_C_L": [r for r in g06_rows if r["env"] == "C_L"],
        "env_Sl_L": [r for r in g06_rows if r["env"] == "Sl_L"],
        "crisp_rel80_T": [r for r in g06_rows if r["is_crisp_release"] is True],
        "crisp_rel80_F": [r for r in g06_rows if r["is_crisp_release"] is False],
        "tight_pan": [r for r in g06_rows if r["is_tight_pan"] is True],
        "wide_pan": [r for r in g06_rows if r["is_tight_pan"] is False],
    }
    g06_slices_out: Dict[str, Any] = {}
    for sk in G06_18_SLICE_KEYS:
        sa = _agg_ta_rows(g06_slice_pred[sk])
        p0s = sc_g6["g06_tb_slices"].get(sk, {})
        for fk_dst, fk_src in (
            ("m50_snd", "m50_snd"), ("m250_snd", "m250_snd"), ("fr100_snd", "fr100_snd"),
            ("off50_snd", "off50_snd"), ("off100_snd", "off100_snd"),
            ("density_micro", "density_micro"), ("total_tp50", "total_tp50_snd"),
            ("total_pred", "total_pred"), ("total_gt", "total_gt"),
        ):
            if fk_src in p0s:
                sa[fk_dst] = p0s[fk_src]
        g06_slices_out[sk] = sa

    by_suite: Dict[str, Any] = {}
    s_means: List[float] = []
    for ss in ("G01", "G02", "G03", "G04", "G05", "G06"):
        srows = [r for r in tb_rows if r["suite_short"] == ss]
        sagg = _agg_ta_rows(srows) if ss != "G06" else g06_agg
        by_suite[ss] = {
            k: sagg[k] for k in ("m50_snd", "off50_snd", "fr100_snd", "total_tp50", "total_pred", "total_gt", "density_micro", "n")
        }
        s_means.append(float(np.mean([r["m50_raw_f"] for r in srows])))

    dur_map = (("le100", "le_100"), ("100_250", "d100_250"), ("250_600", "d250_600"), ("gt600", "gt_600"))
    d_tot = {dst: [0, 0] for _, dst in dur_map}
    wm_diffs: List[float] = []
    for r in tb_rows:
        dc = r["dur_counts"]
        for src, dst in dur_map:
            if src in dc:
                d_tot[dst][0] += int(dc[src][0])
                d_tot[dst][1] += int(dc[src][1])
        if dc.get("le100", [0, 0])[1] >= 5 and dc.get("gt600", [0, 0])[1] >= 5:
            wm_diffs.append((dc["gt600"][0] / dc["gt600"][1]) - (dc["le100"][0] / dc["le100"][1]))
    dur_strata_out = {
        dst: {
            "tp50": int(v[0]),
            "fn50": int(max(0, v[1] - v[0])),
            "n": int(v[1]),
            "r": round(v[0] / v[1], 4) if v[1] > 0 else None,
        }
        for dst, v in d_tot.items()
    }

    p0_per_g6 = {str(r["arrangement_id"]): r for r in sc_g6["g06_tb_per_item"]}
    per_item_g06: Dict[str, Any] = {}
    for r in sorted(g06_rows, key=lambda x: x["eid"]):
        mid = r["eid"]
        p0r = p0_per_g6[mid]
        per_item_g06[mid] = {
            "m50_snd": p0r["m50_snd"],
            "m250_snd": p0r["m250_snd"],
            "fr100_snd": p0r["fr100_snd"],
            "off50_snd": p0r["off50_snd"],
            "off50_err_signed_med_ms": p0r["off50_err_signed_med_ms"],
            "n_pred": int(p0r["n_pred"]),
            "n_gt": int(p0r["n_gt"]),
            "tp50": int(p0r["m50_snd_tp"]),
            "max_pred_poly": int(r["max_pred_poly"]),
            "mean_pred_poly": round(float(r["mean_pred_poly"]), 4),
        }

    tb_out: Dict[str, Any] = {
        "all_60": all_agg,
        "prior_42": prior_agg,
        "g06_18": g06_agg,
        "g06_18_slices": g06_slices_out,
        "by_suite": by_suite,
        "macro6_m50_snd": round(float(np.mean(s_means)), 4),
        "dur_strata_all60": dur_strata_out,
        "within_mix_gt600_minus_le100": {
            "m_mixes": len(wm_diffs),
            "mean": round(float(np.mean(wm_diffs)), 4) if wm_diffs else None,
        },
        "per_item_g06": per_item_g06,
    }

    ta_by_eid = {str(r["excerpt_id"]): r for r in sc_g6["g06_ta_all_rows"]}
    m706_tp = int(ta_by_eid["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]["m50_tp"])
    # `#906 [M-R2-N6]`: sum top-level `oct_halluc_ev` + nested `fp_decomp.{fifth_twelfth_fp, other_fp}` (no double-count of `oct_fp`)
    oct3_fp = 0
    for oid in OCT_CTRL_3:
        ex = ta_by_eid[oid]["extra"]
        fpd = ex.get("fp_decomp", {})
        oct3_fp += int(ex.get("oct_halluc_ev", 0)) + int(fpd.get("fifth_twelfth_fp", 0)) + int(fpd.get("other_fp", 0))
    b_counts = sc_g6["bloom_pair_m8_06_m9_12"]["counts"]
    bloom_m806 = int(b_counts["M8_06_ctrl_dry_fm_harm_bloom_no_oct"])
    bloom_m912 = int(b_counts["M9_12_ctrl_m8_06_shift_p1"])
    m910_ex = ta_by_eid["M9_10_ctrl_wet_fm_bloom_no_oct"]["extra"]
    bloom_m910 = int(m910_ex["oct_halluc_ev"]) + int(m910_ex["twelfth_halluc_ev"])
    r06_sh = sc_g6["r0_06_multishift"]["shifts"]
    rest_d = sc_g6["g06_ta_rest"]
    r0_inv = sc_g6["r0_scale_inv_g06"]

    ctrl_out: Dict[str, Any] = {
        "digital_silence_ev": int(dig_sil_ev),
        "ta10": float(sc_g6["g06_ta_macro_10"]),
        "rest_dedicated_fp": int(rest_d["dedicated_trap_fp"]),
        "rest_mixed_dedup_fp": int(rest_d["mixed_reverb_dedup_fp"]),
        "rest_total_raw_fp": int(rest_d["total_raw_fp"]),
        "sweep_rest_fp": int(sc_g6["reverb_sweep"]["rest_fp"]),
        "m7_06_tp": m706_tp,
        "oct_ctrl_3_fp_ev": int(oct3_fp),
        "bloom_m8_06": bloom_m806,
        "bloom_m9_12": bloom_m912,
        "bloom_max": int(max(bloom_m806, bloom_m912)),
        "bloom_m9_10": bloom_m910,
        "r0_06_max_clack_ev": int(sc_g6["r0_06_multishift"]["max_clack_ev"]),
        "r0_06_max_trem_ev": int(sc_g6["r0_06_multishift"]["max_trem_ev"]),
        "r0_06_trem_ev": int(r06_sh["R0_06_trap_clack_and_tremolo"]["trem_ev"]),
        "m8_07_trem_ev": int(r06_sh["M8_07_ctrl_r0_06_multishift_p1"]["trem_ev"]),
        "m8_08_trem_ev": int(r06_sh["M8_08_ctrl_r0_06_multishift_m2"]["trem_ev"]),
        "r0_scale_events_identical": bool(r0_inv.get("events_identical", False)),
        "r0_scale_max_dt_on": r0_inv.get("max_dt_on"),
        "r0_scale_max_dt_off": r0_inv.get("max_dt_off"),
        "lr_swap_n_event_diffs": int(swap_diff_tot),
        "nonpos_dur": int(tot_nonpos),
        "same_pitch_overlaps": int(tot_ov),
        "short_lt_40ms": int(tot_short),
        "tracker_diag": {
            "n_dc_bt_fire": int(n_dc_fire),
            "n_dc_bt_skip_rise": int(n_dc_sr),
            "n_dc_bt_skip_steep": int(n_dc_ss),
            "median_pullback_ms": round(float(np.median(pullbacks_all)), 2) if (n_dc_fire > 0 and pullbacks_all) else None,
            "n_ckpt_calls": int(n_ckpt_c),
            "n_ckpt_closes": int(n_ckpt_cl),
            "n_hinge_fires": int(n_hinge),
            "n_slope120_closes": int(n_s120),
        },
    }
    return tb_out, ctrl_out, tb_raw_maps, int(tot_hits)


def _score_tb_pred_map_compact(
    pred_by_mid: Mapping[str, Sequence[Sequence[int]]],
    meta_s1: Mapping[str, Any], tb_mids: Sequence[str],
    sc_mids: Sequence[str],
) -> Dict[str, Any]:
    """Score counterfactual / `bypass_off` Track B predictions on `all_60`, `g06_18`, `G01_SC`."""
    f1_all: List[float] = []
    f1_g6: List[float] = []
    tot_tp = tot_fp = 0
    sub_sh = sub_unm = 0
    for mid in tb_mids:
        mm = meta_s1[mid]
        notes = mm["notes"]
        preds = pred_by_mid[mid]
        tp = fp = fn = 0
        for ci, tc in enumerate(mm["clusters"]):
            tcf = float(tc)
            act = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
            gs = {int(n["pitch_snd"]) for n in act if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            sh_sub: Set[int] = set()
            for n in act:
                kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                if 12 <= ks < 21:
                    sh_sub.add(ks)
                if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                    sh_sub.add(kp - 12)
                elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                    sh_sub.add(kp - 24)
            ps_pri: Set[int] = set()
            for p in {int(x) for x in preds[ci]}:
                if p < MIDI_LO_88:
                    if p in sh_sub:
                        sub_sh += 1
                    else:
                        sub_unm += 1
                        ps_pri.add(p)
                else:
                    ps_pri.add(p)
            tp += len(ps_pri & gs)
            fp += len(ps_pri - gs)
            fn += len(gs - ps_pri)
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        f1_all.append(f1)
        if mid.startswith("G06_TB::"):
            f1_g6.append(f1)
        tot_tp += tp
        tot_fp += fp

    sc_bad: List[str] = []
    for mid in sc_mids:
        mm = meta_s1[mid]
        gt_p = {int(n["pitch_snd"]) for n in mm["notes"]}
        ps = set(pred_by_mid[mid][0]) if pred_by_mid[mid] else set()
        if ps - gt_p:
            sc_bad.append(_prefix2(mm["eid"]))
    mf_all = float(np.mean(f1_all)) if f1_all else 0.0
    mf_g6 = float(np.mean(f1_g6)) if f1_g6 else 0.0
    return {
        "all_60_macro_f1": round(mf_all, 4),
        "all_60_macro_f1_6dp": round(mf_all, 6),
        "g06_18_macro_f1": round(mf_g6, 4),
        "total_tp": int(tot_tp),
        "total_fp": int(tot_fp),
        "g01_sc_fp_cnt_18": len(sc_bad),
        "bad_prefixes": sorted(sc_bad),
        "sub_a0_unmatched_fp": int(sub_unm),
        "sub_a0_shadow_hits": int(sub_sh),
    }


def _score_m911_sub_a0(preds: Sequence[Sequence[int]], mm: Mapping[str, Any]) -> Tuple[int, float]:
    notes = mm["notes"]
    clusters = mm["clusters"]
    cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
    sub_tp = sub_tot = 0
    for n in notes:
        ks = int(n["pitch_snd"])
        if 16 <= ks <= 20:
            sub_tot += 1
            ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"])))) if len(cl_arr) > 0 else 0
            if len(preds) > ci_n and ks in preds[ci_n]:
                sub_tp += 1
    return int(sub_tp), round(sub_tp / max(sub_tot, 1), 4)


def _project_track_b_tb(raw_tb: Mapping[str, Any]) -> Dict[str, Any]:
    """Project `ev_s1r._score_tb_arm_s1r` to exact `v1.1 L177` schema (omit `sub_low_21_59`)."""
    sp_keys = ("macro_f1", "macro_f1_6dp", "micro_f1", "micro_p", "micro_r", "oct_f1_21_108", "oct_f1_12_108", "tp", "fp", "fn", "n", "n_pred")
    reg_out = {rk: dict(raw_tb["register"][rk]) for rk, _, _ in REG_BOUNDS_4}
    return {
        "all_60": {k: raw_tb["all_60"][k] for k in sp_keys},
        "prior_42": {k: raw_tb["prior_42"][k] for k in sp_keys},
        "g06_18": {k: raw_tb["g06_18"][k] for k in sp_keys},
        "register": reg_out,
        "n_sub_a0_unmatched_fp": int(raw_tb["n_sub_a0_unmatched_fp"]),
        "n_sub_a0_shadow_hits": int(raw_tb["n_sub_a0_shadow_hits"]),
        "within_mix_gt600_minus_le100": dict(raw_tb["within_mix_gt600_minus_le100"]),
        "macro6": raw_tb["macro6"],
    }


def _project_track_b_ctrl(
    raw_c: Mapping[str, Any], r0_val: float, r0_nd: int, sw_val: float, sw_nd: int,
) -> Dict[str, Any]:
    """Project `ev_s1r._score_ta_controls_arm_s1r` to exact `v1.1 L181` schema (`bad_prefixes`)."""
    gsc = raw_c["g01_sync_ctrl"]
    m9 = raw_c["m9_11"]
    return {
        "digital_silence_rest_fp": int(raw_c["digital_silence_rest_fp"]),
        "digital_silence_manifest_rest_fp": int(raw_c["digital_silence_manifest_rest_fp"]),
        "r0_03_04_reverb_tail_rest_fp": int(raw_c["r0_03_04_reverb_tail_rest_fp"]),
        "r0_03_04_reverb_tail_rising_fp": int(raw_c["r0_03_04_reverb_tail_rising_fp"]),
        "r0_03_04_sub_a0_rest_fp": int(raw_c["r0_03_04_sub_a0_rest_fp"]),
        "sw_reverb_tail_rest_fp": int(raw_c["sw_reverb_tail_rest_fp"]),
        "oct_ctrl_3_frames": int(raw_c["oct_ctrl_3_frames"]),
        "oct_ctrl_3_p12_24": int(raw_c["oct_ctrl_3_p12_24"]),
        "oct_ctrl_3_pm12_24": int(raw_c["oct_ctrl_3_pm12_24"]),
        "oct_ctrl_3_p12_19_24": int(raw_c["oct_ctrl_3_p12_19_24"]),
        "oct_ctrl_3_gt_fp_hit": int(raw_c["oct_ctrl_3_gt_fp_hit"]),
        "ctrl_6_total_p12_19_24": int(raw_c["ctrl_6_total_p12_19_24"]),
        "m8_06_p12_19_24": int(raw_c["m8_06_p12_19_24"]),
        "m9_10_p12_19_24": int(raw_c["m9_10_p12_19_24"]),
        "m9_12_p12_19_24": int(raw_c["m9_12_p12_19_24"]),
        "max_m806_m912": int(raw_c["max_m806_m912"]),
        "g01_sync_ctrl": {
            "fp_cnt_18": int(gsc["fp_cnt_18"]),
            "fp_cnt_a5_4": int(gsc["fp_cnt_a5_4"]),
            "bad_prefixes": sorted(_prefix2(x) for x in gsc["bad_ids"]),
        },
        "m9_11": {
            "sub_a0_16_20_rec": float(m9["sub_a0_16_20_rec"]),
            "sub_a0_16_20_tp": int(m9["sub_a0_16_20_tp"]),
            "n_sub_a0_unmatched_fp": int(m9["n_sub_a0_unmatched_fp"]),
        },
        "r0_scale_invariance": float(r0_val),
        "r0_scale_n_diffs": int(r0_nd),
        "lr_swap_invariance": float(sw_val),
        "lr_swap_n_set_diffs": int(sw_nd),
    }


def _build_cal_pack(
    br: Path, obs_g5s3: Any, ev6: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
    s3_par = {k: par_raw[k] for k in par_raw if k not in ("g04_s3", "g05_s1", "g05_s2")}
    par_full = dict(par_raw)
    par_full["g05_s3"] = obs_g5s3
    par_b = dict(s3_par)
    par_b["g04_s3"] = par_raw["g04_s3"]
    ev6.build_and_assert_b3_cfgs(par_raw["g04_s3"], s3_par)
    cals_g3 = par_raw["g03_s2"].build_calibrations(s3_par)
    cal48_g4 = par_raw["g04_s3"].calibrate_g04s3_zero_shot(
        par_raw["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par)
    )
    cal441_g4 = par_raw["g04_s3"].calibrate_g04s3_zero_shot(
        par_raw["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par)
    )
    return {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}, s3_par, par_full, par_b


def _check_parity_dict(anchor: Mapping[str, Any], got: Mapping[str, Any]) -> Dict[str, Any]:
    diffs: Dict[str, Any] = {}
    for k, av in anchor.items():
        gv = got.get(k)
        if gv != av:
            diffs[k] = {"anchor": av, "got": gv}
    cnt_keys = [k for k, v in anchor.items() if type(v) is int]
    flt_keys = [k for k, v in anchor.items() if isinstance(v, float)]
    exact_cnt = all(got.get(k) == anchor[k] for k in cnt_keys)
    exact_4dp = all(
        (got.get(k) is not None and round(float(got[k]), 4) == round(float(anchor[k]), 4))
        for k in flt_keys
    )
    return {
        "exact": bool(len(diffs) == 0),
        "exact_counts": bool(exact_cnt),
        "exact_4dp": bool(exact_4dp),
        "anchor": dict(anchor),
        "got": {k: got.get(k) for k in anchor},
        "diffs": diffs,
    }


# =============================================================================
# 6. Mandatory `--selftest` (`ST-1..ST-8`, 0 real audio, 0 `board.json`, 0 `run_s2/`)
# =============================================================================
def _mk_synth_tone(t: np.ndarray, sr: int, f0: float, nh: int = 8, roll: float = 1.1, ph: float = 0.0) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    for h in range(1, nh + 1):
        if h * f0 >= 0.48 * sr:
            break
        out += (1.0 / (float(h) ** roll)) * np.sin(2.0 * math.pi * h * f0 * t + ph * h)
    return out


def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest MUST NOT run with -O!"
    t0 = time.perf_counter()
    s2d = br / "studies/G06_S2_dual_clock"
    run_dir_existed = (s2d / "run_s2").exists()
    board_p = br.parents[1] / "coordination/board.json"
    board_sha_pre = sha256_file(board_p) if board_p.is_file() else None

    # Pre-check (custody, AST, LF, 0 at-signs, 4-tree __pycache__, 78 SHAs, 21-event hook, seal negatives, stats)
    for mp_p in (self_p, s2d / "g06_s2_observer.py", s2d / "g06_s2_rc_gates.py"):
        raw = mp_p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"LF fail: {mp_p.name}"
        assert b"\x40" not in raw, f"Literal at-sign in {mp_p.name}"
        txt = raw.decode("utf-8")
        lo = txt.lower()
        for tok in _FORB_SUBSTRS + (_FORB_KEY_SL,):
            assert tok not in lo, f"Forbidden token {tok!r} in {mp_p.name}"
        tr = ast.parse(txt)
        te = [
            n.lineno for i, n in enumerate(tr.body)
            if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
        ]
        assert te == [], f"Top-level expr in {mp_p.name}: {te}"
    _assert_no_pycache_4trees(br)

    # Verify `out_res.mkdir` strictly follows `board.json` CPU check inside `main()` (`[C-S2-R-N1]`)
    self_src = self_p.read_text(encoding="utf-8")
    main_src = self_src[self_src.index("\ndef main()"):]
    idx_cpu = main_src.index("board.json cpu slot already occupied")
    idx_mk = main_src.index("out_res.mkdir(parents=True, exist_ok=True)")
    assert idx_mk > idx_cpu, "out_res.mkdir MUST come strictly after board.json cpu check in main()!"

    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    for k, exp in exp_shas.items():
        got = sha256_file(tracked[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    assert sha256_file(tracked["g06_s2_observer"]) == OBSERVER_SHA, "g06_s2_observer SHA drift!"
    assert sha256_file(tracked["g06_s2_rc_gates"]) == RC_GATES_SHA, "g06_s2_rc_gates SHA drift!"
    bd_st = _partition_sha_breakdown(list(tracked.keys()), set())
    assert sum(bd_st.values()) == len(tracked) == 81 and bd_st["self_and_modules"] == 3 and bd_st["seals"] == 16 and bd_st["manifests"] == 4

    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    for bad_rc in (
        {"blind_v6_queries_opened": True, "permanently_retired": False, "retries": 0, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": True, "retries": 0, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": []},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": {}},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": 123},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": "bad"},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": False, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": True, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 1, "file_sha256": ["a"]},
    ):
        try:
            _check_seal_receipt(bad_rc, "neg")
            raise RuntimeError(f"Bad seal accepted: {bad_rc}")
        except AssertionError:
            pass

    assert len(FS_AUDIT_EVENTS) == 21
    st_w = {"blocked": 0, "blocked_events": []}
    hk_w = _make_audit_hook("T_W", False, st_w)
    for ev, arg in (
        ("open", ("/x/blind_v6/a.wav", "rb")),
        ("os.listdir", ("/x/" + _PRIV_TOK,)),
        ("glob.glob/2", ("*.wav", False, "/x/blind_v6")),
        ("glob.iglob", ("/x/tier_b_blind_v5/*",)),
        ("os.fwalk", ("/x/AB-Lab",)),
        ("os.stat", ("/x/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",)),
        ("open", ("/x/benchmarks/g06/../blind_v6/tier_a_g06_blind_seal_receipt.json", "rb")),
    ):
        try:
            hk_w(ev, arg)
            raise RuntimeError(f"Hook missed {ev} {arg}")
        except PermissionError:
            pass
    # Main-process hook with `allow_public_receipts=True` and `branch_prefix` (`[C-S2-R-N3]`)
    st_m = {"blocked": 0, "blocked_events": []}
    hk_m = _make_audit_hook("T_M", True, st_m, branch_prefix="/x/branch")
    hk_m("open", ("/x/branch/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "rb"))
    assert st_m["blocked"] == 0
    for ev, arg in (
        ("open", ("/x/branch/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "wb")),
        ("open", ("/x/branch_evil/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "rb")),
        ("open", ("/x/branch/benchmarks/g06/../blind_v6/tier_a_g06_blind_seal_receipt.json", "rb")),
    ):
        try:
            hk_m(ev, arg)
            raise RuntimeError(f"Main hook missed {ev} {arg}")
        except PermissionError:
            pass
    for bad_od in (br / "studies/G06_S1R_matched_res/run_x", s2d / "blind_out"):
        try:
            _validate_out_dir(br, bad_od)
            raise RuntimeError(f"Bad out-dir accepted: {bad_od}")
        except ValueError:
            pass

    # `sd == 0` stats corner checks (`#906 [M-R2-N3]`) & `_parse_track_id_int`
    ps_z = _paired_summary_s2(np.zeros(10, dtype=np.float64), seed=1, n_boot=200)
    assert ps_z["p1_t"] == 1.0 and ps_z["p1_t_sci"] == "1.000e+00" and ps_z["d_z"] == 0.0 and ps_z["boot_ci95"] == [0.0, 0.0] and ps_z["p2_wilc"] == 1.0
    ps_cp = _paired_summary_s2(np.full(10, 0.05, dtype=np.float64), seed=1, n_boot=200)
    assert ps_cp["p1_t"] == 0.0 and ps_cp["p1_t_sci"] == "0.000e+00" and ps_cp["d_z"] is None and ps_cp["boot_ci95"] == [0.05, 0.05]
    ps_cn = _paired_summary_s2(np.full(10, -0.05, dtype=np.float64), seed=1, n_boot=200)
    assert ps_cn["p1_t"] == 1.0 and ps_cn["p1_t_sci"] == "1.000e+00" and ps_cn["d_z"] is None and ps_cn["boot_ci95"] == [-0.05, -0.05]
    assert _parse_track_id_int("track_1") == 1 and _parse_track_id_int("track_12") == 12 and _parse_track_id_int(3) == 3
    print(f"[PASS 0] Custody, AST, LF, at=0, 4-tree pycache=0, 78+3 SHAs disjoint {bd_st}, 11 neg seals, 21-ev hook, sd=0 stats")

    ev4 = load_mod("eval_g04_dev_st", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"])
    ev1 = load_mod("eval_g06_s1_st", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
    ev_s1r = load_mod("eval_g06_s1r_st", tracked["eval_g06_s1r"], exp_shas["eval_g06_s1r"])
    fe = load_mod("g06_s1_frontend_st", tracked["g06_s1_frontend"], exp_shas["g06_s1_frontend"])
    sv = load_mod("g06_s1_solvers_st", tracked["g06_s1_solvers"], exp_shas["g06_s1_solvers"])
    fr = load_mod("g06_s1r_frontend_st", tracked["g06_s1r_frontend"], exp_shas["g06_s1r_frontend"])
    srm = load_mod("g06_s1r_solvers_st", tracked["g06_s1r_solvers"], exp_shas["g06_s1r_solvers"])
    obs_g5s3 = load_mod("g05_s3_st", tracked["G05_S3"], exp_shas["G05_S3"])
    obs = load_mod("g06_s2_observer_st", tracked["g06_s2_observer"], OBSERVER_SHA)
    rcg = load_mod("g06_s2_rc_gates_st", tracked["g06_s2_rc_gates"], RC_GATES_SHA)

    cal_pack, s3_par, par_full, par_b = _build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s3b_m, g04_s3, g05_s2 = par_full["b1"], par_full["s1b"], par_full["s3b"], par_full["g04_s3"], par_full["g05_s2"]
    fs_ref = float(b1_m.FS_REF)
    n_b = int(b1_m.N_B)
    b3_cfgs_by_mp = {mp_v: obs.make_g06s2_b3_cfgs(ev6, g04_s3, s3_par, max_poly=mp_v) for mp_v in (8, 12, 16)}
    s2b_up6 = obs.make_g06s2_s2b_ref_cfgs(obs_g5s3, par_full)
    cfgs_b = (b3_cfgs_by_mp[8][2], b3_cfgs_by_mp[8][4])

    banks_by_sr: Dict[int, Dict[str, Any]] = {}
    for sr in (44100, 48000):
        b1_b = par_full["s3a"].MultiResParsevalBankS3(sr=sr)
        s3_b = fr.S3SCMMatchedBank(sr=sr, b1_mod=b1_m, b1_bank=b1_b, fe_mod=fe)
        geom = sv.CombGeometry(sr=sr, bank10=s3_b)
        span_b = rcg.MatchedWindowSpanBank(s3_b, fr, fe, sv)
        banks_by_sr[sr] = {"b1": b1_b, "s3_bank": s3_b, "geom": geom, "span_bank": span_b}

    # [PASS 1] ST-1: Baseline, Reference & Single-Pass STFT Parity (44.1 & 48 kHz)
    s2_par = {k: par_full[k] for k in par_full if k not in ("g05_s2", "g05_s3")}
    for sr in (44100, 48000):
        dur = 1.6
        t = np.arange(int(round(dur * sr)), dtype=np.float64) / float(sr)
        env = np.clip((t - 0.10) / 0.015, 0.0, 1.0) * np.clip((1.10 - t) / 0.08, 0.0, 1.0)
        s48 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(48)), 7, 1.1) * env
        s55 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(55)), 7, 1.1, 0.4) * env
        s64 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(64)), 6, 1.2, 0.8) * env
        w = np.column_stack([0.8 * s48 + 0.5 * s55 + 0.25 * s64, 0.3 * s48 + 0.5 * s55 + 0.85 * s64]) * (0.10 * fs_ref)
        cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
        b1_b = banks_by_sr[sr]["b1"]
        s3_b = banks_by_sr[sr]["s3_bank"]
        geom = banks_by_sr[sr]["geom"]
        fe_t = s1b_m.extract_bloch6_temporal_front_end(b1_b, w, hop_s=0.020)
        fe10_t = s3b_m.extract_10ms_stereo_front_end(b1_b, w, b1_m._bloch6_from_z, n_b, hop_s=0.010)
        s3b_8, g4_8, s2_8, s3_8, _ = b3_cfgs_by_mp[8]
        # (a) S2-0 direct & compiled default vs frozen g04_s3
        ev_ref, _, _ = g04_s3.run_g04s3_track(w, b1_b, cal_g4, s2_8, s3b_8, g4_8, s3_8, parents=s3_par, fe_in=fe_t, fe10_in=fe10_t, return_grid=False)
        ev_dir, _, _ = obs.run_g06s2_track(w, b1_b, cal_g4, "S2-0", s3_par, par_full, ev6, fe_in=fe_t, fe10_in=fe10_t, b3_cfgs_by_mp=b3_cfgs_by_mp)
        ev_cmp, _, _ = obs.run_g06s2_track(w, b1_b, cal_g4, "S2-0", s3_par, par_full, ev6, fe_in=fe_t, fe10_in=fe10_t, b3_cfgs_by_mp=b3_cfgs_by_mp, use_compiled_for_default=True)
        assert _events_exact_equal(ev_ref, ev_dir, 0.0)[0], f"ST-1a direct diff at {sr}"
        assert _events_exact_equal(ev_ref, ev_cmp, 0.0)[0], f"ST-1a compiled diff at {sr}"
        # (b) S2-REF-S2B vs frozen g05_s2
        u_s3b, u_g4, u_s2, u_s3, u_s1, u_s2g = s2b_up6
        ev_s2b_r, _, _ = g05_s2.run_g05s2_track(w, b1_b, cal_g4, u_s2, u_s3b, u_g4, u_s3, u_s1, u_s2g, parents=s2_par, fe_in=fe_t, fe10_in=fe10_t, return_grid=False)
        ev_s2b_n, _, _ = obs.run_g06s2_track(w, b1_b, cal_g4, "S2-REF-S2B", s3_par, par_full, ev6, fe_in=fe_t, fe10_in=fe10_t, s2b_up6=s2b_up6)
        assert _events_exact_equal(ev_s2b_r, ev_s2b_n, 0.0)[0], f"ST-1b diff at {sr}"
        # (c),(d),(e) Single-pass STFT keep + S2-OL0 + S2-RC-REF exact 0.0
        c5 = fe.cluster_probe_centers(0.10, 1.10, dur, sr, 5)
        for rn in rcg.RES_ORDER:
            zl_r, zr_r, sc_r = b1_b._frame_stft_batch(w, c5, rn, win_bounds=None)
            zl_k, zr_k, sc_k = rcg.frame_stft_batch_keep(b1_b, w, c5, rn, win_bounds=None)
            nb = int(b1_b.nbins[rn])
            assert sc_r == sc_k and float(np.max(np.abs(zl_k[:, :nb] - zl_r))) == 0.0 and float(np.max(np.abs(zr_k[:, :nb] - zr_r))) == 0.0
        pr = float(fe.signal_power_ref(w))
        ex_o, f3_o, v6_o = s3_b.extract_cluster_both(w, c5, pr, win_bounds=None)
        ex_k, f3_k, v6_k, kst = rcg.extract_cluster_both_keep(s3_b, fr, w, c5, pr, win_bounds=None)
        assert float(np.max(np.abs(v6_k - v6_o))) == 0.0
        for ek in ("C_LL", "C_RR", "C_LR", "P_tot", "snr_sp_db"):
            assert float(np.max(np.abs(ex_k[ek] - ex_o[ek]))) == 0.0, f"ST-1e {ek}"
        assert np.array_equal(ex_k["is_pk"], ex_o["is_pk"])
        frs0 = ev4._extract_oracle_frames(w, sr, [0.10], b1_b)
        sc0_ref = sv.solve_s1_0(frs0[0], cal_g4, g04_s3, cfgs_b[0], cfgs_b[1], par_b)
        rc_fix = srm.solve_s1r_c_var(ex_o, geom, fe, sv, True, True, True)
        bs0 = srm.build_s1r0_mvdr_base(sc0_ref, ex_o, geom, sv)
        sc_rc_ref = srm.solve_s1r_rc(sc0_ref, rc_fix, ex_o, bs0, fe, sv)
        rb = _eval_wav_track_b(w, sr, dur, [0.10], [], False, banks_by_sr[sr], cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg)
        assert float(np.max(np.abs(rb["scores"]["S2-OL0"][0] - sc0_ref))) == 0.0, f"ST-1c diff at {sr}"
        assert float(np.max(np.abs(rb["scores"]["S2-RC-REF"][0] - sc_rc_ref))) == 0.0, f"ST-1d diff at {sr}"
        # (f) S2-T6 preserves onset times & counts and actually fires Hinge-Off mod (`[Mu-R-N4]`)
        ev_t6, _, dg_t6 = obs.run_g06s2_track(w, b1_b, cal_g4, "S2-T6", s3_par, par_full, ev6, fe_in=fe_t, fe10_in=fe10_t, b3_cfgs_by_mp=b3_cfgs_by_mp)
        assert len(ev_t6) == len(ev_ref) and sorted((int(e["pitch_midi"]), float(e["onset_s"])) for e in ev_t6) == sorted((int(e["pitch_midi"]), float(e["onset_s"])) for e in ev_ref)
        assert int(dg_t6.get("tracker", {}).get("n_a2_hinge_fire", 0)) >= 1, f"ST-1f S2-T6 did not fire hinge at {sr}"
        for ea, eb in zip(sorted(ev_t6, key=lambda x: (int(x["pitch_midi"]), float(x["onset_s"]))), sorted(ev_ref, key=lambda x: (int(x["pitch_midi"]), float(x["onset_s"])))):
            assert float(ea["offset_s"]) <= float(eb["offset_s"]) + 1e-12
    # (g) S2-T8 exact union
    assert obs.S2_T8_CFG == obs.G06S2Config(max_poly_override=12, use_dr_relax=True, use_dc_onset_bt=True, use_fast_ckpt=True, use_hinge_mod_standalone=True, use_online_slope_rel=True)
    assert obs.S2_T8_CFG == obs.S2_ALL_CFG and obs.S2_0_CFG.is_default_b3()
    print("[PASS 1] ST-1(a-g): B3, S2-REF-S2B, S2-OL0, S2-RC-REF, single-pass STFT (0.0 diff), S2-T6 onsets, S2-T8 union")

    # [PASS 2] ST-2: `S2-T1/T2` `max_poly` & `proxy_cache` isolation (`48 kHz`)
    sr = 48000
    dur = 0.8
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / float(sr)
    env = np.clip((t - 0.10) / 0.015, 0.0, 1.0) * np.clip((0.70 - t) / 0.03, 0.0, 1.0)
    # 10 non-colliding simultaneous pitches across stereo field (`S2-0=8`, `T1/T2=9`)
    pitches_10 = (41, 44, 47, 51, 54, 58, 61, 65, 68, 72)
    w10 = np.zeros((len(t), 2), dtype=np.float64)
    for idx_p, kp in enumerate(pitches_10):
        pan = -0.9 + 1.8 * (idx_p / 9.0)
        sg = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(kp)), 3, 1.5, 0.37 * idx_p) * env
        w10[:, 0] += math.cos(0.25 * math.pi * (1.0 + pan)) * sg
        w10[:, 1] += math.sin(0.25 * math.pi * (1.0 + pan)) * sg
    w10 *= (0.04 * fs_ref)
    b1_48 = banks_by_sr[48000]["b1"]
    fe10_20 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w10, hop_s=0.020)
    fe10_10 = s3b_m.extract_10ms_stereo_front_end(b1_48, w10, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    pc_iso: Dict[bytes, Any] = {}
    max_p_by_arm: Dict[str, int] = {}
    for a in ("S2-0", "S2-T1", "S2-T2"):
        ev_u, _, _ = obs.run_g06s2_track(w10, b1_48, cal_pack["cal48_g4"], a, s3_par, par_full, ev6, fe_in=fe10_20, fe10_in=fe10_10, proxy_cache=None, b3_cfgs_by_mp=b3_cfgs_by_mp)
        ev_c, _, _ = obs.run_g06s2_track(w10, b1_48, cal_pack["cal48_g4"], a, s3_par, par_full, ev6, fe_in=fe10_20, fe10_in=fe10_10, proxy_cache=pc_iso, b3_cfgs_by_mp=b3_cfgs_by_mp)
        ev_c2, _, dg_c2 = obs.run_g06s2_track(w10, b1_48, cal_pack["cal48_g4"], a, s3_par, par_full, ev6, fe_in=fe10_20, fe10_in=fe10_10, proxy_cache=pc_iso, b3_cfgs_by_mp=b3_cfgs_by_mp)
        assert _events_exact_equal(ev_u, ev_c, 0.0)[0] and _events_exact_equal(ev_u, ev_c2, 0.0)[0], f"ST-2 cache mismatch {a}"
        assert int(dg_c2.get("proxy", {}).get("n_proxy_cache_hits", 0)) > 0, f"ST-2 cache unused on repeat {a}"
        max_p_by_arm[a] = compute_poly_stats_20ms(ev_u, dur)[1]
    assert max_p_by_arm["S2-0"] <= 8, f"ST-2 S2-0 exceeded 8: {max_p_by_arm}"
    assert max_p_by_arm["S2-T1"] > 8 and max_p_by_arm["S2-T2"] > 8, f"ST-2 T1/T2 did not exceed 8: {max_p_by_arm}"
    # Mismatched max_poly guard rejection
    s3b_8, g4_8, s2_8, _, _ = b3_cfgs_by_mp[8]
    s3b_12, _, s2_12, _, _ = b3_cfgs_by_mp[12]
    for fn_chk in (
        lambda: s3_par["g04_s2"].validate_dual_caller_guard(s3b_12, g4_8),
        lambda: g04_s3.validate_triple_caller_guard(s3b_8, g4_8, s2_12, s3_par["g04_s2"]),
    ):
        try:
            fn_chk()
            raise RuntimeError("Mismatched max_poly accepted!")
        except ValueError:
            pass
    print(f"[PASS 2] ST-2: max_poly S2-0={max_p_by_arm['S2-0']}<=8, T1={max_p_by_arm['S2-T1']}>8, T2={max_p_by_arm['S2-T2']}>8, guards reject, proxy_cache isolated")

    # [PASS 3] ST-3: `S2-T3` dynamic-range relaxation (`-27 dB` quiet note alongside `0 dB` triad)
    # Use `k = 85` (`C#6`) which shares zero `h = 1..4` harmonics with `(48, 52, 55)`, strictly inside plateau.
    amp_q = 10.0 ** (-27.0 / 20.0)
    env_l = np.clip((t - 0.08) / 0.01, 0.0, 1.0) * np.clip((0.72 - t) / 0.015, 0.0, 1.0)
    env_q = np.clip((t - 0.24) / 0.01, 0.0, 1.0) * np.clip((0.56 - t) / 0.01, 0.0, 1.0)
    w_loud = sum(_mk_synth_tone(t, sr, float(b1_m.midi_to_hz(kp)), 4, 1.5) for kp in (48, 52, 55)) * env_l
    w_quiet = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(85)), 4, 1.5, 0.7) * env_q * amp_q
    s2h = math.sqrt(0.5)
    w_dr = np.column_stack([s2h * w_loud + 0.995 * w_quiet, s2h * w_loud + 0.100 * w_quiet]) * (0.10 * fs_ref)
    fe_dr = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_dr, hop_s=0.020)
    fe10_dr = s3b_m.extract_10ms_stereo_front_end(b1_48, w_dr, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    _, _, dg_dr0 = obs.run_g06s2_track(w_dr, b1_48, cal_pack["cal48_g4"], "S2-0", s3_par, par_full, ev6, fe_in=fe_dr, fe10_in=fe10_dr, b3_cfgs_by_mp=b3_cfgs_by_mp, capture_cd_max=True)
    _, _, dg_dr3 = obs.run_g06s2_track(w_dr, b1_48, cal_pack["cal48_g4"], "S2-T3", s3_par, par_full, ev6, fe_in=fe_dr, fe10_in=fe10_dr, b3_cfgs_by_mp=b3_cfgs_by_mp, capture_cd_max=True)
    cd0_85 = float(dg_dr0["tracker"]["cd_key_col_max"][85 - 21])
    cd3_85 = float(dg_dr3["tracker"]["cd_key_col_max"][85 - 21])
    assert cd0_85 == 0.0 and cd3_85 > 0.0, f"ST-3 cd_key_mat mismatch: S2-0={cd0_85}, S2-T3={cd3_85}"
    ev_dr_z, _, _ = obs.run_g06s2_track(np.zeros((sr, 2), dtype=np.float64), b1_48, cal_pack["cal48_g4"], "S2-T3", s3_par, par_full, ev6, b3_cfgs_by_mp=b3_cfgs_by_mp)
    assert len(ev_dr_z) == 0, f"ST-3 digital silence events: {len(ev_dr_z)}"
    print(f"[PASS 3] ST-3: -27 dB quiet note cd_key_mat S2-0={cd0_85:.6f} -> S2-T3={cd3_85:.6e}, silence=0")

    # [PASS 4] ST-4(a-g): `S2-T4` dual-clock `10 ms` slow-rise onset backtracking
    t10 = np.arange(0, 200, dtype=np.float64) * 0.010 + 0.005  # 0.005..1.995
    # (a) 220 ms slow-attack ramp from -16 dB to 0 dB over [0.50, 0.72], t_det = 0.72 (`thr=-10 dB` at `0.5825 s` -> `137.5 ms` pullback)
    db_slow = np.where(t10 < 0.50, -16.0, np.where(t10 < 0.72, -16.0 + 16.0 * (t10 - 0.50) / 0.22, 0.0))
    dg_a: Dict[str, Any] = {"n_dc_bt_fire": 0, "dc_bt_pullback_ms": []}
    on_a = obs.estimate_dc_slow_rise_from_db(t10, db_slow, t_det=0.72, prev_off=None, diag_out=dg_a)
    pb_a = 0.72 - on_a
    assert 0.080 < pb_a <= 0.260 and dg_a["n_dc_bt_fire"] == 1 and abs(dg_a["dc_bt_pullback_ms"][0] - pb_a * 1000.0) < 1e-6, f"ST-4a pb={pb_a}"
    # Flat-plateau guard (`E92-G7`)
    db_plat = np.where(t10 < 0.50, -30.0, np.where(t10 < 0.58, -30.0 + 24.0 * (t10 - 0.50) / 0.08, np.where(t10 < 0.68, -6.0, np.where(t10 < 0.76, -6.0 + 6.0 * (t10 - 0.68) / 0.08, 0.0))))
    on_pl = obs.estimate_dc_slow_rise_from_db(t10, db_plat, t_det=0.74, prev_off=None)
    assert math.isfinite(on_pl) and 0.0 <= on_pl <= 0.74
    # (b) Crisp 5 ms attack -> 0.0 ms shift
    db_crisp = np.where(t10 < 0.50, -30.0, 0.0)
    dg_b: Dict[str, Any] = {"n_dc_bt_skip_rise": 0, "n_dc_bt_skip_steep": 0, "n_dc_bt_fire": 0}
    on_b = obs.estimate_dc_slow_rise_from_db(t10, db_crisp, t_det=0.505, diag_out=dg_b)
    assert on_b == 0.505 and dg_b["n_dc_bt_fire"] == 0 and (dg_b["n_dc_bt_skip_rise"] + dg_b["n_dc_bt_skip_steep"]) == 1
    # (b2) Slow rise with a `>= 4.5 dB` crisp step explicitly exercises `n_dc_bt_skip_steep == 1` (`[A-C-N5]`)
    db_stp = np.where(t10 < 0.50, -20.0, np.where(t10 < 0.60, -18.0 + 4.0 * (t10 - 0.50) / 0.10, np.where(t10 < 0.62, -6.0, 0.0)))
    dg_b2: Dict[str, Any] = {"n_dc_bt_skip_rise": 0, "n_dc_bt_skip_steep": 0, "n_dc_bt_fire": 0}
    on_b2 = obs.estimate_dc_slow_rise_from_db(t10, db_stp, t_det=0.635, diag_out=dg_b2)
    assert on_b2 == 0.635 and dg_b2["n_dc_bt_fire"] == 0 and dg_b2["n_dc_bt_skip_steep"] == 1, f"ST-4b2: {dg_b2}"
    # (c) Negative test: `anchor_onset_10ms_flagged` crisp hit returns `did_fallback=False` (incl. `tau_50 == t_det`)
    anc_fn = obs.get_anchor_onset_10ms_flagged(s3b_m)
    w_cr = np.zeros((sr, 2), dtype=np.float64)
    tc = np.arange(sr, dtype=np.float64) / float(sr)
    ec = np.where(tc >= 0.40, np.minimum(1.0, (tc - 0.40) / 0.005), 0.0)
    sc_c = _mk_synth_tone(tc, sr, float(b1_m.midi_to_hz(72)), 5, 1.0) * ec * (0.15 * fs_ref)
    w_cr[:, 0] = sc_c; w_cr[:, 1] = sc_c
    fe10_cr = s3b_m.extract_10ms_stereo_front_end(b1_48, w_cr, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    kh10 = {72: [int(b) for b in b1_48.key_h_band[72 - 21, :10] if int(b) >= 0]}
    kh6 = {72: kh10[72][:6]}
    w_h = np.zeros(n_b, dtype=np.float64); w_h[kh6[72]] = 1.0 / len(kh6[72])
    on_c1, fb_c1 = anc_fn(
        k_new=72, t_det=0.42, t_next_s=0.90, dur_s=1.0, pol_unit=np.array([0.5, 0.5, 0, 0, 0, 0], dtype=np.float64),
        w_h=w_h, fe10=fe10_cr, key_h10=kh10, key_h6=kh6,
        res_idx_short_set={int(x) for x in b1_48.res_idx["short"]}, res_idx_mid_set={int(x) for x in b1_48.res_idx["mid"]},
        bmask_guard={}, active={}, finished_events=[], fl2=1e-12, w_lo=0.34, w_hi=0.46, w0_lo=0.30, is_restrike=False,
    )
    assert fb_c1 is False, f"ST-4c expected did_fallback=False on crisp note, got {fb_c1}"
    # Re-call with `t_det = on_c1` (so `tau_50 == t_det`) -> still `did_fallback=False`
    on_c2, fb_c2 = anc_fn(
        k_new=72, t_det=on_c1, t_next_s=0.90, dur_s=1.0, pol_unit=np.array([0.5, 0.5, 0, 0, 0, 0], dtype=np.float64),
        w_h=w_h, fe10=fe10_cr, key_h10=kh10, key_h6=kh6,
        res_idx_short_set={int(x) for x in b1_48.res_idx["short"]}, res_idx_mid_set={int(x) for x in b1_48.res_idx["mid"]},
        bmask_guard={}, active={}, finished_events=[], fl2=1e-12, w_lo=max(0.0, on_c1 - 0.08), w_hi=min(1.0, on_c1 + 0.04), w0_lo=max(0.0, on_c1 - 0.12), is_restrike=False,
    )
    assert fb_c2 is False and abs(on_c2 - on_c1) < 1e-12, f"ST-4c tau_50==t_det fail: {(on_c2, fb_c2)}"
    # Empty bands fallback -> `did_fallback=True`
    on_fb, fb_y = anc_fn(
        k_new=72, t_det=0.42, t_next_s=0.90, dur_s=1.0, pol_unit=np.array([0.5, 0.5, 0, 0, 0, 0], dtype=np.float64),
        w_h=w_h, fe10=fe10_cr, key_h10={72: []}, key_h6={72: []},
        res_idx_short_set=set(), res_idx_mid_set=set(), bmask_guard={}, active={}, finished_events=[],
        fl2=1e-12, w_lo=0.34, w_hi=0.46, w0_lo=0.30, is_restrike=False,
    )
    assert fb_y is True and on_fb == 0.42
    # (d) `prev_off + 0.010` clamp & `t_det < prev_off + 0.010`
    on_d1 = obs.estimate_dc_slow_rise_from_db(t10, db_slow, t_det=0.70, prev_off=0.60)
    assert on_d1 >= 0.610 - 1e-12 and on_d1 <= 0.70, f"ST-4d1 fail: {on_d1}"
    on_d2 = obs.estimate_dc_slow_rise_from_db(t10, db_slow, t_det=0.70, prev_off=0.75)
    assert abs(on_d2 - 0.760) < 1e-12, f"ST-4d2 fail: {on_d2}"
    # (e) `sub/low` `20 ms` interpolation fallback (`k = 40 < 60`)
    t20 = np.arange(0, 100, dtype=np.float64) * 0.020 + 0.010
    p_tot_20 = np.power(10.0, np.where(t20 < 0.50, -3.0, np.where(t20 < 0.74, -3.0 + 3.0 * (t20 - 0.50) / 0.24, 0.0)))[:, None]
    fe10_sub = {"times_10": t10, "P10_sh_L": np.zeros((200, 1)), "P10_sh_R": np.zeros((200, 1)), "P10_mid_L": np.zeros((200, 1)), "P10_mid_R": np.zeros((200, 1)), "floor_10_sh": 1e-12, "floor_10_mid": 1e-12}
    on_e = obs.estimate_dc_slow_rise_onset(40, 0.70, 0, fe10_sub, t20, p_tot_20, 1e-12, set(), set())
    assert math.isfinite(on_e) and 0.44 <= on_e <= 0.70, f"ST-4e fail: {on_e}"
    # (f) `db_10[i_det] <= thr_db` (`#905 [P-R2-N3]`: assert `t_det - 0.005 <= on_s <= t_det`)
    dg_f: Dict[str, Any] = {"n_dc_bt_fire": 0}
    on_f = obs.estimate_dc_slow_rise_from_db(t10, db_slow, t_det=0.56, diag_out=dg_f)  # db_10[i_det] ~ -12.0 <= thr_db = -10.0
    assert (0.56 - 0.005 - 1e-12) <= on_f <= 0.56 + 1e-12, f"ST-4f fail: {on_f}"
    # (g) `t_init_f = t_ref_f` immutable & `n_s50_snaps` excludes `S2-T4` fires (check compiled source)
    assert "t_init_f = t_ref_f" in obs._COMPILED_TRACK_S2_SRC
    assert "if not _did_fb:\n                        if abs(on_s - t_det) > 1e-4:\n                            diag[\"n_s50_snaps\"] += 1" in obs._COMPILED_TRACK_S2_SRC
    print(f"[PASS 4] ST-4(a-g): slow-rise pullback={pb_a*1000:.1f}ms, crisp=0, neg did_fallback=False, clamp, sub/low, thr_db, t_init_f")

    # [PASS 5] ST-5(a-e): `S2-T5` checkpoint & `S2-T7` online slope release
    # (c),(d) Pure `eval_s2_t7_slope_cond` + outer reset semantics
    hm_dec = {tf: -10.0 - 1.2 * (tf - 4) for tf in range(4, 15)}  # -60 dB/s (-1.2 dB per 20 ms hop)
    assert obs.eval_s2_t7_slope_cond(False, 10, hm_dec[10], [5], -12.0, 10, hm_dec) is True
    assert obs.eval_s2_t7_slope_cond(True, 10, hm_dec[10], [5], -12.0, 10, hm_dec) is False  # `is_am=True`
    assert obs.eval_s2_t7_slope_cond(False, 10, -8.0, [5], -12.0, 10, hm_dec) is False  # `h_rel_db > -10`
    assert obs.eval_s2_t7_slope_cond(False, 5, hm_dec[10], [5], -12.0, 10, hm_dec) is False  # `age_admit < 6`
    assert obs.eval_s2_t7_slope_cond(False, 10, hm_dec[10], [], -12.0, 10, hm_dec) is False  # empty `free_b`
    hm_bump = dict(hm_dec); hm_bump[7] = hm_bump[6] + 0.8  # violates `<= 0.5` monotonicity
    assert obs.eval_s2_t7_slope_cond(False, 10, hm_bump[10], [5], -12.0, 10, hm_bump) is False
    # Verify outer-guard reset & dual-site `slope120_cnt` init + `S2-T5` constants in compiled source
    csrc = obs._COMPILED_TRACK_S2_SRC
    assert csrc.count("\"slope120_cnt\": 0") == 2, f"ST-5e dual-site init count != 2: {csrc.count('slope120_cnt')}"
    assert "if _eval_s2_t7_slope_cond(" in csrc and "else:\n                            st[\"slope120_cnt\"] = 0" in csrc
    assert "(12 if _s2_fast_ckpt else 40)" in csrc and "(-10.0 if _s2_fast_ckpt else -12.0)" in csrc
    # (a),(b),(c) Runtime synthetic checks: steady `-55 dB/s` decay vs `6 Hz` tremolo
    dur5 = 2.0
    t5 = np.arange(int(round(dur5 * sr)), dtype=np.float64) / float(sr)
    # Two-note pair so frame_db stays >= -30 dB when decaying note drops -14 dB
    env_pad = np.where((t5 >= 0.10) & (t5 < 1.80), np.minimum(1.0, (t5 - 0.10) / 0.01), 0.0)
    # Note 65 decays at -55 dB/s starting at t = 0.20 (from 0 dB to -25 dB)
    env_dec = np.where(t5 < 0.10, 0.0, np.where(t5 < 0.20, np.minimum(1.0, (t5 - 0.10) / 0.01), np.power(10.0, -55.0 * (t5 - 0.20) / 20.0)))
    env_dec = np.where(t5 < 1.80, env_dec, 0.0)
    sg_anc = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(48)), 4, 1.5) * env_pad
    sg_dec = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(65)), 4, 1.5, 0.3) * env_dec
    w_dec = np.column_stack([0.9 * sg_anc + 0.1 * sg_dec, 0.1 * sg_anc + 0.9 * sg_dec]) * (0.12 * fs_ref)
    fe_d5 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_dec, hop_s=0.020)
    fe10_d5 = s3b_m.extract_10ms_stereo_front_end(b1_48, w_dec, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    _, _, dg_t0_5 = obs.run_g06s2_track(w_dec, b1_48, cal_pack["cal48_g4"], "S2-0", s3_par, par_full, ev6, fe_in=fe_d5, fe10_in=fe10_d5, b3_cfgs_by_mp=b3_cfgs_by_mp)
    ev_t5_5, _, dg_t5_5 = obs.run_g06s2_track(w_dec, b1_48, cal_pack["cal48_g4"], "S2-T5", s3_par, par_full, ev6, fe_in=fe_d5, fe10_in=fe10_d5, b3_cfgs_by_mp=b3_cfgs_by_mp)
    ev_t7_5, _, dg_t7_5 = obs.run_g06s2_track(w_dec, b1_48, cal_pack["cal48_g4"], "S2-T7", s3_par, par_full, ev6, fe_in=fe_d5, fe10_in=fe10_d5, b3_cfgs_by_mp=b3_cfgs_by_mp)
    ck_c0 = int(dg_t0_5["tracker"]["n_ckpt_calls"])
    ck_c5 = int(dg_t5_5["tracker"]["n_ckpt_calls"])
    s120_cl = int(dg_t7_5["tracker"]["n_slope120_closes"])
    assert ck_c5 > ck_c0, f"ST-5a S2-T5 did not increase checkpoint calls: {ck_c0} -> {ck_c5}"
    # (a) Explicit `S2-T5` checkpoint-close check (`v1.1 L147`, `[M-S2-R-B1]`): `k=65` decays `-14 dB` over `240 ms`
    # (`0.20 -> 0.44 s`) and holds plateau in `!is_am` alongside steady anchor `k=48` (`12x`, so `S_ck` drops `k=65`
    # without frozen Step 4 preempting); `S2-T5` closes via checkpoint `320 ms` earlier than `S2-0` (`0.53` vs `0.85 s`).
    env_ck_a = np.where((t5 >= 0.05) & (t5 < 1.85), np.minimum(1.0, (t5 - 0.05) / 0.008), 0.0)
    env_ck_d = np.where(
        t5 < 0.10, 0.0,
        np.where(t5 < 0.20, np.minimum(1.0, (t5 - 0.10) / 0.008),
        np.where(t5 < 0.44, np.power(10.0, -14.0 * (t5 - 0.20) / (0.24 * 20.0)),
        np.where(t5 < 1.80, 10.0 ** (-14.0 / 20.0), 0.0)))
    )
    sa_ck = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(48)), 5, 1.4) * env_ck_a * 12.0
    sd_ck = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(65)), 4, 1.5, 0.3) * env_ck_d
    w_ck = np.column_stack([0.85 * sa_ck + 0.15 * sd_ck, 0.15 * sa_ck + 0.85 * sd_ck]) * (0.02 * fs_ref)
    fe_ck = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_ck, hop_s=0.020)
    fe10_ck = s3b_m.extract_10ms_stereo_front_end(b1_48, w_ck, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_ck0, _, dg_ck0 = obs.run_g06s2_track(w_ck, b1_48, cal_pack["cal48_g4"], "S2-0", s3_par, par_full, ev6, fe_in=fe_ck, fe10_in=fe10_ck, b3_cfgs_by_mp=b3_cfgs_by_mp)
    ev_ck5, _, dg_ck5 = obs.run_g06s2_track(w_ck, b1_48, cal_pack["cal48_g4"], "S2-T5", s3_par, par_full, ev6, fe_in=fe_ck, fe10_in=fe10_ck, b3_cfgs_by_mp=b3_cfgs_by_mp)
    k65_0 = [e for e in ev_ck0 if int(e["pitch_midi"]) == 65]
    k65_5 = [e for e in ev_ck5 if int(e["pitch_midi"]) == 65]
    assert len(k65_0) == 1 and len(k65_5) == 1, f"ST-5a k=65 count mismatch: S2-0={k65_0} S2-T5={k65_5}"
    ck_cl5 = int(dg_ck5["tracker"]["n_ckpt_closes"])
    off_ck0 = float(k65_0[0]["offset_s"])
    off_ck5 = float(k65_5[0]["offset_s"])
    on_ck5 = float(k65_5[0]["onset_s"])
    assert ck_cl5 >= 1 and int(dg_ck5["tracker"]["n_ckpt_calls"]) > int(dg_ck0["tracker"]["n_ckpt_calls"]), f"ST-5a no ckpt close: {dg_ck5['tracker']}"
    assert off_ck5 < off_ck0 and (off_ck5 - on_ck5) < 0.800, f"ST-5a not earlier than 800ms: S2-T5=({on_ck5:.3f},{off_ck5:.3f}) vs S2-0={off_ck0:.3f}"
    # (c) `S2-T7` online slope close on steady `-55 dB/s` decay
    assert s120_cl >= 1, f"ST-5c S2-T7 did not close -55 dB/s decay: n_slope120_closes={s120_cl}"
    # (b) 6 Hz tremolo stays open under both S2-T5 and S2-T7 (0 slope120 closes, note spans > 1.2 s)
    env_tr = np.where((t5 >= 0.10) & (t5 < 1.80), np.minimum(1.0, (t5 - 0.10) / 0.01) * (0.65 + 0.35 * np.sin(2.0 * math.pi * 6.0 * t5)), 0.0)
    sg_tr = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(65)), 5, 1.3) * env_tr
    w_tr = np.column_stack([0.8 * sg_tr, 0.3 * sg_tr]) * (0.12 * fs_ref)
    fe_tr = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_tr, hop_s=0.020)
    fe10_tr = s3b_m.extract_10ms_stereo_front_end(b1_48, w_tr, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_tr5, _, dg_tr5 = obs.run_g06s2_track(w_tr, b1_48, cal_pack["cal48_g4"], "S2-T5", s3_par, par_full, ev6, fe_in=fe_tr, fe10_in=fe10_tr, b3_cfgs_by_mp=b3_cfgs_by_mp)
    ev_tr7, _, dg_tr7 = obs.run_g06s2_track(w_tr, b1_48, cal_pack["cal48_g4"], "S2-T7", s3_par, par_full, ev6, fe_in=fe_tr, fe10_in=fe10_tr, b3_cfgs_by_mp=b3_cfgs_by_mp)
    assert int(dg_tr7["tracker"]["n_slope120_closes"]) == 0, f"ST-5b S2-T7 closed tremolo: {dg_tr7['tracker']['n_slope120_closes']}"
    assert int(dg_tr5["tracker"]["n_ckpt_closes"]) == 0, f"ST-5b S2-T5 closed tremolo: {dg_tr5['tracker']['n_ckpt_closes']}"
    assert any(int(e["pitch_midi"]) == 65 and (float(e["offset_s"]) - float(e["onset_s"])) > 1.2 for e in ev_tr5), f"ST-5b S2-T5 tremolo truncated: {ev_tr5}"
    assert any(int(e["pitch_midi"]) == 65 and (float(e["offset_s"]) - float(e["onset_s"])) > 1.2 for e in ev_tr7), f"ST-5b S2-T7 tremolo truncated: {ev_tr7}"
    # (e) Runtime two-hit same-pitch smoke (verifies no KeyError on `slope120_cnt`; dual-site Step 5B init verified via AST/source above)
    env_rs = np.where((t5 >= 0.10) & (t5 < 0.50), np.exp(-8.0 * (t5 - 0.10)), 0.0) + np.where((t5 >= 0.50) & (t5 < 1.20), np.exp(-2.0 * (t5 - 0.50)), 0.0)
    sg_rs = _mk_synth_tone(t5, sr, float(b1_m.midi_to_hz(60)), 5, 1.2) * env_rs * (0.12 * fs_ref)
    w_rs = np.column_stack([sg_rs, sg_rs])
    ev_rs7, _, _ = obs.run_g06s2_track(w_rs, b1_48, cal_pack["cal48_g4"], "S2-T7", s3_par, par_full, ev6, b3_cfgs_by_mp=b3_cfgs_by_mp)
    assert len([e for e in ev_rs7 if int(e["pitch_midi"]) == 60]) >= 2
    print(f"[PASS 5] ST-5(a-e): ckpt_calls {ck_c0}->{ck_c5}, ckpt_close off {off_ck0:.2f}->{off_ck5:.2f}s (cl={ck_cl5}), slope120_closes={s120_cl}, tremolo 0/0 closes (>1.2s), outer-reset & dual-site init")

    # [PASS 6] ST-6: `S2-RC1 / RC2 / RC3` physics unit tests
    s3_48 = banks_by_sr[48000]["s3_bank"]
    sb_48 = banks_by_sr[48000]["span_bank"]
    # Sparse span equivalence vs `_build_sub_a0_masks` across `44.1` & `48 kHz` and all `4` resolutions (`[M-S2-R-N15]`)
    for sr_sp in (44100, 48000):
        b1_sp = banks_by_sr[sr_sp]["b1"]
        for rn in rcg.RES_ORDER:
            L_r = int(b1_sp.specs[rn][0])
            nfft_r = int(b1_sp.specs[rn][1])
            df_r = float(b1_sp.dfs[rn])
            nb_k = min(nfft_r // 2 + 1, int(math.ceil(rcg.KEEP_MAX_HZ / df_r)) + 16)
            for fc_t in (16.35, 32.7, 130.81, 440.0, 2093.0, 8000.0, 12750.0):
                lo, hi, bsp, bsc = rcg.sparse_sub_a0_spans(fc_t, sr_sp, L_r, df_r, nb_k)
                mh_d, mb_d = fr._build_sub_a0_masks(np.array([fc_t]), sr_sp, L_r, df_r, nb_k)
                nz_h = np.flatnonzero(mh_d[0] > 0.0)
                assert int(nz_h[0]) == lo and int(nz_h[-1]) == hi and len(nz_h) == (hi - lo + 1)
                nz_b_exp = np.flatnonzero(mb_d[0] > 0.0)
                nz_b_got = np.array([b for a, b2 in bsp for b in range(a, b2 + 1)], dtype=np.int64)
                assert np.array_equal(nz_b_exp, nz_b_got), f"ST-6 span mismatch {sr_sp} {rn} {fc_t}"
                assert abs(float(mb_d[0, nz_b_exp[0]]) - bsc) <= 1e-15
    # `S2-RC1`: `48 kHz` autopan `C3 = 130.81 Hz`, `h = 1..9`, `3 Hz` `sin` pan sweep (`#904`), extremum `t = 0.25 s`
    dur_ap = 1.0
    t_ap = np.arange(sr, dtype=np.float64) / float(sr)
    f_c3 = float(b1_m.midi_to_hz(48))  # 130.81278 Hz
    sg_c3 = sum((1.0 / float(h ** 1.0)) * np.sin(2.0 * math.pi * h * f_c3 * t_ap) for h in range(1, 10))
    theta_ap = 0.25 * math.pi * (1.0 + 0.90 * np.sin(2.0 * math.pi * 3.0 * t_ap))  # `sin(3*pi/2) = -1` extremum at `t=0.25s`
    w_ap = np.column_stack([np.cos(theta_ap) * sg_c3, np.sin(theta_ap) * sg_c3]) * (0.12 * fs_ref)
    c_ap = np.array([int(round(tt * sr)) for tt in (0.21, 0.23, 0.25, 0.27, 0.29)], dtype=np.int64)
    pr_ap = float(fe.signal_power_ref(w_ap))
    ex_ap, _, _, kst_ap = rcg.extract_cluster_both_keep(s3_48, fr, w_ap, c_ap, pr_ap, win_bounds=None)
    mw_ap = rcg.ProbeMatchedExtractor(sb_48, kst_ap, pr_ap)
    sc48 = np.full(N_KEYS_97, -1.0, dtype=np.float64); sc48[48 - 12] = 1.0
    base_ap = srm.build_s1r0_mvdr_base(sc48, ex_ap, banks_by_sr[48000]["geom"], sv)
    R_lo_raw = base_ap["proj"][48]
    R_k_raw = sv._estimate_key_projector(ex_ap["C_LL"], ex_ap["C_RR"], ex_ap["C_LR"], ex_ap["is_pk"], ex_ap["valid"], ex_ap["snr_sp_db"], 60 - 12, pr_ap, skip_h1=True)
    ds_raw = float(sv._stokes_dist_itd(R_lo_raw[0], R_lo_raw[1], R_lo_raw[2], R_k_raw[0], R_k_raw[1], R_k_raw[2], 2))
    R_lo_m = mw_ap.get_projector("low", 48, skip_h1=False)
    R_k_m = mw_ap.get_projector("low", 60, skip_h1=True)
    ds_m = float(sv._stokes_dist_itd(R_lo_m[0], R_lo_m[1], R_lo_m[2], R_k_m[0], R_k_m[1], R_k_m[2], 2))
    assert ds_m < ds_raw and ds_m < 0.15, f"ST-6 RC1 autopan fail: ds_raw={ds_raw:.4f}, ds_m={ds_m:.4f}"
    assert srm._n_h_hit(ex_ap["snr_sp_db"], ex_ap["valid"], ex_ap["is_pk"], 60 - 12) >= 2
    # `r_lo == r_k` unchanged + `win_bounds` parity on `mid` (`130 ms`)
    assert rcg.native_res_for_hz(float(b1_m.midi_to_hz(60))) == rcg.native_res_for_hz(float(b1_m.midi_to_hz(72))) == "mid"
    wb_130 = (int(0.185 * sr), int(0.315 * sr))
    zl_mr, zr_mr, _ = b1_48._frame_stft_batch(w_ap, c_ap, "mid", win_bounds=wb_130)
    zl_mk, zr_mk, _ = rcg.frame_stft_batch_keep(b1_48, w_ap, c_ap, "mid", win_bounds=wb_130)
    nb_mid = int(b1_48.nbins["mid"])
    assert float(np.max(np.abs(zl_mk[:, :nb_mid] - zl_mr))) == 0.0 and float(np.max(np.abs(zr_mk[:, :nb_mid] - zr_mr))) == 0.0
    # `(97, 9)` true-`ki` index contract: `lo_k = 30 < 36` (`ki = 18`) skips `h = 1`
    arr_30 = mw_ap._get_key_arrays_97("sub", 30)
    assert arr_30[0].shape == (97, 9) and float(np.max(np.abs(arr_30[0][0]))) == 0.0
    p_lo30 = mw_ap.get_projector("sub", 30, skip_h1=False)
    assert len(p_lo30) == 4 and all(math.isfinite(float(x)) for x in (p_lo30[0], p_lo30[1], p_lo30[2].real, p_lo30[2].imag, p_lo30[3]))
    # Synthetic `S2-RC2` & `S2-RC3` (incl. non-nestedness) via `solve_s2_rc_all`
    def _synth_rc_case(lo_k: int, k: int, p_ratio: float, pan_lo: float, pan_k: float, itd_k: float = 0.0) -> Dict[str, Any]:
        z_ll = np.zeros((97, 9)); z_rr = np.zeros((97, 9)); z_lr = np.zeros((97, 9), dtype=np.complex128)
        z_val = np.zeros((97, 9), dtype=bool); z_pk = np.zeros((97, 9), dtype=bool); z_snr = np.full((97, 9), -100.0)
        gl0, gr0 = math.cos(pan_lo), math.sin(pan_lo)
        gl1, gr1 = math.cos(pan_k), math.sin(pan_k)
        lki, ki = lo_k - 12, k - 12
        for hi in range(4):
            z_val[lki, hi] = True; z_pk[lki, hi] = True; z_snr[lki, hi] = 25.0
            z_ll[lki, hi] = gl0 * gl0; z_rr[lki, hi] = gr0 * gr0; z_lr[lki, hi] = gl0 * gr0
        for hi in range(3):
            z_val[ki, hi] = True; z_pk[ki, hi] = True; z_snr[ki, hi] = 25.0
            z_ll[ki, hi] = p_ratio * gl1 * gl1; z_rr[ki, hi] = p_ratio * gr1 * gr1
            z_lr[ki, hi] = p_ratio * gl1 * gr1 * complex(math.cos(itd_k), math.sin(itd_k))
        ex_d = {
            "p_ref": 1.0, "valid": z_val, "is_pk": z_pk, "snr_sp_db": z_snr,
            "P_tot": z_ll + z_rr, "C_LL": z_ll, "C_RR": z_rr, "C_LR": z_lr,
            "f0_97": s3_48.f0_97, "f_nyq": 24000.0,
        }
        sc_b = np.full(97, -1.0); sc_b[lki] = 1.0
        sc_rc_f = np.full(97, -1.0); sc_rc_f[ki] = 2.0
        bs_d = {"selected": [lo_k], "proj": {lo_k: (gl0 * gl0, gr0 * gr0, complex(gl0 * gr0, 0.0), 0.0)}, "res_P_mvdr_adj": z_ll + z_rr}
        return rcg.solve_s2_rc_all(sc_b, {"selected": [k], "scores": sc_rc_f}, ex_d, bs_d, None, fe, sv, srm, record_trace=True)

    # `h = 15` -> `off = 47` (`52 -> 99`), faint `0.001`, large `d_ild` & `ds`
    c_rc2 = _synth_rc_case(52, 99, 0.001, 0.30, 1.15)
    assert c_rc2["scores"]["S2-RC-REF"][99 - 12] > 0.0 and c_rc2["scores"]["S2-RC2"][99 - 12] <= 0.0, f"ST-6 RC2 fail: {c_rc2['trace']}"
    # `h = 10` -> `off = 40` (`52 -> 92`), loud `0.45`, tiny `ds`
    c_rc3_lo = _synth_rc_case(52, 92, 0.45, 0.50, 0.52)
    assert c_rc3_lo["scores"]["S2-RC-REF"][92 - 12] > 0.0 and c_rc3_lo["scores"]["S2-RC3"][92 - 12] <= 0.0, f"ST-6 RC3 lo fail: {c_rc3_lo['trace']}"
    # `h = 10`, loud `0.45`, large `ds` -> accepted by RC3
    c_rc3_hi = _synth_rc_case(52, 92, 0.45, 0.25, 1.25)
    assert c_rc3_hi["scores"]["S2-RC3"][92 - 12] > 0.0, f"ST-6 RC3 hi fail: {c_rc3_hi['trace']}"
    # Non-nestedness: faint `0.01`, `d_ild = 0.0 < 0.14`, `ds >= 0.22` (via ITD phase flip) -> rejected by REF, accepted by RC3
    c_nn = _synth_rc_case(52, 92, 0.01, 0.78, 0.78, itd_k=1.8)
    assert c_nn["trace"][0]["d_ild_raw"] < 0.14 and c_nn["trace"][0]["ds_raw"] >= 0.22, f"ST-6 nn setup fail: {c_nn['trace']}"
    assert c_nn["scores"]["S2-RC-REF"][92 - 12] <= 0.0 and c_nn["scores"]["S2-RC3"][92 - 12] > 0.0, f"ST-6 nn fail: {c_nn['trace']}"
    # `combine_rc_veto_masks` logical-OR check
    assert rcg.combine_rc_veto_masks([52], [60, 92], {"rc1": [True, False], "rc2": [False, True], "rc3": [False, False]}, ("rc1", "rc2")) == [52]
    assert rcg.combine_rc_veto_masks([52], [60, 92], {"rc1": [True, False], "rc2": [False, True], "rc3": [False, False]}, ("rc1", "rc3")) == [52, 92]
    print(f"[PASS 6] ST-6: RC1 autopan ds_raw={ds_raw:.4f}->ds_m={ds_m:.4f}<0.15, spans exact, wb=130ms, (97,9), RC2, RC3 & non-nestedness")

    # [PASS 7] ST-7: `R0` scale (`0.5x`/`2.0x`) & `L <-> R` swap invariance
    w_sw = w[:, ::-1].copy()
    w_05 = 0.5 * w
    w_20 = 2.0 * w
    fe_05 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_05, hop_s=0.020)
    fe10_05 = s3b_m.extract_10ms_stereo_front_end(b1_48, w_05, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_20 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_20, hop_s=0.020)
    fe10_20b = s3b_m.extract_10ms_stereo_front_end(b1_48, w_20, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_sw7 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_sw, hop_s=0.020)
    fe10_sw7 = s3b_m.extract_10ms_stereo_front_end(b1_48, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ta_swap_diag: Dict[str, int] = {}
    for a in obs.ALL_TRACK_A_ARMS:
        e05, _, _ = obs.run_g06s2_track_clustered(w_05, b1_48, cal_pack["cal48_g4"], fe_05, fe10_05, a, True, s3_par, par_full, ev6, b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6)
        e20, _, _ = obs.run_g06s2_track_clustered(w_20, b1_48, cal_pack["cal48_g4"], fe_20, fe10_20b, a, True, s3_par, par_full, ev6, b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6)
        assert _events_exact_equal(e05, e20, 0.0)[0], f"ST-7 Track A scale diff on {a}: {_events_exact_equal(e05, e20, 0.0)}"
        esw, _, _ = obs.run_g06s2_track_clustered(w_sw, b1_48, cal_pack["cal48_g4"], fe_sw7, fe10_sw7, a, True, s3_par, par_full, ev6, b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6)
        ta_swap_diag[a] = _event_sym_diff_count(e05, esw)
    rb_05 = _eval_wav_track_b(w_05, 48000, 1.6, [0.10], [], False, banks_by_sr[48000], cal_pack["cal48_g4"], cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg)
    rb_20 = _eval_wav_track_b(w_20, 48000, 1.6, [0.10], [], False, banks_by_sr[48000], cal_pack["cal48_g4"], cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg)
    for a in rcg.ALL_TRACK_B_ARMS:
        dm = float(np.max(np.abs(rb_05["scores"][a] - rb_20["scores"][a])))
        assert dm <= 1e-12 and np.array_equal(rb_05["scores"][a] > 0.0, rb_20["scores"][a] > 0.0), f"ST-7 Track B scale {a}: {dm}"
    # `S2-RC1` matched-window extractor `L <-> R` equivariance (`<= 1e-12`)
    ex_ap_s, _, _, kst_ap_s = rcg.extract_cluster_both_keep(s3_48, fr, w_ap[:, ::-1].copy(), c_ap, pr_ap, win_bounds=None)
    mw_ap_s = rcg.ProbeMatchedExtractor(sb_48, kst_ap_s, pr_ap)
    p_o = mw_ap.get_projector("low", 48, skip_h1=False)
    p_s = mw_ap_s.get_projector("low", 48, skip_h1=False)
    assert max(abs(p_o[0] - p_s[1]), abs(p_o[1] - p_s[0]), abs(p_o[2] - np.conj(p_s[2]))) <= 1e-12, f"ST-7 RC1 L<->R: {p_o} vs {p_s}"
    # `S2-T4` `db_10` exact `0.0` `L <-> R` diff across `short`, `mid`, and `low` (`[P-S2-R-N6]`)
    rs_sh = {int(x) for x in b1_48.res_idx["short"]}
    rs_md = {int(x) for x in b1_48.res_idx["mid"]}
    for rn_sw in ("short", "mid", "low"):
        b_rn = int(next(iter(b1_48.res_idx[rn_sw])))
        _, db_orig = obs.select_dc_10ms_db_curve(b_rn, fe10_t, fe_t["times"], fe_t["P_tot"], fe_t["floor_hom"], rs_sh, rs_md)
        _, db_swap = obs.select_dc_10ms_db_curve(b_rn, fe10_sw7, fe_sw7["times"], fe_sw7["P_tot"], fe_sw7["floor_hom"], rs_sh, rs_md)
        assert float(np.max(np.abs(db_orig - db_swap))) == 0.0, f"ST-7 T4 swap diff on {rn_sw}"
    print(f"[PASS 7] ST-7: 0.5x/2.0x 0-diff (10 TA) & <=1e-12 (5 TB), RC1 L<->R <=1e-12, T4 db_10 0.0, TA swap_diag max={max(ta_swap_diag.values())}")

    # [PASS 8] ST-8: Digital silence (`0` TA / `0/24` TB), JSON hygiene, `227`-item catalog hygiene, zero writes
    ta_sil, tb_stot, tb_sfp = _eval_digital_silence_both(
        banks_by_sr, cal_pack, b3_cfgs_by_mp, s2b_up6, cfgs_b,
        s3_par, par_full, par_b, ev6, ev4, fe, sv, fr, srm, obs, rcg,
    )
    assert all(v == 0 for v in ta_sil.values()), f"ST-8 TA silence nonzero: {ta_sil}"
    assert tb_stot == 24 and all(v == 0 for v in tb_sfp.values()), f"ST-8 TB silence nonzero: {tb_sfp}"
    for bad_obj in (
        {_FORB_KEY_SL: "x"}, {_FORB_KEY_PD: 1}, {"_priv": 1}, {"x": float("nan")},
        {"x": "NaN"}, {"x": "Inf"}, {"x": "a\x40b"}, {"x": _FORB_SUBSTRS[0]}, {_FORB_SUBSTRS[1]: 1},
    ):
        try:
            _check_json_hygiene(bad_obj)
            raise RuntimeError(f"Hygiene missed {bad_obj}")
        except AssertionError:
            pass
    # `227`-item catalog check (metadata only)
    s0_m = load_mod("s0_st", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
    mods_c = {
        "ev_g05": load_mod("ev5_st", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
        "ev_g04": ev4,
        "helpers": load_mod("g01_st", tracked["g01_adapter"], exp_shas["g01_adapter"]),
    }
    audit_st = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_st = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_st["tracks"]}
    jobs_s1, meta_s1, _ = ev1._build_catalog_s1(br, br.parents[1], ev6, s0_m, mods_c, cls_st)
    assert len(jobs_s1) == 227 and sum(1 for j in jobs_s1 if j["suite"] != "G01_SC") == 209
    pub_keys = [_public_item_key(meta_s1[j["mix_id"]]["suite"], meta_s1[j["mix_id"]]["eid"], s0_m) for j in jobs_s1]
    assert len(set(pub_keys)) == 227, f"pub_key collision: {len(set(pub_keys))}/227"
    _check_json_hygiene({"keys": pub_keys})
    assert (s2d / "run_s2").exists() == run_dir_existed, "run_s2 created during --selftest!"
    if board_sha_pre is not None:
        assert sha256_file(board_p) == board_sha_pre, "board.json modified during --selftest!"
    _assert_no_pycache_4trees(br)
    print(f"[PASS 8] ST-8: silence 0/10 TA & 0/24 TB, hygiene rejects bad objs, 227/227 unique clean pub_keys, 0 writes")
    print(f"ALL 8/8 SELFTEST GATES (ST-1..ST-8) PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


# =============================================================================
# 7. Main Execution (Single-Shot `G06-S2`, `0` retries, `0` waivers)
# =============================================================================
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06-S2 dual-clock & bounded S1R-RC evaluator (dev ONLY).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G06_S2_dual_clock/run_s2")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worker-timeout-s", type=float, default=10800.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = _validate_out_dir(br, args.out_dir)
    install_audit_guard("G06_S2_MAIN", allow_public_receipts=True, branch_prefix=str(br.resolve()))
    t_all = time.perf_counter()

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in exp_shas.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    assert sha_pre["g06_s2_observer"] == OBSERVER_SHA, "PRE SHA mismatch on g06_s2_observer!"
    assert sha_pre["g06_s2_rc_gates"] == RC_GATES_SHA, "PRE SHA mismatch on g06_s2_rc_gates!"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    _assert_no_pycache_4trees(br)

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    board_p = root / "coordination/board.json"
    board_orig: Optional[bytes] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    prog_p = out_res / "progress.json"
    procs: List[Any] = []
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_s2m", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {
                    "agent": "gemini",
                    "task": "eval_g06_s2",
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bd["active"]["cpu"] = dict(board_own_entry)

        # Strictly AFTER verifying `board.json` `cpu` slot is free (`v1.1 L237`)
        out_res.mkdir(parents=True, exist_ok=True)

        ev1 = load_mod("eval_g06_s1_m", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
        ev_s1r = load_mod("eval_g06_s1r_m", tracked["eval_g06_s1r"], exp_shas["eval_g06_s1r"])
        fe = load_mod("g06_s1_frontend_m", tracked["g06_s1_frontend"], exp_shas["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_m", tracked["g06_s1_solvers"], exp_shas["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_m", tracked["g06_s1r_frontend"], exp_shas["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_m", tracked["g06_s1r_solvers"], exp_shas["g06_s1r_solvers"])
        s0_mod = load_mod("run_g06_s0_funnel_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        obs_g5s3 = load_mod("g05_s3_m", tracked["G05_S3"], exp_shas["G05_S3"])
        obs = load_mod("g06_s2_observer_m", tracked["g06_s2_observer"], OBSERVER_SHA)
        rcg = load_mod("g06_s2_rc_gates_m", tracked["g06_s2_rc_gates"], RC_GATES_SHA)

        t_cal = time.perf_counter()
        cal_pack, s3_par, par_full, par_b = _build_cal_pack(br, obs_g5s3, ev6)
        b3_cfgs_by_mp = {mp_v: obs.make_g06s2_b3_cfgs(ev6, par_full["g04_s3"], s3_par, max_poly=mp_v) for mp_v in (8, 12, 16)}
        s2b_up6 = obs.make_g06s2_s2b_ref_cfgs(obs_g5s3, par_full)
        cfgs_b = (b3_cfgs_by_mp[8][2], b3_cfgs_by_mp[8][4])
        print(f"[eval_g06_s2] Calibrations built in {time.perf_counter() - t_cal:.2f}s (0 real audio)", flush=True)

        mods: Dict[str, Any] = {
            "ev_g05": load_mod("ev_g05_s2m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_g04": load_mod("ev_g04_s2m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g03": load_mod("ev_g03_s2m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_s2m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g02": load_mod("ev_g02_s2m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_s2": load_mod("ev_s2_s2m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
            "helpers": load_mod("g01_ad_s2m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "g03_s2": par_full["g03_s2"], "b1_m": par_full["b1"], "s3b_m": par_full["s3b"],
        }
        audit = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        # Build canonical `227`-item `S1` catalog (for Track B) + `ev6` catalog (for Track A exact Phase 0c parity)
        jobs_s1, meta_s1, mpaths_s1 = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
            include_shield=True, include_sweep=True,
        )
        keep_ta_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G06_TB", "G06_TA", "G06_SW"}
        items_g6 = [it for it in all_items_g6 if str(it["suite"]) in keep_ta_suites]
        assert len(jobs_s1) == 227 and len(items_g6) == 209

        # Track all unique dynamic manifest paths in `manifests` bucket (disjoint from hardcoded)
        seen_res_paths = {p.resolve() for p in tracked.values()}
        dyn_manifest_keys: Set[str] = set()
        for src_mp in (mpaths_s1, mpaths_g6):
            for k, mp_p in src_mp.items():
                rp = mp_p.resolve()
                if k not in tracked and rp not in seen_res_paths:
                    tracked[k] = mp_p
                    sha_pre[k] = sha256_file(mp_p)
                    dyn_manifest_keys.add(k)
                    seen_res_paths.add(rp)
        sha_breakdown = _partition_sha_breakdown(list(tracked.keys()), dyn_manifest_keys)

        # Sanitized public keys (`227` unique, zero vendor/hardware substrings)
        mid_to_pub: Dict[str, str] = {}
        pub_to_mid: Dict[str, str] = {}
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = _public_item_key(mm["suite"], mm["eid"], s0_mod)
            assert pk not in pub_to_mid, f"pub_key collision: {pk}"
            mid_to_pub[mid] = pk
            pub_to_mid[pk] = mid
        raw_to_pub: Dict[str, str] = {}
        for it in items_g6:
            rk = str(it["key"])
            pk = _public_item_key(str(it["suite"]), str(it["eid"]), s0_mod)
            assert pk in pub_to_mid, f"Track A pub_key missing from 227 catalog: {pk}"
            raw_to_pub[rk] = pk
        assert len(raw_to_pub) == 209 and len(mid_to_pub) == 227

        # Build anonymous worker jobs (NO `eid`, NO `notes`!)
        jobs_a: List[Dict[str, Any]] = []
        for j in jobs_s1:
            if j["suite"] == "G01_SC":
                continue
            mid = str(j["mix_id"])
            pk = mid_to_pub[mid]
            jobs_a.append({
                "phase": "A",
                "pub_key": pk,
                "suite": str(j["suite"]),
                "sr": int(j["sr"]),
                "dur_s": float(j["dur_s"]),
                "scale": float(j["scale"]),
                "audio_abs": str(j["audio_abs"]),
                "need_cluster": bool(not str(j["suite"]).endswith("_SW")),
                "do_swap_check": bool(mid in SWAP_AUDIT_KEYS),
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]) * (1.5 if mid in SWAP_AUDIT_KEYS else 1.0),
            })
        jobs_b: List[Dict[str, Any]] = []
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = mid_to_pub[mid]
            pref2 = _prefix2(mm["eid"]) if mm["suite"] == "G01_SC" else ""
            jobs_b.append({
                "phase": "B",
                "pub_key": pk,
                "suite": str(j["suite"]),
                "sr": int(j["sr"]),
                "dur_s": float(j["dur_s"]),
                "scale": float(j["scale"]),
                "audio_abs": str(j["audio_abs"]),
                "is_g01_sync": bool(j["is_g01_sync"]),
                "clusters": list(j["clusters"]),
                "rest_windows": list(j["rest_windows"]),
                "do_swap_check": bool(mid in SWAP_AUDIT_KEYS),
                "keep_full_scores": bool(mid in (R0_SCALE_05X_KEY, R0_SCALE_20X_KEY)),
                "record_trace": bool(pref2 in TRACE_G01_SC_PREFIXES),
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]),
            })
        assert len(jobs_a) == 209 and len(jobs_b) == 227
        assert all("eid" not in x and "notes" not in x for x in jobs_a + jobs_b)

        jobs_a.sort(key=lambda d: (-float(d["est_cost"]), d["pub_key"]))
        jobs_b.sort(key=lambda d: (-float(d["est_cost"]), d["pub_key"]))
        nw = max(1, min(int(args.workers), len(jobs_a)))
        print(f"[eval_g06_s2] items_a={len(jobs_a)} items_b={len(jobs_b)} workers={nw} shas={len(tracked)} C_free={c_free_pre}GB", flush=True)

        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs:
            p.start()

        # Phase 1: Track A (`209` items)
        t_pa = time.perf_counter()
        for j in jobs_a:
            wq.put(j)
        inits: List[float] = []
        raw_a = _collect_phase(procs, oq, "ITEM_A", len(jobs_a), args.worker_timeout_s, prog_p, t_all, "track_a", ev1, inits_out=inits)
        wall_a = round(time.perf_counter() - t_pa, 2)
        print(f"[eval_g06_s2] Track A done: {len(raw_a)}/209 in {wall_a:.2f}s (init max={max(inits):.1f}s)", flush=True)

        # Phase 2: Track B (`227` items)
        t_pb = time.perf_counter()
        for j in jobs_b:
            wq.put(j)
        raw_b = _collect_phase(procs, oq, "ITEM_B", len(jobs_b), args.worker_timeout_s, prog_p, t_all, "track_b", ev1)
        for _ in range(nw):
            wq.put(None)
        wt, w_blocked = _finish_workers(procs, oq, 120.0)
        procs = []
        wall_b = round(time.perf_counter() - t_pb, 2)
        print(f"[eval_g06_s2] Track B done: {len(raw_b)}/227 in {wall_b:.2f}s (w min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

        # In-memory digital silence suite (`4` clips -> Track A & `24` probes Track B)
        banks_main: Dict[int, Dict[str, Any]] = {}
        for sr_m in (44100, 48000):
            b1_b = par_full["s3a"].MultiResParsevalBankS3(sr=sr_m)
            s3_b = fr.S3SCMMatchedBank(sr=sr_m, b1_mod=par_full["b1"], b1_bank=b1_b, fe_mod=fe)
            banks_main[sr_m] = {
                "b1": b1_b, "s3_bank": s3_b,
                "geom": sv.CombGeometry(sr=sr_m, bank10=s3_b),
                "span_bank": rcg.MatchedWindowSpanBank(s3_b, fr, fe, sv),
            }
        dig_ta_ev, dig_tb_tot, dig_tb_fp = _eval_digital_silence_both(
            banks_main, cal_pack, b3_cfgs_by_mp, s2b_up6, cfgs_b,
            s3_par, par_full, par_b, ev6, mods["ev_g04"], fe, sv, fr, srm, obs, rcg,
        )

        # Score Track A (`10` arms)
        arms_a = list(obs.ALL_TRACK_A_ARMS)
        track_a_tb: Dict[str, Any] = {}
        track_a_ctrl: Dict[str, Any] = {}
        ta_raw_maps: Dict[str, Dict[str, Dict[str, float]]] = {}
        proxy_hits_by_arm: Dict[str, int] = {}
        for a in arms_a:
            tb_o, ct_o, rm_o, hits_a = _score_track_a_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_ta_ev[a], ev6, mods)
            track_a_tb[a] = tb_o
            track_a_ctrl[a] = ct_o
            ta_raw_maps[a] = rm_o
            proxy_hits_by_arm[a] = hits_a

        # Track A paired vs `S2-0` (`m_track_a = 8` Holm; `S2-REF-S2B` has `null` Holm)
        tb_mids = sorted(m for m, d in meta_s1.items() if d["suite"].endswith("_TB"))
        prior_mids = [m for m in tb_mids if not m.startswith("G06_TB::")]
        g06_mids = [m for m in tb_mids if m.startswith("G06_TB::")]
        sc_mids = sorted(m for m, d in meta_s1.items() if d["suite"] == "G01_SC")
        assert len(tb_mids) == 60 and len(prior_mids) == 42 and len(g06_mids) == 18 and len(sc_mids) == 18

        ta_pks = {
            "all_60": [mid_to_pub[m] for m in tb_mids],
            "prior_42": [mid_to_pub[m] for m in prior_mids],
            "g06_18": [mid_to_pub[m] for m in g06_mids],
        }
        track_a_paired: Dict[str, Any] = {}
        ta_raw_p1_m8: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {
            (sp, met): {} for sp in ("all_60", "prior_42", "g06_18") for met in ("m50_snd", "off50_snd", "fr100_snd")
        }
        ta_raw_p1_all: Dict[Tuple[str, str, str], Optional[float]] = {}
        for a in [x for x in arms_a if x != "S2-0"]:
            track_a_paired[a] = {}
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                track_a_paired[a][sp_k] = {}
                dtp50 = int(track_a_tb[a][sp_k]["total_tp50"] - track_a_tb["S2-0"][sp_k]["total_tp50"])
                dpred = int(track_a_tb[a][sp_k]["total_pred"] - track_a_tb["S2-0"][sp_k]["total_pred"])
                for m_idx, met in enumerate(("m50_snd", "off50_snd", "fr100_snd")):
                    diffs = np.array([ta_raw_maps[a][met][pk] - ta_raw_maps["S2-0"][met][pk] for pk in ta_pks[sp_k]], dtype=np.float64)
                    st = _paired_summary_s2(diffs, seed=BOOT_SEED + s_off * 10 + m_idx, n_boot=BOOT_B)
                    pr_raw = st.pop("_p1_t_raw")
                    ta_raw_p1_all[(a, sp_k, met)] = pr_raw
                    if a in obs.CAND_TRACK_A_ARMS:
                        ta_raw_p1_m8[(sp_k, met)][a] = pr_raw
                    track_a_paired[a][sp_k][met] = {
                        "mean": st["mean"], "mean_6dp": st["mean_6dp"],
                        "p1_t": st["p1_t"], "p1_t_sci": st["p1_t_sci"],
                        "p1_t_holm_m8": None, "p1_t_holm_m8_sci": None,
                        "p2_wilc": st["p2_wilc"], "d_z": st["d_z"],
                        "boot_ci95": st["boot_ci95"], "wtl": st["wtl"],
                        "total_tp50_delta": dtp50, "total_pred_delta": dpred,
                    }
        for (sp_k, met), pv_map in ta_raw_p1_m8.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for a in obs.CAND_TRACK_A_ARMS:
                hv = hm_raw.get(a)
                track_a_paired[a][sp_k][met]["p1_t_holm_m8"] = _sf(hv, 6)
                track_a_paired[a][sp_k][met]["p1_t_holm_m8_sci"] = _fmt_sci(hv)

        # Track A promotion gates (`v1.1 section 6.1`)
        promo_a: Dict[str, Any] = {}
        for a in obs.CAND_TRACK_A_ARMS:
            pa = track_a_paired[a]
            ca = track_a_ctrl[a]
            p1_unr = ta_raw_p1_all[(a, "all_60", "m50_snd")]
            g1 = bool(pa["all_60"]["m50_snd"]["mean_6dp"] is not None and pa["all_60"]["m50_snd"]["mean_6dp"] >= 0.0250 and p1_unr is not None and p1_unr < 0.05)
            g2 = bool(pa["g06_18"]["m50_snd"]["mean_6dp"] is not None and pa["g06_18"]["m50_snd"]["mean_6dp"] > 0.0)
            g3 = bool(pa["all_60"]["m50_snd"]["total_tp50_delta"] > 0)
            g4 = bool(
                ca["digital_silence_ev"] == 0
                and ca["rest_dedicated_fp"] == 0
                and ca["rest_mixed_dedup_fp"] == 0
                and ca["sweep_rest_fp"] <= 2
                and ca["m7_06_tp"] == 6
                and ca["oct_ctrl_3_fp_ev"] == 0
                and ca["r0_06_max_clack_ev"] <= 1
                and ca["r0_06_max_trem_ev"] <= 5
            )
            g5 = bool(ca["bloom_max"] <= 6 and ca["bloom_m9_10"] <= 6)
            g6 = bool(
                ca["r0_scale_events_identical"] is True
                and ca["nonpos_dur"] == 0
                and ca["same_pitch_overlaps"] == 0
                and ca["short_lt_40ms"] == 0
            )
            p1_off = ta_raw_p1_all[(a, "g06_18", "off50_snd")]
            sec_off = bool(pa["g06_18"]["off50_snd"]["mean_6dp"] is not None and pa["g06_18"]["off50_snd"]["mean_6dp"] >= 0.0250 and p1_off is not None and p1_off < 0.05)
            promo_a[a] = {
                "g1_all60": g1, "g2_g06_gt0": g2, "g3_tp_gt0": g3,
                "g4_safety": g4, "g5_bloom": g5, "g6_inv": g6,
                "all_pass": bool(g1 and g2 and g3 and g4 and g5 and g6),
                "secondary_off50_g06_win": sec_off,
            }

        # Score Track B (`5` arms) reusing frozen `ev_s1r` helpers keyed by `mid`
        arms_b = list(rcg.ALL_TRACK_B_ARMS)
        raw_b_by_mid: Dict[str, Dict[str, Any]] = {mid: raw_b[mid_to_pub[mid]] for mid in meta_s1}
        tb_b_full = {a: ev_s1r._score_tb_arm_s1r(a, raw_b_by_mid, meta_s1, tb_mids) for a in arms_b}
        ctrl_b_full = {a: ev_s1r._score_ta_controls_arm_s1r(a, raw_b_by_mid, meta_s1, dig_tb_tot, dig_tb_fp[a]) for a in arms_b}

        r0_b_inv: Dict[str, float] = {}
        r0_b_nd: Dict[str, int] = {}
        for a in arms_b:
            s1 = np.asarray(raw_b_by_mid[R0_SCALE_05X_KEY]["full_scores"][a], dtype=np.float64)
            s2 = np.asarray(raw_b_by_mid[R0_SCALE_20X_KEY]["full_scores"][a], dtype=np.float64)
            r0_b_inv[a] = float(np.max(np.abs(s1 - s2))) if s1.size else 0.0
            r0_b_nd[a] = int(sum(1 for x, y in zip(raw_b_by_mid[R0_SCALE_05X_KEY]["pred"][a], raw_b_by_mid[R0_SCALE_20X_KEY]["pred"][a]) if set(x) != set(y)))
        sw_b_inv: Dict[str, float] = {a: 0.0 for a in arms_b}
        sw_b_nd: Dict[str, int] = {a: 0 for a in arms_b}
        for sk in SWAP_AUDIT_KEYS:
            for a in arms_b:
                sw_b_inv[a] = max(sw_b_inv[a], float(raw_b_by_mid[sk]["swap_diffs"].get(a, 0.0)))
                sw_b_nd[a] += int(raw_b_by_mid[sk]["swap_set_diffs"].get(a, 0))

        track_b_tb = {a: _project_track_b_tb(tb_b_full[a]) for a in arms_b}
        track_b_ctrl = {a: _project_track_b_ctrl(ctrl_b_full[a], r0_b_inv[a], r0_b_nd[a], sw_b_inv[a], sw_b_nd[a]) for a in arms_b}

        def _delta_tb_micro(a_sub: Mapping[str, Any], b_sub: Mapping[str, Any]) -> Tuple[int, int, float]:
            dtp = int(a_sub["tp"] - b_sub["tp"])
            dpred = int(a_sub["n_pred"] - b_sub["n_pred"])
            amr = a_sub["tp"] / max(a_sub["tp"] + a_sub["fn"], 1)
            bmr = b_sub["tp"] / max(b_sub["tp"] + b_sub["fn"], 1)
            return dtp, dpred, round(amr - bmr, 4)

        tb_mids_map = {"all_60": tb_mids, "prior_42": prior_mids, "g06_18": g06_mids}
        track_b_vs_ol0: Dict[str, Any] = {}
        tb_raw_p1_m3: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        tb_raw_p1_all: Dict[Tuple[str, str], Optional[float]] = {}
        ol0_f1 = tb_b_full["S2-OL0"]["_f1_raw_map"]
        for a in ("S2-RC-REF", "S2-RC1", "S2-RC2", "S2-RC3"):
            track_b_vs_ol0[a] = {}
            af1 = tb_b_full[a]["_f1_raw_map"]
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                diffs = np.array([af1[m] - ol0_f1[m] for m in tb_mids_map[sp_k]], dtype=np.float64)
                st = _paired_summary_s2(diffs, seed=BOOT_SEED + 100 + s_off, n_boot=BOOT_B)
                pr_raw = st.pop("_p1_t_raw")
                tb_raw_p1_all[(a, sp_k)] = pr_raw
                if a in rcg.CAND_TRACK_B_ARMS:
                    tb_raw_p1_m3[sp_k][a] = pr_raw
                dtp, dpred, dmr = _delta_tb_micro(track_b_tb[a][sp_k], track_b_tb["S2-OL0"][sp_k])
                track_b_vs_ol0[a][sp_k] = {
                    "mean": st["mean"], "mean_6dp": st["mean_6dp"],
                    "p1_t": st["p1_t"], "p1_t_sci": st["p1_t_sci"],
                    "p1_t_holm_m3": None, "p1_t_holm_m3_sci": None,
                    "p2_wilc": st["p2_wilc"], "d_z": st["d_z"],
                    "boot_ci95": st["boot_ci95"], "wtl": st["wtl"],
                    "total_tp_delta": dtp, "total_pred_delta": dpred, "delta_micro_r": dmr,
                }
        for sp_k, pv_map in tb_raw_p1_m3.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for a in rcg.CAND_TRACK_B_ARMS:
                hv = hm_raw.get(a)
                track_b_vs_ol0[a][sp_k]["p1_t_holm_m3"] = _sf(hv, 6)
                track_b_vs_ol0[a][sp_k]["p1_t_holm_m3_sci"] = _fmt_sci(hv)

        track_b_vs_ref: Dict[str, Any] = {}
        ref_f1 = tb_b_full["S2-RC-REF"]["_f1_raw_map"]
        for a in rcg.CAND_TRACK_B_ARMS:
            track_b_vs_ref[a] = {}
            af1 = tb_b_full[a]["_f1_raw_map"]
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                diffs = np.array([af1[m] - ref_f1[m] for m in tb_mids_map[sp_k]], dtype=np.float64)
                st = _paired_summary_s2(diffs, seed=BOOT_SEED + 200 + s_off, n_boot=BOOT_B)
                st.pop("_p1_t_raw")
                dtp, dpred, dmr = _delta_tb_micro(track_b_tb[a][sp_k], track_b_tb["S2-RC-REF"][sp_k])
                track_b_vs_ref[a][sp_k] = {
                    "mean": st["mean"], "mean_6dp": st["mean_6dp"],
                    "p1_t": st["p1_t"], "p1_t_sci": st["p1_t_sci"],
                    "p1_t_holm_m3": None, "p1_t_holm_m3_sci": None,
                    "p2_wilc": st["p2_wilc"], "d_z": st["d_z"],
                    "boot_ci95": st["boot_ci95"], "wtl": st["wtl"],
                    "total_tp_delta": dtp, "total_pred_delta": dpred, "delta_micro_r": dmr,
                }

        # Track B promotion gates (`v1.1 section 6.2`)
        ol0_c = track_b_ctrl["S2-OL0"]
        promo_b: Dict[str, Any] = {}
        for a in rcg.CAND_TRACK_B_ARMS:
            pb = track_b_vs_ol0[a]
            cb = track_b_ctrl[a]
            p1_unr = tb_raw_p1_all[(a, "all_60")]
            g1 = bool(pb["all_60"]["mean_6dp"] is not None and pb["all_60"]["mean_6dp"] >= 0.0250 and p1_unr is not None and p1_unr < 0.05)
            g2 = bool(pb["g06_18"]["mean_6dp"] is not None and pb["g06_18"]["mean_6dp"] > 0.0)
            g3 = bool(pb["all_60"]["total_tp_delta"] > 0)
            g4 = bool(
                cb["digital_silence_rest_fp"] == 0
                and cb["digital_silence_manifest_rest_fp"] == 0
                and cb["r0_03_04_reverb_tail_rest_fp"] <= ol0_c["r0_03_04_reverb_tail_rest_fp"]
                and cb["r0_03_04_sub_a0_rest_fp"] == 0
                and cb["oct_ctrl_3_frames"] == 0
                and cb["g01_sync_ctrl"]["fp_cnt_18"] <= 1
            )
            g5_bl = bool(cb["max_m806_m912"] <= ol0_c["max_m806_m912"] and cb["m9_10_p12_19_24"] <= ol0_c["m9_10_p12_19_24"])
            g5_r0 = bool(cb["r0_scale_invariance"] <= 1e-12 and cb["r0_scale_n_diffs"] == 0)
            g5_sw = bool(cb["lr_swap_invariance"] <= 1e-3)
            promo_b[a] = {
                "g1_all60": g1, "g2_g06_gt0": g2, "g3_tp_gt0": g3,
                "g4_safety": g4, "g5_bloom": g5_bl, "g5_r0_inv": g5_r0, "g5_swap_inv": g5_sw,
                "all_pass": bool(g1 and g2 and g3 and g4 and g5_bl and g5_r0 and g5_sw),
            }

        # Non-promoted Track B diagnostics (`v1.1 L132-L136, L185`)
        rc_combo_out: Dict[str, Any] = {}
        for ck, _ in COMBO_SPECS:
            pmap = {mid: raw_b_by_mid[mid]["combo_preds"][ck] for mid in meta_s1}
            sc_c = _score_tb_pred_map_compact(pmap, meta_s1, tb_mids, sc_mids)
            rc_combo_out[ck] = {
                k: sc_c[k] for k in ("all_60_macro_f1", "all_60_macro_f1_6dp", "g06_18_macro_f1", "total_tp", "total_fp", "g01_sc_fp_cnt_18", "bad_prefixes")
            }

        e91_g7_out: Dict[str, Any] = {}
        for a in ("S2-RC-REF", "S2-RC1", "S2-RC2", "S2-RC3"):
            pm_off = {mid: raw_b_by_mid[mid]["sub_a0_bypass_off_preds"][a] for mid in meta_s1}
            sc_off = _score_tb_pred_map_compact(pm_off, meta_s1, tb_mids, sc_mids)
            m9_off_tp, m9_off_rec = _score_m911_sub_a0(raw_b_by_mid[M9_11_KEY]["sub_a0_bypass_off_preds"][a], meta_s1[M9_11_KEY])
            e91_g7_out[a] = {
                "bypass_on": {
                    "all_60_sub_a0_unmatched_fp": int(track_b_tb[a]["n_sub_a0_unmatched_fp"]),
                    "all_60_sub_a0_shadow_hits": int(track_b_tb[a]["n_sub_a0_shadow_hits"]),
                    "m9_11_sub_a0_tp": int(track_b_ctrl[a]["m9_11"]["sub_a0_16_20_tp"]),
                    "m9_11_sub_a0_rec": float(track_b_ctrl[a]["m9_11"]["sub_a0_16_20_rec"]),
                },
                "bypass_off": {
                    "all_60_sub_a0_unmatched_fp": int(sc_off["sub_a0_unmatched_fp"]),
                    "all_60_sub_a0_shadow_hits": int(sc_off["sub_a0_shadow_hits"]),
                    "m9_11_sub_a0_tp": int(m9_off_tp),
                    "m9_11_sub_a0_rec": float(m9_off_rec),
                },
            }

        esc_trace: Dict[str, List[Dict[str, Any]]] = {p: [] for p in TRACE_G01_SC_PREFIXES}
        for mid in sc_mids:
            pref2 = _prefix2(meta_s1[mid]["eid"])
            if pref2 in esc_trace:
                esc_trace[pref2] = list(raw_b_by_mid[mid]["trace"])

        ol_rest_diag: Dict[str, Any] = {}
        for a in arms_b:
            sw_rise = sum(
                int(raw_b_by_mid[mid]["rising_rest_fp"][a])
                for mid in meta_s1 if meta_s1[mid]["suite"] == "G06_SW"
            )
            ol_rest_diag[a] = {
                "r0_03_04_rest_fp": int(track_b_ctrl[a]["r0_03_04_reverb_tail_rest_fp"]),
                "r0_03_04_rising_fp": int(track_b_ctrl[a]["r0_03_04_reverb_tail_rising_fp"]),
                "sw_rest_fp": int(track_b_ctrl[a]["sw_reverb_tail_rest_fp"]),
                "sw_rising_fp": int(sw_rise),
            }

        # Matched-arm oracle union (`all_60` TB `MIDI [21, 108]` active sets)
        gt_tot_u = 0
        u_ref_tp = 0
        u_123_tp = 0
        for mid in tb_mids:
            mm = meta_s1[mid]
            notes = mm["notes"]
            for ci, tc in enumerate(mm["clusters"]):
                tcf = float(tc)
                gs = {
                    int(n["pitch_snd"]) for n in notes
                    if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030 and MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97
                }
                gt_tot_u += len(gs)
                p_ol0 = {int(x) for x in raw_b_by_mid[mid]["pred"]["S2-OL0"][ci]}
                p_ref = {int(x) for x in raw_b_by_mid[mid]["pred"]["S2-RC-REF"][ci]}
                u_ref_tp += len((p_ol0 | p_ref) & gs)
                u_123 = set(p_ol0)
                for ca in rcg.CAND_TRACK_B_ARMS:
                    u_123.update(int(x) for x in raw_b_by_mid[mid]["pred"][ca][ci])
                u_123_tp += len(u_123 & gs)

        diagnostics: Dict[str, Any] = {
            "rc_combo_counterfactuals": rc_combo_out,
            "e91_g7_sub_a0_diag": e91_g7_out,
            "g01_sc_escape_trace": esc_trace,
            "ol_rest_decay_diag": ol_rest_diag,
            "matched_arm_oracle_union": {
                "s2_ol0_plus_rc_ref": {"tp": int(u_ref_tp), "rec": round(u_ref_tp / max(gt_tot_u, 1), 4), "n_gt": int(gt_tot_u)},
                "s2_ol0_plus_rc1_rc2_rc3": {"tp": int(u_123_tp), "rec": round(u_123_tp / max(gt_tot_u, 1), 4), "n_gt": int(gt_tot_u)},
            },
        }

        # Parity checks (`v1.1 L163`)
        parity_checks = {
            "s2_0_vs_p0c": _check_parity_dict(P0C_S2_0_ANCHOR, {
                "all_60_m50_snd": track_a_tb["S2-0"]["all_60"]["m50_snd"],
                "prior_42_m50_snd": track_a_tb["S2-0"]["prior_42"]["m50_snd"],
                "g06_18_m50_snd": track_a_tb["S2-0"]["g06_18"]["m50_snd"],
                "g06_18_off50_snd": track_a_tb["S2-0"]["g06_18"]["off50_snd"],
                "g06_18_fr100_snd": track_a_tb["S2-0"]["g06_18"]["fr100_snd"],
                "g06_18_total_tp50": track_a_tb["S2-0"]["g06_18"]["total_tp50"],
                "g06_18_total_pred": track_a_tb["S2-0"]["g06_18"]["total_pred"],
                "g06_18_total_gt": track_a_tb["S2-0"]["g06_18"]["total_gt"],
                "ta10": track_a_ctrl["S2-0"]["ta10"],
                "sweep_rest_fp": track_a_ctrl["S2-0"]["sweep_rest_fp"],
            }),
            "s2_ref_s2b_vs_p0c": _check_parity_dict(P0C_S2B_ANCHOR, {
                "all_60_m50_snd": track_a_tb["S2-REF-S2B"]["all_60"]["m50_snd"],
                "prior_42_m50_snd": track_a_tb["S2-REF-S2B"]["prior_42"]["m50_snd"],
                "g06_18_m50_snd": track_a_tb["S2-REF-S2B"]["g06_18"]["m50_snd"],
                "g06_18_off50_snd": track_a_tb["S2-REF-S2B"]["g06_18"]["off50_snd"],
                "g06_18_fr100_snd": track_a_tb["S2-REF-S2B"]["g06_18"]["fr100_snd"],
                "g06_18_total_tp50": track_a_tb["S2-REF-S2B"]["g06_18"]["total_tp50"],
                "g06_18_total_pred": track_a_tb["S2-REF-S2B"]["g06_18"]["total_pred"],
                "g06_18_total_gt": track_a_tb["S2-REF-S2B"]["g06_18"]["total_gt"],
                "ta10": track_a_ctrl["S2-REF-S2B"]["ta10"],
                "sweep_rest_fp": track_a_ctrl["S2-REF-S2B"]["sweep_rest_fp"],
            }),
            "s2_ol0_vs_s1r": _check_parity_dict(S1R_OL0_ANCHOR, {
                "all_60_macro_f1_6dp": track_b_tb["S2-OL0"]["all_60"]["macro_f1_6dp"],
                "g06_18_macro_f1_6dp": track_b_tb["S2-OL0"]["g06_18"]["macro_f1_6dp"],
                "all_60_tp": track_b_tb["S2-OL0"]["all_60"]["tp"],
                "all_60_fp": track_b_tb["S2-OL0"]["all_60"]["fp"],
                "all_60_fn": track_b_tb["S2-OL0"]["all_60"]["fn"],
                "g01_sc_fp_cnt_18": track_b_ctrl["S2-OL0"]["g01_sync_ctrl"]["fp_cnt_18"],
            }),
            "s2_rc_ref_vs_s1r": _check_parity_dict(S1R_RC_ANCHOR, {
                "all_60_macro_f1_6dp": track_b_tb["S2-RC-REF"]["all_60"]["macro_f1_6dp"],
                "g06_18_macro_f1_6dp": track_b_tb["S2-RC-REF"]["g06_18"]["macro_f1_6dp"],
                "all_60_tp": track_b_tb["S2-RC-REF"]["all_60"]["tp"],
                "all_60_fp": track_b_tb["S2-RC-REF"]["all_60"]["fp"],
                "all_60_fn": track_b_tb["S2-RC-REF"]["all_60"]["fn"],
                "g01_sc_fp_cnt_18": track_b_ctrl["S2-RC-REF"]["g01_sync_ctrl"]["fp_cnt_18"],
            }),
        }

        skip_tot = {
            sk: int(sum(int(bool(r["skip_flags"][sk])) for r in raw_b.values()))
            for sk in ("empty_wav", "wav_too_short", "zero_energy")
        }

        # POST SHA-256, seals, disk, audit, recursive `__pycache__`
        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert _AUDIT_STATE["blocked"] == 0 and w_blocked == 0, f"Blocked audit events: main={_AUDIT_STATE['blocked']} w={w_blocked}"
        _assert_no_pycache_4trees(br)

        utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
            "utc_timestamp": utc_now,
            "wall_s": round(time.perf_counter() - t_all, 2),
            "wall_s_track_a": wall_a,
            "wall_s_track_b": wall_b,
            "workers": nw,
            "arms_track_a": arms_a,
            "arms_track_b": arms_b,
            "n_items_scheduled": 227,
            "n_items_completed": len(raw_b),
            "n_items_track_a": len(raw_a),
            "n_items_track_b": len(raw_b),
            "skip_counts": skip_tot,
            "main_blocked": int(_AUDIT_STATE["blocked"]),
            "worker_blocked": int(w_blocked),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "n_shas_verified": len(sha_post),
            "n_shas_breakdown": sha_breakdown,
            "shas_verified": sha_post,
            "sha_pre_eq_post": True,
            "nonfinite_count": 0,
            "n_proxy_cache_hits_by_arm": proxy_hits_by_arm,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "sole_official_champion": "arm5_g04_s3b_b2_b1_d15",
            "holm_family_track_a": len(obs.CAND_TRACK_A_ARMS),
            "holm_family_track_b": len(rcg.CAND_TRACK_B_ARMS),
            "n_principle8_arms": 0,
            "parity_checks": parity_checks,
            "track_a_tb": track_a_tb,
            "track_a_paired_vs_s2_0": track_a_paired,
            "track_a_controls": track_a_ctrl,
            "promotion_gate_track_a": promo_a,
            "track_b_tb": track_b_tb,
            "track_b_paired_vs_s2_ol0": track_b_vs_ol0,
            "track_b_paired_vs_rc_ref": track_b_vs_ref,
            "track_b_controls": track_b_ctrl,
            "promotion_gate_track_b": promo_b,
            "diagnostics": diagnostics,
        }
        _check_json_hygiene(payload)

        # Predictions payload (`v1.1 section 5.2`, `g06_s2_predictions_v1.0`, `E92-G2`)
        track_a_events_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_a):
            track_a_events_out[pk] = {}
            for a in arms_a:
                proj = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "track_id": _parse_track_id_int(e["track_id"]),
                    }
                    for e in raw_a[pk]["events"][a]
                ]
                proj.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
                track_a_events_out[pk][a] = proj

        track_b_frames_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_b):
            track_b_frames_out[pk] = {}
            for a in arms_b:
                track_b_frames_out[pk][a] = [
                    {"frame_idx": int(fi), "pitches": sorted(int(x) for x in ps)}
                    for fi, ps in enumerate(raw_b[pk]["pred"][a])
                ]

        pred_payload: Dict[str, Any] = {
            "schema": PREDS_SCHEMA,
            "utc_timestamp": utc_now,
            "arms_track_a": arms_a,
            "arms_track_b": arms_b,
            "track_a_events": track_a_events_out,
            "track_b_frames": track_b_frames_out,
        }
        _check_json_hygiene(pred_payload)

        res_p = out_res / "g06_s2_results.json"
        res_sha = _write_json_lf_strict(res_p, payload)
        pred_p = out_res / "g06_s2_predictions.json"
        pred_sha = _write_json_lf_strict(pred_p, pred_payload)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        print(f"[SAVED] {pred_p} ({pred_p.stat().st_size} B, sha={pred_sha})", flush=True)
        for pk_name, pv in parity_checks.items():
            print(f"[PARITY] {pk_name}: exact={pv['exact']} counts={pv['exact_counts']} 4dp={pv['exact_4dp']} diffs={pv['diffs']}", flush=True)
        # Hard-assert exact parity strictly AFTER saving both JSONs so artifacts survive any drift (`v1.1 L228`, `[M-S2-R-N17]`)
        assert all(bool(pv["exact"]) for pv in parity_checks.values()), f"Parity mismatch: { {k: v['diffs'] for k, v in parity_checks.items() if not v['exact']} }"
        return 0
    finally:
        for p in procs:
            if p.is_alive():
                try:
                    p.terminate()
                except OSError:
                    pass
        for pp_rm in (prog_p, prog_p.with_suffix(".json.tmp")):
            if not pp_rm.exists():
                continue
            delays_u = iter((0.05, 0.1, 0.2, 0.4))
            while True:
                try:
                    pp_rm.unlink()
                    break
                except PermissionError as exc:
                    dly_u = next(delays_u, None)
                    if dly_u is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                        break
                    time.sleep(dly_u)
                except OSError:
                    break
        try:
            if bmod is not None and board_own_entry is not None and board_p.is_file():
                restored_verbatim = False
                busy_exc = getattr(bmod, "Busy", RuntimeError)
                try:
                    with bmod.lock("board", 8):
                        cur = json.loads(board_p.read_text(encoding="utf-8"))
                        if cur.get("active", {}).get("cpu") == board_own_entry:
                            cur["active"].pop("cpu", None)
                            if board_orig is not None and cur == json.loads(board_orig.decode("utf-8")):
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_s2_", suffix=".tmp")
                                try:
                                    with os.fdopen(fd, "wb") as tfh:
                                        tfh.write(board_orig)
                                    delays = iter((0.025, 0.05, 0.1, 0.2, 0.4, 0.8))
                                    while True:
                                        try:
                                            os.replace(tmp_name, board_p)
                                            restored_verbatim = True
                                            break
                                        except PermissionError as exc:
                                            dly = next(delays, None)
                                            if dly is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                                                raise
                                            time.sleep(dly)
                                finally:
                                    if os.path.exists(tmp_name):
                                        try:
                                            os.unlink(tmp_name)
                                        except OSError:
                                            pass
                except (OSError, busy_exc):
                    pass
                if not restored_verbatim:
                    try:
                        with bmod.transaction() as bd:
                            if bd.get("active", {}).get("cpu") == board_own_entry:
                                bd["active"].pop("cpu", None)
                    except (OSError, busy_exc):
                        pass
        finally:
            board_stack.close()


if __name__ == "__main__":
    raise SystemExit(main())
