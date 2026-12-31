#!/usr/bin/env python3
"""`G06-S3` Stage `S3-0` Read-Only Zero-Audio Per-Note Loss Attribution (`R71-Branch-G`, `dev` ONLY).

Implements byte-frozen `G06_S3_PROTOCOL.md v1.2` (SHA-256 `b8b8730c...`) and
Director Entry 095 (`DIRECTOR_LOG.md:L8024-L8103`, Ruling 4, `D-E095-2`, `E95-G2`):
- Strictly `dev` ONLY, CPU-only, **zero audio reads**, **zero new models**, `1`-run budget
  (`<= 60 s` CPU, `0` retries, `0` waivers), `0` `blind_v6` queries (`0 / False / 0`),
  `0` retired blind reads (`G01-G05`), `0` Principle 8 inferred-layer arms (`measured_only`).
- Standalone `21`-event `FS_AUDIT_EVENTS` + explicit CPython 3.11 `os.stat`/`os.lstat`
  wrapping + zero-audio `.wav/.flac/.npy/.npz/.aif/.aiff/.mp3/.ogg` open/load block,
  all-`args` inspection, `branch_prefix` anchoring in `main()`, `--out-dir` strictly inside
  `studies/G06_S3_attribution_clustering/`, `out_res.mkdir` strictly AFTER verifying
  `coordination/board.json` `cpu` slot is free, and verbatim `board.json` + `.tmp` cleanup.
- `85` hardcoded `64`-hex `EXPECTED_SHAS` (`53` from `eval_g06_dev.py` [incl. `S2b`
  `g02_s2_clusterer.py`] + `25` from `eval_g06_s2.py` + `7` frozen `G06-S2`/`G06-S3`
  anchors), plus self (`eval_g06_s3_0.py`, `PRE == POST`) and `4` dynamic prior-suite
  manifests = exact `90` (`>= 80`) pairwise-disjoint tracked files in `main()`. Never pins
  mutable `DIRECTOR_LOG.md`, `RESEARCH_SNAPSHOT.md`, or `.npz` files.
- Exact `4`-class mutually exclusive per-note attribution (`matched`, `timing (50, 250] ms`,
  `admission`, `representation`) over all `9,703` in-range `MIDI [21, 108]` `all_60` GT
  notes (`12` `G02_TB::g2d_03` OOR notes logged as `n_gt_excluded_oor = 12`), using
  pre-filter `9,715`-note `clusters` (`7,278` total, `142` on `g2d_03`), exact suite-native
  Step 1 matchers (`g01_s04_adapter`, `3`-pass `eval_g02_s3b` `T(g) = {k, k - 12}`,
  `eval_g02_dev`), exact `events_to_grid100` `Fr100` reconciliation, orthogonal symmetric
  sub-diagnostics, `sensitivity_nearest_any`, unrounded `float64` routing rule (`Case 1`,
  `T1..T3`, `T4_near_tie`, `T4_plurality`), and additive Entry 095 Ruling 4 (`E95-G2`)
  top-level `director_addenda`.
- `--selftest` (`ST0-1..ST0-6`, `6/6` PASS): zero real audio, zero opening/parsing of
  `g06_s2_predictions.json`, zero `board.json` or `run_s3_0/` writes, `2`-worker Windows
  `spawn` multi-phase IPC straggler + sentinel-shutdown + zero-audio inheritance check,
  AST zero-audio static check, and `0` recursive `__pycache__` across all `5` watched trees.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import contextlib
import hashlib
import importlib.util
import io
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

RESULTS_SCHEMA = "g06_s3_0_results_v1.0"
ROUTING_RULE_VERSION = "g06_s3_0_routing_v1.2"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"
MIDI_LO_88 = 21
MIDI_HI_88 = 108
N_KEYS_88 = 88

EXPECTED_HARDCODED_SHA_COUNT = 85
EXPECTED_STATIC_SHA_COUNT = 86
EXPECTED_MAIN_SHA_COUNT = 90

E94_G1_ASYMMETRY_NOTE = (
    "E94-G1 asymmetry: S2-RC2 and S2-OL0 are evaluated on oracle GT onset-cluster frames "
    "(0 ms onset uncertainty), whereas S2-0 localizes onsets blind (+-250 ms event window); "
    "admission counts therefore upper-bound pure closed-loop candidate-formation loss and "
    "must not be equated with blind achievable gain."
)

E95_G2_ADDENDA_NOTE = (
    "Entry 095 Ruling 4 (E95-G2): additive open-loop carry-over diagnostic counting "
    "primary_1to1 admission and representation notes g for which some earlier same-pitch "
    "in-range GT note h in the same mix satisfies h.onset_s < g.onset_s and "
    "h.offset_s >= g.onset_s - 0.250 (zero alteration to partition, bucket object, or routing)."
)

SUITE_ORDER: Tuple[str, ...] = ("G01", "G02", "G03", "G04", "G05", "G06")
REG_BOUNDS_4: Tuple[Tuple[str, int, int], ...] = (
    ("sub_low", 21, 35),
    ("mid_36_71", 36, 71),
    ("mid_72_83", 72, 83),
    ("high_84_108", 84, 108),
)
DUR_KEYS_4: Tuple[str, ...] = ("le_100", "d100_250", "d250_600", "gt_600")
G06_18_SLICE_KEYS: Tuple[str, ...] = (
    "2trk", "3trk", "4trk",
    "env_C_S", "env_C_L", "env_Sl_L",
    "crisp_rel80_T", "crisp_rel80_F",
    "tight_pan", "wide_pan",
)
VALID_ENVS: Set[Optional[str]] = {"C_S", "C_L", "Sl_L", None}

ROUTING_PRIORITY: Dict[str, int] = {"timing": 0, "admission": 1, "representation": 2}
ROUTING_AXIS: Dict[str, str] = {
    "timing": "AXIS_TIMING",
    "admission": "AXIS_ADMISSION",
    "representation": "AXIS_REPRESENTATION",
}

_PRIV_TOK = "custodian_" + "private"
_FORB_KEY_SL = "sl" + "ug"
_FORB_KEY_PD = "_post" + "_d15"
# Constructed via short splits so source carries zero contiguous vendor/instrument tokens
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
    "keys" + "cape",
    "tri" + "lian",
    "omni" + "sphere",
    "dex" + "ed",
    "sur" + "ge",
    "vit" + "al",
    "spec" + "trasonics",
    "ser" + "um",
    "mas" + "sive",
    "piano" + "teq",
    "ivo" + "ry",
    "addic" + "tive",
    "sforz" + "ando",
    _PRIV_TOK,
)

AUDIO_ARRAY_EXTS: Tuple[str, ...] = (
    ".wav", ".flac", ".npy", ".npz", ".aif", ".aiff", ".mp3", ".ogg",
)

FORBIDDEN_AUDIO_IMPORTS: Set[str] = {
    "wave", "soundfile", "librosa", "scipy.io.wavfile",
}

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

# `32` hardcoded `64`-hex anchors (`25` from `eval_g06_s2.py` + `7` frozen `G06-S2`/`G06-S3`;
# combined with `53` `eval_g06_dev.EXPECTED_SHAS` [incl. `S2b` `g02_s2_clusterer.py`] = `85`).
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
    "g06_s2_observer": "eedd249e86584737c26f7055e1b06913ab78a4869eea9561fe4c55e2fb231b03",
    "g06_s2_rc_gates": "d6cda1e00bdc5f81a40e9f30bea9d09287ddcced2aa46bc5c6f4a8c441dc4640",
    "eval_g06_s2": "bd4104790baed9bf5ce0d0abdc26c3c5e10349ed2129654310b35374ac31c9f9",
    "G06_S2_REPORT": "b10ccae024de706c89785f81526708152da9fcd5c757a5cba60a2ddd9e1d1c48",
    "g06_s2_results": "f7f652631765c3a4e47893dc323976c497231634bb0d7b22e5ffa8a44fcce15a",
    "g06_s2_predictions": "dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139",
    "G06_S3_PROTOCOL": "b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed",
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
SELF_AND_MOD_KEYS: Set[str] = {"eval_g06_s3_0"}

_AUDIT_STATE: Dict[str, Any] = {
    "installed": False,
    "blocked": 0,
    "audio_attempted": 0,
    "s2_preds_opened": 0,
    "blocked_events": [],
}


# =============================================================================
# 1. Standalone Zero-Audio Audit Guard, Hashing, Seals & JSON Hygiene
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


def _make_audit_hook(
    tag: str,
    allow_public_receipts: bool,
    state: Dict[str, Any],
    branch_prefix: str = "",
    block_audio_opens: bool = True,
    block_s2_preds: bool = False,
) -> Any:
    forb = FORBIDDEN_DEV
    hard = _HARD_FORBIDDEN_ALWAYS
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES
    a_exts = AUDIO_ARRAY_EXTS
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
            if block_audio_opens and ev in ("open", "os.open"):
                if any(sn.endswith(ext) or s.endswith(ext) for ext in a_exts):
                    state["blocked"] += 1
                    state["audio_attempted"] = int(state.get("audio_attempted", 0)) + 1
                    if len(state["blocked_events"]) < 50:
                        state["blocked_events"].append(f"{tag}:{ev}:audio_ext")
                    raise PermissionError(f"[{tag}] Blocked zero-audio {ev} on audio/array path")
            if ev in ("open", "os.open") and ("g06_s2_predictions.json" in s or "g06_s2_predictions.json" in sn):
                state["s2_preds_opened"] = int(state.get("s2_preds_opened", 0)) + 1
                if block_s2_preds:
                    state["blocked"] += 1
                    if len(state["blocked_events"]) < 50:
                        state["blocked_events"].append(f"{tag}:{ev}:s2_preds_selftest")
                    raise PermissionError(f"[{tag}] Blocked {ev} on g06_s2_predictions.json during selftest")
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


def install_audit_guard(
    tag: str,
    allow_public_receipts: bool = False,
    branch_prefix: str = "",
    block_audio_opens: bool = True,
    block_s2_preds: bool = False,
) -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(
        tag,
        allow_public_receipts=allow_public_receipts,
        state=_AUDIT_STATE,
        branch_prefix=branch_prefix,
        block_audio_opens=block_audio_opens,
        block_s2_preds=block_s2_preds,
    )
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
    """Verify `G06` public seal receipt (`int 0 / False / int 0`, both `file_sha256` & `file_hashes`)."""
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
    raw_low = str(out_dir).replace("\\", "/").lower()
    if "blind" in raw_low or _PRIV_TOK in raw_low:
        raise ValueError("--out-dir cannot target a blind or private path!")
    out_res = out_dir.resolve()
    s3_dir_res = (br / "studies/G06_S3_attribution_clustering").resolve()
    if s3_dir_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {s3_dir_res}")
    res_low = str(out_res).replace("\\", "/").lower()
    if "blind" in res_low or _PRIV_TOK in res_low:
        raise ValueError("--out-dir cannot target a blind or private path!")
    return out_res


def _assert_no_pycache_5trees(br: Path) -> None:
    """Recursively verify `0` `__pycache__`/`.pyc`/`.pyo` across all `5` watched `G06` trees."""
    trees = (
        br / "benchmarks/G06",
        br / "studies/G06_S1_upstream_rep",
        br / "studies/G06_S1R_matched_res",
        br / "studies/G06_S2_dual_clock",
        br / "studies/G06_S3_attribution_clustering",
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
    assert not pycs, f"Found __pycache__/.pyc in watched 5 trees: {pycs}"


def _all_tracked_paths(
    br: Path, ev6: Any, self_p: Path,
) -> Tuple[Dict[str, Path], Dict[str, str]]:
    ev6_p = br / "benchmarks/G06/eval_g06_dev.py"
    tp = dict(ev6._tracked_paths(br, ev6_p))
    exp = dict(ev6.EXPECTED_SHAS)
    tp.update({
        "eval_g06_s3_0": self_p,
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
        "g06_s2_observer": br / "studies/G06_S2_dual_clock/g06_s2_observer.py",
        "g06_s2_rc_gates": br / "studies/G06_S2_dual_clock/g06_s2_rc_gates.py",
        "eval_g06_s2": br / "studies/G06_S2_dual_clock/eval_g06_s2.py",
        "G06_S2_REPORT": br / "studies/G06_S2_dual_clock/G06_S2_REPORT.md",
        "g06_s2_results": br / "studies/G06_S2_dual_clock/run_s2/g06_s2_results.json",
        "g06_s2_predictions": br / "studies/G06_S2_dual_clock/run_s2/g06_s2_predictions.json",
        "G06_S3_PROTOCOL": br / "studies/G06_S3_attribution_clustering/G06_S3_PROTOCOL.md",
    })
    exp.update(EXTRA_EXPECTED_SHAS)
    assert len(exp) == EXPECTED_HARDCODED_SHA_COUNT, (
        f"Expected {EXPECTED_HARDCODED_SHA_COUNT} hardcoded EXPECTED_SHAS, got {len(exp)}"
    )
    assert len(tp) == EXPECTED_STATIC_SHA_COUNT, (
        f"Expected {EXPECTED_STATIC_SHA_COUNT} static tracked paths, got {len(tp)}"
    )
    for k, p in tp.items():
        s_low = str(p).replace("\\", "/").lower()
        assert "director_log.md" not in s_low, f"Mutable DIRECTOR_LOG.md cannot be pinned: {k}"
        assert "research_snapshot.md" not in s_low, f"Mutable RESEARCH_SNAPSHOT.md cannot be pinned: {k}"
        assert not s_low.endswith(AUDIO_ARRAY_EXTS), f"Audio/array file cannot be pinned: {k} -> {p}"
    for k, h in exp.items():
        assert len(h) == 64 and re.fullmatch(r"[0-9a-f]{64}", h), f"Bad hex64 for {k}: {h}"
    return tp, exp


def _partition_sha_breakdown(keys: Sequence[str], dyn_manifest_keys: Set[str]) -> Dict[str, int]:
    """Strictly pairwise-disjoint partition summing to `len(keys) >= 80`."""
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
    assert sum(bd.values()) == len(all_k) and len(all_k) >= 80, f"Bad SHA count: {bd}"
    return bd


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
# 2. Exact Zero-Audio `Fr100` Grid, Suite-Native Step 1 Matcher & Attribution
# =============================================================================
def _events_to_grid100_88(events: Sequence[Mapping[str, Any]], dur_s: float) -> np.ndarray:
    """Exact `88`-key `[21, 108]` `100 ms` raster matching `g03_s2_observer.events_to_grid100`."""
    n_100 = max(1, int(math.floor(float(dur_s) / 0.10)))
    grid = np.full((n_100, N_KEYS_88), -1.0, dtype=np.float64)
    for ev in events:
        ki = int(ev["pitch_midi"]) - MIDI_LO_88
        if 0 <= ki < N_KEYS_88:
            i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
            if i1 > i0:
                grid[i0:i1, ki] = 1.0
    return grid


def _register_band(pitch_snd: int) -> str:
    for name, lo, hi in REG_BOUNDS_4:
        if lo <= pitch_snd <= hi:
            return name
    raise ValueError(f"Out-of-range pitch_snd: {pitch_snd}")


def _duration_band(dur_ms: float) -> str:
    if dur_ms <= 100.0:
        return "le_100"
    if dur_ms <= 250.0:
        return "d100_250"
    if dur_ms <= 600.0:
        return "d250_600"
    return "gt_600"


def _target_pitches(suite: str, note: Mapping[str, Any]) -> Tuple[int, Tuple[int, ...], bool]:
    """Return `(k, T(g), is_g02_dbl_m12)` per `G06_S3_PROTOCOL.md v1.2 §3.2`."""
    k = int(note["pitch_snd"])
    is_dbl = (
        suite == "G02_TB"
        and str(note.get("sounding_class", "")) == "octave_doubled_0_m12"
        and (k - 12) >= MIDI_LO_88
    )
    if is_dbl:
        return k, (k, k - 12), True
    return k, (k,), False


def _step1_match_suite_native(
    suite: str,
    gt_notes: Sequence[Mapping[str, Any]],
    pred_events: Sequence[Mapping[str, Any]],
) -> Tuple[Set[int], Set[int], int]:
    """Exact suite-native Step 1 matcher mirroring `eval_g06_s2.py:L1226-L1263` verbatim.

    Returns `(used_g, used_p, n_g02_dbl_m12_matched_pass3)`.
    """
    used_g: Set[int] = set()
    used_p: Set[int] = set()
    n_pass3 = 0

    if suite == "G01_TB":
        # Exact `g01_s04_adapter.match_mirex_events` (`L198-L219`): GT-order greedy, `<= 0.050`, strict `<`.
        for gi, g in enumerate(gt_notes):
            gp = int(g["pitch_snd"])
            gon = float(g["onset_s"])
            best_j = -1
            best_err = 1e9
            for pj, p in enumerate(pred_events):
                if pj in used_p or int(p["pitch_midi"]) != gp:
                    continue
                err = abs(float(p["onset_s"]) - gon)
                if err <= 0.050 and err < best_err:
                    best_err = err
                    best_j = pj
            if best_j >= 0:
                used_g.add(gi)
                used_p.add(best_j)
        return used_g, used_p, 0

    if suite == "G02_TB":
        # Exact `eval_g02_s3b._match_snd_event_f1` (`L153-L217`): 3-pass greedy, `<= 0.050`, `(err, gi, pj)`.
        exact_gt: List[Tuple[int, int, float]] = []
        dbl_gt: List[Tuple[int, int, float]] = []
        for gi, g in enumerate(gt_notes):
            k = int(g["pitch_snd"])
            on = float(g["onset_s"])
            if str(g.get("sounding_class", "")) == "octave_doubled_0_m12":
                dbl_gt.append((gi, k, on))
            else:
                exact_gt.append((gi, k, on))

        def _greedy_consume(cands: List[Tuple[float, int, int]]) -> int:
            added = 0
            cands.sort(key=lambda x: (x[0], x[1], x[2]))
            for _, gi_c, pj_c in cands:
                if gi_c in used_g or pj_c in used_p:
                    continue
                used_g.add(gi_c)
                used_p.add(pj_c)
                added += 1
            return added

        # Pass 1: non-doubled exact targets at `k`
        c1: List[Tuple[float, int, int]] = []
        for gi, kt, on in exact_gt:
            for pj, p in enumerate(pred_events):
                if int(p["pitch_midi"]) == kt:
                    err = abs(float(p["onset_s"]) - on)
                    if err <= 0.050:
                        c1.append((err, gi, pj))
        _greedy_consume(c1)

        # Pass 2: `octave_doubled_0_m12` exact `k`
        c2: List[Tuple[float, int, int]] = []
        for gi, k, on in dbl_gt:
            for pj, p in enumerate(pred_events):
                if pj not in used_p and int(p["pitch_midi"]) == k:
                    err = abs(float(p["onset_s"]) - on)
                    if err <= 0.050:
                        c2.append((err, gi, pj))
        _greedy_consume(c2)

        # Pass 3: remaining unmatched `octave_doubled_0_m12` at `k - 12 >= 21`
        c3: List[Tuple[float, int, int]] = []
        for gi, k, on in dbl_gt:
            if gi in used_g or (k - 12) < MIDI_LO_88:
                continue
            for pj, p in enumerate(pred_events):
                if pj not in used_p and int(p["pitch_midi"]) == (k - 12):
                    err = abs(float(p["onset_s"]) - on)
                    if err <= 0.050:
                        c3.append((err, gi, pj))
        n_pass3 = _greedy_consume(c3)
        return used_g, used_p, n_pass3

    # `G03_TB..G06_TB`: exact `eval_g02_dev.match_mirex_events` (`L104-L132`), `<= 0.050 + 1e-9`.
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_snd"])
        gon = float(g["onset_s"])
        for pj, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don <= 0.050 + 1e-9:
                pairs.append((don, gi, pj))
    pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    for _, gi, pj in pairs:
        if gi not in used_g and pj not in used_p:
            used_g.add(gi)
            used_p.add(pj)
    return used_g, used_p, 0


def _align_note_to_cluster(onset_s: float, clusters: Sequence[float]) -> Tuple[int, float]:
    """Align note `onset_s` via `round(onset_s, 4)` to pre-filter `clusters` (`<= 0.015 s`)."""
    on_r = round(float(onset_s), 4)
    idx = bisect.bisect_right(clusters, on_r + 1e-12) - 1
    assert idx >= 0, f"No cluster <= {on_r} (first={clusters[0] if clusters else None})"
    diff_s = on_r - float(clusters[idx])
    assert -1e-12 <= diff_s <= 0.015 + 1e-9, (
        f"Cluster misalignment: on_r={on_r}, cluster={clusters[idx]}, diff={diff_s}"
    )
    return idx, max(0.0, diff_s)


def _new_bucket_acc() -> Dict[str, Any]:
    return {
        "n_gt": 0,
        "n_matched": 0,
        "n_timing": 0,
        "n_admission": 0,
        "n_representation": 0,
        "adm_both": 0,
        "adm_rc2_only": 0,
        "adm_ol0_only": 0,
        "adm_s2_0_already_open": 0,
        "adm_reused_ev_250ms": 0,
        "adm_s2_0_fr100_active": 0,
        "adm_s2_0_late_gt250_onset": 0,
        "adm_wrong_octave_s2_0": 0,
        "adm_short_le30ms": 0,
        "timing_early": 0,
        "timing_late": 0,
        "timing_lags_ms": [],
        "rep_s2_0_already_open": 0,
        "rep_reused_ev_250ms": 0,
        "rep_s2_0_fr100_active": 0,
        "rep_s2_0_late_gt250_onset": 0,
        "rep_wrong_octave_s2_0": 0,
        "rep_wrong_octave_ol": 0,
        "rep_short_le30ms": 0,
    }


def _add_note_record(acc: Dict[str, Any], rec: Mapping[str, Any]) -> None:
    acc["n_gt"] += 1
    cls = rec["cls"]
    if cls == "matched":
        acc["n_matched"] += 1
    elif cls == "timing":
        acc["n_timing"] += 1
        lag = float(rec["lag_ms"])
        assert lag != 0.0, "Zero timing lag is impossible for |dt| > tol_50"
        if lag < 0.0:
            acc["timing_early"] += 1
        else:
            acc["timing_late"] += 1
        acc["timing_lags_ms"].append(lag)
    elif cls == "admission":
        acc["n_admission"] += 1
        sub = rec["adm_sub"]
        acc[sub] += 1
        acc["adm_s2_0_already_open"] += int(rec["already_open"])
        acc["adm_reused_ev_250ms"] += int(rec["reused_ev_250ms"])
        acc["adm_s2_0_fr100_active"] += int(rec["fr100_active"])
        acc["adm_s2_0_late_gt250_onset"] += int(rec["late_gt250_onset"])
        acc["adm_wrong_octave_s2_0"] += int(rec["wrong_octave_s2_0"])
        acc["adm_short_le30ms"] += int(rec["short_le30ms"])
    elif cls == "representation":
        acc["n_representation"] += 1
        acc["rep_s2_0_already_open"] += int(rec["already_open"])
        acc["rep_reused_ev_250ms"] += int(rec["reused_ev_250ms"])
        acc["rep_s2_0_fr100_active"] += int(rec["fr100_active"])
        acc["rep_s2_0_late_gt250_onset"] += int(rec["late_gt250_onset"])
        acc["rep_wrong_octave_s2_0"] += int(rec["wrong_octave_s2_0"])
        acc["rep_wrong_octave_ol"] += int(rec["wrong_octave_ol"])
        acc["rep_short_le30ms"] += int(rec["short_le30ms"])
    else:
        raise ValueError(f"Unknown attribution class: {cls!r}")


def _finalize_bucket(acc: Mapping[str, Any]) -> Dict[str, Any]:
    n_gt = int(acc["n_gt"])
    n_m = int(acc["n_matched"])
    n_t = int(acc["n_timing"])
    n_a = int(acc["n_admission"])
    n_r = int(acc["n_representation"])
    n_miss = n_t + n_a + n_r
    assert n_m + n_miss == n_gt, f"Conservation fail: {n_m}+{n_miss} != {n_gt}"
    assert int(acc["adm_both"]) + int(acc["adm_rc2_only"]) + int(acc["adm_ol0_only"]) == n_a, (
        "Admission sub-bucket conservation fail"
    )
    assert int(acc["timing_early"]) + int(acc["timing_late"]) == n_t, (
        "Timing early/late conservation fail"
    )
    lags = acc["timing_lags_ms"]
    assert len(lags) == n_t
    if n_t > 0:
        arr = np.asarray(lags, dtype=np.float64)
        abs_arr = np.abs(arr)
        lag_sgn_med = round(float(np.median(arr)), 2)
        lag_abs_med = round(float(np.median(abs_arr)), 2)
        lag_abs_p90 = round(float(np.percentile(abs_arr, 90.0, method="linear")), 2)
    else:
        lag_sgn_med = None
        lag_abs_med = None
        lag_abs_p90 = None

    return {
        "n_gt": n_gt,
        "n_matched": n_m,
        "n_miss": n_miss,
        "n_timing": n_t,
        "n_admission": n_a,
        "n_representation": n_r,
        "f_matched_of_gt": round(n_m / n_gt, 6) if n_gt > 0 else None,
        "f_timing": round(n_t / n_miss, 6) if n_miss > 0 else None,
        "f_admission": round(n_a / n_miss, 6) if n_miss > 0 else None,
        "f_representation": round(n_r / n_miss, 6) if n_miss > 0 else None,
        "adm_both": int(acc["adm_both"]),
        "adm_rc2_only": int(acc["adm_rc2_only"]),
        "adm_ol0_only": int(acc["adm_ol0_only"]),
        "adm_s2_0_already_open": int(acc["adm_s2_0_already_open"]),
        "adm_reused_ev_250ms": int(acc["adm_reused_ev_250ms"]),
        "adm_s2_0_fr100_active": int(acc["adm_s2_0_fr100_active"]),
        "adm_s2_0_late_gt250_onset": int(acc["adm_s2_0_late_gt250_onset"]),
        "adm_wrong_octave_s2_0": int(acc["adm_wrong_octave_s2_0"]),
        "adm_short_le30ms": int(acc["adm_short_le30ms"]),
        "timing_early": int(acc["timing_early"]),
        "timing_late": int(acc["timing_late"]),
        "timing_lag_signed_med_ms": lag_sgn_med,
        "timing_lag_abs_med_ms": lag_abs_med,
        "timing_lag_abs_p90_ms": lag_abs_p90,
        "rep_s2_0_already_open": int(acc["rep_s2_0_already_open"]),
        "rep_reused_ev_250ms": int(acc["rep_reused_ev_250ms"]),
        "rep_s2_0_fr100_active": int(acc["rep_s2_0_fr100_active"]),
        "rep_s2_0_late_gt250_onset": int(acc["rep_s2_0_late_gt250_onset"]),
        "rep_wrong_octave_s2_0": int(acc["rep_wrong_octave_s2_0"]),
        "rep_wrong_octave_ol": int(acc["rep_wrong_octave_ol"]),
        "rep_short_le30ms": int(acc["rep_short_le30ms"]),
    }


def _attribute_mix(
    suite: str,
    dur_s: float,
    gt_inrange: Sequence[Mapping[str, Any]],
    clusters: Sequence[float],
    s2_0_events: Sequence[Mapping[str, Any]],
    ol0_frames: Sequence[Mapping[str, Any]],
    rc2_frames: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute exact `primary_1to1`, `sensitivity_nearest_any`, and `E95-G2` note records for one mix."""
    assert len(clusters) == len(ol0_frames) == len(rc2_frames), (
        f"Cluster/frame len mismatch: {len(clusters)} vs {len(ol0_frames)} vs {len(rc2_frames)}"
    )
    ol0_sets: List[Set[int]] = []
    rc2_sets: List[Set[int]] = []
    for i, (fo, fr) in enumerate(zip(ol0_frames, rc2_frames)):
        assert int(fo["frame_idx"]) == i and int(fr["frame_idx"]) == i, f"Frame order mismatch at {i}"
        ol0_sets.append({int(x) for x in fo["pitches"]})
        rc2_sets.append({int(x) for x in fr["pitches"]})

    # Pre-extract `S2-0` event tuples and build `Fr100` `88`-key grid
    ev_tuples: List[Tuple[int, float, float]] = [
        (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in s2_0_events
    ]
    grid_100 = _events_to_grid100_88(s2_0_events, dur_s)
    n_100 = int(grid_100.shape[0])
    tol_50 = 0.050 if suite in ("G01_TB", "G02_TB") else (0.050 + 1e-9)
    tol_250 = 0.250 + 1e-9

    # Pre-compute `E95-G2` earlier same-pitch GT note carry-over (`h.onset_s < g.onset_s and h.offset_s >= g.onset_s - 0.250`)
    by_pitch_gt: Dict[int, List[Tuple[int, float, float]]] = {}
    for gi, g in enumerate(gt_inrange):
        kp = int(g["pitch_snd"])
        by_pitch_gt.setdefault(kp, []).append((gi, float(g["onset_s"]), float(g["offset_s"])))

    prev_same_pitch_le250: List[bool] = [False] * len(gt_inrange)
    for gi, g in enumerate(gt_inrange):
        kp = int(g["pitch_snd"])
        gon = float(g["onset_s"])
        for hj, hon, hoff in by_pitch_gt[kp]:
            if hj != gi and hon < gon and hoff >= (gon - 0.250 - 1e-12):
                prev_same_pitch_le250[gi] = True
                break

    # Step 1 (`matched`, suite-native exact parity)
    used_g_s1, used_p_s1, n_pass3 = _step1_match_suite_native(suite, gt_inrange, s2_0_events)
    used_g: Set[int] = set(used_g_s1)
    used_p: Set[int] = set(used_p_s1)

    # Step 2 (`timing`, 1-to-1 greedy on `(tol_50, tol_250]`)
    timing_lag_1to1: Dict[int, float] = {}

    def _run_step2_pass(cands: List[Tuple[float, int, int, float]]) -> None:
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, gi_c, pj_c, dt_s in cands:
            if gi_c in used_g or pj_c in used_p:
                continue
            used_g.add(gi_c)
            used_p.add(pj_c)
            timing_lag_1to1[gi_c] = dt_s * 1000.0

    # Pass 2a: exact `pitch_snd == e.pitch_midi`
    c2a: List[Tuple[float, int, int, float]] = []
    for gi, g in enumerate(gt_inrange):
        if gi in used_g:
            continue
        k = int(g["pitch_snd"])
        gon = float(g["onset_s"])
        for pj, (ep, eon, _) in enumerate(ev_tuples):
            if pj in used_p or ep != k:
                continue
            dt_s = eon - gon
            err = abs(dt_s)
            if tol_50 < err <= tol_250:
                c2a.append((err, gi, pj, dt_s))
    _run_step2_pass(c2a)

    # Pass 2b (`G02_TB` `octave_doubled_0_m12` only at `k - 12 >= 21`)
    if suite == "G02_TB":
        c2b: List[Tuple[float, int, int, float]] = []
        for gi, g in enumerate(gt_inrange):
            if gi in used_g:
                continue
            k, _, is_dbl = _target_pitches(suite, g)
            if not is_dbl:
                continue
            gon = float(g["onset_s"])
            for pj, (ep, eon, _) in enumerate(ev_tuples):
                if pj in used_p or ep != (k - 12):
                    continue
                dt_s = eon - gon
                err = abs(dt_s)
                if tol_50 < err <= tol_250:
                    c2b.append((err, gi, pj, dt_s))
        _run_step2_pass(c2b)

    # Pre-compute per-note flags + Steps 3-4 (`primary_1to1`) + `sensitivity_nearest_any`
    recs_1to1: List[Dict[str, Any]] = []
    recs_any: List[Dict[str, Any]] = []
    max_cl_diff_s = 0.0
    n_zero_fr100 = 0

    for gi, g in enumerate(gt_inrange):
        k, t_tuple, _ = _target_pitches(suite, g)
        t_set = set(t_tuple)
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        dur_ms = max(0.0, (goff - gon) * 1000.0)
        reg = _register_band(k)
        dbin = _duration_band(dur_ms)

        ci, cl_diff_s = _align_note_to_cluster(gon, clusters)
        if cl_diff_s > max_cl_diff_s:
            max_cl_diff_s = cl_diff_s

        p_ol0 = ol0_sets[ci]
        p_rc2 = rc2_sets[ci]
        in_ol0 = bool(t_set & p_ol0)
        in_rc2 = bool(t_set & p_rc2)
        if in_ol0 and in_rc2:
            adm_sub = "adm_both"
        elif in_rc2:
            adm_sub = "adm_rc2_only"
        elif in_ol0:
            adm_sub = "adm_ol0_only"
        else:
            adm_sub = ""

        # Exact `Fr100` bin-center check (`g01_s3_observer._score_frame_grid_100ms` `L2809-L2815`)
        t_lo = max(0, int(math.floor(gon / 0.10)) - 1)
        t_hi = min(n_100, int(math.ceil(goff / 0.10)) + 1)
        active_bins = [t for t in range(t_lo, t_hi) if gon <= (t + 0.5) * 0.10 < goff]
        if not active_bins:
            n_zero_fr100 += 1
            fr100_act = False
        else:
            fr100_act = any(
                float(grid_100[t, p - MIDI_LO_88]) > 0.0
                for t in active_bins
                for p in t_tuple
            )

        # Orthogonal event flags (computed over all `E`; `wrong_octave` uses `k = g.pitch_snd` per `[M-S3-P-R2-N1]`)
        oct_set = {k - 24, k - 12, k + 12, k + 24} - t_set
        already_open = False
        reused_250 = False
        late_gt250 = False
        wrong_oct_s2 = False
        best_any_err = float("inf")
        best_any_pi = -1
        best_any_dt_s = 0.0

        for pj, (ep, eon, eoff) in enumerate(ev_tuples):
            if ep in t_set:
                dt_s = eon - gon
                aerr = abs(dt_s)
                if aerr < best_any_err or (aerr == best_any_err and (best_any_pi < 0 or pj < best_any_pi)):
                    best_any_err = aerr
                    best_any_pi = pj
                    best_any_dt_s = dt_s
                if eon < gon - 0.050 and eoff > gon + 0.020:
                    already_open = True
                if pj in used_p and aerr <= tol_250:
                    reused_250 = True
                if eon > gon + 0.250 + 1e-9 and eon < goff:
                    late_gt250 = True
            elif ep in oct_set:
                if abs(eon - gon) <= tol_250:
                    wrong_oct_s2 = True

        wrong_oct_ol = bool(oct_set & (p_rc2 | p_ol0))
        short_le30 = bool(dur_ms <= 30.0)

        # `primary_1to1` record
        if gi in used_g_s1:
            cls1 = "matched"
            lag1: Optional[float] = None
        elif gi in timing_lag_1to1:
            cls1 = "timing"
            lag1 = timing_lag_1to1[gi]
        elif in_ol0 or in_rc2:
            cls1 = "admission"
            lag1 = None
        else:
            cls1 = "representation"
            lag1 = None

        recs_1to1.append({
            "cls": cls1,
            "lag_ms": lag1,
            "adm_sub": adm_sub,
            "already_open": already_open,
            "reused_ev_250ms": reused_250,
            "fr100_active": fr100_act,
            "late_gt250_onset": late_gt250,
            "wrong_octave_s2_0": wrong_oct_s2,
            "wrong_octave_ol": wrong_oct_ol,
            "short_le30ms": short_le30,
            "reg": reg,
            "dur_bin": dbin,
            "prev_same_pitch_le250ms": prev_same_pitch_le250[gi],
        })

        # `sensitivity_nearest_any` record (unrestricted nearest event in `T(g)`)
        if best_any_err <= tol_50:
            clsa = "matched"
            laga: Optional[float] = None
        elif best_any_err <= tol_250:
            clsa = "timing"
            laga = best_any_dt_s * 1000.0
        elif in_ol0 or in_rc2:
            clsa = "admission"
            laga = None
        else:
            clsa = "representation"
            laga = None

        recs_any.append({
            "cls": clsa,
            "lag_ms": laga,
            "adm_sub": adm_sub,
            "already_open": already_open,
            "reused_ev_250ms": False,  # Any event within tol_250 is matched/timing under nearest_any
            "fr100_active": fr100_act,
            "late_gt250_onset": late_gt250,
            "wrong_octave_s2_0": wrong_oct_s2,
            "wrong_octave_ol": wrong_oct_ol,
            "short_le30ms": short_le30,
            "reg": reg,
            "dur_bin": dbin,
        })

    return {
        "recs_1to1": recs_1to1,
        "recs_any": recs_any,
        "n_pass3": int(n_pass3),
        "max_cl_diff_s": float(max_cl_diff_s),
        "n_zero_fr100": int(n_zero_fr100),
    }


# =============================================================================
# 3. Pre-Registered Unrounded `float64` Routing Rule & Mix-Level Summary
# =============================================================================
def _evaluate_routing_from_counts(
    n_timing: int,
    n_admission: int,
    n_representation: int,
    adm_already_open: int,
    axis_field_name: str = "selected_axis_1to1",
) -> Dict[str, Any]:
    """Exhaustive, mutually exclusive unrounded-`float64` routing rule (`G06_S3_PROTOCOL.md v1.2 §1`)."""
    n_miss = int(n_timing) + int(n_admission) + int(n_representation)
    assert n_miss > 0, "Cannot evaluate routing with n_miss == 0!"
    ft = float(n_timing) / float(n_miss)
    fa = float(n_admission) / float(n_miss)
    fr = float(n_representation) / float(n_miss)
    non_glue_adm_frac = float(int(n_admission) - int(adm_already_open)) / float(n_miss)

    items = sorted(
        [("timing", ft), ("admission", fa), ("representation", fr)],
        key=lambda kv: (-kv[1], ROUTING_PRIORITY[kv[0]]),
    )
    (c1, f1), (c2, f2), _ = items
    margin = f1 - f2

    if f1 >= 0.40 and margin >= 0.05:
        selected = ROUTING_AXIS[c1]
        used_tie = False
        tie_branch: Optional[str] = None
    elif f1 >= 0.40 and margin < 0.05:
        used_tie = True
        top2 = {c1, c2}
        if top2 == {"timing", "admission"}:
            selected = "AXIS_ADMISSION" if (fa > ft and non_glue_adm_frac >= 0.25) else "AXIS_TIMING"
            tie_branch = "T1"
        elif top2 == {"admission", "representation"}:
            selected = "AXIS_ADMISSION"
            tie_branch = "T2"
        elif top2 == {"timing", "representation"}:
            selected = "AXIS_TIMING"
            tie_branch = "T3"
        else:
            raise AssertionError(f"Unreachable top2: {top2}")
    else:
        # Case 3: `f1 < 0.40`
        used_tie = True
        if margin < 0.05:
            if (f1 - ft) < 0.05:
                selected = "AXIS_TIMING"
            else:
                assert (f1 - fa) < 0.05, f"Simplex invariant violated: {(ft, fa, fr)}"
                selected = "AXIS_ADMISSION"
            tie_branch = "T4_near_tie"
        else:
            selected = ROUTING_AXIS[c1]
            tie_branch = "T4_plurality"

    return {
        "f_timing": round(ft, 6),
        "f_admission": round(fa, 6),
        "f_representation": round(fr, 6),
        "max_class": c1,
        "max_frac": round(f1, 6),
        "runner_up_class": c2,
        "runner_up_frac": round(f2, 6),
        "margin": round(margin, 6),
        "used_tie_rule": bool(used_tie),
        "tie_branch": tie_branch,
        "non_glue_adm_frac": round(non_glue_adm_frac, 6),
        axis_field_name: selected,
    }


def _compute_mix_level_summary(mix_buckets: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Mix-level unrounded `float64` summaries & exact-integer dominance (`v1.2 L165`)."""
    n_mixes = len(mix_buckets)
    with_miss = [b for b in mix_buckets if int(b["n_miss"]) > 0]
    n_wm = len(with_miss)

    def _dist_stats(cls_key: str) -> Dict[str, Optional[float]]:
        if n_wm == 0:
            return {"mean": None, "median": None, "q25": None, "q75": None, "iqr": None}
        vals = np.asarray(
            [float(b[cls_key]) / float(b["n_miss"]) for b in with_miss],
            dtype=np.float64,
        )
        q25 = float(np.percentile(vals, 25.0, method="linear"))
        q75 = float(np.percentile(vals, 75.0, method="linear"))
        return {
            "mean": round(float(np.mean(vals)), 6),
            "median": round(float(np.median(vals)), 6),
            "q25": round(q25, 6),
            "q75": round(q75, 6),
            "iqr": round(q75 - q25, 6),
        }

    dom_t = dom_a = dom_r = dom_tie = 0
    for b in with_miss:
        cnts = (
            ("timing", int(b["n_timing"])),
            ("admission", int(b["n_admission"])),
            ("representation", int(b["n_representation"])),
        )
        mx = max(v for _, v in cnts)
        winners = [c for c, v in cnts if v == mx]
        if len(winners) > 1:
            dom_tie += 1
        elif winners[0] == "timing":
            dom_t += 1
        elif winners[0] == "admission":
            dom_a += 1
        else:
            dom_r += 1
    assert dom_t + dom_a + dom_r + dom_tie == n_wm

    return {
        "n_mixes": int(n_mixes),
        "n_mixes_with_miss": int(n_wm),
        "f_timing": _dist_stats("n_timing"),
        "f_admission": _dist_stats("n_admission"),
        "f_representation": _dist_stats("n_representation"),
        "n_mix_dom_timing": int(dom_t),
        "n_mix_dom_admission": int(dom_a),
        "n_mix_dom_representation": int(dom_r),
        "n_mix_dom_tie": int(dom_tie),
    }


def _finalize_e95_g2_slice(recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Finalize one Entry 095 Ruling 4 (`E95-G2`) carry-over slice."""
    n_adm = 0
    adm_prev = 0
    n_rep = 0
    rep_prev = 0
    for r in recs:
        if r["cls"] == "admission":
            n_adm += 1
            adm_prev += int(r["prev_same_pitch_le250ms"])
        elif r["cls"] == "representation":
            n_rep += 1
            rep_prev += int(r["prev_same_pitch_le250ms"])
    return {
        "n_admission": int(n_adm),
        "adm_prev_same_pitch_le250ms": int(adm_prev),
        "adm_prev_same_pitch_le250ms_frac": round(adm_prev / n_adm, 6) if n_adm > 0 else None,
        "n_representation": int(n_rep),
        "rep_prev_same_pitch_le250ms": int(rep_prev),
        "rep_prev_same_pitch_le250ms_frac": round(rep_prev / n_rep, 6) if n_rep > 0 else None,
    }


# =============================================================================
# 4. Reusable Multi-Phase `spawn` IPC Selftest Worker (`ST0-4`)
# =============================================================================
def _selftest_ipc_worker(wid: int, br_str: str, work_q: Any, out_q: Any) -> None:
    """Windows `spawn` worker proving multi-phase drain + sentinel order + zero-audio inheritance."""
    t0 = time.perf_counter()
    try:
        install_audit_guard(
            f"G06_S3_0_ST04_W{wid}",
            allow_public_receipts=False,
            branch_prefix=br_str,
            block_audio_opens=True,
            block_s2_preds=True,
        )
        # Verify worker inherits both the 21-event guard and zero-audio `.wav` open block
        probe_wav_blocked = False
        try:
            with open("__st04_synthetic_probe__.wav", "rb"):
                pass
        except PermissionError:
            probe_wav_blocked = True

        probe_blind_blocked = False
        try:
            os.stat(os.path.join(br_str, "benchmarks", "G06", "tier_b_blind_v6"))
        except PermissionError:
            probe_blind_blocked = True

        probe_lstat_blocked = False
        try:
            os.lstat(os.path.join(br_str, "benchmarks", "G05", "tier_b_blind_v5"))
        except PermissionError:
            probe_lstat_blocked = True

        # Reset expected probe increments so `normal_blocked` counts strictly real work violations
        _AUDIT_STATE["blocked"] = 0
        _AUDIT_STATE["audio_attempted"] = 0
        _AUDIT_STATE["blocked_events"].clear()

        out_q.put((
            "INIT",
            wid,
            round(time.perf_counter() - t0, 4),
            bool(probe_wav_blocked and probe_blind_blocked and probe_lstat_blocked),
        ))

        while True:
            job = work_q.get()
            if job is None:
                break
            phase = str(job["phase"])
            item_id = str(job["id"])
            delay_s = float(job.get("delay_s", 0.0))
            if delay_s > 0.0:
                time.sleep(delay_s)
            val = int(job["x"]) * 3 + (1 if phase == "P1" else 2)
            tag = "ITEM_P1" if phase == "P1" else "ITEM_P2"
            out_q.put((tag, wid, item_id, val))

        out_q.put(("DONE", wid, round(time.perf_counter() - t0, 4), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


def _drain_ipc_phase(
    procs: Sequence[Any],
    out_q: Any,
    expected_tag: str,
    n_expected: int,
    timeout_s: float,
    inits_out: Optional[List[Tuple[int, bool]]] = None,
) -> Dict[str, int]:
    res: Dict[str, int] = {}
    t_start = time.perf_counter()
    nw = len(procs)
    n_init = 0
    while len(res) < n_expected or (inits_out is not None and n_init < nw):
        if time.perf_counter() - t_start > timeout_s:
            raise TimeoutError(f"ST0-4 phase {expected_tag} timed out ({len(res)}/{n_expected})")
        try:
            msg = out_q.get(timeout=1.0)
        except queue.Empty:
            dead = [p.pid for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
            if dead:
                raise RuntimeError(f"ST0-4 worker crashed: pids={dead}")
            continue
        tag = msg[0]
        if tag == "INIT":
            n_init += 1
            if inits_out is not None:
                inits_out.append((int(msg[1]), bool(msg[3])))
        elif tag == expected_tag:
            res[str(msg[2])] = int(msg[3])
        elif tag == "ERR":
            raise RuntimeError(f"ST0-4 worker {msg[1]} error:\n{msg[2]}")
        else:
            raise RuntimeError(f"Unexpected tag {tag!r} while draining {expected_tag}")
    return res


# =============================================================================
# 5. Mandatory `--selftest` (`ST0-1..ST0-6`, Zero Audio, Zero `s2_preds` Open)
# =============================================================================
def run_selftest(br: Path, self_p: Path) -> int:
    t0 = time.perf_counter()
    root = br.parents[1]
    s3_dir = br / "studies/G06_S3_attribution_clustering"
    run_dir_pre = (s3_dir / "run_s3_0").exists()
    board_p = root / "coordination/board.json"
    board_sha_pre = sha256_file(board_p) if board_p.is_file() else None

    install_audit_guard(
        "G06_S3_0_SELFTEST",
        allow_public_receipts=True,
        branch_prefix=str(br.resolve()),
        block_audio_opens=True,
        block_s2_preds=True,
    )

    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    g03_s2 = load_mod("g03_s2_st", tracked["G03_S2"], exp_shas["G03_S2"])

    # [PASS 1] ST0-1: Synthetic 4-class partition, `G02_TB` `k - 12`, `Fr100`, `round(on, 4)`, `E95-G2`
    syn_evs_g = [
        {"pitch_midi": 60, "onset_s": 0.12, "offset_s": 0.45},
        {"pitch_midi": 48, "onset_s": 0.80, "offset_s": 1.35},
    ]
    assert np.array_equal(_events_to_grid100_88(syn_evs_g, 2.0), g03_s2.events_to_grid100(syn_evs_g, 2.0)), (
        "ST0-1: events_to_grid100 parity mismatch vs frozen g03_s2!"
    )

    # Synthetic Mix A (`G06_TB`): covers (i)-(vi), (viii), (ix), and (x) E95-G2 carry-over
    cl_a = [0.1000, 0.2345, 0.2346, 0.6000, 1.0000, 1.5000, 2.0000, 2.5000, 3.0000, 3.5000, 4.0000, 4.5000]
    gt_a = [
        # 0: exact +-50ms matched (C4=60, dur=400ms, ends at 0.50 -> 100ms before note 3 at 0.60 -> E95-G2!)
        {"pitch_snd": 60, "onset_s": 0.1000, "offset_s": 0.5000, "sounding_class": "faithful_0"},
        # 1: round down 0.23454 -> 0.2345 (cl=1), early -120ms timing (E4=64)
        {"pitch_snd": 64, "onset_s": 0.23454, "offset_s": 0.5500, "sounding_class": "faithful_0"},
        # 2: round up 0.23456 -> 0.2346 (cl=2), late +180ms timing (G4=67)
        {"pitch_snd": 67, "onset_s": 0.23456, "offset_s": 0.7000, "sounding_class": "faithful_0"},
        # 3: admission (adm_both) with already_open=True, fr100=True, late_gt250=False, E95-G2=True (prev note 0 ended 0.50 >= 0.60-0.25)
        {"pitch_snd": 60, "onset_s": 0.6000, "offset_s": 0.9000, "sounding_class": "faithful_0"},
        # 4: admission (adm_rc2_only) with genuine +320ms late onset, already_open=False, fr100=True, E95-G2=False (prev note 3 ended 0.90 < 1.50-0.25=1.25)
        {"pitch_snd": 60, "onset_s": 1.5000, "offset_s": 2.2000, "sounding_class": "faithful_0"},
        # 5: admission (adm_ol0_only) with 20ms short duration (short_le30ms=True, zero Fr100 bin centers in [1.00, 1.02))
        {"pitch_snd": 72, "onset_s": 1.0000, "offset_s": 1.0200, "sounding_class": "faithful_0"},
        # 6: matched note ending at 2.45 (precedes note 7 rep at 2.50 -> E95-G2 rep=True!)
        {"pitch_snd": 50, "onset_s": 2.0000, "offset_s": 2.4500, "sounding_class": "faithful_0"},
        # 7: representation with wrong_octave_s2_0 (+12 -> 62) & wrong_octave_ol (+12 -> 62) & E95-G2=True
        {"pitch_snd": 50, "onset_s": 2.5000, "offset_s": 2.8500, "sounding_class": "faithful_0"},
        # 8: simultaneous same-onset control (3.00) with note 9 (3.00) -> h.onset_s == g.onset_s must NOT trigger E95-G2
        {"pitch_snd": 55, "onset_s": 3.0000, "offset_s": 3.4000, "sounding_class": "faithful_0"},
        {"pitch_snd": 55, "onset_s": 3.0000, "offset_s": 3.4000, "sounding_class": "faithful_0"},
        # 10: control admission note at 4.00 (>250ms after note 8/9 ended at 3.40) -> E95-G2=False
        {"pitch_snd": 55, "onset_s": 4.0000, "offset_s": 4.3000, "sounding_class": "faithful_0"},
    ]
    ev_a = [
        {"pitch_midi": 60, "onset_s": 0.110, "offset_s": 0.850},   # matches note 0, stays open across note 3 (0.60)
        {"pitch_midi": 64, "onset_s": 0.11454, "offset_s": 0.400}, # early -120ms for note 1
        {"pitch_midi": 67, "onset_s": 0.41456, "offset_s": 0.650}, # late +180ms for note 2
        {"pitch_midi": 60, "onset_s": 1.820, "offset_s": 2.150},   # genuine +320ms late onset inside note 4 [1.50, 2.20)
        {"pitch_midi": 50, "onset_s": 2.010, "offset_s": 2.400},   # matches note 6
        {"pitch_midi": 62, "onset_s": 2.510, "offset_s": 2.800},   # +12 wrong-octave S2-0 for note 7 (50)
    ]
    ol0_a = [{"frame_idx": i, "pitches": []} for i in range(len(cl_a))]
    rc2_a = [{"frame_idx": i, "pitches": []} for i in range(len(cl_a))]
    ol0_a[3]["pitches"] = [60]       # cl 0.60 -> adm_both (note 3)
    rc2_a[3]["pitches"] = [60]
    rc2_a[5]["pitches"] = [60]       # cl 1.50 -> adm_rc2_only (note 4)
    ol0_a[4]["pitches"] = [72]       # cl 1.00 -> adm_ol0_only (note 5)
    rc2_a[7]["pitches"] = [62]       # cl 2.50 -> +12 wrong_octave_ol for note 7 (50)
    ol0_a[8]["pitches"] = [55]       # cl 3.00 -> adm_both for notes 8 & 9
    rc2_a[8]["pitches"] = [55]
    rc2_a[10]["pitches"] = [55]      # cl 4.00 -> adm_rc2_only for note 10

    # Verify round(on, 4) alignment explicitly for (viii)
    assert _align_note_to_cluster(0.23454, cl_a)[0] == 1, "ST0-1(viii): 0.23454 must round down to cl 1"
    assert _align_note_to_cluster(0.23456, cl_a)[0] == 2, "ST0-1(viii): 0.23456 must round up to cl 2"

    res_a = _attribute_mix("G06_TB", 5.0, gt_a, cl_a, ev_a, ol0_a, rc2_a)
    acc_a = _new_bucket_acc()
    for r in res_a["recs_1to1"]:
        _add_note_record(acc_a, r)
    bk_a = _finalize_bucket(acc_a)
    assert bk_a["n_gt"] == 11 and bk_a["n_matched"] == 2 and bk_a["n_timing"] == 2
    assert bk_a["n_admission"] == 6 and bk_a["n_representation"] == 1
    assert bk_a["timing_early"] == 1 and bk_a["timing_late"] == 1
    assert bk_a["adm_both"] == 3 and bk_a["adm_rc2_only"] == 2 and bk_a["adm_ol0_only"] == 1
    assert bk_a["adm_s2_0_already_open"] == 1 and bk_a["adm_s2_0_late_gt250_onset"] == 1
    assert bk_a["adm_s2_0_fr100_active"] == 2 and bk_a["adm_short_le30ms"] == 1
    assert bk_a["rep_wrong_octave_s2_0"] == 1 and bk_a["rep_wrong_octave_ol"] == 1
    assert res_a["n_zero_fr100"] == 1
    # Verify exact note-level flags on note 3 (glue) vs note 4 (late) & E95-G2 carry-over
    assert res_a["recs_1to1"][3]["already_open"] and res_a["recs_1to1"][3]["fr100_active"] and not res_a["recs_1to1"][3]["late_gt250_onset"]
    assert res_a["recs_1to1"][4]["late_gt250_onset"] and not res_a["recs_1to1"][4]["already_open"] and res_a["recs_1to1"][4]["fr100_active"]
    e95_a = _finalize_e95_g2_slice(res_a["recs_1to1"])
    assert e95_a["adm_prev_same_pitch_le250ms"] == 1, f"ST0-1(E95-G2) adm fail: {e95_a}"
    assert e95_a["rep_prev_same_pitch_le250ms"] == 1, f"ST0-1(E95-G2) rep fail: {e95_a}"

    # Synthetic Mix B (`G02_TB`): covers (vii) Pass 3 `k - 12`, Pass 2b `k - 12`, and `[M-S3-P-R2-N1]` `k - 36` exclusion
    cl_b = [0.2000, 0.8000, 1.5000]
    gt_b = [
        {"pitch_snd": 60, "onset_s": 0.2000, "offset_s": 0.5000, "sounding_class": "octave_doubled_0_m12"},  # Pass 3 match at 48
        {"pitch_snd": 62, "onset_s": 0.8000, "offset_s": 1.1000, "sounding_class": "octave_doubled_0_m12"},  # Pass 2b timing at 50 (+120ms)
        {"pitch_snd": 64, "onset_s": 1.5000, "offset_s": 1.8000, "sounding_class": "octave_doubled_0_m12"},  # rep; ev at k-36=28 must NOT count as wrong_oct!
    ]
    ev_b = [
        {"pitch_midi": 48, "onset_s": 0.2200, "offset_s": 0.4500},
        {"pitch_midi": 50, "onset_s": 0.9200, "offset_s": 1.1500},
        {"pitch_midi": 28, "onset_s": 1.5100, "offset_s": 1.7500},  # k-36 = 64-36 = 28 (must NOT trigger wrong_octave!)
    ]
    ol0_b = [{"frame_idx": i, "pitches": []} for i in range(3)]
    rc2_b = [{"frame_idx": i, "pitches": []} for i in range(3)]
    res_b = _attribute_mix("G02_TB", 2.0, gt_b, cl_b, ev_b, ol0_b, rc2_b)
    assert res_b["n_pass3"] == 1
    assert res_b["recs_1to1"][0]["cls"] == "matched"
    assert res_b["recs_1to1"][1]["cls"] == "timing" and abs(res_b["recs_1to1"][1]["lag_ms"] - 120.0) < 1e-6
    assert res_b["recs_1to1"][2]["cls"] == "representation" and not res_b["recs_1to1"][2]["wrong_octave_s2_0"]

    # Synthetic `G01_TB` sequential GT-order strict-`<` tie-break & `G03_TB` `0.050 + 1e-9` tolerance checks
    ug_g1, up_g1, _ = _step1_match_suite_native(
        "G01_TB",
        [{"pitch_snd": 60, "onset_s": 0.500}, {"pitch_snd": 60, "onset_s": 0.520}],
        [{"pitch_midi": 60, "onset_s": 0.540}, {"pitch_midi": 60, "onset_s": 0.510}],
    )
    assert ug_g1 == {0, 1} and up_g1 == {0, 1}
    ug_g1_t, _, _ = _step1_match_suite_native(
        "G01_TB",
        [{"pitch_snd": 60, "onset_s": 0.500}],
        [{"pitch_midi": 60, "onset_s": 0.550 + 5e-10}],
    )
    assert len(ug_g1_t) == 0, "G01_TB tol_50 must be strict <= 0.050"
    ug_g3_t, _, _ = _step1_match_suite_native(
        "G03_TB",
        [{"pitch_snd": 60, "onset_s": 0.500}],
        [{"pitch_midi": 60, "onset_s": 0.550 + 5e-10}],
    )
    assert ug_g3_t == {0}, "G03_TB tol_50 must be <= 0.050 + 1e-9"
    print("[PASS 1] ST0-1: 4-class partition, Fr100 parity, G01/G02/G03 matchers, round(on,4), E95-G2 carry-over exact")

    # [PASS 2] ST0-2: 1-to-1 vs `sensitivity_nearest_any` repeated-note tie divergence (`d_matched == +2`)
    cl_2 = [0.5000, 0.5350]
    gt_2 = [
        {"pitch_snd": 60, "onset_s": 0.5000, "offset_s": 0.7000, "sounding_class": "faithful_0"},
        {"pitch_snd": 60, "onset_s": 0.5350, "offset_s": 0.7500, "sounding_class": "faithful_0"},
        {"pitch_snd": 67, "onset_s": 0.5000, "offset_s": 0.7000, "sounding_class": "faithful_0"},
        {"pitch_snd": 67, "onset_s": 0.5350, "offset_s": 0.7500, "sounding_class": "faithful_0"},
    ]
    ev_2 = [
        {"pitch_midi": 60, "onset_s": 0.5175, "offset_s": 0.7200},
        {"pitch_midi": 67, "onset_s": 0.5175, "offset_s": 0.7200},
    ]
    ol0_2 = [{"frame_idx": 0, "pitches": [60]}, {"frame_idx": 1, "pitches": [60]}]
    rc2_2 = [{"frame_idx": 0, "pitches": [60]}, {"frame_idx": 1, "pitches": [60]}]
    res_2 = _attribute_mix("G06_TB", 1.0, gt_2, cl_2, ev_2, ol0_2, rc2_2)
    a1, a2 = _new_bucket_acc(), _new_bucket_acc()
    for r in res_2["recs_1to1"]:
        _add_note_record(a1, r)
    for r in res_2["recs_any"]:
        _add_note_record(a2, r)
    b1, b2 = _finalize_bucket(a1), _finalize_bucket(a2)
    assert b1["n_matched"] == 2 and b1["n_admission"] == 1 and b1["n_representation"] == 1
    assert b1["adm_reused_ev_250ms"] == 1 and b1["rep_reused_ev_250ms"] == 1
    assert b2["n_matched"] == 4 and b2["n_miss"] == 0 and (b2["n_matched"] - b1["n_matched"]) == 2
    print("[PASS 2] ST0-2: 1to1 vs nearest_any tie divergence exact (adm/rep reused_ev_250ms=1/1, d_matched=+2)")

    # [PASS 3] ST0-3: All `10` routing branches + full `45,451`-point 3-simplex disjointness & exhaustiveness
    st03_cases = [
        ("clear_tim", (500, 300, 200, 50), ("AXIS_TIMING", False, None)),
        ("clear_adm", (200, 500, 300, 100), ("AXIS_ADMISSION", False, None)),
        ("clear_rep", (200, 300, 500, 50), ("AXIS_REPRESENTATION", False, None)),
        ("T1_adm", (410, 430, 160, 130), ("AXIS_ADMISSION", True, "T1")),    # non_glue = 0.30 >= 0.25
        ("T1_tim", (410, 430, 160, 230), ("AXIS_TIMING", True, "T1")),       # non_glue = 0.20 < 0.25
        ("T2", (160, 430, 410, 100), ("AXIS_ADMISSION", True, "T2")),
        ("T3", (410, 160, 430, 50), ("AXIS_TIMING", True, "T3")),
        ("T4_nt_3way_t", (340, 330, 330, 50), ("AXIS_TIMING", True, "T4_near_tie")),
        ("T4_nt_3way_r", (330, 330, 340, 50), ("AXIS_TIMING", True, "T4_near_tie")),
        ("T4_nt_adm_rep", (250, 360, 390, 50), ("AXIS_ADMISSION", True, "T4_near_tie")),
        ("T4_plur_rep", (280, 330, 390, 50), ("AXIS_REPRESENTATION", True, "T4_plurality")),
    ]
    for nm, (nt, na, nr, ag), (exp_ax, exp_ut, exp_tb) in st03_cases:
        out_r = _evaluate_routing_from_counts(nt, na, nr, ag)
        got_t = (out_r["selected_axis_1to1"], out_r["used_tie_rule"], out_r["tie_branch"])
        assert got_t == (exp_ax, exp_ut, exp_tb), f"ST0-3 fail on {nm}: {got_t} != {(exp_ax, exp_ut, exp_tb)}"

    grid_n = 300
    tb_cnts: Dict[Optional[str], int] = {}
    for i in range(grid_n + 1):
        for j in range(grid_n + 1 - i):
            k_g = grid_n - i - j
            ro = _evaluate_routing_from_counts(i, j, k_g, j // 5)
            tb_cnts[ro["tie_branch"]] = tb_cnts.get(ro["tie_branch"], 0) + 1
    assert sum(tb_cnts.values()) == (grid_n + 1) * (grid_n + 2) // 2
    assert all(tb_cnts.get(k_b, 0) > 0 for k_b in (None, "T1", "T2", "T3", "T4_near_tie", "T4_plurality"))
    print(f"[PASS 3] ST0-3: 11/11 routing cases & 45,451-pt simplex grid exhaustive/disjoint ({tb_cnts})")

    # [PASS 4] ST0-4: Multi-phase `spawn` IPC straggler + sentinel-shutdown + worker zero-audio inheritance
    ctx = mp.get_context("spawn")
    wq, oq = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=_selftest_ipc_worker, args=(wid, str(br.resolve()), wq, oq)) for wid in range(2)]
    try:
        for p in procs:
            p.start()
        for idx_i in range(6):
            wq.put({"phase": "P1", "id": f"p1_{idx_i}", "x": idx_i, "delay_s": 0.15 if idx_i == 0 else 0.01})
        inits_st4: List[Tuple[int, bool]] = []
        r_p1 = _drain_ipc_phase(procs, oq, "ITEM_P1", 6, 15.0, inits_out=inits_st4)
        assert len(inits_st4) == 2 and all(ok for _, ok in inits_st4), f"ST0-4 worker guard probe failed: {inits_st4}"
        assert all(r_p1[f"p1_{i}"] == i * 3 + 1 for i in range(6))

        for idx_i in range(6):
            wq.put({"phase": "P2", "id": f"p2_{idx_i}", "x": idx_i, "delay_s": 0.15 if idx_i == 0 else 0.01})
        r_p2 = _drain_ipc_phase(procs, oq, "ITEM_P2", 6, 15.0)
        assert all(r_p2[f"p2_{i}"] == i * 3 + 2 for i in range(6))

        # Strictly AFTER Phase 2 drain completes, send `nw` `None` sentinels
        for _ in range(2):
            wq.put(None)
        done_w: Dict[int, int] = {}
        t_sh = time.perf_counter()
        while len(done_w) < 2:
            assert time.perf_counter() - t_sh < 10.0, "ST0-4 shutdown timeout"
            msg = oq.get(timeout=5.0)
            assert msg[0] == "DONE", f"ST0-4 unexpected shutdown tag: {msg!r}"
            done_w[int(msg[1])] = int(msg[3])
        assert all(v == 0 for v in done_w.values()), f"ST0-4 worker_blocked nonzero: {done_w}"
        for p in procs:
            p.join(timeout=10.0)
            assert p.exitcode == 0, f"ST0-4 worker exitcode={p.exitcode}"
        procs = []
    finally:
        for p in procs:
            if p.is_alive():
                try:
                    p.terminate()
                except OSError:
                    pass
    print("[PASS 4] ST0-4: 2-worker spawn 2-phase IPC straggler + sentinel shutdown + worker zero-audio guard PASS")

    # [PASS 5] ST0-5: Dual audit hooks (`hk_m`/`hk_w`), zero-audio ext block, `>= 80` SHAs, `11` negative seal cases
    st_m: Dict[str, Any] = {"blocked": 0, "audio_attempted": 0, "s2_preds_opened": 0, "blocked_events": []}
    st_w: Dict[str, Any] = {"blocked": 0, "audio_attempted": 0, "s2_preds_opened": 0, "blocked_events": []}
    br_s = str(br.resolve())
    hk_m = _make_audit_hook("ST_M", True, st_m, branch_prefix=br_s, block_audio_opens=True, block_s2_preds=True)
    hk_w = _make_audit_hook("ST_W", False, st_w, branch_prefix=br_s, block_audio_opens=True, block_s2_preds=True)

    # `hk_m` allows public G06 seal RO, blocks write/dotdot/blind/private/audio/s2_preds; `hk_w` blocks receipt too
    pub_seal_a = str((br / "benchmarks/G06/tier_a_g06_blind_seal_receipt.json").resolve())
    hk_m("open", (pub_seal_a, "r"))
    for hk, ev_n, ev_a in (
        (hk_w, "open", (pub_seal_a, "r")),
        (hk_m, "open", (pub_seal_a, "w")),
        (hk_m, "open", (str(br / "benchmarks/G06/../G06/tier_a_g06_blind_seal_receipt.json"), "r")),
        (hk_m, "os.stat", (str(br / "benchmarks/G06/tier_b_blind_v6"),)),
        (hk_m, "os.lstat", (str(br / "benchmarks/G05/tier_b_blind_v5"),)),
        (hk_m, "open", (str(br / _PRIV_TOK / "x.json"), "r")),
        (hk_m, "open", (str(root / "AB-Lab/x.txt"), "r")),
        (hk_m, "open", (str(root / "R71-Branch-G/immutable_export/x.txt"), "r")),
        (hk_m, "open", ("dummy.wav", "rb")),
        (hk_m, "os.open", ("dummy.flac", os.O_RDONLY)),
        (hk_m, "open", ("dummy.npy", "rb")),
        (hk_m, "open", ("dummy.npz", "rb")),
        (hk_m, "open", ("dummy.aiff", "rb")),
        (hk_m, "open", ("dummy.mp3", "rb")),
        (hk_m, "open", ("dummy.ogg", "rb")),
        (hk_m, "open", (str(br / "studies/G06_S2_dual_clock/run_s2/g06_s2_predictions.json"), "r")),
    ):
        try:
            hk(ev_n, ev_a)
            raise RuntimeError(f"ST0-5 hook missed {ev_n} {ev_a}")
        except PermissionError:
            pass

    # Verify live `io.FileIO` / `open` / `os.open` fire the installed zero-audio audit hook
    blk_before = int(_AUDIT_STATE["blocked"])
    aud_before = int(_AUDIT_STATE["audio_attempted"])
    for fn_probe in (
        lambda: open("__st05_live__.wav", "rb"),
        lambda: io.FileIO("__st05_live__.npz", "r"),
        lambda: os.open("__st05_live__.flac", os.O_RDONLY),
    ):
        try:
            fn_probe()
            raise RuntimeError("ST0-5 live hook missed zero-audio probe!")
        except PermissionError:
            pass
    assert int(_AUDIT_STATE["blocked"]) == blk_before + 3 and int(_AUDIT_STATE["audio_attempted"]) == aud_before + 3
    _AUDIT_STATE["blocked"] = blk_before
    _AUDIT_STATE["audio_attempted"] = aud_before
    _AUDIT_STATE["blocked_events"] = _AUDIT_STATE["blocked_events"][:blk_before]

    # Validate live `G06` seals + reject all `11` negative seal cases
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    neg_seals: List[Dict[str, Any]] = [
        {"queries_opened": True, "permanently_retired": False, "retries": 0, "file_sha256": {"a": "b"}},
        {"queries_opened": 1, "permanently_retired": False, "retries": 0, "file_sha256": {"a": "b"}},
        {"queries_opened": "0", "permanently_retired": False, "retries": 0, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "permanently_retired": True, "retries": 0, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "retries": 0, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "permanently_retired": False, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "permanently_retired": False, "retries": 1, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "permanently_retired": False, "retries": True, "file_sha256": {"a": "b"}},
        {"queries_opened": 0, "permanently_retired": False, "retries": 0},
        {"queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": {}},
        {"queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": "bad"},
    ]
    assert len(neg_seals) == 11
    for ni, nrc in enumerate(neg_seals):
        try:
            _check_seal_receipt(nrc, f"neg_{ni}")
            raise RuntimeError(f"ST0-5 accepted negative seal #{ni}")
        except AssertionError:
            pass

    # Verify static SHA partition (`86 >= 80`) & on-disk SHAs (`85/86`, skipping `g06_s2_predictions.json` open!)
    bd_st = _partition_sha_breakdown(list(tracked.keys()), set())
    for k, exp_h in exp_shas.items():
        if k == "g06_s2_predictions":
            continue
        assert sha256_file(tracked[k]) == exp_h, f"ST0-5 SHA mismatch on {k}"
    assert int(_AUDIT_STATE["s2_preds_opened"]) == 0, "g06_s2_predictions.json was opened during --selftest!"

    # Verify `--out-dir` guard
    for bad_od in (
        br / "studies/G06_S2_dual_clock/run_s3_0",
        br / "studies/G06_S3_attribution_clustering",
        br / "studies/G06_S3_attribution_clustering/blind_out",
        br / "studies/G06_S3_attribution_clustering" / _PRIV_TOK,
    ):
        try:
            _validate_out_dir(br, bad_od)
            raise RuntimeError(f"ST0-5 accepted bad --out-dir: {bad_od}")
        except ValueError:
            pass
    _validate_out_dir(br, s3_dir / "run_s3_0")
    print(f"[PASS 5] ST0-5: dual hooks, live FileIO/open zero-audio block, 11 neg seals, {len(tracked)} static SHAs ({bd_st}), 0 s2_preds opens")

    # [PASS 6] ST0-6: AST zero-audio static check, file hygiene, JSON hygiene, `.tmp` cleanup, zero writes & 5-tree `__pycache__`
    raw_self = self_p.read_bytes()
    assert b"\r" not in raw_self and raw_self.endswith(b"\n") and b"\x40" not in raw_self, "ST0-6 self file hygiene fail"
    tree = ast.parse(raw_self.decode("utf-8"), filename=str(self_p))
    top_exprs = [
        n for n in tree.body
        if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    assert not top_exprs, f"ST0-6 non-docstring top-level expressions: {top_exprs}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in FORBIDDEN_AUDIO_IMPORTS, f"ST0-6 forbidden audio import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod_nm = str(node.module or "")
            assert mod_nm not in FORBIDDEN_AUDIO_IMPORTS and not mod_nm.startswith("soundfile"), (
                f"ST0-6 forbidden audio from-import: {mod_nm}"
            )
            if mod_nm == "scipy.io":
                for alias in node.names:
                    assert alias.name != "wavfile", "ST0-6 forbidden scipy.io.wavfile import"
            if mod_nm == "numpy":
                for alias in node.names:
                    assert alias.name != "load", "ST0-6 forbidden from numpy import load"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                if isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
                    raise AssertionError("ST0-6 forbidden np.load call detected!")

    for bad_obj in (
        {_FORB_KEY_SL: "x"}, {_FORB_KEY_PD: 1}, {"_priv": 1}, {"x": float("nan")},
        {"x": "NaN"}, {"x": "Inf"}, {"x": "a\x40b"}, {"x": _FORB_SUBSTRS[0]}, {_FORB_SUBSTRS[1]: 1},
    ):
        try:
            _check_json_hygiene(bad_obj)
            raise RuntimeError(f"ST0-6 hygiene missed {bad_obj}")
        except AssertionError:
            pass

    # Verify atomic writer cleans `.tmp` in isolated tempdir (zero writes to repo!)
    with tempfile.TemporaryDirectory(prefix="g06_s3_0_st06_") as td:
        tp_out = Path(td) / "test.json"
        _write_json_lf_strict(tp_out, {"ok": True})
        assert tp_out.is_file() and not tp_out.with_suffix(".json.tmp").exists()

    assert (s3_dir / "run_s3_0").exists() == run_dir_pre, "ST0-6 run_s3_0/ created during --selftest!"
    if board_sha_pre is not None:
        assert sha256_file(board_p) == board_sha_pre, "ST0-6 board.json modified during --selftest!"
    assert int(_AUDIT_STATE["blocked"]) == 0, f"ST0-6 unexpected audit blocks: {_AUDIT_STATE['blocked_events']}"
    _assert_no_pycache_5trees(br)
    print(f"[PASS 6] ST0-6: AST zero-audio/zero-np.load/top_expr=[], hygiene 9/9, 0 writes, 5-tree __pycache__=[]")
    print(f"ALL 6/6 SELFTEST GATES (ST0-1..ST0-6) PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


# =============================================================================
# 6. Main Execution (Single Read-Only Zero-Audio Stage `S3-0` Run)
# =============================================================================
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06-S3 Stage S3-0 zero-audio per-note loss attribution (dev ONLY).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G06_S3_attribution_clustering/run_s3_0")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = _validate_out_dir(br, args.out_dir)
    install_audit_guard(
        "G06_S3_0_MAIN",
        allow_public_receipts=True,
        branch_prefix=str(br.resolve()),
        block_audio_opens=True,
        block_s2_preds=False,
    )
    t_all = time.perf_counter()

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in exp_shas.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    _assert_no_pycache_5trees(br)

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    board_p = root / "coordination/board.json"
    board_orig: Optional[bytes] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    res_p = out_res / "g06_s3_0_results.json"

    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_s3_0", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {
                    "agent": "gemini",
                    "task": "eval_g06_s3_0",
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bd["active"]["cpu"] = dict(board_own_entry)

        # Strictly AFTER verifying `board.json` `cpu` slot is free
        out_res.mkdir(parents=True, exist_ok=True)

        # Load frozen public metadata builders (zero audio opened)
        ev1 = load_mod("eval_g06_s1_m", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
        s0_mod = load_mod("run_g06_s0_funnel_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_s3_0", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g05": load_mod("ev_g05_s3_0", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_g04": load_mod("ev_g04_s3_0", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
        }
        audit = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        jobs_s1, meta_s1, mpaths_s1 = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
            include_shield=True, include_sweep=True,
        )

        # Track dynamic prior-suite manifest paths in `manifests` bucket (exact `90` total)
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
        assert len(tracked) == EXPECTED_MAIN_SHA_COUNT, (
            f"Expected {EXPECTED_MAIN_SHA_COUNT} total tracked SHAs, got {len(tracked)}"
        )
        sha_breakdown = _partition_sha_breakdown(list(tracked.keys()), dyn_manifest_keys)

        # Map `pub_key -> am` metadata across the `60` `TB` mixes
        pub_to_am: Dict[str, Dict[str, Any]] = {}
        for it in all_items_g6:
            suite = str(it["suite"])
            if not suite.endswith("_TB"):
                continue
            rk = str(it["key"])
            pk = str(s0_mod.sanitize_mix_id(suite, str(it["eid"])))
            am = meta_g6[rk].get("am", {})
            pub_to_am[pk] = dict(am) if isinstance(am, dict) else {}
        tb_pub_keys = sorted(m for m in meta_s1 if str(meta_s1[m]["suite"]).endswith("_TB"))
        assert len(tb_pub_keys) == 60 and set(tb_pub_keys) == set(pub_to_am.keys())

        # Load frozen `G06-S2` results (parity anchors) & predictions (`S2-0`, `S2-OL0`, `S2-RC2`)
        s2_res = json.loads(tracked["g06_s2_results"].read_text(encoding="utf-8"))
        assert s2_res.get("schema") == "g06_s2_results_v1.0"
        s2_preds = json.loads(tracked["g06_s2_predictions"].read_text(encoding="utf-8"))
        assert s2_preds.get("schema") == "g06_s2_predictions_v1.0"
        ta_ev_map = s2_preds["track_a_events"]
        tb_fr_map = s2_preds["track_b_frames"]

        # Accumulators
        acc_tot_1 = {k: _new_bucket_acc() for k in ("all_60", "prior_42", "g06_18")}
        acc_suite_1 = {s: _new_bucket_acc() for s in SUITE_ORDER}
        acc_reg_1 = {r: _new_bucket_acc() for r, _, _ in REG_BOUNDS_4}
        acc_dur_1 = {d: _new_bucket_acc() for d in DUR_KEYS_4}
        acc_g06_sl_1 = {sk: _new_bucket_acc() for sk in G06_18_SLICE_KEYS}

        acc_tot_a = {k: _new_bucket_acc() for k in ("all_60", "prior_42", "g06_18")}
        acc_suite_a = {s: _new_bucket_acc() for s in SUITE_ORDER}
        acc_reg_a = {r: _new_bucket_acc() for r, _, _ in REG_BOUNDS_4}
        acc_dur_a = {d: _new_bucket_acc() for d in DUR_KEYS_4}

        e95_tot_recs: Dict[str, List[Dict[str, Any]]] = {"all_60": [], "prior_42": [], "g06_18": []}
        e95_reg_recs: Dict[str, List[Dict[str, Any]]] = {r: [] for r, _, _ in REG_BOUNDS_4}

        per_mix_out: Dict[str, Dict[str, Any]] = {}
        mix_buckets_all: List[Dict[str, Any]] = []
        mix_buckets_prior: List[Dict[str, Any]] = []
        mix_buckets_g06: List[Dict[str, Any]] = []

        n_gt_excluded_oor = 0
        n_clusters_total = 0
        n_pass3_total = 0
        n_zero_fr100_total = 0
        max_cl_diff_all = 0.0
        n_s2_0_oor = 0
        g2d_03_clusters = -1

        for pk in tb_pub_keys:
            mm = meta_s1[pk]
            suite = str(mm["suite"])
            suite_short = suite[:3]
            dur_s = float(mm["dur_s"])
            clusters = list(mm["clusters"])
            n_clusters_total += len(clusters)
            if pk == "G02_TB::g2d_03":
                g2d_03_clusters = len(clusters)

            raw_notes = list(mm["notes"])
            gt_inrange = [n for n in raw_notes if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
            n_gt_excluded_oor += len(raw_notes) - len(gt_inrange)

            s2_0_evs = list(ta_ev_map[pk]["S2-0"])
            n_s2_0_oor += sum(1 for e in s2_0_evs if not (MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88))
            ol0_frs = list(tb_fr_map[pk]["S2-OL0"])
            rc2_frs = list(tb_fr_map[pk]["S2-RC2"])

            m_res = _attribute_mix(suite, dur_s, gt_inrange, clusters, s2_0_evs, ol0_frs, rc2_frs)
            n_pass3_total += m_res["n_pass3"]
            n_zero_fr100_total += m_res["n_zero_fr100"]
            if m_res["max_cl_diff_s"] > max_cl_diff_all:
                max_cl_diff_all = m_res["max_cl_diff_s"]

            am = pub_to_am[pk]
            n_tracks = int(mm["n_tracks"])
            env_val: Optional[str] = am.get("env") if suite == "G06_TB" else None
            assert env_val in VALID_ENVS, f"Invalid env {env_val!r} on {pk}"
            is_tp_raw = am.get("is_tight_pan")
            is_tight_pan: Optional[bool] = None if is_tp_raw is None else bool(is_tp_raw)
            if suite in ("G01_TB", "G02_TB"):
                assert is_tight_pan is None, f"Expected None is_tight_pan on {pk}"
            is_crisp = am.get("is_crisp_release") if suite == "G06_TB" else None

            g06_slice_keys_m: List[str] = []
            if suite == "G06_TB":
                assert isinstance(is_crisp, bool), f"Expected bool is_crisp_release on {pk}"
                assert isinstance(is_tight_pan, bool), f"Expected bool is_tight_pan on {pk}"
                g06_slice_keys_m.append(f"{n_tracks}trk")
                g06_slice_keys_m.append(f"env_{env_val}")
                g06_slice_keys_m.append("crisp_rel80_T" if is_crisp else "crisp_rel80_F")
                g06_slice_keys_m.append("tight_pan" if is_tight_pan else "wide_pan")

            acc_m = _new_bucket_acc()
            sp_key = "g06_18" if suite == "G06_TB" else "prior_42"
            for r1 in m_res["recs_1to1"]:
                _add_note_record(acc_m, r1)
                _add_note_record(acc_tot_1["all_60"], r1)
                _add_note_record(acc_tot_1[sp_key], r1)
                _add_note_record(acc_suite_1[suite_short], r1)
                _add_note_record(acc_reg_1[r1["reg"]], r1)
                _add_note_record(acc_dur_1[r1["dur_bin"]], r1)
                for sk in g06_slice_keys_m:
                    _add_note_record(acc_g06_sl_1[sk], r1)
                e95_tot_recs["all_60"].append(r1)
                e95_tot_recs[sp_key].append(r1)
                e95_reg_recs[r1["reg"]].append(r1)

            for ra in m_res["recs_any"]:
                _add_note_record(acc_tot_a["all_60"], ra)
                _add_note_record(acc_tot_a[sp_key], ra)
                _add_note_record(acc_suite_a[suite_short], ra)
                _add_note_record(acc_reg_a[ra["reg"]], ra)
                _add_note_record(acc_dur_a[ra["dur_bin"]], ra)

            bk_m = _finalize_bucket(acc_m)
            mix_buckets_all.append(bk_m)
            if suite == "G06_TB":
                mix_buckets_g06.append(bk_m)
            else:
                mix_buckets_prior.append(bk_m)

            row_m: Dict[str, Any] = {
                "suite": suite,
                "n_tracks": n_tracks,
                "env": env_val,
                "is_tight_pan": is_tight_pan,
            }
            row_m.update(bk_m)
            per_mix_out[pk] = row_m

        # Finalize all disaggregated buckets
        tot_1 = {k: _finalize_bucket(acc_tot_1[k]) for k in ("all_60", "prior_42", "g06_18")}
        suite_1 = {s: _finalize_bucket(acc_suite_1[s]) for s in SUITE_ORDER}
        reg_1 = {r: _finalize_bucket(acc_reg_1[r]) for r, _, _ in REG_BOUNDS_4}
        dur_1 = {d: _finalize_bucket(acc_dur_1[d]) for d in DUR_KEYS_4}
        g06_sl_1 = {sk: _finalize_bucket(acc_g06_sl_1[sk]) for sk in G06_18_SLICE_KEYS}

        tot_a = {k: _finalize_bucket(acc_tot_a[k]) for k in ("all_60", "prior_42", "g06_18")}
        suite_a = {s: _finalize_bucket(acc_suite_a[s]) for s in SUITE_ORDER}
        reg_a = {r: _finalize_bucket(acc_reg_a[r]) for r, _, _ in REG_BOUNDS_4}
        dur_a = {d: _finalize_bucket(acc_dur_a[d]) for d in DUR_KEYS_4}

        delta_any_vs_1 = {
            "d_matched": int(tot_a["all_60"]["n_matched"] - tot_1["all_60"]["n_matched"]),
            "d_timing": int(tot_a["all_60"]["n_timing"] - tot_1["all_60"]["n_timing"]),
            "d_admission": int(tot_a["all_60"]["n_admission"] - tot_1["all_60"]["n_admission"]),
            "d_representation": int(tot_a["all_60"]["n_representation"] - tot_1["all_60"]["n_representation"]),
        }
        assert delta_any_vs_1["d_matched"] >= 0, f"Impossible negative d_matched: {delta_any_vs_1}"
        assert sum(delta_any_vs_1.values()) == 0, f"Delta conservation fail: {delta_any_vs_1}"

        # Exact `7`-block `parity_checks` against certified `g06_s2_results.json`
        s2_0_tb = s2_res["track_a_tb"]["S2-0"]
        exp_all_tp = int(s2_0_tb["all_60"]["total_tp50"])
        exp_p42_tp = int(s2_0_tb["prior_42"]["total_tp50"])
        exp_g18_tp = int(s2_0_tb["g06_18"]["total_tp50"])
        exp_suite_map = {
            s: {"n_gt": int(s2_0_tb["by_suite"][s]["total_gt"]), "tp50": int(s2_0_tb["by_suite"][s]["total_tp50"])}
            for s in SUITE_ORDER
        }
        got_suite_map = {
            s: {"n_gt": int(suite_1[s]["n_gt"]), "tp50": int(suite_1[s]["n_matched"])}
            for s in SUITE_ORDER
        }

        parity_checks: Dict[str, Dict[str, Any]] = {
            "s2_0_all60_tp50": {
                "exact": bool(tot_1["all_60"]["n_matched"] == exp_all_tp == 2524),
                "got": int(tot_1["all_60"]["n_matched"]),
                "expected": int(exp_all_tp),
            },
            "s2_0_prior42_tp50": {
                "exact": bool(tot_1["prior_42"]["n_matched"] == exp_p42_tp == 1910),
                "got": int(tot_1["prior_42"]["n_matched"]),
                "expected": int(exp_p42_tp),
            },
            "s2_0_g06_18_tp50": {
                "exact": bool(tot_1["g06_18"]["n_matched"] == exp_g18_tp == 614),
                "got": int(tot_1["g06_18"]["n_matched"]),
                "expected": int(exp_g18_tp),
            },
            "per_suite_gt_and_tp50": {
                "exact": bool(got_suite_map == exp_suite_map),
                "got": got_suite_map,
                "expected": exp_suite_map,
            },
            "cluster_count_7278": {
                "exact": bool(n_clusters_total == 7278 and g2d_03_clusters == 142),
                "got": {"total": int(n_clusters_total), "g02_g2d_03": int(g2d_03_clusters)},
                "expected": {"total": 7278, "g02_g2d_03": 142},
            },
            "cluster_alignment_max_diff_le_15ms": {
                "exact": bool(max_cl_diff_all <= 0.015 + 1e-9),
                "got": round(max_cl_diff_all, 6),
                "expected": 0.015,
            },
            "s2_0_all_inrange_21_108": {
                "exact": bool(n_s2_0_oor == 0),
                "got": int(n_s2_0_oor),
                "expected": 0,
            },
        }

        # Pre-registered unrounded `float64` routing (`primary_1to1` + `sensitivity_nearest_any`)
        r_1to1 = _evaluate_routing_from_counts(
            tot_1["all_60"]["n_timing"],
            tot_1["all_60"]["n_admission"],
            tot_1["all_60"]["n_representation"],
            tot_1["all_60"]["adm_s2_0_already_open"],
            axis_field_name="selected_axis_1to1",
        )
        r_any = _evaluate_routing_from_counts(
            tot_a["all_60"]["n_timing"],
            tot_a["all_60"]["n_admission"],
            tot_a["all_60"]["n_representation"],
            tot_a["all_60"]["adm_s2_0_already_open"],
            axis_field_name="selected_axis_any",
        )
        routing_out: Dict[str, Any] = {"rule_version": ROUTING_RULE_VERSION}
        routing_out.update(r_1to1)
        routing_out["any_routing"] = r_any
        routing_out["routing_agrees_1to1_vs_any"] = bool(
            r_1to1["selected_axis_1to1"] == r_any["selected_axis_any"]
        )

        # Additive Entry 095 Ruling 4 (`E95-G2`) top-level `director_addenda`
        director_addenda: Dict[str, Any] = {
            "e95_g2_note": E95_G2_ADDENDA_NOTE,
            "totals": {k: _finalize_e95_g2_slice(e95_tot_recs[k]) for k in ("all_60", "prior_42", "g06_18")},
            "by_register": {r: _finalize_e95_g2_slice(e95_reg_recs[r]) for r, _, _ in REG_BOUNDS_4},
        }

        # POST SHA-256, seals, disk, audit, recursive 5-tree `__pycache__`
        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert int(_AUDIT_STATE["blocked"]) == 0, f"Blocked audit events: {_AUDIT_STATE['blocked_events']}"
        assert int(_AUDIT_STATE["audio_attempted"]) == 0, "Audio file open attempted!"
        _assert_no_pycache_5trees(br)

        payload: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2),
            "zero_audio_reads": True,
            "n_audio_files_opened": 0,
            "n_mixes_scheduled": 60,
            "n_mixes_completed": len(per_mix_out),
            "n_gt_total": int(tot_1["all_60"]["n_gt"]),
            "n_gt_excluded_oor": int(n_gt_excluded_oor),
            "n_clusters_total": int(n_clusters_total),
            "n_g02_dbl_m12_matched_pass3": int(n_pass3_total),
            "n_zero_fr100_centers": int(n_zero_fr100_total),
            "main_blocked": int(_AUDIT_STATE["blocked"]),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "n_shas_verified": len(sha_post),
            "n_shas_breakdown": sha_breakdown,
            "shas_verified": sha_post,
            "sha_pre_eq_post": True,
            "nonfinite_count": 0,
            "n_principle8_arms": 0,
            "sole_official_champion": SOLE_OFFICIAL_CHAMPION,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "oracle_onset_asymmetry_note": E94_G1_ASYMMETRY_NOTE,
            "parity_checks": parity_checks,
            "primary_1to1": {
                "totals": tot_1,
                "by_suite": suite_1,
                "by_register": reg_1,
                "by_duration": dur_1,
                "g06_18_slices": g06_sl_1,
                "per_mix": per_mix_out,
                "mix_level_summary": {
                    "all_60": _compute_mix_level_summary(mix_buckets_all),
                    "prior_42": _compute_mix_level_summary(mix_buckets_prior),
                    "g06_18": _compute_mix_level_summary(mix_buckets_g06),
                },
            },
            "sensitivity_nearest_any": {
                "totals": tot_a,
                "by_suite": suite_a,
                "by_register": reg_a,
                "by_duration": dur_a,
                "delta_vs_1to1": delta_any_vs_1,
            },
            "routing": routing_out,
            "director_addenda": director_addenda,
        }
        _check_json_hygiene(payload)

        res_sha = _write_json_lf_strict(res_p, payload)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        for pk_name, pv in parity_checks.items():
            print(f"[PARITY] {pk_name}: exact={pv['exact']} got={pv['got']} expected={pv['expected']}", flush=True)
        print(
            f"[ROUTING] 1to1={routing_out['selected_axis_1to1']} "
            f"(tim={routing_out['f_timing']:.4f}, adm={routing_out['f_admission']:.4f}, rep={routing_out['f_representation']:.4f}, "
            f"tie={routing_out['tie_branch']}) | any={r_any['selected_axis_any']} | agrees={routing_out['routing_agrees_1to1_vs_any']}",
            flush=True,
        )
        assert tot_1["all_60"]["n_gt"] == 9703 and n_gt_excluded_oor == 12
        assert all(bool(pv["exact"]) for pv in parity_checks.values()), (
            f"Parity mismatch: {[k for k, v in parity_checks.items() if not v['exact']]}"
        )
        return 0
    finally:
        # Clean up any stray `.tmp` files in `out_res`
        if out_res.exists():
            for tmp_p in out_res.glob("*.tmp"):
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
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
                                fd, tmp_name = tempfile.mkstemp(
                                    dir=str(board_p.parent), prefix=".board_s3_0_", suffix=".tmp",
                                )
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
