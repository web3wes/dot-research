#!/usr/bin/env python3
"""`G06-S3X` Terminal Single-Shot Coupled Precision Detection & Pan-Anchored Clustering Evaluator (`dev` ONLY).

Implements ratified byte-frozen `G06_S3X_PROTOCOL.md v1.1` (SHA-256 `6d529a8e...`),
Entry 101 directives (`E101-G1..E101-G6`, `E100-G1`), and Entry 102 binding amendments
(`E102-A1..E102-A6`, `E102-G1`):
- Strictly `dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=""`), `1`-run budget (`0` retries,
  `0` waivers, `0` `S3Xb`), `0` `blind_v6` queries (`0 / False / 0`, `topup_used = 0`),
  `0` retired blind reads (`G01-G05`), `0` Principle 8 arms (`n_principle8_arms = 0`),
  sole official champion `arm5_g04_s3b_b2_b1_d15` (`B3`).
- Standalone `21`-event `FS_AUDIT_EVENTS` + explicit CPython 3.11 `os.stat`/`os.lstat` wrapping,
  all-`args` inspection, `branch_prefix` anchoring in `main()` (`allow_public_receipts=True`),
  `allow_public_receipts=False` + `"board.json"` block in workers, `--out-dir` strictly inside
  `studies/G06_S3X_coupled_precision_clust/` (rejecting study root itself), `out_res.mkdir` strictly
  AFTER verifying `coordination/board.json` `cpu` slot is free, and verbatim `board.json` + `.tmp`
  cleanup in `finally:`.
- `97` hardcoded frozen `64`-hex anchors (`53` from `eval_g06_dev.py` + `36` from `eval_g06_s3a.py` +
  `8` frozen `G06-S3a`/`G06-S3X` anchors), plus `3` `self_and_modules` (`eval_g06_s3x.py`,
  `g06_s3x_det.py`, `g06_s3x_clust.py`), plus dynamic manifests, partitioned into strictly
  pairwise-disjoint `n_shas_breakdown.{hardcoded_anchors|self_and_modules|manifests|seals}`
  summing to `n_shas_verified >= 96`. Never pins mutable `DIRECTOR_LOG.md`, `RESEARCH_SNAPSHOT.md`,
  `REPOS.json`, `board.json`, or `.npz` (`E102-A3`).
- Three-phase execution on a single persistent `spawn` worker pool (sentinel shutdown strictly after
  Phase C `_collect_phase`; zero raw `eid`, descriptor, or GT `notes` in worker job dicts):
  - Phase A (`209` temporal `dev` items): `S3X-Det` (`S3X-0, S3X-D1..D3`, `0 ms` lookahead,
    fresh `s3a_cache = {}` per `(item, arm)`, waveform-local `proxy_cache` keyed by arm/context) + primary `S3X-Clust 4c_b3`
    (`S3X-C0..C3`) on stripped `S3X-0` events for `60` TB mixes, `11` TA controls, `R0_01/R0_02`,
    and `4` `SWAP_AUDIT_KEYS`.
  - Phase B (`71` items = `60` TB + `11` TA controls): diagnostic `S3X-Clust 4a_gt` (`S3X-C0..C3`
    blind-`K` + `forced_k = K_gt` collapse check) fed strictly unlabeled `eval_spans` + integer `oracle_k`.
  - Phase C (`60` TB mixes): strictly non-promotable diagnostic `coupled_det_to_clust_diag` feeding
    stripped unlabeled events from the deterministically selected experimental `S3X-Det` arm into
    `S3X-C0..C3`.
- `--selftest` (`ST-1..ST-10`, `10/10` PASS): zero real dataset audio reads, zero `board.json` or
  `run_s3x/` writes, `E101-G6` `ST-9a..d` synthetic abort trigger, `E102-A5` `ST-10` zero-audio
  exact reproduction of Autopsy A (`5,352 / 813 / 4,539 / 2,935 / 1,051 / 597 / 931 / 138 / 793 /
  143 / 326 / 411`) & Autopsy B (`46 / 20 / 0.471`), `0` recursive `__pycache__` across `6` trees.
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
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

RESULTS_SCHEMA = "g06_s3x_results_v1.0"
PREDS_SCHEMA = "g06_s3x_predictions_v1.0"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"
BOOT_SEED = 20260619
BOOT_B = 10000
MIDI_LO_88 = 21
MIDI_HI_88 = 108

# Pinned companion module SHA-256 digests (`D-E102-3`)
DET_S3X_SHA = "589ce0f0e519d979d2a627819845e3f815bbe7c26927126944f77e321e5d2c46"
CLUST_S3X_SHA = "e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d"

# Exact baseline parity anchors (`S3X-0 == S3a-0 == B3`, `S3X-C0 == S3-C0 == D15`)
S3X_0_VS_S3A_0_ANCHOR: Dict[str, Any] = {
    "all_60_m50_snd": 0.2904,
    "all_60_m50_snd_6dp": 0.290435,
    "all_60_m250_snd": 0.3809,
    "all_60_off50_snd": 0.0913,
    "all_60_fr100_snd": 0.4088,
    "all_60_total_tp50": 2524,
    "all_60_total_pred": 7459,
    "all_60_total_gt": 9703,
    "g06_18_m50_snd": 0.2448,
    "g06_18_off50_snd": 0.0560,
    "g06_18_fr100_snd": 0.4036,
    "g06_18_total_tp50": 614,
    "g06_18_total_pred": 1999,
    "g06_18_total_gt": 2996,
    "ta10": 0.7931,
    "sweep_rest_fp": 1,
}
S3X_C0_VS_S3_C0_ANCHOR: Dict[str, Any] = {
    "all_60_ari_6dp": 0.391550,
    "all_60_exact_k_n": 22,
    "all_60_k1_collapse_count": 1,
    "prior_42_ari_4dp": 0.4273,
    "prior_42_exact_k_n": 16,
    "g06_18_ari_6dp": 0.308144,
    "g06_18_track_f1_4dp": 0.1960,
    "g06_18_exact_k_n": 6,
    "g06_18_tight_pan_ari_4dp": 0.0397,
    "g06_18_4trk_ari_4dp": 0.2237,
}

SWAP_AUDIT_KEYS: Tuple[str, ...] = (
    "G06_TA::M1_08_ctrl_2trk_mod_bed_only",
    "G06_TA::M6_07_ctrl_bright_single_no_oct",
    "G06_TA::M8_09_ctrl_2trk_simul_oct_double",
    "G06_TA::M9_01_ctrl_clean_4trk_wide",
)
CLUST_TA_CTRL_PREFS: Tuple[str, ...] = (
    "M3_05", "M8_09",
    "M9_01", "M9_02", "M9_03", "M9_04", "M9_05", "M9_06", "M9_07", "M9_08", "M9_09",
)
R0_SCALE_05X_KEY = "G06_TA::R0_01_scale_05x_3trk_plate"
R0_SCALE_20X_KEY = "G06_TA::R0_02_scale_20x_3trk_plate"

REG_BOUNDS_S3X: Tuple[Tuple[str, int, int], ...] = (
    ("low_21_47", 21, 47),
    ("mid_48_83", 48, 83),
    ("high_84_108", 84, 108),
)
HARM_LOW_SET: Set[int] = {12, 19, 24}
HARM_HIGH_SET: Set[int] = {28, 31, 34, 36, 38, 40, 42, 43, 44, 45, 46, 47, 48}
HARM_ALL_SET: Set[int] = HARM_LOW_SET | HARM_HIGH_SET
ARM_PRIORITY_DET: Dict[str, int] = {"S3X-D1": 0, "S3X-D2": 1, "S3X-D3": 2}

_PRIV_TOK = "custodian_" + "private"
_FORB_KEY_SL = "sl" + "ug"
_FORB_KEY_PD = "_post" + "_d15"
_FORB_SUBSTRS: Tuple[str, ...] = (
    "mk" + "80", "cl" + "av", "rho" + "des", "wur" + "li", "d" + "x7",
    "rol" + "and", "yam" + "aha", "ko" + "rg", "fen" + "der", "stein" + "way",
    "mo" + "og", "ham" + "mond", "hoh" + "ner", "artu" + "ria", "kurz" + "weil",
    "kon" + "takt", "spit" + "fire", "cp" + "70", "cp" + "80", "mks" + "20",
    "keys" + "cape", "tri" + "lian", "omni" + "sphere", "dex" + "ed",
    "sur" + "ge", "vit" + "al", "spec" + "trasonics", "ser" + "um",
    "mas" + "sive", "piano" + "teq", "ivo" + "ry", "addic" + "tive",
    "sforz" + "ando", _PRIV_TOK,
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
    _PRIV_TOK, "general_separator_bank", "expansion_bank", "expansion_bank_v2",
    "external_eval", "ab-lab", "immutable_export", "vault_recovery",
    "rclone.conf", "gdrive_client",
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
    "benchmarks/g01/tier_a_blind_seal_receipt.json",
    "benchmarks/g01/tier_b_seal_receipt.json",
    "benchmarks/g02/tier_a_g02_blind_seal_receipt.json",
    "benchmarks/g02/tier_b_g02_blind_seal_receipt.json",
    "benchmarks/g03/tier_a_g03_blind_seal_receipt.json",
    "benchmarks/g03/tier_b_g03_blind_seal_receipt.json",
    "benchmarks/g04/tier_a_g04_blind_seal_receipt.json",
    "benchmarks/g04/tier_b_g04_blind_seal_receipt.json",
    "studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "studies/g04_s3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    "benchmarks/g05/tier_a_g05_blind_seal_receipt.json",
    "benchmarks/g05/tier_b_g05_blind_seal_receipt.json",
    "studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
    "studies/g05_s3_clustering_rep/eval_g05_blind_v5.py",
    "benchmarks/g06/tier_a_g06_blind_seal_receipt.json",
    "benchmarks/g06/tier_b_g06_blind_seal_receipt.json",
)

# `44` hardcoded anchors beyond `53` in `eval_g06_dev.EXPECTED_SHAS` = `97` hardcoded anchors
# (`0` mutable docs `DIRECTOR_LOG.md`/`RESEARCH_SNAPSHOT.md`/`REPOS.json`/`board.json` or `.npz` per `E102-A3`)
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
    "eval_g06_s3_0": "d04a9789ba1bff8c74fe2a293314dadd676651f6a130b7ef8ad8069f8951e806",
    "g06_s3_0_results": "c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d",
    "G06_S3_0_REPORT": "a37a1984fa6d3e8c88707c1ccf320e911ba8bd447955d7dd58c72b2a00fe481b",
    "G06_S3a_ADDENDUM": "2ddd41bc5eec75ce2db81c76d1943f1cbb10687899a94dc7c7876002b7cc47a7",
    "g06_s3a_det_arms": "fe08e49900928fef5d62d7b56a386a03f65f318eecd9ddcde56347b4349ecfc1",
    "g06_s3a_clust_sc": "91da0f67d95937e244cf7124e82db9ba0dd8960561fa3b813919ca73cd9edcc7",
    "eval_g06_s3a": "d0ccc1926b96e5c107c1d975fdb674ceaf37f68801f70d5c80cea40007ebe157",
    "g06_s3a_results": "694c5559b834b82274ef698dd518ad4b67ea5bb051a28200be3b5e974c9541e7",
    "g06_s3a_predictions": "3f349e6651feaad437171bdc799ac6c4c2f42855e1f41da99b84b03741238b38",
    "G06_S3a_REPORT": "225ff92648a5626dfaa44686e60b8ef77503af3ebb24e243b01eb4ad3760eaee",
    "G06_POST_S3_AUTOPSY_AND_OPTIONS": "dc91e888eeb30e6f2df35417d4aae2754a404d2a2552aada3ac71d8a21a45274",
    "G06_S3X_PROTOCOL": "6d529a8e0a4dcd4f0c0f63ed1a1227b4ad384a2b7ca05e310ad80e43cd2ed9b6",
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
SELF_AND_MOD_KEYS: Set[str] = {"eval_g06_s3x", "g06_s3x_det", "g06_s3x_clust"}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# =============================================================================
# 1. Standalone Audit Guard, Hashing, Seals, `6`-Tree `__pycache__` & Hygiene
# =============================================================================
def _is_open_ro(ev: str, args: Tuple[Any, ...]) -> bool:
    if ev in ("os.stat", "os.lstat"):
        return True
    if ev == "open":
        mode = str(args[1]) if len(args) >= 2 and args[1] is not None else "r"
        flags = int(args[2]) if len(args) >= 3 and isinstance(args[2], int) else 0
        if any(c in mode for c in ("w", "a", "x", "+")):
            return False
        return (flags & _OPEN_WRITE_FLAGS) == 0
    if ev == "os.open":
        flags = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else 0
        return (flags & _OPEN_WRITE_FLAGS) == 0
    return False


def _make_audit_hook(
    tag: str,
    allow_public_receipts: bool,
    state: Dict[str, Any],
    branch_prefix: str = "",
    block_audio_opens: bool = False,
) -> Any:
    bp_norm = posixpath.normpath(branch_prefix.replace("\\", "/")).lower().rstrip("/") if branch_prefix else ""

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS:
            return
        for a in args:
            if not isinstance(a, (str, bytes, os.PathLike)):
                continue
            try:
                raw = os.fsdecode(a)
            except Exception:
                continue
            s = raw.replace("\\", "/")
            s_lo = s.lower()
            s_norm = posixpath.normpath(s).lower()
            if block_audio_opens and ev in ("open", "os.open") and (s_norm.endswith((".wav", ".flac", ".mp3", ".ogg")) or s_lo.endswith((".wav", ".flac", ".mp3", ".ogg"))):
                state["blocked"] = int(state.get("blocked", 0)) + 1
                state.setdefault("blocked_events", []).append((ev, s_norm))
                raise PermissionError(f"[{tag} ZERO-AUDIO GUARD] Blocked {ev} on {s_norm}")
            if (not allow_public_receipts) and ("board.json" in s_norm or "board.json" in s_lo):
                state["blocked"] = int(state.get("blocked", 0)) + 1
                state.setdefault("blocked_events", []).append((ev, s_norm))
                raise PermissionError(f"[{tag} WORKER GUARD] Blocked {ev} on {s_norm}")
            if any((b in s_norm or b in s_lo) for b in _HARD_FORBIDDEN_ALWAYS):
                state["blocked"] = int(state.get("blocked", 0)) + 1
                state.setdefault("blocked_events", []).append((ev, s_norm))
                raise PermissionError(f"[{tag} AUDIT GUARD] Blocked {ev} on {s_norm}")
            has_dotdot = ".." in s.split("/")
            if allow_public_receipts and _is_open_ro(ev, args) and not has_dotdot:
                abs_norm = posixpath.normpath(os.path.abspath(raw).replace("\\", "/")).lower()
                if any(
                    abs_norm.endswith("/" + sfx) and ((not bp_norm) or abs_norm == f"{bp_norm}/{sfx}")
                    for sfx in ALLOWED_PUBLIC_RECEIPT_SUFFIXES
                ):
                    continue
            for bad in FORBIDDEN_DEV:
                if bad in s_norm or bad in s_lo:
                    state["blocked"] = int(state.get("blocked", 0)) + 1
                    state.setdefault("blocked_events", []).append((ev, s_norm))
                    raise PermissionError(f"[{tag} AUDIT GUARD] Blocked {ev} on {s_norm}")

    return _hook


def install_audit_guard(
    tag: str,
    allow_public_receipts: bool,
    branch_prefix: str = "",
    block_audio_opens: bool = False,
) -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(tag, allow_public_receipts, _AUDIT_STATE, branch_prefix, block_audio_opens)
    sys.addaudithook(hook)
    _orig_stat = os.stat
    _orig_lstat = os.lstat

    def _w_stat(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        hook("os.stat", (path,))
        return _orig_stat(path, *a, **kw)

    def _w_lstat(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        hook("os.lstat", (path,))
        return _orig_lstat(path, *a, **kw)

    os.stat = _w_stat  # type: ignore[assignment]
    os.lstat = _w_lstat  # type: ignore[assignment]
    _AUDIT_STATE["installed"] = True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if not p.is_file():
        raise FileNotFoundError(f"Missing required module: {p}")
    if exp_sha is not None:
        got = sha256_file(p)
        if got != exp_sha:
            raise RuntimeError(f"SHA mismatch for {p}: got={got} expected={exp_sha}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _validate_out_dir(br: Path, out_dir: Path) -> Path:
    s3x_root = (br / "studies" / "G06_S3X_coupled_precision_clust").resolve()
    cand = out_dir.resolve()
    if cand == s3x_root:
        raise ValueError(f"--out-dir must be a dedicated subdirectory inside {s3x_root}, not {cand}")
    try:
        cand.relative_to(s3x_root)
    except ValueError as exc:
        raise ValueError(f"--out-dir {cand} must stay inside {s3x_root}") from exc
    if any(t in str(cand).replace("\\", "/").lower() for t in ("blind", "private", "seal")):
        raise ValueError(f"Forbidden token in --out-dir: {cand}")
    return cand


def _check_seal_receipt(d: Mapping[str, Any], label: str) -> None:
    if not isinstance(d, Mapping):
        raise AssertionError(f"{label}: seal receipt must be a JSON object")
    q = d.get("blind_v6_queries_opened", d.get("queries_opened"))
    if type(q) is not int or q != 0:
        raise AssertionError(f"{label}: bad queries_opened={q!r} (must be exact int 0)")
    pr = d.get("permanently_retired")
    if pr is not False:
        raise AssertionError(f"{label}: permanently_retired={pr!r} (must be exact False)")
    if "retries" not in d:
        raise AssertionError(f"{label}: missing required seal field 'retries'")
    rt = d.get("retries")
    if type(rt) is not int or rt != 0:
        raise AssertionError(f"{label}: retries={rt!r} (must be exact int 0)")
    if "topup_used" in d:
        tu = d.get("topup_used")
        if type(tu) is not int or tu != 0:
            raise AssertionError(f"{label}: topup_used={tu!r} (must be exact int 0)")
    has_h = False
    for hk in ("file_sha256", "file_hashes"):
        hv = d.get(hk)
        if hv is not None:
            if not (isinstance(hv, (dict, list)) and len(hv) > 0):
                raise AssertionError(f"{label}: empty/bad {hk}={hv!r}")
            has_h = True
    if not has_h:
        raise AssertionError(f"{label}: missing non-empty file_sha256/file_hashes")


def _assert_no_pycache_6trees(br: Path) -> None:
    watched = (
        br / "benchmarks" / "G06",
        br / "studies" / "G06_S1_upstream_rep",
        br / "studies" / "G06_S1R_matched_res",
        br / "studies" / "G06_S2_dual_clock",
        br / "studies" / "G06_S3_attribution_clustering",
        br / "studies" / "G06_S3X_coupled_precision_clust",
    )
    found: List[str] = []
    for root in watched:
        if not root.exists():
            continue
        for dp, dnames, fnames in os.walk(root):
            if "__pycache__" in dnames:
                found.append(str(Path(dp) / "__pycache__"))
            for fn in fnames:
                if fn.endswith((".pyc", ".pyo")):
                    found.append(str(Path(dp) / fn))
    if found:
        raise AssertionError(f"Forbidden bytecode artifacts across 6 watched trees: {found[:8]}")


def _check_json_hygiene(obj: Any, path_str: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path_str}: {obj!r}")
    elif isinstance(obj, str):
        lo = obj.lower()
        if chr(64) in obj:
            raise AssertionError(f"Literal at-sign at {path_str}")
        if lo.strip() in NONFINITE_STRINGS:
            raise AssertionError(f"Non-finite string at {path_str}: {obj!r}")
        for tok in _FORB_SUBSTRS:
            if tok in lo:
                raise AssertionError(f"Forbidden token {tok!r} at {path_str}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks.startswith("_") or ks == _FORB_KEY_SL or _FORB_KEY_PD in ks:
                raise AssertionError(f"Forbidden JSON key {ks!r} at {path_str}")
            _check_json_hygiene(ks, f"{path_str}.<key:{ks}>")
            _check_json_hygiene(v, f"{path_str}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_json_hygiene(v, f"{path_str}[{i}]")


def _write_json_lf_strict(p: Path, obj: Any) -> str:
    txt = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    raw = txt.replace("\r\n", "\n").encode("utf-8")
    assert b"\r" not in raw and raw.endswith(b"\n") and bytes([64]) not in raw
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, p)

    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise AssertionError(f"Duplicate JSON key {k!r} in {p}")
            out[k] = v
        return out

    def _no_nan(tok: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant {tok!r} in {p}")

    json.loads(p.read_text(encoding="utf-8"), parse_constant=_no_nan, object_pairs_hook=_no_dups)
    return hashlib.sha256(raw).hexdigest()


def _all_tracked_paths(br: Path, ev6: Any, self_p: Path) -> Tuple[Dict[str, Path], Dict[str, str]]:
    """Build exact tracked-file dictionary (`0` mutable docs or `.npz` per `E102-A3`)."""
    g6 = br / "benchmarks" / "G06"
    ev6_p = g6 / "eval_g06_dev.py"
    s3_dir = br / "studies" / "G06_S3_attribution_clustering"
    s3x_dir = br / "studies" / "G06_S3X_coupled_precision_clust"
    paths: Dict[str, Path] = dict(ev6._tracked_paths(br, ev6_p))
    paths.update({
        "eval_g06_dev": ev6_p,
        "g06_expansion_summary_public": g6 / "g06_expansion_summary_public.json",
        "g06_seal_a": g6 / "tier_a_g06_blind_seal_receipt.json",
        "g06_seal_b": g6 / "tier_b_g06_blind_seal_receipt.json",
        "g06_ta_dev_manifest": g6 / "tier_a_dev/manifest.json",
        "g06_ta_dev_physics": g6 / "tier_a_dev/physics_verify_receipt.json",
        "g06_sw_dev_manifest": g6 / "tier_a_dev_reverb_sweep/manifest.json",
        "g06_tb_dev_manifest": g6 / "tier_b_dev/manifest.json",
        "g06_tb_dev_physics": g6 / "tier_b_dev/physics_verify_receipt.json",
        "G06_PHASE0B_REPORT": g6 / "G06_PHASE0B_REPORT.md",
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
        "G06_S3_PROTOCOL": s3_dir / "G06_S3_PROTOCOL.md",
        "eval_g06_s3_0": s3_dir / "eval_g06_s3_0.py",
        "g06_s3_0_results": s3_dir / "run_s3_0/g06_s3_0_results.json",
        "G06_S3_0_REPORT": s3_dir / "G06_S3_0_REPORT.md",
        "G06_S3a_ADDENDUM": s3_dir / "G06_S3a_ADDENDUM.md",
        "g06_s3a_det_arms": s3_dir / "g06_s3a_det_arms.py",
        "g06_s3a_clust_sc": s3_dir / "g06_s3a_clust_sc.py",
        "eval_g06_s3a": s3_dir / "eval_g06_s3a.py",
        "g06_s3a_results": s3_dir / "run_s3a/g06_s3a_results.json",
        "g06_s3a_predictions": s3_dir / "run_s3a/g06_s3a_predictions.json",
        "G06_S3a_REPORT": s3_dir / "G06_S3a_REPORT.md",
        "G06_POST_S3_AUTOPSY_AND_OPTIONS": s3_dir / "G06_POST_S3_AUTOPSY_AND_OPTIONS.md",
        "G06_S3X_PROTOCOL": s3x_dir / "G06_S3X_PROTOCOL.md",
        "g06_s3x_det": s3x_dir / "g06_s3x_det.py",
        "g06_s3x_clust": s3x_dir / "g06_s3x_clust.py",
        "eval_g06_s3x": self_p.resolve(),
    })
    exp: Dict[str, str] = dict(ev6.EXPECTED_SHAS)
    exp.update(EXTRA_EXPECTED_SHAS)
    exp["g06_s3x_det"] = DET_S3X_SHA
    exp["g06_s3x_clust"] = CLUST_S3X_SHA
    resolved_set = {p.resolve() for p in paths.values()}
    assert len(resolved_set) == len(paths), "Duplicate resolved path in tracked SHA map!"
    return paths, exp


def _partition_sha_breakdown(all_keys: Sequence[str], dyn_manifest_keys: Set[str]) -> Dict[str, int]:
    ks = set(all_keys)
    seals = ks & SEAL_SHA_KEYS
    self_mods = ks & SELF_AND_MOD_KEYS
    manifests = (ks & (STATIC_MANIFEST_KEYS | dyn_manifest_keys)) - seals - self_mods
    hardcoded = ks - seals - self_mods - manifests
    assert len(hardcoded) + len(self_mods) + len(manifests) + len(seals) == len(ks)
    return {
        "hardcoded_anchors": len(hardcoded),
        "self_and_modules": len(self_mods),
        "manifests": len(manifests),
        "seals": len(seals),
    }


# =============================================================================
# 2. Exact Autopsy A (`E102-A5` / `ST-10`), Autopsy B Hijack & `E102-A4` Diag
# =============================================================================
def _events_overlap_or_near(e_lo: Mapping[str, Any], e_hi: Mapping[str, Any], tol_on: float = 0.080) -> bool:
    on_lo, off_lo = float(e_lo["onset_s"]), float(e_lo["offset_s"])
    on_hi = float(e_hi["onset_s"])
    return (on_lo - 0.050 <= on_hi <= off_lo + 0.020) or (abs(on_lo - on_hi) <= tol_on)


def _match_evs_to_base(
    evs_a: Sequence[Mapping[str, Any]],
    evs_b: Sequence[Mapping[str, Any]],
    tol: float = 0.050,
) -> Tuple[Set[int], Set[int]]:
    cands: List[Tuple[float, int, int]] = []
    for i, ea in enumerate(evs_a):
        pa, ona = int(ea["pitch_midi"]), float(ea["onset_s"])
        for j, eb in enumerate(evs_b):
            if int(eb["pitch_midi"]) != pa:
                continue
            d = abs(ona - float(eb["onset_s"]))
            if d <= tol + 1e-9:
                cands.append((d, i, j))
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    ua: Set[int] = set()
    ub: Set[int] = set()
    for _, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
    return ua, ub


def compute_autopsy_a_metrics(
    tb_pub_keys: Sequence[str],
    meta_s1: Mapping[str, Mapping[str, Any]],
    base_ev_by_pk: Mapping[str, Sequence[Mapping[str, Any]]],
    cand_ev_by_pk: Mapping[str, Sequence[Mapping[str, Any]]],
    s30_recs_by_pk: Mapping[str, Sequence[Mapping[str, Any]]],
    s30_mod: Any,
) -> Dict[str, int]:
    """Exact Autopsy A bucket decomposition (`G06_POST_S3_AUTOPSY_AND_OPTIONS.md §2`, verified in `ST-10`)."""
    new_tp50 = 0
    new_fp50 = 0
    new_harm_fp50 = 0
    far_cl_fp50 = 0
    same_pitch_retrig_fp50 = 0
    lost_base_tp50 = 0
    rep_tp50_recovered = 0
    adm_tp50_recovered = 0
    displaced_base_ev = 0
    displaced_base_tp = 0
    displaced_base_fp = 0

    for pk in tb_pub_keys:
        mm = meta_s1[pk]
        suite = str(mm["suite"])
        clusters = [float(c) for c in mm["clusters"]]
        gt = [n for n in mm["notes"] if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
        ev0 = base_ev_by_pk[pk]
        evc = cand_ev_by_pk[pk]

        ug0, up0, _ = s30_mod._step1_match_suite_native(suite, gt, ev0)
        ugc, upc, _ = s30_mod._step1_match_suite_native(suite, gt, evc)

        recs_1 = s30_recs_by_pk[pk]
        for gi, rec in enumerate(recs_1):
            cls_g = str(rec["cls"])
            if gi in ugc:
                if cls_g == "representation":
                    rep_tp50_recovered += 1
                elif cls_g == "admission":
                    adm_tp50_recovered += 1
            if (gi in ug0) and (gi not in ugc):
                lost_base_tp50 += 1

        m_in_0, m_in_c = _match_evs_to_base(ev0, evc, tol=0.050)
        displaced_base_ev += len(ev0) - len(m_in_0)
        displaced_base_tp += sum(1 for i in range(len(ev0)) if i not in m_in_0 and i in up0)
        displaced_base_fp += sum(1 for i in range(len(ev0)) if i not in m_in_0 and i not in up0)

        # Timing `(50, 250] ms` match for unmatched `evc` against unmatched `gt`
        unmatched_gt = [gi for gi in range(len(gt)) if gi not in ugc]
        unmatched_pc = [pj for pj in range(len(evc)) if pj not in upc]
        t_cands: List[Tuple[float, int, int]] = []
        gt_targets = [s30_mod._target_pitches(suite, g)[1] for g in gt]
        for gi in unmatched_gt:
            t_tup = gt_targets[gi]
            gon = float(gt[gi]["onset_s"])
            for pj in unmatched_pc:
                if int(evc[pj]["pitch_midi"]) in t_tup:
                    err = abs(float(evc[pj]["onset_s"]) - gon)
                    if 0.050 < err <= 0.250 + 1e-9:
                        t_cands.append((err, gi, pj))
        t_cands.sort()
        t_ug: Set[int] = set()
        t_up: Set[int] = set()
        for _, gi, pj in t_cands:
            if gi not in t_ug and pj not in t_up:
                t_ug.add(gi)
                t_up.add(pj)

        for j, ej in enumerate(evc):
            if j in m_in_c:
                continue
            is_tp = j in upc
            if is_tp:
                new_tp50 += 1
                continue
            new_fp50 += 1
            p = int(ej["pitch_midi"])
            on = float(ej["onset_s"])

            if clusters:
                if min(abs(on - c) for c in clusters) > 0.050 + 1e-9:
                    far_cl_fp50 += 1

            is_timing_250 = j in t_up
            if is_timing_250:
                continue

            same_p_prev = any(
                j2 != j and int(e2["pitch_midi"]) == p and float(e2["onset_s"]) < on and float(e2["offset_s"]) >= on - 0.250
                for j2, e2 in enumerate(evc)
            )
            same_p_reused_gt = any(
                (gi in ugc) and (p in gt_targets[gi]) and abs(on - float(gt[gi]["onset_s"])) <= 0.250
                for gi in range(len(gt))
            )
            if same_p_prev or same_p_reused_gt:
                same_pitch_retrig_fp50 += 1
                continue

            offs_c = any(
                j2 != j and int(e2["pitch_midi"]) < p and (p - int(e2["pitch_midi"])) in HARM_ALL_SET
                and _events_overlap_or_near(e2, ej)
                for j2, e2 in enumerate(evc)
            )
            if offs_c:
                new_harm_fp50 += 1

    return {
        "new_total": int(new_tp50 + new_fp50),
        "new_tp50": int(new_tp50),
        "new_fp50": int(new_fp50),
        "new_harm_fp50": int(new_harm_fp50),
        "far_cl_fp50": int(far_cl_fp50),
        "same_pitch_retrig_fp50": int(same_pitch_retrig_fp50),
        "lost_base_tp50": int(lost_base_tp50),
        "rep_tp50_recovered": int(rep_tp50_recovered),
        "adm_tp50_recovered": int(adm_tp50_recovered),
        "displaced_base_ev": int(displaced_base_ev),
        "displaced_base_tp": int(displaced_base_tp),
        "displaced_base_fp": int(displaced_base_fp),
    }


def compute_hijack_metrics(
    tb_pub_keys: Sequence[str],
    meta_s1: Mapping[str, Mapping[str, Any]],
    clust_ev_by_pk: Mapping[str, Sequence[Mapping[str, Any]]],
    s30_mod: Any,
) -> Dict[str, Any]:
    """Exact Autopsy B TP-vs-FP cluster hijack metrics (`G06_POST_S3_AUTOPSY_AND_OPTIONS.md §3.1`)."""
    n_mixes_k_ge2 = 0
    n_mixes_ge90_tp_in_one = 0
    n_clusters_tot = 0
    n_fp_dom_clusters = 0

    for pk in tb_pub_keys:
        mm = meta_s1[pk]
        suite = str(mm["suite"])
        gt_in = [n for n in mm["notes"] if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
        evs = clust_ev_by_pk[pk]
        _, up, _ = s30_mod._step1_match_suite_native(suite, gt_in, evs)
        by_cid: Dict[str, List[bool]] = collections.defaultdict(list)
        for idx, e in enumerate(evs):
            by_cid[str(e["track_id"])].append(idx in up)
        if len(by_cid) >= 2:
            n_mixes_k_ge2 += 1
            tp_tot_m = len(up)
            max_tp_c = max(sum(v) for v in by_cid.values())
            if tp_tot_m >= 5 and (max_tp_c / float(tp_tot_m)) >= 0.90:
                n_mixes_ge90_tp_in_one += 1
            for flags in by_cid.values():
                n_clusters_tot += 1
                fp_r = (len(flags) - sum(flags)) / float(len(flags))
                if fp_r >= 0.80:
                    n_fp_dom_clusters += 1

    return {
        "kge2_mixes": int(n_mixes_k_ge2),
        "mixes_ge90pct_tp_in_1_cluster": int(n_mixes_ge90_tp_in_one),
        "fp_dom_cluster_rate": round(float(n_fp_dom_clusters) / float(max(n_clusters_tot, 1)), 4),
    }


def _score_det_reg3_by_arm(
    tb_items: Sequence[Mapping[str, Any]],
    meta_g6: Mapping[str, Any],
    raw_to_pub: Mapping[str, str],
    cls_map: Dict[Tuple[str, int], str],
    ev_by_pk: Mapping[str, Sequence[Dict[str, Any]]],
    ev6: Any,
    ev3a: Any,
    mods: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute exact `§5` `by_register.{low_21_47, mid_48_83}` (`high_84_108` retained verbatim from `ev3a`)."""
    b1_m = mods["b1_m"]
    e2g = mods["g03_s2"].events_to_grid100
    reg2_bounds = (("low_21_47", 21, 47), ("mid_48_83", 48, 83))
    per_mix_reg: List[Dict[str, Dict[str, Any]]] = []
    for it in tb_items:
        rk = str(it["key"])
        suite = str(it["suite"])
        eid = str(it["eid"])
        dur_s = float(it["dur_s"])
        pk = raw_to_pub[rk]
        gt_raw = meta_g6[rk]["gt"]
        ev = list(ev_by_pk[pk])
        if suite == "G01_TB":
            gt_snd = [n for n in gt_raw if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
            ev_pri = ev_100 = ev_250 = ev
        elif suite == "G02_TB":
            gt2_annot = ev6._g02_annotate_snd(gt_raw, cls_map, eid)
            gt_snd = ev6._g02_notes_snd(gt_raw, cls_map, eid)
            ev_pri = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.050)[0]
            ev_100 = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.100)[0]
            ev_250 = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.250)[0]
        else:
            ev_pri = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.050)[0]
            gt_snd = ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)
            has_sub = any(int(e["pitch_midi"]) < MIDI_LO_88 for e in ev)
            ev_100 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.100)[0] if has_sub else ev_pri
            ev_250 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.250)[0] if has_sub else ev_pri
        gt_in = [n for n in gt_snd if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
        ev_in = [e for e in ev_pri if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
        ev_in_100 = [e for e in ev_100 if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
        ev_in_250 = [e for e in ev_250 if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
        p50 = ev3a._match_pairs_mirex(gt_in, ev_in, 0.050, False)
        p100 = ev3a._match_pairs_mirex(gt_in, ev_in_100, 0.100, False)
        p250 = ev3a._match_pairs_mirex(gt_in, ev_in_250, 0.250, False)
        poff = ev3a._match_pairs_mirex(gt_in, ev_in, 0.050, True)
        mix_r: Dict[str, Dict[str, Any]] = {}
        for rname, lo, hi in reg2_bounds:
            g_idx = {i for i, n in enumerate(gt_in) if lo <= int(n["pitch_midi"]) <= hi}
            p50_i = {i for i, e in enumerate(ev_in) if lo <= int(e["pitch_midi"]) <= hi}
            p100_i = {i for i, e in enumerate(ev_in_100) if lo <= int(e["pitch_midi"]) <= hi}
            p250_i = {i for i, e in enumerate(ev_in_250) if lo <= int(e["pitch_midi"]) <= hi}
            tp50_v, pr50_v, ng_v, m50_v = ev3a._bucket_f1_from_pairs(g_idx, p50_i, p50)
            _, _, _, m100_v = ev3a._bucket_f1_from_pairs(g_idx, p100_i, p100)
            tp250_v, _, _, m250_v = ev3a._bucket_f1_from_pairs(g_idx, p250_i, p250)
            _, _, _, off_v = ev3a._bucket_f1_from_pairs(g_idx, p50_i, poff)
            gt_sub = [gt_in[i] for i in sorted(g_idx)]
            ev_sub = [ev_in[i] for i in sorted(p50_i)]
            fr_v = float(b1_m._score_frame_grid_100ms(e2g(ev_sub, dur_s), gt_sub, hop_s=0.10).get("frame_f1", 0.0)) if (gt_sub or ev_sub) else None
            mix_r[rname] = {
                "has_gt": bool(g_idx),
                "m50": m50_v, "m100": m100_v, "m250": m250_v, "off50": off_v, "fr100": fr_v,
                "tp50": tp50_v, "tp250": tp250_v, "pred": pr50_v, "gt": ng_v,
            }
        per_mix_reg.append({"reg3": mix_r})
    return ev3a._agg_det_strata(per_mix_reg, "reg3", [r for r, _, _ in reg2_bounds])


def classify_gate_rejects_e102_a4(
    arm: str,
    tb_pub_keys: Sequence[str],
    meta_s1: Mapping[str, Mapping[str, Any]],
    raw_a: Mapping[str, Mapping[str, Any]],
    base_ev_by_pk: Mapping[str, Sequence[Mapping[str, Any]]],
    s30_mod: Any,
    det_s3x_mod: Any,
) -> Dict[str, Any]:
    """Evaluator-only `E102-A1/A2/A4` diagnostics (`track_det_diag[arm]`, strictly outside all gates)."""
    case_b_tot = 0
    h1_none_tot = 0
    rej_by_gate: Dict[str, int] = {g: 0 for g in det_s3x_mod.GATE_REJECT_NAMES}
    rej_by_gate_bucket: Dict[str, Dict[str, int]] = {
        g: {"near_cl_TP": 0, "near_cl_harm_FP": 0, "near_cl_other_FP": 0, "far_cl_FP": 0, "same_pitch_retrig_FP": 0}
        for g in det_s3x_mod.GATE_REJECT_NAMES
    }
    em_tot_vals: List[float] = []
    em_unc_vals: List[float] = []

    for pk, rec in raw_a.items():
        dg = rec["diag"][arm]
        case_b_tot += int(dg.get("case_b_veto_count", 0))
        h1_none_tot += int(dg.get("h1_is_peak_none_frames", 0))
        for g_name, cnt in dg.get("reject_by_gate", {}).items():
            if g_name in rej_by_gate:
                rej_by_gate[g_name] += int(cnt)

    # Split `TB` gate rejects by Autopsy A bucket + record emergence tot vs uncollided (`E102-A4`)
    for pk in tb_pub_keys:
        mm = meta_s1[pk]
        suite = str(mm["suite"])
        clusters = [float(c) for c in mm["clusters"]]
        gt = [n for n in mm["notes"] if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
        gt_targets = [(float(g["onset_s"]), s30_mod._target_pitches(suite, g)[1]) for g in gt]
        ev_arm = raw_a[pk]["events"][arm]
        ev_base = base_ev_by_pk[pk]
        rej_list = raw_a[pk]["diag"][arm].get("gate_rejects", [])
        for t_r, k_r, g_name, em_tot, em_unc in rej_list:
            if g_name not in rej_by_gate_bucket:
                continue
            if g_name == "emergence":
                if em_tot is not None:
                    em_tot_vals.append(float(em_tot))
                if em_unc is not None:
                    em_unc_vals.append(float(em_unc))
            is_tp_cand = any((k_r in t_tup) and abs(t_r - gon) <= 0.050 + 1e-9 for gon, t_tup in gt_targets)
            if is_tp_cand:
                bkt = "near_cl_TP"
            elif clusters and min(abs(t_r - c) for c in clusters) > 0.050 + 1e-9:
                bkt = "far_cl_FP"
            else:
                retrig = any(
                    int(e["pitch_midi"]) == k_r and float(e["onset_s"]) < t_r and float(e["offset_s"]) >= t_r - 0.250
                    for e in ev_arm
                )
                if retrig:
                    bkt = "same_pitch_retrig_FP"
                else:
                    fake_ev = {"onset_s": t_r, "offset_s": t_r + 0.040, "pitch_midi": k_r}
                    harm_hit = any(
                        int(e["pitch_midi"]) < k_r
                        and (k_r - int(e["pitch_midi"])) in HARM_ALL_SET
                        and _events_overlap_or_near(e, fake_ev)
                        for e in (list(ev_arm) + list(ev_base))
                    )
                    bkt = "near_cl_harm_FP" if harm_hit else "near_cl_other_FP"
            rej_by_gate_bucket[g_name][bkt] += 1

    em_diag = {
        "count": len(em_tot_vals),
        "n_with_uncoll_bands": len(em_unc_vals),
        "median_tot_db": round(float(np.median(em_tot_vals)), 4) if em_tot_vals else None,
        "median_uncoll_db": round(float(np.median(em_unc_vals)), 4) if em_unc_vals else None,
        "frac_uncoll_ge_3db": round(float(sum(1 for x in em_unc_vals if x >= 3.0)) / float(len(em_unc_vals)), 4) if em_unc_vals else None,
    }
    return {
        "case_b_veto_count": int(case_b_tot),
        "h1_is_peak_none_frames": int(h1_none_tot),
        "reject_by_gate": rej_by_gate,
        "reject_by_gate_and_bucket_tb": rej_by_gate_bucket,
        "emergence_rejected_diag": em_diag,
    }


# =============================================================================
# 3. Persistent `spawn` Worker Pool (Phases A, B, C; Allowlisted Payloads Only)
# =============================================================================
def _assert_job_allowlisted(job: Mapping[str, Any]) -> None:
    ph = job.get("phase")
    if ph == "A":
        allow = {
            "phase", "pub_key", "audio_abs", "sr", "scale", "need_cluster", "run_clust_4c",
            "do_swap_audit", "opaque_idx", "est_cost",
        }
    elif ph == "B":
        allow = {
            "phase", "pub_key", "audio_abs", "sr", "scale", "eval_spans", "oracle_k",
            "run_forced_k", "opaque_idx", "est_cost",
        }
    elif ph == "C":
        allow = {
            "phase", "pub_key", "audio_abs", "sr", "scale", "eval_spans", "opaque_idx", "est_cost",
        }
    else:
        raise AssertionError(f"Unknown worker job phase: {ph!r}")
    extra = set(job.keys()) - allow
    if extra:
        raise AssertionError(f"Worker job phase={ph} has disallowed keys: {sorted(extra)}")
    if ph in ("B", "C"):
        for sp in job.get("eval_spans", ()):
            if set(sp.keys()) != {"pitch_midi", "onset_s", "offset_s"}:
                raise AssertionError(f"Phase {ph} span has disallowed keys: {sorted(sp.keys())}")


def _compact_s3x_diag(dg: Mapping[str, Any]) -> Dict[str, Any]:
    pb = dg.get("proxy_base", {}) if isinstance(dg, Mapping) else {}
    ps = dg.get("proxy_s3x", {}) if isinstance(dg, Mapping) else {}
    tr = dg.get("tracker", {}) if isinstance(dg, Mapping) else {}
    if not ps and isinstance(dg, Mapping):
        pr = dg.get("proxy", {}) if isinstance(dg.get("proxy"), Mapping) else {}
        return {
            "n_proxy_cache_hits": int(pr.get("n_proxy_cache_hits", 0)),
            "n_proxy_calls": int(pr.get("n_calls", 0)),
            "n_rep_cands_proposed": 0,
            "n_rep_admitted_calls": 0,
            "n_rep_admitted_keys": 0,
            "n_rep_admitted": 0,
            "n_eof_stubs_dropped": 0,
            "case_b_veto_count": 0,
            "h1_is_peak_none_frames": 0,
            "reject_by_gate": {},
            "gate_rejects": [],
        }
    return {
        "n_proxy_cache_hits": int(pb.get("n_proxy_cache_hits", 0)) + int(ps.get("n_proxy_cache_hits", 0)),
        "n_proxy_calls": int(ps.get("n_calls", 0)),
        "n_rep_cands_proposed": int(ps.get("n_rep_cands_proposed", 0)),
        "n_rep_admitted_calls": int(ps.get("n_rep_admitted_calls", 0)),
        "n_rep_admitted_keys": int(ps.get("n_rep_admitted_keys", 0)),
        "n_rep_admitted": int(tr.get("n_rep_admitted", 0)),
        "n_eof_stubs_dropped": int(tr.get("n_eof_stubs_dropped", 0)),
        "case_b_veto_count": int(ps.get("case_b_veto_count", 0)),
        "h1_is_peak_none_frames": int(ps.get("h1_is_peak_none_frames", 0)),
        "reject_by_gate": dict(ps.get("reject_by_gate", {})),
        "gate_rejects": list(ps.get("gate_rejects", [])),
    }


def _eval_digital_silence_all_s3x(
    bank: Any,
    cal: Dict[str, Any],
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    s3a_det_mod: Any,
    det_s3x_mod: Any,
    b3_cfgs: Tuple[Any, Any, Any, Any, Any],
) -> Dict[str, int]:
    sr = int(bank.sr)
    n_b = int(s3_par["b1"].N_B)
    probes = [
        np.zeros((int(round(d_s * sr)), 2), dtype=np.float64)
        for d_s in (0.50, 1.00, 1.50, 2.00)
    ]
    out: Dict[str, int] = {a: 0 for a in det_s3x_mod.ALL_DET_ARMS}
    for w_z in probes:
        fe_z = s3_par["s1b"].extract_bloch6_temporal_front_end(bank, w_z, hop_s=0.020)
        fe10_z = s3_par["s3b"].extract_10ms_stereo_front_end(bank, w_z, s3_par["b1"]._bloch6_from_z, n_b, hop_s=0.010)
        for a in det_s3x_mod.ALL_DET_ARMS:
            evs, _, _ = det_s3x_mod.run_g06s3x_track(
                w_z, bank, cal, a, s3_par, par_full, ev6, s3a_det_mod,
                fe_in=fe_z, fe10_in=fe10_z, return_grid=False, proxy_cache=None, b3_cfgs=b3_cfgs,
            )
            out[a] += len(evs)
    return out


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t_init = time.perf_counter()
    try:
        assert __debug__, "Worker must NOT run with -O!"
        install_audit_guard(f"G06-S3X-W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        ev6 = load_mod("eval_g06_dev_w", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev1 = load_mod("eval_g06_s1_w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        ev3a = load_mod("eval_g06_s3a_w", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
        s3a_det = load_mod("g06_s3a_det_w", br / "studies/G06_S3_attribution_clustering/g06_s3a_det_arms.py", EXTRA_EXPECTED_SHAS["g06_s3a_det_arms"])
        clsc = load_mod("g06_s3a_clust_w", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
        det_m = load_mod("g06_s3x_det_w", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_det.py", DET_S3X_SHA)
        clust_m = load_mod("g06_s3x_clust_w", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py", CLUST_S3X_SHA)
        obs_g5s3 = load_mod("g05_s3_w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        par_full = dict(par_raw)
        par_full["g05_s3"] = obs_g5s3
        s3_par = {k: par_raw[k] for k in par_raw if k not in ("g04_s3", "g05_s1", "g05_s2")}
        b1_m, s1b_m, s2b_m, s3b_m = s3_par["b1"], s3_par["s1b"], s3_par["s2b"], s3_par["s3b"]
        n_b = int(b1_m.N_B)
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(par_full["g04_s3"], s3_par)
        f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
        b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)
        det_m.get_track_notes_g06s3x(par_full, s3a_det)
        banks: Dict[int, Any] = {sr: par_raw["s3a"].MultiResParsevalBankS3(sr=sr) for sr in (44100, 48000)}
        cals: Dict[int, Dict[str, Any]] = {44100: cal_pack["cal441_g4"], 48000: cal_pack["cal48_g4"]}
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)
        fe_cache: Dict[str, Tuple[Dict[str, Any], int]] = {}
        out_q.put(("INIT", wid, round(time.perf_counter() - t_init, 3)))
    except BaseException:
        out_q.put(("ERR", wid, "INIT\n" + traceback.format_exc(), int(_AUDIT_STATE["blocked"])))
        return

    t_work = 0.0
    while True:
        job = work_q.get()
        if job is None:
            out_q.put(("DONE", wid, round(t_work, 3), int(_AUDIT_STATE["blocked"])))
            return
        t0 = time.perf_counter()
        pk = str(job.get("pub_key", "UNKNOWN"))
        ph = str(job.get("phase", "?"))
        try:
            _assert_job_allowlisted(job)
            sr = int(job["sr"])
            scale = float(job["scale"])
            bank = banks[sr]
            cal = cals[sr]
            if ph == "A":
                wav = ev1._load_audio(Path(job["audio_abs"]), sr, scale)
                skip_flags = {
                    "empty_wav": bool(len(wav) == 0),
                    "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                    "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
                }
                need_cl = bool(job["need_cluster"])
                run_4c = bool(job["run_clust_4c"])
                do_swap = bool(job["do_swap_audit"])

                events_by_arm: Dict[str, List[Dict[str, Any]]] = {}
                diag_by_arm: Dict[str, Dict[str, Any]] = {}
                clust_4c_ev: Dict[str, List[Dict[str, Any]]] = {}
                clust_4c_dg: Dict[str, Dict[str, Any]] = {}
                clust_4c_drift: Dict[str, float] = {}
                swap_diffs_det: Dict[str, float] = {}
                swap_cnts_det: Dict[str, int] = {}
                swap_ari_clust: Dict[str, float] = {}

                if not (skip_flags["empty_wav"] or skip_flags["wav_too_short"]):
                    fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
                    fe10_cur = s3b_m.extract_10ms_stereo_front_end(bank, wav, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                    pcache: Dict[bytes, Any] = {}
                    for a in det_m.ALL_DET_ARMS:
                        ev_a, dg_a, _ = det_m.run_g06s3x_track_clustered(
                            wav, bank, cal, fe_cur, fe10_cur, a, need_cl,
                            s3_par, par_full, ev6, s3a_det, proxy_cache=pcache, b3_cfgs=b3_cfgs,
                        )
                        events_by_arm[a] = ev_a
                        diag_by_arm[a] = _compact_s3x_diag(dg_a)

                    # Primary `4c_b3` clustering on stripped `S3X-0` events (`0.0` event drift)
                    if run_4c:
                        unlbl_b3 = ev3a._strip_unlabeled(events_by_arm["S3X-0"])
                        clust_4c_ev, clust_4c_dg = clust_m.run_all_s3x_clust_arms_for_events(
                            unlbl_b3, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None,
                        )
                        for ca in clust_m.ALL_CLUST_ARMS:
                            clust_4c_drift[ca] = ev3a._max_event_metric_delta(unlbl_b3, clust_4c_ev[ca])
                        fe_cache[pk] = (fe_cur, sr)

                    # `L <-> R` swap invariance audit on `SWAP_AUDIT_KEYS`
                    if do_swap and not skip_flags["zero_energy"]:
                        w_sw = wav[:, ::-1].copy()
                        fe_sw = s1b_m.extract_bloch6_temporal_front_end(bank, w_sw, hop_s=0.020)
                        fe10_sw = s3b_m.extract_10ms_stereo_front_end(bank, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                        pc_sw: Dict[bytes, Any] = {}
                        for a in det_m.ALL_DET_ARMS:
                            ev_sw, _, _ = det_m.run_g06s3x_track_clustered(
                                w_sw, bank, cal, fe_sw, fe10_sw, a, need_cl,
                                s3_par, par_full, ev6, s3a_det, proxy_cache=pc_sw, b3_cfgs=b3_cfgs,
                            )
                            _, max_d = ev3a._events_exact_equal(events_by_arm[a], ev_sw, 0.0)
                            swap_diffs_det[a] = float(max_d)
                            swap_cnts_det[a] = ev3a._event_sym_diff_count(events_by_arm[a], ev_sw)
                        if run_4c:
                            unlbl_sw = ev3a._strip_unlabeled(events_by_arm["S3X-0"])
                            cl_sw_ev, _ = clust_m.run_all_s3x_clust_arms_for_events(
                                unlbl_sw, cal, centers_hz, fe_sw, s2b_m, clsc, forced_k=None,
                            )
                            for ca in clust_m.ALL_CLUST_ARMS:
                                swap_ari_clust[ca] = ev3a._clust_partition_ari(clust_4c_ev[ca], cl_sw_ev[ca])
                        del fe_sw, fe10_sw, pc_sw
                    del fe10_cur, pcache
                    if not run_4c:
                        del fe_cur
                else:
                    for a in det_m.ALL_DET_ARMS:
                        events_by_arm[a] = []
                        diag_by_arm[a] = _compact_s3x_diag({})

                dt = time.perf_counter() - t0
                t_work += dt
                out_q.put(("ITEM_A", wid, pk, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "events": events_by_arm,
                    "diag": diag_by_arm,
                    "skip_flags": skip_flags,
                    "clust_4c_ev": clust_4c_ev,
                    "clust_4c_dg": clust_4c_dg,
                    "clust_4c_drift": clust_4c_drift,
                    "swap_diffs_det": swap_diffs_det,
                    "swap_cnts_det": swap_cnts_det,
                    "swap_ari_clust": swap_ari_clust,
                }))

            elif ph == "B":
                cached = fe_cache.get(pk)
                if cached is not None and cached[1] == sr:
                    fe_cur = cached[0]
                else:
                    wav = ev1._load_audio(Path(job["audio_abs"]), sr, scale)
                    fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
                    fe_cache[pk] = (fe_cur, sr)
                spans = ev3a._strip_unlabeled(job["eval_spans"])
                k_ora = int(job["oracle_k"])
                cl_4a_ev, cl_4a_dg = clust_m.run_all_s3x_clust_arms_for_events(
                    spans, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None,
                )
                cl_4a_fk_dg: Dict[str, Dict[str, Any]] = {}
                if bool(job.get("run_forced_k", False)) and k_ora >= 1:
                    _, cl_4a_fk_dg = clust_m.run_all_s3x_clust_arms_for_events(
                        spans, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=k_ora,
                    )
                dt = time.perf_counter() - t0
                t_work += dt
                out_q.put(("ITEM_B", wid, pk, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "clust_4a_ev": cl_4a_ev,
                    "clust_4a_dg": cl_4a_dg,
                    "clust_4a_fk_dg": cl_4a_fk_dg,
                }))

            elif ph == "C":
                cached = fe_cache.get(pk)
                if cached is not None and cached[1] == sr:
                    fe_cur = cached[0]
                else:
                    wav = ev1._load_audio(Path(job["audio_abs"]), sr, scale)
                    fe_cur = s1b_m.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
                spans = ev3a._strip_unlabeled(job["eval_spans"])
                cl_cpl_ev, cl_cpl_dg = clust_m.run_all_s3x_clust_arms_for_events(
                    spans, cal, centers_hz, fe_cur, s2b_m, clsc, forced_k=None,
                )
                dt = time.perf_counter() - t0
                t_work += dt
                out_q.put(("ITEM_C", wid, pk, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "coupled_ev": cl_cpl_ev,
                    "coupled_dg": cl_cpl_dg,
                }))
        except BaseException:
            out_q.put(("ERR", wid, f"{ph}:{pk}\n" + traceback.format_exc(), int(_AUDIT_STATE["blocked"])))
            return


def _selftest_spawn_worker(wid: int, work_q: Any, out_q: Any) -> None:
    try:
        assert __debug__, "ST-4 worker must NOT run with -O!"
        install_audit_guard(f"G06-S3X-STW{wid}", allow_public_receipts=False)
        blocked_ok = 0
        for probe in (
            f"benchmarks/G06/tier_a_blind_v6/{_PRIV_TOK}/x.json",
            "coordination/board.json",
        ):
            try:
                os.stat(probe)
            except PermissionError:
                blocked_ok += 1
        assert blocked_ok == 2, f"ST-4 worker audit hook missed block: {blocked_ok}/2"
        b0_init = int(_AUDIT_STATE["blocked"])
        out_q.put(("INIT", wid, float(blocked_ok)))
        while True:
            job = work_q.get()
            if job is None:
                out_q.put(("DONE", wid, 0.01, int(_AUDIT_STATE["blocked"]) - b0_init))
                return
            _assert_job_allowlisted(job)
            ph = str(job["phase"])
            pk = str(job["pub_key"])
            tag = {"A": "ITEM_A", "B": "ITEM_B", "C": "ITEM_C"}[ph]
            out_q.put((tag, wid, pk, {"ok": True, "opaque_idx": int(job["opaque_idx"])}))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


# =============================================================================
# 4. Mandatory Synthetic `--selftest` Suite (`ST-1..ST-10`, `E101-G6`, `E102-A5`)
# =============================================================================
def _mk_tone_env(
    t: np.ndarray,
    f0: float,
    t_on: float,
    t_off: float,
    n_harm: int = 8,
    roll: float = 1.0,
    atk_s: float = 0.012,
    rel_s: float = 0.025,
    dec_tau: float = 0.0,
    amp: float = 1.0,
    odd_only: bool = False,
    h2_boost: float = 1.0,
    ph0: float = 0.0,
) -> np.ndarray:
    env = np.clip((t - t_on) / max(atk_s, 1e-4), 0.0, 1.0) * np.clip((t_off - t) / max(rel_s, 1e-4), 0.0, 1.0)
    if dec_tau > 0.0:
        env = env * np.exp(-np.maximum(t - t_on, 0.0) / dec_tau)
    sig = np.zeros_like(t, dtype=np.float64)
    nyq = 0.5 / float(t[1] - t[0])
    for h in range(1, n_harm + 1):
        if odd_only and (h % 2 == 0):
            continue
        fh = float(h) * f0
        if fh >= nyq - 200.0:
            break
        w_h = (1.0 / (float(h) ** roll)) * (h2_boost if h == 2 else 1.0)
        sig += w_h * np.sin(2.0 * math.pi * fh * t + ph0 + 0.37 * float(h))
    return amp * sig * env


def _build_synth_clust_pack(
    events: Sequence[Dict[str, Any]],
    raw_13: np.ndarray,
    c3_4: np.ndarray,
    conf: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    n = len(events)
    return {
        "raw": np.asarray(raw_13, dtype=np.float64),
        "mask": np.ones((n, 13), dtype=np.float64),
        "conf": np.ones(n, dtype=np.float64) if conf is None else np.asarray(conf, dtype=np.float64),
        "c3_raw": np.asarray(c3_4, dtype=np.float64),
        "c3_mask": np.ones((n, 4), dtype=np.float64),
    }


def run_selftest(br: Path, self_p: Path) -> int:
    """Execute `ST-1..ST-10` (`0` real dataset audio reads, `0` writes, `E101-G6` & `E102-A5`)."""
    t0 = time.perf_counter()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Strictly enforce ZERO real dataset audio opens throughout `--selftest`!
    install_audit_guard("G06-S3X-ST", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=True)

    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev3a = load_mod("eval_g06_s3a_st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_st", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    s3a_det = load_mod("g06_s3a_det_st", br / "studies/G06_S3_attribution_clustering/g06_s3a_det_arms.py", EXTRA_EXPECTED_SHAS["g06_s3a_det_arms"])
    clsc = load_mod("g06_s3a_clust_st", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", EXTRA_EXPECTED_SHAS["g06_s3a_clust_sc"])
    det_m = load_mod("g06_s3x_det_st", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_det.py", DET_S3X_SHA)
    clust_m = load_mod("g06_s3x_clust_st", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py", CLUST_S3X_SHA)
    obs_g5s3 = load_mod("g05_s3_st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])

    cal_pack_st, s3_par, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m, s3b_m, g04_s3 = s3_par["b1"], s3_par["s1b"], s3_par["s2b"], s3_par["s3b"], par_full["g04_s3"]
    n_b = int(b1_m.N_B)
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)
    s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(g04_s3, s3_par)
    f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
    b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)

    sr = 44100
    bank = par_full["s3a"].MultiResParsevalBankS3(sr=sr)
    cal = cal_pack_st["cal441_g4"]
    key_h_band = cal["key_h_band"]
    fs_ref = float(b1_m.FS_REF)

    # ---- ST-1: `c^0` (`0.5x/2.0x`), `L <-> R` invariance, `S3X-0 == B3`, `S3X-C0 == D15`, `f_unmix` parity ----
    t1 = np.arange(int(1.2 * sr), dtype=np.float64) / float(sr)
    s48 = _mk_tone_env(t1, float(b1_m.midi_to_hz(48)), 0.10, 1.10, 7, 1.1)
    s55 = _mk_tone_env(t1, float(b1_m.midi_to_hz(55)), 0.10, 1.10, 7, 1.1, ph0=0.4)
    s64 = _mk_tone_env(t1, float(b1_m.midi_to_hz(64)), 0.10, 1.10, 6, 1.2, ph0=0.8)
    w1 = np.column_stack([0.8 * s48 + 0.5 * s55 + 0.25 * s64, 0.3 * s48 + 0.5 * s55 + 0.85 * s64]) * (0.10 * fs_ref)
    w_05, w_20, w_sw = 0.5 * w1, 2.0 * w1, w1[:, ::-1].copy()
    fe_05 = s1b_m.extract_bloch6_temporal_front_end(bank, w_05, hop_s=0.020)
    fe10_05 = s3b_m.extract_10ms_stereo_front_end(bank, w_05, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_20 = s1b_m.extract_bloch6_temporal_front_end(bank, w_20, hop_s=0.020)
    fe10_20 = s3b_m.extract_10ms_stereo_front_end(bank, w_20, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_sw = s1b_m.extract_bloch6_temporal_front_end(bank, w_sw, hop_s=0.020)
    fe10_sw = s3b_m.extract_10ms_stereo_front_end(bank, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)

    ev_b3_ref, _, _ = g04_s3.run_g04s3_track(w1, bank, cal, s2_c, s3b_c, g4_c, s3_c, parents=s3_par, return_grid=False)
    ev_s3x0_dir, _, _ = det_m.run_g06s3x_track(w1, bank, cal, "S3X-0", s3_par, par_full, ev6, s3a_det, b3_cfgs=b3_cfgs)
    ev_s3x0_cmp, _, _ = det_m.run_g06s3x_track(w1, bank, cal, "S3X-0", s3_par, par_full, ev6, s3a_det, b3_cfgs=b3_cfgs, use_compiled_for_default=True)
    assert ev3a._events_exact_equal(ev_b3_ref, ev_s3x0_dir, 0.0)[0] and ev3a._events_exact_equal(ev_b3_ref, ev_s3x0_cmp, 0.0)[0]

    for a in det_m.ALL_DET_ARMS:
        e05, _, _ = det_m.run_g06s3x_track_clustered(w_05, bank, cal, fe_05, fe10_05, a, True, s3_par, par_full, ev6, s3a_det, b3_cfgs=b3_cfgs)
        e20, _, _ = det_m.run_g06s3x_track_clustered(w_20, bank, cal, fe_20, fe10_20, a, True, s3_par, par_full, ev6, s3a_det, b3_cfgs=b3_cfgs)
        esw, _, _ = det_m.run_g06s3x_track_clustered(w_sw, bank, cal, fe_sw, fe10_sw, a, True, s3_par, par_full, ev6, s3a_det, b3_cfgs=b3_cfgs)
        assert ev3a._events_exact_equal(e05, e20, 0.0)[0], f"ST-1 Det scale diff on {a}"
        assert ev3a._events_exact_equal(e05, esw, 0.0)[0], f"ST-1 Det L<->R diff on {a}"

    unlbl_st1 = ev3a._strip_unlabeled(ev_b3_ref)
    fu_15 = clsc.extract_event_features_s3a(unlbl_st1, cal, centers_hz, fe_05, s2b_m, use_unmix=True, compute_c3_cues=False)
    fu_19 = clsc.extract_event_features_s3a(unlbl_st1, cal, centers_hz, fe_05, s2b_m, use_unmix=True, compute_c3_cues=True)
    for fk in ("raw", "mask", "conf"):
        assert np.array_equal(fu_15[fk], fu_19[fk]), f"ST-1 f_unmix c3=False vs True drift on {fk}"
    cl_05, _ = clust_m.run_all_s3x_clust_arms_for_events(unlbl_st1, cal, centers_hz, fe_05, s2b_m, clsc)
    cl_20, _ = clust_m.run_all_s3x_clust_arms_for_events(unlbl_st1, cal, centers_hz, fe_20, s2b_m, clsc)
    cl_sw, _ = clust_m.run_all_s3x_clust_arms_for_events(unlbl_st1, cal, centers_hz, fe_sw, s2b_m, clsc)
    c0_d15, _ = clsc.assign_tracks_s3a_arm("S3-C0", unlbl_st1, clsc.extract_event_features_s3a(unlbl_st1, cal, centers_hz, fe_05, s2b_m, False, False), s2b_m)
    assert ev3a._clust_partition_ari(cl_05["S3X-C0"], c0_d15) == 1.0
    for ca in clust_m.ALL_CLUST_ARMS:
        assert ev3a._clust_partition_ari(cl_05[ca], cl_20[ca]) == 1.0, f"ST-1 Clust scale ARI!=1 on {ca}"
        assert ev3a._clust_partition_ari(cl_05[ca], cl_sw[ca]) == 1.0, f"ST-1 Clust swap ARI!=1 on {ca}"
        assert ev3a._max_event_metric_delta(unlbl_st1, cl_05[ca]) == 0.0, f"ST-1 Clust drift on {ca}"
    print("[PASS 1] ST-1: c^0 (0.5x/2.0x) & L<->R exact across S3X-0..D3 & S3X-C0..C3, B3/D15/f_unmix parity exact")

    # ---- ST-2: `Delta_+ C` PSD `C_pre`, decay zero-leak, `V6_tot == v6_p`, AND exact `2.0 * P_bg == P_b` unit check ----
    t_u = np.arange(sr, dtype=np.float64) / float(sr)
    sg_u = ev3a._mk_synth_tone(t_u, sr, float(b1_m.midi_to_hz(60)), 5, 1.0) * (0.10 * fs_ref)
    w_u = np.column_stack([0.8 * sg_u, 0.4 * sg_u])
    fe_u = s1b_m.extract_bloch6_temporal_front_end(bank, w_u, hop_s=0.020)
    t_mid = 25
    c_mid = np.array([int(round(float(fe_u["times"][t_mid]) * sr))], dtype=np.int64)
    v_mr_ex = bank.extract(w_u, centers_samp=c_mid)["V_mr"][0]
    rel_v6 = float(np.max(np.abs(fe_u["V6_tot"][t_mid] - v_mr_ex[:, :n_b]))) / max(float(np.max(v_mr_ex[:, :n_b])), 1e-30)
    p_b_ex = v_mr_ex[0, n_b:] + v_mr_ex[1, n_b:]
    rel_pbg = float(np.max(np.abs(2.0 * fe_u["P_bg"][t_mid] - p_b_ex))) / max(float(np.max(p_b_ex)), 1e-30)
    assert rel_v6 < 1e-12 and rel_pbg < 1e-12, f"ST-2 unit mismatch: rel_v6={rel_v6}, rel_pbg={rel_pbg}"
    # Decay tail `gamma = 0.80 <= 0.85` -> exact `0`
    v6_pre_t = np.stack([
        s3a_det.cov_to_bloch6(np.full(n_b, 50.0), np.full(n_b, 30.0), np.full(n_b, 20.0 + 10.0j)),
        s3a_det.cov_to_bloch6(np.full(n_b, 30.0), np.full(n_b, 50.0), np.full(n_b, -15.0 + 12.0j)),
        s3a_det.cov_to_bloch6(np.full(n_b, 40.0), np.full(n_b, 40.0), np.full(n_b, 5.0 - 20.0j)),
    ], axis=0)
    v6_tot_dec = np.zeros((10, 6, n_b), dtype=np.float64)
    v6_tot_dec[1:4] = v6_pre_t
    v6_dec_post = np.hstack([0.80 * np.mean(v6_pre_t, axis=0), s3a_det.cov_to_bloch6(np.full(n_b, 1e-4), np.full(n_b, 1e-4), np.zeros(n_b, dtype=np.complex128))])
    p_raw_z = np.full((88, 12), -60.0)
    tb_z = np.zeros((88, 12))
    fpk_z = np.array([float(b1_m.midi_to_hz(21 + i)) for i in range(88)])
    for da in det_m.CAND_DET_ARMS:
        vv_d, _, cd_d = det_m.compute_s3x_det_view_and_cands(
            da, v6_dec_post, 5, 0.10, v6_tot_dec, None, None, None, set(), {}, 0,
            [48], p_raw_z, tb_z, fpk_z, np.ones(88, dtype=bool), cal, b1_m, g04_s3, s3a_det,
        )
        assert float(np.max(np.abs(vv_d))) == 0.0 and len(cd_d) == 0, f"ST-2 decay leaked on {da}"
    print(f"[PASS 2] ST-2: Delta_+ C PSD & decay=0, V6_tot==v6_p ({rel_v6:.1e}), 2.0*P_bg==P_b ({rel_pbg:.1e}) exact")

    # ---- ST-3: `E98-G1` `0/-10 dB` KL-MM + `pol6_by_k`, `E102-A1` (`case_b_veto_count == 0`), `E102-A6` edge guards ----
    b_60_6 = [int(b) for b in key_h_band[60 - 21, :6] if int(b) >= 0]
    pol_C = np.array([0.5, 0.5, 1.0, 0.0, 0.5, 0.5], dtype=np.float64)
    for db_off, ratio_t in ((0.0, 1.0), (-10.0, 0.10)):
        fit_b = ev3a._make_bloch6_base_fit(48, pol_C, 600.0, cal, n_b)
        v_r = np.zeros((6, n_b))
        v_r[:, b_60_6] = (100.0 * ratio_t) * pol_C[:, None]
        v_bg = np.full((6, n_b), 0.005)
        S_o, _, fo, rad = s3a_det.guarded_residual_klmm_admit("S3a-R2", v_r, v_bg, [48], np.full(88, -1.0), fit_b, [(60, pol_C, 20.0)], cal, n_b, 8, 1e-12)
        assert 60 in rad and 60 in S_o and fo is not None and 60 in fo["pol6_by_k"], f"ST-3 E98-G1 failed at {db_off} dB"
    # `E102-A6` zero-coverage Huber IRLS edge guard: dimension `d = 7` has `M[:, 7] == 0` -> exact `sigma_0_sq`
    X_z = np.random.default_rng(42).normal(0.0, 1.0, size=(8, 19))
    M_z = np.ones((8, 19), dtype=np.float64)
    M_z[:, 7] = 0.0
    sig_z = clust_m._huber_pooled_eb_var(X_z, M_z, np.ones(8), np.ones((8, 1)), np.zeros((1, 19)), 0.2025)
    assert abs(float(sig_z[7]) - 0.2025) < 1e-12 and np.all(np.isfinite(sig_z)), f"ST-3 E102-A6 zero-cov failed: {sig_z[7]}"
    print("[PASS 3] ST-3: E98-G1 0/-10 dB KL-MM + pol6_by_k, E102-A6 zero-coverage Huber IRLS exact")

    # ---- ST-4: Real `2`-worker Windows `spawn` `3`-phase IPC + sentinel shutdown + worker audit-hook ----
    ctx_st = mp.get_context("spawn")
    wq_st, oq_st = ctx_st.Queue(), ctx_st.Queue()
    pr_st = [ctx_st.Process(target=_selftest_spawn_worker, args=(wid, wq_st, oq_st)) for wid in range(2)]
    try:
        for p in pr_st:
            p.start()
        inits_st: List[float] = []
        for ph_lbl, ph_tag, n_j in (("A", "ITEM_A", 3), ("B", "ITEM_B", 3), ("C", "ITEM_C", 3)):
            for ji in range(n_j):
                if ph_lbl == "A":
                    jb = {
                        "phase": "A", "pub_key": f"ST::{ph_lbl}{ji}", "audio_abs": "", "sr": 44100,
                        "scale": 1.0, "need_cluster": False, "run_clust_4c": False, "do_swap_audit": False,
                        "opaque_idx": ji, "est_cost": 1.0,
                    }
                elif ph_lbl == "B":
                    jb = {
                        "phase": "B", "pub_key": f"ST::{ph_lbl}{ji}", "audio_abs": "", "sr": 44100,
                        "scale": 1.0, "eval_spans": [], "oracle_k": 1, "run_forced_k": False,
                        "opaque_idx": ji, "est_cost": 1.0,
                    }
                else:
                    jb = {
                        "phase": "C", "pub_key": f"ST::{ph_lbl}{ji}", "audio_abs": "", "sr": 44100,
                        "scale": 1.0, "eval_spans": [], "opaque_idx": ji, "est_cost": 1.0,
                    }
                wq_st.put(jb)
            got_ph = ev3a._collect_phase(pr_st, oq_st, ph_tag, n_j, 60.0, None, t0, ph_lbl, None, inits_out=(inits_st if ph_lbl == "A" else None))
            assert len(got_ph) == n_j
        for _ in range(2):
            wq_st.put(None)
        wt_st, wb_st = ev3a._finish_workers(pr_st, oq_st, 30.0)
        assert len(inits_st) == 2 and all(v == 2.0 for v in inits_st) and len(wt_st) == 2 and wb_st == 0
    finally:
        for p in pr_st:
            if p.is_alive():
                p.terminate()
    print("[PASS 4] ST-4: 2-worker spawn 3-phase IPC + sentinel shutdown + worker audit hook (blind & board.json blocked)")

    # ---- ST-5: `S3X-Clust` permutation invariance, `0.0` drift, `d_eb_l2 == _joint_l2` at `sigma_0_sq` ----
    evs_p = [
        {"pitch_midi": 48, "onset_s": 0.10 + 0.30 * i, "offset_s": 0.30 + 0.30 * i} for i in range(6)
    ] + [
        {"pitch_midi": 64, "onset_s": 0.12 + 0.30 * i, "offset_s": 0.32 + 0.30 * i} for i in range(6)
    ]
    r13 = np.zeros((12, 13), dtype=np.float64)
    r13[:6, 0] = -0.80
    r13[6:, 0] = +0.80
    c3_4 = np.zeros((12, 4), dtype=np.float64)
    c3_4[:6, :] = 0.2
    c3_4[6:, :] = 0.8
    pk_orig = _build_synth_clust_pack(evs_p, r13, c3_4)
    rev = list(reversed(range(12)))
    pk_rev = _build_synth_clust_pack([evs_p[i] for i in rev], r13[rev], c3_4[rev])
    for ca in clust_m.ALL_CLUST_ARMS:
        o1, d1 = clust_m.assign_tracks_s3x_arm(ca, evs_p, pk_orig, s2b_m, clsc)
        o2, d2 = clust_m.assign_tracks_s3x_arm(ca, [evs_p[i] for i in rev], pk_rev, s2b_m, clsc)
        assert d1["k_hat"] == 2 and d2["k_hat"] == 2 and ev3a._clust_partition_ari(o1, o2) == 1.0
        assert ev3a._max_event_metric_delta(evs_p, o1) == 0.0
    mu_a = np.linspace(-0.5, 0.5, 19); mu_b = np.linspace(0.3, -0.4, 19)
    val_1 = np.ones(19); g_1 = np.ones(19); sig_0 = np.full(19, 0.2025)
    d_eb = clust_m._d_eb_l2(mu_a, val_1, mu_b, val_1, sig_0, g_1, 1.0, 1.0, 0.2025)
    d_l2 = float(s2b_m._joint_l2(mu_a, val_1, mu_b, val_1, 1.0, 1.0))
    assert d_eb is not None and abs(d_eb - d_l2) < 1e-12, f"ST-5 d_eb_l2 mismatch: {d_eb} vs {d_l2}"
    print("[PASS 5] ST-5: S3X-Clust permutation invariance, 0.0 drift, d_eb_l2 == _joint_l2 exact")

    # ---- ST-6: Causality crosscheck (`0 ms` lookahead) & JSON hygiene ----
    cc = det_m.verify_det_causality_crosscheck(par_full, s3a_det)
    assert cc["exact"] is True, f"ST-6 causality crosscheck failed: {cc}"
    for bad_obj in ({"_priv": 1}, {_FORB_KEY_SL: "x"}, {"a": float("nan")}, {"a": "bad" + chr(64)}):
        caught = False
        try:
            _check_json_hygiene(bad_obj)
        except AssertionError:
            caught = True
        assert caught, f"ST-6 hygiene failed to reject {bad_obj!r}"
    print("[PASS 6] ST-6: causality_crosscheck.exact==True (0 ms lookahead) & JSON hygiene guards exact")

    # ---- ST-7: OS audit hook blocking blind/private/banks/audio + `11` negative seal cases + `_validate_out_dir` ----
    st_blk = {"blocked": 0, "blocked_events": []}
    hk_test = _make_audit_hook("ST7", allow_public_receipts=True, state=st_blk, branch_prefix=str(br), block_audio_opens=True)
    for bad_p in (
        str(br / f"benchmarks/G06/tier_a_blind_v6/{_PRIV_TOK}/x.json"),
        str(br / "benchmarks/G05/expansion_bank/x.wav"),
        str(br / "benchmarks/G06/tier_b_dev/g6d_01.wav"),
    ):
        caught = False
        try:
            hk_test("open", (bad_p, "r"))
        except PermissionError:
            caught = True
        assert caught, f"ST-7 hook failed to block {bad_p}"
    # Real public `G06` seal receipts pass + `11` negative `_check_seal_receipt` test cases (`[C-S3X-N2]`)
    for sk_st in ("tier_a_g06_blind_seal_receipt.json", "tier_b_g06_blind_seal_receipt.json"):
        _check_seal_receipt(json.loads((br / "benchmarks/G06" / sk_st).read_text(encoding="utf-8")), sk_st)
    good_h = {"a.wav": "0" * 64}
    neg_seals = [
        {"blind_v6_queries_opened": 1, "permanently_retired": False, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": True, "permanently_retired": False, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": False, "permanently_retired": False, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0.0, "permanently_retired": False, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": True, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": 0, "retries": 0, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 1, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": False, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "topup_used": 1, "file_sha256": good_h},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": {}},
        "not_a_dict",
    ]
    for ni, ns_bad in enumerate(neg_seals):
        caught = False
        try:
            _check_seal_receipt(ns_bad, f"neg_{ni}")  # type: ignore[arg-type]
        except AssertionError:
            caught = True
        assert caught, f"ST-7 seal check failed to reject case {ni}"
    s3x_root = br / "studies" / "G06_S3X_coupled_precision_clust"
    for bad_od in (s3x_root, br / "studies", s3x_root / "blind_out"):
        caught = False
        try:
            _validate_out_dir(br, bad_od)
        except ValueError:
            caught = True
        assert caught, f"ST-7 _validate_out_dir failed to reject {bad_od}"
    print("[PASS 7] ST-7: audit hook (blind/bank/audio), 2/2 real seals + 11/11 negative seal checks, _validate_out_dir exact")

    # ---- ST-8: Static SHA partition (`E102-A3` zero mutable), AST `top_expr == []`, LF/forb, `6`-tree `__pycache__` ----
    tr_p, exp_s = _all_tracked_paths(br, ev6, self_p)
    for forbid_mut in ("DIRECTOR_LOG.md", "RESEARCH_SNAPSHOT.md", "REPOS.json", "board.json"):
        assert all(p.name != forbid_mut for p in tr_p.values()), f"ST-8 E102-A3 mutable pin found: {forbid_mut}"
    assert all(p.suffix != ".npz" for p in tr_p.values()), "ST-8 .npz pin found!"
    for k_s, e_s in exp_s.items():
        got_s = sha256_file(tr_p[k_s])
        assert got_s == e_s, f"ST-8 SHA mismatch on {k_s}: got={got_s} exp={e_s}"
    sb = _partition_sha_breakdown(list(tr_p.keys()), set())
    assert sum(sb.values()) == len(tr_p) and len(tr_p) >= 96, f"ST-8 SHA partition bad: {sb}"
    for m_p in (s3x_root / "g06_s3x_det.py", s3x_root / "g06_s3x_clust.py", self_p.resolve()):
        raw_m = m_p.read_bytes()
        txt_m = raw_m.decode("utf-8")
        assert b"\r" not in raw_m and raw_m.endswith(b"\n") and chr(64) not in txt_m, f"ST-8 hygiene fail: {m_p.name}"
        hits_m = [w for w in _FORB_SUBSTRS if w in txt_m.lower()]
        assert not hits_m, f"ST-8 forbidden token {hits_m} in {m_p.name}"
        tree_m = ast.parse(txt_m, filename=m_p.name)
        top_e = [
            type(n).__name__ for n in tree_m.body
            if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
        ]
        assert not top_e, f"ST-8 top_expr non-empty in {m_p.name}: {top_e}"
    _assert_no_pycache_6trees(br)
    print(f"[PASS 8] ST-8: {len(tr_p)} static SHAs verified (0 mutable per E102-A3, breakdown={sb}), AST/LF/forb/6-tree __pycache__ clean")

    # ---- ST-9 (`E101-G6` Pre-Run Synthetic Gate — Hard Abort Trigger) ----
    # ST-9a: `12` co-onset bright harmonic ghosts (`h = 2..16`, same pan) vs `8` real chord TPs
    # (`4` asynchronous over `-4 dB` decaying bass + `4` co-onset distinct-pan incl. `+6 dB` masker & `-10 dB` upper)
    ghost_offs = (12, 19, 24, 28, 31, 34, 36, 38, 40, 43, 45, 48)
    ghost_rej = {a: 0 for a in det_m.CAND_DET_ARMS}
    tp_ret = {a: 0 for a in det_m.CAND_DET_ARMS}

    # Evaluate the `12` co-onset bright harmonic ghost scenarios at `k_lo = 48` (same pan `L=0.7, R=0.7`, rich `1/h^0.75` comb)
    t_9a = np.arange(int(0.80 * sr), dtype=np.float64) / float(sr)
    s_ghost_base = _mk_tone_env(t_9a, float(b1_m.midi_to_hz(48)), 0.16, 0.72, n_harm=16, roll=0.75, amp=0.14 * fs_ref)
    w_ghost = np.column_stack([0.7 * s_ghost_base, 0.7 * s_ghost_base])
    fe_gh = s1b_m.extract_bloch6_temporal_front_end(bank, w_ghost, hop_s=0.020)
    # Test frame `t = 10` (`0.20 s`, just after co-onset `0.16 s`) where `Delta_+ C` fires strongly on `48` & its `12` overtones
    t_f_g = 10
    # Construct exact `v6_p` with `b_ll = b_rr = P_bg` so `P_b = 2 * P_bg`
    v6_gh_p = np.hstack([
        fe_gh["V6_tot"][t_f_g],
        s3a_det.cov_to_bloch6(fe_gh["P_bg"][t_f_g], fe_gh["P_bg"][t_f_g], np.zeros(n_b, dtype=np.complex128)),
    ])
    p_h_gh = v6_gh_p[0, :n_b] + v6_gh_p[1, :n_b]
    p_b_gh = v6_gh_p[0, n_b:] + v6_gh_p[1, n_b:]
    p_raw_gh = np.full((88, 12), -60.0)
    tb_gh = np.full((88, 12), 0.0)
    for ki_g in range(88):
        for hi_g in range(12):
            bj = int(key_h_band[ki_g, hi_g])
            if bj >= 0:
                p_raw_gh[ki_g, hi_g] = 10.0 * math.log10(max(float(p_h_gh[bj]), 1e-30) / (2.0 * fs_ref * fs_ref))
                tb_gh[ki_g, hi_g] = 10.0 * math.log10(max(float(p_h_gh[bj]), 1e-30) / max(float(p_b_gh[bj]), 1e-30))
    for da in det_m.CAND_DET_ARMS:
        _, _, rnk_g = det_m.compute_s3x_det_view_and_cands(
            da, v6_gh_p, t_f_g, 0.20, fe_gh["V6_tot"], fe_gh["P_tot"], fe_gh["P_fast"], fe_gh["P_bg"],
            set(), {}, 8, [48], p_raw_gh, tb_gh, fpk_z, np.ones(88, dtype=bool), cal, b1_m, g04_s3, s3a_det,
        )
        prop_g = {k for k, _, _ in rnk_g}
        for off in ghost_offs:
            if (48 + off) not in prop_g:
                ghost_rej[da] += 1

    # Evaluate the `8` genuine chord TPs:
    # (1-4) `4` asynchronous upper entries (`+12, +19, +24, +28`) over `-4 dB` decaying bass `48` (`t_on_lo = 0.08`, `t_on_hi = 0.34`)
    for off_a in (12, 19, 24, 28):
        k_hi = 48 + off_a
        s_lo = _mk_tone_env(t_9a, float(b1_m.midi_to_hz(48)), 0.06, 0.74, n_harm=8, roll=1.2, dec_tau=0.55, amp=0.12 * fs_ref)
        s_hi = _mk_tone_env(t_9a, float(b1_m.midi_to_hz(k_hi)), 0.32, 0.74, n_harm=6, roll=1.1, amp=0.10 * fs_ref)
        w_as = np.column_stack([0.7 * s_lo + 0.7 * s_hi, 0.7 * s_lo + 0.7 * s_hi])
        fe_as = s1b_m.extract_bloch6_temporal_front_end(bank, w_as, hop_s=0.020)
        # Check across `t = 17..19` (`0.34..0.38 s`, onset + 2-hop persistence)
        for da in det_m.CAND_DET_ARMS:
            hit_as = False
            for t_as in (17, 18, 19):
                v6_as = np.hstack([
                    fe_as["V6_tot"][t_as],
                    s3a_det.cov_to_bloch6(fe_as["P_bg"][t_as], fe_as["P_bg"][t_as], np.zeros(n_b, dtype=np.complex128)),
                ])
                ph_a = v6_as[0, :n_b] + v6_as[1, :n_b]; pb_a = v6_as[0, n_b:] + v6_as[1, n_b:]
                pr_a = np.full((88, 12), -60.0); tb_a = np.zeros((88, 12))
                for ki_a in (48 - 21, k_hi - 21):
                    for hi_a in range(12):
                        bj = int(key_h_band[ki_a, hi_a])
                        if bj >= 0:
                            pr_a[ki_a, hi_a] = 10.0 * math.log10(max(float(ph_a[bj]), 1e-30) / (2.0 * fs_ref * fs_ref))
                            tb_a[ki_a, hi_a] = 10.0 * math.log10(max(float(ph_a[bj]), 1e-30) / max(float(pb_a[bj]), 1e-30))
                _, _, rnk_a = det_m.compute_s3x_det_view_and_cands(
                    da, v6_as, t_as, t_as * 0.020, fe_as["V6_tot"], fe_as["P_tot"], fe_as["P_fast"], fe_as["P_bg"],
                    {48}, {}, 4, [48], pr_a, tb_a, fpk_z, np.ones(88, dtype=bool), cal, b1_m, g04_s3, s3a_det,
                )
                if any(k == k_hi for k, _, _ in rnk_a):
                    hit_as = True
                    break
            if hit_as:
                tp_ret[da] += 1

    # (5-8) `4` co-onset distinct-pan chord notes (`+12`, `+19` with `-10 dB` softer upper voice, `+24` with `+6 dB` louder masker, `+31`)
    co_cases = (
        (12, 0.12, 0.10),   # equal-level distinct pan octave
        (19, 0.14, 0.045),  # `-10 dB` softer opposite-pan 12th (`[Mu-S3X-B1]` / `[Mu-S3X-N2]`)
        (24, 0.20, 0.10),   # `+6 dB` louder opposite-pan masker on double octave (`[A-S3X-N1]`)
        (31, 0.12, 0.08),   # distinct-pan major 17th+fifth (`+31`)
    )
    for off_c, amp_lo, amp_hi in co_cases:
        k_hi = 48 + off_c
        s_lo = _mk_tone_env(t_9a, float(b1_m.midi_to_hz(48)), 0.16, 0.72, n_harm=8, roll=1.2, amp=amp_lo * fs_ref)
        s_hi = _mk_tone_env(t_9a, float(b1_m.midi_to_hz(k_hi)), 0.16, 0.72, n_harm=6, roll=1.1, amp=amp_hi * fs_ref)
        w_co = np.column_stack([0.95 * s_lo + 0.10 * s_hi, 0.10 * s_lo + 0.95 * s_hi])
        fe_co = s1b_m.extract_bloch6_temporal_front_end(bank, w_co, hop_s=0.020)
        for da in det_m.CAND_DET_ARMS:
            hit_co = False
            for t_co in (9, 10, 11):
                v6_co = np.hstack([
                    fe_co["V6_tot"][t_co],
                    s3a_det.cov_to_bloch6(fe_co["P_bg"][t_co], fe_co["P_bg"][t_co], np.zeros(n_b, dtype=np.complex128)),
                ])
                ph_c = v6_co[0, :n_b] + v6_co[1, :n_b]; pb_c = v6_co[0, n_b:] + v6_co[1, n_b:]
                pr_c = np.full((88, 12), -60.0); tb_c = np.zeros((88, 12))
                for ki_c in (48 - 21, k_hi - 21):
                    for hi_c in range(12):
                        bj = int(key_h_band[ki_c, hi_c])
                        if bj >= 0:
                            pr_c[ki_c, hi_c] = 10.0 * math.log10(max(float(ph_c[bj]), 1e-30) / (2.0 * fs_ref * fs_ref))
                            tb_c[ki_c, hi_c] = 10.0 * math.log10(max(float(ph_c[bj]), 1e-30) / max(float(pb_c[bj]), 1e-30))
                _, _, rnk_c = det_m.compute_s3x_det_view_and_cands(
                    da, v6_co, t_co, t_co * 0.020, fe_co["V6_tot"], fe_co["P_tot"], fe_co["P_fast"], fe_co["P_bg"],
                    set(), {}, 8, [48], pr_c, tb_c, fpk_z, np.ones(88, dtype=bool), cal, b1_m, g04_s3, s3a_det,
                )
                if any(k == k_hi for k, _, _ in rnk_c):
                    hit_co = True
                    break
            if hit_co:
                tp_ret[da] += 1

    st9a_ok = all(ghost_rej[da] >= 9 and tp_ret[da] >= 7 for da in det_m.CAND_DET_ARMS)
    tag_9a = "PASS 9a" if st9a_ok else "FAIL 9a -- E101-G6 ABORT TRIGGER"
    print(f"[{tag_9a}] ST-9a: ghost_rej={ghost_rej} (need >=9/12), tp_ret={tp_ret} (need >=7/8)")

    # ST-9b: `7 Hz` `50%`-depth AM tremolo + `15 ms` broadband clack burst (`E102-A2` `h1_is_peak_none_frames == 0`)
    # + `160 ms` IOI repeated percussive staccato notes (`dur = 55 ms`, `dec_tau = 25 ms`, `100%` survival on `S3X-0` & `S3X-D2`)
    t_9b = np.arange(int(1.95 * sr), dtype=np.float64) / float(sr)
    rng_9b = np.random.default_rng(2026102)
    am_mod = 0.75 + 0.25 * np.sin(2.0 * math.pi * 7.0 * t_9b)  # `50%` peak-to-trough depth (`min/max = 0.50`)
    s_tr1 = _mk_tone_env(t_9b, float(b1_m.midi_to_hz(52)), 0.10, 1.46, n_harm=7, roll=1.2, amp=0.10 * fs_ref) * am_mod
    s_tr2 = _mk_tone_env(t_9b, float(b1_m.midi_to_hz(59)), 0.10, 1.46, n_harm=7, roll=1.2, amp=0.09 * fs_ref) * am_mod
    clack_env = np.exp(-0.5 * ((t_9b - 1.68) / 0.004) ** 2)
    clack = rng_9b.normal(0.0, 0.025 * fs_ref, size=len(t_9b)) * clack_env
    w_9b = np.column_stack([s_tr1 + s_tr2 + clack, s_tr1 + s_tr2 + clack])
    fe_9b = s1b_m.extract_bloch6_temporal_front_end(bank, w_9b, hop_s=0.020)
    fe10_9b = s3b_m.extract_10ms_stereo_front_end(bank, w_9b, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_9b_0, _, _ = det_m.run_g06s3x_track(w_9b, bank, cal, "S3X-0", s3_par, par_full, ev6, s3a_det, fe_in=fe_9b, fe10_in=fe10_9b, b3_cfgs=b3_cfgs)
    ev_9b_d1, _, _ = det_m.run_g06s3x_track(w_9b, bank, cal, "S3X-D1", s3_par, par_full, ev6, s3a_det, fe_in=fe_9b, fe10_in=fe10_9b, b3_cfgs=b3_cfgs)
    ev_9b_d2, _, dg_9b_d2 = det_m.run_g06s3x_track(w_9b, bank, cal, "S3X-D2", s3_par, par_full, ev6, s3a_det, fe_in=fe_9b, fe10_in=fe10_9b, b3_cfgs=b3_cfgs)
    assert int(dg_9b_d2["proxy_s3x"]["h1_is_peak_none_frames"]) == 0, "ST-9b E102-A2 FAIL: h1_is_peak was None!"
    assert int(dg_9b_d2["proxy_s3x"]["case_b_veto_count"]) == 0, "ST-9b E102-A1 FAIL: case_b_veto_count != 0!"
    clack_d2 = sum(1 for e in ev_9b_d2 if float(e["onset_s"]) >= 1.56)
    trem_d1 = sum(1 for e in ev_9b_d1 if 0.25 <= float(e["onset_s"]) < 1.56)
    trem_d2 = sum(1 for e in ev_9b_d2 if 0.25 <= float(e["onset_s"]) < 1.56)
    # Repeated `160 ms` IOI percussive staccato (`4` strikes, `dur = 55 ms`, `dec_tau = 25 ms`, `n_harm = 12`)
    t_stac = np.arange(int(1.10 * sr), dtype=np.float64) / float(sr)
    s_stac = np.zeros_like(t_stac)
    stac_onsets = (0.14, 0.30, 0.46, 0.62)
    for ton in stac_onsets:
        s_stac += _mk_tone_env(
            t_stac, float(b1_m.midi_to_hz(62)), ton, ton + 0.055,
            n_harm=12, roll=1.2, atk_s=0.005, rel_s=0.008, dec_tau=0.025, amp=0.11 * fs_ref,
        )
    w_stac = np.column_stack([s_stac, s_stac])
    fe_st = s1b_m.extract_bloch6_temporal_front_end(bank, w_stac, hop_s=0.020)
    fe10_st = s3b_m.extract_10ms_stereo_front_end(bank, w_stac, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_st_0, _, _ = det_m.run_g06s3x_track(w_stac, bank, cal, "S3X-0", s3_par, par_full, ev6, s3a_det, fe_in=fe_st, fe10_in=fe10_st, b3_cfgs=b3_cfgs)
    ev_st_d2, _, _ = det_m.run_g06s3x_track(w_stac, bank, cal, "S3X-D2", s3_par, par_full, ev6, s3a_det, fe_in=fe_st, fe10_in=fe10_st, b3_cfgs=b3_cfgs)
    stac_hits_0 = sum(1 for ton in stac_onsets if any(int(e["pitch_midi"]) == 62 and abs(float(e["onset_s"]) - ton) <= 0.050 for e in ev_st_0))
    stac_hits = sum(1 for ton in stac_onsets if any(int(e["pitch_midi"]) == 62 and abs(float(e["onset_s"]) - ton) <= 0.050 for e in ev_st_d2))
    assert stac_hits_0 == len(stac_onsets), f"ST-9b staccato B3 baseline fixture error: {stac_hits_0}/{len(stac_onsets)}"
    st9b_ok = bool(clack_d2 <= 1 and trem_d2 <= 5 and len(ev_9b_d2) <= len(ev_9b_0) and stac_hits == len(stac_onsets))
    tag_9b = "PASS 9b" if st9b_ok else "FAIL 9b -- E101-G6 ABORT TRIGGER"
    print(f"[{tag_9b}] ST-9b: clack_d2={clack_d2} trem_d1={trem_d1}->d2={trem_d2} tot_d2={len(ev_9b_d2)}<=b0={len(ev_9b_0)} stac={stac_hits}/{len(stac_onsets)} (b0={stac_hits_0}/4) h1_none=0 case_b=0")

    # ST-9c: bright-attack triads (`MIN_45_48_52` & `MAJ_48_52_55`, `n_harm = 12, roll = 1.0`, `0` harmonic FP on `D1..D3`
    # vs `S3X-0` control == `0`), treble `k = 88` (`h2 > h1`) preserved on `D3`, EOF `< 40 ms` stub == `0`
    t_9c = np.arange(int(0.90 * sr), dtype=np.float64) / float(sr)
    triad_specs = (
        ("MIN_45_48_52", (45, 48, 52)),
        ("MAJ_48_52_55", (48, 52, 55)),
    )
    triad_fps: Dict[str, Dict[str, List[int]]] = {}
    for t_name, t_pitches in triad_specs:
        s_tr = np.zeros_like(t_9c)
        for p_tr in t_pitches:
            s_tr += _mk_tone_env(t_9c, float(b1_m.midi_to_hz(p_tr)), 0.12, 0.76, n_harm=12, roll=1.0, amp=0.10 * fs_ref)
        w_tri = np.column_stack([s_tr, s_tr])
        fe_tri = s1b_m.extract_bloch6_temporal_front_end(bank, w_tri, hop_s=0.020)
        fe10_tri = s3b_m.extract_10ms_stereo_front_end(bank, w_tri, b1_m._bloch6_from_z, n_b, hop_s=0.010)
        triad_fps[t_name] = {}
        for da in det_m.ALL_DET_ARMS:
            ev_tri, _, _ = det_m.run_g06s3x_track(w_tri, bank, cal, da, s3_par, par_full, ev6, s3a_det, fe_in=fe_tri, fe10_in=fe10_tri, b3_cfgs=b3_cfgs)
            triad_fps[t_name][da] = [int(e["pitch_midi"]) for e in ev_tri if int(e["pitch_midi"]) not in t_pitches]
        assert len(triad_fps[t_name]["S3X-0"]) == 0, f"ST-9c triad B3 baseline fixture error on {t_name}: {triad_fps[t_name]['S3X-0']}"
    st9c_triad_ok = all(
        len(triad_fps[t_name][da]) == 0 for t_name, _ in triad_specs for da in det_m.CAND_DET_ARMS
    )
    # Standalone bright treble `k = 88` (`E6`, `h2 > h1`) preserved on `S3X-D3`
    s_hi88 = _mk_tone_env(t_9c, float(b1_m.midi_to_hz(88)), 0.16, 0.72, n_harm=5, roll=1.0, h2_boost=2.4, amp=0.11 * fs_ref)
    w_hi88 = np.column_stack([s_hi88, s_hi88])
    fe_hi88 = s1b_m.extract_bloch6_temporal_front_end(bank, w_hi88, hop_s=0.020)
    fe10_hi88 = s3b_m.extract_10ms_stereo_front_end(bank, w_hi88, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_hi88, _, _ = det_m.run_g06s3x_track(w_hi88, bank, cal, "S3X-D3", s3_par, par_full, ev6, s3a_det, fe_in=fe_hi88, fe10_in=fe10_hi88, b3_cfgs=b3_cfgs)
    st9c_k88_ok = any(int(e["pitch_midi"]) == 88 for e in ev_hi88)
    # EOF `< 40 ms` stub guard (`note starts 30 ms before EOF`)
    t_eof = np.arange(int(0.60 * sr), dtype=np.float64) / float(sr)
    s_eof = (
        _mk_tone_env(t_eof, float(b1_m.midi_to_hz(55)), 0.10, 0.45, n_harm=6, roll=1.1, amp=0.10 * fs_ref)
        + _mk_tone_env(t_eof, float(b1_m.midi_to_hz(67)), 0.57, 0.60, n_harm=6, roll=1.1, atk_s=0.005, rel_s=0.005, amp=0.12 * fs_ref)
    )
    w_eof = np.column_stack([s_eof, s_eof])
    fe_eof = s1b_m.extract_bloch6_temporal_front_end(bank, w_eof, hop_s=0.020)
    fe10_eof = s3b_m.extract_10ms_stereo_front_end(bank, w_eof, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    eof_stubs: Dict[str, int] = {}
    for da in det_m.ALL_DET_ARMS:
        ev_eof, _, _ = det_m.run_g06s3x_track(w_eof, bank, cal, da, s3_par, par_full, ev6, s3a_det, fe_in=fe_eof, fe10_in=fe10_eof, b3_cfgs=b3_cfgs)
        eof_stubs[da] = sum(1 for e in ev_eof if (float(e["offset_s"]) - float(e["onset_s"])) < 0.040 - 1e-9)
    st9c_eof_ok = all(eof_stubs[da] == 0 for da in det_m.CAND_DET_ARMS)
    st9c_ok = bool(st9c_triad_ok and st9c_k88_ok and st9c_eof_ok)
    tag_9c = "PASS 9c" if st9c_ok else "FAIL 9c -- E101-G6 ABORT TRIGGER"
    print(f"[{tag_9c}] ST-9c: triad_fps={triad_fps} (ok={st9c_triad_ok}), k88_d3={st9c_k88_ok}, eof_stubs={eof_stubs} (ok={st9c_eof_ok})")

    # ST-9d: `M9_05`-like `K=1` (clean & +`40 ms` FP), `M8_09`-like `K=2`, `tight_pan` `K=2`, `300 ms` `conf=0.20` non-absorption,
    # `45%` FP anti-hijack (`ARI >= 0.90`), `0` `oracle_k` collapses for `forced_k in {1..4}`
    # (1) `M9_05`-like single-pan (`pan = 0.0`) two-hand (`36` st -> `reg = [-0.5, +0.5]`, `4.7x` dur) + `40 ms` tail FP
    m905_ev_clean = (
        [{"pitch_midi": 36 + (i % 3) * 2, "onset_s": 0.10 + 0.70 * i, "offset_s": 0.76 + 0.70 * i} for i in range(4)]
        + [{"pitch_midi": 72 + (i % 3) * 2, "onset_s": 0.25 + 0.45 * i, "offset_s": 0.39 + 0.45 * i} for i in range(5)]
    )
    m905_r13 = np.zeros((9, 13), dtype=np.float64)
    m905_r13[:4, 12] = -0.5; m905_r13[4:, 12] = +0.5
    m905_c3 = np.zeros((9, 4), dtype=np.float64)
    pk_m905_c = _build_synth_clust_pack(m905_ev_clean, m905_r13, m905_c3)
    m905_ev_noisy = m905_ev_clean + [{"pitch_midi": 54, "onset_s": 3.11, "offset_s": 3.15}]
    m905_rn = np.vstack([m905_r13, np.array([[0.0, 0.2, 0.1, 0.1, 1.5, -1.5, 1.2, -1.2, 1.0, -1.0, 1.0, -1.0, 0.0]])])
    m905_cn = np.vstack([m905_c3, np.array([[0.9, 0.9, 0.9, 0.9]])])
    pk_m905_n = _build_synth_clust_pack(m905_ev_noisy, m905_rn, m905_cn)
    for ca in clust_m.CAND_CLUST_ARMS:
        _, dg_mc = clust_m.assign_tracks_s3x_arm(ca, m905_ev_clean, pk_m905_c, s2b_m, clsc)
        _, dg_mn = clust_m.assign_tracks_s3x_arm(ca, m905_ev_noisy, pk_m905_n, s2b_m, clsc)
        assert dg_mc["k_hat"] == 1 and dg_mn["k_hat"] == 1, f"ST-9d M9_05 split on {ca}: clean={dg_mc['k_hat']} noisy={dg_mn['k_hat']}"

    # (2) `M8_09`-like `2`-track simultaneous octave -> `K = 2` on `S3X-C1, C2, C3`
    m809_ev = (
        [{"pitch_midi": 48 + (i % 2) * 2, "onset_s": 0.10 + 0.50 * i, "offset_s": 0.45 + 0.50 * i} for i in range(6)]
        + [{"pitch_midi": 60 + (i % 2) * 2, "onset_s": 0.10 + 0.50 * i, "offset_s": 0.45 + 0.50 * i} for i in range(6)]
    )
    m809_r13 = np.zeros((12, 13), dtype=np.float64)
    m809_r13[:6, 0] = -0.65; m809_r13[6:, 0] = +0.65
    m809_r13[:6, 4:10] = -0.5; m809_r13[6:, 4:10] = +0.5
    m809_c3 = np.zeros((12, 4), dtype=np.float64)
    m809_c3[:6, :] = -0.6; m809_c3[6:, :] = +0.6
    pk_m809 = _build_synth_clust_pack(m809_ev, m809_r13, m809_c3)
    for ca in clust_m.CAND_CLUST_ARMS:
        _, dg_89 = clust_m.assign_tracks_s3x_arm(ca, m809_ev, pk_m809, s2b_m, clsc)
        assert dg_89["k_hat"] == 2, f"ST-9d M8_09 fail on {ca}: k_hat={dg_89['k_hat']}"

    # (3) `tight_pan` (`std_ild ~ 0.01`, `N = 40`, `delta_t = 0.50`) `2`-track timbre split -> `K = 2` on `S3X-C2, C3`
    rng_tp = np.random.default_rng(1029)
    tp_ev = (
        [{"pitch_midi": 50 + (i % 4), "onset_s": 0.10 + 0.35 * i, "offset_s": 0.35 + 0.35 * i} for i in range(20)]
        + [{"pitch_midi": 62 + (i % 4), "onset_s": 0.18 + 0.35 * i, "offset_s": 0.43 + 0.35 * i} for i in range(20)]
    )
    tp_r13 = np.zeros((40, 13), dtype=np.float64)
    tp_r13[:, 0] = rng_tp.normal(0.0, 0.01, size=40)
    tp_r13[:20, 4:12] = -0.25 + rng_tp.normal(0.0, 0.04, size=(20, 8))
    tp_r13[20:, 4:12] = +0.25 + rng_tp.normal(0.0, 0.04, size=(20, 8))
    tp_c3 = np.zeros((40, 4), dtype=np.float64)
    tp_c3[:20, :] = -0.25 + rng_tp.normal(0.0, 0.04, size=(20, 4))
    tp_c3[20:, :] = +0.25 + rng_tp.normal(0.0, 0.04, size=(20, 4))
    pk_tp = _build_synth_clust_pack(tp_ev, tp_r13, tp_c3)
    for ca in ("S3X-C2", "S3X-C3"):
        _, dg_tp = clust_m.assign_tracks_s3x_arm(ca, tp_ev, pk_tp, s2b_m, clsc)
        assert dg_tp["k_hat"] == 2, f"ST-9d tight_pan timbre split collapsed on {ca}: k_hat={dg_tp['k_hat']}"

    # (4) `300 ms` `conf_s = 0.20` distinct-pan singleton -> NOT falsely absorbed by Step 5b (`K = 2`)
    ls_ev = [{"pitch_midi": 48 + i, "onset_s": 0.10 + 0.40 * i, "offset_s": 0.42 + 0.40 * i} for i in range(8)] + [
        {"pitch_midi": 72, "onset_s": 3.50, "offset_s": 3.80}
    ]
    ls_r13 = np.zeros((9, 13), dtype=np.float64)
    ls_r13[:8, 0] = -0.85; ls_r13[8, 0] = +0.85
    ls_r13[:8, 4:10] = -0.6; ls_r13[8, 4:10] = +0.6
    ls_c3 = np.zeros((9, 4), dtype=np.float64); ls_c3[8, :] = +0.8
    ls_conf = np.array([1.0] * 8 + [0.20], dtype=np.float64)
    pk_ls = _build_synth_clust_pack(ls_ev, ls_r13, ls_c3, conf=ls_conf)
    for ca in clust_m.CAND_CLUST_ARMS:
        _, dg_ls = clust_m.assign_tracks_s3x_arm(ca, ls_ev, pk_ls, s2b_m, clsc)
        assert dg_ls["k_hat"] == 2, f"ST-9d 300ms conf=0.20 singleton falsely absorbed on {ca}: k_hat={dg_ls['k_hat']}"

    # (5) `2`-track wide-pan mix with `45%` `80..110 ms` FPs -> `ARI >= 0.90` on `S3X-C2, C3` + `0` `oracle_k` collapses (`forced_k in 1..4`)
    rng_hj = np.random.default_rng(1030)
    hj_ev_tp = (
        [{"pitch_midi": 45 + (i % 5), "onset_s": 0.10 + 0.45 * i, "offset_s": 0.50 + 0.45 * i} for i in range(11)]
        + [{"pitch_midi": 64 + (i % 5), "onset_s": 0.22 + 0.45 * i, "offset_s": 0.62 + 0.45 * i} for i in range(11)]
    )
    hj_ev_fp = [
        {"pitch_midi": 76 + (i % 6), "onset_s": 0.15 + 0.28 * i, "offset_s": 0.24 + 0.28 * i} for i in range(18)
    ]
    hj_ev = hj_ev_tp + hj_ev_fp
    hj_r13 = np.zeros((40, 13), dtype=np.float64)
    hj_r13[:11, 0] = -0.80 + rng_hj.normal(0.0, 0.05, size=11)
    hj_r13[11:22, 0] = +0.80 + rng_hj.normal(0.0, 0.05, size=11)
    hj_r13[22:, 0] = np.where(np.arange(18) % 2 == 0, -0.75, +0.75) + rng_hj.normal(0.0, 0.10, size=18)
    hj_r13[22:, 4:12] = rng_hj.normal(0.0, 0.80, size=(18, 8))
    hj_c3 = np.zeros((40, 4), dtype=np.float64)
    hj_c3[:11, :] = -0.4; hj_c3[11:22, :] = +0.4; hj_c3[22:, :] = rng_hj.normal(0.0, 0.5, size=(18, 4))
    pk_hj = _build_synth_clust_pack(hj_ev, hj_r13, hj_c3)
    tp_gt_lbl = [0] * 11 + [1] * 11
    hj_aris: Dict[str, float] = {}
    for ca in ("S3X-C2", "S3X-C3"):
        o_hj, _ = clust_m.assign_tracks_s3x_arm(ca, hj_ev, pk_hj, s2b_m, clsc)
        by_key = {(int(e["pitch_midi"]), round(float(e["onset_s"]), 4)): str(e["track_id"]) for e in o_hj}
        tp_pred_lbl = [by_key[(int(e["pitch_midi"]), round(float(e["onset_s"]), 4))] for e in hj_ev_tp]
        ari_hj = ev3a._ari_partitions(tp_gt_lbl, tp_pred_lbl)
        hj_aris[ca] = round(float(ari_hj), 4)
        assert ari_hj >= 0.90, f"ST-9d anti-hijack ARI < 0.90 on {ca}: {ari_hj:.4f}"
    for ca in clust_m.ALL_CLUST_ARMS:
        for fk_t in (1, 2, 3, 4):
            _, dg_fk = clust_m.assign_tracks_s3x_arm(ca, hj_ev, pk_hj, s2b_m, clsc, forced_k=fk_t)
            assert dg_fk["k_hat"] == fk_t, f"ST-9d oracle_k collapse on {ca} forced_k={fk_t}: got {dg_fk['k_hat']}"
    st9d_ok = True
    print(f"[PASS 9d] ST-9d (6/6): M9_05=(1,1) M8_09=2 tight_pan=2 long_sing=2 anti_hijack_ari={hj_aris} oracle_k_collapses=0")

    # ---- ST-10 (`E102-A5`, Zero Audio!): Exact reproduction of Autopsy A & Autopsy B certified counts ----
    s0_mod = load_mod("run_g06_s0_st10", tr_p["run_g06_s0_funnel"], exp_s["run_g06_s0_funnel"])
    ev1_m = load_mod("eval_g06_s1_st10", tr_p["eval_g06_s1"], exp_s["eval_g06_s1"])
    mods_st10 = {
        "helpers": load_mod("g01_ad_st10", tr_p["g01_adapter"], exp_s["g01_adapter"]),
        "ev_g05": load_mod("ev_g05_st10", tr_p["eval_g05_dev"], exp_s["eval_g05_dev"]),
        "ev_g04": load_mod("ev_g04_st10", tr_p["eval_g04_dev"], exp_s["eval_g04_dev"]),
    }
    audit_st10 = json.loads(tr_p["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map_st10 = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_st10["tracks"]}
    _, meta_s1_st10, _ = ev1_m._build_catalog_s1(br, br.parent.parent, ev6, s0_mod, mods_st10, cls_map_st10)
    meta_by_pk_st10 = {
        ev3a._public_item_key(str(mm["suite"]), str(mm["eid"]), s0_mod): mm
        for mm in meta_s1_st10.values()
    }
    tb_pks_st10 = sorted(pk for pk, mm in meta_by_pk_st10.items() if str(mm["suite"]).endswith("_TB"))
    assert len(tb_pks_st10) == 60
    s3a_preds = json.loads(tr_p["g06_s3a_predictions"].read_text(encoding="utf-8"))
    s2_preds = json.loads(tr_p["g06_s2_predictions"].read_text(encoding="utf-8"))
    base_ev_st10 = {pk: s3a_preds["track_det_events"][pk]["S3a-0"] for pk in tb_pks_st10}
    r2_ev_st10 = {pk: s3a_preds["track_det_events"][pk]["S3a-R2"] for pk in tb_pks_st10}
    s30_recs_st10: Dict[str, List[Dict[str, Any]]] = {}
    for pk in tb_pks_st10:
        mm = meta_by_pk_st10[pk]
        gt = [n for n in mm["notes"] if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
        s30_m_out = s30_m._attribute_mix(
            str(mm["suite"]), float(mm["dur_s"]), gt, list(mm["clusters"]),
            base_ev_st10[pk], list(s2_preds["track_b_frames"][pk]["S2-OL0"]),
            list(s2_preds["track_b_frames"][pk]["S2-RC2"]),
        )
        s30_recs_st10[pk] = s30_m_out["recs_1to1"]
    aut_a = compute_autopsy_a_metrics(tb_pks_st10, meta_by_pk_st10, base_ev_st10, r2_ev_st10, s30_recs_st10, s30_m)
    exp_aut_a = {
        "new_total": 5352, "new_tp50": 813, "new_fp50": 4539,
        "new_harm_fp50": 2935, "far_cl_fp50": 1051, "same_pitch_retrig_fp50": 597,
        "displaced_base_ev": 931, "displaced_base_tp": 138, "displaced_base_fp": 793,
        "lost_base_tp50": 143, "rep_tp50_recovered": 326, "adm_tp50_recovered": 411,
    }
    assert aut_a == exp_aut_a, f"ST-10 Autopsy A mismatch: got={aut_a} exp={exp_aut_a}"
    c4_ev_st10 = {pk: s3a_preds["track_clust_4c_b3_events"][pk]["S3-C4"] for pk in tb_pks_st10}
    hj_c4 = compute_hijack_metrics(tb_pks_st10, meta_by_pk_st10, c4_ev_st10, s30_m)
    assert hj_c4["kge2_mixes"] == 46 and hj_c4["mixes_ge90pct_tp_in_1_cluster"] == 20 and abs(hj_c4["fp_dom_cluster_rate"] - 0.4706) <= 0.001, f"ST-10 Autopsy B mismatch: {hj_c4}"
    assert int(_AUDIT_STATE["blocked"]) == 0, f"ST-10 unexpected blocked events: {_AUDIT_STATE['blocked_events']}"
    print(f"[PASS 10] ST-10 (E102-A5, 0 audio): Autopsy A exact ({aut_a['new_total']}/{aut_a['new_tp50']}/{aut_a['new_fp50']}/{aut_a['new_harm_fp50']}/{aut_a['far_cl_fp50']}/{aut_a['same_pitch_retrig_fp50']}/{aut_a['displaced_base_ev']}; rep={aut_a['rep_tp50_recovered']}/adm={aut_a['adm_tp50_recovered']}) & Autopsy B C4 exact ({hj_c4})")
    det_st9_ok = bool(st9a_ok and st9b_ok and st9c_ok)
    if det_st9_ok and st9d_ok:
        print(f"[SELFTEST COMPLETE] 10/10 PASS in {time.perf_counter() - t0:.2f} s (0 real audio, 0 writes, 0 __pycache__)")
        return 0
    print(
        f"[SELFTEST COMPLETE -- E101-G6 ABORT TRIGGERED] det_st9_ok={det_st9_ok} "
        f"(9a={st9a_ok}, 9b={st9b_ok}, 9c={st9c_ok}), clust_st9d_ok={st9d_ok}; "
        f"ST-1..ST-8 & ST-10 PASS in {time.perf_counter() - t0:.2f} s (0 real audio, 0 writes, 0 __pycache__)"
    )
    return 2


# =============================================================================
# 5. Main `G06-S3X` Single-Shot `dev` Execution (`--workers 14`, `0` Retries)
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="G06-S3X Terminal Single-Shot Coupled Precision Detection & Clustering (dev ONLY)")
    ap.add_argument("--selftest", action="store_true", help="Run ST-1..ST-10 synthetic & zero-audio verification (0 writes)")
    ap.add_argument("--workers", type=int, default=14, help="CPU spawn worker count")
    ap.add_argument("--out-dir", type=str, default="", help="Dedicated output subdir inside studies/G06_S3X_coupled_precision_clust/")
    args = ap.parse_args()

    self_p = Path(__file__).resolve()
    br = self_p.parents[2]
    root = br.parent.parent
    if args.selftest:
        return run_selftest(br, self_p)

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t_all = time.perf_counter()
    install_audit_guard("G06-S3X-MAIN", allow_public_receipts=True, branch_prefix=str(br))

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    ev3a = load_mod("eval_g06_s3a_m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", EXTRA_EXPECTED_SHAS["eval_g06_s3a"])
    s30_m = load_mod("eval_g06_s3_0_m", br / "studies/G06_S3_attribution_clustering/eval_g06_s3_0.py", EXTRA_EXPECTED_SHAS["eval_g06_s3_0"])
    s3a_det = load_mod("g06_s3a_det_m", br / "studies/G06_S3_attribution_clustering/g06_s3a_det_arms.py", EXTRA_EXPECTED_SHAS["g06_s3a_det_arms"])
    det_m = load_mod("g06_s3x_det_m", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_det.py", DET_S3X_SHA)
    clust_m = load_mod("g06_s3x_clust_m", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py", CLUST_S3X_SHA)

    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    out_res = _validate_out_dir(
        br,
        Path(args.out_dir) if args.out_dir else (br / "studies/G06_S3X_coupled_precision_clust/run_s3x"),
    )
    prog_p = out_res / "progress.json"
    board_p = root / "coordination" / "board.json"
    bmod: Any = None
    board_orig: Optional[bytes] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    board_stack = contextlib.ExitStack()
    procs: List[Any] = []

    try:
        # 1. Pre-check `C:` free, seals, `6`-tree `__pycache__`, and workspace `board.json` `cpu` slot BEFORE `out_res.mkdir`
        c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_pre >= 10.0, f"C: free pre {c_free_pre} GB < 10.0 GB"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        _assert_no_pycache_6trees(br)

        bmod = load_mod("coord_board_m", root / "coordination" / "board.py")
        board_orig = board_p.read_bytes()
        with bmod.lock("board", 8):
            cur_bd = json.loads(board_p.read_text(encoding="utf-8"))
            if "cpu" in cur_bd.get("active", {}):
                raise RuntimeError(f"coordination/board.json cpu slot already active: {cur_bd['active']['cpu']}")
        board_own_entry = {
            "owner": "gemini",
            "job": "G06-S3X dev evaluation",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
        }
        with bmod.transaction() as bd:
            bd.setdefault("active", {})["cpu"] = dict(board_own_entry)
        out_res.mkdir(parents=True, exist_ok=True)

        # 2. Build calibrations, load catalog & dynamic manifest pins, verify PRE SHAs
        ev1_m = load_mod("eval_g06_s1_m", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
        s0_mod = load_mod("run_g06_s0_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        obs_g5s3 = load_mod("g05_s3_m", tracked["G05_S3"], exp_shas["G05_S3"])
        cal_pack, s3_par, par_full, _ = ev3a._build_cal_pack(br, obs_g5s3, ev6)
        causality_cc = det_m.verify_det_causality_crosscheck(par_full, s3a_det)
        assert causality_cc["exact"] is True, f"Causality crosscheck failed: {causality_cc}"

        mods: Dict[str, Any] = {
            "helpers": load_mod("g01_ad_m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "ev_g02": load_mod("ev_g02_m", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_m", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g03": load_mod("ev_g03_m", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g04": load_mod("ev_g04_m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g05": load_mod("ev_g05_m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_s2": load_mod("ev_s2_m", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
            "g03_s2": par_full["g03_s2"],
            "b1_m": par_full["b1"],
            "s3b_m": par_full["s3b"],
        }
        audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
        jobs_s1, meta_s1, mpaths_s1 = ev1_m._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
            include_shield=True, include_sweep=True,
        )
        keep_ta_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G06_TB", "G06_TA", "G06_SW"}
        items_g6 = [it for it in all_items_g6 if str(it["suite"]) in keep_ta_suites]
        assert len(jobs_s1) == 227 and len(items_g6) == 209, f"Expected 227/209 items, got {len(jobs_s1)}/{len(items_g6)}"

        seen_res = {p.resolve() for p in tracked.values()}
        dyn_man_keys: Set[str] = set()
        for src_mp in (mpaths_s1, mpaths_g6):
            for mk, mp_path in src_mp.items():
                rp = Path(mp_path).resolve()
                if mk not in tracked and rp not in seen_res:
                    tracked[mk] = Path(mp_path)
                    dyn_man_keys.add(mk)
                    seen_res.add(rp)
        sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
        for k_e, e_v in exp_shas.items():
            assert sha_pre[k_e] == e_v, f"PRE SHA mismatch on {k_e}: got={sha_pre[k_e]} exp={e_v}"
        sha_breakdown = _partition_sha_breakdown(list(tracked.keys()), dyn_man_keys)

        # 3. Map public keys & pre-load `S3-0` per-note `recs_1to1` strictly in `main()` from frozen JSONs (zero audio!)
        mid_to_pub: Dict[str, str] = {}
        pub_to_mid: Dict[str, str] = {}
        meta_by_pk: Dict[str, Mapping[str, Any]] = {}
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = ev3a._public_item_key(str(mm["suite"]), str(mm["eid"]), s0_mod)
            assert pk not in pub_to_mid, f"pub_key collision: {pk}"
            mid_to_pub[mid] = pk
            pub_to_mid[pk] = mid
            meta_by_pk[pk] = mm
        raw_to_pub: Dict[str, str] = {}
        pub_to_g6_it: Dict[str, Mapping[str, Any]] = {}
        for it in items_g6:
            rk = str(it["key"])
            pk = ev3a._public_item_key(str(it["suite"]), str(it["eid"]), s0_mod)
            assert pk in pub_to_mid
            raw_to_pub[rk] = pk
            pub_to_g6_it[pk] = it
        assert len(raw_to_pub) == 209 and len(mid_to_pub) == 227

        s2_preds = json.loads(tracked["g06_s2_predictions"].read_text(encoding="utf-8"))
        s3a_preds_base = json.loads(tracked["g06_s3a_predictions"].read_text(encoding="utf-8"))
        tb_pub_keys = sorted(pk for pk, mm in meta_by_pk.items() if str(mm["suite"]).endswith("_TB"))
        assert len(tb_pub_keys) == 60
        s30_recs_by_pk: Dict[str, List[Dict[str, Any]]] = {}
        for pk in tb_pub_keys:
            mm = meta_by_pk[pk]
            gt = [n for n in mm["notes"] if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_88]
            s30_out = s30_m._attribute_mix(
                str(mm["suite"]), float(mm["dur_s"]), gt, list(mm["clusters"]),
                s3a_preds_base["track_det_events"][pk]["S3a-0"],
                list(s2_preds["track_b_frames"][pk]["S2-OL0"]),
                list(s2_preds["track_b_frames"][pk]["S2-RC2"]),
            )
            s30_recs_by_pk[pk] = s30_out["recs_1to1"]
        del s2_preds, s3a_preds_base

        # 4. In-memory digital-silence probes
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(par_full["g04_s3"], s3_par)
        f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
        bank441_m = par_full["s3a"].MultiResParsevalBankS3(sr=44100)
        dig_det_ev = _eval_digital_silence_all_s3x(
            bank441_m, cal_pack["cal441_g4"], s3_par, par_full, ev6, s3a_det, det_m,
            (s3b_c, g4_c, s2_c, s3_c, f3_c),
        )

        # 5. Build allowlisted sanitized jobs (`0` raw `eid`/descriptor/`notes`) & launch persistent `spawn` pool
        tb_items = [it for it in items_g6 if str(it["suite"]).endswith("_TB")]
        ta_clust_items = [
            it for it in items_g6
            if str(it["suite"]) == "G06_TA" and ev3a._prefix2(str(it["eid"])) in CLUST_TA_CTRL_PREFS
        ]
        assert len(tb_items) == 60 and len(ta_clust_items) == 11

        clust_ta_mids: Set[str] = {
            str(j["mix_id"]) for j in jobs_s1
            if str(meta_s1[str(j["mix_id"])]["suite"]) == "G06_TA"
            and ev3a._prefix2(str(meta_s1[str(j["mix_id"])]["eid"])) in CLUST_TA_CTRL_PREFS
        }
        assert len(clust_ta_mids) == 11
        clust_4c_mids: Set[str] = (
            {m for m, d in meta_s1.items() if str(d["suite"]).endswith("_TB")}
            | clust_ta_mids
            | {R0_SCALE_05X_KEY, R0_SCALE_20X_KEY}
            | set(SWAP_AUDIT_KEYS)
        )
        job_by_pub: Dict[str, Mapping[str, Any]] = {mid_to_pub[str(j["mix_id"])]: j for j in jobs_s1}

        jobs_a: List[Dict[str, Any]] = []
        for j in jobs_s1:
            if str(j["suite"]) == "G01_SC":
                continue
            mid = str(j["mix_id"])
            pk = mid_to_pub[mid]
            run_4c = bool(mid in clust_4c_mids)
            do_swap = bool(mid in SWAP_AUDIT_KEYS)
            jb_a = {
                "phase": "A",
                "pub_key": pk,
                "audio_abs": str(j["audio_abs"]),
                "sr": int(j["sr"]),
                "scale": float(j["scale"]),
                "need_cluster": bool(not str(j["suite"]).endswith("_SW")),
                "run_clust_4c": run_4c,
                "do_swap_audit": do_swap,
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]) * (2.5 if do_swap else (1.4 if run_4c else 1.0)),
            }
            _assert_job_allowlisted(jb_a)
            jobs_a.append(jb_a)
        assert len(jobs_a) == 209
        jobs_a.sort(key=lambda j: (-float(j["est_cost"]), int(j["opaque_idx"])))

        nw = max(1, min(int(args.workers), len(jobs_a)))
        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1_m._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs:
            p.start()

        # Phase A: `209` temporal `dev` items (`S3X-Det` + `S3X-Clust 4c_b3`)
        t_pa = time.perf_counter()
        for jb in jobs_a:
            wq.put(jb)
        inits_a: List[float] = []
        raw_a = ev3a._collect_phase(procs, oq, "ITEM_A", len(jobs_a), 3600.0, prog_p, t_all, "phase_a_det_4c", ev1_m, inits_out=inits_a)
        wall_a = round(time.perf_counter() - t_pa, 2)

        # Phase B: `71` items (`60` TB + `11` TA controls) diagnostic `4a_gt` (`eval_spans` + `oracle_k`)
        t_pb = time.perf_counter()
        jobs_b: List[Dict[str, Any]] = []
        for it in tb_items + ta_clust_items:
            rk = str(it["key"])
            suite = str(it["suite"])
            eid = str(it["eid"])
            pk = raw_to_pub[rk]
            j_s1 = job_by_pub[pk]
            gt_raw = meta_g6[rk]["gt"]
            gt_snd = ev3a._gt_snd_for_tb(suite, eid, gt_raw, cls_map, ev6) if suite.endswith("_TB") else [
                dict(n) for n in ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False) if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88
            ]
            spans = ev3a._strip_unlabeled(gt_snd)
            k_ora = max(1, len({str(n["track_id"]) for n in gt_snd}))
            jb_b = {
                "phase": "B",
                "pub_key": pk,
                "audio_abs": str(j_s1["audio_abs"]),
                "sr": int(j_s1["sr"]),
                "scale": float(j_s1["scale"]),
                "eval_spans": spans,
                "oracle_k": k_ora,
                "run_forced_k": bool(suite.endswith("_TB")),
                "opaque_idx": int(j_s1["opaque_idx"]),
                "est_cost": float(j_s1["est_cost"]),
            }
            _assert_job_allowlisted(jb_b)
            jobs_b.append(jb_b)
        jobs_b.sort(key=lambda j: (-float(j["est_cost"]), int(j["opaque_idx"])))
        for jb in jobs_b:
            wq.put(jb)
        raw_b = ev3a._collect_phase(procs, oq, "ITEM_B", len(jobs_b), 1200.0, prog_p, t_all, "phase_b_4a_gt", ev1_m)
        wall_b = round(time.perf_counter() - t_pb, 2)

        # 6. Score Track `S3X-Det` (`S3X-0, S3X-D1..D3`) to deterministically select coupled readout arm BEFORE Phase C
        arms_det = list(det_m.ALL_DET_ARMS)
        arms_clust = list(clust_m.ALL_CLUST_ARMS)
        track_det_tb: Dict[str, Any] = {}
        track_det_ctrl: Dict[str, Any] = {}
        det_raw_maps: Dict[str, Dict[str, Dict[str, float]]] = {}
        for a in arms_det:
            tb_o, ct_o, rm_o = ev3a._score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_det_ev[a], ev6, mods)
            ev_map_a = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["events"][a] for it in tb_items}
            reg3_a = _score_det_reg3_by_arm(tb_items, meta_g6, raw_to_pub, cls_map, ev_map_a, ev6, ev3a, mods)
            tb_o["by_register"].update(reg3_a)
            track_det_tb[a] = tb_o
            track_det_ctrl[a] = ct_o
            det_raw_maps[a] = rm_o

        g06_pks = sorted(raw_to_pub[str(it["key"])] for it in tb_items if str(it["suite"]) == "G06_TB")
        all_pks = sorted(raw_to_pub[str(it["key"])] for it in tb_items)
        assert set(tb_pub_keys) == set(all_pks), "TB public key set mismatch between meta_s1 and items_g6"
        det_p1_all: Dict[str, Optional[float]] = {}
        det_p1_g18: Dict[str, Optional[float]] = {}
        det_pair_raw: Dict[str, Dict[str, Any]] = {}
        base_tp50_all = int(track_det_tb["S3X-0"]["all_60"]["total_tp50"])
        base_fp50_all = int(track_det_tb["S3X-0"]["all_60"]["total_pred"]) - base_tp50_all
        base_tp50_g18 = int(track_det_tb["S3X-0"]["g06_18"]["total_tp50"])
        base_fp50_g18 = int(track_det_tb["S3X-0"]["g06_18"]["total_pred"]) - base_tp50_g18

        for a in det_m.CAND_DET_ARMS:
            d_all = np.array([det_raw_maps[a]["m50_snd"][pk] - det_raw_maps["S3X-0"]["m50_snd"][pk] for pk in all_pks], dtype=np.float64)
            d_g18 = np.array([det_raw_maps[a]["m50_snd"][pk] - det_raw_maps["S3X-0"]["m50_snd"][pk] for pk in g06_pks], dtype=np.float64)
            s_all = ev3a._paired_summary(d_all)
            s_g18 = ev3a._paired_summary(d_g18)
            det_p1_all[a] = s_all["_p1_t_raw"]
            det_p1_g18[a] = s_g18["_p1_t_raw"]
            det_pair_raw[a] = {"all_60": s_all, "g06_18": s_g18}

        holm_det_all = ev3a._holm_adjust_raw(det_p1_all)
        holm_det_g18 = ev3a._holm_adjust_raw(det_p1_g18)
        track_det_paired: Dict[str, Any] = {}
        for a in det_m.CAND_DET_ARMS:
            tp_all = int(track_det_tb[a]["all_60"]["total_tp50"])
            fp_all = int(track_det_tb[a]["all_60"]["total_pred"]) - tp_all
            tp_g18 = int(track_det_tb[a]["g06_18"]["total_tp50"])
            fp_g18 = int(track_det_tb[a]["g06_18"]["total_pred"]) - tp_g18
            sa, sg = det_pair_raw[a]["all_60"], det_pair_raw[a]["g06_18"]
            track_det_paired[a] = {
                "all_60": {
                    "mean_diff_m50_snd": float(sa["mean_6dp"]),
                    "p1_t": round(float(sa["_p1_t_raw"]), 6) if sa["_p1_t_raw"] is not None else None,
                    "p1_holm_m3": round(float(holm_det_all[a]), 6) if holm_det_all[a] is not None else None,
                    "wtl": sa["wtl"],
                    "total_tp50_delta": int(tp_all - base_tp50_all),
                    "total_fp50_delta": int(fp_all - base_fp50_all),
                },
                "g06_18": {
                    "mean_diff_m50_snd": float(sg["mean_6dp"]),
                    "p1_t": round(float(sg["_p1_t_raw"]), 6) if sg["_p1_t_raw"] is not None else None,
                    "p1_holm_m3": round(float(holm_det_g18[a]), 6) if holm_det_g18[a] is not None else None,
                    "wtl": sg["wtl"],
                    "total_tp50_delta": int(tp_g18 - base_tp50_g18),
                    "total_fp50_delta": int(fp_g18 - base_fp50_g18),
                },
            }

        # Evaluate `16`-clause `promotion_gate_det` (`§4.1`)
        base_hi84 = float(track_det_tb["S3X-0"]["by_register"]["high_84_108"]["m50_snd"])
        promo_det: Dict[str, Any] = {}
        for a in det_m.CAND_DET_ARMS:
            ct = track_det_ctrl[a]
            pa = track_det_paired[a]["all_60"]
            pg = track_det_paired[a]["g06_18"]
            hi84 = float(track_det_tb[a]["by_register"]["high_84_108"]["m50_snd"])
            cl = {
                "c01_all60_lift_ge_0025": bool(pa["mean_diff_m50_snd"] >= 0.0250 - 1e-12),
                "c02_holm_lt_005": bool(holm_det_all[a] is not None and float(holm_det_all[a]) < 0.05),
                "c03_g0618_lift_ge_0020": bool(pg["mean_diff_m50_snd"] >= 0.0200 - 1e-12),
                "c04_tp_pos_and_hi84_nonreg": bool(pa["total_tp50_delta"] > 0 and hi84 >= base_hi84 - 0.0200 - 1e-12),
                "c05_digital_silence": bool(ct["digital_silence_ev"] == 0),
                "c06_rest_dedicated": bool(ct["rest_dedicated_fp"] == 0),
                "c07_rest_mixed_dedup": bool(ct["rest_mixed_dedup_fp"] == 0),
                "c08_sweep_rest_le_2": bool(ct["sweep_rest_fp"] <= 2),
                "c09_m7_06_tp_eq_6": bool(ct["m7_06_tp"] == 6),
                "c10_oct_ctrl_3_eq_0": bool(ct["oct_ctrl_3_fp_ev"] == 0),
                "c11_r0_06_clack_le_1": bool(ct["r0_06_max_clack_ev"] <= 1),
                "c12_r0_06_trem_le_5": bool(ct["r0_06_max_trem_ev"] <= 5),
                "c13_bloom_le_6": bool(ct["bloom_max"] <= 6 and ct["bloom_m9_10"] <= 6),
                "c14_r0_and_lr_inv": bool(ct["r0_scale_max_diff"] == 0.0 and ct["lr_swap_max_diff"] == 0.0),
                "c15_struct_clean": bool(ct["nonpos_dur"] == 0 and ct["same_pitch_overlaps"] == 0 and ct["short_lt_40ms"] == 0),
                "c16_causality_exact": bool(causality_cc["exact"]),
            }
            safety_ok = all(cl[k] for k in cl if not k.startswith(("c01", "c02", "c03", "c04")))
            promo_det[a] = {"all_pass": bool(all(cl.values())), "safety_pass": bool(safety_ok), "clauses": cl}

        # Deterministic selection of `selected_det_arm` (`§1 L18`, `D3 > D2 > D1`) for Phase C Coupled Readout
        selected_det_arm = max(
            det_m.CAND_DET_ARMS,
            key=lambda a: (
                int(bool(promo_det[a]["all_pass"])),
                int(bool(promo_det[a]["safety_pass"])),
                float(track_det_tb[a]["all_60"]["m50_snd_6dp"]),
                ARM_PRIORITY_DET[a],
            ),
        )

        # Phase C: `60` TB mixes coupled readout (`selected_det_arm -> S3X-C0..C3`, non-promotable diagnostic)
        t_pc = time.perf_counter()
        jobs_c: List[Dict[str, Any]] = []
        for it in tb_items:
            rk = str(it["key"])
            pk = raw_to_pub[rk]
            j_s1 = job_by_pub[pk]
            spans_c = ev3a._strip_unlabeled(raw_a[pk]["events"][selected_det_arm])
            jb_c = {
                "phase": "C",
                "pub_key": pk,
                "audio_abs": str(j_s1["audio_abs"]),
                "sr": int(j_s1["sr"]),
                "scale": float(j_s1["scale"]),
                "eval_spans": spans_c,
                "opaque_idx": int(j_s1["opaque_idx"]),
                "est_cost": float(j_s1["est_cost"]),
            }
            _assert_job_allowlisted(jb_c)
            jobs_c.append(jb_c)
        jobs_c.sort(key=lambda j: (-float(j["est_cost"]), int(j["opaque_idx"])))
        for jb in jobs_c:
            wq.put(jb)
        raw_c = ev3a._collect_phase(procs, oq, "ITEM_C", len(jobs_c), 1200.0, prog_p, t_all, "phase_c_coupled", ev1_m)
        wall_c = round(time.perf_counter() - t_pc, 2)

        # Sentinel shutdown strictly AFTER Phase C `_collect_phase`!
        for _ in range(nw):
            wq.put(None)
        _, w_blocked = ev3a._finish_workers(procs, oq, 120.0)
        procs = []

        # 7. Compute Autopsy A metrics & `E102-A1/A2/A4` `track_det_diag`
        base_ev_tb = {pk: raw_a[pk]["events"]["S3X-0"] for pk in tb_pub_keys}
        track_det_autopsy: Dict[str, Any] = {}
        track_det_diag: Dict[str, Any] = {}
        for a in arms_det:
            cand_ev_tb = {pk: raw_a[pk]["events"][a] for pk in tb_pub_keys}
            track_det_autopsy[a] = compute_autopsy_a_metrics(
                tb_pub_keys, meta_by_pk, base_ev_tb, cand_ev_tb, s30_recs_by_pk, s30_m,
            )
            track_det_diag[a] = classify_gate_rejects_e102_a4(
                a, tb_pub_keys, meta_by_pk, raw_a, base_ev_tb, s30_m, det_m,
            )

        # 8. Score Track `S3X-Clust` (`4c_b3`, `4a_gt`, TA controls, invariance, hijack, `7`-clause gate)
        track_clust_4c: Dict[str, Any] = {}
        track_clust_4a: Dict[str, Any] = {}
        track_clust_ta: Dict[str, Any] = {}
        track_clust_inv: Dict[str, Any] = {}
        am_4c_by_arm: Dict[str, Dict[str, float]] = {}
        tm_4c_by_arm: Dict[str, Dict[str, float]] = {}

        pk_r05 = raw_to_pub[R0_SCALE_05X_KEY]
        pk_r20 = raw_to_pub[R0_SCALE_20X_KEY]
        for ca in arms_clust:
            ev_4c_map = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["clust_4c_ev"][ca] for it in tb_items}
            dg_4c_map = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["clust_4c_dg"][ca] for it in tb_items}
            out_4c, am_4c, tm_4c = ev3a._score_clust_regime(
                ca, tb_items, meta_g6, raw_to_pub, cls_map, ev_4c_map, dg_4c_map, ev6, mods["ev_s2"], include_per_mix=True,
            )
            out_4c["hijack_metrics"] = compute_hijack_metrics(tb_pub_keys, meta_by_pk, ev_4c_map, s30_m)
            track_clust_4c[ca] = out_4c
            am_4c_by_arm[ca] = am_4c
            tm_4c_by_arm[ca] = tm_4c

            ev_4a_map = {raw_to_pub[str(it["key"])]: raw_b[raw_to_pub[str(it["key"])]]["clust_4a_ev"][ca] for it in tb_items}
            dg_4a_map = {raw_to_pub[str(it["key"])]: raw_b[raw_to_pub[str(it["key"])]]["clust_4a_dg"][ca] for it in tb_items}
            fk_4a_map = {raw_to_pub[str(it["key"])]: raw_b[raw_to_pub[str(it["key"])]]["clust_4a_fk_dg"][ca] for it in tb_items}
            out_4a, _, _ = ev3a._score_clust_regime(
                ca, tb_items, meta_g6, raw_to_pub, cls_map, ev_4a_map, dg_4a_map, ev6, mods["ev_s2"],
                include_per_mix=False, fk_dg_by_pk=fk_4a_map,
            )
            track_clust_4a[ca] = out_4a

            ta_c: Dict[str, Any] = {}
            for it_t in ta_clust_items:
                rk_t = str(it_t["key"])
                pk_t = raw_to_pub[rk_t]
                pref_t = ev3a._prefix2(str(it_t["eid"]))
                gt_ta = ev3a._gt_snd_for_tb("G06_TA", str(it_t["eid"]), meta_g6[rk_t]["gt"], cls_map, ev6)
                r4c_t = ev3a._score_clust_mix(gt_ta, raw_a[pk_t]["clust_4c_ev"][ca], raw_a[pk_t]["clust_4c_dg"][ca], ev6, mods["ev_s2"], "G06_TA")
                r4a_t = ev3a._score_clust_mix(gt_ta, raw_b[pk_t]["clust_4a_ev"][ca], raw_b[pk_t]["clust_4a_dg"][ca], ev6, mods["ev_s2"], "G06_TA")
                ta_c[pref_t] = {
                    "k_hat_4c": int(r4c_t["k_hat"]),
                    "k_hat_4a": int(r4a_t["k_hat"]),
                    "k_gt": int(r4a_t["k_gt"]),
                }
            track_clust_ta[ca] = ta_c

            dr_vals = [float(rec["clust_4c_drift"][ca]) for rec in raw_a.values() if ca in rec.get("clust_4c_drift", {})]
            assert len(dr_vals) == len(clust_4c_mids), f"clust_4c_drift count mismatch on {ca}: {len(dr_vals)} != {len(clust_4c_mids)}"
            max_dr = max(dr_vals)
            r0_ari = ev3a._clust_partition_ari(raw_a[pk_r05]["clust_4c_ev"][ca], raw_a[pk_r20]["clust_4c_ev"][ca])
            lr_aris = [float(raw_a[raw_to_pub[rk_s]]["swap_ari_clust"][ca]) for rk_s in SWAP_AUDIT_KEYS]
            track_clust_inv[ca] = {
                "max_event_metric_delta": float(max_dr),
                "r0_ari": float(r0_ari),
                "lr_ari": float(min(lr_aris)) if lr_aris else 1.0,
            }

        cl_p1_all: Dict[str, Optional[float]] = {}
        cl_p1_g18: Dict[str, Optional[float]] = {}
        cl_pair_raw: Dict[str, Dict[str, Any]] = {}
        for ca in clust_m.CAND_CLUST_ARMS:
            da_all = np.array([am_4c_by_arm[ca][pk] - am_4c_by_arm["S3X-C0"][pk] for pk in all_pks], dtype=np.float64)
            da_g18 = np.array([am_4c_by_arm[ca][pk] - am_4c_by_arm["S3X-C0"][pk] for pk in g06_pks], dtype=np.float64)
            dt_all = np.array([tm_4c_by_arm[ca][pk] - tm_4c_by_arm["S3X-C0"][pk] for pk in all_pks], dtype=np.float64)
            dt_g18 = np.array([tm_4c_by_arm[ca][pk] - tm_4c_by_arm["S3X-C0"][pk] for pk in g06_pks], dtype=np.float64)
            sa = ev3a._paired_summary(da_all)
            sg = ev3a._paired_summary(da_g18)
            cl_p1_all[ca] = sa["_p1_t_raw"]
            cl_p1_g18[ca] = sg["_p1_t_raw"]
            cl_pair_raw[ca] = {
                "all_60": (sa, float(np.mean(dt_all))),
                "g06_18": (sg, float(np.mean(dt_g18))),
            }
        holm_cl_all = ev3a._holm_adjust_raw(cl_p1_all)
        holm_cl_g18 = ev3a._holm_adjust_raw(cl_p1_g18)
        track_clust_paired: Dict[str, Any] = {}
        for ca in clust_m.CAND_CLUST_ARMS:
            sa, mtf_a = cl_pair_raw[ca]["all_60"]
            sg, mtf_g = cl_pair_raw[ca]["g06_18"]
            track_clust_paired[ca] = {
                "all_60": {
                    "mean_diff_ari_snd": float(sa["mean_6dp"]),
                    "p1_t": round(float(sa["_p1_t_raw"]), 6) if sa["_p1_t_raw"] is not None else None,
                    "p1_holm_m3": round(float(holm_cl_all[ca]), 6) if holm_cl_all[ca] is not None else None,
                    "mean_diff_track_f1_snd": round(mtf_a, 6),
                },
                "g06_18": {
                    "mean_diff_ari_snd": float(sg["mean_6dp"]),
                    "p1_t": round(float(sg["_p1_t_raw"]), 6) if sg["_p1_t_raw"] is not None else None,
                    "p1_holm_m3": round(float(holm_cl_g18[ca]), 6) if holm_cl_g18[ca] is not None else None,
                    "mean_diff_track_f1_snd": round(mtf_g, 6),
                },
            }

        base_tf1_4c = float(track_clust_4c["S3X-C0"]["all_60"]["track_f1_snd"])
        promo_clust: Dict[str, Any] = {}
        for ca in clust_m.CAND_CLUST_ARMS:
            pa = track_clust_paired[ca]["all_60"]
            pg = track_clust_paired[ca]["g06_18"]
            ta_c = track_clust_ta[ca]
            inv_c = track_clust_inv[ca]
            cl_c = {
                "c01_4c_all60_ari_ge_0030": bool(pa["mean_diff_ari_snd"] >= 0.0300 - 1e-12),
                "c02_4c_all60_holm_lt_005": bool(holm_cl_all[ca] is not None and float(holm_cl_all[ca]) < 0.05),
                "c03_4c_g0618_ari_ge_0030": bool(pg["mean_diff_ari_snd"] >= 0.0300 - 1e-12),
                "c04_4c_all60_tf1_nonreg": bool(float(track_clust_4c[ca]["all_60"]["track_f1_snd"]) >= base_tf1_4c - 0.0050 - 1e-12),
                "c05_prot_1trk_controls": bool(
                    all(ta_c[m]["k_hat_4c"] == 1 and ta_c[m]["k_hat_4a"] == 1 for m in ("M3_05", "M9_05", "M9_06"))
                ),
                "c06_4a_oracle_k_eq_0": bool(int(track_clust_4a[ca]["oracle_k_collapses"]) == 0),
                "c07_drift_r0_lr_exact": bool(
                    inv_c["max_event_metric_delta"] == 0.0 and inv_c["r0_ari"] == 1.0 and inv_c["lr_ari"] == 1.0
                ),
            }
            promo_clust[ca] = {"all_pass": bool(all(cl_c.values())), "clauses": cl_c}

        # 9. Score Coupled Diagnostic (`coupled_det_to_clust_diag`, `[DIAG-ONLY]`)
        coupled_arms_out: Dict[str, Any] = {}
        for ca in arms_clust:
            ev_cp = {raw_to_pub[str(it["key"])]: raw_c[raw_to_pub[str(it["key"])]]["coupled_ev"][ca] for it in tb_items}
            dg_cp = {raw_to_pub[str(it["key"])]: raw_c[raw_to_pub[str(it["key"])]]["coupled_dg"][ca] for it in tb_items}
            out_cp, _, _ = ev3a._score_clust_regime(
                ca, tb_items, meta_g6, raw_to_pub, cls_map, ev_cp, dg_cp, ev6, mods["ev_s2"], include_per_mix=False,
            )
            coupled_arms_out[ca] = {
                sl: {k: out_cp[sl][k] for k in ("ari_snd", "track_f1_snd", "exact_k_n", "k1_collapse_count")}
                for sl in ("all_60", "g06_18")
            }
        coupled_diag = {
            "aborted": False,
            "selected_det_arm": selected_det_arm,
            "arms": coupled_arms_out,
        }

        # 10. Baseline parity checks (`S3X-0 == S3a-0`, `S3X-C0 == S3-C0`) & custody POST verification
        parity_checks = {
            "s3x_0_vs_s3a_0": ev3a._check_parity_dict(S3X_0_VS_S3A_0_ANCHOR, {
                "all_60_m50_snd": track_det_tb["S3X-0"]["all_60"]["m50_snd"],
                "all_60_m50_snd_6dp": track_det_tb["S3X-0"]["all_60"]["m50_snd_6dp"],
                "all_60_m250_snd": track_det_tb["S3X-0"]["all_60"]["m250_snd"],
                "all_60_off50_snd": track_det_tb["S3X-0"]["all_60"]["off50_snd"],
                "all_60_fr100_snd": track_det_tb["S3X-0"]["all_60"]["fr100_snd"],
                "all_60_total_tp50": track_det_tb["S3X-0"]["all_60"]["total_tp50"],
                "all_60_total_pred": track_det_tb["S3X-0"]["all_60"]["total_pred"],
                "all_60_total_gt": track_det_tb["S3X-0"]["all_60"]["total_gt"],
                "g06_18_m50_snd": track_det_tb["S3X-0"]["g06_18"]["m50_snd"],
                "g06_18_off50_snd": track_det_tb["S3X-0"]["g06_18"]["off50_snd"],
                "g06_18_fr100_snd": track_det_tb["S3X-0"]["g06_18"]["fr100_snd"],
                "g06_18_total_tp50": track_det_tb["S3X-0"]["g06_18"]["total_tp50"],
                "g06_18_total_pred": track_det_tb["S3X-0"]["g06_18"]["total_pred"],
                "g06_18_total_gt": track_det_tb["S3X-0"]["g06_18"]["total_gt"],
                "ta10": track_det_ctrl["S3X-0"]["ta10"],
                "sweep_rest_fp": track_det_ctrl["S3X-0"]["sweep_rest_fp"],
            }),
            "s3x_c0_vs_s3_c0": ev3a._check_parity_dict(S3X_C0_VS_S3_C0_ANCHOR, {
                "all_60_ari_6dp": track_clust_4c["S3X-C0"]["all_60"]["ari_snd"],
                "all_60_exact_k_n": track_clust_4c["S3X-C0"]["all_60"]["exact_k_n"],
                "all_60_k1_collapse_count": track_clust_4c["S3X-C0"]["all_60"]["k1_collapse_count"],
                "prior_42_ari_4dp": round(float(track_clust_4c["S3X-C0"]["prior_42"]["ari_snd"]), 4),
                "prior_42_exact_k_n": track_clust_4c["S3X-C0"]["prior_42"]["exact_k_n"],
                "g06_18_ari_6dp": track_clust_4c["S3X-C0"]["g06_18"]["ari_snd"],
                "g06_18_track_f1_4dp": round(float(track_clust_4c["S3X-C0"]["g06_18"]["track_f1_snd"]), 4),
                "g06_18_exact_k_n": track_clust_4c["S3X-C0"]["g06_18"]["exact_k_n"],
                "g06_18_tight_pan_ari_4dp": round(float(track_clust_4c["S3X-C0"]["g06_18_slices"]["tight_pan"]["ari_snd"]), 4),
                "g06_18_4trk_ari_4dp": round(float(track_clust_4c["S3X-C0"]["g06_18_slices"]["4trk"]["ari_snd"]), 4),
            }),
        }
        skip_tot = {
            sk: int(sum(int(bool(r["skip_flags"][sk])) for r in raw_a.values()))
            for sk in ("empty_wav", "wav_too_short", "zero_energy")
        }

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert _AUDIT_STATE["blocked"] == 0 and w_blocked == 0, f"Blocked audit events: main={_AUDIT_STATE['blocked']} w={w_blocked}"
        _assert_no_pycache_6trees(br)

        utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
            "arms_det": arms_det,
            "arms_clust": arms_clust,
            "utc_timestamp": utc_now,
            "wall_s": round(time.perf_counter() - t_all, 2),
            "wall_s_det": wall_a,
            "wall_s_clust": wall_b,
            "wall_s_coupled": wall_c,
            "workers": nw,
            "n_items_scheduled": 209,
            "n_items_completed": len(raw_a),
            "skip_counts": skip_tot,
            "main_blocked": int(_AUDIT_STATE["blocked"]),
            "worker_blocked": int(w_blocked),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "n_principle8_arms": 0,
            "sole_official_champion": SOLE_OFFICIAL_CHAMPION,
            "n_shas_verified": len(sha_post),
            "n_shas_breakdown": sha_breakdown,
            "sha_pre_eq_post": True,
            "shas_verified": sha_post,
            "nonfinite_count": 0,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "causality_crosscheck": causality_cc,
            "parity_checks": parity_checks,
            "track_det_tb": track_det_tb,
            "track_det_paired_vs_s3x_0": track_det_paired,
            "track_det_controls": track_det_ctrl,
            "track_det_autopsy_metrics": track_det_autopsy,
            "track_det_diag": track_det_diag,
            "promotion_gate_det": promo_det,
            "track_clust_4c_b3": track_clust_4c,
            "track_clust_4a_gt": track_clust_4a,
            "track_clust_paired_vs_c0": track_clust_paired,
            "track_clust_ta_controls": track_clust_ta,
            "track_clust_invariance": track_clust_inv,
            "promotion_gate_clust": promo_clust,
            "coupled_det_to_clust_diag": coupled_diag,
        }
        _check_json_hygiene(payload)

        det_events_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_a):
            det_events_out[pk] = {}
            for a in arms_det:
                proj = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "track_id": ev3a._parse_track_id_int(e.get("track_id", 1)),
                    }
                    for e in raw_a[pk]["events"][a]
                ]
                proj.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
                det_events_out[pk][a] = proj

        clust_4c_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_a):
            if not raw_a[pk]["clust_4c_ev"]:
                continue
            clust_4c_out[pk] = {}
            for ca in arms_clust:
                proj = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "track_id": ev3a._parse_track_id_int(e.get("track_id", 1)),
                    }
                    for e in raw_a[pk]["clust_4c_ev"][ca]
                ]
                proj.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
                clust_4c_out[pk][ca] = proj

        pred_payload: Dict[str, Any] = {
            "schema": PREDS_SCHEMA,
            "utc_timestamp": utc_now,
            "arms_det": arms_det,
            "arms_clust": arms_clust,
            "track_det_events": det_events_out,
            "track_clust_4c_b3_events": clust_4c_out,
        }
        _check_json_hygiene(pred_payload)

        res_p = out_res / "g06_s3x_results.json"
        res_sha = _write_json_lf_strict(res_p, payload)
        pred_p = out_res / "g06_s3x_predictions.json"
        pred_sha = _write_json_lf_strict(pred_p, pred_payload)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        print(f"[SAVED] {pred_p} ({pred_p.stat().st_size} B, sha={pred_sha})", flush=True)
        for pk_name, pv in parity_checks.items():
            print(f"[PARITY] {pk_name}: exact={pv['exact']} diffs={pv['diffs']}", flush=True)
        assert all(int(v) == 0 for v in skip_tot.values()), f"Non-zero skip_counts: {skip_tot}"
        assert all(bool(pv["exact"]) for pv in parity_checks.values()), f"Parity mismatch: {parity_checks}"
        return 0
    finally:
        for p in procs:
            if p.is_alive():
                try:
                    p.terminate()
                except OSError:
                    pass
        for tmp_dir in (out_res, board_p.parent):
            if tmp_dir.is_dir():
                for tf in tmp_dir.glob("*.tmp"):
                    if tmp_dir == board_p.parent and not tf.name.startswith(".board_s3x_"):
                        continue
                    try:
                        tf.unlink()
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
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_s3x_", suffix=".tmp")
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
