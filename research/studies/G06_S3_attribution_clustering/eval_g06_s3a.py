#!/usr/bin/env python3
"""`G06-S3a` Single-Shot Attribution, Clustering & Bounded `G01_SC` Evaluator (`R71-Branch-G`, `dev` ONLY).

Implements certified byte-frozen `G06_S3a_ADDENDUM.md v1.1` (SHA-256 `2ddd41bc...`) and
Director Entry 098 (`DIRECTOR_LOG.md:L8292-L8396`, `D-E098-3`, `E98-G1`, `E98-G2`, `[M-S3a-P-R2-N1..N2]`):
- Strictly `dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=""`), `1`-run budget (`0` retries, `0` waivers),
  `0` `blind_v6` queries (`0 / False / 0`), `0` retired blind reads (`G01-G05`), `0` Principle 8
  inferred-layer arms (`n_principle8_arms = 0`), sole official champion `arm5_g04_s3b_b2_b1_d15` (`B3`).
- Standalone `21`-event `FS_AUDIT_EVENTS` + explicit CPython 3.11 `os.stat`/`os.lstat` wrapping,
  all-`args` inspection, `branch_prefix` anchoring in `main()` (`allow_public_receipts=True`),
  `allow_public_receipts=False` in workers, `--out-dir` strictly inside
  `studies/G06_S3_attribution_clustering/`, `out_res.mkdir` strictly AFTER verifying workspace-root
  `coordination/board.json` `cpu` slot is free, and verbatim `board.json` + `.tmp` cleanup in `finally:`.
- `89` hardcoded `64`-hex `EXPECTED_SHAS` (`53` from `eval_g06_dev.py` + `32` from `eval_g06_s3_0.py` +
  `4` frozen Stage `S3-0`/`S3a` anchors), plus `2` pinned companion modules (`g06_s3a_det_arms.py`,
  `g06_s3a_clust_sc.py`), self (`eval_g06_s3a.py`, `PRE == POST`), and all catalog manifests, partitioned
  into strictly pairwise-disjoint `n_shas_breakdown.{hardcoded_anchors|self_and_modules|manifests|seals}`
  summing to `n_shas_verified >= 90`. Never pins mutable `DIRECTOR_LOG.md`, `RESEARCH_SNAPSHOT.md`,
  `REPOS.json`, or `.gitignore`d `.npz` files.
- Three-phase execution on a single persistent `spawn` worker pool (sentinel shutdown strictly after
  Phase C `_collect_phase`; zero raw `eid`, descriptor, or GT `notes` in worker job dicts):
  - Phase A (`209` temporal items): `S3a-Det` (`S3a-0, S3a-R1..R4`, strictly causal `0 ms` lookahead,
    fresh `s3a_cache = {}` per `(item, arm)`) + primary `S3a-Clust 4c_b3` (`S3-C0..C4`) on stripped
    `S3a-0` events for the `60` TB mixes, `11` TA clustering controls, `R0_01/R0_02`, and `SWAP_AUDIT_KEYS`.
  - Phase B (`227` items): `S3a-SC` (`S2-OL0, S2-RC2, S3-G1..G3`), single-pass untruncated `rfft`,
    per-offset `34/36/38` `S3-G1` veto tracking, `OR` counterfactuals (`rc2_or_g1_g2_g3`,
    `rc2_or_rc3_or_g1_g2_g3`), `g01_sc_escape_trace`, and `E91-G7` `bypass_off` parity.
  - Phase C (`71` items = `60` TB + `11` TA clustering controls): strictly diagnostic `S3a-Clust 4a_gt`
    (`S3-C0..C4` blind-`K` + `forced_k = K_gt` collapse check) fed strictly unlabeled `(pitch, onset, offset)`
    spans + integer `oracle_k`, keeping Phase A `100%` physically air-gapped from GT timestamps/counts.
- `--selftest` (`ST-1..ST-8`, `8/8` PASS): zero real audio, zero `board.json` or `run_s3a/` writes,
  real `2`-worker Windows `spawn` multi-phase IPC check, `0` recursive `__pycache__` across `5` trees.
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
from scipy import stats

RESULTS_SCHEMA = "g06_s3a_results_v1.0"
PREDS_SCHEMA = "g06_s3a_predictions_v1.0"
SOLE_OFFICIAL_CHAMPION = "arm5_g04_s3b_b2_b1_d15"
BOOT_SEED = 20260619
BOOT_B = 10000
MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
MIDI_HI_88 = 108
N_KEYS_88 = 88

# Exact pinned companion module hashes (`D-E098-3`)
DET_ARMS_SHA = "fe08e49900928fef5d62d7b56a386a03f65f318eecd9ddcde56347b4349ecfc1"
CLUST_SC_SHA = "91da0f67d95937e244cf7124e82db9ba0dd8960561fa3b813919ca73cd9edcc7"

# Exact live-verified cross-study parity anchors (Phase 0c, `G06-S0`, `G06-S2`)
S3A_0_VS_S2_0_ANCHOR: Dict[str, Any] = {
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
S3_C0_VS_P0C_S0_ANCHOR: Dict[str, Any] = {
    "all_60_ari_4dp": 0.3916,
    "all_60_exact_k_n": 22,
    "all_60_k1_collapse_count": 1,
    "prior_42_ari_4dp": 0.4273,
    "prior_42_exact_k_n": 16,
    "g06_18_ari_4dp": 0.3081,
    "g06_18_track_f1_4dp": 0.1960,
    "g06_18_exact_k_n": 6,
    "g06_18_tight_pan_ari_4dp": 0.0397,
    "g06_18_4trk_ari_4dp": 0.2237,
}
S2_OL0_VS_S2_ANCHOR: Dict[str, Any] = {
    "all_60_macro_f1_6dp": 0.458665,
    "g06_18_macro_f1_6dp": 0.450879,
    "all_60_tp": 17508,
    "all_60_fp": 14299,
    "all_60_fn": 28391,
    "g01_sc_fp_cnt_18": 1,
}
S2_RC2_VS_S2_ANCHOR: Dict[str, Any] = {
    "all_60_macro_f1_6dp": 0.498257,
    "g06_18_macro_f1_6dp": 0.481376,
    "all_60_tp": 22629,
    "all_60_fp": 21996,
    "all_60_fn": 23270,
    "g06_18_tp": 6449,
    "g06_18_fp": 5774,
    "g06_18_fn": 8208,
    "g01_sc_fp_cnt_18": 6,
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
TRACE_G01_SC_PREFIXES: Tuple[str, ...] = (
    "A1_02", "A1_05", "A21a_03", "A5_16", "A5_17", "A6a_11", "A6a_12",
)
OCT_CTRL_3: Tuple[str, ...] = (
    "M6_07_ctrl_bright_single_no_oct",
    "M6_08_ctrl_solo_then_chord_no_oct",
    "M7_08_ctrl_single_pluck_no_oct_async",
)
R0_SCALE_05X_KEY = "G06_TA::R0_01_scale_05x_3trk_plate"
R0_SCALE_20X_KEY = "G06_TA::R0_02_scale_20x_3trk_plate"
M9_11_KEY = "G06_TA::M9_11_sub_a0_bass"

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

_PRIV_TOK = "custodian_" + "private"
_FORB_KEY_SL = "sl" + "ug"
_FORB_KEY_PD = "_post" + "_d15"
# Constructed via short splits so source carries zero contiguous vendor/hardware substrings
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

# `36` hardcoded `64`-hex anchors (`32` from `eval_g06_s3_0.py` + `4` frozen `G06-S3-0/S3a`;
# combined with `53` `eval_g06_dev.EXPECTED_SHAS` = `89`, plus `3` `self_and_modules` = `92` static,
# plus dynamic prior-suite `manifests` = `>= 96` pairwise-disjoint tracked SHAs in `main()`).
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
SELF_AND_MOD_KEYS: Set[str] = {"eval_g06_s3a", "g06_s3a_det_arms", "g06_s3a_clust_sc"}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# =============================================================================
# 1. Standalone Audit Guard, Hashing, Seals, `__pycache__` & JSON Hygiene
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
) -> Any:
    forb = FORBIDDEN_DEV
    hard_forb = _HARD_FORBIDDEN_ALWAYS
    bp_norm = posixpath.normpath(branch_prefix.replace("\\", "/")).lower().rstrip("/") if branch_prefix else ""

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for item in args:
            if not isinstance(item, (str, bytes, os.PathLike)):
                continue
            try:
                raw_s = os.fsdecode(item)
            except Exception:
                raw_s = str(item)
            s_slash = raw_s.replace("\\", "/")
            s_low = s_slash.lower()
            s_norm = posixpath.normpath(s_slash).lower()
            if any(t in s_low or t in s_norm for t in hard_forb):
                state["blocked"] += 1
                state["blocked_events"].append((ev, raw_s[:160]))
                raise PermissionError(f"[{tag}] Hard-blocked forbidden path on {ev}: {raw_s}")
            if allow_public_receipts and _is_open_ro(ev, args):
                if ".." not in s_slash.split("/") and any(s_norm.endswith(sfx) for sfx in ALLOWED_PUBLIC_RECEIPT_SUFFIXES):
                    if (not bp_norm) or s_norm.startswith(bp_norm + "/"):
                        continue
            if (not allow_public_receipts) and ("board.json" in s_low or "board.json" in s_norm):
                state["blocked"] += 1
                state["blocked_events"].append((ev, raw_s[:160]))
                raise PermissionError(f"[{tag}] Worker blocked coordination board access on {ev}: {raw_s}")
            if any(t in s_low or t in s_norm for t in forb):
                state["blocked"] += 1
                state["blocked_events"].append((ev, raw_s[:160]))
                raise PermissionError(f"[{tag}] Blocked forbidden path on {ev}: {raw_s}")

    return _hook


def install_audit_guard(tag: str, allow_public_receipts: bool, branch_prefix: str = "") -> None:
    if _AUDIT_STATE["installed"]:
        return
    hk = _make_audit_hook(tag, allow_public_receipts, _AUDIT_STATE, branch_prefix=branch_prefix)
    sys.addaudithook(hk)
    orig_stat, orig_lstat = os.stat, os.lstat

    def _guarded_stat(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        hk("os.stat", (path,))
        return orig_stat(path, *a, **kw)

    def _guarded_lstat(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        hk("os.lstat", (path,))
        return orig_lstat(path, *a, **kw)

    os.stat = _guarded_stat  # type: ignore[assignment]
    os.lstat = _guarded_lstat  # type: ignore[assignment]
    _AUDIT_STATE["installed"] = True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if exp_sha is not None:
        got = sha256_file(p)
        if got != exp_sha:
            raise RuntimeError(f"SHA mismatch on {p.name}: got {got} != expected {exp_sha}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _validate_out_dir(br: Path, out_dir: Path) -> Path:
    s3_root = (br / "studies/G06_S3_attribution_clustering").resolve()
    cand = out_dir.resolve()
    try:
        cand.relative_to(s3_root)
    except ValueError as exc:
        raise ValueError(f"--out-dir must stay inside {s3_root}, got {cand}") from exc
    if cand == s3_root:
        raise ValueError(f"--out-dir must be a subdirectory inside {s3_root}, not study root itself")
    if any(t in str(cand).replace("\\", "/").lower() for t in ("blind", "private", "seal")):
        raise ValueError(f"Forbidden token in --out-dir: {cand}")
    return cand


def _check_seal_receipt(d: Mapping[str, Any], label: str) -> None:
    q = d.get("blind_v6_queries_opened", d.get("queries_opened"))
    assert type(q) is int and q == 0, f"{label}: bad queries_opened={q!r}"
    pr = d.get("permanently_retired")
    assert pr is False, f"{label}: permanently_retired={pr!r}"
    assert "retries" in d, f"{label}: missing retries"
    rt = d.get("retries")
    assert type(rt) is int and rt == 0, f"{label}: bad retries={rt!r}"
    if "topup_used" in d:
        tu = d.get("topup_used")
        assert type(tu) is int and tu == 0, f"{label}: bad topup_used={tu!r}"
    has_h = False
    for hk in ("file_sha256", "file_hashes"):
        hv = d.get(hk)
        if hv is not None:
            assert isinstance(hv, (dict, list)) and len(hv) > 0, f"{label}: empty/bad {hk}={hv!r}"
            has_h = True
    assert has_h, f"{label}: missing non-empty file_sha256/file_hashes"


def _assert_no_pycache_5trees(br: Path) -> None:
    trees = (
        br / "benchmarks/G06",
        br / "studies/G06_S1_upstream_rep",
        br / "studies/G06_S1R_matched_res",
        br / "studies/G06_S2_dual_clock",
        br / "studies/G06_S3_attribution_clustering",
    )
    bad: List[str] = []
    for root_t in trees:
        if not root_t.exists():
            continue
        for dp, dnames, fnames in os.walk(root_t):
            if "__pycache__" in dnames:
                bad.append(str(Path(dp) / "__pycache__"))
            for fn in fnames:
                if fn.endswith((".pyc", ".pyo")):
                    bad.append(str(Path(dp) / fn))
    assert not bad, f"Bytecode artifacts found in 5 watched trees: {bad}"


def _check_json_hygiene(obj: Any, path_str: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            kl = ks.lower()
            assert ks != _FORB_KEY_SL, f"Forbidden key at {path_str}.{ks}"
            assert _FORB_KEY_PD not in kl, f"Forbidden suffix key at {path_str}.{ks}"
            assert not ks.startswith("_"), f"Leading-underscore key at {path_str}.{ks}"
            assert "\x40" not in ks, f"Literal at-sign in key at {path_str}.{ks}"
            for tok in _FORB_SUBSTRS:
                assert tok not in kl, f"Forbidden token {tok!r} in key at {path_str}.{ks}"
            _check_json_hygiene(v, f"{path_str}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_json_hygiene(v, f"{path_str}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path_str}: {obj!r}"
    elif isinstance(obj, str):
        assert "\x40" not in obj, f"Literal at-sign in str at {path_str}"
        sl = obj.lower()
        assert sl.strip() not in NONFINITE_STRINGS, f"Non-finite string at {path_str}: {obj!r}"
        for tok in _FORB_SUBSTRS:
            assert tok not in sl, f"Forbidden token {tok!r} in str at {path_str}"


def _prefix2(eid: str) -> str:
    m = re.match(r"^([A-Za-z0-9]+_[A-Za-z0-9]+)", str(eid))
    return m.group(1) if m else str(eid)[:12]


def _public_item_key(suite: str, eid: str, s0_mod: Any) -> str:
    if suite == "G01_SC":
        return f"G01_SC::{_prefix2(eid)}"
    if suite == "G06_TA":
        return f"G06_TA::{_prefix2(eid)}"
    if suite == "G06_SW":
        m = re.match(r"^(SW_[a-zA-Z0-9]+_st\d+_w\d+)", str(eid))
        return f"G06_SW::{m.group(1) if m else eid}"
    if suite == "G06_TB":
        return f"G06_TB::{_prefix2(eid)}"
    return str(s0_mod.sanitize_mix_id(suite, eid))


def _parse_track_id_int(tid: Any) -> int:
    if isinstance(tid, int) and not isinstance(tid, bool):
        return int(tid)
    m = re.search(r"(\d+)$", str(tid))
    if not m:
        raise ValueError(f"Unparseable track_id: {tid!r}")
    return int(m.group(1))


def _all_tracked_paths(br: Path, ev6: Any, self_p: Path) -> Tuple[Dict[str, Path], Dict[str, str]]:
    """Build exact pairwise-disjoint tracked path & expected-SHA maps (`89` hardcoded + `3` self/mods = `92`)."""
    g6 = br / "benchmarks/G06"
    ev6_p = g6 / "eval_g06_dev.py"
    p_map: Dict[str, Path] = dict(ev6._tracked_paths(br, ev6_p))
    s1 = br / "studies/G06_S1_upstream_rep"
    s1r = br / "studies/G06_S1R_matched_res"
    s2 = br / "studies/G06_S2_dual_clock"
    s3 = br / "studies/G06_S3_attribution_clustering"
    extra_p: Dict[str, Path] = {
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
        "G06_S1_PROTOCOL": s1 / "G06_S1_PROTOCOL.md",
        "g01_dev_manifest": br / "benchmarks/G01/dev/manifest.json",
        "g06_s1_frontend": s1 / "g06_s1_frontend.py",
        "g06_s1_solvers": s1 / "g06_s1_solvers.py",
        "eval_g06_s1": s1 / "eval_g06_s1.py",
        "G06_S1R_PROTOCOL": s1r / "G06_S1R_PROTOCOL.md",
        "g06_s1r_frontend": s1r / "g06_s1r_frontend.py",
        "g06_s1r_solvers": s1r / "g06_s1r_solvers.py",
        "eval_g06_s1r": s1r / "eval_g06_s1r.py",
        "G06_S1R_REPORT": s1r / "G06_S1R_REPORT.md",
        "g06_s1r_results": s1r / "run_s1r/g06_s1r_results.json",
        "g06_s1r_predictions": s1r / "run_s1r/g06_s1r_predictions.json",
        "g06_dev_baseline_results": g6 / "phase0c_baseline/g06_dev_baseline_results.json",
        "g06_dev_baseline_events": g6 / "phase0c_baseline/g06_dev_baseline_events.json",
        "G06_S2_PROTOCOL": s2 / "G06_S2_PROTOCOL.md",
        "g06_s2_observer": s2 / "g06_s2_observer.py",
        "g06_s2_rc_gates": s2 / "g06_s2_rc_gates.py",
        "eval_g06_s2": s2 / "eval_g06_s2.py",
        "G06_S2_REPORT": s2 / "G06_S2_REPORT.md",
        "g06_s2_results": s2 / "run_s2/g06_s2_results.json",
        "g06_s2_predictions": s2 / "run_s2/g06_s2_predictions.json",
        "G06_S3_PROTOCOL": s3 / "G06_S3_PROTOCOL.md",
        "eval_g06_s3_0": s3 / "eval_g06_s3_0.py",
        "g06_s3_0_results": s3 / "run_s3_0/g06_s3_0_results.json",
        "G06_S3_0_REPORT": s3 / "G06_S3_0_REPORT.md",
        "G06_S3a_ADDENDUM": s3 / "G06_S3a_ADDENDUM.md",
        "g06_s3a_det_arms": s3 / "g06_s3a_det_arms.py",
        "g06_s3a_clust_sc": s3 / "g06_s3a_clust_sc.py",
        "eval_g06_s3a": self_p.resolve(),
    }
    p_map.update(extra_p)
    exp: Dict[str, str] = dict(ev6.EXPECTED_SHAS)
    exp.update(EXTRA_EXPECTED_SHAS)
    assert len(exp) == 89, f"Expected 89 hardcoded SHAs, got {len(exp)}"
    assert len(p_map) == 92, f"Expected 92 static tracked paths, got {len(p_map)}"
    resolved_set = {p.resolve() for p in p_map.values()}
    assert len(resolved_set) == len(p_map), "Duplicate resolved path in tracked SHA map!"
    return p_map, exp


def _partition_sha_breakdown(all_keys: Sequence[str], dyn_manifest_keys: Set[str]) -> Dict[str, int]:
    bd = {"hardcoded_anchors": 0, "self_and_modules": 0, "manifests": 0, "seals": 0}
    for k in all_keys:
        if k in SELF_AND_MOD_KEYS:
            bd["self_and_modules"] += 1
        elif k in SEAL_SHA_KEYS:
            bd["seals"] += 1
        elif k in STATIC_MANIFEST_KEYS or k in dyn_manifest_keys:
            bd["manifests"] += 1
        else:
            bd["hardcoded_anchors"] += 1
    assert sum(bd.values()) == len(all_keys)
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
# 2. Statistics, ARI, Polyphony, Duration/Register Helpers
# =============================================================================
def _paired_summary(diffs: np.ndarray, seed: int = BOOT_SEED, n_boot: int = BOOT_B) -> Dict[str, Any]:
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


def _ari_partitions(lbl_a: Sequence[Any], lbl_b: Sequence[Any]) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index between two equal-length partition label lists."""
    n = len(lbl_a)
    if n != len(lbl_b):
        return 0.0
    if n <= 1:
        return 1.0
    map_a: Dict[Any, int] = {}
    map_b: Dict[Any, int] = {}
    ia: List[int] = []
    ib: List[int] = []
    for xa, xb in zip(lbl_a, lbl_b):
        if xa not in map_a:
            map_a[xa] = len(map_a)
        if xb not in map_b:
            map_b[xb] = len(map_b)
        ia.append(map_a[xa])
        ib.append(map_b[xb])
    na, nb = len(map_a), len(map_b)
    if na == 1 and nb == 1:
        return 1.0
    if na == n and nb == n:
        return 1.0
    cont = np.zeros((na, nb), dtype=np.int64)
    for u, v in zip(ia, ib):
        cont[u, v] += 1

    def _c2(x: np.ndarray) -> float:
        xf = x.astype(np.float64)
        return float(np.sum(xf * (xf - 1.0) * 0.5))

    sum_ij = _c2(cont)
    sum_i = _c2(np.sum(cont, axis=1))
    sum_j = _c2(np.sum(cont, axis=0))
    tot = float(n * (n - 1)) * 0.5
    exp_i = (sum_i * sum_j) / max(tot, 1.0)
    max_i = 0.5 * (sum_i + sum_j)
    den = max_i - exp_i
    if abs(den) <= 1e-15:
        return 1.0 if abs(sum_ij - exp_i) <= 1e-15 else 0.0
    return float((sum_ij - exp_i) / den)


def _clust_partition_ari(ev_a: Sequence[Mapping[str, Any]], ev_b: Sequence[Mapping[str, Any]]) -> float:
    """ARI between two clustered event lists aligned by exact `(onset_s, pitch_midi, offset_s)`."""
    sa = sorted(ev_a, key=lambda e: (round(float(e["onset_s"]), 6), int(e["pitch_midi"]), round(float(e["offset_s"]), 6)))
    sb = sorted(ev_b, key=lambda e: (round(float(e["onset_s"]), 6), int(e["pitch_midi"]), round(float(e["offset_s"]), 6)))
    if len(sa) != len(sb):
        return 0.0
    for ea, eb in zip(sa, sb):
        if int(ea["pitch_midi"]) != int(eb["pitch_midi"]):
            return 0.0
        if abs(float(ea["onset_s"]) - float(eb["onset_s"])) > 1e-6 or abs(float(ea["offset_s"]) - float(eb["offset_s"])) > 1e-6:
            return 0.0
    return _ari_partitions([str(e["track_id"]) for e in sa], [str(e["track_id"]) for e in sb])


def _max_event_metric_delta(ev_base: Sequence[Mapping[str, Any]], ev_cand: Sequence[Mapping[str, Any]]) -> float:
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in ev_base)
    sc = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in ev_cand)
    if len(sb) != len(sc):
        return float(abs(len(sb) - len(sc)) + 1.0)
    md = 0.0
    for (pa, oa, fa), (pb, ob, fb) in zip(sb, sc):
        md = max(md, float(abs(pa - pb)), abs(oa - ob), abs(fa - fb))
    return md


def _event_sym_diff_count(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> int:
    ca = collections.Counter((int(e["pitch_midi"]), round(float(e["onset_s"]), 6), round(float(e["offset_s"]), 6)) for e in a)
    cb = collections.Counter((int(e["pitch_midi"]), round(float(e["onset_s"]), 6), round(float(e["offset_s"]), 6)) for e in b)
    return int(sum(((ca - cb) + (cb - ca)).values()))


def _events_exact_equal(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], tol: float = 0.0) -> Tuple[bool, float]:
    sa = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in a)
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in b)
    if len(sa) != len(sb):
        return False, float(abs(len(sa) - len(sb)) + 1.0)
    md = 0.0
    for (pa, oa, fa), (pb, ob, fb) in zip(sa, sb):
        if pa != pb:
            return False, float(abs(pa - pb) + 1.0)
        md = max(md, abs(oa - ob), abs(fa - fb))
    return bool(md <= tol), md


def compute_poly_stats_20ms(events: Sequence[Mapping[str, Any]], dur_s: float) -> Tuple[float, int, float]:
    n_bins = max(1, int(math.ceil(max(float(dur_s), 0.0) / 0.020)))
    bins: List[Set[int]] = [set() for _ in range(n_bins)]
    for ev in events:
        kp = int(ev.get("pitch_midi", -1))
        if not (MIDI_LO_88 <= kp <= MIDI_HI_88):
            continue
        i0 = max(0, int(float(ev["onset_s"]) / 0.020))
        i1 = min(n_bins, int(float(ev["offset_s"]) / 0.020) + 1)
        for bi in range(i0, i1):
            bins[bi].add(kp)
    act = [len(s) for s in bins if s]
    if not act:
        return 0.0, 0, 0.0
    arr = np.asarray(act, dtype=np.float64)
    return float(np.mean(arr)), int(np.max(act)), float(np.mean(arr >= 8.0))


def _dur_bucket_ms(dur_ms: float) -> str:
    if dur_ms <= 100.0 + 1e-9:
        return "le_100"
    if dur_ms <= 250.0 + 1e-9:
        return "d100_250"
    if dur_ms <= 600.0 + 1e-9:
        return "d250_600"
    return "gt_600"


def _reg_bucket_pitch(k: int) -> Optional[str]:
    for rk, lo, hi in REG_BOUNDS_4:
        if lo <= k <= hi:
            return rk
    return None


def _match_pairs_mirex(
    gt: Sequence[Mapping[str, Any]],
    pred: Sequence[Mapping[str, Any]],
    onset_tol_s: float,
    check_offset: bool = False,
) -> List[Tuple[int, int]]:
    """Deterministic greedy MIREX pitch/onset/(offset) matching returning `[(gi, pi), ...]`."""
    cands: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        gdur = max(goff - gon, 0.0)
        otol = max(0.050, 0.20 * gdur)
        for pi, p in enumerate(pred):
            if int(p["pitch_midi"]) != gp:
                continue
            eon = abs(float(p["onset_s"]) - gon)
            if eon > onset_tol_s + 1e-9:
                continue
            if check_offset:
                eoff = abs(float(p["offset_s"]) - goff)
                if eoff > otol + 1e-9:
                    continue
                cands.append((eon + 0.01 * eoff, gi, pi))
            else:
                cands.append((eon, gi, pi))
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    ug: Set[int] = set()
    up: Set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for _, gi, pi in cands:
        if gi in ug or pi in up:
            continue
        ug.add(gi)
        up.add(pi)
        pairs.append((gi, pi))
    return pairs


def _bucket_f1_from_pairs(
    gt_b_idxs: Set[int],
    pred_b_unmatched_idxs: Set[int],
    pairs: Sequence[Tuple[int, int]],
) -> Tuple[int, int, int, float]:
    tp = sum(1 for gi, _ in pairs if gi in gt_b_idxs)
    matched_p = {pi for _, pi in pairs}
    fp = sum(1 for pi in pred_b_unmatched_idxs if pi not in matched_p)
    n_gt = len(gt_b_idxs)
    n_pr = tp + fp
    f1 = (2.0 * tp / float(n_gt + n_pr)) if (n_gt + n_pr) > 0 else 0.0
    return tp, n_pr, n_gt, f1


def _strip_unlabeled(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
        }
        for e in events
    ]


# =============================================================================
# 3. Track `S3a-SC` Per-Waveform Evaluator (Single-Pass Untruncated `rfft`)
# =============================================================================
def _eval_wav_track_sc(
    wav: np.ndarray, sr: int, dur_s: float, clusters: Sequence[float],
    rest_windows: Sequence[Sequence[float]], is_g01_sync: bool,
    banks: Dict[str, Any], cal_g4: Dict[str, Any], cfgs_b: Tuple[Any, Any],
    par_b: Dict[str, Any], ev4: Any, fe: Any, sv: Any, fr: Any, srm: Any, rcg: Any,
    clsc: Any, record_trace: bool = False,
) -> Dict[str, Any]:
    n_cl = len(clusters)
    arm_names = list(clsc.ALL_SC_ARMS)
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

    combo_preds: Dict[str, List[List[int]]] = {ck: [] for ck, _ in clsc.SC_COMBO_SPECS}
    sub_a0_bypass_off_preds: Dict[str, List[List[int]]] = {a: [] for a in ("S2-RC2", "S3-G1", "S3-G2", "S3-G3")}
    g1_vetoed_by_off_frames: Dict[int, List[List[int]]] = {34: [], 36: [], 38: []}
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
        s3_pack = clsc.solve_s3a_sc_all(
            sc0, rc_fix, ex_s3, base_s0, mw_ext, fe, sv, srm, rcg, record_trace=bool(record_trace),
        )
        for a, arr in s3_pack["scores"].items():
            sc_mats[a][ci] = arr

        sel_s0 = list(base_s0["selected"])
        rc_cands = s3_pack["rc_cands"]
        vmasks = s3_pack["veto_masks"]
        for ck, cmodes in clsc.SC_COMBO_SPECS:
            combo_preds[ck].append(rcg.combine_rc_veto_masks(sel_s0, rc_cands, vmasks, cmodes))

        # Per-offset `34 / 36 / 38` vetoed pitches from `S3-G1` strictly among `S2-RC2` survivors
        g1_offs_list = s3_pack["g1_veto_offsets_by_cand"]
        for off_v in (34, 36, 38):
            g1_vetoed_by_off_frames[off_v].append([
                int(k_c) for k_c, offs_c in zip(rc_cands, g1_offs_list) if off_v in offs_c
            ])

        kept_sub_set = set(s3_pack["sub_a0_bypass_off_kept"])
        for a in sub_a0_bypass_off_preds:
            sc_a = s3_pack["scores"][a]
            ps_off = [
                int(MIDI_LO_97 + i) for i in range(N_KEYS_97)
                if sc_a[i] > 0.0 and ((MIDI_LO_97 + i) >= MIDI_LO_88 or (MIDI_LO_97 + i) in kept_sub_set or (MIDI_LO_97 + i) in sel_s0)
            ]
            sub_a0_bypass_off_preds[a].append(ps_off)

        if record_trace and s3_pack["trace"]:
            trace_all.extend(s3_pack["trace"])
        del keep_stft, mw_ext

    # Unified full-`wav` rest-probe gate (exact `eval_g06_s2.py` parity)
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
        s3_r_pack = clsc.solve_s3a_sc_all(sr0, rc_fix_r, ex_r, base_r, mw_r, fe, sv, srm, rcg, record_trace=False)
        r_map = s3_r_pack["scores"]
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
        "g1_vetoed_by_off_frames": g1_vetoed_by_off_frames,
        "trace": trace_all,
        "rest_tot": rest_tot,
        "dig_zero_tot": dig_zero_tot,
        "rest_fp": rest_fp,
        "dig_zero_fp": dig_zero_fp,
        "sub_rest_fp": sub_rest_fp,
        "rising_rest_fp": rising_rest_fp,
    }


def _eval_digital_silence_all(
    banks_by_sr: Dict[int, Dict[str, Any]], cal_pack: Dict[str, Any],
    b3_cfgs: Tuple[Any, Any, Any, Any, Any], cfgs_b: Tuple[Any, Any],
    s3_par: Dict[str, Any], par_full: Dict[str, Any], par_b: Dict[str, Any],
    ev6: Any, ev4: Any, fe: Any, sv: Any, fr: Any, srm: Any, rcg: Any,
    det_m: Any, clsc: Any,
) -> Tuple[Dict[str, int], int, Dict[str, int]]:
    """`4` deterministic exact-zero clips (`2x 44.1 kHz`, `2x 48 kHz`, `2.5 s`) -> `S3a-Det` & `24` `S3a-SC` probes."""
    det_ev_cnt: Dict[str, int] = {a: 0 for a in det_m.ALL_DET_ARMS}
    sc_tot = 0
    sc_fp_cnt: Dict[str, int] = {a: 0 for a in clsc.ALL_SC_ARMS}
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
        for a in det_m.ALL_DET_ARMS:
            evs, _, _ = det_m.run_g06s3a_track_clustered(
                wav, b1_b, cal_g4, fe_t, fe10_t, a, False,
                s3_par, par_full, ev6, proxy_cache=pcache, b3_cfgs=b3_cfgs,
            )
            det_ev_cnt[a] += len(evs)
        res_b = _eval_wav_track_sc(
            wav, sr, 2.5, [], [[0.95, 2.45]], False,
            banks_by_sr[sr], cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc, record_trace=False,
        )
        assert res_b["dig_zero_tot"] == 6, f"Expected 6 digital-silence probes, got {res_b['dig_zero_tot']}"
        sc_tot += int(res_b["dig_zero_tot"])
        for a in clsc.ALL_SC_ARMS:
            sc_fp_cnt[a] += int(res_b["dig_zero_fp"][a]) + int(res_b["rest_fp"][a])
    assert sc_tot == 24, f"Expected 24 total digital-silence probes, got {sc_tot}"
    return det_ev_cnt, sc_tot, sc_fp_cnt


# =============================================================================
# 4. Persistent `3`-Phase Worker (`allow_public_receipts=False`, Allowlisted Jobs)
# =============================================================================
def _compact_det_diag(dg: Mapping[str, Any]) -> Dict[str, Any]:
    tr = dg.get("tracker", {}) if isinstance(dg.get("tracker"), dict) else {}
    pb = dg.get("proxy_base", {}) if isinstance(dg.get("proxy_base"), dict) else {}
    ps = dg.get("proxy_s3a", {}) if isinstance(dg.get("proxy_s3a"), dict) else {}
    return {
        "n_proxy_cache_hits": int(pb.get("n_proxy_cache_hits", 0)) + int(ps.get("n_proxy_cache_hits", 0)),
        "n_proxy_calls": int(ps.get("n_calls", pb.get("n_calls", 0))),
        "n_rep_cands_proposed": int(ps.get("n_rep_cands_proposed", 0)),
        "n_rep_admitted_calls": int(ps.get("n_rep_admitted_calls", 0)),
        "n_rep_admitted_keys": int(ps.get("n_rep_admitted_keys", 0)),
        "n_rep_admitted": int(tr.get("n_rep_admitted", 0)),
        "n_r4_swell_triggers": int(tr.get("n_r4_swell_triggers", 0)),
        "n_r4_swell_admits": int(tr.get("n_r4_swell_admits", 0)),
    }


ALLOWED_JOB_KEYS_A: Set[str] = {
    "phase", "pub_key", "suite", "sr", "dur_s", "scale", "audio_abs",
    "need_cluster", "run_clust_4c", "do_swap_check", "opaque_idx", "est_cost",
}
ALLOWED_JOB_KEYS_B: Set[str] = {
    "phase", "pub_key", "suite", "sr", "dur_s", "scale", "audio_abs",
    "is_g01_sync", "clusters", "rest_windows", "do_swap_check",
    "keep_full_scores", "record_trace", "opaque_idx", "est_cost",
}
ALLOWED_JOB_KEYS_C: Set[str] = {
    "phase", "pub_key", "suite", "sr", "dur_s", "scale", "audio_abs",
    "eval_spans", "oracle_k", "run_forced_k", "opaque_idx", "est_cost",
}


def _assert_job_allowlisted(job: Mapping[str, Any]) -> None:
    ph = str(job.get("phase", ""))
    keys = set(job.keys())
    assert "eid" not in keys and "notes" not in keys and _FORB_KEY_SL not in keys, f"Forbidden job keys: {keys}"
    if ph == "A":
        assert keys <= ALLOWED_JOB_KEYS_A, f"Phase A unexpected keys: {keys - ALLOWED_JOB_KEYS_A}"
    elif ph == "B":
        assert keys <= ALLOWED_JOB_KEYS_B, f"Phase B unexpected keys: {keys - ALLOWED_JOB_KEYS_B}"
    elif ph == "C":
        assert keys <= ALLOWED_JOB_KEYS_C, f"Phase C unexpected keys: {keys - ALLOWED_JOB_KEYS_C}"
        for sp in job.get("eval_spans", ()):
            assert set(sp.keys()) == {"pitch_midi", "onset_s", "offset_s"}, f"Phase C span leak: {sp.keys()}"
    else:
        raise ValueError(f"Unknown phase: {ph!r}")


def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    t_init = time.perf_counter()
    try:
        assert __debug__, "Worker must NOT run with -O!"
        install_audit_guard(f"G06_S3A_W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        s3d = br / "studies/G06_S3_attribution_clustering"
        ev6 = load_mod("eval_g06_dev_w", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev4 = load_mod("eval_g04_dev_w", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
        ev1 = load_mod("eval_g06_s1_w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        fe = load_mod("g06_s1_frontend_w", br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_w", br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_w", br / "studies/G06_S1R_matched_res/g06_s1r_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_w", br / "studies/G06_S1R_matched_res/g06_s1r_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1r_solvers"])
        rcg = load_mod("g06_s2_rc_gates_w", br / "studies/G06_S2_dual_clock/g06_s2_rc_gates.py", EXTRA_EXPECTED_SHAS["g06_s2_rc_gates"])
        obs_g5s3 = load_mod("g05_s3_w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        det_m = load_mod("g06_s3a_det_arms_w", s3d / "g06_s3a_det_arms.py", DET_ARMS_SHA)
        clsc = load_mod("g06_s3a_clust_sc_w", s3d / "g06_s3a_clust_sc.py", CLUST_SC_SHA)

        par_raw = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        par_full = dict(par_raw)
        par_full["g05_s3"] = obs_g5s3
        s3_par = {k: par_raw[k] for k in par_raw if k not in ("g04_s3", "g05_s1", "g05_s2")}
        par_b = dict(s3_par)
        par_b["g04_s3"] = par_raw["g04_s3"]

        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(par_raw["g04_s3"], s3_par)
        f3_c = par_raw["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
        b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)
        cfgs_b = (s2_c, f3_c)
        det_m.get_track_notes_g06s3a(par_full)

        b1_m = par_raw["b1"]
        s1b_m = par_raw["s1b"]
        s2b_m = par_raw["s2b"]
        s3b_m = par_raw["s3b"]
        n_b = int(b1_m.N_B)
        centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)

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
            _assert_job_allowlisted(job)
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
                swap_diffs_det: Dict[str, float] = {}
                swap_cnts_det: Dict[str, int] = {}
                clust_4c_ev: Dict[str, List[Dict[str, Any]]] = {}
                clust_4c_dg: Dict[str, Dict[str, Any]] = {}
                clust_4c_swap_ari: Dict[str, float] = {}
                clust_4c_drift: Dict[str, float] = {}
                if not (skip_flags["empty_wav"] or skip_flags["wav_too_short"]):
                    bs3 = banks["b1"]
                    fe_t = s1b_m.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                    fe10_t = s3b_m.extract_10ms_stereo_front_end(bs3, wav, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                    pcache: Dict[bytes, Any] = {}
                    need_cl = bool(job["need_cluster"])
                    for a in det_m.ALL_DET_ARMS:
                        evs, dg, _ = det_m.run_g06s3a_track_clustered(
                            wav, bs3, cal_g4, fe_t, fe10_t, a, need_cl,
                            s3_par, par_full, ev6, proxy_cache=pcache, b3_cfgs=b3_cfgs,
                        )
                        events_out[a] = evs
                        diag_out[a] = _compact_det_diag(dg)

                    # Primary Track `S3a-Clust` `4c_b3` strictly on stripped `S3a-0` events
                    if bool(job.get("run_clust_4c", False)):
                        base_unlbl = _strip_unlabeled(events_out["S3a-0"])
                        c_ev_map, c_dg_map = clsc.run_all_clust_arms_for_events(
                            base_unlbl, cal_g4, centers_hz, fe_t, s2b_m, forced_k=None,
                        )
                        for ca in clsc.ALL_CLUST_ARMS:
                            clust_4c_ev[ca] = c_ev_map[ca]
                            clust_4c_dg[ca] = c_dg_map[ca]
                            clust_4c_drift[ca] = _max_event_metric_delta(base_unlbl, c_ev_map[ca])

                    if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                        w_sw = wav[:, ::-1].copy()
                        fe_sw = s1b_m.extract_bloch6_temporal_front_end(bs3, w_sw, hop_s=0.020)
                        fe10_sw = s3b_m.extract_10ms_stereo_front_end(bs3, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)
                        pc_sw: Dict[bytes, Any] = {}
                        for a in det_m.ALL_DET_ARMS:
                            evs_sw, _, _ = det_m.run_g06s3a_track_clustered(
                                w_sw, bs3, cal_g4, fe_sw, fe10_sw, a, need_cl,
                                s3_par, par_full, ev6, proxy_cache=pc_sw, b3_cfgs=b3_cfgs,
                            )
                            _, md_sw = _events_exact_equal(events_out[a], evs_sw, 0.0)
                            swap_diffs_det[a] = float(md_sw)
                            swap_cnts_det[a] = int(_event_sym_diff_count(events_out[a], evs_sw))
                        if bool(job.get("run_clust_4c", False)):
                            base_unlbl = _strip_unlabeled(events_out["S3a-0"])
                            c_sw_map, _ = clsc.run_all_clust_arms_for_events(
                                base_unlbl, cal_g4, centers_hz, fe_sw, s2b_m, forced_k=None,
                            )
                            for ca in clsc.ALL_CLUST_ARMS:
                                clust_4c_swap_ari[ca] = float(_clust_partition_ari(clust_4c_ev[ca], c_sw_map[ca]))
                        del fe_sw, fe10_sw, pc_sw
                    del fe_t, fe10_t, pcache
                else:
                    for a in det_m.ALL_DET_ARMS:
                        events_out[a] = []
                        diag_out[a] = _compact_det_diag({})
                out_q.put(("ITEM_A", wid, pub_key, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "skip_flags": skip_flags,
                    "events": events_out,
                    "diag": diag_out,
                    "swap_diffs_det": swap_diffs_det,
                    "swap_cnts_det": swap_cnts_det,
                    "clust_4c_ev": clust_4c_ev,
                    "clust_4c_dg": clust_4c_dg,
                    "clust_4c_drift": clust_4c_drift,
                    "clust_4c_swap_ari": clust_4c_swap_ari,
                }))
            elif phase == "B":
                clusters = list(job["clusters"])
                rest_wins = list(job["rest_windows"])
                is_g01_sc = bool(job["is_g01_sync"])
                res_b = _eval_wav_track_sc(
                    wav, sr, dur_s, clusters, rest_wins, is_g01_sc,
                    banks, cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc,
                    record_trace=bool(job.get("record_trace", False)),
                )
                swap_diffs_b: Dict[str, float] = {}
                swap_set_diffs_b: Dict[str, int] = {}
                if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                    res_sw = _eval_wav_track_sc(
                        wav[:, ::-1].copy(), sr, dur_s, clusters, rest_wins, is_g01_sc,
                        banks, cal_g4, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc, record_trace=False,
                    )
                    for a in clsc.ALL_SC_ARMS:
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
                    {a: res_b["scores"][a].tolist() for a in clsc.ALL_SC_ARMS}
                    if bool(job.get("keep_full_scores", False)) else None
                )
                out_q.put(("ITEM_B", wid, pub_key, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "skip_flags": skip_flags,
                    "pred": pred_b,
                    "combo_preds": res_b["combo_preds"],
                    "sub_a0_bypass_off_preds": res_b["sub_a0_bypass_off_preds"],
                    "g1_vetoed_by_off_frames": res_b["g1_vetoed_by_off_frames"],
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
            elif phase == "C":
                bs3 = banks["b1"]
                fe_t = s1b_m.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                spans = _strip_unlabeled(job["eval_spans"])
                c_4a_ev, c_4a_dg = clsc.run_all_clust_arms_for_events(
                    spans, cal_g4, centers_hz, fe_t, s2b_m, forced_k=None,
                )
                c_fk_dg: Dict[str, Dict[str, Any]] = {}
                if bool(job.get("run_forced_k", False)) and int(job["oracle_k"]) >= 1:
                    _, c_fk_dg = clsc.run_all_clust_arms_for_events(
                        spans, cal_g4, centers_hz, fe_t, s2b_m, forced_k=int(job["oracle_k"]),
                    )
                del fe_t
                out_q.put(("ITEM_C", wid, pub_key, {
                    "opaque_idx": int(job["opaque_idx"]),
                    "clust_4a_ev": c_4a_ev,
                    "clust_4a_dg": c_4a_dg,
                    "clust_fk_dg": c_fk_dg,
                }))
            else:
                raise ValueError(f"Unknown worker phase: {phase!r}")

        out_q.put(("DONE", wid, round(time.perf_counter() - t_work, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


def _collect_phase(
    procs: Sequence[Any], oq: Any, expected_tag: str, n_expected: int,
    timeout_s: float, prog_p: Optional[Path], t_start: float, phase_lbl: str,
    ev1: Optional[Any], inits_out: Optional[List[float]] = None,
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
            if prog_p is not None and ev1 is not None:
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
# 5. Scoring Helpers: `S3a-Det`, `S3a-Clust` (`4c_b3` & `4a_gt`), `S3a-SC`
# =============================================================================
def _gt_snd_for_tb(
    suite: str, eid: str, gt_raw: Sequence[Dict[str, Any]],
    cls_map: Dict[Tuple[str, int], str], ev6: Any,
) -> List[Dict[str, Any]]:
    if suite == "G01_TB":
        return [dict(n) for n in gt_raw if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
    if suite == "G02_TB":
        return [dict(n) for n in ev6._g02_notes_snd(gt_raw, cls_map, eid) if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
    return [dict(n) for n in ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False) if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]


def _score_det_tb_item(
    suite: str, eid: str, dur_s: float, am: Mapping[str, Any],
    gt_raw: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]],
    cls_map: Dict[Tuple[str, int], str], ev6: Any, mods: Dict[str, Any],
) -> Dict[str, Any]:
    ev_g05 = mods["ev_g05"]
    ev_g02_s3b = mods["ev_g02_s3b"]
    ev_g02 = mods["ev_g02"]
    ev_s2 = mods["ev_s2"]
    helpers = mods["helpers"]
    b1_m = mods["b1_m"]
    e2g = mods["g03_s2"].events_to_grid100

    ev_88 = [e for e in ev if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
    g100 = e2g(ev_88, dur_s)

    if suite == "G01_TB":
        gt_snd = [n for n in gt_raw if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
        ev_pri = list(ev)
        ev_100 = list(ev)
        ev_250 = list(ev)
        m50 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.050, check_offset=False)
        m100 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.100, check_offset=False)
        m250 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.250, check_offset=False)
        off50 = helpers.match_mirex_events(gt_raw, ev, onset_tol_s=0.050, check_offset=True)
        n_gt = len(gt_raw)
        n_pred = len(ev)
    elif suite == "G02_TB":
        gt2_annot = ev6._g02_annotate_snd(gt_raw, cls_map, eid)
        gt_snd = ev6._g02_notes_snd(gt_raw, cls_map, eid)
        ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.050)
        ev_100, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.100)
        ev_250, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.250)
        m50 = ev_g02_s3b._match_snd_event_f1(gt_raw, ev_pri, cls_map, eid, "snd", 0.050, False)
        m100 = ev_g02.match_mirex_events(gt_snd, ev_100, 0.100, False)
        m250 = ev_g02.match_mirex_events(gt_snd, ev_250, 0.250, False)
        off50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, True)
        n_gt = len(gt_snd)
        n_pred = len(ev_pri)
    else:
        ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.050)
        gt_snd = ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)
        has_sub = any(int(e["pitch_midi"]) < MIDI_LO_88 for e in ev)
        ev_100 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.100)[0] if has_sub else ev_pri
        ev_250 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.250)[0] if has_sub else ev_pri
        m50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, False)
        m100 = ev_g02.match_mirex_events(gt_snd, ev_100, 0.100, False)
        m250 = ev_g02.match_mirex_events(gt_snd, ev_250, 0.250, False)
        off50 = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, True)
        n_gt = len(gt_raw) if suite in ("G05_TB", "G06_TB") else len(gt_snd)
        n_pred = len(ev_pri)

    fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
    if suite == "G01_TB":
        ev_60 = ev_pri
    elif suite == "G02_TB":
        ev_60 = ev6._filter_sub_a0_for_primary(gt2_annot, ev, tol_s=0.060)[0]
    else:
        ev_60 = ev6._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.060)[0]
    det_s = ev_s2.score_track_detailed(gt_snd, ev_60, tol_s=0.060)
    pm_mean, pm_max, pm_ge8 = compute_poly_stats_20ms(ev, dur_s)

    # Exact `by_register` and `by_duration` full-metric partitions (`m50, m100, m250, off50, fr100`)
    gt_in = [n for n in gt_snd if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
    ev_in = [e for e in ev_pri if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
    ev_in_100 = [e for e in ev_100 if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]
    ev_in_250 = [e for e in ev_250 if MIDI_LO_88 <= int(e["pitch_midi"]) <= MIDI_HI_88]

    pairs_50 = _match_pairs_mirex(gt_in, ev_in, 0.050, False)
    pairs_100 = _match_pairs_mirex(gt_in, ev_in_100, 0.100, False)
    pairs_250 = _match_pairs_mirex(gt_in, ev_in_250, 0.250, False)
    pairs_off = _match_pairs_mirex(gt_in, ev_in, 0.050, True)

    reg_stats: Dict[str, Dict[str, Any]] = {}
    for rk, lo_p, hi_p in REG_BOUNDS_4:
        gi_s = {i for i, g in enumerate(gt_in) if lo_p <= int(g["pitch_midi"]) <= hi_p}
        pi_50 = {i for i, p in enumerate(ev_in) if lo_p <= int(p["pitch_midi"]) <= hi_p}
        pi_100 = {i for i, p in enumerate(ev_in_100) if lo_p <= int(p["pitch_midi"]) <= hi_p}
        pi_250 = {i for i, p in enumerate(ev_in_250) if lo_p <= int(p["pitch_midi"]) <= hi_p}
        tp50_r, pr50_r, ng_r, f50_r = _bucket_f1_from_pairs(gi_s, pi_50, pairs_50)
        _, _, _, f100_r = _bucket_f1_from_pairs(gi_s, pi_100, pairs_100)
        tp250_r, _, _, f250_r = _bucket_f1_from_pairs(gi_s, pi_250, pairs_250)
        _, _, _, foff_r = _bucket_f1_from_pairs(gi_s, pi_50, pairs_off)
        gt_sub = [gt_in[i] for i in sorted(gi_s)]
        ev_sub = [ev_in[i] for i in sorted(pi_50)]
        fr_r = float(b1_m._score_frame_grid_100ms(e2g(ev_sub, dur_s), gt_sub, hop_s=0.10).get("frame_f1", 0.0)) if (gt_sub or ev_sub) else None
        reg_stats[rk] = {
            "has_gt": len(gi_s) > 0, "m50": f50_r, "m100": f100_r, "m250": f250_r,
            "off50": foff_r, "fr100": fr_r, "tp50": tp50_r, "tp250": tp250_r, "pred": pr50_r, "gt": ng_r,
        }

    dur_stats: Dict[str, Dict[str, Any]] = {}
    gi_by_d: Dict[str, Set[int]] = {dk: set() for dk in DUR_KEYS_4}
    for i, g in enumerate(gt_in):
        gi_by_d[_dur_bucket_ms((float(g["offset_s"]) - float(g["onset_s"])) * 1000.0)].add(i)
    pi50_by_d: Dict[str, Set[int]] = {dk: set() for dk in DUR_KEYS_4}
    for i, p in enumerate(ev_in):
        pi50_by_d[_dur_bucket_ms((float(p["offset_s"]) - float(p["onset_s"])) * 1000.0)].add(i)
    pi100_by_d: Dict[str, Set[int]] = {dk: set() for dk in DUR_KEYS_4}
    for i, p in enumerate(ev_in_100):
        pi100_by_d[_dur_bucket_ms((float(p["offset_s"]) - float(p["onset_s"])) * 1000.0)].add(i)
    pi250_by_d: Dict[str, Set[int]] = {dk: set() for dk in DUR_KEYS_4}
    for i, p in enumerate(ev_in_250):
        pi250_by_d[_dur_bucket_ms((float(p["offset_s"]) - float(p["onset_s"])) * 1000.0)].add(i)
    matched50_map = {gi: pi for gi, pi in pairs_50}
    matched50_pset = set(matched50_map.values())
    for dk in DUR_KEYS_4:
        gi_s = gi_by_d[dk]
        tp50_d, pr50_d, ng_d, f50_d = _bucket_f1_from_pairs(gi_s, pi50_by_d[dk], pairs_50)
        _, _, _, f100_d = _bucket_f1_from_pairs(gi_s, pi100_by_d[dk], pairs_100)
        tp250_d, _, _, f250_d = _bucket_f1_from_pairs(gi_s, pi250_by_d[dk], pairs_250)
        _, _, _, foff_d = _bucket_f1_from_pairs(gi_s, pi50_by_d[dk], pairs_off)
        gt_sub = [gt_in[i] for i in sorted(gi_s)]
        ev_sub_idxs = sorted({matched50_map[gi] for gi in gi_s if gi in matched50_map} | (pi50_by_d[dk] - matched50_pset))
        ev_sub = [ev_in[i] for i in ev_sub_idxs]
        fr_d = float(b1_m._score_frame_grid_100ms(e2g(ev_sub, dur_s), gt_sub, hop_s=0.10).get("frame_f1", 0.0)) if (gt_sub or ev_sub) else None
        dur_stats[dk] = {
            "has_gt": len(gi_s) > 0, "m50": f50_d, "m100": f100_d, "m250": f250_d,
            "off50": foff_d, "fr100": fr_d, "tp50": tp50_d, "tp250": tp250_d, "pred": pr50_d, "gt": ng_d,
        }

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
        "m250_raw_f": float(m250["f1"]),
        "off50_raw_f": float(off50["f1"]),
        "fr100_raw_f": float(fr_s.get("frame_f1", 0.0)),
        "tp50": int(m50["tp"]),
        "n_pred": int(n_pred),
        "n_gt": int(n_gt),
        "density": float(n_pred) / max(float(n_gt), 1.0),
        "track_f1_snd": float(det_s["track_f1"]),
        "id_switches_snd": int(det_s["id_switches"]),
        "mean_pred_poly": pm_mean,
        "max_pred_poly": pm_max,
        "frac_pred_ge8": pm_ge8,
        "reg_stats": reg_stats,
        "dur_stats": dur_stats,
    }


def _agg_det_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def _m(k: str, nd: int = 4) -> Optional[float]:
        vs = [float(r[k]) for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), nd) if vs else None

    tp50 = int(sum(int(r["tp50"]) for r in rows))
    n_pr = int(sum(int(r["n_pred"]) for r in rows))
    n_gt = int(sum(int(r["n_gt"]) for r in rows))
    return {
        "m50_snd": _m("m50_raw_f", 4),
        "m50_snd_6dp": _m("m50_raw_f", 6),
        "m100_snd": _m("m100_raw_f", 4),
        "m250_snd": _m("m250_raw_f", 4),
        "off50_snd": _m("off50_raw_f", 4),
        "fr100_snd": _m("fr100_raw_f", 4),
        "total_tp50": tp50,
        "total_pred": n_pr,
        "total_gt": n_gt,
        "micro_r_snd": round(tp50 / max(n_gt, 1), 4),
        "micro_p_snd": round(tp50 / max(n_pr, 1), 4),
        "density_micro": round(n_pr / max(n_gt, 1), 4),
        "density_macro": _m("density", 4),
        "track_f1_snd": _m("track_f1_snd", 4),
        "id_switches_snd": int(sum(int(r["id_switches_snd"]) for r in rows)),
        "mean_pred_poly": _m("mean_pred_poly", 4),
        "max_pred_poly": int(max(int(r["max_pred_poly"]) for r in rows)),
        "frac_pred_ge8": _m("frac_pred_ge8", 4),
        "n": n,
    }


def _agg_det_strata(rows: Sequence[Mapping[str, Any]], field: str, keys: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for bk in keys:
        active_r = [r[field][bk] for r in rows if r[field][bk]["has_gt"]]
        all_r = [r[field][bk] for r in rows]
        tp50 = int(sum(int(x["tp50"]) for x in all_r))
        tp250 = int(sum(int(x["tp250"]) for x in all_r))
        pr = int(sum(int(x["pred"]) for x in all_r))
        gt = int(sum(int(x["gt"]) for x in all_r))
        fr_vs = [float(x["fr100"]) for x in active_r if x["fr100"] is not None]
        out[bk] = {
            "m50_snd": round(float(np.mean([x["m50"] for x in active_r])), 4) if active_r else 0.0,
            "m100_snd": round(float(np.mean([x["m100"] for x in active_r])), 4) if active_r else 0.0,
            "m250_snd": round(float(np.mean([x["m250"] for x in active_r])), 4) if active_r else 0.0,
            "off50_snd": round(float(np.mean([x["off50"] for x in active_r])), 4) if active_r else 0.0,
            "fr100_snd": round(float(np.mean(fr_vs)), 4) if fr_vs else 0.0,
            "total_tp50": tp50,
            "total_pred": pr,
            "total_gt": gt,
            "r50": round(tp50 / max(gt, 1), 4),
            "r250": round(tp250 / max(gt, 1), 4),
            "n_mixes": len(active_r),
        }
    return out


def _score_det_arm(
    arm: str, raw_a: Mapping[str, Mapping[str, Any]],
    items_g6: Sequence[Mapping[str, Any]], meta_g6: Mapping[str, Any],
    raw_to_pub: Mapping[str, str], cls_map: Dict[Tuple[str, int], str],
    dig_sil_ev: int, ev6: Any, mods: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, float]]]:
    ev_g04 = mods["ev_g04"]
    tb_rows: List[Dict[str, Any]] = []
    tb_raw_maps: Dict[str, Dict[str, float]] = {"m50_snd": {}, "off50_snd": {}, "fr100_snd": {}}

    tot_ov = tot_nonpos = tot_short = 0
    swap_max_diff = 0.0
    swap_diff_tot = 0
    diag_sums = {
        "n_proxy_cache_hits": 0, "n_proxy_calls": 0, "n_rep_cands_proposed": 0,
        "n_rep_admitted_calls": 0, "n_rep_admitted_keys": 0, "n_rep_admitted": 0,
        "n_r4_swell_triggers": 0, "n_r4_swell_admits": 0,
    }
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
        for dk in diag_sums:
            diag_sums[dk] += int(dg.get(dk, 0))
        if rk in SWAP_AUDIT_KEYS and arm in rec.get("swap_diffs_det", {}):
            swap_max_diff = max(swap_max_diff, float(rec["swap_diffs_det"][arm]))
            swap_diff_tot += int(rec["swap_cnts_det"][arm])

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
            row = _score_det_tb_item(suite, eid, float(it["dur_s"]), am, ms["gt"], evs, cls_map, ev6, mods)
            tb_rows.append(row)
            tb_raw_maps["m50_snd"][pk] = row["m50_raw_f"]
            tb_raw_maps["off50_snd"][pk] = row["off50_raw_f"]
            tb_raw_maps["fr100_snd"][pk] = row["fr100_raw_f"]

    sc_g6 = ev6._score_arm_g06(arm, raw_res_ev6, g6_only_items, meta_g6, None, None, cls_map, mods)
    prior_rows = [r for r in tb_rows if r["suite"] != "G06_TB"]
    g06_rows = [r for r in tb_rows if r["suite"] == "G06_TB"]
    assert len(tb_rows) == 60 and len(prior_rows) == 42 and len(g06_rows) == 18

    g06_agg = _agg_det_rows(g06_rows)
    p0_g6 = sc_g6["g06_tb_slices"]["all_18"]
    for fk_dst, fk_src in (
        ("m50_snd", "m50_snd"), ("m100_snd", "m100_snd"), ("m250_snd", "m250_snd"),
        ("fr100_snd", "fr100_snd"), ("off50_snd", "off50_snd"),
        ("total_tp50", "total_tp50_snd"), ("total_pred", "total_pred"), ("total_gt", "total_gt"),
        ("micro_r_snd", "micro_r_snd"), ("micro_p_snd", "micro_p_snd"),
        ("density_micro", "density_micro"), ("density_macro", "density_macro"),
        ("track_f1_snd", "track_f1_snd"), ("id_switches_snd", "id_switches_snd"),
    ):
        if fk_src in p0_g6:
            g06_agg[fk_dst] = p0_g6[fk_src]

    all_agg = _agg_det_rows(tb_rows)
    prior_agg = _agg_det_rows(prior_rows)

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
        sa = _agg_det_rows(g06_slice_pred[sk])
        p0s = sc_g6["g06_tb_slices"].get(sk, {})
        for fk_dst, fk_src in (
            ("m50_snd", "m50_snd"), ("m100_snd", "m100_snd"), ("m250_snd", "m250_snd"),
            ("fr100_snd", "fr100_snd"), ("off50_snd", "off50_snd"),
            ("total_tp50", "total_tp50_snd"), ("total_pred", "total_pred"), ("total_gt", "total_gt"),
        ):
            if fk_src in p0s:
                sa[fk_dst] = p0s[fk_src]
        g06_slices_out[sk] = sa

    by_suite: Dict[str, Any] = {}
    for ss in ("G01", "G02", "G03", "G04", "G05", "G06"):
        srows = [r for r in tb_rows if r["suite_short"] == ss]
        sagg = _agg_det_rows(srows) if ss != "G06" else g06_agg
        by_suite[ss] = {
            k: sagg[k] for k in ("m50_snd", "m100_snd", "m250_snd", "off50_snd", "fr100_snd", "total_tp50", "total_pred", "total_gt", "density_micro", "n")
        }

    tb_out: Dict[str, Any] = {
        "all_60": all_agg,
        "prior_42": prior_agg,
        "g06_18": g06_agg,
        "by_suite": by_suite,
        "g06_18_slices": g06_slices_out,
        "by_register": _agg_det_strata(tb_rows, "reg_stats", [rk for rk, _, _ in REG_BOUNDS_4]),
        "by_duration": _agg_det_strata(tb_rows, "dur_stats", DUR_KEYS_4),
    }

    ta_by_eid = {str(r["excerpt_id"]): r for r in sc_g6["g06_ta_all_rows"]}
    m706_tp = int(ta_by_eid["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]["m50_tp"])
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
    rest_d = sc_g6["g06_ta_rest"]
    r0_inv = sc_g6["r0_scale_inv_g06"]
    ev_r0_05 = raw_a[raw_to_pub[R0_SCALE_05X_KEY]]["events"][arm]
    ev_r0_20 = raw_a[raw_to_pub[R0_SCALE_20X_KEY]]["events"][arm]
    r0_eq, r0_max_d = _events_exact_equal(ev_r0_05, ev_r0_20, 0.0)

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
        "r0_scale_max_diff": float(r0_max_d),
        "r0_scale_events_identical": bool(r0_eq and r0_inv.get("events_identical", False)),
        "lr_swap_max_diff": float(swap_max_diff),
        "lr_swap_n_event_diffs": int(swap_diff_tot),
        "nonpos_dur": int(tot_nonpos),
        "same_pitch_overlaps": int(tot_ov),
        "short_lt_40ms": int(tot_short),
        "det_diag": diag_sums,
    }
    return tb_out, ctrl_out, tb_raw_maps


def _score_clust_mix(
    gt_snd: Sequence[Dict[str, Any]],
    pred_ev: Sequence[Dict[str, Any]],
    dg: Mapping[str, Any],
    ev6: Any,
    ev_s2: Any,
    suite: str,
) -> Dict[str, Any]:
    k_gt = len({str(n["track_id"]) for n in gt_snd})
    k_hat = int(dg.get("k_hat", len({str(e["track_id"]) for e in pred_ev})))
    ev_60 = ev6._filter_sub_a0_for_primary(gt_snd, pred_ev, tol_s=0.060)[0] if suite != "G01_TB" else list(pred_ev)
    det = ev_s2.score_track_detailed(gt_snd, ev_60, tol_s=0.060)
    is_deg, _ = ev6._is_deg_1x1_contingency(gt_snd, ev_60, tol_s=0.060)
    ari_v = float(det["ari"])
    tf1_v = float(det["track_f1"])
    return {
        "ari_snd": ari_v,
        "deg_ari_excl": None if is_deg else ari_v,
        "is_deg_1x1": bool(is_deg),
        "track_f1_snd": tf1_v,
        "id_switches_snd": int(det["id_switches"]),
        "k_hat": k_hat,
        "k_gt": k_gt,
        "exact_k": bool(k_hat == k_gt),
        "is_k1_collapse": bool(k_gt >= 2 and k_hat == 1),
    }


def _agg_clust_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    ari_m = round(float(np.mean([float(r["ari_snd"]) for r in rows])), 6)
    deg_vs = [float(r["deg_ari_excl"]) for r in rows if r["deg_ari_excl"] is not None]
    deg_m = round(float(np.mean(deg_vs)), 6) if deg_vs else None
    tf1_m = round(float(np.mean([float(r["track_f1_snd"]) for r in rows])), 6)
    ek_n = int(sum(1 for r in rows if r["exact_k"]))
    k1_n = int(sum(1 for r in rows if r["is_k1_collapse"]))
    return {
        "ari_snd": ari_m,
        "deg_ari_excl": deg_m,
        "deg_ari_excl_n": len(deg_vs),
        "track_f1_snd": tf1_m,
        "exact_k": ek_n,
        "exact_k_n": ek_n,
        "k1_collapse_count": k1_n,
        "n_k1_collapses": k1_n,
        "id_switches_snd": int(sum(int(r["id_switches_snd"]) for r in rows)),
        "mean_k_hat": round(float(np.mean([float(r["k_hat"]) for r in rows])), 4),
        "mean_k_gt": round(float(np.mean([float(r["k_gt"]) for r in rows])), 4),
        "n": n,
    }


def _score_clust_regime(
    arm: str,
    tb_items: Sequence[Mapping[str, Any]],
    meta_g6: Mapping[str, Any],
    raw_to_pub: Mapping[str, str],
    cls_map: Dict[Tuple[str, int], str],
    ev_by_pk: Mapping[str, Sequence[Dict[str, Any]]],
    dg_by_pk: Mapping[str, Mapping[str, Any]],
    ev6: Any,
    ev_s2: Any,
    include_per_mix: bool = False,
    fk_dg_by_pk: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, float]]:
    rows: List[Dict[str, Any]] = []
    ari_map: Dict[str, float] = {}
    tf1_map: Dict[str, float] = {}
    per_mix: Dict[str, Any] = {}
    oracle_k_collapses = 0

    for it in tb_items:
        rk = str(it["key"])
        suite = str(it["suite"])
        eid = str(it["eid"])
        pk = raw_to_pub[rk]
        ms = meta_g6[rk]
        am = ms.get("am", {}) if isinstance(ms.get("am"), dict) else {}
        gt_snd = _gt_snd_for_tb(suite, eid, ms["gt"], cls_map, ev6)
        r = _score_clust_mix(gt_snd, ev_by_pk[pk], dg_by_pk[pk], ev6, ev_s2, suite)
        r["suite"] = suite
        r["pub_key"] = pk
        r["n_tracks"] = int(am.get("n_tracks", 0)) if am else 0
        r["env"] = am.get("env") if am else None
        r["is_crisp_release"] = am.get("is_crisp_release") if am else None
        r["is_tight_pan"] = am.get("is_tight_pan") if am else None
        rows.append(r)
        ari_map[pk] = float(r["ari_snd"])
        tf1_map[pk] = float(r["track_f1_snd"])
        if include_per_mix:
            per_mix[pk] = {
                "ari_snd": round(float(r["ari_snd"]), 6),
                "deg_ari_excl": round(float(r["deg_ari_excl"]), 6) if r["deg_ari_excl"] is not None else None,
                "track_f1_snd": round(float(r["track_f1_snd"]), 6),
                "k_hat": int(r["k_hat"]),
                "k_gt": int(r["k_gt"]),
                "exact_k": bool(r["exact_k"]),
                "is_deg_1x1": bool(r["is_deg_1x1"]),
                "id_switches_snd": int(r["id_switches_snd"]),
            }
        if fk_dg_by_pk is not None and pk in fk_dg_by_pk:
            fk_dg = fk_dg_by_pk[pk]
            k_gt = int(r["k_gt"])
            if k_gt >= 1 and int(fk_dg.get("m_nodes", 0)) >= k_gt and int(fk_dg.get("k_hat", 0)) != k_gt:
                oracle_k_collapses += 1

    prior_rows = [r for r in rows if r["suite"] != "G06_TB"]
    g06_rows = [r for r in rows if r["suite"] == "G06_TB"]
    assert len(rows) == 60 and len(prior_rows) == 42 and len(g06_rows) == 18

    g06_slices_src: Dict[str, List[Dict[str, Any]]] = {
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
    out: Dict[str, Any] = {
        "all_60": _agg_clust_rows(rows),
        "prior_42": _agg_clust_rows(prior_rows),
        "g06_18": _agg_clust_rows(g06_rows),
        "g06_18_slices": {sk: _agg_clust_rows(g06_slices_src[sk]) for sk in G06_18_SLICE_KEYS},
    }
    if include_per_mix:
        out["per_mix"] = per_mix
    if fk_dg_by_pk is not None:
        out["oracle_k_collapses"] = int(oracle_k_collapses)
    return out, ari_map, tf1_map


def _compute_sc_register_macro_f1(
    pred_by_mid: Mapping[str, Sequence[Sequence[int]]],
    meta_s1: Mapping[str, Any],
    tb_mids: Sequence[str],
) -> Dict[str, float]:
    """Per-register macro F1 over TB mixes having `tp + fp + fn > 0` in that register."""
    f1s_by_reg: Dict[str, List[float]] = {rk: [] for rk, _, _ in REG_BOUNDS_4}
    for mid in tb_mids:
        mm = meta_s1[mid]
        notes = mm["notes"]
        preds = pred_by_mid[mid]
        tp_r = {rk: 0 for rk, _, _ in REG_BOUNDS_4}
        fp_r = {rk: 0 for rk, _, _ in REG_BOUNDS_4}
        fn_r = {rk: 0 for rk, _, _ in REG_BOUNDS_4}
        for ci, tc in enumerate(mm["clusters"]):
            tcf = float(tc)
            act = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
            gs = {int(n["pitch_snd"]) for n in act if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            ps = {int(x) for x in preds[ci] if MIDI_LO_88 <= int(x) <= MIDI_HI_97}
            for k in (gs | ps):
                rk = _reg_bucket_pitch(k)
                if rk is None:
                    continue
                if k in gs and k in ps:
                    tp_r[rk] += 1
                elif k in ps:
                    fp_r[rk] += 1
                else:
                    fn_r[rk] += 1
        for rk, _, _ in REG_BOUNDS_4:
            if (tp_r[rk] + fp_r[rk] + fn_r[rk]) > 0:
                p_v = tp_r[rk] / max(tp_r[rk] + fp_r[rk], 1)
                r_v = tp_r[rk] / max(tp_r[rk] + fn_r[rk], 1)
                f1s_by_reg[rk].append((2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0)
    return {rk: round(float(np.mean(vs)), 4) if vs else 0.0 for rk, vs in f1s_by_reg.items()}


def _score_sc_pred_map_compact(
    pred_by_mid: Mapping[str, Sequence[Sequence[int]]],
    meta_s1: Mapping[str, Any], tb_mids: Sequence[str], sc_mids: Sequence[str],
) -> Dict[str, Any]:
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
        "g01_sc_n": len(sc_bad),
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


def _compute_s3_g1_by_offset(
    raw_b_by_mid: Mapping[str, Mapping[str, Any]],
    meta_s1: Mapping[str, Any],
    tb_mids: Sequence[str],
) -> Dict[str, Any]:
    """Per-offset (`34 / 36 / 38`) `S3-G1` `tp_delta, fp_delta, tp_loss, fp_red` on `all_60, mid_72_83, high_84_108`."""
    out: Dict[str, Any] = {}
    for off_v in (34, 36, 38):
        scopes = {
            "all_60": [0, 0],
            "mid_72_83": [0, 0],
            "high_84_108": [0, 0],
        }
        for mid in tb_mids:
            mm = meta_s1[mid]
            notes = mm["notes"]
            pred_rc2 = raw_b_by_mid[mid]["pred"]["S2-RC2"]
            vetoed_frames = raw_b_by_mid[mid]["g1_vetoed_by_off_frames"][off_v]
            for ci, tc in enumerate(mm["clusters"]):
                tcf = float(tc)
                act = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
                gs = {int(n["pitch_snd"]) for n in act if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
                rc2_set = {int(x) for x in pred_rc2[ci] if MIDI_LO_88 <= int(x) <= MIDI_HI_97}
                v_ks = {int(x) for x in vetoed_frames[ci]} & rc2_set
                for k in v_ks:
                    is_tp = k in gs
                    idx_c = 0 if is_tp else 1
                    scopes["all_60"][idx_c] -= 1
                    if 72 <= k <= 83:
                        scopes["mid_72_83"][idx_c] -= 1
                    elif 84 <= k <= 108:
                        scopes["high_84_108"][idx_c] -= 1
        out[str(off_v)] = {
            sc_k: {
                "tp_delta": int(v[0]),
                "fp_delta": int(v[1]),
                "tp_loss": int(max(0, -v[0])),
                "fp_red": int(max(0, -v[1])),
            }
            for sc_k, v in scopes.items()
        }
    return out


def _project_sc_tb(
    raw_tb: Mapping[str, Any],
    reg_macro_f1: Mapping[str, float],
) -> Dict[str, Any]:
    sp_keys = ("macro_f1", "macro_f1_6dp", "micro_f1", "micro_p", "micro_r", "oct_f1_21_108", "oct_f1_12_108", "tp", "fp", "fn", "n", "n_pred")
    reg_out: Dict[str, Any] = {}
    for rk, _, _ in REG_BOUNDS_4:
        d = dict(raw_tb["register"][rk])
        d["macro_f1"] = float(reg_macro_f1[rk])
        reg_out[rk] = d
    return {
        "all_60": {k: raw_tb["all_60"][k] for k in sp_keys},
        "prior_42": {k: raw_tb["prior_42"][k] for k in sp_keys},
        "g06_18": {k: raw_tb["g06_18"][k] for k in sp_keys},
        "register": reg_out,
        "n_sub_a0_unmatched_fp": int(raw_tb["n_sub_a0_unmatched_fp"]),
        "n_sub_a0_shadow_hits": int(raw_tb["n_sub_a0_shadow_hits"]),
    }


def _project_sc_ctrl(
    raw_c: Mapping[str, Any], r0_val: float, r0_nd: int, sw_val: float, sw_nd: int,
) -> Dict[str, Any]:
    gsc = raw_c["g01_sync_ctrl"]
    m9 = raw_c["m9_11"]
    fp18 = int(gsc["fp_cnt_18"])
    return {
        "digital_silence_rest_fp": int(raw_c["digital_silence_rest_fp"]),
        "digital_silence_manifest_rest_fp": int(raw_c["digital_silence_manifest_rest_fp"]),
        "r0_03_04_reverb_tail_rest_fp": int(raw_c["r0_03_04_reverb_tail_rest_fp"]),
        "r0_03_04_sub_a0_rest_fp": int(raw_c["r0_03_04_sub_a0_rest_fp"]),
        "oct_ctrl_3_frames": int(raw_c["oct_ctrl_3_frames"]),
        "m8_06_p12_19_24": int(raw_c["m8_06_p12_19_24"]),
        "m9_10_p12_19_24": int(raw_c["m9_10_p12_19_24"]),
        "m9_12_p12_19_24": int(raw_c["m9_12_p12_19_24"]),
        "max_m806_m912": int(raw_c["max_m806_m912"]),
        "g01_sync_ctrl": {
            "fp_cnt_18": fp18,
            "fp_cnt_a5_4": int(gsc["fp_cnt_a5_4"]),
            "bad_prefixes": sorted(_prefix2(x) for x in gsc["bad_ids"]),
        },
        "g01_sc_fp_cnt_18": fp18,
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
    return {
        "exact": bool(len(diffs) == 0),
        "anchor": dict(anchor),
        "got": {k: got.get(k) for k in anchor},
        "diffs": diffs,
    }


# =============================================================================
# 6. Mandatory `--selftest` (`ST-1..ST-8`, `0` Real Audio, `0` Writes)
# =============================================================================
def _selftest_spawn_worker(wid: int, work_q: Any, out_q: Any) -> None:
    """Real Windows `spawn` `3`-phase worker for `ST-4` (verifies `allow_public_receipts=False` + straggler IPC)."""
    try:
        assert __debug__, "ST-4 worker must NOT run with -O!"
        install_audit_guard(f"ST4_W{wid}", allow_public_receipts=False)
        # Verify worker hook actually blocks BOTH blind paths AND public seal receipts
        blocked_ok = 0
        for p_bad in ("/x/blind_v6/a.wav", "/x/benchmarks/g06/tier_a_g06_blind_seal_receipt.json"):
            try:
                os.stat(p_bad)
            except PermissionError:
                blocked_ok += 1
        assert blocked_ok == 2, f"Worker audit hook missed block: {blocked_ok}/2"
        out_q.put(("INIT", wid, float(blocked_ok)))
        while True:
            job = work_q.get()
            if job is None:
                break
            _assert_job_allowlisted(job)
            ph = str(job["phase"])
            if bool(job.get("est_cost", 0.0)) and float(job["est_cost"]) > 5.0:
                time.sleep(0.12)
            out_q.put((f"ITEM_{ph}", wid, str(job["pub_key"]), {"opaque_idx": int(job["opaque_idx"]), "wid": wid}))
        out_q.put(("DONE", wid, 0.0, 0))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), 1))


def _mk_synth_tone(t: np.ndarray, sr: int, f0: float, nh: int = 8, roll: float = 1.1, ph: float = 0.0) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    for h in range(1, nh + 1):
        if h * f0 >= 0.48 * sr:
            break
        out += (1.0 / (float(h) ** roll)) * np.sin(2.0 * math.pi * h * f0 * t + ph * h)
    return out


def _make_bloch6_base_fit(k_lo: int, pol_lo: np.ndarray, p_val: float, cal: Mapping[str, Any], N_B: int) -> Dict[str, Any]:
    """Synthetic `fit_base` for `E98-G1` `ST-3` collided-octave KL-MM tests."""
    A_k = cal["A_k"]
    a_lo = np.ones(A_k[k_lo].shape[1], dtype=np.float64)
    a_lo = a_lo / max(float(np.sum(A_k[k_lo][:, 0])), 1e-12)
    g_2b = np.ones(2 * N_B, dtype=np.float64)
    raw_b = np.maximum(np.matmul(A_k[k_lo], a_lo), 0.0)[:N_B]
    s_b = max(float(np.sum(raw_b)), 1e-12)
    a_lo = a_lo * (p_val / s_b)
    return {
        "g_2b": g_2b,
        "a_by_k": {k_lo: a_lo},
        "pol6_by_k": {k_lo: np.asarray(pol_lo, dtype=np.float64).copy()},
    }


def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest MUST NOT run with -O!"
    t0 = time.perf_counter()
    s3d = br / "studies/G06_S3_attribution_clustering"
    run_dir_existed = (s3d / "run_s3a").exists()
    board_p = br.parents[1] / "coordination/board.json"
    board_sha_pre = sha256_file(board_p) if board_p.is_file() else None

    # ---- ST-8 (Part A): Custody, AST, LF, `at=0`, `5`-tree `__pycache__`, `>= 90` disjoint SHAs, `11` neg seals, dual hooks ----
    for mp_p in (self_p, s3d / "g06_s3a_det_arms.py", s3d / "g06_s3a_clust_sc.py"):
        raw = mp_p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"ST-8 LF fail: {mp_p.name}"
        assert b"\x40" not in raw, f"ST-8 literal at-sign in {mp_p.name}"
        txt = raw.decode("utf-8")
        lo = txt.lower()
        for tok in _FORB_SUBSTRS + (_FORB_KEY_SL,):
            assert tok not in lo, f"ST-8 forbidden token {tok!r} in {mp_p.name}"
        tr = ast.parse(txt)
        te = [
            n.lineno for i, n in enumerate(tr.body)
            if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
        ]
        assert te == [], f"ST-8 top-level expr in {mp_p.name}: {te}"
    _assert_no_pycache_5trees(br)

    self_src = self_p.read_text(encoding="utf-8")
    main_src = self_src[self_src.index("\ndef main()"):]
    assert main_src.index("out_res.mkdir(parents=True, exist_ok=True)") > main_src.index("board.json cpu slot already occupied")

    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    for k, exp in exp_shas.items():
        got = sha256_file(tracked[k])
        assert got == exp, f"ST-8 SHA mismatch on {k}: {got} != {exp}"
    assert sha256_file(tracked["g06_s3a_det_arms"]) == DET_ARMS_SHA, "ST-8 det_arms SHA drift!"
    assert sha256_file(tracked["g06_s3a_clust_sc"]) == CLUST_SC_SHA, "ST-8 clust_sc SHA drift!"
    bd_st = _partition_sha_breakdown(list(tracked.keys()), set())
    assert sum(bd_st.values()) == len(tracked) == 92 and len(tracked) >= 90 and bd_st["self_and_modules"] == 3 and bd_st["seals"] == 16 and bd_st["manifests"] == 4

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
        ("open", ("/x/coordination/board.json", "rb")),
    ):
        try:
            hk_w(ev, arg)
            raise RuntimeError(f"Hook missed {ev} {arg}")
        except PermissionError:
            pass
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
    for bad_od in (br / "studies/G06_S2_dual_clock/run_x", s3d / "blind_out", s3d):
        try:
            _validate_out_dir(br, bad_od)
            raise RuntimeError(f"Bad out-dir accepted: {bad_od}")
        except ValueError:
            pass
    for bad_job in (
        {"phase": "A", "eid": "leak"},
        {"phase": "C", "eval_spans": [{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.5, "track_id": "t1"}]},
    ):
        try:
            _assert_job_allowlisted(bad_job)
            raise RuntimeError(f"Bad job accepted: {bad_job}")
        except AssertionError:
            pass

    # Load frozen dependencies & new S3a modules
    ev4 = load_mod("eval_g04_dev_st", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"])
    ev1 = load_mod("eval_g06_s1_st", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
    fe = load_mod("g06_s1_frontend_st", tracked["g06_s1_frontend"], exp_shas["g06_s1_frontend"])
    sv = load_mod("g06_s1_solvers_st", tracked["g06_s1_solvers"], exp_shas["g06_s1_solvers"])
    fr = load_mod("g06_s1r_frontend_st", tracked["g06_s1r_frontend"], exp_shas["g06_s1r_frontend"])
    srm = load_mod("g06_s1r_solvers_st", tracked["g06_s1r_solvers"], exp_shas["g06_s1r_solvers"])
    rcg = load_mod("g06_s2_rc_gates_st", tracked["g06_s2_rc_gates"], exp_shas["g06_s2_rc_gates"])
    obs_g5s3 = load_mod("g05_s3_st", tracked["G05_S3"], exp_shas["G05_S3"])
    det_m = load_mod("g06_s3a_det_arms_st", tracked["g06_s3a_det_arms"], DET_ARMS_SHA)
    clsc = load_mod("g06_s3a_clust_sc_st", tracked["g06_s3a_clust_sc"], CLUST_SC_SHA)

    cal_pack, s3_par, par_full, par_b = _build_cal_pack(br, obs_g5s3, ev6)
    b1_m, s1b_m, s2b_m, s3b_m, g04_s3 = par_full["b1"], par_full["s1b"], par_full["s2b"], par_full["s3b"], par_full["g04_s3"]
    fs_ref = float(b1_m.FS_REF)
    n_b = int(b1_m.N_B)
    centers_hz = np.asarray(b1_m.S3_CENTERS, dtype=np.float64)
    s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(g04_s3, s3_par)
    f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
    b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)
    cfgs_b = (s2_c, f3_c)

    banks_by_sr: Dict[int, Dict[str, Any]] = {}
    for sr in (44100, 48000):
        b1_b = par_full["s3a"].MultiResParsevalBankS3(sr=sr)
        s3_b = fr.S3SCMMatchedBank(sr=sr, b1_mod=b1_m, b1_bank=b1_b, fe_mod=fe)
        banks_by_sr[sr] = {
            "b1": b1_b, "s3_bank": s3_b,
            "geom": sv.CombGeometry(sr=sr, bank10=s3_b),
            "span_bank": rcg.MatchedWindowSpanBank(s3_b, fr, fe, sv),
        }
    b1_48 = banks_by_sr[48000]["b1"]
    cal48 = cal_pack["cal48_g4"]
    sr = 48000

    # ---- ST-1: `c^0` (`0.5x/2.0x`) & `L <-> R` swap invariance across `S3a-Det`, `S3a-Clust`, `S3a-SC` (incl. isotropic `C_dom`) ----
    dur = 1.6
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / float(sr)
    env = np.clip((t - 0.10) / 0.015, 0.0, 1.0) * np.clip((1.10 - t) / 0.08, 0.0, 1.0)
    s48 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(48)), 7, 1.1) * env
    s55 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(55)), 7, 1.1, 0.4) * env
    s64 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(64)), 6, 1.2, 0.8) * env
    w = np.column_stack([0.8 * s48 + 0.5 * s55 + 0.25 * s64, 0.3 * s48 + 0.5 * s55 + 0.85 * s64]) * (0.10 * fs_ref)
    w_05, w_20, w_sw = 0.5 * w, 2.0 * w, w[:, ::-1].copy()
    fe_05 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_05, hop_s=0.020)
    fe10_05 = s3b_m.extract_10ms_stereo_front_end(b1_48, w_05, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_20 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_20, hop_s=0.020)
    fe10_20 = s3b_m.extract_10ms_stereo_front_end(b1_48, w_20, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    fe_sw = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_sw, hop_s=0.020)
    fe10_sw = s3b_m.extract_10ms_stereo_front_end(b1_48, w_sw, b1_m._bloch6_from_z, n_b, hop_s=0.010)

    # `S3a-0` verbatim & compiled parity vs frozen `g04_s3`
    ev_b3_ref, _, _ = g04_s3.run_g04s3_track(w, b1_48, cal48, s2_c, s3b_c, g4_c, s3_c, parents=s3_par, return_grid=False)
    ev_s3a0_dir, _, _ = det_m.run_g06s3a_track(w, b1_48, cal48, "S3a-0", s3_par, par_full, ev6, b3_cfgs=b3_cfgs)
    ev_s3a0_cmp, _, _ = det_m.run_g06s3a_track(w, b1_48, cal48, "S3a-0", s3_par, par_full, ev6, b3_cfgs=b3_cfgs, use_compiled_for_default=True)
    assert _events_exact_equal(ev_b3_ref, ev_s3a0_dir, 0.0)[0] and _events_exact_equal(ev_b3_ref, ev_s3a0_cmp, 0.0)[0]

    for a in det_m.ALL_DET_ARMS:
        e05, _, _ = det_m.run_g06s3a_track_clustered(w_05, b1_48, cal48, fe_05, fe10_05, a, True, s3_par, par_full, ev6, b3_cfgs=b3_cfgs)
        e20, _, _ = det_m.run_g06s3a_track_clustered(w_20, b1_48, cal48, fe_20, fe10_20, a, True, s3_par, par_full, ev6, b3_cfgs=b3_cfgs)
        esw, _, _ = det_m.run_g06s3a_track_clustered(w_sw, b1_48, cal48, fe_sw, fe10_sw, a, True, s3_par, par_full, ev6, b3_cfgs=b3_cfgs)
        assert _events_exact_equal(e05, e20, 0.0)[0], f"ST-1 Det scale diff on {a}"
        assert _events_exact_equal(e05, esw, 0.0)[0], f"ST-1 Det L<->R diff on {a}"

    # Isotropic degenerate `C_dom` tie & collinear pooled isotropic fallback (`[M-S3a-P-R2-N1]`)
    l1_i, l2_i, u_i, up_i = det_m.eig2x2_principal(1.0, 1.0, 0.0j, 1e-12)
    assert u_i is None and up_i is None and abs(l1_i - 1.0) < 1e-12 and abs(l2_i - 1.0) < 1e-12
    assert det_m.norm_pol6_checked(np.zeros(6), 1e-12) is None

    # `S3a-Clust` `0.5x/2.0x` and `L <-> R` `ARI == 1.0`
    unlbl_st1 = _strip_unlabeled(ev_b3_ref)
    cl_05, _ = clsc.run_all_clust_arms_for_events(unlbl_st1, cal48, centers_hz, fe_05, s2b_m)
    cl_20, _ = clsc.run_all_clust_arms_for_events(unlbl_st1, cal48, centers_hz, fe_20, s2b_m)
    cl_sw, _ = clsc.run_all_clust_arms_for_events(unlbl_st1, cal48, centers_hz, fe_sw, s2b_m)
    for ca in clsc.ALL_CLUST_ARMS:
        assert _clust_partition_ari(cl_05[ca], cl_20[ca]) == 1.0, f"ST-1 Clust scale ARI!=1 on {ca}"
        assert _clust_partition_ari(cl_05[ca], cl_sw[ca]) == 1.0, f"ST-1 Clust swap ARI!=1 on {ca}"
        assert _max_event_metric_delta(unlbl_st1, cl_05[ca]) == 0.0, f"ST-1 Clust event drift on {ca}"

    # `S3a-SC` `0.5x/2.0x` & `L <-> R` (`<= 1e-12` scale, `0` set diffs)
    rb_05 = _eval_wav_track_sc(w_05, sr, dur, [0.10], [], False, banks_by_sr[sr], cal48, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc)
    rb_20 = _eval_wav_track_sc(w_20, sr, dur, [0.10], [], False, banks_by_sr[sr], cal48, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc)
    rb_sw = _eval_wav_track_sc(w_sw, sr, dur, [0.10], [], False, banks_by_sr[sr], cal48, cfgs_b, par_b, ev4, fe, sv, fr, srm, rcg, clsc)
    for sa in clsc.ALL_SC_ARMS:
        assert float(np.max(np.abs(rb_05["scores"][sa] - rb_20["scores"][sa]))) <= 1e-12, f"ST-1 SC scale {sa}"
        assert np.array_equal(rb_05["scores"][sa] > 0.0, rb_sw["scores"][sa] > 0.0), f"ST-1 SC swap {sa}"

    # Wide-dynamic-range (`1e-4x / 1e+4x`) `S3a-R3` `c^0` homogeneity (`[A-S3a-C-B1]`) & quiet `-50 dB` `S3-C3` `c^0` (`[M-S3a-R-B1]`)
    v6_wdr = np.hstack([fe_05["V6_tot"][10], np.full((6, n_b), 1e-4 * float(np.mean(fe_05["V6_tot"][10, 0] + fe_05["V6_tot"][10, 1])))])
    p_z1 = np.full((88, 12), -60.0); t_z1 = np.zeros((88, 12)); fp_z1 = np.array([float(b1_m.midi_to_hz(21 + i)) for i in range(88)])
    vr3_lo, _, _ = det_m.compute_s3a_r3_view_and_cands(v6_wdr * 1e-8, [48], p_z1, t_z1, fp_z1, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    vr3_hi, _, _ = det_m.compute_s3a_r3_view_and_cands(v6_wdr * 1e+8, [48], p_z1, t_z1, fp_z1, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    vr3_rel = float(np.max(np.abs((vr3_hi * 1e-8) - (vr3_lo * 1e+8)))) / max(float(np.max(vr3_hi * 1e-8)), 1e-30)
    assert vr3_rel < 1e-12, f"ST-1 S3a-R3 wide-range c^0 violation: {vr3_rel}"
    fe_q05 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w * 1e-3, hop_s=0.020)
    fe_q20 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w * 4e-3, hop_s=0.020)
    c3_q05 = clsc.extract_event_features_s3a(unlbl_st1, cal48, centers_hz, fe_q05, s2b_m, use_unmix=False, compute_c3_cues=True)
    c3_q20 = clsc.extract_event_features_s3a(unlbl_st1, cal48, centers_hz, fe_q20, s2b_m, use_unmix=False, compute_c3_cues=True)
    assert float(np.max(np.abs(c3_q05["c3_raw"] - c3_q20["c3_raw"]))) <= 1e-12, "ST-1 quiet -50 dB S3-C3 c^0 violation!"
    print("[PASS 1] ST-1: c^0 (0.5x/2.0x, 1e+/-4x R3, -50dB C3) & L<->R invariance exact across S3a-Det, S3a-Clust, S3a-SC, isotropic C_dom")

    # ---- ST-2: `S3a-R1` rank-1 zero-leak & `2`-masker `diag(1,1)` abstain; `S3a-R2` PSD `C_pre`, decay zero-leak & `V6_tot == v6_p`; `S3a-R4` decay zero-leak & `t < 10` ----
    key_h_band = cal48["key_h_band"]
    # `S3a-R1` rank-1 single source (hard-L `k = 48`) -> exact `0` residual on all bands of `48`
    b_48 = [int(b) for b in key_h_band[48 - 21, :9] if int(b) >= 0]
    ll_1 = np.full(n_b, 1e-6); rr_1 = np.full(n_b, 1e-6); lr_1 = np.zeros(n_b, dtype=np.complex128)
    ll_1[b_48] = 100.0; rr_1[b_48] = 0.0; lr_1[b_48] = 0.0
    v6_r1_one = np.hstack([det_m.cov_to_bloch6(ll_1, rr_1, lr_1), det_m.cov_to_bloch6(np.full(n_b, 1e-5), np.full(n_b, 1e-5), np.zeros(n_b, dtype=np.complex128))])
    p_raw_z = np.full((88, 12), -60.0); tb_z = np.full((88, 12), 0.0); fpk_z = np.array([float(b1_m.midi_to_hz(21 + i)) for i in range(88)])
    vv1, _, cands1 = det_m.compute_s3a_r1_view_and_cands(v6_r1_one, [48], p_raw_z, tb_z, fpk_z, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    assert float(np.max(vv1[0, b_48] + vv1[1, b_48])) <= 1e-10 and len(cands1) == 0, "ST-2 R1 rank-1 leaked!"
    # `S3a-R1` `diag(1, 1)` `2`-masker abstain (`k = 48` hard-L + `k = 60` hard-R collide on `60`'s bands)
    b_60 = [int(b) for b in key_h_band[60 - 21, :9] if int(b) >= 0]
    ll_2 = np.full(n_b, 1e-6); rr_2 = np.full(n_b, 1e-6); lr_2 = np.zeros(n_b, dtype=np.complex128)
    ll_2[b_48] += 100.0; rr_2[b_60] += 100.0
    v6_r1_two = np.hstack([det_m.cov_to_bloch6(ll_2, rr_2, lr_2), det_m.cov_to_bloch6(np.full(n_b, 1e-5), np.full(n_b, 1e-5), np.zeros(n_b, dtype=np.complex128))])
    vv2, _, _ = det_m.compute_s3a_r1_view_and_cands(v6_r1_two, [48, 60], p_raw_z, tb_z, fpk_z, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    coll_48_60 = sorted(set(b_48) & set(b_60))
    assert float(np.max(vv2[0, coll_48_60] + vv2[1, coll_48_60])) == 0.0, "ST-2 R1 2-masker did not abstain!"

    # `S3a-R2`: guaranteed PSD `C_pre` + decay-tail `gamma = 0.80 <= 0.85` yields exact `Delta_+ C == 0`
    v6_pre = np.stack([
        det_m.cov_to_bloch6(np.full(n_b, 50.0), np.full(n_b, 30.0), np.full(n_b, 20.0 + 10.0j)),
        det_m.cov_to_bloch6(np.full(n_b, 30.0), np.full(n_b, 50.0), np.full(n_b, -15.0 + 12.0j)),
        det_m.cov_to_bloch6(np.full(n_b, 40.0), np.full(n_b, 40.0), np.full(n_b, 5.0 - 20.0j)),
    ], axis=0)
    pre_mean_ll, pre_mean_rr, pre_mean_lr = det_m.bloch6_to_cov(np.mean(v6_pre, axis=0))
    assert float(np.min(pre_mean_ll * pre_mean_rr - np.abs(pre_mean_lr) ** 2)) >= -1e-12, "ST-2 R2 C_pre non-PSD!"
    v6_dec_post = np.hstack([0.80 * np.mean(v6_pre, axis=0), det_m.cov_to_bloch6(np.full(n_b, 1e-4), np.full(n_b, 1e-4), np.zeros(n_b, dtype=np.complex128))])
    vv_dec, _, cands_dec = det_m.compute_s3a_r2_view_and_cands(v6_dec_post, 5, v6_pre, [48], p_raw_z, tb_z, fpk_z, cal48, b1_m, g04_s3)
    assert float(np.max(np.abs(vv_dec))) == 0.0 and len(cands_dec) == 0, "ST-2 R2 decay tail leaked!"
    # `V6_tot` vs `v6_p` unit-scale parity on steady tone
    t_u = np.arange(sr, dtype=np.float64) / float(sr)
    sg_u = _mk_synth_tone(t_u, sr, float(b1_m.midi_to_hz(60)), 5, 1.0) * (0.10 * fs_ref)
    w_u = np.column_stack([0.8 * sg_u, 0.4 * sg_u])
    fe_u = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_u, hop_s=0.020)
    t_mid = 25
    c_mid = np.array([int(round(float(fe_u["times"][t_mid]) * sr))], dtype=np.int64)
    v_mr_mid = b1_48.extract(w_u, centers_samp=c_mid)["V_mr"][0, :, :n_b]
    rel_u = float(np.max(np.abs(fe_u["V6_tot"][t_mid] - v_mr_mid))) / max(float(np.max(v_mr_mid)), 1e-30)
    assert rel_u < 1e-12, f"ST-2 V6_tot vs v6_p scale mismatch: {rel_u}"

    # `S3a-R4`: `t < 10` safety + decay tail yields `0` triggers
    T_d = 30
    P_dec = np.power(0.85, np.arange(T_d, dtype=np.float64))[:, None] * np.ones((1, n_b))
    P_bg_d = np.full((T_d, n_b), 1e-6)
    V6_dec = np.zeros((T_d, 6, n_b)); V6_dec[:, 0] = 0.5 * P_dec; V6_dec[:, 1] = 0.5 * P_dec
    for tt_s in (0, 4, 9, 15, 25):
        sw_tr = det_m.detect_s3a_r4_swell_keys(tt_s, P_dec, P_bg_d, V6_dec, np.max(P_dec, axis=1), np.zeros(T_d), 1e-12, centers_hz, key_h_band, set(), {})
        assert sw_tr == [], f"ST-2 R4 fired on t={tt_s} decay: {sw_tr}"
    print(f"[PASS 2] ST-2: R1 rank-1 & 2-masker abstain, R2 PSD/decay=0 & V6_tot==v6_p (rel={rel_u:.1e}), R4 t<10 & decay=0")

    # ---- ST-3: Positive-control discrimination for `S3a-R1..R4`, Binding `E98-G1` `0 dB` & `-10 dB` collided-octave KL-MM tests, `pol6_by_k`, `swell_only`, `Step 7b` ----
    # Explicit `E98-G1` `0 dB` AND `-10 dB` collided-octave KL-MM acceptance tests for `S3a-R1`, `S3a-R2`, AND `S3a-R3`
    b_60_6 = [int(b) for b in key_h_band[60 - 21, :6] if int(b) >= 0]
    pol_L = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    pol_R = np.array([0.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    pol_C = np.array([0.5, 0.5, 1.0, 0.0, 0.5, 0.5], dtype=np.float64)
    for db_off, ratio_t in ((0.0, 1.0), (-10.0, 0.10)):
        # (a) `S3a-R1`: hard-L masker `k=48` (`100`) + hard-R target `k=60` (`100 * ratio_t`)
        fit_b_L = _make_bloch6_base_fit(48, pol_L, 600.0, cal48, n_b)
        v_r1 = np.zeros((6, n_b)); v_r1[:, b_60_6] = (100.0 * ratio_t) * pol_R[:, None]
        v_bg1 = np.full((6, n_b), 0.005)
        S_o1, _, fo1, rad1 = det_m.guarded_residual_klmm_admit("S3a-R1", v_r1, v_bg1, [48], np.full(88, -1.0), fit_b_L, [(60, pol_R, 20.0)], cal48, n_b, 8, 1e-12)
        assert 60 in rad1 and 60 in S_o1 and fo1 is not None and 60 in fo1["pol6_by_k"], f"ST-3 E98-G1 R1 failed at {db_off} dB"
        # (b) `S3a-R2`: sustaining tight-pan `k=48` vanished in `Delta_+ C`, fresh `k=60` (`100 * ratio_t`) present
        fit_b_C = _make_bloch6_base_fit(48, pol_C, 600.0, cal48, n_b)
        v_r2 = np.zeros((6, n_b)); v_r2[:, b_60_6] = (100.0 * ratio_t) * pol_C[:, None]
        v_bg2 = np.full((6, n_b), 0.005)
        S_o2, _, fo2, rad2 = det_m.guarded_residual_klmm_admit("S3a-R2", v_r2, v_bg2, [48], np.full(88, -1.0), fit_b_C, [(60, pol_C, 20.0)], cal48, n_b, 8, 1e-12)
        assert 60 in rad2 and 60 in S_o2 and fo2 is not None and 60 in fo2["pol6_by_k"], f"ST-3 E98-G1 R2 failed at {db_off} dB"
        # (c) `S3a-R3`: MVDR-peeled tight-pan `k=48`, target `k=60` (`100 * ratio_t`) present in residual
        S_o3, _, fo3, rad3 = det_m.guarded_residual_klmm_admit("S3a-R3", v_r2, v_bg2, [48], np.full(88, -1.0), fit_b_C, [(60, pol_C, 20.0)], cal48, n_b, 8, 1e-12)
        assert 60 in rad3 and 60 in S_o3 and fo3 is not None and 60 in fo3["pol6_by_k"], f"ST-3 E98-G1 R3 failed at {db_off} dB"

    # `S3a-R1` end-to-end candidate proposal on hard-L `48` + hard-R `60`
    ll_p1 = np.full(n_b, 1e-4); rr_p1 = np.full(n_b, 1e-4); lr_p1 = np.zeros(n_b, dtype=np.complex128)
    ll_p1[b_48] += 100.0; rr_p1[b_60] += 30.0
    v6_p1 = np.hstack([det_m.cov_to_bloch6(ll_p1, rr_p1, lr_p1), det_m.cov_to_bloch6(np.full(n_b, 1e-3), np.full(n_b, 1e-3), np.zeros(n_b, dtype=np.complex128))])
    p_raw_p1 = np.full((88, 12), -60.0); p_raw_p1[48 - 21, :4] = 0.0; p_raw_p1[60 - 21, :4] = -6.0
    tb_p1 = np.full((88, 12), 0.0); tb_p1[48 - 21, :4] = 30.0; tb_p1[60 - 21, :4] = 25.0
    _, _, rc1 = det_m.compute_s3a_r1_view_and_cands(v6_p1, [48], p_raw_p1, tb_p1, fpk_z, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    assert any(k == 60 for k, _, _ in rc1), f"ST-3 R1 positive control missed k=60: {rc1}"

    # `S3a-R2` positive control: sustaining `k=48` + new onset `k=67` (`G4`)
    b_67 = [int(b) for b in key_h_band[67 - 21, :6] if int(b) >= 0]
    ll_p2_pre = np.full(n_b, 1e-4); rr_p2_pre = np.full(n_b, 1e-4); lr_p2_pre = np.zeros(n_b, dtype=np.complex128)
    ll_p2_pre[b_48] += 100.0; rr_p2_pre[b_48] += 100.0; lr_p2_pre[b_48] += 100.0
    v6_pre_p2 = np.stack([det_m.cov_to_bloch6(ll_p2_pre, rr_p2_pre, lr_p2_pre)] * 3, axis=0)
    ll_p2_post = ll_p2_pre.copy(); rr_p2_post = rr_p2_pre.copy(); lr_p2_post = lr_p2_pre.copy()
    ll_p2_post[b_67] += 40.0; rr_p2_post[b_67] += 40.0; lr_p2_post[b_67] += 40.0
    v6_post_p2 = np.hstack([det_m.cov_to_bloch6(ll_p2_post, rr_p2_post, lr_p2_post), det_m.cov_to_bloch6(np.full(n_b, 1e-3), np.full(n_b, 1e-3), np.zeros(n_b, dtype=np.complex128))])
    p_raw_p2 = p_raw_p1.copy(); p_raw_p2[67 - 21, :4] = -4.0; tb_p2 = tb_p1.copy(); tb_p2[67 - 21, :4] = 25.0
    _, _, rc2 = det_m.compute_s3a_r2_view_and_cands(v6_post_p2, 5, v6_pre_p2, [48], p_raw_p2, tb_p2, fpk_z, cal48, b1_m, g04_s3)
    assert any(k == 67 for k, _, _ in rc2), f"ST-3 R2 positive control missed k=67: {rc2}"

    # `S3a-R3` positive control: MVDR-peeled `k=48` + uncollided `k=67` (non-harmonic `64` `E4` also cleanly proposed)
    b_64 = [int(b) for b in key_h_band[64 - 21, :6] if int(b) >= 0]
    ll_p3 = ll_p2_pre.copy(); rr_p3 = rr_p2_pre.copy(); lr_p3 = lr_p2_pre.copy()
    ll_p3[b_64] += 40.0; rr_p3[b_64] += 10.0; lr_p3[b_64] += 20.0
    v6_p3 = np.hstack([det_m.cov_to_bloch6(ll_p3, rr_p3, lr_p3), det_m.cov_to_bloch6(np.full(n_b, 1e-3), np.full(n_b, 1e-3), np.zeros(n_b, dtype=np.complex128))])
    p_raw_p3 = p_raw_p1.copy(); p_raw_p3[64 - 21, :4] = -4.0; tb_p3 = tb_p1.copy(); tb_p3[64 - 21, :4] = 25.0
    _, _, rc3 = det_m.compute_s3a_r3_view_and_cands(v6_p3, [48], p_raw_p3, tb_p3, fpk_z, np.ones(88, dtype=bool), cal48, b1_m, g04_s3)
    assert any(k == 64 for k, _, _ in rc3), f"ST-3 R3 positive control missed k=64: {rc3}"

    # `S3a-R4`: uniform & brightening `240 ms` swells rank `k = 72` `#1` at peak `t = 18`, `6 Hz` AM rejected, end-to-end swell rescue & `0` silent-`h=1` `+7` ghosts
    T_sw = 30
    P_sw = np.full((T_sw, n_b), 1e-4)
    P_unif = np.full((T_sw, n_b), 1e-4)
    P_am = np.full((T_sw, n_b), 1e-4)
    b_72_sw = [int(b) for b in key_h_band[72 - 21, :5] if int(b) >= 0 and float(centers_hz[int(b)]) >= 260.0]
    for tt_i in range(T_sw):
        frac_r = 0.0 if tt_i < 10 else (float(tt_i - 10) / 12.0 if tt_i <= 22 else 1.0)
        for bi_idx, b_v in enumerate(b_72_sw):
            gain_t = 1.4 if bi_idx == 0 else 2.0
            P_sw[tt_i, b_v] = 0.01 * (10.0 ** (gain_t * frac_r))
            P_unif[tt_i, b_v] = 0.01 * (10.0 ** (1.8 * frac_r))
        P_am[tt_i, b_72_sw] = 0.5 + 0.45 * math.sin(2.0 * math.pi * 6.0 * (tt_i * 0.020))
    V6_sw = np.zeros((T_sw, 6, n_b)); V6_sw[:, 0] = P_sw; V6_sw[:, 1] = P_sw
    V6_un = np.zeros((T_sw, 6, n_b)); V6_un[:, 0] = P_unif; V6_un[:, 1] = P_unif
    V6_am = np.zeros((T_sw, 6, n_b)); V6_am[:, 0] = P_am; V6_am[:, 1] = P_am
    sw_pk_br = det_m.detect_s3a_r4_swell_keys(18, P_sw, P_bg_d, V6_sw, np.max(P_sw, axis=1), np.zeros(T_sw), 1e-12, centers_hz, key_h_band, set(), {})
    sw_pk_un = det_m.detect_s3a_r4_swell_keys(18, P_unif, P_bg_d, V6_un, np.max(P_unif, axis=1), np.zeros(T_sw), 1e-12, centers_hz, key_h_band, set(), {})
    am_hits = [det_m.detect_s3a_r4_swell_keys(tt_i, P_am, P_bg_d, V6_am, np.max(P_am, axis=1), np.zeros(T_sw), 1e-12, centers_hz, key_h_band, set(), {}) for tt_i in range(10, 28)]
    assert sw_pk_br and sw_pk_br[0][0] == 72, f"ST-3 R4 brightening peak t=18 not #1: {sw_pk_br}"
    assert sw_pk_un and sw_pk_un[0][0] == 72, f"ST-3 R4 uniform peak t=18 not #1: {sw_pk_un}"
    assert all(len(h) == 0 for h in am_hits), f"ST-3 R4 triggered on 6 Hz AM: {am_hits}"
    # End-to-end `run_g06s3a_track(..., "S3a-R4")` polyphonic swell rescue (`[A-S3a-C-B2]` & silent-`h=1` fifth guard)
    env_p48 = np.clip((t - 0.05) / 0.015, 0.0, 1.0) * np.clip((1.50 - t) / 0.05, 0.0, 1.0)
    sp_48 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(48)), 7, 1.1) * env_p48
    env_p72 = (np.clip((t - 0.50) / 0.35, 0.0, 1.0) ** 2) * np.clip((1.50 - t) / 0.05, 0.0, 1.0)
    sp_72 = _mk_synth_tone(t, sr, float(b1_m.midi_to_hz(72)), 6, 1.1) * env_p72
    w_r4e = np.column_stack([0.7 * sp_48 + 0.5 * sp_72, 0.7 * sp_48 + 0.5 * sp_72]) * (0.10 * fs_ref)
    fe_r4e = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_r4e, hop_s=0.020)
    fe10_r4e = s3b_m.extract_10ms_stereo_front_end(b1_48, w_r4e, b1_m._bloch6_from_z, n_b, hop_s=0.010)
    ev_r4e, _, _ = det_m.run_g06s3a_track(w_r4e, b1_48, cal48, "S3a-R4", s3_par, par_full, ev6, fe_in=fe_r4e, fe10_in=fe10_r4e, b3_cfgs=b3_cfgs)
    p_r4e = [int(e["pitch_midi"]) for e in ev_r4e]
    assert 72 in p_r4e and 79 not in p_r4e, f"ST-3 R4 end-to-end swell failed: {p_r4e}"
    csrc_det = det_m._COMPILED_TRACK_S3A_SRC
    assert "swell_only=True" in csrc_det and "rep_eligible" in csrc_det and "use_r1_v2=g4.use_r1_v2" in csrc_det
    print("[PASS 3] ST-3: E98-G1 0/-10 dB KL-MM + pol6_by_k, R1..R4 positive controls, uniform/brightening #1 & e2e swell vs 6Hz AM, Step 7b")

    # ---- ST-4: Real `2`-worker Windows `spawn` `3`-phase IPC straggler + sentinel-shutdown + worker audit-hook ----
    ctx_st = mp.get_context("spawn")
    wq_st, oq_st = ctx_st.Queue(), ctx_st.Queue()
    pr_st = [ctx_st.Process(target=_selftest_spawn_worker, args=(wid, wq_st, oq_st)) for wid in range(2)]
    try:
        for p in pr_st:
            p.start()
        inits_st: List[float] = []
        for ph_lbl, ph_tag, n_j in (("A", "ITEM_A", 4), ("B", "ITEM_B", 4), ("C", "ITEM_C", 4)):
            for ji in range(n_j):
                if ph_lbl == "A":
                    jb = {"phase": "A", "pub_key": f"ST::{ph_lbl}{ji}", "opaque_idx": ji, "est_cost": 10.0 if ji == 0 else 1.0}
                elif ph_lbl == "B":
                    jb = {"phase": "B", "pub_key": f"ST::{ph_lbl}{ji}", "opaque_idx": ji, "est_cost": 10.0 if ji == 0 else 1.0}
                else:
                    jb = {"phase": "C", "pub_key": f"ST::{ph_lbl}{ji}", "eval_spans": [], "oracle_k": 1, "opaque_idx": ji, "est_cost": 1.0}
                wq_st.put(jb)
            got_ph = _collect_phase(pr_st, oq_st, ph_tag, n_j, 60.0, None, t0, ph_lbl, None, inits_out=(inits_st if ph_lbl == "A" else None))
            assert len(got_ph) == n_j, f"ST-4 phase {ph_lbl} short: {len(got_ph)}/{n_j}"
        for _ in range(2):
            wq_st.put(None)
        wt_st, wb_st = _finish_workers(pr_st, oq_st, 30.0)
        assert len(inits_st) == 2 and all(v == 2.0 for v in inits_st) and len(wt_st) == 2 and wb_st == 0
    finally:
        for p in pr_st:
            if p.is_alive():
                p.terminate()
    print("[PASS 4] ST-4: 2-worker Windows spawn 3-phase straggler IPC + sentinel shutdown + live worker audit-hook block verified")

    # ---- ST-5: `S3a-Clust` unit tests (empty-overlap `None`, `tight_pan` floor `>= 0.2025`, `S3-C2` `M8_09`, `S3-C3` 0-Wiener, stack `k_hat=1`, `forced_k`) ----
    assert clsc._joint_mahalanobis_rms(np.zeros(5), np.array([1, 1, 0, 0, 0.0]), np.zeros(5), np.array([0, 0, 1, 1, 0.0]), np.full(5, 0.2025), np.ones(5), 1.0, 1.0) is None
    # `tight_pan`: `std_ild == 0` -> `S3-C1` drops ILD without shrinking `sigma_d^2 < 0.2025`
    ev_tp = [{"pitch_midi": 48 + (i % 2) * 12, "onset_s": 0.1 + 0.3 * i, "offset_s": 0.35 + 0.3 * i} for i in range(8)]
    raw_tp = np.zeros((8, 13), dtype=np.float64)
    raw_tp[:, 0] = 0.0  # exact zero ILD variance (`tight_pan`)
    raw_tp[0::2, 8] = -0.8; raw_tp[1::2, 8] = 0.8  # distinct odd-even timbre
    raw_tp[0::2, 9] = -0.7; raw_tp[1::2, 9] = 0.7  # distinct spectral slope
    fp_tp = {"raw": raw_tp, "mask": np.ones((8, 13)), "conf": np.ones(8)}
    _, dg_tp = clsc.assign_tracks_s3a_arm("S3-C1", ev_tp, fp_tp, s2b_m)
    assert dg_tp["min_sigma_sq"] >= 0.2025 - 1e-12 and dg_tp["k_hat"] == 2, f"ST-5 tight_pan fail: {dg_tp}"

    # `S3-C2` residual Bloch-6 unmixing recovers `M8_09`-style `2`-voice simultaneous octave (`k=48` hard-L + `k=60` hard-R)
    dur_m8 = 3.80
    t_m8 = np.arange(int(round(dur_m8 * sr)), dtype=np.float64) / float(sr)
    w_m8 = np.zeros((len(t_m8), 2), dtype=np.float64)
    ev_m8: List[Dict[str, Any]] = []
    for ni in range(8):
        t0n, t1n = 0.10 + 0.45 * ni, 0.45 + 0.45 * ni
        env_n = np.clip((t_m8 - t0n) / 0.010, 0.0, 1.0) * np.clip((t1n - t_m8) / 0.015, 0.0, 1.0)
        lo_s = _mk_synth_tone(t_m8, sr, float(b1_m.midi_to_hz(48)), 8, 1.0) * env_n
        hi_s = _mk_synth_tone(t_m8, sr, float(b1_m.midi_to_hz(60)), 6, 1.0, 0.5) * env_n
        w_m8[:, 0] += 0.95 * lo_s + 0.10 * hi_s
        w_m8[:, 1] += 0.10 * lo_s + 0.95 * hi_s
        ev_m8.append({"pitch_midi": 48, "onset_s": t0n, "offset_s": t1n})
        ev_m8.append({"pitch_midi": 60, "onset_s": t0n, "offset_s": t1n})
    w_m8 *= (0.10 * fs_ref)
    fe_m8 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_m8, hop_s=0.020)
    fp_unm_m8 = clsc.extract_event_features_s3a(ev_m8, cal48, centers_hz, fe_m8, s2b_m, use_unmix=True, compute_c3_cues=True)
    assert float(np.mean(fp_unm_m8["raw"][0::2, 0])) > 0.80 and float(np.mean(fp_unm_m8["raw"][1::2, 0])) < -0.75, f"ST-5 M8_09 unmix ILD fail: lo={np.mean(fp_unm_m8['raw'][0::2, 0]):.3f} hi={np.mean(fp_unm_m8['raw'][1::2, 0]):.3f}"
    cl_m8_ev, cl_m8_dg = clsc.run_all_clust_arms_for_events(ev_m8, cal48, centers_hz, fe_m8, s2b_m)
    assert int(cl_m8_dg["S3-C2"]["k_hat"]) == 2 and int(cl_m8_dg["S3-C4"]["k_hat"]) == 2, f"ST-5 M8_09 unmix fail: {cl_m8_dg}"

    # Tight `2`-cluster `em_temp = 0.65` separation regression (`[P-S3a-R-B1]` — ensures `_mahal_sq` does not clamp `s_em_sq` to `sigma_0_sq`)
    rng_em = np.random.default_rng(7)
    x_em = np.vstack([
        np.array([-0.30, -0.25]) + 0.08 * rng_em.standard_normal((12, 2)),
        np.array([+0.30, +0.25]) + 0.08 * rng_em.standard_normal((12, 2)),
    ])
    lbl_em, mu_em, _, _, sig_em, _ = clsc._fit_pooled_eb_diag_gmm(
        x_em, np.ones((24, 2)), np.ones(24), [(float(i), 60, i) for i in range(24)],
        [set() for _ in range(24)], 2, 0.2025, 4.0, np.mean(x_em, axis=0), s2b_m, em_temp=0.65,
    )
    ari_em = _ari_partitions([str(x) for x in lbl_em], ["a"] * 12 + ["b"] * 12)
    assert len(mu_em) == 2 and ari_em == 1.0 and float(np.min(sig_em)) >= 0.2025 - 1e-12, f"ST-5 em_temp=0.65 fail: k={len(mu_em)} ari={ari_em}"

    # `S3-C3` standalone uses zero Wiener weights (check `extract_event_features_s3a` signature path & purity)
    fp_c3_only = clsc.extract_event_features_s3a(ev_m8, cal48, centers_hz, fe_m8, s2b_m, use_unmix=False, compute_c3_cues=True)
    fp_base_m8 = clsc.extract_event_features_s3a(ev_m8, cal48, centers_hz, fe_m8, s2b_m, use_unmix=False, compute_c3_cues=False)
    assert np.allclose(fp_c3_only["raw"], fp_base_m8["raw"], atol=1e-12) and np.allclose(fp_c3_only["mask"], fp_base_m8["mask"], atol=1e-12)

    # Co-onset identical-timbre `1`-track stack stays `k_hat = 1` across ALL `5` arms
    w_st1 = np.zeros((len(t_m8), 2), dtype=np.float64)
    ev_st1: List[Dict[str, Any]] = []
    for ni in range(3):
        t0n, t1n = 0.12 + 0.55 * ni, 0.52 + 0.55 * ni
        env_n = np.clip((t_m8 - t0n) / 0.010, 0.0, 1.0) * np.clip((t1n - t_m8) / 0.015, 0.0, 1.0)
        sig_n = sum(_mk_synth_tone(t_m8, sr, float(b1_m.midi_to_hz(kp)), 6, 1.1) for kp in (48, 52, 55)) * env_n
        w_st1[:, 0] += 0.7 * sig_n; w_st1[:, 1] += 0.7 * sig_n
        for kp in (48, 52, 55):
            ev_st1.append({"pitch_midi": kp, "onset_s": t0n, "offset_s": t1n})
    w_st1 *= (0.08 * fs_ref)
    fe_st1 = s1b_m.extract_bloch6_temporal_front_end(b1_48, w_st1, hop_s=0.020)
    _, dg_stk = clsc.run_all_clust_arms_for_events(ev_st1, cal48, centers_hz, fe_st1, s2b_m)
    for ca in clsc.ALL_CLUST_ARMS:
        assert int(dg_stk[ca]["k_hat"]) == 1, f"ST-5 1-trk stack over-split on {ca}: {dg_stk[ca]}"
    # `forced_k = 2` -> `0` collapses on `ev_m8` across ALL `5` arms
    _, dg_fk = clsc.run_all_clust_arms_for_events(ev_m8, cal48, centers_hz, fe_m8, s2b_m, forced_k=2)
    for ca in clsc.ALL_CLUST_ARMS:
        assert int(dg_fk[ca]["k_hat"]) == 2, f"ST-5 forced_k collapse on {ca}: {dg_fk[ca]}"
    print("[PASS 5] ST-5: empty-overlap None, tight_pan sigma>=0.2025, S3-C2 M8_09 k=2, S3-C3 0-Wiener, 1-trk stack k=1, forced_k 0 collapses")

    # ---- ST-6: `S3a-SC` unit tests (`S3-G1 34/36/38`, `S3-G2 roe_valid` & `ds=0.89`, `S3-G3 P=0` & spatial guard) ----
    s3_48 = banks_by_sr[48000]["s3_bank"]

    def _synth_sc_case(
        sel_s0_ks: Sequence[int], cand_k: int, p_by_kh: Mapping[Tuple[int, int], Tuple[float, float, complex]],
        f_nyq_v: float = 24000.0,
    ) -> Dict[str, Any]:
        z_ll = np.zeros((97, 9)); z_rr = np.zeros((97, 9)); z_lr = np.zeros((97, 9), dtype=np.complex128)
        z_val = np.zeros((97, 9), dtype=bool); z_pk = np.zeros((97, 9), dtype=bool); z_snr = np.full((97, 9), -100.0)
        for (kv, hi), (ll_v, rr_v, lr_v) in p_by_kh.items():
            ki_v = kv - 12
            z_val[ki_v, hi] = True; z_pk[ki_v, hi] = True; z_snr[ki_v, hi] = 25.0
            z_ll[ki_v, hi] = ll_v; z_rr[ki_v, hi] = rr_v; z_lr[ki_v, hi] = lr_v
        ex_d = {
            "p_ref": 1.0, "valid": z_val, "is_pk": z_pk, "snr_sp_db": z_snr,
            "P_tot": z_ll + z_rr, "C_LL": z_ll, "C_RR": z_rr, "C_LR": z_lr,
            "f0_97": s3_48.f0_97, "f_nyq": f_nyq_v,
        }
        sc_b = np.full(97, -1.0)
        proj_d: Dict[int, Tuple[float, float, complex, float]] = {}
        for lk in sel_s0_ks:
            lki = lk - 12
            sc_b[lki] = 1.0
            proj_d[lk] = sv._estimate_key_projector(z_ll, z_rr, z_lr, z_pk, z_val, z_snr, lki, 1.0, skip_h1=False)
        sc_rc_f = np.full(97, -1.0); sc_rc_f[cand_k - 12] = 2.0
        bs_d = {"selected": list(sel_s0_ks), "proj": proj_d, "res_P_mvdr_adj": z_ll + z_rr}
        return clsc.solve_s3a_sc_all(sc_b, {"selected": [cand_k], "scores": sc_rc_f}, ex_d, bs_d, None, fe, sv, srm, rcg, record_trace=True)

    # (a) `S3-G1`: `off in {34, 36, 38}` (`52 -> 86, 88, 90`) faint `< 0.10 * e4` vetoed + offsets logged
    for off_t in (34, 36, 38):
        kt = 52 + off_t
        pmap = {(52, hi): (0.9, 0.1, 0.3 + 0j) for hi in range(4)}
        pmap.update({(kt, hi): (0.005, 0.05, 0.015 + 0j) for hi in range(3)})
        r_g1 = _synth_sc_case([52], kt, pmap)
        assert r_g1["scores"]["S2-RC2"][kt - 12] > 0.0 and r_g1["scores"]["S3-G1"][kt - 12] <= 0.0, f"ST-6 G1 off={off_t} failed"
        assert off_t in r_g1["g1_veto_offsets_by_cand"][0], f"ST-6 G1 offset log missing {off_t}"

    # (b) `S3-G2`: `off == 12` (`60 -> 72`), `d_ild < 0.14` & `rv <= 0` vetoed EVEN at `ds_raw = 0.89` (phase flip); abstain when `roe_valid` is `False` (`lo_k - 12 in sel_s0`)
    pmap_g2 = {}
    for hi in range(6):
        # Odd harmonics stronger than even -> `rv < 0`
        amp_h = 1.0 if (hi % 2 == 0) else 0.4
        pmap_g2[(60, hi)] = (0.5 * amp_h, 0.5 * amp_h, 0.5 * amp_h + 0j)
    for hi in range(4):
        # Same centered ILD (`d_ild = 0.0 < 0.14`) but anti-phase `C_LR = -0.45` -> `ds >= 0.89` (escapes `S2-RC2`!)
        pmap_g2[(72, hi)] = (0.25, 0.25, -0.225 + 0j)
    r_g2 = _synth_sc_case([60], 72, pmap_g2)
    assert r_g2["scores"]["S2-RC2"][72 - 12] > 0.0 and r_g2["scores"]["S3-G2"][72 - 12] <= 0.0, f"ST-6 G2 veto failed: {r_g2['trace']}"
    # When `lo_k - 12 = 48` is ALSO in `sel_s0`, `_get_roe_valid(60)` returns `None` -> `S3-G2` MUST abstain!
    pmap_g2_abs = dict(pmap_g2)
    for hi in range(4):
        pmap_g2_abs[(48, hi)] = (0.8, 0.2, 0.4 + 0j)
    r_g2_abs = _synth_sc_case([48, 60], 72, pmap_g2_abs)
    assert r_g2_abs["scores"]["S3-G2"][72 - 12] > 0.0, "ST-6 G2 failed to abstain when roe_valid=False!"

    # (c) `S3-G3`: co-spatial `E3 (52) + B3 (59) -> B4 (71)` vetoed; hard-Right `B4` over hard-Left `E3 + B3` spared; `P == 0` yields `0 NaN/Inf`
    pmap_g3_veto: Dict[Tuple[int, int], Tuple[float, float, complex]] = {}
    for lk in (52, 59):
        for hi in range(9):
            p_h = 1.0 / ((hi + 1) ** 1.5)
            pmap_g3_veto[(lk, hi)] = (0.5 * p_h, 0.5 * p_h, 0.45 * p_h + 0j)
    for hi in range(5):
        # Matches additive prediction -> `r_multi <= 0.65`, with phase shift so `S2-RC2` survives (`ds >= 0.22`)
        pmap_g3_veto[(71, hi)] = (0.25 / ((hi + 1) ** 1.5), 0.25 / ((hi + 1) ** 1.5), -0.22 / ((hi + 1) ** 1.5) + 0j)
    r_g3_v = _synth_sc_case([52, 59], 71, pmap_g3_veto)
    assert r_g3_v["scores"]["S2-RC2"][71 - 12] > 0.0 and r_g3_v["scores"]["S3-G3"][71 - 12] <= 0.0, f"ST-6 G3 co-spatial veto failed: {r_g3_v['trace']}"

    # Spatially separated hard-Right `B4 (71)` over hard-Left `E3 (52) + B3 (59)` -> SPARED!
    pmap_g3_sp: Dict[Tuple[int, int], Tuple[float, float, complex]] = {}
    for lk in (52, 59):
        for hi in range(9):
            p_h = 1.0 / ((hi + 1) ** 1.5)
            pmap_g3_sp[(lk, hi)] = (0.95 * p_h, 0.05 * p_h, 0.20 * p_h + 0j)
    for hi in range(5):
        pmap_g3_sp[(71, hi)] = (0.02 / ((hi + 1) ** 1.5), 0.48 / ((hi + 1) ** 1.5), 0.09 / ((hi + 1) ** 1.5) + 0j)
    r_g3_sp = _synth_sc_case([52, 59], 71, pmap_g3_sp)
    assert r_g3_sp["scores"]["S3-G3"][71 - 12] > 0.0, f"ST-6 G3 spatial guard failed to spare hard-R B4: {r_g3_sp['trace']}"

    # `P == 0` domain safety check -> `0 NaN/Inf`
    pmap_g3_z = {k: (0.0, 0.0, 0.0j) for k in pmap_g3_veto}
    r_g3_z = _synth_sc_case([52, 59], 71, pmap_g3_z)
    assert all(bool(np.all(np.isfinite(arr))) for arr in r_g3_z["scores"].values()), "ST-6 G3 produced NaN/Inf on P==0!"
    print("[PASS 6] ST-6: S3-G1 (34/36/38), S3-G2 (roe_valid abstain & ds=0.89 veto), S3-G3 (co-spatial veto, hard-R spare, P=0 finite)")

    # ---- ST-7: Programmatic `E94-G3` `causality_crosscheck`, Holm & paired `t`-test, `n_principle8_arms == 0`, zero-`S3c` ----
    cc_st = det_m.verify_det_causality_crosscheck(par_full)
    assert cc_st["exact"] is True and set(cc_st["observed"].keys()) == set(det_m.ALL_DET_ARMS)
    ps_z = _paired_summary(np.zeros(10, dtype=np.float64), seed=1, n_boot=200)
    assert ps_z["p1_t"] == 1.0 and ps_z["d_z"] == 0.0 and ps_z["boot_ci95"] == [0.0, 0.0]
    ps_pos = _paired_summary(np.full(10, 0.05, dtype=np.float64), seed=1, n_boot=200)
    assert ps_pos["p1_t"] == 0.0 and ps_pos["d_z"] is None
    hm_t = _holm_adjust_raw({"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.50})
    assert abs(hm_t["a"] - 0.04) < 1e-12 and abs(hm_t["b"] - 0.06) < 1e-12 and abs(hm_t["c"] - 0.06) < 1e-12 and abs(hm_t["d"] - 0.50) < 1e-12
    assert all("S3c" not in a for a in det_m.ALL_DET_ARMS + clsc.ALL_CLUST_ARMS + clsc.ALL_SC_ARMS)
    print("[PASS 7] ST-7: E94-G3 causality_crosscheck=True, Holm & paired t exact, n_principle8_arms=0, zero-S3c")

    # ---- ST-8 (Part B): Digital silence (`0/5` Det & `0/24` SC), JSON hygiene, `227`-item catalog check, zero writes, `5`-tree `__pycache__ == []` ----
    sil_det, sil_sc_tot, sil_sc_fp = _eval_digital_silence_all(
        banks_by_sr, cal_pack, b3_cfgs, cfgs_b, s3_par, par_full, par_b,
        ev6, ev4, fe, sv, fr, srm, rcg, det_m, clsc,
    )
    assert all(v == 0 for v in sil_det.values()), f"ST-8 Det silence nonzero: {sil_det}"
    assert sil_sc_tot == 24 and all(v == 0 for v in sil_sc_fp.values()), f"ST-8 SC silence nonzero: {sil_sc_fp}"
    for bad_obj in (
        {_FORB_KEY_SL: "x"}, {_FORB_KEY_PD: 1}, {"_priv": 1}, {"x": float("nan")},
        {"x": "NaN"}, {"x": "Inf"}, {"x": "a\x40b"}, {"x": _FORB_SUBSTRS[0]}, {_FORB_SUBSTRS[1]: 1},
    ):
        try:
            _check_json_hygiene(bad_obj)
            raise RuntimeError(f"Hygiene missed {bad_obj}")
        except AssertionError:
            pass
    s0_m = load_mod("s0_st3a", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
    mods_c = {
        "ev_g05": load_mod("ev5_st3a", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
        "ev_g04": ev4,
        "helpers": load_mod("g01_st3a", tracked["g01_adapter"], exp_shas["g01_adapter"]),
    }
    audit_st = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_st = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_st["tracks"]}
    jobs_s1, meta_s1, _ = ev1._build_catalog_s1(br, br.parents[1], ev6, s0_m, mods_c, cls_st)
    assert len(jobs_s1) == 227 and sum(1 for j in jobs_s1 if j["suite"] != "G01_SC") == 209
    pub_keys = [_public_item_key(meta_s1[j["mix_id"]]["suite"], meta_s1[j["mix_id"]]["eid"], s0_m) for j in jobs_s1]
    assert len(set(pub_keys)) == 227
    _check_json_hygiene({"keys": pub_keys})
    assert (s3d / "run_s3a").exists() == run_dir_existed, "ST-8 run_s3a created during --selftest!"
    if board_sha_pre is not None:
        assert sha256_file(board_p) == board_sha_pre, "ST-8 board.json modified during --selftest!"
    _assert_no_pycache_5trees(br)
    print(f"[PASS 8] ST-8: 92 disjoint SHAs {bd_st}, 21-ev dual hooks, 11 neg seals, silence 0/5 & 0/24, 227/227 clean pub_keys, 0 writes, 5-tree pycache=0")
    print(f"ALL 8/8 SELFTEST GATES (ST-1..ST-8) PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


# =============================================================================
# 7. Main Execution (Single-Shot `G06-S3a`, `0` retries, `0` waivers)
# =============================================================================
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06-S3a attribution, clustering & bounded G01_SC evaluator (dev ONLY).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G06_S3_attribution_clustering/run_s3a")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worker-timeout-s", type=float, default=10800.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = _validate_out_dir(br, args.out_dir)
    install_audit_guard("G06_S3A_MAIN", allow_public_receipts=True, branch_prefix=str(br.resolve()))
    t_all = time.perf_counter()

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in exp_shas.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    assert sha_pre["g06_s3a_det_arms"] == DET_ARMS_SHA, "PRE SHA mismatch on g06_s3a_det_arms!"
    assert sha_pre["g06_s3a_clust_sc"] == CLUST_SC_SHA, "PRE SHA mismatch on g06_s3a_clust_sc!"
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
    prog_p = out_res / "progress.json"
    procs: List[Any] = []
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_s3am", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {
                    "agent": "gemini",
                    "task": "eval_g06_s3a",
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bd["active"]["cpu"] = dict(board_own_entry)

        # Strictly AFTER verifying `board.json` `cpu` slot is free (`§5 L279`)
        out_res.mkdir(parents=True, exist_ok=True)

        ev1 = load_mod("eval_g06_s1_m", tracked["eval_g06_s1"], exp_shas["eval_g06_s1"])
        ev_s1r = load_mod("eval_g06_s1r_m", tracked["eval_g06_s1r"], exp_shas["eval_g06_s1r"])
        fe = load_mod("g06_s1_frontend_m", tracked["g06_s1_frontend"], exp_shas["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_m", tracked["g06_s1_solvers"], exp_shas["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_m", tracked["g06_s1r_frontend"], exp_shas["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_m", tracked["g06_s1r_solvers"], exp_shas["g06_s1r_solvers"])
        rcg = load_mod("g06_s2_rc_gates_m", tracked["g06_s2_rc_gates"], exp_shas["g06_s2_rc_gates"])
        s0_mod = load_mod("run_g06_s0_funnel_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        obs_g5s3 = load_mod("g05_s3_m", tracked["G05_S3"], exp_shas["G05_S3"])
        det_m = load_mod("g06_s3a_det_arms_m", tracked["g06_s3a_det_arms"], DET_ARMS_SHA)
        clsc = load_mod("g06_s3a_clust_sc_m", tracked["g06_s3a_clust_sc"], CLUST_SC_SHA)

        t_cal = time.perf_counter()
        cal_pack, s3_par, par_full, par_b = _build_cal_pack(br, obs_g5s3, ev6)
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(par_full["g04_s3"], s3_par)
        f3_c = par_full["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)
        b3_cfgs = (s3b_c, g4_c, s2_c, s3_c, f3_c)
        cfgs_b = (s2_c, f3_c)
        causality_cc = det_m.verify_det_causality_crosscheck(par_full)
        assert causality_cc["exact"] is True, f"E94-G3 causality crosscheck failed: {causality_cc}"
        print(f"[eval_g06_s3a] Calibrations built in {time.perf_counter() - t_cal:.2f}s (0 real audio)", flush=True)

        mods: Dict[str, Any] = {
            "ev_g05": load_mod("ev_g05_s3am", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_g04": load_mod("ev_g04_s3am", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "ev_g03": load_mod("ev_g03_s3am", tracked["eval_g03_dev"], exp_shas["eval_g03_dev"]),
            "ev_g02_s3b": load_mod("ev_g02_s3b_s3am", tracked["eval_g02_s3b"], exp_shas["eval_g02_s3b"]),
            "ev_g02": load_mod("ev_g02_s3am", tracked["eval_g02_dev"], exp_shas["eval_g02_dev"]),
            "ev_s2": load_mod("ev_s2_s3am", tracked["eval_g02_s2"], exp_shas["eval_g02_s2"]),
            "helpers": load_mod("g01_ad_s3am", tracked["g01_adapter"], exp_shas["g01_adapter"]),
            "g03_s2": par_full["g03_s2"], "b1_m": par_full["b1"], "s3b_m": par_full["s3b"],
        }
        audit = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r[_FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        jobs_s1, meta_s1, mpaths_s1 = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        all_items_g6, meta_g6, mpaths_g6 = ev6._build_catalog_g06(
            br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
            include_shield=True, include_sweep=True,
        )
        keep_ta_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G06_TB", "G06_TA", "G06_SW"}
        items_g6 = [it for it in all_items_g6 if str(it["suite"]) in keep_ta_suites]
        assert len(jobs_s1) == 227 and len(items_g6) == 209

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
        assert len(tracked) >= 90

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
        pub_to_g6_it: Dict[str, Mapping[str, Any]] = {}
        for it in items_g6:
            rk = str(it["key"])
            pk = _public_item_key(str(it["suite"]), str(it["eid"]), s0_mod)
            assert pk in pub_to_mid
            raw_to_pub[rk] = pk
            pub_to_g6_it[pk] = it
        assert len(raw_to_pub) == 209 and len(mid_to_pub) == 227

        # Identify exact `11` TA clustering controls + `60` TB mixes
        clust_ta_mids: Dict[str, str] = {}
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            if mm["suite"] == "G06_TA":
                pf = _prefix2(mm["eid"])
                if pf in CLUST_TA_CTRL_PREFS:
                    clust_ta_mids[pf] = mid
        assert len(clust_ta_mids) == 11, f"Expected 11 TA clustering controls, got {sorted(clust_ta_mids.keys())}"
        clust_4c_mids: Set[str] = (
            {m for m, d in meta_s1.items() if d["suite"].endswith("_TB")}
            | set(clust_ta_mids.values())
            | {R0_SCALE_05X_KEY, R0_SCALE_20X_KEY}
            | set(SWAP_AUDIT_KEYS)
        )

        # Build anonymous allowlisted worker jobs for Phases A (`209`), B (`227`), C (`71`)
        jobs_a: List[Dict[str, Any]] = []
        for j in jobs_s1:
            if j["suite"] == "G01_SC":
                continue
            mid = str(j["mix_id"])
            pk = mid_to_pub[mid]
            jb_a = {
                "phase": "A",
                "pub_key": pk,
                "suite": str(j["suite"]),
                "sr": int(j["sr"]),
                "dur_s": float(j["dur_s"]),
                "scale": float(j["scale"]),
                "audio_abs": str(j["audio_abs"]),
                "need_cluster": bool(not str(j["suite"]).endswith("_SW")),
                "run_clust_4c": bool(mid in clust_4c_mids),
                "do_swap_check": bool(mid in SWAP_AUDIT_KEYS),
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]) * (1.5 if mid in SWAP_AUDIT_KEYS else 1.0),
            }
            _assert_job_allowlisted(jb_a)
            jobs_a.append(jb_a)

        jobs_b: List[Dict[str, Any]] = []
        for j in jobs_s1:
            mid = str(j["mix_id"])
            mm = meta_s1[mid]
            pk = mid_to_pub[mid]
            pref2 = _prefix2(mm["eid"]) if mm["suite"] == "G01_SC" else ""
            jb_b = {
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
            }
            _assert_job_allowlisted(jb_b)
            jobs_b.append(jb_b)

        jobs_c: List[Dict[str, Any]] = []
        c_target_mids = sorted([m for m, d in meta_s1.items() if d["suite"].endswith("_TB")] + list(clust_ta_mids.values()))
        job_by_mid = {str(j["mix_id"]): j for j in jobs_s1}
        for mid in c_target_mids:
            j = job_by_mid[mid]
            pk = mid_to_pub[mid]
            it_g6 = pub_to_g6_it[pk]
            rk = str(it_g6["key"])
            suite = str(it_g6["suite"])
            eid = str(it_g6["eid"])
            gt_raw = meta_g6[rk]["gt"]
            gt_snd = _gt_snd_for_tb(suite, eid, gt_raw, cls_map, ev6) if suite.endswith("_TB") else [
                dict(n) for n in ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False) if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88
            ]
            spans = _strip_unlabeled(gt_snd)
            k_gt_i = len({str(n["track_id"]) for n in gt_snd})
            jb_c = {
                "phase": "C",
                "pub_key": pk,
                "suite": suite,
                "sr": int(j["sr"]),
                "dur_s": float(j["dur_s"]),
                "scale": float(j["scale"]),
                "audio_abs": str(j["audio_abs"]),
                "eval_spans": spans,
                "oracle_k": int(k_gt_i),
                "run_forced_k": bool(suite.endswith("_TB")),
                "opaque_idx": int(j["opaque_idx"]),
                "est_cost": float(j["est_cost"]),
            }
            _assert_job_allowlisted(jb_c)
            jobs_c.append(jb_c)

        assert len(jobs_a) == 209 and len(jobs_b) == 227 and len(jobs_c) == 71
        jobs_a.sort(key=lambda d: (-float(d["est_cost"]), d["pub_key"]))
        jobs_b.sort(key=lambda d: (-float(d["est_cost"]), d["pub_key"]))
        jobs_c.sort(key=lambda d: (-float(d["est_cost"]), d["pub_key"]))
        nw = max(1, min(int(args.workers), len(jobs_a)))
        print(f"[eval_g06_s3a] A={len(jobs_a)} B={len(jobs_b)} C={len(jobs_c)} workers={nw} shas={len(tracked)} C_free={c_free_pre}GB", flush=True)

        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1._write_progress_atomic(prog_p, "init", 0, len(jobs_a), nw, t_all, None)
        for p in procs:
            p.start()

        # Phase A: `S3a-Det` (`5` arms) + `S3a-Clust 4c_b3` (`5` arms)
        t_pa = time.perf_counter()
        for j in jobs_a:
            wq.put(j)
        inits: List[float] = []
        raw_a = _collect_phase(procs, oq, "ITEM_A", len(jobs_a), args.worker_timeout_s, prog_p, t_all, "phase_a_det_4c", ev1, inits_out=inits)
        wall_a = round(time.perf_counter() - t_pa, 2)
        print(f"[eval_g06_s3a] Phase A done: {len(raw_a)}/209 in {wall_a:.2f}s (init max={max(inits):.1f}s)", flush=True)

        # Phase B: `S3a-SC` (`5` arms + `OR` counterfactuals + `g1_by_offset`)
        t_pb = time.perf_counter()
        for j in jobs_b:
            wq.put(j)
        raw_b = _collect_phase(procs, oq, "ITEM_B", len(jobs_b), args.worker_timeout_s, prog_p, t_all, "phase_b_sc", ev1)
        wall_b = round(time.perf_counter() - t_pb, 2)
        print(f"[eval_g06_s3a] Phase B done: {len(raw_b)}/227 in {wall_b:.2f}s", flush=True)

        # Phase C: Diagnostic `S3a-Clust 4a_gt` (`71` items)
        t_pc = time.perf_counter()
        for j in jobs_c:
            wq.put(j)
        raw_c = _collect_phase(procs, oq, "ITEM_C", len(jobs_c), args.worker_timeout_s, prog_p, t_all, "phase_c_4a_gt", ev1)
        wall_c = round(time.perf_counter() - t_pc, 2)
        # Sentinel shutdown strictly AFTER Phase C `_collect_phase` completes!
        for _ in range(nw):
            wq.put(None)
        wt, w_blocked = _finish_workers(procs, oq, 120.0)
        procs = []
        print(f"[eval_g06_s3a] Phase C done: {len(raw_c)}/71 in {wall_c:.2f}s (w min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

        # In-memory digital silence suite (`4` clips -> `S3a-Det` & `24` probes `S3a-SC`)
        banks_main: Dict[int, Dict[str, Any]] = {}
        for sr_m in (44100, 48000):
            b1_b = par_full["s3a"].MultiResParsevalBankS3(sr=sr_m)
            s3_b = fr.S3SCMMatchedBank(sr=sr_m, b1_mod=par_full["b1"], b1_bank=b1_b, fe_mod=fe)
            banks_main[sr_m] = {
                "b1": b1_b, "s3_bank": s3_b,
                "geom": sv.CombGeometry(sr=sr_m, bank10=s3_b),
                "span_bank": rcg.MatchedWindowSpanBank(s3_b, fr, fe, sv),
            }
        dig_det_ev, dig_sc_tot, dig_sc_fp = _eval_digital_silence_all(
            banks_main, cal_pack, b3_cfgs, cfgs_b, s3_par, par_full, par_b,
            ev6, mods["ev_g04"], fe, sv, fr, srm, rcg, det_m, clsc,
        )

        # ---- 7.1 Score Track `S3a-Det` ----
        arms_det = list(det_m.ALL_DET_ARMS)
        tb_mids = sorted(m for m, d in meta_s1.items() if d["suite"].endswith("_TB"))
        prior_mids = [m for m in tb_mids if not m.startswith("G06_TB::")]
        g06_mids = [m for m in tb_mids if m.startswith("G06_TB::")]
        sc_mids = sorted(m for m, d in meta_s1.items() if d["suite"] == "G01_SC")
        assert len(tb_mids) == 60 and len(prior_mids) == 42 and len(g06_mids) == 18 and len(sc_mids) == 18
        pks_by_sp = {
            "all_60": [mid_to_pub[m] for m in tb_mids],
            "prior_42": [mid_to_pub[m] for m in prior_mids],
            "g06_18": [mid_to_pub[m] for m in g06_mids],
        }

        track_det_tb: Dict[str, Any] = {}
        track_det_ctrl: Dict[str, Any] = {}
        det_raw_maps: Dict[str, Dict[str, Dict[str, float]]] = {}
        for a in arms_det:
            tb_o, ct_o, rm_o = _score_det_arm(a, raw_a, items_g6, meta_g6, raw_to_pub, cls_map, dig_det_ev[a], ev6, mods)
            track_det_tb[a] = tb_o
            track_det_ctrl[a] = ct_o
            det_raw_maps[a] = rm_o

        track_det_paired: Dict[str, Any] = {}
        det_p1_m4: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {
            (sp, met): {} for sp in ("all_60", "prior_42", "g06_18") for met in ("m50_snd", "off50_snd", "fr100_snd")
        }
        det_p1_raw: Dict[Tuple[str, str, str], Optional[float]] = {}
        det_mean_raw: Dict[Tuple[str, str], float] = {}
        for a in det_m.CAND_DET_ARMS:
            track_det_paired[a] = {}
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                dtp50 = int(track_det_tb[a][sp_k]["total_tp50"] - track_det_tb["S3a-0"][sp_k]["total_tp50"])
                dpred = int(track_det_tb[a][sp_k]["total_pred"] - track_det_tb["S3a-0"][sp_k]["total_pred"])
                sp_blk: Dict[str, Any] = {}
                for m_idx, met in enumerate(("m50_snd", "off50_snd", "fr100_snd")):
                    diffs = np.array([det_raw_maps[a][met][pk] - det_raw_maps["S3a-0"][met][pk] for pk in pks_by_sp[sp_k]], dtype=np.float64)
                    if met == "m50_snd":
                        det_mean_raw[(a, sp_k)] = float(np.mean(diffs))
                    st = _paired_summary(diffs, seed=BOOT_SEED + s_off * 10 + m_idx, n_boot=BOOT_B)
                    pr_raw = st.pop("_p1_t_raw")
                    det_p1_raw[(a, sp_k, met)] = pr_raw
                    det_p1_m4[(sp_k, met)][a] = pr_raw
                    sp_blk[met] = {
                        "mean_diff": st["mean_6dp"],
                        "mean_diff_4dp": st["mean"],
                        "p1_t": st["p1_t"],
                        "p1_t_sci": st["p1_t_sci"],
                        "p1_holm_m4": None,
                        "p1_holm_m4_sci": None,
                        "p2_wilc": st["p2_wilc"],
                        "d_z": st["d_z"],
                        "boot_ci95": st["boot_ci95"],
                        "wtl": st["wtl"],
                    }
                sp_blk["mean_diff_m50_snd"] = sp_blk["m50_snd"]["mean_diff"]
                sp_blk["delta_m50_snd"] = sp_blk["m50_snd"]["mean_diff"]
                sp_blk["p1_t"] = sp_blk["m50_snd"]["p1_t"]
                sp_blk["p1_t_sci"] = sp_blk["m50_snd"]["p1_t_sci"]
                sp_blk["p1_holm_m4"] = None
                sp_blk["p1_holm_m4_sci"] = None
                sp_blk["total_tp50_delta"] = dtp50
                sp_blk["total_pred_delta"] = dpred
                track_det_paired[a][sp_k] = sp_blk
        for (sp_k, met), pv_map in det_p1_m4.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for a in det_m.CAND_DET_ARMS:
                hv = hm_raw.get(a)
                track_det_paired[a][sp_k][met]["p1_holm_m4"] = _sf(hv, 6)
                track_det_paired[a][sp_k][met]["p1_holm_m4_sci"] = _fmt_sci(hv)
                if met == "m50_snd":
                    track_det_paired[a][sp_k]["p1_holm_m4"] = _sf(hv, 6)
                    track_det_paired[a][sp_k]["p1_holm_m4_sci"] = _fmt_sci(hv)

        # Exact `16`-clause Track `S3a-Det` promotion gate (`§2.3`)
        promo_det: Dict[str, Any] = {}
        for a in det_m.CAND_DET_ARMS:
            ca = track_det_ctrl[a]
            p1_unr = det_p1_raw[(a, "all_60", "m50_snd")]
            cl_d = {
                "c01_all60_m50_ge_0250": bool(det_mean_raw[(a, "all_60")] >= 0.0250),
                "c02_all60_p1_lt_005": bool(p1_unr is not None and p1_unr < 0.05),
                "c03_g06_18_m50_gt_0": bool(det_mean_raw[(a, "g06_18")] > 0.0),
                "c04_all60_tp50_gt_0": bool(track_det_paired[a]["all_60"]["total_tp50_delta"] > 0),
                "c05_digital_silence_0": bool(ca["digital_silence_ev"] == 0),
                "c06_rest_dedicated_0": bool(ca["rest_dedicated_fp"] == 0),
                "c07_rest_mixed_dedup_0": bool(ca["rest_mixed_dedup_fp"] == 0),
                "c08_sweep_rest_le_2": bool(ca["sweep_rest_fp"] <= 2),
                "c09_m7_06_tp_eq_6": bool(ca["m7_06_tp"] == 6),
                "c10_oct_ctrl_3_eq_0": bool(ca["oct_ctrl_3_fp_ev"] == 0),
                "c11_r0_06_clack_le_1": bool(ca["r0_06_max_clack_ev"] <= 1),
                "c12_r0_06_trem_le_5": bool(ca["r0_06_max_trem_ev"] <= 5),
                "c13_bloom_le_6": bool(ca["bloom_max"] <= 6 and ca["bloom_m9_10"] <= 6),
                "c14_scale_swap_inv_0": bool(ca["r0_scale_max_diff"] == 0.0 and ca["lr_swap_max_diff"] == 0.0),
                "c15_struct_finite_0": bool(ca["nonpos_dur"] == 0 and ca["same_pitch_overlaps"] == 0 and ca["short_lt_40ms"] == 0),
                "c16_causality_exact": bool(causality_cc["exact"]),
            }
            safety_ok = all(cl_d[f"c{i:02d}_" + nm] for i, nm in (
                (5, "digital_silence_0"), (6, "rest_dedicated_0"), (7, "rest_mixed_dedup_0"),
                (8, "sweep_rest_le_2"), (9, "m7_06_tp_eq_6"), (10, "oct_ctrl_3_eq_0"),
                (11, "r0_06_clack_le_1"), (12, "r0_06_trem_le_5"), (13, "bloom_le_6"),
                (14, "scale_swap_inv_0"), (15, "struct_finite_0"), (16, "causality_exact"),
            ))
            promo_det[a] = {
                "all_pass": bool(all(cl_d.values())),
                "safety_pass": bool(safety_ok),
                "safety_invariance_all_pass": bool(safety_ok),
                "clauses": cl_d,
            }

        # ---- 7.2 Score Track `S3a-Clust` (`4c_b3`, `4a_gt`, `11` TA controls, invariance, `7`-clause gate) ----
        arms_clust = list(clsc.ALL_CLUST_ARMS)
        tb_items_g6 = [it for it in items_g6 if str(it["suite"]).endswith("_TB")]
        assert len(tb_items_g6) == 60
        track_clust_4c: Dict[str, Any] = {}
        track_clust_4a: Dict[str, Any] = {}
        c4c_ari_maps: Dict[str, Dict[str, float]] = {}
        c4c_tf1_maps: Dict[str, Dict[str, float]] = {}
        track_clust_ta: Dict[str, Dict[str, Any]] = {ca: {} for ca in arms_clust}
        track_clust_inv: Dict[str, Any] = {}

        pk_r0_05 = mid_to_pub[R0_SCALE_05X_KEY]
        pk_r0_20 = mid_to_pub[R0_SCALE_20X_KEY]
        swap_pks = [mid_to_pub[sk] for sk in SWAP_AUDIT_KEYS]

        for ca in arms_clust:
            ev_4c_map = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["clust_4c_ev"][ca] for it in tb_items_g6}
            dg_4c_map = {raw_to_pub[str(it["key"])]: raw_a[raw_to_pub[str(it["key"])]]["clust_4c_dg"][ca] for it in tb_items_g6}
            out_4c, am_4c, tm_4c = _score_clust_regime(
                ca, tb_items_g6, meta_g6, raw_to_pub, cls_map, ev_4c_map, dg_4c_map,
                ev6, mods["ev_s2"], include_per_mix=True, fk_dg_by_pk=None,
            )
            track_clust_4c[ca] = out_4c
            c4c_ari_maps[ca] = am_4c
            c4c_tf1_maps[ca] = tm_4c

            ev_4a_map = {raw_to_pub[str(it["key"])]: raw_c[raw_to_pub[str(it["key"])]]["clust_4a_ev"][ca] for it in tb_items_g6}
            dg_4a_map = {raw_to_pub[str(it["key"])]: raw_c[raw_to_pub[str(it["key"])]]["clust_4a_dg"][ca] for it in tb_items_g6}
            fk_4a_map = {raw_to_pub[str(it["key"])]: raw_c[raw_to_pub[str(it["key"])]]["clust_fk_dg"][ca] for it in tb_items_g6}
            out_4a, _, _ = _score_clust_regime(
                ca, tb_items_g6, meta_g6, raw_to_pub, cls_map, ev_4a_map, dg_4a_map,
                ev6, mods["ev_s2"], include_per_mix=False, fk_dg_by_pk=fk_4a_map,
            )
            track_clust_4a[ca] = out_4a

            # `11` TA clustering controls (`M3_05, M8_09, M9_01..M9_09`)
            for pf in CLUST_TA_CTRL_PREFS:
                mid_t = clust_ta_mids[pf]
                pk_t = mid_to_pub[mid_t]
                rk_t = str(pub_to_g6_it[pk_t]["key"])
                gt_ta = [dict(n) for n in ev6._notes_variant_g06(meta_g6[rk_t]["gt"], "snd", allow_sub_a0=False) if MIDI_LO_88 <= int(n["pitch_midi"]) <= MIDI_HI_88]
                r4c_t = _score_clust_mix(gt_ta, raw_a[pk_t]["clust_4c_ev"][ca], raw_a[pk_t]["clust_4c_dg"][ca], ev6, mods["ev_s2"], "G06_TA")
                r4a_t = _score_clust_mix(gt_ta, raw_c[pk_t]["clust_4a_ev"][ca], raw_c[pk_t]["clust_4a_dg"][ca], ev6, mods["ev_s2"], "G06_TA")
                k4c = int(r4c_t["k_hat"])
                k4a = int(r4a_t["k_hat"])
                track_clust_ta[ca][pf] = {
                    "k_hat": k4c,
                    "k_hat_4c": k4c,
                    "k_hat_4c_b3": k4c,
                    "k_hat_4a": k4a,
                    "k_hat_4a_gt": k4a,
                    "k_gt": int(r4a_t["k_gt"]),
                    "ari_4c_b3": round(float(r4c_t["ari_snd"]), 6),
                    "ari_4a_gt": round(float(r4a_t["ari_snd"]), 6),
                }

            # Zero-drift & invariance (`60` TB + `11` TA controls + `R0_01/02` + `SWAP_AUDIT_KEYS`)
            max_drift = max(
                float(raw_a[mid_to_pub[m]]["clust_4c_drift"][ca])
                for m in (tb_mids + list(clust_ta_mids.values()))
            )
            r0_ari = float(_clust_partition_ari(raw_a[pk_r0_05]["clust_4c_ev"][ca], raw_a[pk_r0_20]["clust_4c_ev"][ca]))
            lr_ari = min(float(raw_a[spk]["clust_4c_swap_ari"][ca]) for spk in swap_pks)
            track_clust_inv[ca] = {
                "max_event_metric_delta": float(max_drift),
                "r0_ari": round(r0_ari, 6),
                "lr_ari": round(lr_ari, 6),
            }

        track_clust_paired: Dict[str, Any] = {}
        cl_p1_m4: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        cl_p1_raw: Dict[Tuple[str, str], Optional[float]] = {}
        cl_mean_ari_raw: Dict[Tuple[str, str], float] = {}
        cl_mean_tf1_raw: Dict[Tuple[str, str], float] = {}
        for ca in clsc.CAND_CLUST_ARMS:
            track_clust_paired[ca] = {}
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                d_ari = np.array([c4c_ari_maps[ca][pk] - c4c_ari_maps["S3-C0"][pk] for pk in pks_by_sp[sp_k]], dtype=np.float64)
                d_tf1 = np.array([c4c_tf1_maps[ca][pk] - c4c_tf1_maps["S3-C0"][pk] for pk in pks_by_sp[sp_k]], dtype=np.float64)
                cl_mean_ari_raw[(ca, sp_k)] = float(np.mean(d_ari))
                cl_mean_tf1_raw[(ca, sp_k)] = float(np.mean(d_tf1))
                st = _paired_summary(d_ari, seed=BOOT_SEED + 300 + s_off, n_boot=BOOT_B)
                pr_raw = st.pop("_p1_t_raw")
                cl_p1_raw[(ca, sp_k)] = pr_raw
                cl_p1_m4[sp_k][ca] = pr_raw
                track_clust_paired[ca][sp_k] = {
                    "mean_diff_ari_snd": st["mean_6dp"],
                    "p1_t": st["p1_t"],
                    "p1_t_sci": st["p1_t_sci"],
                    "p1_holm_m4": None,
                    "p1_holm_m4_sci": None,
                    "p2_wilc": st["p2_wilc"],
                    "d_z": st["d_z"],
                    "boot_ci95": st["boot_ci95"],
                    "wtl": st["wtl"],
                    "mean_diff_track_f1_snd": round(float(np.mean(d_tf1)), 6),
                    "exact_k_delta": int(track_clust_4c[ca][sp_k]["exact_k_n"] - track_clust_4c["S3-C0"][sp_k]["exact_k_n"]),
                }
        for sp_k, pv_map in cl_p1_m4.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for ca in clsc.CAND_CLUST_ARMS:
                hv = hm_raw.get(ca)
                track_clust_paired[ca][sp_k]["p1_holm_m4"] = _sf(hv, 6)
                track_clust_paired[ca][sp_k]["p1_holm_m4_sci"] = _fmt_sci(hv)

        # Exact `7`-clause Track `S3a-Clust` promotion gate (`§3.3`)
        promo_clust: Dict[str, Any] = {}
        c0_ek_all = int(track_clust_4c["S3-C0"]["all_60"]["exact_k_n"])
        c0_ek_g18 = int(track_clust_4c["S3-C0"]["g06_18"]["exact_k_n"])
        for ca in clsc.CAND_CLUST_ARMS:
            p1_c = cl_p1_raw[(ca, "all_60")]
            ta_c = track_clust_ta[ca]
            inv_c = track_clust_inv[ca]
            cl_g = {
                "c1_zero_event_drift": bool(inv_c["max_event_metric_delta"] == 0.0),
                "c2_all60_ari_ge_050_p1": bool(cl_mean_ari_raw[(ca, "all_60")] >= 0.0500 and p1_c is not None and p1_c < 0.05),
                "c3_all60_track_f1_gt_0": bool(cl_mean_tf1_raw[(ca, "all_60")] > 0.0),
                "c4_g18_ari_and_exact_k": bool(
                    cl_mean_ari_raw[(ca, "g06_18")] > 0.0
                    and int(track_clust_4c[ca]["all_60"]["exact_k_n"]) >= c0_ek_all
                    and int(track_clust_4c[ca]["g06_18"]["exact_k_n"]) >= c0_ek_g18
                ),
                "c5_protected_1trk_both": bool(
                    ta_c["M3_05"]["k_hat_4c_b3"] == 1 and ta_c["M9_05"]["k_hat_4c_b3"] == 1 and ta_c["M9_06"]["k_hat_4c_b3"] == 1
                    and ta_c["M3_05"]["k_hat_4a_gt"] == 1 and ta_c["M9_05"]["k_hat_4a_gt"] == 1 and ta_c["M9_06"]["k_hat_4a_gt"] == 1
                ),
                "c6_oracle_k_collapses_0": bool(int(track_clust_4a[ca]["oracle_k_collapses"]) == 0),
                "c7_invariance_finite": bool(inv_c["r0_ari"] == 1.0 and inv_c["lr_ari"] == 1.0),
            }
            promo_clust[ca] = {"all_pass": bool(all(cl_g.values())), "clauses": cl_g}

        # ---- 7.3 Score Track `S3a-SC` (`5` arms, `OR` counterfactuals, `s3_g1_by_offset`, `s3_g3_mid36_71`, `7`-clause gate) ----
        arms_sc = list(clsc.ALL_SC_ARMS)
        raw_b_by_mid: Dict[str, Dict[str, Any]] = {mid: raw_b[mid_to_pub[mid]] for mid in meta_s1}
        tb_sc_full = {a: ev_s1r._score_tb_arm_s1r(a, raw_b_by_mid, meta_s1, tb_mids) for a in arms_sc}
        ctrl_sc_full = {a: ev_s1r._score_ta_controls_arm_s1r(a, raw_b_by_mid, meta_s1, dig_sc_tot, dig_sc_fp[a]) for a in arms_sc}

        r0_sc_inv: Dict[str, float] = {}
        r0_sc_nd: Dict[str, int] = {}
        for a in arms_sc:
            s1 = np.asarray(raw_b_by_mid[R0_SCALE_05X_KEY]["full_scores"][a], dtype=np.float64)
            s2 = np.asarray(raw_b_by_mid[R0_SCALE_20X_KEY]["full_scores"][a], dtype=np.float64)
            r0_sc_inv[a] = float(np.max(np.abs(s1 - s2))) if s1.size else 0.0
            r0_sc_nd[a] = int(sum(1 for x, y in zip(raw_b_by_mid[R0_SCALE_05X_KEY]["pred"][a], raw_b_by_mid[R0_SCALE_20X_KEY]["pred"][a]) if set(x) != set(y)))
        sw_sc_inv: Dict[str, float] = {a: 0.0 for a in arms_sc}
        sw_sc_nd: Dict[str, int] = {a: 0 for a in arms_sc}
        for sk in SWAP_AUDIT_KEYS:
            for a in arms_sc:
                sw_sc_inv[a] = max(sw_sc_inv[a], float(raw_b_by_mid[sk]["swap_diffs"].get(a, 0.0)))
                sw_sc_nd[a] += int(raw_b_by_mid[sk]["swap_set_diffs"].get(a, 0))

        track_sc_tb: Dict[str, Any] = {}
        for a in arms_sc:
            pmap_a = {mid: raw_b_by_mid[mid]["pred"][a] for mid in tb_mids}
            reg_mf1 = _compute_sc_register_macro_f1(pmap_a, meta_s1, tb_mids)
            track_sc_tb[a] = _project_sc_tb(tb_sc_full[a], reg_mf1)
        track_sc_ctrl = {a: _project_sc_ctrl(ctrl_sc_full[a], r0_sc_inv[a], r0_sc_nd[a], sw_sc_inv[a], sw_sc_nd[a]) for a in arms_sc}

        tb_mids_map = {"all_60": tb_mids, "prior_42": prior_mids, "g06_18": g06_mids}
        ol0_f1 = tb_sc_full["S2-OL0"]["_f1_raw_map"]
        rc2_f1 = tb_sc_full["S2-RC2"]["_f1_raw_map"]
        track_sc_vs_ol0: Dict[str, Any] = {}
        track_sc_vs_rc2: Dict[str, Any] = {}
        sc_ol0_p1_m3: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        sc_rc2_p1_m3: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        sc_ol0_p1_raw: Dict[Tuple[str, str], Optional[float]] = {}
        sc_ol0_mean_raw: Dict[Tuple[str, str], float] = {}
        sc_rc2_mean_raw: Dict[Tuple[str, str], float] = {}

        for a in ("S2-RC2",) + clsc.CAND_SC_ARMS:
            track_sc_vs_ol0[a] = {}
            af1 = tb_sc_full[a]["_f1_raw_map"]
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                diffs = np.array([af1[m] - ol0_f1[m] for m in tb_mids_map[sp_k]], dtype=np.float64)
                sc_ol0_mean_raw[(a, sp_k)] = float(np.mean(diffs))
                st = _paired_summary(diffs, seed=BOOT_SEED + 400 + s_off, n_boot=BOOT_B)
                pr_raw = st.pop("_p1_t_raw")
                sc_ol0_p1_raw[(a, sp_k)] = pr_raw
                if a in clsc.CAND_SC_ARMS:
                    sc_ol0_p1_m3[sp_k][a] = pr_raw
                track_sc_vs_ol0[a][sp_k] = {
                    "mean_diff_macro_f1": st["mean_6dp"],
                    "p1_t": st["p1_t"], "p1_t_sci": st["p1_t_sci"],
                    "p1_holm_m3": None, "p1_holm_m3_sci": None,
                    "p2_wilc": st["p2_wilc"], "d_z": st["d_z"],
                    "boot_ci95": st["boot_ci95"], "wtl": st["wtl"],
                    "total_tp_delta": int(track_sc_tb[a][sp_k]["tp"] - track_sc_tb["S2-OL0"][sp_k]["tp"]),
                    "total_fp_delta": int(track_sc_tb[a][sp_k]["fp"] - track_sc_tb["S2-OL0"][sp_k]["fp"]),
                }
        for sp_k, pv_map in sc_ol0_p1_m3.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for a in clsc.CAND_SC_ARMS:
                hv = hm_raw.get(a)
                track_sc_vs_ol0[a][sp_k]["p1_holm_m3"] = _sf(hv, 6)
                track_sc_vs_ol0[a][sp_k]["p1_holm_m3_sci"] = _fmt_sci(hv)

        for a in clsc.CAND_SC_ARMS:
            track_sc_vs_rc2[a] = {}
            af1 = tb_sc_full[a]["_f1_raw_map"]
            for sp_k, s_off in (("all_60", 1), ("prior_42", 2), ("g06_18", 3)):
                diffs = np.array([af1[m] - rc2_f1[m] for m in tb_mids_map[sp_k]], dtype=np.float64)
                sc_rc2_mean_raw[(a, sp_k)] = float(np.mean(diffs))
                st = _paired_summary(diffs, seed=BOOT_SEED + 500 + s_off, n_boot=BOOT_B)
                pr_raw = st.pop("_p1_t_raw")
                sc_rc2_p1_m3[sp_k][a] = pr_raw
                track_sc_vs_rc2[a][sp_k] = {
                    "mean_diff_macro_f1": st["mean_6dp"],
                    "p1_t": st["p1_t"], "p1_t_sci": st["p1_t_sci"],
                    "p1_holm_m3": None, "p1_holm_m3_sci": None,
                    "p2_wilc": st["p2_wilc"], "d_z": st["d_z"],
                    "boot_ci95": st["boot_ci95"], "wtl": st["wtl"],
                    "total_tp_delta": int(track_sc_tb[a][sp_k]["tp"] - track_sc_tb["S2-RC2"][sp_k]["tp"]),
                    "total_fp_delta": int(track_sc_tb[a][sp_k]["fp"] - track_sc_tb["S2-RC2"][sp_k]["fp"]),
                }
        for sp_k, pv_map in sc_rc2_p1_m3.items():
            hm_raw = _holm_adjust_raw(pv_map)
            for a in clsc.CAND_SC_ARMS:
                hv = hm_raw.get(a)
                track_sc_vs_rc2[a][sp_k]["p1_holm_m3"] = _sf(hv, 6)
                track_sc_vs_rc2[a][sp_k]["p1_holm_m3_sci"] = _fmt_sci(hv)

        # Exact `7`-clause Track `S3a-SC` promotion gate (`§4.2`)
        promo_sc: Dict[str, Any] = {}
        for a in clsc.CAND_SC_ARMS:
            cb = track_sc_ctrl[a]
            p1_o = sc_ol0_p1_raw[(a, "all_60")]
            cl_s = {
                "c1_all60_lift_and_floor": bool(sc_ol0_mean_raw[(a, "all_60")] >= 0.0250 and sc_rc2_mean_raw[(a, "all_60")] >= -0.0030),
                "c2_all60_p1_lt_005": bool(p1_o is not None and p1_o < 0.05),
                "c3_g06_18_gt_ol0": bool(sc_ol0_mean_raw[(a, "g06_18")] > 0.0),
                "c4_g01_sc_le_1": bool(cb["g01_sc_fp_cnt_18"] <= 1),
                "c5_oct_ctrl_3_eq_0": bool(cb["oct_ctrl_3_frames"] == 0),
                "c6_bloom_le_6": bool(cb["max_m806_m912"] <= 6 and cb["m9_10_p12_19_24"] <= 6),
                "c7_safety_invariance": bool(
                    cb["digital_silence_rest_fp"] == 0
                    and cb["r0_scale_invariance"] <= 1e-12
                    and cb["lr_swap_n_set_diffs"] == 0
                ),
            }
            promo_sc[a] = {"all_pass": bool(all(cl_s.values())), "clauses": cl_s}

        # Non-promoted Track `S3a-SC` diagnostics (`s3_g1_by_offset`, `s3_g3_mid36_71`, `sc_combo_counterfactuals`, `escape_trace`, `e91_g7`)
        s3_g1_by_off = _compute_s3_g1_by_offset(raw_b_by_mid, meta_s1, tb_mids)
        g3_m_tp = int(track_sc_tb["S3-G3"]["register"]["mid_36_71"]["tp"] - track_sc_tb["S2-RC2"]["register"]["mid_36_71"]["tp"])
        g3_m_fp = int(track_sc_tb["S3-G3"]["register"]["mid_36_71"]["fp"] - track_sc_tb["S2-RC2"]["register"]["mid_36_71"]["fp"])
        s3_g3_mid36_71 = {
            "tp_delta": g3_m_tp,
            "fp_delta": g3_m_fp,
            "tp_loss": int(max(0, -g3_m_tp)),
            "fp_red": int(max(0, -g3_m_fp)),
        }
        sc_combo_out: Dict[str, Any] = {}
        for ck, _ in clsc.SC_COMBO_SPECS:
            pmap = {mid: raw_b_by_mid[mid]["combo_preds"][ck] for mid in meta_s1}
            sc_c = _score_sc_pred_map_compact(pmap, meta_s1, tb_mids, sc_mids)
            sc_combo_out[ck] = {
                k: sc_c[k] for k in ("all_60_macro_f1", "all_60_macro_f1_6dp", "g06_18_macro_f1", "total_tp", "total_fp", "g01_sc_fp_cnt_18", "g01_sc_n", "bad_prefixes")
            }
        e91_g7_out: Dict[str, Any] = {}
        for a in ("S2-RC2", "S3-G1", "S3-G2", "S3-G3"):
            pm_off = {mid: raw_b_by_mid[mid]["sub_a0_bypass_off_preds"][a] for mid in meta_s1}
            sc_off = _score_sc_pred_map_compact(pm_off, meta_s1, tb_mids, sc_mids)
            m9_off_tp, m9_off_rec = _score_m911_sub_a0(raw_b_by_mid[M9_11_KEY]["sub_a0_bypass_off_preds"][a], meta_s1[M9_11_KEY])
            e91_g7_out[a] = {
                "bypass_on": {
                    "all_60_sub_a0_unmatched_fp": int(track_sc_tb[a]["n_sub_a0_unmatched_fp"]),
                    "all_60_sub_a0_shadow_hits": int(track_sc_tb[a]["n_sub_a0_shadow_hits"]),
                    "m9_11_sub_a0_tp": int(track_sc_ctrl[a]["m9_11"]["sub_a0_16_20_tp"]),
                    "m9_11_sub_a0_rec": float(track_sc_ctrl[a]["m9_11"]["sub_a0_16_20_rec"]),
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
        track_sc_diag = {
            "s3_g1_by_offset": s3_g1_by_off,
            "s3_g3_mid36_71": s3_g3_mid36_71,
            "sc_combo_counterfactuals": sc_combo_out,
            "g01_sc_escape_trace": esc_trace,
            "e91_g7_sub_a0_diag": e91_g7_out,
        }

        # ---- 7.4 Exact `4`-Block Cross-Study Parity Checks ----
        parity_checks = {
            "s3a_0_vs_s2_0": _check_parity_dict(S3A_0_VS_S2_0_ANCHOR, {
                "all_60_m50_snd": track_det_tb["S3a-0"]["all_60"]["m50_snd"],
                "all_60_m50_snd_6dp": track_det_tb["S3a-0"]["all_60"]["m50_snd_6dp"],
                "all_60_m250_snd": track_det_tb["S3a-0"]["all_60"]["m250_snd"],
                "all_60_off50_snd": track_det_tb["S3a-0"]["all_60"]["off50_snd"],
                "all_60_fr100_snd": track_det_tb["S3a-0"]["all_60"]["fr100_snd"],
                "all_60_total_tp50": track_det_tb["S3a-0"]["all_60"]["total_tp50"],
                "all_60_total_pred": track_det_tb["S3a-0"]["all_60"]["total_pred"],
                "all_60_total_gt": track_det_tb["S3a-0"]["all_60"]["total_gt"],
                "g06_18_m50_snd": track_det_tb["S3a-0"]["g06_18"]["m50_snd"],
                "g06_18_off50_snd": track_det_tb["S3a-0"]["g06_18"]["off50_snd"],
                "g06_18_fr100_snd": track_det_tb["S3a-0"]["g06_18"]["fr100_snd"],
                "g06_18_total_tp50": track_det_tb["S3a-0"]["g06_18"]["total_tp50"],
                "g06_18_total_pred": track_det_tb["S3a-0"]["g06_18"]["total_pred"],
                "g06_18_total_gt": track_det_tb["S3a-0"]["g06_18"]["total_gt"],
                "ta10": track_det_ctrl["S3a-0"]["ta10"],
                "sweep_rest_fp": track_det_ctrl["S3a-0"]["sweep_rest_fp"],
            }),
            "s3_c0_vs_p0c_s0": _check_parity_dict(S3_C0_VS_P0C_S0_ANCHOR, {
                "all_60_ari_4dp": round(float(track_clust_4c["S3-C0"]["all_60"]["ari_snd"]), 4),
                "all_60_exact_k_n": int(track_clust_4c["S3-C0"]["all_60"]["exact_k_n"]),
                "all_60_k1_collapse_count": int(track_clust_4c["S3-C0"]["all_60"]["k1_collapse_count"]),
                "prior_42_ari_4dp": round(float(track_clust_4c["S3-C0"]["prior_42"]["ari_snd"]), 4),
                "prior_42_exact_k_n": int(track_clust_4c["S3-C0"]["prior_42"]["exact_k_n"]),
                "g06_18_ari_4dp": round(float(track_clust_4c["S3-C0"]["g06_18"]["ari_snd"]), 4),
                "g06_18_track_f1_4dp": round(float(track_clust_4c["S3-C0"]["g06_18"]["track_f1_snd"]), 4),
                "g06_18_exact_k_n": int(track_clust_4c["S3-C0"]["g06_18"]["exact_k_n"]),
                "g06_18_tight_pan_ari_4dp": round(float(track_clust_4c["S3-C0"]["g06_18_slices"]["tight_pan"]["ari_snd"]), 4),
                "g06_18_4trk_ari_4dp": round(float(track_clust_4c["S3-C0"]["g06_18_slices"]["4trk"]["ari_snd"]), 4),
            }),
            "s2_ol0_vs_s2": _check_parity_dict(S2_OL0_VS_S2_ANCHOR, {
                "all_60_macro_f1_6dp": track_sc_tb["S2-OL0"]["all_60"]["macro_f1_6dp"],
                "g06_18_macro_f1_6dp": track_sc_tb["S2-OL0"]["g06_18"]["macro_f1_6dp"],
                "all_60_tp": track_sc_tb["S2-OL0"]["all_60"]["tp"],
                "all_60_fp": track_sc_tb["S2-OL0"]["all_60"]["fp"],
                "all_60_fn": track_sc_tb["S2-OL0"]["all_60"]["fn"],
                "g01_sc_fp_cnt_18": track_sc_ctrl["S2-OL0"]["g01_sc_fp_cnt_18"],
            }),
            "s2_rc2_vs_s2": _check_parity_dict(S2_RC2_VS_S2_ANCHOR, {
                "all_60_macro_f1_6dp": track_sc_tb["S2-RC2"]["all_60"]["macro_f1_6dp"],
                "g06_18_macro_f1_6dp": track_sc_tb["S2-RC2"]["g06_18"]["macro_f1_6dp"],
                "all_60_tp": track_sc_tb["S2-RC2"]["all_60"]["tp"],
                "all_60_fp": track_sc_tb["S2-RC2"]["all_60"]["fp"],
                "all_60_fn": track_sc_tb["S2-RC2"]["all_60"]["fn"],
                "g06_18_tp": track_sc_tb["S2-RC2"]["g06_18"]["tp"],
                "g06_18_fp": track_sc_tb["S2-RC2"]["g06_18"]["fp"],
                "g06_18_fn": track_sc_tb["S2-RC2"]["g06_18"]["fn"],
                "g01_sc_fp_cnt_18": track_sc_ctrl["S2-RC2"]["g01_sc_fp_cnt_18"],
            }),
        }

        skip_tot = {
            sk: int(sum(int(bool(r["skip_flags"][sk])) for r in raw_b.values()))
            for sk in ("empty_wav", "wav_too_short", "zero_energy")
        }

        # POST SHA-256, seals, disk, audit, `5`-tree recursive `__pycache__`
        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert _AUDIT_STATE["blocked"] == 0 and w_blocked == 0, f"Blocked audit events: main={_AUDIT_STATE['blocked']} w={w_blocked}"
        _assert_no_pycache_5trees(br)

        utc_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload: Dict[str, Any] = {
            "schema": RESULTS_SCHEMA,
            "utc_timestamp": utc_now,
            "wall_s": round(time.perf_counter() - t_all, 2),
            "wall_s_det": wall_a,
            "wall_s_clust": wall_c,
            "wall_s_sc": wall_b,
            "workers": nw,
            "arms_det": arms_det,
            "arms_clust": arms_clust,
            "arms_sc": arms_sc,
            "n_items_scheduled": 227,
            "n_items_completed": len(raw_b),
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
            "track_det_paired_vs_s3a_0": track_det_paired,
            "track_det_controls": track_det_ctrl,
            "promotion_gate_det": promo_det,
            "track_clust_4c_b3": track_clust_4c,
            "track_clust_4a_gt": track_clust_4a,
            "track_clust_paired_vs_c0": track_clust_paired,
            "track_clust_ta_controls": track_clust_ta,
            "track_clust_invariance": track_clust_inv,
            "promotion_gate_clust": promo_clust,
            "track_sc_tb": track_sc_tb,
            "track_sc_controls": track_sc_ctrl,
            "track_sc_paired_vs_rc2": track_sc_vs_rc2,
            "track_sc_paired_vs_ol0": track_sc_vs_ol0,
            "track_sc_diagnostics": track_sc_diag,
            "promotion_gate_sc": promo_sc,
        }
        _check_json_hygiene(payload)

        # Sanitized `g06_s3a_predictions.json` (`g06_s3a_predictions_v1.0`)
        det_events_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_a):
            det_events_out[pk] = {}
            for a in arms_det:
                proj = [
                    {
                        "pitch_midi": int(e["pitch_midi"]),
                        "onset_s": float(e["onset_s"]),
                        "offset_s": float(e["offset_s"]),
                        "track_id": _parse_track_id_int(e.get("track_id", 1)),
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
                        "track_id": _parse_track_id_int(e.get("track_id", 1)),
                    }
                    for e in raw_a[pk]["clust_4c_ev"][ca]
                ]
                proj.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
                clust_4c_out[pk][ca] = proj

        sc_frames_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for pk in sorted(raw_b):
            sc_frames_out[pk] = {}
            for a in arms_sc:
                sc_frames_out[pk][a] = [
                    {"frame_idx": int(fi), "pitches": sorted(int(x) for x in ps)}
                    for fi, ps in enumerate(raw_b[pk]["pred"][a])
                ]

        pred_payload: Dict[str, Any] = {
            "schema": PREDS_SCHEMA,
            "utc_timestamp": utc_now,
            "arms_det": arms_det,
            "arms_clust": arms_clust,
            "arms_sc": arms_sc,
            "track_det_events": det_events_out,
            "track_clust_4c_b3_events": clust_4c_out,
            "track_sc_frames": sc_frames_out,
        }
        _check_json_hygiene(pred_payload)

        res_p = out_res / "g06_s3a_results.json"
        res_sha = _write_json_lf_strict(res_p, payload)
        pred_p = out_res / "g06_s3a_predictions.json"
        pred_sha = _write_json_lf_strict(pred_p, pred_payload)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        print(f"[SAVED] {pred_p} ({pred_p.stat().st_size} B, sha={pred_sha})", flush=True)
        for pk_name, pv in parity_checks.items():
            print(f"[PARITY] {pk_name}: exact={pv['exact']} diffs={pv['diffs']}", flush=True)
        # Hard-assert exact parity and zero skipped items strictly AFTER saving both JSONs
        assert all(int(v) == 0 for v in skip_tot.values()), f"Non-zero skip_counts: {skip_tot}"
        assert all(bool(pv["exact"]) for pv in parity_checks.values()), f"Parity mismatch: { {k: v['diffs'] for k, v in parity_checks.items() if not v['exact']} }"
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
                    if tmp_dir == board_p.parent and not tf.name.startswith(".board_s3a_"):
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
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_s3a_", suffix=".tmp")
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
