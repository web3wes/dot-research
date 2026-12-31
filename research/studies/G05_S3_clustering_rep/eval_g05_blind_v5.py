"""One-shot live uncached blind evaluator for `F-009` (`G05 blind_v5`, permanent retirement).

Authority:
  - `benchmarks/G05/G05_CONTRACT.md` (`v1.1`, `74fc4e11...`, `§5`)
  - `studies/G05_S3_clustering_rep/F009_PRE_BLIND_LOCK.md`
  - Director Entry 081 (`DIRECTOR_LOG.md:L5876–6018`, `D-E081-1..D-E081-6`)
  - Mandatory independent Director Entry 082 SHA-lock gate BEFORE live execution.

Strictly live & uncached:
  - `T1.1` (cross-run reuse / shared `fe`) & `T1.5` (`proxy_cache`) structurally absent
    (`fe_in=None`, `fe10_in=None`, `proxy_cache=None` AST-verified on every live tracker call;
    per-arm `n_proxy_cache_hits == 0` asserted per-item and in aggregate for ALL arms).
  - Strictly `6`-key GT-free IPC payload sent to Phase A workers.
  - Mandatory `--expected-lock-sha` AND `--expected-eval-sha` (`64`-hex) in live mode.
  - All `5` emitted JSON payloads serialized in memory and scanned by `_zero_leak_scan`
    BEFORE writing `results` (with `exit 3` quarantine + `PERMANENTLY_RETIRED_QUARANTINED`).
  - Zero top-level side effects on import (`AST top_expr == []`).
  - Invoked strictly as `python -I -B` (CPU-only, `CUDA_VISIBLE_DEVICES=""`, 6 BLAS/OMP vars `"1"`).
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Constants & Cryptographic Registries (`D-E081-1`, `D-E081-3`, `D-E081-4`)
# ---------------------------------------------------------------------------
FS_WAV: float = 8388608.0
BOOT_SEED: int = 20260509
BOOT_B: int = 10000
MIDI_KEYS: Tuple[int, ...] = tuple(range(21, 109))

SOLE_HEADLINE_ARM: str = "arm7_g05_s3a_b1_flux_eo"
INCUMBENT_ARM: str = "arm5_g04_s3b_b2_b1_d15"
S2B_DIAG_ARM: str = "arm6_s2b_a1a_a2b_postd15"
RECOUNT_ARMS: Tuple[str, ...] = (
    "arm1_b1",
    "arm2_b2_c1v2_d15",
    "arm2_b2_no_async_d15",
    "arm3_g3s2_f3_frame_d15",
    INCUMBENT_ARM,
    S2B_DIAG_ARM,
    SOLE_HEADLINE_ARM,
)
GATING_BASELINE_ARMS: Tuple[str, ...] = (
    "arm1_b1",
    "arm2_b2_c1v2_d15",
    "arm3_g3s2_f3_frame_d15",
    INCUMBENT_ARM,
)

# 13/13 zero-byte-edit frozen observer modules (`D-E081-1`)
FROZEN_13_KEYS: Tuple[str, ...] = (
    "B1", "S1b", "S2b", "S3a", "B2", "G03_S1", "G03_S2",
    "G04_S1", "G04_S2", "G04_S3", "G05_S1", "G05_S2", "G05_S3",
)

EXPECTED_PUBLIC_SHAS: Dict[str, str] = {
    # 13/13 frozen observers
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "B2": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_S1": "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7",
    "G04_S2": "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca",
    "G04_S3": "18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683",
    "G05_S1": "76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745",
    "G05_S2": "85d149b14e5cc1abbbf20cd69a3ae001f9c3fd7db26ff665e41b3ab658cf06d5",
    "G05_S3": "3b60ef23e4597f04a9a6457247acfd13cd532837224ed48bd911d6d88bf1cb27",
    # Frozen evaluators & helpers (7)
    "eval_g05_dev": "78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f",
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g03_dev": "c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "eval_g02_s3b": "47de3c629643e742a8bec5f5bda8211fd53a5b0a6b62b30a395a6011aeb48388",
    "eval_g05_s3": "9e44095d62f819c42e9685310edf1572307a4f9aa3e3b3edcd7343607333ce70",
    # G05 contracts, builders & S3 artifacts (11)
    "g05_contract": "74fc4e110aa17d5ee39bc4bc6e497e1f522aa940bdb25ee2cf2a0a272bc95368",
    "g05_pool_plan": "e8c286e94167c4afb9a339712c83dd7c8bba0aaaa7d3acab7f46804e3974ea61",
    "g05_phase0b_report": "595ec5fa31c975eaf6082cfcf7d8114d3cc59fd774b1b245d1ba1fbba40febda",
    "build_g05_expansion": "c2585cf04f5598218d43c8e43fe84f58fd934b1fb81b09afeadc99861e7c64b1",
    "build_g05_tier_a": "7f1b5d2966580e4ebf8f80a76915902e49ee4ae58b7ba6dbe8bdc8d331a97f77",
    "build_g05_tier_b": "c7ac6d4b829ee2141b8ca5eb04b2828d0628b843163aac066e330c7ec152bd9d",
    "g05_s3_protocol": "4a8e374219e36a940a846914b94bffe29c92edcc234b9a484f7a62b803463083",
    "g05_s3a_report": "62c4a1b174860241ab7345a6b7cc40432c3a40f6e079a5186007bbe95aea2acc",
    "g05_s3a_phase_a": "560f47af78af57a0a07f1825a812976e4eddbb8b06b2e9b7ca4d6e5f897b13f9",
    "g05_s3a_results": "8c2b15478d508fc88b11cc1a8732ee17a499a97b62b25fcc3aaebf7ad22ee432",
    "g05_s3a_events": "c9766b59ffaa313ec60a0dead02d131ac7c9fe4f939f30f6d376ead7f57c7de1",
    # G05 public seal receipts (2)
    "g05_seal_a": "ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052",
    "g05_seal_b": "a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad",
    # Prior G01..G04 public seals & retirements (11)
    "g01_seal_a": "74c9d40aa8a4b4706b103c8744e4a85bb7cbf40f8c6d1c64fe9904c2fd026727",
    "g01_seal_b": "24427bda4645e8c10097268c15ed224a71dbf78373fb4c522093b595ace5196c",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g02_ret_receipt": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g03_ret_receipt": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    "g04_ret_receipt": "81b2389cc41faf44512fde4145a998ee67ff7d969370aa530aae1488a17b44ac",
    # F-008 frozen artifacts (3)
    "f008_lock": "83be966fe00819e9df85816e1865b815d73381b10ce59b306c626e3466dfefd2",
    "f008_eval": "47b38f7c4ac675018c688837a74c41652a4bb7eb2e3a5d25f8624f4089ae5f77",
    "f008_report": "ad5aefa236a426a8fd47d101520287a4be3d22ad001754df6b577969fbbff4af",
}

EXPECTED_LIVE_SHAS: Dict[str, str] = {
    "g05_priv_seal_a": "474a0311bb015cff3fc0b3c492d564b9f64577701bae4b4a245ce04c71e9900e",
    "g05_priv_seal_b": "fd60298b81a4c2c9d0b5549537f89b9823e4f5904803deab2c6b81256a1200e4",
    "manifest_a": "413b4e544afefb0174118b4a6ff3e8a0b339ef4195f61b680fbe7582013e97b9",
    "manifest_b": "f09addf9029f10f9614973dc11ecf11333211b208e2990f6c3b5a89cfcff54f3",
}

EXPECTED_DEV_MANIFEST_SHAS: Dict[str, str] = {
    "manifest_a": "2b1baad3b2cc3e916735d52ebbe092ead7df4ed2903d2624e4b238917c3014f8",
    "manifest_b": "60a1487857bd0f5c47d82cdcafa937e6fd6ca156c3cdb5c6655d7ad46e6db653",
}

REQUIRED_23_CONTROLS: Tuple[str, ...] = (
    "M1_08_ctrl_2trk_mod_bed_only",
    "M2_04_ctrl_hold_under_release",
    "M3_02_ctrl_center_pan_timbre",
    "M3_05_ctrl_linked_stack_1trk",
    "M5_01_trap_slapback_mono_180ms",
    "M5_02_trap_slapback_pingpong_375ms",
    "M6_07_ctrl_bright_single_no_oct",
    "M6_08_ctrl_solo_then_chord_no_oct",
    "M7_06_ctrl_staccato_restrike_no_merge",
    "M7_08_ctrl_single_pluck_no_oct_async",
    "M7_09_ctrl_dry_rest_post_rt60",
    "M7_10_ctrl_perc_bleed_sparse",
    "M8_05_ctrl_vibrato_no_chatter_cross",
    "M8_06_ctrl_dry_fm_harm_bloom_no_oct",
    "M8_07_ctrl_r0_06_multishift_p1",
    "M8_08_ctrl_r0_06_multishift_m2",
    "M8_09_ctrl_2trk_simul_oct_double",
    "R0_01_scale_05x_3trk_plate",
    "R0_02_scale_20x_3trk_plate",
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "R0_05_trap_fifth_tube_imd",
    "R0_06_trap_clack_and_tremolo",
)

R0_06_MULTISHIFT_IDS: Tuple[str, ...] = (
    "R0_06_trap_clack_and_tremolo",
    "M8_07_ctrl_r0_06_multishift_p1",
    "M8_08_ctrl_r0_06_multishift_m2",
)

EXPECTED_BLIND_COUNTS: Dict[str, int] = {
    "n_ta": 65,
    "n_tb": 24,
    "total_tb_gt": 3350,
    "n_tb_faithful": 14,
    "n_tb_native": 12,
    "n_tb_varispeed": 12,
    "n_tb_short_med_rel": 12,
    "n_tb_tight_pan": 4,
    "n_tb_crisp_atk": 12,
    "n_tb_crisp_rel80": 7,
    "n_tb_sfz_tracks_total": 3,
    "n_controls": 23,
}

LOCKED_CFG_DICT: Dict[str, Any] = {
    "winner_s3b_cfg": {"use_s3b2_lockout": False, "f1_variant": "D15", "max_poly": 8, "use_s3a_c1": False},
    "f3_frame_cfg": {
        "use_a": True, "use_b": True, "use_c": True, "use_c_fix1": True, "use_c_fix2": True,
        "use_c1": False, "use_c_hik": False, "use_d": False, "use_d_og": False, "use_d_tilt": False, "max_poly": 8,
    },
    "g04_s1_core_12": {
        "use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True,
        "use_r2b_ii_anov": False, "use_r3_swell": False,
        "use_r4_async": False, "use_r4_sub_only": False, "max_poly": 8, "f1_variant": "D15",
    },
    "g04_s2_skirt": {"family": "f3kron", "s2a_mode": "skirt", "use_c1": False, "max_poly": 8},
    "g04_s3_b3_incumbent": {
        "extra_mode": "none", "causal_dict": False, "forward_async_nov": True,
        "use_b2_s7b_admit": True, "use_b2_am_cd": False,
        "use_d1_res_fullmix": False, "use_d2_s8_flank_rescue": False, "max_poly": 8,
    },
    "g04_s3_s2win_slot": {
        "extra_mode": "none", "causal_dict": False, "forward_async_nov": True,
        "use_b2_s7b_admit": True, "use_b2_am_cd": True,
        "use_d1_res_fullmix": False, "use_d2_s8_flank_rescue": False, "max_poly": 8,
    },
    "g05_s1_win": {
        "use_a1a_innov": False, "use_a1b_tail_veto": True, "use_a2a_h1_bt": True,
        "use_a2b_fe10_flp": False, "use_a3_vib_bridge": True,
    },
    "g05_s2_win": {
        "use_a1b_anov_am_cd": False, "use_a2_hinge_off": "mod",
        "use_d1_decouple": False, "hinge_stage": "post_d15",
    },
    "arm6_s2b_diag_g05s3": {
        "bloom_mode": "none", "f1_base": "D15",
        "use_aniso_ild": False, "use_conf_sp": False, "use_deff_base": False,
        "use_h2plus_oct": False, "use_ild_adm": False, "use_snap_mask": False,
    },
    "arm7_sole_contender_g05s3": {
        "bloom_mode": "flux_eo", "f1_base": "D15",
        "use_aniso_ild": False, "use_conf_sp": False, "use_deff_base": False,
        "use_h2plus_oct": False, "use_ild_adm": False, "use_snap_mask": False,
    },
    "caching": {"t11_fe_in": None, "t11_fe10_in": None, "t15_proxy_cache": None},
    "causality": {
        "arm5_b3": "frame-local-f3kron",
        "arm6_s2b_diag": "frame-local-f3kron+env-bt+hinge-off-post-d15",
        "arm7_cand": "frame-local-f3kron+env-bt+hinge-off-post-d15+bloom-la187ms",
    },
}

_PRIV_TOK: str = "custodian_" + "private"
WORKER_IPC_KEYS: Tuple[str, ...] = ("audio_abs", "is_long", "key", "scale", "sr", "suite")

FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.remove", "os.unlink", "os.rename", "os.replace",
    "os.link", "os.symlink", "os.mkdir", "os.rmdir",
    "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
)
READ_STAT_EVENTS: Tuple[str, ...] = ("open", "os.stat", "os.lstat")

FORBIDDEN_MAIN: Tuple[str, ...] = (
    "general_separator_bank",
    "expansion_bank",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_",
    "tier_a_blind_v2",
    "tier_b_blind_v2",
    "blind_eval_g02_v2",
    "blind_v2",
    "tier_a_blind_v3",
    "tier_b_blind_v3",
    "blind_eval_g03_v3",
    "blind_v3",
    "tier_a_blind_v4",
    "tier_b_blind_v4",
    "blind_eval_g04_v4",
    "blind_v4",
    "blind_eval_s3b",
    _PRIV_TOK + "/g01",
    _PRIV_TOK + "/g02",
    _PRIV_TOK + "/g03",
    _PRIV_TOK + "/g04",
    _PRIV_TOK + "/g05/expansion_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
    "vault_recovery",
    "rclone.conf",
    "exclude_hashes",
    "gdrive_client",
)

FORBIDDEN_WORKER_EXTRA: Tuple[str, ...] = (
    "arrangement_meta.json",
    "manifest.json",
    "physics_receipt",
    "seal_receipt",
    "private_seal",
    "seal_private",
    "exclude_hashes",
    "tier_a_g05_blind_seal",
    "tier_b_g05_blind_seal",
    "f009_pre_blind_lock",
    "pre_grade_seal",
    "retirement_receipt",
    "recount_receipt",
    "blind_eval_g05_v5",
)

ALLOWED_PUBLIC_RECEIPT_SUFFIXES: Tuple[str, ...] = (
    "/studies/g05_s3_clustering_rep/eval_g05_blind_v5.py",
    "/benchmarks/g01/tier_a_blind_seal_receipt.json",
    "/benchmarks/g01/tier_b_seal_receipt.json",
    "/benchmarks/g02/tier_a_g02_blind_seal_receipt.json",
    "/benchmarks/g02/tier_b_g02_blind_seal_receipt.json",
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/benchmarks/g03/tier_a_g03_blind_seal_receipt.json",
    "/benchmarks/g03/tier_b_g03_blind_seal_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "/benchmarks/g04/tier_a_g04_blind_seal_receipt.json",
    "/benchmarks/g04/tier_b_g04_blind_seal_receipt.json",
    "/studies/g04_s3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    "/benchmarks/g05/tier_a_g05_blind_seal_receipt.json",
    "/benchmarks/g05/tier_b_g05_blind_seal_receipt.json",
    "/studies/g04_s3_integration/f008_pre_blind_lock.md",
    "/studies/g04_s3_integration/eval_g04_blind_v4.py",
    "/studies/g04_s3_integration/f008_blind_v4_report.md",
)

# Exact quoted JSON keys containing `sfz` as intentional public schema tokens (exempted before `sfz` scan; [C-N2])
ALLOWED_SFZ_SCHEMA_KEYS: Tuple[str, ...] = (
    '"arch_1345_no_sfz":',
    '"n_tb_sfz_tracks_total":',
    '"n_sfz_tracks":',
    '"arm7_vs_arm5_arch_1345_no_sfz_m50_snd":',
    '"arm7_vs_arm2_arch_1345_no_sfz_m50_snd":',
)

LEAK_STATIC_TOKENS: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "external_eval",
    "keyscape",
    "trilian",
    "dexed",
    "surge",
    "_tal_",
    "tal-u-no",
    "taluno",
    "spectrasonics",
    "u-he",
    "vsco",
    "vsco2",
    "sforzando",
    "soundfont",
    "c:/users",
    "c:\\users",
    "phrase_a",
    "phrase_b",
    "arrangement_meta",
    "mix.wav",
    ".npy",
    "pairing.json",
    "composition.json",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
    "tier_a_blind_v",
    "tier_b_blind_v",
    "exclude_hashes",
)

SAFE_DIR_SKIP_TOKENS: Set[str] = {
    "branch", "benchmarks", "r71-branch-g", "studies",
    "g05_s3_clustering_rep", "blind_eval_g05_v5",
    "tier_a_dev", "tier_b_dev", "tier_a", "tier_b",
    "blind_v5", "g05_blind_v5",
    "g05_blind_v5_predictions_v1",
    "g05_blind_v5_pre_grade_seal_v1",
    "g05_blind_v5_results_v1",
    "g05_blind_v5_recount_receipt_v1",
    "g05_blind_v5_retirement_receipt_v1",
}

NONFINITE_STRINGS: Set[str] = {
    "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
}

_SFZ_PAT: re.Pattern[str] = re.compile(r"(?<![a-z0-9])sfz(?![a-z0-9])")


# ---------------------------------------------------------------------------
# Strict JSON, SHA-256, Module Loading & Paths
# ---------------------------------------------------------------------------
def _reject_json_const(tok: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {tok!r}")


def load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_const)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_lf_bytes(text: str) -> bytes:
    clean = text.replace("\r\n", "\n").replace("\r", "\n")
    if not clean.endswith("\n"):
        clean += "\n"
    return clean.encode("utf-8")


def _load_mod_sha_verified(name: str, path: Path, expected_sha: str) -> Any:
    got = sha256_file(path)
    if got != expected_sha:
        raise RuntimeError(f"SHA mismatch loading {path.name}: got {got}, expected {expected_sha}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot build import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _paths() -> Dict[str, Path]:
    study = Path(__file__).resolve().parent
    br = study.parent.parent
    return {
        "study": study,
        "branch": br,
        "self": Path(__file__).resolve(),
        "lock": study / "F009_PRE_BLIND_LOCK.md",
        "default_out": study / "blind_eval_g05_v5",
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "B2": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": br / "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": br / "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_S1": br / "studies/G04_S1_tracker_chassis/g04_s1_observer.py",
        "G04_S2": br / "studies/G04_S2_representation/g04_s2_observer.py",
        "G04_S3": br / "studies/G04_S3_integration/g04_s3_observer.py",
        "G05_S1": br / "studies/G05_S1_envelope_tracker/g05_s1_observer.py",
        "G05_S2": br / "studies/G05_S2_bloom_offset/g05_s2_observer.py",
        "G05_S3": br / "studies/G05_S3_clustering_rep/g05_s3_observer.py",
        "eval_g05_dev": br / "benchmarks/G05/eval_g05_dev.py",
        "eval_g04_dev": br / "benchmarks/G04/eval_g04_dev.py",
        "eval_g03_dev": br / "benchmarks/G03/eval_g03_dev.py",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
        "eval_g02_s3b": br / "studies/G02_S3_dense_representation/eval_g02_s3b.py",
        "eval_g05_s3": br / "studies/G05_S3_clustering_rep/eval_g05_s3.py",
        "g05_contract": br / "benchmarks/G05/G05_CONTRACT.md",
        "g05_pool_plan": br / "benchmarks/G05/G05_POOL_EXPANSION_PLAN.md",
        "g05_phase0b_report": br / "benchmarks/G05/G05_PHASE0B_REPORT.md",
        "build_g05_expansion": br / "benchmarks/G05/build_g05_expansion.py",
        "build_g05_tier_a": br / "benchmarks/G05/build_g05_tier_a.py",
        "build_g05_tier_b": br / "benchmarks/G05/build_g05_tier_b.py",
        "g05_s3_protocol": br / "studies/G05_S3_clustering_rep/G05_S3_PROTOCOL.md",
        "g05_s3a_report": br / "studies/G05_S3_clustering_rep/G05_S3A_REPORT.md",
        "g05_s3a_phase_a": br / "studies/G05_S3_clustering_rep/dev_run_s3a/g05_s3a_phase_a.json",
        "g05_s3a_results": br / "studies/G05_S3_clustering_rep/dev_run_s3a/g05_s3a_results.json",
        "g05_s3a_events": br / "studies/G05_S3_clustering_rep/dev_run_s3a/g05_s3a_events.json",
        "g05_seal_a": br / "benchmarks/G05/tier_a_g05_blind_seal_receipt.json",
        "g05_seal_b": br / "benchmarks/G05/tier_b_g05_blind_seal_receipt.json",
        "g01_seal_a": br / "benchmarks/G01/tier_a_blind_seal_receipt.json",
        "g01_seal_b": br / "benchmarks/G01/tier_b_seal_receipt.json",
        "g02_seal_a": br / "benchmarks/G02/tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks/G02/tier_b_g02_blind_seal_receipt.json",
        "g02_ret_receipt": br / "studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
        "g03_seal_a": br / "benchmarks/G03/tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks/G03/tier_b_g03_blind_seal_receipt.json",
        "g03_ret_receipt": br / "studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
        "g04_seal_a": br / "benchmarks/G04/tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks/G04/tier_b_g04_blind_seal_receipt.json",
        "g04_ret_receipt": br / "studies/G04_S3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
        "f008_lock": br / "studies/G04_S3_integration/F008_PRE_BLIND_LOCK.md",
        "f008_eval": br / "studies/G04_S3_integration/eval_g04_blind_v4.py",
        "f008_report": br / "studies/G04_S3_integration/F008_BLIND_V4_REPORT.md",
    }


# ---------------------------------------------------------------------------
# Audit Guard (`args[:2]`, 16 FS events; worker audio-only restriction)
# ---------------------------------------------------------------------------
_OPEN_WRITE_FLAGS: int = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_APPEND", 8)
    | getattr(os, "O_CREAT", 256)
    | getattr(os, "O_TRUNC", 512)
)
_HARD_FORBIDDEN_ALWAYS: Tuple[str, ...] = (
    _PRIV_TOK,
    "ab-lab",
    "immutable_export",
    "expansion_bank",
    "general_separator_bank",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
)


def _is_open_ro(args: Tuple[Any, ...]) -> bool:
    """Strict read-only check for CPython `open` audit event (handles both `mode` str and `os.open` int `flags`)."""
    if len(args) >= 2 and isinstance(args[1], str):
        return not any(ch in args[1].lower() for ch in ("w", "a", "x", "+"))
    if len(args) >= 3 and isinstance(args[2], int) and not isinstance(args[2], bool):
        return (args[2] & _OPEN_WRITE_FLAGS) == 0
    return False


def _make_audit_hook(
    forbidden_tokens: Sequence[str],
    label: str,
    allow_public_receipts: bool = False,
    worker_audio_only_blind: bool = False,
) -> Any:
    toks = tuple(str(t).replace("\\", "/").lower() for t in forbidden_tokens if t)
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for raw in args[:2]:
            if raw is None or isinstance(raw, (int, float, bool)):
                continue
            if ev == "open" and raw is args[1] and isinstance(raw, str) and len(raw) <= 5 and set(raw.lower()) <= set("rwxabt+u"):
                continue
            try:
                s = os.fspath(raw)
                if isinstance(s, bytes):
                    s = s.decode("utf-8", errors="replace")
            except TypeError:
                continue
            sl = str(s).replace("\\", "/").lower()
            is_ro_ev = ev in ("os.stat", "os.lstat") or (ev == "open" and _is_open_ro(args))
            if allow_public_receipts and any(sl.endswith(sf) for sf in sufs):
                if any(ht in sl for ht in _HARD_FORBIDDEN_ALWAYS):
                    raise PermissionError(f"[{label}] Blocked {ev} on forbidden-prefix path matching public suffix")
                if not is_ro_ev:
                    raise PermissionError(f"[{label}] Blocked non-read-only {ev} on protected public receipt/script")
                continue
            for tok in toks:
                if tok in sl:
                    raise PermissionError(f"[{label}] Blocked {ev} on forbidden token {tok!r}")
            if worker_audio_only_blind and ("tier_a_blind_v5" in sl or "tier_b_blind_v5" in sl or _PRIV_TOK in sl):
                is_audio = sl.endswith(".wav") or sl.endswith(".npy")
                if not (is_ro_ev and is_audio):
                    raise PermissionError(f"[{label}] Worker blocked non-audio/write/listing {ev} inside blind path")

    return _hook


def install_audit_guard(
    forbidden_tokens: Sequence[str],
    label: str,
    allow_public_receipts: bool = False,
    worker_audio_only_blind: bool = False,
) -> None:
    sys.addaudithook(
        _make_audit_hook(
            forbidden_tokens,
            label=label,
            allow_public_receipts=allow_public_receipts,
            worker_audio_only_blind=worker_audio_only_blind,
        )
    )


# ---------------------------------------------------------------------------
# Comparators, Non-Finite, Audio I/O & Event Helpers
# ---------------------------------------------------------------------------
def _ge_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) >= round(float(thr), 6))


def _gt_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) > round(float(thr), 6))


def _le_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) <= round(float(thr), 6))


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


def _event_inv_delta(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> float:
    sa = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in a)
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in b)
    if len(sa) != len(sb):
        return float("inf")
    if not sa:
        return 0.0
    return float(max(max(abs(x[0] - y[0]), abs(x[1] - y[1]), abs(x[2] - y[2])) for x, y in zip(sa, sb)))


def _same_pitch_overlaps_and_dur(evs: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int, int, int]:
    """Return `(overlaps, nonpos_dur, short_lt_40ms, short_lt_40ms_non_eof)`."""
    by_p: Dict[int, List[Tuple[float, float]]] = collections.defaultdict(list)
    nonpos = short_all = short_neof = 0
    for e in evs:
        on = float(e["onset_s"])
        off = float(e["offset_s"])
        d = off - on
        if d <= 0.0:
            nonpos += 1
        elif d < 0.040 - 1e-6:
            short_all += 1
            if off < float(dur_s) - 0.040 - 1e-6:
                short_neof += 1
        by_p[int(e["pitch_midi"])].append((on, off))
    ov = 0
    for segs in by_p.values():
        segs.sort()
        for i in range(1, len(segs)):
            if segs[i][0] < segs[i - 1][1] - 1e-9:
                ov += 1
    return ov, nonpos, short_all, short_neof


def _oct_halluc_dur_s(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]]) -> float:
    gt_p = {int(n["pitch_midi"]) for n in gt}
    tot = 0.0
    for e in ev:
        p = int(e["pitch_midi"])
        if p in gt_p:
            continue
        if any((p - g) in (-12, 12, 24) for g in gt_p):
            tot += max(0.0, float(e["offset_s"]) - float(e["onset_s"]))
    return round(tot, 4)


def _decompose_ctrl_fps(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    gt_p = {int(n["pitch_midi"]) for n in gt}
    oct_fp = fifth_fp = other_fp = 0
    for e in ev:
        p = int(e["pitch_midi"])
        if p in gt_p:
            continue
        if any((p - g) in (-12, 12, 24) for g in gt_p):
            oct_fp += 1
        elif any((p - g) in (7, 19, -7, -19) for g in gt_p):
            fifth_fp += 1
        else:
            other_fp += 1
    return {"oct_fp": oct_fp, "fifth_twelfth_fp": fifth_fp, "other_fp": other_fp}


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, np.integer)):
        return 0
    if isinstance(obj, (float, np.floating)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, str):
        return 1 if obj.strip().lower() in NONFINITE_STRINGS else 0
    if isinstance(obj, dict):
        return sum(_check_nonfinite(k) + _check_nonfinite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return 0 if bool(np.all(np.isfinite(obj))) else int(np.size(obj) - np.sum(np.isfinite(obj)))
    return 0


def _contains_post_d15_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "_post_d15" in str(k):
                return True
            if _contains_post_d15_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_contains_post_d15_key(v) for v in obj)
    return False


def _load_audio(path: Path, sr: int, scale: float) -> np.ndarray:
    if int(sr) not in (44100, 48000):
        raise ValueError(f"Unsupported sr={sr} on {path.name}; expected 44100 or 48000")
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        if arr.dtype != np.float64:
            raise ValueError(f"Expected float64 .npy on {path.name}, got {arr.dtype}")
        arr = np.asarray(arr, dtype=np.float64)
    else:
        import soundfile as sf  # type: ignore
        # Route .wav open through Python `open` so sys.audit("open") always fires ([C-N7]).
        with open(path, "rb") as fh:
            arr, got_sr = sf.read(fh, dtype="float64", always_2d=True)
        if int(got_sr) != int(sr):
            raise ValueError(f"SR mismatch on {path.name}: {got_sr} != {sr}")
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    else:
        arr = arr[:, :2]
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite audio sample in {path.name}")
    return np.ascontiguousarray(arr * float(scale), dtype=np.float64)


def _sanitize_r0(d: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(d)
    for fk in ("max_dt_on", "max_dt_off"):
        v = out.get(fk)
        if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
            out[fk] = None
    return out


# ---------------------------------------------------------------------------
# Fail-Closed Seal Check & Leak-Scan-Before-Write (All 5 JSONs)
# ---------------------------------------------------------------------------
def _check_seal_unopened(seal_p: Path, is_public: bool) -> Dict[str, Any]:
    doc = load_json_strict(seal_p)
    if not isinstance(doc, dict):
        raise AssertionError(f"Seal {seal_p.name} must be a JSON object")
    if "blind_v5_queries_opened" not in doc or "permanently_retired" not in doc:
        raise AssertionError(f"Missing required keys in {seal_p.name}")
    raw_open = doc["blind_v5_queries_opened"]
    raw_ret = doc["permanently_retired"]
    if isinstance(raw_open, bool) or not isinstance(raw_open, int):
        raise AssertionError(f"blind_v5_queries_opened must be int (not bool) in {seal_p.name}: {raw_open!r}")
    if not isinstance(raw_ret, bool):
        raise AssertionError(f"permanently_retired must be bool in {seal_p.name}: {raw_ret!r}")
    if "retired_blind_splits_opened" in doc:
        rb = doc["retired_blind_splits_opened"]
        if isinstance(rb, bool) or not isinstance(rb, int) or rb != 0:
            raise AssertionError(f"retired_blind_splits_opened invalid in {seal_p.name}: {rb!r}")
    seed_val: Optional[str] = None
    if not is_public:
        raw_seed = doc.get("private_seed") if doc.get("private_seed") is not None else doc.get("seed")
        if raw_seed is None or isinstance(raw_seed, bool):
            raise AssertionError(f"Private seal {seal_p.name} missing numeric private_seed")
        sv = str(raw_seed).strip()
        if not sv.isdigit() or len(sv) < 6:
            raise AssertionError(f"Private seal {seal_p.name} invalid private_seed format")
        seed_val = sv
    return {
        "opened": raw_open,
        "retired": raw_ret,
        "ok": bool(raw_open == 0 and raw_ret is False),
        "seed": seed_val,
    }


def _zero_leak_scan(
    texts: Dict[str, str],
    dynamic_secrets: Sequence[str],
    private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str],
    seed_secrets: Sequence[str] = (),
    engine_secrets: Sequence[str] = (),
) -> List[Dict[str, str]]:
    """Scan UTF-8 payloads in memory; returns hashed hit descriptors only (never plaintext)."""
    hits: List[Dict[str, str]] = []
    dyn_low = sorted({str(s).strip().lower() for s in dynamic_secrets if s and len(str(s).strip()) >= 6})
    pnm_low = sorted({str(s).strip().lower() for s in patch_name_secrets if s and len(str(s).strip()) >= 8})
    pnm_pats = [(tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])")) for tok in pnm_low]
    eng_low = sorted({str(s).strip().lower() for s in engine_secrets if s and len(str(s).strip()) >= 3})
    eng_pats = [
        (tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])"))
        for tok in eng_low if tok != "sfz"
    ]
    seed_low = sorted({str(s).strip().lower() for s in seed_secrets if s and len(str(s).strip()) >= 6})
    seed_pats = [(tok, re.compile(r"(?<![a-z0-9.])" + re.escape(tok) + r"(?![a-z0-9.])")) for tok in seed_low]
    priv_low = sorted({
        str(s).replace("\\", "/").strip().lower()
        for s in private_dir_tokens
        if s and len(str(s).strip()) >= 6 and str(s).strip().lower() not in SAFE_DIR_SKIP_TOKENS
    })
    for fname, txt in texts.items():
        tl = txt.lower()
        tl_nosfz = tl
        for ak in ALLOWED_SFZ_SCHEMA_KEYS:
            tl_nosfz = tl_nosfz.replace(ak, " ")
        for tok in LEAK_STATIC_TOKENS:
            if tok in tl:
                hits.append({"file": fname, "kind": "static", "token_sha8": sha256_bytes(tok.encode())[:8]})
        if _SFZ_PAT.search(tl_nosfz):
            hits.append({"file": fname, "kind": "static_sfz", "token_sha8": sha256_bytes(b"sfz")[:8]})
        for tok in priv_low:
            if tok in tl:
                hits.append({"file": fname, "kind": "private_path", "token_sha8": sha256_bytes(tok.encode())[:8]})
        for tok in dyn_low:
            if tok in tl:
                hits.append({"file": fname, "kind": "dynamic_secret", "sha10": sha256_bytes(tok.encode())[:10]})
        for tok, pat in pnm_pats:
            if pat.search(tl):
                hits.append({"file": fname, "kind": "dynamic_patch_name", "sha10": sha256_bytes(tok.encode())[:10]})
        for tok, pat in eng_pats:
            if pat.search(tl):
                hits.append({"file": fname, "kind": "dynamic_engine", "sha10": sha256_bytes(tok.encode())[:10]})
        for tok, pat in seed_pats:
            if pat.search(tl):
                hits.append({"file": fname, "kind": "dynamic_seed", "sha10": sha256_bytes(tok.encode())[:10]})
    return hits


def _safe_write_lf_scanned(
    path: Path,
    text: str,
    dynamic_secrets: Sequence[str],
    private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str],
    seed_secrets: Sequence[str] = (),
    engine_secrets: Sequence[str] = (),
) -> List[Dict[str, str]]:
    hits = _zero_leak_scan(
        {path.name: text},
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=private_dir_tokens,
        patch_name_secrets=patch_name_secrets,
        seed_secrets=seed_secrets,
        engine_secrets=engine_secrets,
    )
    if not hits:
        path.write_bytes(to_lf_bytes(text))
    return hits


# ---------------------------------------------------------------------------
# Caller Guards (`B3` quadruple + `G05-S3` septuple)
# ---------------------------------------------------------------------------
def build_and_assert_b3_cfgs(obs_g4s3: Any, par: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    s3b_win = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_core = par["g04_s1"].G04S1Config(
        use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True,
        use_r2b_ii_anov=False, use_r3_swell=False,
        use_r4_async=False, use_r4_sub_only=False,
        max_poly=8, f1_variant="D15",
    )
    s2_cfg = par["g04_s2"].G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=False, max_poly=8)
    s3_cfg = obs_g4s3.G04S3Config(
        extra_mode="none", causal_dict=False,
        forward_async_nov=True, use_b2_s7b_admit=True,
        use_b2_am_cd=False, use_d1_res_fullmix=False, use_d2_s8_flank_rescue=False,
        max_poly=8,
    )
    obs_g4s3.validate_triple_caller_guard(s3b_win, g4_core, s2_cfg, par["g04_s2"])
    if bool(s3b_win.use_s3b2_lockout) or str(s3b_win.f1_variant) != "D15" or int(s3b_win.max_poly) != 8:
        raise ValueError("B3 guard: invalid WINNER_S3B_CFG")
    if not (s3_cfg.forward_async_nov and s3_cfg.use_b2_s7b_admit) or bool(s3_cfg.use_b2_am_cd):
        raise ValueError("B3 guard: invalid G04S3Config")
    if str(s3_cfg.extra_mode) != "none" or bool(s3_cfg.causal_dict) or bool(s3_cfg.use_d1_res_fullmix) or bool(s3_cfg.use_d2_s8_flank_rescue):
        raise ValueError("B3 guard: extra G04S3Config flag set")
    return s3b_win, g4_core, s2_cfg, s3_cfg


def build_and_assert_g05s3_cfgs(obs_g5s3: Any, par: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Any, Any]:
    up6 = obs_g5s3.make_g05_s2_winner_cfgs(par)
    cfg_s2b = obs_g5s3.G05S3Config()
    cfg_cand = obs_g5s3.G05S3Config(bloom_mode="flux_eo")
    obs_g5s3.validate_septuple_caller_guard(*up6, cfg_s2b, par)
    obs_g5s3.validate_septuple_caller_guard(*up6, cfg_cand, par)
    assert cfg_s2b.bloom_mode == "none" and cfg_s2b.f1_base == "D15"
    assert cfg_cand.bloom_mode == "flux_eo" and cfg_cand.f1_base == "D15"
    assert not cfg_s2b.has_cluster_mod() and not cfg_cand.has_cluster_mod()
    return up6, cfg_s2b, cfg_cand


# ---------------------------------------------------------------------------
# Pre-Registered `F-009` Gates & 4-Branch Verdict (`E3`, `E81-G1`, `D-E081-3`)
# ---------------------------------------------------------------------------
def mixed_reverb_s5_pass(cand_fp: int, inc_fp: int) -> Tuple[bool, int]:
    cap = 0 if int(inc_fp) == 0 else int(inc_fp) // 4
    return bool(int(cand_fp) <= cap), cap


def r0_06_trem_s5_pass(cand_trem: int, inc_trem: int) -> Tuple[bool, int]:
    cap = max(3, int(inc_trem) + 1)
    return bool(int(cand_trem) <= cap), cap


def evaluate_f009_gates(
    a1: Dict[str, Any],
    a2: Dict[str, Any],
    a3: Dict[str, Any],
    a5: Dict[str, Any],
    a7: Dict[str, Any],
    all_key: str,
    ora_scale_inv: Dict[str, Any],
    f1_max_inv_delta: float,
    ok_collapses: int,
    ok_checked: int,
    confirmatory_t_p1: float,
    s1_prelim: bool,
    dev_smoke: bool = False,
) -> Tuple[Dict[str, bool], Dict[str, Any], Dict[str, bool], Dict[str, bool], str, Dict[str, Any]]:
    """Evaluate `S1..S5`, `G1..G6`, `C1..C6` and 4-branch `F-009` verdict (`a5=B3`, `a7=s3a_b1`)."""
    s1_all = a1["tier_b_slices"].get(all_key, {})
    s2_all = a2["tier_b_slices"].get(all_key, {})
    s3_all = a3["tier_b_slices"].get(all_key, {})
    s5_all = a5["tier_b_slices"].get(all_key, {})
    s7_all = a7["tier_b_slices"].get(all_key, {})
    s1_f = a1["tier_b_slices"].get("faithful_mixes", {})
    s5_f = a5["tier_b_slices"].get("faithful_mixes", {})
    s7_f = a7["tier_b_slices"].get("faithful_mixes", {})

    r0 = a7.get("r0_scale_inv_g05", {})
    r0_dt_on = r0.get("max_dt_on")
    r0_dt_off = r0.get("max_dt_off")
    r0_ok = bool(
        r0.get("events_identical") is True
        and r0.get("tracks_exact") is True
        and float(r0.get("track_partition_ari", 0.0)) >= 1.0 - 1e-12
        and r0_dt_on is not None and float(r0_dt_on) < 1e-12
        and r0_dt_off is not None and float(r0_dt_off) < 1e-12
    )
    o_sk = ora_scale_inv.get("F3_SKIRT", {})
    o_fr = ora_scale_inv.get("F3_FRAME", {})
    ora_ok = bool(
        o_sk.get("same_sign") is True and float(o_sk.get("max_abs_diff", 1.0)) < 1e-12
        and o_fr.get("same_sign") is True and float(o_fr.get("max_abs_diff", 1.0)) < 1e-12
    )
    s2_ok = bool(r0_ok and ora_ok)

    sh7 = int(a7["short_lt_40ms_events"])
    sh5 = int(a5["short_lt_40ms_events"])
    s3_ok = bool(
        float(f1_max_inv_delta) == 0.0
        and int(a7["same_pitch_overlaps"]) == 0
        and int(a7["nonpos_dur_events"]) == 0
        and int(a7["short_lt_40ms_non_eof"]) == 0
        and sh7 <= max(2, sh5 + 1)
    )
    s4_ok = bool(int(ok_collapses) == 0 and int(ok_checked) > 0)

    # S5 (`E3`: strict split into `gating_clauses` [13] vs `companion_flags`)
    rd7 = a7["tier_a_rest_decoupled"]
    rd5 = a5["tier_a_rest_decoupled"]
    ded_tot_ok = bool(int(rd7["dedicated_trap_tot"]) == int(rd5["dedicated_trap_tot"]) and int(rd7["dedicated_trap_tot"]) > 0)
    mix_tot_ok = bool(int(rd7["mixed_reverb_dedup_tot"]) == int(rd5["mixed_reverb_dedup_tot"]) and int(rd7["mixed_reverb_dedup_tot"]) > 0)
    ded_ok = bool(ded_tot_ok and int(rd7["dedicated_trap_fp"]) == 0)
    mix_pass, mix_cap = mixed_reverb_s5_pass(int(rd7["mixed_reverb_dedup_fp"]), int(rd5["mixed_reverb_dedup_fp"]))
    mix_ok = bool(mix_tot_ok and mix_pass)

    rest_regs: List[Dict[str, Any]] = []
    for eid in sorted(rd7.get("per_item", {}).keys()):
        cfp = int(rd7["per_item"][eid]["fp"])
        bfp = int(rd5.get("per_item", {}).get(eid, {}).get("fp", 0))
        if cfp > bfp:
            rest_regs.append({"excerpt_id": eid, "rest_class": rd7["per_item"][eid]["rest_class"], "cand_fp": cfp, "b3_fp": bfp})

    ta7 = {r["excerpt_id"]: r for r in a7["tier_a_per_item"]}
    ta5 = {r["excerpt_id"]: r for r in a5["tier_a_per_item"]}

    def _ex(tmap: Dict[str, Any], cid: str, key: str, default: int) -> int:
        if cid not in tmap:
            return default if dev_smoke else -999
        return int(tmap[cid].get("extra", {}).get(key, default if dev_smoke else -999))

    m6_07 = _ex(ta7, "M6_07_ctrl_bright_single_no_oct", "oct_halluc_ev", 0)
    m6_08 = _ex(ta7, "M6_08_ctrl_solo_then_chord_no_oct", "oct_halluc_ev", 0)
    m7_08 = _ex(ta7, "M7_08_ctrl_single_pluck_no_oct_async", "oct_halluc_ev", 0)
    oct_ok = bool(m6_07 == 0 and m6_08 == 0 and m7_08 == 0)

    m7_06_sp = _ex(ta7, "M7_06_ctrl_staccato_restrike_no_merge", "same_pitch_ev", 6)
    m7_06_tp = _ex(ta7, "M7_06_ctrl_staccato_restrike_no_merge", "m50_tp", 6)
    m7_06_ok = bool(m7_06_sp >= 5 and m7_06_tp >= 5)

    m7_10_7 = _ex(ta7, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m7_10_5 = _ex(ta5, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m7_10_ok = bool(m7_10_7 >= 0 and m7_10_5 >= 0 and m7_10_7 <= m7_10_5)

    ms7 = a7["r0_06_multishift"]
    ms5 = a5["r0_06_multishift"]
    ms_complete = bool(len(ms7.get("shifts", {})) == 3 and len(ms5.get("shifts", {})) == 3)
    c7, c5 = int(ms7.get("max_clack_ev", 999)), int(ms5.get("max_clack_ev", 0))
    c_cap = max(1, c5 + 1)
    r06_clack_ok = bool(ms_complete and c7 <= c_cap)
    t7, t5 = int(ms7.get("max_trem_ev", 999)), int(ms5.get("max_trem_ev", 0))
    t_pass, t_cap = r0_06_trem_s5_pass(t7, t5)
    r06_trem_ok = bool(ms_complete and t_pass)

    m305_7 = int(ta7["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in ta7 else (1 if dev_smoke else 999)
    m305_5 = int(ta5["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in ta5 else (1 if dev_smoke else 0)
    m305_ok = bool(m305_7 <= max(1, m305_5))

    # M8_05 vibrato-no-chatter (same- and cross-track)
    r805_7 = ta7.get("M8_05_ctrl_vibrato_no_chatter_cross")
    r805_5 = ta5.get("M8_05_ctrl_vibrato_no_chatter_cross")
    if r805_7 is not None and r805_5 is not None:
        g805_s7 = int(r805_7["same_pitch_gaps_le_200ms_same_trk"])
        g805_c7 = int(r805_7["same_pitch_gaps_le_200ms_cross_trk"])
        g805_s5 = int(r805_5["same_pitch_gaps_le_200ms_same_trk"])
        g805_c5 = int(r805_5["same_pitch_gaps_le_200ms_cross_trk"])
        np805_7 = int(r805_7["n_pred"])
        np805_5 = int(r805_5["n_pred"])
        ng805 = int(r805_5["n_gt"])
        m805_ok = bool(g805_s7 <= max(1, g805_s5) and g805_c7 <= max(1, g805_c5) and np805_7 <= max(np805_5 + 1, ng805 + 2))
    else:
        g805_s7 = g805_c7 = g805_s5 = g805_c5 = np805_7 = np805_5 = ng805 = 0
        m805_ok = bool(dev_smoke)

    # M8_06 dry FM bloom (`E81-G1`: calibrated to unfudged s3a_b1 `dev`, NOT == 0)
    r806_7 = ta7.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct")
    r806_5 = ta5.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct")
    if r806_7 is not None and r806_5 is not None:
        e7, e5 = r806_7["extra"], r806_5["extra"]
        b_o7, b_tw7, b_d7 = int(e7["oct_halluc_ev"]), int(e7["twelfth_halluc_ev"]), int(e7["dbl_oct_halluc_ev"])
        b_o5, b_tw5, b_d5 = int(e5["oct_halluc_ev"]), int(e5["twelfth_halluc_ev"]), int(e5["dbl_oct_halluc_ev"])
        b_sum7, b_sum5 = b_o7 + b_tw7, b_o5 + b_tw5
        b_m50_7 = float(r806_7["m50"])
        b_m50_5 = float(r806_5["m50"])
        # [A-B1]: n_gt=3 => b_sum7=3 implies m50 <= 6/9 = 0.6667 < 0.7000, so `<= 3` was algebraically dead;
        # `<= 2` preserves D-E081-3's exact effective gate without weakening.
        m806_ok = bool(b_sum7 <= 2 and b_sum7 <= b_sum5 and b_d7 <= b_d5 and _ge_d(b_m50_7, 0.7000))
        m806_strict_beat_le4 = bool(b_sum7 <= 4 and b_sum7 < b_sum5 and b_d7 <= b_d5 and _gt_d(b_m50_7, b_m50_5))
    else:
        b_o7 = b_tw7 = b_d7 = b_o5 = b_tw5 = b_d5 = b_sum7 = b_sum5 = 0
        b_m50_7 = b_m50_5 = 0.0
        m806_ok = bool(dev_smoke)
        m806_strict_beat_le4 = bool(dev_smoke)

    # M8_09 simultaneous octave doubling (`E81-G1`: upper_oct_rec == 1.0 hard; k_hat >= min(2, B3))
    r809_7 = ta7.get("M8_09_ctrl_2trk_simul_oct_double")
    r809_5 = ta5.get("M8_09_ctrl_2trk_simul_oct_double")
    if r809_7 is not None and r809_5 is not None:
        u_rec7 = float(r809_7["extra"]["upper_oct_rec"])
        u_rec5 = float(r809_5["extra"]["upper_oct_rec"])
        k809_7 = int(r809_7["k_hat"])
        k809_5 = int(r809_5["k_hat"])
        off809_7 = float(r809_7.get("off50", 0.0))
        off809_5 = float(r809_5.get("off50", 0.0))
        m809_rec_ok = bool(_ge_d(u_rec7, 1.0000))
        m809_k_ok = bool(k809_7 >= min(2, k809_5))
    else:
        u_rec7 = u_rec5 = 0.0
        k809_7 = k809_5 = 0
        off809_7 = off809_5 = 0.0
        m809_rec_ok = m809_k_ok = bool(dev_smoke)

    # Density bounds anchored to incumbent B3 (`a5`)
    dens_min_lo = round(min(0.40, float(s5_all["dens_min"]) - 0.05), 3) if s5_all.get("n", 0) else 0.40
    dens_max_hi = round(max(1.85, float(s5_all["dens_max"]) + 0.15), 3) if s5_all.get("n", 0) else 1.85
    dm_mac = float(s7_all.get("density_macro", 0.0))
    dm_mic = float(s7_all.get("density_micro", 0.0))
    d_min = float(s7_all.get("dens_min", 0.0))
    d_max = float(s7_all.get("dens_max", 0.0))
    dens_ok = bool(
        _ge_d(dm_mac, 0.45) and _le_d(dm_mac, 1.40)
        and _ge_d(dm_mic, 0.40) and _le_d(dm_mic, 1.40)
        and _ge_d(d_min, dens_min_lo) and _le_d(d_max, dens_max_hi)
    ) if s7_all.get("n", 0) else bool(dev_smoke)

    gating_clauses: Dict[str, bool] = {
        "dedicated_trap_ok": ded_ok,
        "mixed_reverb_ok": mix_ok,
        "oct_controls_ok": oct_ok,
        "m7_06_ok": m7_06_ok,
        "m7_10_ok": m7_10_ok,
        "r0_06_multishift_clack_ok": r06_clack_ok,
        "r0_06_multishift_trem_ok": r06_trem_ok,
        "m3_05_ok": m305_ok,
        "m8_05_vibrato_no_chatter_ok": m805_ok,
        "m8_06_fm_bloom_ok": m806_ok,
        "m8_09_upper_oct_rec_ok": m809_rec_ok,
        "m8_09_k_hat_nonreg_ok": m809_k_ok,
        "density_ok": dens_ok,
    }
    companion_flags: Dict[str, bool] = {
        "incumbent_b3_rest_defect": bool(int(rd5["dedicated_trap_fp"]) > 0 or int(rd5["mixed_reverb_dedup_fp"]) > 0),
        "absolute_zero_mixed_reverb_readiness": bool(int(rd7["mixed_reverb_dedup_fp"]) == 0),
        "m7_10_abs_zero": bool(m7_10_7 == 0),
        "m7_06_exact_6_of_6": bool(m7_06_sp == 6 and m7_06_tp == 6),
        "r0_06_multishift_trem_le_b3": bool(ms_complete and t7 <= t5),
        "m8_06_oct_plus_twelfth_le_2": bool(b_sum7 <= 2),
        "m8_06_m50_ge_075": bool(_ge_d(b_m50_7, 0.7500)),
        "m8_06_strict_beat_b3_le_4": bool(m806_strict_beat_le4),
        "m8_09_k_hat_eq_2": bool(k809_7 == 2),
    }
    s5_ok = bool(all(gating_clauses.values()))
    s5_detail: Dict[str, Any] = {
        "gating_clauses": gating_clauses,
        "n_gating_clauses": len(gating_clauses),
        "n_gating_pass": int(sum(1 for v in gating_clauses.values() if v)),
        "companion_flags": companion_flags,
        "scalars": {
            "mixed_reverb_cap": mix_cap,
            "mixed_reverb_cand_dedup_fp": int(rd7["mixed_reverb_dedup_fp"]),
            "mixed_reverb_b3_dedup_fp": int(rd5["mixed_reverb_dedup_fp"]),
            "rest_per_item_regressions": rest_regs,
            "m6_07_oct": m6_07, "m6_08_oct": m6_08, "m7_08_oct": m7_08,
            "m7_06_same_pitch_ev": m7_06_sp, "m7_06_m50_tp": m7_06_tp,
            "m7_10_cand_fp": m7_10_7, "m7_10_b3_fp": m7_10_5,
            "r0_06_ms_max_clack_cand": c7, "r0_06_ms_max_clack_b3": c5, "r0_06_ms_clack_cap": c_cap,
            "r0_06_ms_max_trem_cand": t7, "r0_06_ms_max_trem_b3": t5, "r0_06_ms_trem_cap": t_cap,
            "m3_05_cand_k_hat": m305_7, "m3_05_b3_k_hat": m305_5,
            "m8_05_same_cand": g805_s7, "m8_05_cross_cand": g805_c7, "m8_05_same_b3": g805_s5, "m8_05_cross_b3": g805_c5,
            "m8_05_n_pred_cand": np805_7, "m8_05_n_pred_b3": np805_5, "m8_05_n_gt": ng805,
            "m8_06_oct_cand": b_o7, "m8_06_twelfth_cand": b_tw7, "m8_06_dbl_cand": b_d7,
            "m8_06_oct_b3": b_o5, "m8_06_twelfth_b3": b_tw5, "m8_06_dbl_b3": b_d5,
            "m8_06_m50_cand": b_m50_7, "m8_06_m50_b3": b_m50_5,
            "m8_09_upper_oct_rec_cand": u_rec7, "m8_09_upper_oct_rec_b3": u_rec5,
            "m8_09_k_hat_cand": k809_7, "m8_09_k_hat_b3": k809_5,
            "m8_09_off50_cand": off809_7, "m8_09_off50_b3": off809_5,
        },
    }

    safety_checks: Dict[str, bool] = {
        "S1_custody_and_integrity": bool(s1_prelim),
        "S2_scale_inv_r0_and_oracle": s2_ok,
        "S3_inv_overlap_dur": s3_ok,
        "S4_zero_oracle_k_collapse": s4_ok,
        "S5_rest_oct_traps_density": s5_ok,
    }

    # G1..G6 decoupled generalization (cand a7 vs incumbent B3 a5; strictly ONE confirmatory test!)
    bt7 = a7["tier_a_by_tier"]
    bt5 = a5["tier_a_by_tier"]
    m5_7 = float(bt7.get("M5", {}).get("m50", 1.0 if dev_smoke else 0.0))
    m6_7 = float(bt7.get("M6", {}).get("m50", 0.0))
    m6_5 = float(bt5.get("M6", {}).get("m50", 0.0))
    m7_7 = float(bt7.get("M7", {}).get("m50", 0.0))
    m7_5 = float(bt5.get("M7", {}).get("m50", 0.0))
    m8_7 = float(bt7.get("M8", {}).get("m50", 0.0))
    m8_5 = float(bt5.get("M8", {}).get("m50", 0.0))

    has_f = bool(s7_f.get("n", 0) > 0 and s5_f.get("n", 0) > 0)
    conf_sig = bool(math.isfinite(float(confirmatory_t_p1)) and float(confirmatory_t_p1) < 0.05)
    gen_checks: Dict[str, bool] = {
        "G1_all24_m50_snd": bool(_ge_d(s7_all["m50_snd"], s5_all["m50_snd"], 0.0030) and conf_sig),
        "G2_faithful14_m50_snd": bool(_ge_d(s7_f["m50_snd"], s5_f["m50_snd"], 0.0030)) if has_f else bool(dev_smoke),
        "G3_off50_snd": bool(_ge_d(s7_all["off50_snd"], s5_all["off50_snd"], 0.0100)),
        "G4_fr100_snd": bool(
            _ge_d(s7_all["fr100_snd"], s5_all["fr100_snd"], -0.0080)
            and _ge_d(s7_all["fr100_snd"], s2_all["fr100_snd"], 0.0000)
            and _ge_d(s7_all["fr100_snd"], s3_all["fr100_snd"], -0.0050)
        ),
        "G5_track_f1_snd": bool(
            _ge_d(s7_all["track_f1_snd"], s5_all["track_f1_snd"], 0.0000)
            and _ge_d(s7_all["track_f1_snd"], s2_all["track_f1_snd"], 0.0000)
            and _ge_d(s7_all["track_f1_snd"], s3_all["track_f1_snd"], 0.0000)
        ),
        "G6_ta9_m5_m6_m7_m8": bool(
            _ge_d(a7["tier_a_macro_9"], a5["tier_a_macro_9"], 0.0050)
            and _ge_d(m5_7, 0.8500)
            and _ge_d(m6_7, m6_5, -0.0150)
            and _ge_d(m7_7, m7_5, -0.0050)
            and _ge_d(m8_7, m8_5, 0.0100)
        ),
    }

    cf_faith = bool(_ge_d(s7_f["m50_snd"], s1_f["m50_snd"], 0.0000)) if (has_f and s1_f.get("n", 0) > 0) else bool(dev_smoke)
    cont_floor: Dict[str, bool] = {
        "C1_m50_ge_b1": _ge_d(s7_all["m50_snd"], s1_all["m50_snd"], 0.0000),
        "C2_faithful_ge_b1": cf_faith,
        "C3_off50_ge_b1": _ge_d(s7_all["off50_snd"], s1_all["off50_snd"], 0.0000),
        "C4_fr100_ge_b1": _ge_d(s7_all["fr100_snd"], s1_all["fr100_snd"], 0.0000),
        "C5_track_f1_ge_b1": _ge_d(s7_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0000),
        "C6_ta9_ge_b1": _ge_d(a7["tier_a_macro_9"], a1["tier_a_macro_9"], 0.0000),
    }

    faithful_nonreg = bool(_ge_d(s7_f["m50_snd"], s5_f["m50_snd"], 0.0000)) if has_f else bool(dev_smoke)
    g6_sub_nonreg = bool(
        _ge_d(m5_7, 0.8500)
        and _ge_d(m6_7, m6_5, -0.0150)
        and _ge_d(m7_7, m7_5, -0.0050)
        and _ge_d(m8_7, m8_5, 0.0000)
    )
    verdict = compute_f009_verdict(
        safety_checks, gen_checks, cont_floor, s2_all, s3_all, s5_all, s7_all,
        a5["tier_a_macro_9"], a7["tier_a_macro_9"],
        conf_sig=conf_sig, faithful_nonreg=faithful_nonreg, g6_sub_nonreg=g6_sub_nonreg,
    )
    dens_bounds = {"macro": [0.45, 1.40], "micro": [0.40, 1.40], "dens_min_lo": dens_min_lo, "dens_max_hi": dens_max_hi}
    return safety_checks, s5_detail, gen_checks, cont_floor, verdict, dens_bounds


def compute_f009_verdict(
    sc: Dict[str, bool],
    gc: Dict[str, bool],
    cf: Dict[str, bool],
    s2_all: Dict[str, Any],
    s3_all: Dict[str, Any],
    s5_all: Dict[str, Any],
    s7_all: Dict[str, Any],
    ta9_b3: float,
    ta9_cand: float,
    conf_sig: bool = False,
    faithful_nonreg: bool = False,
    g6_sub_nonreg: bool = False,
) -> str:
    if not all(sc.values()):
        return "FAIL (keep B3)"
    beat_archived = bool(_ge_d(s7_all["m50_snd"], s2_all["m50_snd"], 0.0000) and _ge_d(s7_all["m50_snd"], s3_all["m50_snd"], 0.0000))
    if all(gc.values()) and all(cf.values()) and beat_archived:
        return "PASS (promote B4)"
    # v1.1 ([M-N3]/[Mu-N1]/cold-start #1): NO promotion without confirmatory p1_gt < 0.05,
    # faithful_14 non-regression, G6 M5..M8 floors, and full C1..C6 continuity floor.
    if (
        bool(conf_sig)
        and _ge_d(s7_all["m50_snd"], s5_all["m50_snd"], 0.0020)
        and bool(faithful_nonreg)
        and gc["G3_off50_snd"]
        and gc["G4_fr100_snd"]
        and _ge_d(s7_all["track_f1_snd"], s5_all["track_f1_snd"], -0.0050)
        and _ge_d(ta9_cand, ta9_b3, 0.0000)
        and bool(g6_sub_nonreg)
        and all(cf.values())
        and beat_archived
    ):
        return "PARTIAL (promote B4)"
    if (
        (_gt_d(s7_all["m50_snd"], s5_all["m50_snd"], 0.0000) or gc["G3_off50_snd"])
        and _ge_d(s7_all["m50_snd"], s5_all["m50_snd"], -0.0020)
        and bool(cf["C1_m50_ge_b1"])
        and bool(cf["C5_track_f1_ge_b1"])
    ):
        return "PARTIAL (keep B3)"
    return "FAIL (keep B3)"


# ---------------------------------------------------------------------------
# In-Process Clean-Room Recount (`G05_CONTRACT.md:L176`, `D-E081-4`)
# ---------------------------------------------------------------------------
def _clean_room_recount(
    pred_path: Path,
    ta_man_p: Path,
    tb_dir: Path,
    tb_slug_map: Dict[str, str],
    tb_pub: Dict[str, Dict[str, Any]],
    ta_pub: Dict[str, Dict[str, Any]],
    all_key: str,
    res_payload: Dict[str, Any],
    ev_g05: Any,
    ev_g04: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
    g03_s2_m: Any,
) -> Dict[str, Any]:
    """Independently re-read predictions & GT from disk and recount ALL core arms + S/G/C/verdict."""
    preds_disk = load_json_strict(pred_path)["predictions"]
    ma = load_json_strict(ta_man_p)
    ta_by_eid = {str(r["excerpt_id"]): r for r in ma["records"]}

    tb_gt_cache: Dict[str, Tuple[List[Dict[str, Any]], float]] = {}
    for key in sorted(tb_pub.keys()):
        slug = tb_slug_map[key]
        am = load_json_strict(tb_dir / "arrangements" / slug / "arrangement_meta.json")
        tb_gt_cache[key] = (ev_g05._notes_variant_g05(am["notes"], "snd"), float(am["duration_s"]))

    mismatches: List[str] = []
    recounted_m50_by_arm: Dict[str, List[float]] = {}
    for aid in RECOUNT_ARMS:
        if aid not in res_payload["arms"]:
            mismatches.append(f"missing arm {aid}")
            continue
        m50_l: List[float] = []
        m50_f: List[float] = []
        off50_l: List[float] = []
        fr100_l: List[float] = []
        tf1_l: List[float] = []
        for key in sorted(tb_pub.keys()):
            gt_snd, dur = tb_gt_cache[key]
            ev = preds_disk[key][aid]
            f1 = round(float(ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)["f1"]), 4)
            o50 = round(float(ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)["f1"]), 4)
            g100 = g03_s2_m.events_to_grid100(ev, dur)
            fr = round(float(b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10).get("frame_f1", 0.0)), 4)
            tf1 = float(ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)["track_f1"])
            m50_l.append(f1); off50_l.append(o50); fr100_l.append(fr); tf1_l.append(tf1)
            if tb_pub[key]["is_faithful_mix"]:
                m50_f.append(f1)
        recounted_m50_by_arm[aid] = m50_l
        sl = res_payload["arms"][aid]["tier_b_slices"][all_key]
        for lbl, vals, k in (
            ("m50_snd", m50_l, "m50_snd"),
            ("off50_snd", off50_l, "off50_snd"),
            ("fr100_snd", fr100_l, "fr100_snd"),
            ("track_f1_snd", tf1_l, "track_f1_snd"),
        ):
            rc = round(float(np.mean(vals)), 4) if vals else 0.0
            got = float(sl.get(k, 0.0))
            if rc != got:
                mismatches.append(f"{aid} {all_key} {lbl}: rc={rc} != got={got}")
        if m50_f:
            rc_f = round(float(np.mean(m50_f)), 4)
            got_f = float(res_payload["arms"][aid]["tier_b_slices"]["faithful_mixes"].get("m50_snd", 0.0))
            if rc_f != got_f:
                mismatches.append(f"{aid} faithful m50_snd: rc={rc_f} != got={got_f}")

        by_tier: Dict[str, List[float]] = collections.defaultdict(list)
        ta_rest_rows: List[Dict[str, Any]] = []
        for key in sorted(ta_pub.keys()):
            eid = ta_pub[key]["excerpt_id"]
            rec = ta_by_eid[eid]
            ev = preds_disk[key][aid]
            by_tier[str(rec["tier"])].append(round(float(ev_g02.match_mirex_events(rec["notes"], ev, 0.050, False)["f1"]), 4))
            g100 = g03_s2_m.events_to_grid100(ev, float(rec["duration_s"]))
            rfp, rtot = ev_g04._count_rest(g100, rec.get("rest_windows_s", []))
            ta_rest_rows.append({
                "excerpt_id": eid, "rest_class": rec.get("rest_class"),
                "rest_twin_group": rec.get("rest_twin_group"), "rest_fp": rfp, "rest_tot": rtot,
            })
        g9 = [round(float(np.mean(by_tier[t])), 4) for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0") if t in by_tier]
        rc_ta9 = round(float(np.mean(g9)), 4) if g9 else 0.0
        got_ta9 = float(res_payload["arms"][aid]["tier_a_macro_9"])
        if rc_ta9 != got_ta9:
            mismatches.append(f"{aid} TA9: rc={rc_ta9} != got={got_ta9}")
        for sub_t in ("M5", "M6", "M7", "M8"):
            if sub_t in by_tier:
                rc_st = round(float(np.mean(by_tier[sub_t])), 4)
                got_st = float(res_payload["arms"][aid]["tier_a_by_tier"][sub_t]["m50"])
                if rc_st != got_st:
                    mismatches.append(f"{aid} TA {sub_t} m50: rc={rc_st} != got={got_st}")
        rc_rd = ev_g04._summarize_rest_decoupled(ta_rest_rows)
        got_rd = res_payload["arms"][aid]["tier_a_rest_decoupled"]
        for rk in ("dedicated_trap_fp", "dedicated_trap_tot", "mixed_reverb_dedup_fp", "mixed_reverb_dedup_tot"):
            if int(rc_rd[rk]) != int(got_rd[rk]):
                mismatches.append(f"{aid} rest {rk}: rc={rc_rd[rk]} != got={got_rd[rk]}")

    # Re-verify confirmatory one-sided paired-t & all S5/G/C/verdict flags
    rc_conf_p1 = 1.0
    if SOLE_HEADLINE_ARM in recounted_m50_by_arm and INCUMBENT_ARM in recounted_m50_by_arm:
        a = np.asarray(recounted_m50_by_arm[SOLE_HEADLINE_ARM], dtype=np.float64)
        b = np.asarray(recounted_m50_by_arm[INCUMBENT_ARM], dtype=np.float64)
        d = np.round(a - b, 12) + 0.0
        if len(d) >= 2 and float(np.std(d, ddof=1)) > 0.0:
            rc_conf_p1 = float(stats.ttest_1samp(d, 0.0, alternative="greater").pvalue)
        elif len(d) >= 2:
            rc_conf_p1 = 0.0 if float(np.mean(d)) > 0.0 else 1.0
        got_p1 = float(res_payload["confirmatory_test"]["p1_gt"])
        if not math.isclose(rc_conf_p1, got_p1, rel_tol=1e-9, abs_tol=1e-12):
            mismatches.append(f"confirmatory_t p1_gt: rc={rc_conf_p1} != got={got_p1}")

    arms = res_payload["arms"]
    rc_sc, rc_s5d, rc_gc, rc_cf, rc_verd, _ = evaluate_f009_gates(
        arms["arm1_b1"], arms["arm2_b2_c1v2_d15"], arms["arm3_g3s2_f3_frame_d15"],
        arms[INCUMBENT_ARM], arms[SOLE_HEADLINE_ARM], all_key,
        res_payload["oracle_r0_scale_inv"], float(res_payload["f1_max_inv_delta"]),
        int(res_payload["oracle_k_arm7"]["collapses"]), int(res_payload["oracle_k_arm7"]["checked"]),
        rc_conf_p1,
        s1_prelim=bool(res_payload["safety_checks"]["S1_custody_and_integrity"]),
        dev_smoke=(res_payload["mode"] == "DEV_SMOKE"),
    )
    for k, v in rc_sc.items():
        if bool(v) != bool(res_payload["safety_checks"][k]):
            mismatches.append(f"S-gate {k}: rc={v} != got={res_payload['safety_checks'][k]}")
    for k, v in rc_s5d["gating_clauses"].items():
        if bool(v) != bool(res_payload["s5_detail"]["gating_clauses"][k]):
            mismatches.append(f"S5-clause {k}: rc={v} != got={res_payload['s5_detail']['gating_clauses'][k]}")
    for k, v in rc_gc.items():
        if bool(v) != bool(res_payload["generalization_checks"][k]):
            mismatches.append(f"G-gate {k}: rc={v} != got={res_payload['generalization_checks'][k]}")
    for k, v in rc_cf.items():
        if bool(v) != bool(res_payload["continuity_floor"][k]):
            mismatches.append(f"C-gate {k}: rc={v} != got={res_payload['continuity_floor'][k]}")
    if rc_verd != res_payload["headline_verdict"]:
        mismatches.append(f"verdict: rc={rc_verd} != got={res_payload['headline_verdict']}")

    return {
        "recount_arms": list(RECOUNT_ARMS),
        "recount_mismatches": len(mismatches),
        "mismatch_details": mismatches,
        "recount_confirmatory_p1_gt": rc_conf_p1,
        "recount_verdict": rc_verd,
    }


# ---------------------------------------------------------------------------
# Oracle Helpers & Sticky Spawned Worker (Phase A + Phase B)
# ---------------------------------------------------------------------------
def _extract_oracle_frames(wav: np.ndarray, sr: int, clusters: Sequence[float], bank: Any) -> List[Dict[str, Any]]:
    dur_total = len(wav) / float(sr)
    out: List[Dict[str, Any]] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
        hi_t = max(lo_t, t_hi)
        c_pts = np.unique(np.clip(np.linspace(lo_t, hi_t, 3), 0.0, max(0.0, dur_total - 0.01)) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
        t_sp = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
        out.append({
            "v6": np.mean(ex["V_mr"], axis=0),
            "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0),
            "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"],
            "mod_band_db": ex["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": t_sp,
        })
    return out


def _int_only(d: Dict[str, Any]) -> Dict[str, int]:
    return {
        str(k): int(v)
        for k, v in d.items()
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool) and "_post_d15" not in str(k)
    }


def _worker_loop(
    wid: int,
    branch_dir: str,
    dev_smoke: bool,
    cal_pack: Dict[str, Any],
    work_q: Any,
    cmd_q: Any,
    res_q: Any,
) -> None:
    """Sticky spawned worker: strictly isolated, live & uncached (`fe_in=None, fe10_in=None, proxy_cache=None`)."""
    try:
        forb = FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA
        if dev_smoke:
            forb = forb + ("blind_v5", "tier_a_blind_v5", "tier_b_blind_v5", _PRIV_TOK)
        install_audit_guard(
            forb,
            label=f"BLIND_V5_W{wid}",
            allow_public_receipts=False,
            worker_audio_only_blind=(not dev_smoke),
        )
        assert __debug__, "Worker MUST NOT run with -O / PYTHONOPTIMIZE"

        t_init = time.perf_counter()
        br = Path(branch_dir)
        obs_g5s3 = _load_mod_sha_verified(
            "g05_s3_obs_bw",
            br / "studies/G05_S3_clustering_rep/g05_s3_observer.py",
            EXPECTED_PUBLIC_SHAS["G05_S3"],
        )
        ev_g05 = _load_mod_sha_verified(
            "eval_g05_dev_bw",
            br / "benchmarks/G05/eval_g05_dev.py",
            EXPECTED_PUBLIC_SHAS["eval_g05_dev"],
        )
        par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        # All 12 upstream parent SHAs are verified inside load_parents(verify_sha=True) ([C-N10]).
        b1, s1b, s2b, s3a, s3b = par["b1"], par["s1b"], par["s2b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2, g04_s3 = par["g03_s1"], par["g03_s2"], par["g04_s2"], par["g04_s3"]
        s1_par = {"b1": b1, "s3a": s3a}
        s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}

        # Caller guards inside EVERY worker
        f3_frame_cfg = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
        assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_d_tilt) and (not f3_frame_cfg.use_c1)
        cfg_b2 = g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
        cfg_na = g03_s2.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
        cfg_fr = g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
        b3_s3b, b3_g4, b3_s2, b3_s3 = build_and_assert_b3_cfgs(g04_s3, s3_par)
        up6, cfg_s2b, cfg_cand = build_and_assert_g05s3_cfgs(obs_g5s3, par)
        u_s3b, u_g4, u_s2, u_s3, u_s1, u_s2g = up6

        bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
        bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
        bank48_s3 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441_s3 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48_b1, cal441_b1 = cal_pack["cal48_b1"], cal_pack["cal441_b1"]
        cal48_g3, cal441_g3 = cal_pack["cal48_g3"], cal_pack["cal441_g3"]
        cal48_g4, cal441_g4 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        init_s = round(time.perf_counter() - t_init, 2)

        res_q.put(("READY", wid, init_s))
        # E2 fix: explicit barrier so `phase_a_wall_s >= max(worker_pa_wall_s)`
        start_msg = cmd_q.get()
        if start_msg[0] == "STOP":
            return
        assert start_msg[0] == "START_PHASE_A", f"Expected START_PHASE_A, got {start_msg[0]}"

        store: Dict[str, Dict[str, Any]] = {}
        my_keys: List[Tuple[str, str]] = []
        t_pa_w = time.perf_counter()
        while True:
            it = work_q.get()
            if it is None:
                break
            assert set(it.keys()) == set(WORKER_IPC_KEYS), f"Unexpected IPC keys: {sorted(it.keys())}"
            key = str(it["key"])
            suite = str(it["suite"])
            sr = int(it["sr"])
            wav = _load_audio(Path(str(it["audio_abs"])), sr=sr, scale=float(it["scale"]))
            my_keys.append((key, suite))

            bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
            bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)

            # Arm 1: B1 (continuity floor)
            t0 = time.perf_counter()
            ev_b1_r, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
            ev_b1 = _strip_events(ev_b1_r)
            w_b1 = round(time.perf_counter() - t0, 2)

            # Arm 2: B2 (archived prior champ)
            t0 = time.perf_counter()
            ev_b2_s3b, _, dg_b2 = g03_s2.run_g03s2_track(
                wav, bs3, cg3, cfg_b2, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
            )
            cl_b2, inv_b2 = g03_s2.cluster_events_s2b(wav, ev_b2_s3b, bs3, cg3, s3_par, fe=None, variants=("D15",))
            ev_b2_d15 = _strip_events(cl_b2["D15"])
            ev_b2_s3b_s = _strip_events(ev_b2_s3b)
            w_b2 = round(time.perf_counter() - t0, 2)

            # Arm 2 [DIAG]: B2 no_async
            t0 = time.perf_counter()
            ev_na_s3b, _, dg_na = g03_s2.run_g03s2_track(
                wav, bs3, cg3, cfg_na, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
            )
            cl_na, inv_na = g03_s2.cluster_events_s2b(wav, ev_na_s3b, bs3, cg3, s3_par, fe=None, variants=("D15",))
            ev_na_d15 = _strip_events(cl_na["D15"])
            w_na = round(time.perf_counter() - t0, 2)

            # Arm 3: G03-S2 (archived companion)
            t0 = time.perf_counter()
            ev_g3_s3b, _, dg_g3 = g03_s2.run_g03s2_track(
                wav, bs3, cg3, cfg_fr, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
            )
            cl_g3, inv_g3 = g03_s2.cluster_events_s2b(wav, ev_g3_s3b, bs3, cg3, s3_par, fe=None, variants=("D15",))
            ev_g3_d15 = _strip_events(cl_g3["D15"])
            ev_g3_s3b_s = _strip_events(ev_g3_s3b)
            w_g3 = round(time.perf_counter() - t0, 2)

            # Arm 5: B3 (INCUMBENT CHAMPION)
            t0 = time.perf_counter()
            ev_b3_s3b, _, dg_b3 = g04_s3.run_g04s3_track(
                wav=wav, bank=bs3, cal=cg4, s2_cfg=b3_s2, s3b_cfg=b3_s3b, g4_cfg=b3_g4, s3_cfg=b3_s3,
                parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
                proxy_cache=None, nmf_model_in=None,
            )
            assert int(dg_b3.get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on B3 {key}"
            cl_b3, inv_b3 = g04_s2.cluster_events_s2b(wav, ev_b3_s3b, bs3, cg4, s3_par, fe=None, variants=("D15",))
            ev_b3_d15 = _strip_events(cl_b3["D15"])
            ev_b3_s3b_s = _strip_events(ev_b3_s3b)
            w_b3 = round(time.perf_counter() - t0, 2)

            # Arm 6 [DIAG-ONLY]: s2b_a1a_a2b_postd15 (G05-S2 chassis, zero added lookahead)
            t0 = time.perf_counter()
            ev_a6_pre, _, dg_a6_base = obs_g5s3.run_g05s3_track(
                wav=wav, bank=bs3, cal=cg4,
                s2_cfg=u_s2, s3b_cfg=u_s3b, g4_cfg=u_g4, s3_cfg=u_s3,
                s1_cfg=u_s1, s2_g05_cfg=u_s2g, s3_g05_cfg=cfg_s2b,
                parents=par, fe_in=None, fe10_in=None, return_grid=False, proxy_cache=None,
            )
            assert int(dg_a6_base.get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on arm6 {key}"
            ev_a6_cl, inv_a6, _ = obs_g5s3.cluster_events_g05s3(
                wav, ev_a6_pre, bs3, cg4, cfg_s2b, par, fe=None, feats_in=None,
            )
            dg_a6_cl = copy.deepcopy(dg_a6_base)
            ev_a6_fin = _strip_events(obs_g5s3.apply_post_d15_hinge_g05s3(ev_a6_cl, dg_a6_cl, par))
            assert not dg_a6_cl["tracker"].get("_post_d15_pending", False), f"_post_d15_pending on arm6 {key}"
            dg_a6_un = copy.deepcopy(dg_a6_base)
            ev_a6_s3b = _strip_events(obs_g5s3.apply_post_d15_hinge_g05s3(ev_a6_pre, dg_a6_un, par))
            assert not dg_a6_un["tracker"].get("_post_d15_pending", False), f"_post_d15_pending on arm6_s3b {key}"
            w_a6 = round(time.perf_counter() - t0, 2)

            # Arm 7 [SOLE HEADLINE CONTENDER]: s3a_b1_flux_eo
            t0 = time.perf_counter()
            ev_a7_pre, _, dg_a7_base = obs_g5s3.run_g05s3_track(
                wav=wav, bank=bs3, cal=cg4,
                s2_cfg=u_s2, s3b_cfg=u_s3b, g4_cfg=u_g4, s3_cfg=u_s3,
                s1_cfg=u_s1, s2_g05_cfg=u_s2g, s3_g05_cfg=cfg_cand,
                parents=par, fe_in=None, fe10_in=None, return_grid=False, proxy_cache=None,
            )
            assert int(dg_a7_base.get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on arm7 {key}"
            ev_a7_cl, inv_a7, _ = obs_g5s3.cluster_events_g05s3(
                wav, ev_a7_pre, bs3, cg4, cfg_cand, par, fe=None, feats_in=None,
            )
            dg_a7_cl = copy.deepcopy(dg_a7_base)
            ev_a7_fin = _strip_events(obs_g5s3.apply_post_d15_hinge_g05s3(ev_a7_cl, dg_a7_cl, par))
            assert not dg_a7_cl["tracker"].get("_post_d15_pending", False), f"_post_d15_pending on arm7 {key}"
            dg_a7_un = copy.deepcopy(dg_a7_base)
            ev_a7_s3b = _strip_events(obs_g5s3.apply_post_d15_hinge_g05s3(ev_a7_pre, dg_a7_un, par))
            assert not dg_a7_un["tracker"].get("_post_d15_pending", False), f"_post_d15_pending on arm7_s3b {key}"
            w_a7 = round(time.perf_counter() - t0, 2)

            # Assert 0 proxy hits on g03_s2 arms as well (in case dict is populated)
            for tag, dg in (("b2", dg_b2), ("na", dg_na), ("g3", dg_g3)):
                assert int((dg or {}).get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on {tag} {key}"

            max_inv = max(float(inv_b2), float(inv_na), float(inv_g3), float(inv_b3), float(inv_a6), float(inv_a7))
            assert max_inv == 0.0, f"F1 invariance violation on {key}: {max_inv}"

            # Keep pre-hinge `ev_a7_pre` (stripped) in worker RAM for Phase B oracle_k (no cached bundle!)
            store[key] = {
                "wav": wav, "sr": sr, "bb1": bb1, "cb1": cb1,
                "bs3": bs3, "cg3": cg3, "cg4": cg4,
                "ev_a7_pre": _strip_events(ev_a7_pre),
            }

            caus_a6 = str(dg_a6_cl.get("causality", ""))
            caus_a7 = str(dg_a7_cl.get("causality", ""))
            assert caus_a6 == LOCKED_CFG_DICT["causality"]["arm6_s2b_diag"], f"causality_a6 mismatch on {key}: {caus_a6!r}"
            assert caus_a7 == LOCKED_CFG_DICT["causality"]["arm7_cand"], f"causality_a7 mismatch on {key}: {caus_a7!r}"
            payload = {
                "arm1_b1": ev_b1,
                "arm2_s3b": ev_b2_s3b_s,
                "arm2_b2_c1v2_d15": ev_b2_d15,
                "arm2_b2_no_async_d15": ev_na_d15,
                "arm3_s3b": ev_g3_s3b_s,
                "arm3_g3s2_f3_frame_d15": ev_g3_d15,
                "arm5_s3b": ev_b3_s3b_s,
                INCUMBENT_ARM: ev_b3_d15,
                "arm6_s3b": ev_a6_s3b,
                S2B_DIAG_ARM: ev_a6_fin,
                "arm7_s3b": ev_a7_s3b,
                SOLE_HEADLINE_ARM: ev_a7_fin,
                "f1_inv_delta": max_inv,
                "wall_s": {"b1": w_b1, "b2": w_b2, "no_async": w_na, "g3": w_g3, "b3": w_b3, "a6": w_a6, "a7": w_a7},
                "proxy": {
                    "arm1_b1": {"n_proxy_cache_hits": 0, "n_calls": 0, "n_fit_frames": 0},
                    "arm2_b2_c1v2_d15": _int_only((dg_b2 or {}).get("proxy", {})),
                    "arm2_b2_no_async_d15": _int_only((dg_na or {}).get("proxy", {})),
                    "arm3_g3s2_f3_frame_d15": _int_only((dg_g3 or {}).get("proxy", {})),
                    INCUMBENT_ARM: _int_only((dg_b3 or {}).get("proxy", {})),
                    S2B_DIAG_ARM: _int_only((dg_a6_cl or {}).get("proxy", {})),
                    SOLE_HEADLINE_ARM: _int_only((dg_a7_cl or {}).get("proxy", {})),
                },
                "tracker_b3": _int_only((dg_b3 or {}).get("tracker", {})),
                "tracker_a6": _int_only((dg_a6_cl or {}).get("tracker", {})),
                "tracker_a7": _int_only((dg_a7_cl or {}).get("tracker", {})),
                "causality_a6": str(dg_a6_cl.get("causality", "")),
                "causality_a7": str(dg_a7_cl.get("causality", "")),
            }
            assert not _contains_post_d15_key(payload), f"_post_d15 key leaked in worker payload for {key}"
            res_q.put(("PHASE_A_ITEM", wid, key, payload))
            if suite == "TB":
                print(
                    f"  [Phase A W{wid:02d}] {key} wall b1={w_b1}s b2={w_b2}s na={w_na}s g3={w_g3}s b3={w_b3}s a6={w_a6}s a7={w_a7}s",
                    flush=True,
                )

        res_q.put(("PHASE_A_DONE", wid, round(time.perf_counter() - t_pa_w, 2), [k for k, _ in my_keys]))

        # Wait for Phase B command or STOP
        while True:
            msg = cmd_q.get()
            if msg[0] == "STOP":
                break
            if msg[0] == "PHASE_B_ORACLE":
                batch: Dict[str, Dict[str, Any]] = msg[1]
                t_pb_w = time.perf_counter()
                for key, suite in my_keys:
                    st = store[key]
                    info = batch[key]
                    clusters = info["clusters"]
                    k_gt = int(info["k_gt"])
                    run_ok = bool(info["run_oracle_k"])
                    want_mr = bool(info["want_minrun"])

                    wav, sr = st["wav"], st["sr"]
                    bb1, cb1, bs3, cg3, cg4 = st["bb1"], st["cb1"], st["bs3"], st["cg3"], st["cg4"]
                    frs_b1 = _extract_oracle_frames(wav, sr, clusters, bb1)
                    frs_s3 = _extract_oracle_frames(wav, sr, clusters, bs3)

                    sc_b1 = np.zeros((len(clusters), 88), dtype=np.float64)
                    sc_c1 = np.zeros((len(clusters), 88), dtype=np.float64)
                    sc_f3 = np.zeros((len(clusters), 88), dtype=np.float64)
                    sc_sk = np.zeros((len(clusters), 88), dtype=np.float64)
                    for ci in range(len(clusters)):
                        fb = frs_b1[ci]
                        _, sb, _ = b1.infer_frame_s3a(
                            fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1,
                            h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"],
                        )
                        sc_b1[ci] = sb
                        fs = frs_s3[ci]
                        _, s1c, _ = s3a.infer_frame_g02s3a(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                            h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"],
                        )
                        sc_c1[ci] = s1c
                        _, sf3, _ = g03_s1.infer_frame_g03s1(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                            cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False,
                        )
                        sc_f3[ci] = sf3
                        _, ssk, _ = g04_s3.infer_frame_g04s3(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg4,
                            s2_cfg=b3_s2, f3_cfg=f3_frame_cfg,
                            h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s3_par, return_meta=False,
                            extra_cands=None, async_novelty=None,
                        )
                        sc_sk[ci] = ssk

                    mr_b1 = mr_c1 = mr_f3 = mr_sk = None
                    if want_mr and len(clusters) > 0:
                        mr_b1, mr_c1, mr_f3, mr_sk = ev_g05._eval_minrun_oracle_mats_4(
                            wav, sr, clusters, bb1, cb1, bs3, cg3, cg4,
                            b1, s3a, g03_s1, g04_s3, f3_frame_cfg, b3_s2, s1_par, s3_par,
                        )

                    ok_rec: Optional[Dict[str, int]] = None
                    if run_ok and k_gt >= 2 and len(st["ev_a7_pre"]) >= k_gt:
                        _, _, dgo = obs_g5s3.cluster_events_g05s3(
                            wav, st["ev_a7_pre"], bs3, cg4, cfg_cand, par, fe=None, feats_in=None, forced_k=k_gt,
                        )
                        ok_rec = {"k_hat": int(dgo.get("k_hat", 0)), "m_nodes": int(dgo.get("m_nodes", k_gt)), "k_gt": k_gt}

                    res_q.put(("PHASE_B_ITEM", wid, key, {
                        "sc_b1": sc_b1, "sc_c1": sc_c1, "sc_f3": sc_f3, "sc_sk": sc_sk,
                        "mr_b1": mr_b1, "mr_c1": mr_c1, "mr_f3": mr_f3, "mr_sk": mr_sk,
                        "oracle_k_arm7": ok_rec,
                    }))
                    if suite == "TB":
                        print(f"  [Phase B W{wid:02d}] {key} clusters={len(clusters)} minrun={want_mr} ok={ok_rec}", flush=True)
                res_q.put(("PHASE_B_DONE", wid, round(time.perf_counter() - t_pb_w, 2)))
    except Exception:
        res_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _poll_queue(procs: Sequence[Any], res_q: Any, deadline: float, phase: str) -> Any:
    import queue as _q
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            raise TimeoutError(f"[{phase}] Timed out waiting for workers")
        try:
            msg = res_q.get(timeout=min(10.0, rem))
        except _q.Empty:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    raise RuntimeError(f"[{phase}] Worker pid={p.pid} died with exitcode={p.exitcode}")
            continue
        if isinstance(msg, tuple) and msg and msg[0] == "ERR":
            raise RuntimeError(f"[{phase}] Worker {msg[1]} error:\n{msg[2]}")
        return msg


# ---------------------------------------------------------------------------
# CLI & Validation (`D-E081-4`, `G05_CONTRACT.md:L173`)
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="F-009 one-shot live uncached G05 blind_v5 evaluator.")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--tier-a-dir", type=Path, default=None)
    p.add_argument("--tier-b-dir", type=Path, default=None)
    p.add_argument("--private-seal-a", type=Path, default=None)
    p.add_argument("--private-seal-b", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--worker-timeout-s", type=float, default=14400.0)
    p.add_argument("--expected-lock-sha", type=str, default="")
    p.add_argument("--expected-eval-sha", type=str, default="")
    p.add_argument("--dev-smoke", action="store_true")
    p.add_argument("--smoke-limit-a", type=int, default=0)
    p.add_argument("--smoke-limit-b", type=int, default=0)
    return p


def _is_hex64(s: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", (s or "").strip().lower()))


def _validate_cli_and_args(args: argparse.Namespace) -> None:
    if args.selftest:
        return
    if args.tier_a_dir is None or args.tier_b_dir is None:
        raise ValueError("--tier-a-dir and --tier-b-dir are required unless --selftest")
    if (args.smoke_limit_a > 0 or args.smoke_limit_b > 0) and not args.dev_smoke:
        raise ValueError("--smoke-limit-a/--smoke-limit-b require --dev-smoke")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if not args.dev_smoke:
        if args.private_seal_a is None or args.private_seal_b is None:
            raise ValueError("Live mode requires --private-seal-a and --private-seal-b")
        if not _is_hex64(args.expected_lock_sha):
            raise ValueError("Live mode requires full 64-hex --expected-lock-sha")
        if not _is_hex64(args.expected_eval_sha):
            raise ValueError("Live mode requires full 64-hex --expected-eval-sha")
        if int(args.workers) < 12:
            raise ValueError("Live mode requires --workers >= 12 (G05_CONTRACT.md:L177)")
        if float(args.worker_timeout_s) < 600.0:
            raise ValueError("Live mode requires --worker-timeout-s >= 600.0")


# ---------------------------------------------------------------------------
# Self-Test (18 Checks; ZERO blind_v5 reads!)
# ---------------------------------------------------------------------------
def _crash_worker_target() -> None:
    os._exit(17)


def _ast_verify_no_cache(src_path: Path) -> None:
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            raise AssertionError(f"Top-level side-effect Expr at line {node.lineno}")
        if isinstance(node, ast.If):
            t = ast.unparse(node.test)
            if t != "__name__ == '__main__'":
                raise AssertionError(f"Unexpected top-level If at line {node.lineno}: {t}")
    # Verify every tracker call explicitly passes fe_in=None, fe10_in=None, and (for g04/g05) proxy_cache=None
    counts = {"run_g03s2_track": 0, "run_g04s3_track": 0, "run_g05s3_track": 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn in counts:
                counts[fn] += 1
                kws = {kw.arg: kw.value for kw in node.keywords}
                if None in kws:
                    raise AssertionError(f"{fn} line {node.lineno} forbids **kwargs")
                for req_k in ("fe_in", "fe10_in"):
                    if req_k not in kws or not (isinstance(kws[req_k], ast.Constant) and kws[req_k].value is None):
                        raise AssertionError(f"{fn} line {node.lineno} must explicitly pass {req_k}=None")
                if fn in ("run_g04s3_track", "run_g05s3_track"):
                    if "proxy_cache" not in kws or not (isinstance(kws["proxy_cache"], ast.Constant) and kws["proxy_cache"].value is None):
                        raise AssertionError(f"{fn} line {node.lineno} must explicitly pass proxy_cache=None")
            if fn in ("make_s3a_proxy_g05s3", "make_s3a_proxy_g04s3"):
                raise AssertionError(f"Direct {fn} call forbidden at line {node.lineno}")
            if fn == "cluster_events_s2b":
                kws = {kw.arg: kw.value for kw in node.keywords}
                if "fe" not in kws or not (isinstance(kws["fe"], ast.Constant) and kws["fe"].value is None):
                    raise AssertionError(f"{fn} line {node.lineno} must explicitly pass fe=None")
            if fn == "cluster_events_g05s3":
                kws = {kw.arg: kw.value for kw in node.keywords}
                for req_k in ("fe", "feats_in"):
                    if req_k not in kws or not (isinstance(kws[req_k], ast.Constant) and kws[req_k].value is None):
                        raise AssertionError(f"{fn} line {node.lineno} must explicitly pass {req_k}=None")
    assert counts["run_g03s2_track"] >= 3 and counts["run_g04s3_track"] >= 1 and counts["run_g05s3_track"] >= 2, f"Unexpected tracker call counts: {counts}"


def run_selftest() -> int:
    t0 = time.perf_counter()
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    P = _paths()

    # [1] & [2] AST top-level expr + no-cache CLI/AST verification
    _ast_verify_no_cache(P["self"])
    parser = _build_parser()
    for act in parser._actions:
        for opt in act.option_strings:
            ol = opt.lower()
            assert not any(bad in ol for bad in ("reuse", "proxy", "cache", "t11", "t15")), f"Forbidden CLI flag: {opt}"
    print("[ST 01/18] PASS AST top-level clean & zero-cache explicit kwargs")
    print("[ST 02/18] PASS Zero reuse/proxy/cache CLI flags")

    # [3] CLI validation
    for bad_argv in (
        [],
        ["--tier-a-dir", "a", "--tier-b-dir", "b"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--workers", "8"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--smoke-limit-a", "2"],
    ):
        try:
            _validate_cli_and_args(parser.parse_args(bad_argv))
            raise AssertionError(f"Expected ValueError for {bad_argv}")
        except ValueError:
            pass
    _validate_cli_and_args(parser.parse_args([
        "--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb",
        "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--workers", "15",
    ]))
    _validate_cli_and_args(parser.parse_args(["--tier-a-dir", "a", "--tier-b-dir", "b", "--dev-smoke", "--workers", "2", "--smoke-limit-a", "2", "--smoke-limit-b", "1"]))
    print("[ST 03/18] PASS CLI live/dev-smoke validation (incl. mandatory --expected-eval-sha & workers>=12)")

    # [4] All 47 public SHAs + g05_seal_a/b cross-check
    bad_shas = []
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        got = sha256_file(P[k])
        if got != exp:
            bad_shas.append((k, got, exp))
    assert not bad_shas, f"Public SHA mismatches: {bad_shas}"
    sa = load_json_strict(P["g05_seal_a"])
    sb = load_json_strict(P["g05_seal_b"])
    assert sa["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_a"]
    assert sb["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_b"]
    assert sa["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g05_priv_seal_a"]
    assert sb["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g05_priv_seal_b"]
    assert _check_seal_unopened(P["g05_seal_a"], is_public=True)["ok"]
    assert _check_seal_unopened(P["g05_seal_b"], is_public=True)["ok"]
    assert sha256_file(P["branch"] / "benchmarks/G05/tier_a_dev/manifest.json") == EXPECTED_DEV_MANIFEST_SHAS["manifest_a"]
    assert sha256_file(P["branch"] / "benchmarks/G05/tier_b_dev/manifest.json") == EXPECTED_DEV_MANIFEST_SHAS["manifest_b"]
    print(f"[ST 04/18] PASS {len(EXPECTED_PUBLIC_SHAS)}/{len(EXPECTED_PUBLIC_SHAS)} public SHAs + G05 public seals + dev manifests")

    # [5] Audit hook unit checks (main vs worker live vs worker dev-smoke, args[:2])
    hm = _make_audit_hook(FORBIDDEN_MAIN, "ST_MAIN", allow_public_receipts=True)
    hw_live = _make_audit_hook(FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA, "ST_WL", allow_public_receipts=False, worker_audio_only_blind=True)
    hw_dev = _make_audit_hook(FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA + ("blind_v5", "tier_a_blind_v5", "tier_b_blind_v5", _PRIV_TOK), "ST_WD")
    for hk, ev, args in (
        (hm, "open", ("/x/general_separator_bank/a.wav", "rb")),
        (hm, "open", ("/x/tier_a_blind_v4/manifest.json", "r")),
        (hm, "open", (f"/x/{_PRIV_TOK}/g05/expansion_bank/a.wav", "rb")),
        (hm, "os.rename", ("/tmp/ok", f"/x/{_PRIV_TOK}/g04/x")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_b_blind_v5/manifest.json", "r")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_b_blind_v5/foo/bar.json", "r")),
        (hw_live, "os.listdir", (f"/x/{_PRIV_TOK}/g05/tier_b_blind_v5",)),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/a.npy", "wb")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/a.npy", None, os.O_WRONLY | os.O_CREAT)),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/a.npy", None, os.O_RDWR)),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/a.npy", None, os.O_TRUNC)),
        (hm, "open", ("/branch/benchmarks/g04/tier_a_g04_blind_seal_receipt.json", "wb", 0)),
        (hm, "open", ("/branch/studies/g04_s3_integration/eval_g04_blind_v4.py", "w", 0)),
        (hm, "open", ("/branch/benchmarks/g05/tier_a_g05_blind_seal_receipt.json", None, os.O_WRONLY)),
        (hm, "open", ("/x/ab-lab/studies/g05_s3_clustering_rep/eval_g05_blind_v5.py", "rb", 0)),
        (hm, "open", ("/x/exclude_hashes_g05.json", "rb", 0)),
        (hm, "open", ("/x/gdrive_client.json", "rb", 0)),
        (hw_dev, "open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/a.npy", "rb")),
    ):
        try:
            hk(ev, args)
            raise AssertionError(f"Audit hook failed to block {(ev, args)}")
        except PermissionError:
            pass
    hm("open", ("/branch/benchmarks/g04/tier_a_g04_blind_seal_receipt.json", "rb"))
    hw_live("open", (f"/x/{_PRIV_TOK}/g05/tier_a_blind_v5/audio/01.npy", "rb"))
    hw_live("open", (f"/x/{_PRIV_TOK}/g05/tier_b_blind_v5/arrangements/s/mix.wav", "rb"))
    print("[ST 05/18] PASS Audit hook (16 FS events, args[:2], worker audio-only blind restriction)")

    # [6] Comparators
    assert _ge_d(0.2196, 0.2143, 0.0053) and _gt_d(0.2196, 0.2143, 0.0052) and _le_d(0.3605, 0.3641, -0.0036)
    print("[ST 06/18] PASS 6-dp IEEE-754 tie comparators")

    # [7] Mixed reverb & R0_06 helpers
    assert mixed_reverb_s5_pass(0, 0) == (True, 0) and mixed_reverb_s5_pass(1, 0) == (False, 0)
    assert mixed_reverb_s5_pass(0, 3) == (True, 0) and mixed_reverb_s5_pass(1, 4) == (True, 1) and mixed_reverb_s5_pass(2, 4) == (False, 1)
    assert r0_06_trem_s5_pass(3, 2) == (True, 3) and r0_06_trem_s5_pass(4, 2) == (False, 3) and r0_06_trem_s5_pass(4, 3) == (True, 4)
    print("[ST 07/18] PASS S5 mixed_reverb & R0_06 multishift helpers")

    # [8] & [9] evaluate_f009_gates + 4-branch verdict + E81-G1 M8_09/M8_06
    def _mk_arm(m50, off50, fr, tf1, ta9, m8=0.92, m806_o=1, m806_tw=1, m806_m50=0.75, m809_r=1.0, m809_k=1, sh=0, dmin=0.33, dmax=1.91):
        return {
            "tier_b_slices": {
                "all_24": {"n": 24, "m50_snd": m50, "off50_snd": off50, "fr100_snd": fr, "track_f1_snd": tf1, "density_macro": 0.73, "density_micro": 0.64, "dens_min": dmin, "dens_max": dmax},
                "faithful_mixes": {"n": 14, "m50_snd": m50 + 0.04},
            },
            "tier_a_macro_9": ta9,
            "tier_a_by_tier": {"M5": {"m50": 1.0}, "M6": {"m50": 0.89}, "M7": {"m50": 0.85}, "M8": {"m50": m8}},
            "tier_a_rest_decoupled": {"dedicated_trap_fp": 0, "dedicated_trap_tot": 35, "mixed_reverb_dedup_fp": 0, "mixed_reverb_dedup_tot": 51, "per_item": {}},
            "r0_scale_inv_g05": {"events_identical": True, "tracks_exact": True, "track_partition_ari": 1.0, "max_dt_on": 0.0, "max_dt_off": 0.0},
            "r0_06_multishift": {"shifts": {k: {"clack_ev": 1, "trem_ev": 2} for k in R0_06_MULTISHIFT_IDS}, "max_clack_ev": 1, "max_trem_ev": 3},
            "same_pitch_overlaps": 0, "nonpos_dur_events": 0, "short_lt_40ms_events": sh, "short_lt_40ms_non_eof": 0,
            "tier_a_per_item": [
                {"excerpt_id": "M6_07_ctrl_bright_single_no_oct", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M6_08_ctrl_solo_then_chord_no_oct", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M7_08_ctrl_single_pluck_no_oct_async", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M7_06_ctrl_staccato_restrike_no_merge", "extra": {"same_pitch_ev": 6, "m50_tp": 6}},
                {"excerpt_id": "M7_10_ctrl_perc_bleed_sparse", "extra": {"fp_ev": 1}},
                {"excerpt_id": "M3_05_ctrl_linked_stack_1trk", "k_hat": 1},
                {"excerpt_id": "M8_05_ctrl_vibrato_no_chatter_cross", "same_pitch_gaps_le_200ms_same_trk": 0, "same_pitch_gaps_le_200ms_cross_trk": 0, "n_pred": 4, "n_gt": 4},
                {"excerpt_id": "M8_06_ctrl_dry_fm_harm_bloom_no_oct", "m50": m806_m50, "extra": {"oct_halluc_ev": m806_o, "twelfth_halluc_ev": m806_tw, "dbl_oct_halluc_ev": 0}},
                {"excerpt_id": "M8_09_ctrl_2trk_simul_oct_double", "k_hat": m809_k, "extra": {"upper_oct_rec": m809_r}},
            ],
        }
    os_ok = {"F3_SKIRT": {"max_abs_diff": 0.0, "same_sign": True}, "F3_FRAME": {"max_abs_diff": 0.0, "same_sign": True}}
    a1 = _mk_arm(0.18, 0.04, 0.26, 0.08, 0.74)
    a2 = _mk_arm(0.19, 0.04, 0.34, 0.15, 0.81)
    a3 = _mk_arm(0.20, 0.05, 0.34, 0.15, 0.81)
    a5 = _mk_arm(0.2143, 0.0463, 0.3641, 0.1696, 0.8300, m8=0.8177, m806_o=3, m806_tw=3, m806_m50=0.3636, m809_k=1)
    a7 = _mk_arm(0.2196, 0.0722, 0.3605, 0.1729, 0.8516, m8=0.9261, m806_o=1, m806_tw=1, m806_m50=0.7500, m809_k=1)
    sc, s5d, gc, cf, v, _ = evaluate_f009_gates(a1, a2, a3, a5, a7, "all_24", os_ok, 0.0, 0, 30, 0.01, True)
    assert v == "PASS (promote B4)" and all(sc.values()) and s5d["n_gating_clauses"] == 13 and s5d["n_gating_pass"] == 13
    assert s5d["companion_flags"]["m8_09_k_hat_eq_2"] is False  # E81-G1: k_hat=1 does NOT fail S5!
    # E81-G1: upper_oct_rec < 1.0 DOES fail S5
    a7_bad_r = _mk_arm(0.2196, 0.0722, 0.3605, 0.1729, 0.8516, m809_r=0.75)
    _, _, _, _, v_br, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_bad_r, "all_24", os_ok, 0.0, 0, 30, 0.01, True)
    assert v_br == "FAIL (keep B3)"
    # v1.1: p1=0.08 (not significant) MUST NOT promote -> PARTIAL (keep B3)
    _, _, _, _, v_ns, _ = evaluate_f009_gates(a1, a2, a3, a5, a7, "all_24", os_ok, 0.0, 0, 30, 0.08, True)
    assert v_ns == "PARTIAL (keep B3)"
    # v1.1: PARTIAL (promote B4) when p1=0.03, m50=+0.0025 (misses G1 +0.0030), faithful_nonreg & all C1..C6 pass
    a7_pp = _mk_arm(0.2168, 0.0722, 0.3605, 0.1729, 0.8516)
    _, _, _, _, v_pp, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_pp, "all_24", os_ok, 0.0, 0, 30, 0.03, True)
    assert v_pp == "PARTIAL (promote B4)"
    # v1.1: faithful_14 regression blocks PARTIAL (promote B4) -> PARTIAL (keep B3)
    a7_bf = _mk_arm(0.2196, 0.0722, 0.3605, 0.1729, 0.8516)
    a7_bf["tier_b_slices"]["faithful_mixes"]["m50_snd"] = a5["tier_b_slices"]["faithful_mixes"]["m50_snd"] - 0.0020
    _, _, _, _, v_bf, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_bf, "all_24", os_ok, 0.0, 0, 30, 0.01, True)
    assert v_bf == "PARTIAL (keep B3)"
    # [A-B1]: M8_06 b_sum7=4, m50=0.4444 (sh6=+1 cliff) fails S5 hard gate, sets strict_beat_b3_le_4 companion
    a7_sh1 = _mk_arm(0.2196, 0.0722, 0.3605, 0.1729, 0.8516, m806_o=2, m806_tw=2, m806_m50=0.4444)
    _, s5_sh1, _, _, v_sh1, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_sh1, "all_24", os_ok, 0.0, 0, 30, 0.01, True)
    assert v_sh1 == "FAIL (keep B3)" and s5_sh1["companion_flags"]["m8_06_strict_beat_b3_le_4"] is True
    # PARTIAL (keep B3) when m50 flat but Off50 jumps
    a7_flat = _mk_arm(0.2143, 0.0722, 0.3605, 0.1729, 0.8516)
    _, _, _, _, v_pk, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_flat, "all_24", os_ok, 0.0, 0, 30, 0.50, True)
    assert v_pk == "PARTIAL (keep B3)"
    # FAIL (keep B3) when m50 drops below -0.0020
    a7_drop = _mk_arm(0.2110, 0.0722, 0.3605, 0.1729, 0.8516)
    _, _, _, _, v_f, _ = evaluate_f009_gates(a1, a2, a3, a5, a7_drop, "all_24", os_ok, 0.0, 0, 30, 0.90, True)
    assert v_f == "FAIL (keep B3)"
    print("[ST 08/18] PASS S5 13 gating_clauses vs companion_flags & E81-G1 M8_09/M8_06")
    print("[ST 09/18] PASS 4-branch F-009 verdict (PASS/PARTIAL-promote/PARTIAL-keep/FAIL)")

    # [10] Non-finite (float, np.floating, string)
    assert _check_nonfinite({"a": 1.0, "b": np.float32(2.0), "c": "ok"}) == 0
    assert _check_nonfinite({"a": float("nan"), "b": np.float32("inf"), "c": "NaN", "d": ["-inf"]}) == 4
    print("[ST 10/18] PASS Recursive non-finite checker (float, np.floating, strings)")

    # [11] Leak scanner (incl. arch_1345_no_sfz / n_sfz_tracks exemption vs bare sfz/foo_sfz/vsco/vsco2)
    ok_txt = json.dumps({
        "arch_1345_no_sfz": {"n": 14}, "n_sfz_tracks": 1, "n_tb_sfz_tracks_total": 3,
        "arm7_vs_arm5_arch_1345_no_sfz_m50_snd": {}, "arm7_vs_arm2_arch_1345_no_sfz_m50_snd": {},
        "g05_blind_v5": True,
    })
    assert _zero_leak_scan({"a.json": ok_txt}, ["secret_slug_99"], ["g05_blind_v5", "my_priv_dir_xyz"], ["Super Warm Pad"], ["987654321"], ["sfz"]) == []
    for bad in ('"engine": "sfz"', '"foo_sfz_bar"', '{"patch": "cool_n_sfz_tracks_pad"}', '"vsco"', '"VSCO2-CE"', '"gdrive_client"', '"secret_slug_99"', '"my_priv_dir_xyz"', '"Super Warm Pad"', '"987654321"', '"keyscape"'):
        assert len(_zero_leak_scan({"b.json": bad}, ["secret_slug_99"], ["my_priv_dir_xyz"], ["Super Warm Pad"], ["987654321"], ["sfz"])) >= 1, f"Missed leak: {bad}"
    print("[ST 11/18] PASS Leak scanner (sfz schema exemption vs bare sfz/foo_sfz/vsco/vsco2/secrets)")

    # [12] Strict fail-closed _check_seal_unopened
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        def _w(nm, obj):
            fp = tp / nm
            fp.write_bytes(to_lf_bytes(json.dumps(obj)))
            return fp
        assert _check_seal_unopened(_w("ok_p.json", {"blind_v5_queries_opened": 0, "permanently_retired": False, "private_seed": "12345678"}), False)["ok"]
        for bad_obj in (
            {"blind_v5_queries_opened": False, "permanently_retired": False, "private_seed": "12345678"},
            {"blind_v5_queries_opened": 1, "permanently_retired": False, "private_seed": "12345678"},
            {"blind_v5_queries_opened": 0, "permanently_retired": True, "private_seed": "12345678"},
            {"blind_v5_queries_opened": 0, "permanently_retired": 0, "private_seed": "12345678"},
            {"blind_v5_queries_opened": 0, "permanently_retired": False},
            {"blind_v5_queries_opened": 0, "permanently_retired": False, "private_seed": "abc"},
        ):
            r_ok = True
            try:
                r_ok = _check_seal_unopened(_w("bad.json", bad_obj), False)["ok"]
            except AssertionError:
                r_ok = False
            assert not r_ok, f"Seal should fail closed: {bad_obj}"
    print("[ST 12/18] PASS Fail-closed _check_seal_unopened (rejects bool/opened/missing seed)")

    # [13] _sanitize_r0 + _same_pitch_overlaps_and_dur 4-tuple + _oct_halluc_dur_s
    sr0 = _sanitize_r0({"max_dt_on": float("inf"), "max_dt_off": 0.0})
    assert sr0["max_dt_on"] is None and sr0["max_dt_off"] == 0.0
    assert _same_pitch_overlaps_and_dur([{"pitch_midi": 60, "onset_s": 0.0, "offset_s": 0.02}, {"pitch_midi": 60, "onset_s": 0.98, "offset_s": 1.0}], 1.0) == (0, 0, 2, 1)
    assert _oct_halluc_dur_s([{"pitch_midi": 60}], [{"pitch_midi": 72, "onset_s": 0.1, "offset_s": 0.35}, {"pitch_midi": 48, "onset_s": 0.0, "offset_s": 0.1}]) == 0.35
    print("[ST 13/18] PASS R0 sanitize, 4-tuple overlap/dur & oct_halluc_dur_s")

    # [14] Load frozen G05-S3 + parents & verify septuple caller guard
    obs_g5s3 = _load_mod_sha_verified("g05_s3_st", P["G05_S3"], EXPECTED_PUBLIC_SHAS["G05_S3"])
    par = obs_g5s3.load_parents(verify_sha=True, branch_dir=P["branch"])
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
    build_and_assert_b3_cfgs(par["g04_s3"], s3_par)
    up6, cfg_s2b, cfg_cand = build_and_assert_g05s3_cfgs(obs_g5s3, par)
    try:
        obs_g5s3.validate_septuple_caller_guard(None, *up6[1:], cfg_cand, par)
        raise AssertionError("Septuple guard accepted None")
    except ValueError:
        pass
    print("[ST 14/18] PASS 13/13 frozen modules loaded & septuple/quadruple caller guards verified")

    # [15] ev_g05 paired_stats tie handling & mean_diff_4dp
    ev_g05 = _load_mod_sha_verified("ev_g05_st", P["eval_g05_dev"], EXPECTED_PUBLIC_SHAS["eval_g05_dev"])
    ps = ev_g05._paired_stats_g05([0.2196, 0.3000, 0.1500, 0.4000], [0.2143, 0.3000, 0.1400, 0.3900])
    assert ps["sign_test"]["t"] == 1 and ps["sign_test"]["w"] == 3 and "mean_diff_4dp" in ps
    print("[ST 15/18] PASS _paired_stats_g05 tie handling & mean_diff_4dp")

    # [16] 6-key IPC assertion & _contains_post_d15_key
    assert _contains_post_d15_key({"a": {"_post_d15_pending": True}}) and not _contains_post_d15_key({"a": {"x": 1}})
    print("[ST 16/18] PASS _contains_post_d15_key & 6-key IPC contract")

    # [17] Mini synthetic live uncached inference (arm1, arm2, arm3, B3, arm6 s2b, arm7 s3a_b1)
    sr = 48000
    t = np.arange(int(0.6 * sr), dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) * ((t >= 0.1) & (t <= 0.45))
    wav = np.stack([sig, sig * 0.9], axis=1)
    b1, s3a, g03_s2, g04_s2, g04_s3 = par["b1"], par["s3a"], par["g03_s2"], par["g04_s2"], par["g04_s3"]
    bb1 = b1.MultiResParsevalBankS3(sr=sr)
    cb1 = b1.calibrate_s3_zero_shot(bb1)
    cals_g3 = g03_s2.build_calibrations(s3_par)
    cg4 = g04_s3.calibrate_g04s3_zero_shot(g04_s2.calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
    bs3 = cals_g3["bank48"]
    b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
    g03_s2.run_g03s2_track(wav, bs3, cals_g3["cal48"], g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8), parents=s3_par, fe_in=None, fe10_in=None, return_grid=False)
    b3_s3b, b3_g4, b3_s2, b3_s3 = build_and_assert_b3_cfgs(g04_s3, s3_par)
    _, _, dg_b3 = g04_s3.run_g04s3_track(wav=wav, bank=bs3, cal=cg4, s2_cfg=b3_s2, s3b_cfg=b3_s3b, g4_cfg=b3_g4, s3_cfg=b3_s3, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False, proxy_cache=None, nmf_model_in=None)
    assert int(dg_b3["proxy"].get("n_proxy_cache_hits", 0)) == 0
    u_s3b, u_g4, u_s2, u_s3, u_s1, u_s2g = up6
    for cfg, exp_c in ((cfg_s2b, LOCKED_CFG_DICT["causality"]["arm6_s2b_diag"]), (cfg_cand, LOCKED_CFG_DICT["causality"]["arm7_cand"])):
        ev_pre, _, dg_base = obs_g5s3.run_g05s3_track(
            wav=wav, bank=bs3, cal=cg4, s2_cfg=u_s2, s3b_cfg=u_s3b, g4_cfg=u_g4, s3_cfg=u_s3,
            s1_cfg=u_s1, s2_g05_cfg=u_s2g, s3_g05_cfg=cfg, parents=par, fe_in=None, fe10_in=None, return_grid=False, proxy_cache=None,
        )
        assert int(dg_base["proxy"].get("n_proxy_cache_hits", 0)) == 0
        ev_cl, inv, _ = obs_g5s3.cluster_events_g05s3(wav, ev_pre, bs3, cg4, cfg, par, fe=None, feats_in=None)
        assert inv == 0.0
        dg_c = copy.deepcopy(dg_base)
        ev_fin = obs_g5s3.apply_post_d15_hinge_g05s3(ev_cl, dg_c, par)
        assert not dg_c["tracker"].get("_post_d15_pending", False)
        assert str(dg_c["causality"]) == exp_c, f"causality mismatch: {dg_c['causality']} != {exp_c}"
        assert not _contains_post_d15_key(_int_only(dg_c["tracker"]))
        g03_s2.events_to_grid100(ev_fin, 0.6)
    print("[ST 17/18] PASS Synthetic live uncached mini-inference (all arms, hinge, causality, 0 hits)")

    # [18] Worker crash detection
    ctx = mp.get_context("spawn")
    rq = ctx.Queue()
    p = ctx.Process(target=_crash_worker_target)
    p.start()
    try:
        try:
            _poll_queue([p], rq, time.perf_counter() + 30.0, "ST_CRASH")
            raise AssertionError("Expected RuntimeError on crashed worker")
        except RuntimeError as exc:
            assert "17" in str(exc)
    finally:
        p.join(timeout=10)
    print(f"[ST 18/18] PASS Worker crash detection (os._exit(17))")
    print(f"\nALL 18/18 SELFTESTS PASSED in {time.perf_counter() - t0:.2f}s (0 blind_v5 reads)")
    return 0


# ---------------------------------------------------------------------------
# Main (Two-Phase Hermetic Evaluation)
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    t_all = time.perf_counter()
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    _validate_cli_and_args(args)

    P = _paths()
    forb_main = FORBIDDEN_MAIN + (("blind_v5", "tier_a_blind_v5", "tier_b_blind_v5", _PRIV_TOK) if args.dev_smoke else ())
    install_audit_guard(forb_main, label="BLIND_V5_MAIN", allow_public_receipts=True, worker_audio_only_blind=False)

    out_dir = (args.out_dir if args.out_dir is not None else P["default_out"]).resolve()
    if args.dev_smoke and "blind_v5" in str(out_dir).lower():
        raise ValueError("--dev-smoke --out-dir MUST NOT contain 'blind_v5'")
    out_low = str(out_dir).replace("\\", "/").lower()
    if "ab-lab" in out_low or "immutable_export" in out_low:
        raise ValueError(f"Forbidden --out-dir outside branch: {out_dir}")

    ta_dir = args.tier_a_dir.resolve()
    tb_dir = args.tier_b_dir.resolve()
    ta_man_p = ta_dir / "manifest.json"
    tb_man_p = tb_dir / "manifest.json"
    pfx = "dev_smoke" if args.dev_smoke else "blind_v5"
    pred_path = out_dir / f"{pfx}_predictions.json"
    seal_path = out_dir / "pre_grade_seal.json"
    res_path = out_dir / f"g05_{pfx}_results.json"
    rec_path = out_dir / "recount_receipt.json"
    ret_path = out_dir / "blind_v5_retirement_receipt.json"
    canon_ret_path = P["default_out"] / "blind_v5_retirement_receipt.json"

    # Start guard (live mode ONLY; [C-N5] containment)
    if not args.dev_smoke:
        br_res = P["branch"].resolve()
        st_res = P["study"].resolve()
        out_low = str(out_dir).replace("\\", "/").lower()
        if not out_dir.is_relative_to(br_res) or out_dir in (br_res, st_res) or _PRIV_TOK in out_low or "/benchmarks" in out_low:
            raise ValueError(f"Live mode --out-dir must be a dedicated study output subdir: {out_dir}")
        for guard_p in (ret_path, canon_ret_path, rec_path, seal_path, pred_path, res_path):
            if guard_p.exists():
                raise RuntimeError(f"[F-009 START GUARD] Refusing re-run; existing artifact: {guard_p.name}")

    # Tracked files PRE-SHA check
    tracked_files: Dict[str, Path] = {k: P[k] for k in EXPECTED_PUBLIC_SHAS}
    tracked_files["eval_g05_blind_v5"] = P["self"]
    if not args.dev_smoke:
        tracked_files["f009_pre_blind_lock"] = P["lock"]
        tracked_files["g05_priv_seal_a"] = args.private_seal_a.resolve()
        tracked_files["g05_priv_seal_b"] = args.private_seal_b.resolve()
        tracked_files["manifest_a"] = ta_man_p
        tracked_files["manifest_b"] = tb_man_p
    else:
        if P["lock"].exists():
            tracked_files["f009_pre_blind_lock"] = P["lock"]
        tracked_files["manifest_a"] = ta_man_p
        tracked_files["manifest_b"] = tb_man_p

    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        if sha_pre[k] != exp:
            raise RuntimeError(f"[F-009] Public SHA mismatch {k}: {sha_pre[k]} != {exp}")
    if not args.dev_smoke:
        for k, exp in EXPECTED_LIVE_SHAS.items():
            if sha_pre[k] != exp:
                raise RuntimeError(f"[F-009] Live SHA mismatch {k}: {sha_pre[k]} != {exp}")
        if sha_pre["f009_pre_blind_lock"] != args.expected_lock_sha.strip().lower():
            raise RuntimeError(f"[F-009] --expected-lock-sha mismatch: {sha_pre['f009_pre_blind_lock']}")
        if sha_pre["eval_g05_blind_v5"] != args.expected_eval_sha.strip().lower():
            raise RuntimeError(f"[F-009] --expected-eval-sha mismatch: {sha_pre['eval_g05_blind_v5']}")
    else:
        for k, exp in EXPECTED_DEV_MANIFEST_SHAS.items():
            if sha_pre[k] != exp:
                raise RuntimeError(f"[F-009 dev-smoke] Dev manifest SHA mismatch {k}: {sha_pre[k]} != {exp}")

    # Fail-closed unopened seal checks + collect private dir & seed secrets
    priv_tokens: List[str] = []
    seed_secrets: List[str] = []
    seal_extra_secrets: List[str] = []
    pub_sa_chk = _check_seal_unopened(P["g05_seal_a"], is_public=True)
    pub_sb_chk = _check_seal_unopened(P["g05_seal_b"], is_public=True)
    seals_unopened_ok = bool(pub_sa_chk["ok"] and pub_sb_chk["ok"])
    if not args.dev_smoke:
        prv_sa_p = args.private_seal_a.resolve()
        prv_sb_p = args.private_seal_b.resolve()
        prv_sa_chk = _check_seal_unopened(prv_sa_p, is_public=False)
        prv_sb_chk = _check_seal_unopened(prv_sb_p, is_public=False)
        seals_unopened_ok = bool(seals_unopened_ok and prv_sa_chk["ok"] and prv_sb_chk["ok"])
        assert seals_unopened_ok, "[F-009] One or more G05 seals are already opened/retired!"
        for s in (prv_sa_chk["seed"], prv_sb_chk["seed"]):
            if s:
                seed_secrets.append(s)
        assert len(seed_secrets) >= 2, "[F-009] Failed to extract both private seeds!"
        # [C-N3]: include private seal basenames, rejected_manifest_shas, and private-only file_sha256 values
        for sn in (prv_sa_p.name, prv_sb_p.name):
            if sn and len(sn) >= 6:
                priv_tokens.append(sn)
        pub_known_hashes: Set[str] = set(EXPECTED_PUBLIC_SHAS.values()) | set(EXPECTED_LIVE_SHAS.values())
        for psp in (P["g05_seal_a"], P["g05_seal_b"]):
            pd_pub = load_json_strict(psp)
            fh_pub = pd_pub.get("file_sha256")
            if isinstance(fh_pub, dict):
                pub_known_hashes.update(str(v) for v in fh_pub.values() if isinstance(v, str))
        for qsp in (prv_sa_p, prv_sb_p):
            qd = load_json_strict(qsp)
            rej = qd.get("rejected_manifest_shas")
            if isinstance(rej, list):
                for rv in rej:
                    if isinstance(rv, str) and len(rv) >= 12:
                        seal_extra_secrets.extend((rv, rv[:12]))
            elif isinstance(rej, dict):
                for rv in rej.values():
                    if isinstance(rv, str) and len(rv) >= 12:
                        seal_extra_secrets.extend((rv, rv[:12]))
            fh_prv = qd.get("file_sha256")
            if isinstance(fh_prv, dict):
                for fv in fh_prv.values():
                    if isinstance(fv, str) and len(fv) >= 12 and fv not in pub_known_hashes:
                        seal_extra_secrets.append(fv)
        for dp in (ta_dir, tb_dir, prv_sa_p.parent, prv_sb_p.parent):
            for part in dp.parts:
                if part and len(part) >= 6 and part.lower() not in SAFE_DIR_SKIP_TOKENS:
                    priv_tokens.append(part)
        # Fail-fast startup leak-scanner probe BEFORE spawning workers (incl. sfz schema exemption!)
        probe_obj = {
            "schema": "g05_blind_v5_results_v1",
            "locked_cfg": LOCKED_CFG_DICT,
            "arch_1345_no_sfz": {"n": 0},
            "n_sfz_tracks": 0,
            "n_tb_sfz_tracks_total": 3,
            "arm7_vs_arm5_arch_1345_no_sfz_m50_snd": {},
            "arm7_vs_arm2_arch_1345_no_sfz_m50_snd": {},
            "authority": "F009_PRE_BLIND_LOCK.md / Entry 081 / Entry 082",
        }
        probe_hits = _zero_leak_scan(
            {"startup_probe.json": json.dumps(probe_obj, sort_keys=True)},
            dynamic_secrets=[], private_dir_tokens=priv_tokens,
            patch_name_secrets=[], seed_secrets=seed_secrets, engine_secrets=["sfz"],
        )
        if probe_hits:
            raise RuntimeError(f"[F-009 STARTUP PROBE FAILED] {probe_hits}")
    else:
        assert seals_unopened_ok, "[F-009 dev-smoke] Public G05 seals unexpectedly opened!"

    disk_anchor = out_dir.anchor or "C:\\"
    c_free_pre = round(shutil.disk_usage(disk_anchor).free / 1e9, 3)
    assert c_free_pre >= 10.0, f"Disk free {c_free_pre} GB < 10.0 GB floor!"

    # Load frozen modules (SHA-verified) & build zero-shot synthetic calibrations once
    obs_g5s3_m = _load_mod_sha_verified("g05_s3_m", P["G05_S3"], EXPECTED_PUBLIC_SHAS["G05_S3"])
    ev_g05 = _load_mod_sha_verified("ev_g05_m", P["eval_g05_dev"], EXPECTED_PUBLIC_SHAS["eval_g05_dev"])
    ev_g04 = _load_mod_sha_verified("ev_g04_m", P["eval_g04_dev"], EXPECTED_PUBLIC_SHAS["eval_g04_dev"])
    ev_g03 = _load_mod_sha_verified("ev_g03_m", P["eval_g03_dev"], EXPECTED_PUBLIC_SHAS["eval_g03_dev"])
    ev_g02 = _load_mod_sha_verified("ev_g02_m", P["eval_g02_dev"], EXPECTED_PUBLIC_SHAS["eval_g02_dev"])
    ev_s2 = _load_mod_sha_verified("ev_s2_m", P["eval_g02_s2"], EXPECTED_PUBLIC_SHAS["eval_g02_s2"])
    par_m = obs_g5s3_m.load_parents(verify_sha=True, branch_dir=P["branch"])
    s3_par_m = {k: par_m[k] for k in par_m if k not in ("g04_s3", "g05_s1", "g05_s2")}
    build_and_assert_b3_cfgs(par_m["g04_s3"], s3_par_m)
    build_and_assert_g05s3_cfgs(obs_g5s3_m, par_m)

    b1_m, g03_s2_m, g04_s2_m, g04_s3_m, s3b_m = par_m["b1"], par_m["g03_s2"], par_m["g04_s2"], par_m["g04_s3"], par_m["s3b"]
    t_cal = time.perf_counter()
    bank48_b1 = b1_m.MultiResParsevalBankS3(sr=48000)
    bank441_b1 = b1_m.MultiResParsevalBankS3(sr=44100)
    cal48_b1 = b1_m.calibrate_s3_zero_shot(bank48_b1)
    cal441_b1 = b1_m.calibrate_s3_zero_shot(bank441_b1)
    cals_g3 = g03_s2_m.build_calibrations(s3_par_m)
    cal48_g4 = g04_s3_m.calibrate_g04s3_zero_shot(g04_s2_m.calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par_m))
    cal441_g4 = g04_s3_m.calibrate_g04s3_zero_shot(g04_s2_m.calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par_m))
    cal_pack = {
        "cal48_b1": cal48_b1, "cal441_b1": cal441_b1,
        "cal48_g3": cals_g3["cal48"], "cal441_g3": cals_g3["cal441"],
        "cal48_g4": cal48_g4, "cal441_g4": cal441_g4,
    }
    cal_wall = round(time.perf_counter() - t_cal, 2)
    print(f"[eval_g05_blind_v5] Calibrations built in {cal_wall}s (0 real audio)", flush=True)

    # Phase A: load sanitized headers only (NO notes/tracks/rest stored in Phase A dicts!)
    ma_raw = load_json_strict(ta_man_p)
    mb_raw = load_json_strict(tb_man_p)
    split_a, split_b = str(ma_raw.get("split", "")), str(mb_raw.get("split", ""))
    manifest_splits_checked = {"manifest_a": split_a, "manifest_b": split_b}
    if not args.dev_smoke:
        assert split_a == "blind_v5" and split_b == "blind_v5", f"Live split mismatch: {manifest_splits_checked}"
        for m_doc in (ma_raw, mb_raw):
            sv = str(m_doc.get("seed", "")).strip()
            if sv and sv != "PRIVATE_SEALED" and sv.isdigit() and len(sv) >= 6:
                seed_secrets.append(sv)
    else:
        assert split_a == "dev" and split_b == "dev" and "blind" not in split_a.lower() and "blind" not in split_b.lower()
    splits_ok = True

    ta_recs = list(ma_raw["records"])
    if args.dev_smoke and args.smoke_limit_a > 0:
        must_set = set(REQUIRED_23_CONTROLS) | {"M3_01_2trk_poly_rest_octleap", "M2_06_overlap_rel_plate_m8dB"}
        must = [r for r in ta_recs if r["excerpt_id"] in must_set]
        rest = [r for r in ta_recs if r not in must]
        ta_recs = (must + rest)[:max(len(must), int(args.smoke_limit_a))]
    tb_hdrs = list(mb_raw["arrangements"])
    if args.dev_smoke and args.smoke_limit_b > 0:
        tb_hdrs = tb_hdrs[:int(args.smoke_limit_b)]

    if not args.dev_smoke:
        assert len(ta_recs) == EXPECTED_BLIND_COUNTS["n_ta"], f"Expected 65 TA, got {len(ta_recs)}"
        assert len(tb_hdrs) == EXPECTED_BLIND_COUNTS["n_tb"], f"Expected 24 TB, got {len(tb_hdrs)}"
        present_eids = {str(r["excerpt_id"]) for r in ta_recs}
        present_ctrls = {str(r["excerpt_id"]) for r in ta_recs if bool(r.get("is_control"))}
        missing_c = sorted(set(REQUIRED_23_CONTROLS) - present_eids)
        unflagged_c = sorted(set(REQUIRED_23_CONTROLS) - present_ctrls)
        assert not missing_c, f"Missing required controls: {missing_c}"
        assert not unflagged_c, f"Controls missing is_control=True: {unflagged_c}"
        assert len(present_ctrls) == 23, f"Expected 23 is_control=True items, got {len(present_ctrls)}"
    controls_ok = True

    sort_items: List[Tuple[int, float, Dict[str, Any]]] = []
    ta_pub: Dict[str, Dict[str, Any]] = {}
    tb_pub: Dict[str, Dict[str, Any]] = {}
    tb_slug_map: Dict[str, str] = {}
    phase_a_secrets: List[str] = list(seal_extra_secrets)
    seen_ids: Set[str] = set()
    id_pat = re.compile(r"^g5d_\d{2}$" if args.dev_smoke else r"^g5b_\d{2}$")

    for rec in ta_recs:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        dur_s = float(rec["duration_s"])
        if rec.get("audio_sha256") and not args.dev_smoke:
            phase_a_secrets.append(str(rec["audio_sha256"]))
        w_it = {
            "audio_abs": str((ta_dir / rec["audio_relpath"]).resolve()),
            "is_long": False,
            "key": key,
            "scale": 1.0,
            "sr": int(rec.get("sample_rate", 48000)),
            "suite": "TA",
        }
        sort_items.append((1, -dur_s, w_it))
        ta_pub[key] = {
            "excerpt_id": eid, "tier": str(rec["tier"]), "duration_s": dur_s,
            "is_control": bool(rec.get("is_control", False)),
            "is_gating": bool(rec.get("is_gating", True)),
            "rest_class": rec.get("rest_class"), "rest_twin_group": rec.get("rest_twin_group"),
        }

    for hdr in tb_hdrs:
        slug = str(hdr["slug"])
        arr_id = str(hdr["arrangement_id"])
        assert id_pat.fullmatch(arr_id), f"Invalid arrangement_id: {arr_id}"
        assert arr_id not in seen_ids, f"Duplicate arrangement_id: {arr_id}"
        seen_ids.add(arr_id)
        key = f"TB::{arr_id}"
        dur_s = float(hdr["duration_s"])
        tb_slug_map[key] = slug
        if not args.dev_smoke:
            phase_a_secrets.append(slug)
            if hdr.get("audio_sha256"):
                phase_a_secrets.append(str(hdr["audio_sha256"]))
        w_it = {
            "audio_abs": str((tb_dir / hdr["audio_relpath"]).resolve()),
            "is_long": True,
            "key": key,
            "scale": FS_WAV,
            "sr": int(hdr["native_sr"]),
            "suite": "TB",
        }
        sort_items.append((0, -dur_s, w_it))
        tb_pub[key] = {
            "arrangement_id": arr_id,
            "archetype": int(hdr["archetype"]),
            "shift_semis": int(hdr["shift_semis"]),
            "bpm": float(hdr["bpm"]),
            "duration_s": dur_s,
            "n_tracks": int(hdr["n_tracks"]),
            "n_faithful_tracks": int(hdr["n_faithful_tracks"]),
            "n_sfz_tracks": int(hdr.get("n_sfz_tracks", 0)),
            "is_faithful_mix": bool(int(hdr["n_faithful_tracks"]) == int(hdr["n_tracks"])),
            "is_native_s0": bool(hdr["is_native_s0"]),
            "is_tight_pan": bool(hdr["is_tight_pan"]),
            "is_crisp_attack": bool(hdr["is_crisp_attack"]),
            "is_crisp_release": bool(hdr["is_crisp_release"]),
            "is_short_med_release": hdr.get("is_short_med_release"),
            "median_attack_lag_ms": hdr.get("median_attack_lag_ms"),
            "median_release_lag_ms": hdr.get("median_release_lag_ms"),
        }
    del ma_raw, mb_raw

    sort_items.sort(key=lambda t: (t[0], t[1], t[2]["key"]))
    ordered_items = [t[2] for t in sort_items]
    n_w = max(1, min(int(args.workers), len(ordered_items)))
    mode_lbl = "DEV_SMOKE" if args.dev_smoke else "ONE_SHOT_BLIND_V5"
    print(f"[eval_g05_blind_v5] mode={mode_lbl} items={len(ordered_items)} (TA={len(ta_pub)}, TB={len(tb_pub)}) workers={n_w} free={c_free_pre}GB", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    for w_it in ordered_items:
        assert set(w_it.keys()) == set(WORKER_IPC_KEYS)
        work_q.put(w_it)
    for _ in range(n_w):
        work_q.put(None)
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    res_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_loop, args=(wid, str(P["branch"]), bool(args.dev_smoke), cal_pack, work_q, cmd_qs[wid], res_q))
        for wid in range(n_w)
    ]

    try:
        t_init = time.perf_counter()
        for p in procs:
            p.start()
        ready = 0
        dl_init = time.perf_counter() + 600.0
        while ready < n_w:
            tag, _, _ = _poll_queue(procs, res_q, dl_init, "INIT")
            assert tag == "READY", f"Expected READY, got {tag}"
            ready += 1
        init_wall = round(time.perf_counter() - t_init, 2)
        print(f"[Phase A] {n_w} isolated workers READY in {init_wall}s (targets_opened=False)", flush=True)

        # E2 fix: record t_pa BEFORE sending START_PHASE_A
        t_pa = time.perf_counter()
        for q in cmd_qs:
            q.put(("START_PHASE_A",))

        preds_by_key: Dict[str, Dict[str, Any]] = {}
        worker_keys: Dict[int, List[str]] = {}
        worker_pa_wall: Dict[int, float] = {}
        done = 0
        dl_pa = time.perf_counter() + float(args.worker_timeout_s)
        while done < n_w:
            msg = _poll_queue(procs, res_q, dl_pa, "PHASE_A")
            if msg[0] == "PHASE_A_ITEM":
                _, _, key, rdata = msg
                preds_by_key[key] = rdata
            elif msg[0] == "PHASE_A_DONE":
                _, wid, ww, wkeys = msg
                worker_pa_wall[int(wid)] = float(ww)
                worker_keys[int(wid)] = list(wkeys)
                done += 1
            else:
                raise RuntimeError(f"Unexpected Phase A tag: {msg[0]}")
        phase_a_wall = round(time.perf_counter() - t_pa, 2)
        assert len(preds_by_key) == len(ordered_items), f"Missing Phase A items: {len(preds_by_key)}/{len(ordered_items)}"

        # Seal Phase A predictions (`targets_opened: False`) with leak-scan-before-write
        pred_payload = {
            "schema": "g05_blind_v5_predictions_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "locked_cfg": LOCKED_CFG_DICT,
            "phase_a_wall_s": phase_a_wall,
            "predictions": {k: preds_by_key[k] for k in sorted(preds_by_key)},
        }
        def _write_q_and_retire(status_rec: str, status_ret: str, reason: str, leak_list: List[Dict[str, str]], code: int) -> int:
            """Unlink BOTH Phase A files, emit quarantine recount + (live) mirrored retirement receipt ([M-N5]/[Mu-N4]/[C-N6])."""
            pred_path.unlink(missing_ok=True)
            seal_path.unlink(missing_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            q_rec = {
                "schema": "g05_blind_v5_recount_receipt_v1",
                "mode": mode_lbl,
                "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "status": status_rec,
                "verified": False,
                "quarantine_reason": reason,
                "zero_leak_hits": len(leak_list),
                "zero_leak_details": leak_list[:30],
                "blind_v5_queries_opened": 0 if args.dev_smoke else 1,
                "permanently_retired": bool(not args.dev_smoke),
                "retries": 0,
                "headline_verdict": "FAIL (keep B3)",
            }
            rec_path.write_bytes(to_lf_bytes(json.dumps(q_rec, indent=2, sort_keys=True, allow_nan=False)))
            if not args.dev_smoke:
                q_ret = {
                    "schema": "g05_blind_v5_retirement_receipt_v1",
                    "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "authority": "F009_PRE_BLIND_LOCK.md / Entry 081 / Entry 082",
                    "status": status_ret,
                    "quarantine_reason": reason,
                    "blind_v5_queries_opened": 1,
                    "permanently_retired": True,
                    "retries": 0,
                    "zero_leak_hits": len(leak_list),
                    "headline_verdict": "FAIL (keep B3)",
                }
                rb = to_lf_bytes(json.dumps(q_ret, indent=2, sort_keys=True, allow_nan=False))
                ret_path.write_bytes(rb)
                if canon_ret_path.resolve() != ret_path.resolve():
                    canon_ret_path.parent.mkdir(parents=True, exist_ok=True)
                    canon_ret_path.write_bytes(rb)
            print(f"[F-009 QUARANTINE] {status_rec} ({reason}, leaks={len(leak_list)})! Exit {code}.", flush=True)
            return int(code)

        if _contains_post_d15_key(pred_payload) or _check_nonfinite(pred_payload) > 0:
            return _write_q_and_retire("FAILED_CHECK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_a_post_d15_or_nonfinite", [], 2)
        pred_text = json.dumps(pred_payload, sort_keys=True, allow_nan=False)
        h_pa = _safe_write_lf_scanned(pred_path, pred_text, phase_a_secrets, priv_tokens, [], seed_secrets, ["sfz"])
        if h_pa:
            return _write_q_and_retire("FAILED_LEAK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_a_predictions_leak", h_pa, 3)
        pred_sha = sha256_file(pred_path)
        pred_bytes = pred_path.stat().st_size

        seal_payload = {
            "schema": "g05_blind_v5_pre_grade_seal_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "predictions_sha256": pred_sha,
            "predictions_bytes": pred_bytes,
            "locked_cfg": LOCKED_CFG_DICT,
            "manifest_splits_checked": manifest_splits_checked,
            "sha_pre": sha_pre,
        }
        seal_text = json.dumps(seal_payload, indent=2, sort_keys=True, allow_nan=False)
        h_sl = _safe_write_lf_scanned(seal_path, seal_text, phase_a_secrets, priv_tokens, [], seed_secrets, ["sfz"])
        if h_sl:
            return _write_q_and_retire("FAILED_LEAK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_a_seal_leak", h_sl, 3)
        seal_sha = sha256_file(seal_path)
        seal_bytes = seal_path.stat().st_size
        print(f"[Phase A] SEALED predictions sha={pred_sha[:12]} ({pred_bytes} B) in {phase_a_wall}s (worker min/max={min(worker_pa_wall.values()):.1f}/{max(worker_pa_wall.values()):.1f}s)", flush=True)

        # --- PHASE B: Re-verify seal, THEN open GT & run 4 oracles + min_run>=2 + oracle_k ---
        seal_match = bool(sha256_file(pred_path) == seal_payload["predictions_sha256"])
        assert seal_match, "pre_grade_seal predictions SHA mismatch!"
        preds_locked = load_json_strict(pred_path)["predictions"]

        ma_gt = load_json_strict(ta_man_p)
        ta_by_eid = {str(r["excerpt_id"]): r for r in ma_gt["records"]}
        gt_store: Dict[str, Dict[str, Any]] = {}
        dynamic_secrets: List[str] = list(phase_a_secrets)
        patch_name_secrets: List[str] = []
        engine_secrets: List[str] = []

        for key, pm in ta_pub.items():
            rec = ta_by_eid[pm["excerpt_id"]]
            gt = list(rec["notes"])
            gt_store[key] = {
                "gt": gt,
                "rest": list(rec.get("rest_windows_s", [])),
                "k_gt": len({str(n["track_id"]) for n in gt}),
                "clusters": ev_g04._clusters_from_notes(gt, 0.008),
                "run_oracle_k": bool(pm["tier"] == "M3"),
                "want_minrun": False,
            }

        total_tb_gt = 0
        total_sfz_tracks = 0
        for key, pm in tb_pub.items():
            slug = tb_slug_map[key]
            am = load_json_strict(tb_dir / "arrangements" / slug / "arrangement_meta.json")
            total_sfz_tracks += int(am.get("n_sfz_tracks", 0))
            if not args.dev_smoke:
                for tr in am.get("tracks", []):
                    for sk in ("patch_id", "midi_sha256", "phrase_a_sha256", "phrase_b_sha256"):
                        if tr.get(sk):
                            sv = str(tr[sk])
                            dynamic_secrets.append(sv)
                            if sk != "patch_id" and len(sv) >= 12:
                                dynamic_secrets.append(sv[:12])
                    if tr.get("patch_name"):
                        patch_name_secrets.append(str(tr["patch_name"]))
                    if tr.get("engine"):
                        engine_secrets.append(str(tr["engine"]))
            gt = list(am["notes"])
            total_tb_gt += len(gt)
            gt_store[key] = {
                "gt": gt, "am": am, "rest": [],
                "k_gt": int(am["n_tracks"]),
                "clusters": ev_g04._clusters_from_notes(gt, 0.015),
                "run_oracle_k": True, "want_minrun": True,
            }

        t_pb = time.perf_counter()
        for wid, q in enumerate(cmd_qs):
            sub_gt = {
                k: {
                    "clusters": gt_store[k]["clusters"],
                    "k_gt": gt_store[k]["k_gt"],
                    "run_oracle_k": gt_store[k]["run_oracle_k"],
                    "want_minrun": gt_store[k]["want_minrun"],
                }
                for k in worker_keys.get(wid, [])
            }
            q.put(("PHASE_B_ORACLE", sub_gt))
        ora_by_key: Dict[str, Dict[str, Any]] = {}
        worker_pb_wall: Dict[int, float] = {}
        done = 0
        dl_pb = time.perf_counter() + float(args.worker_timeout_s)
        while done < n_w:
            msg = _poll_queue(procs, res_q, dl_pb, "PHASE_B")
            if msg[0] == "PHASE_B_ITEM":
                _, _, key, bdata = msg
                ora_by_key[key] = bdata
            elif msg[0] == "PHASE_B_DONE":
                _, wid, ww = msg
                worker_pb_wall[int(wid)] = float(ww)
                done += 1
            else:
                raise RuntimeError(f"Unexpected Phase B tag: {msg[0]}")
        phase_b_oracle_wall = round(time.perf_counter() - t_pb, 2)
        print(f"[Phase B] Oracles (4 + min_run>=2) + oracle_k done in {phase_b_oracle_wall}s", flush=True)
    finally:
        for q in cmd_qs:
            try:
                q.put(("STOP",))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()

    # Invariance & E5 proxy audit across ALL arms (per-item AND aggregated)
    f1_max_inv_delta = 0.0
    proxy_audit: Dict[str, Dict[str, int]] = {
        aid: {"n_proxy_cache_hits": 0, "n_items_checked": 0, "n_calls": 0, "n_fit_frames": 0}
        for aid in RECOUNT_ARMS
    }
    tracker_b3_all: Dict[str, int] = collections.defaultdict(int)
    tracker_a6_all: Dict[str, int] = collections.defaultdict(int)
    tracker_a7_all: Dict[str, int] = collections.defaultdict(int)
    tracker_a7_tb: Dict[str, int] = collections.defaultdict(int)
    for key, pd in sorted(preds_locked.items()):
        assert pd.get("causality_a6") == LOCKED_CFG_DICT["causality"]["arm6_s2b_diag"], f"causality_a6 mismatch on {key}"
        assert pd.get("causality_a7") == LOCKED_CFG_DICT["causality"]["arm7_cand"], f"causality_a7 mismatch on {key}"
        f1_max_inv_delta = max(
            f1_max_inv_delta,
            float(pd.get("f1_inv_delta", 0.0)),
            _event_inv_delta(pd["arm2_s3b"], pd["arm2_b2_c1v2_d15"]),
            _event_inv_delta(pd["arm3_s3b"], pd["arm3_g3s2_f3_frame_d15"]),
            _event_inv_delta(pd["arm5_s3b"], pd[INCUMBENT_ARM]),
            _event_inv_delta(pd["arm6_s3b"], pd[S2B_DIAG_ARM]),
            _event_inv_delta(pd["arm7_s3b"], pd[SOLE_HEADLINE_ARM]),
        )
        for aid in RECOUNT_ARMS:
            pdict = pd.get("proxy", {}).get(aid, {})
            hits = int(pdict.get("n_proxy_cache_hits", 0))
            assert hits == 0, f"Non-zero proxy_cache hit on {aid} {key}: {hits}"
            proxy_audit[aid]["n_proxy_cache_hits"] += hits
            proxy_audit[aid]["n_items_checked"] += 1
            proxy_audit[aid]["n_calls"] += int(pdict.get("n_calls", 0))
            proxy_audit[aid]["n_fit_frames"] += int(pdict.get("n_fit_frames", 0))
        for k, v in pd.get("tracker_b3", {}).items():
            tracker_b3_all[k] += int(v)
        for k, v in pd.get("tracker_a6", {}).items():
            tracker_a6_all[k] += int(v)
        for k, v in pd.get("tracker_a7", {}).items():
            tracker_a7_all[k] += int(v)
            if key.startswith("TB::"):
                tracker_a7_tb[k] += int(v)
    n_proxy_cache_hits_by_arm = {aid: int(proxy_audit[aid]["n_proxy_cache_hits"]) for aid in sorted(proxy_audit)}
    all_proxy_hits_zero = bool(all(v == 0 for v in n_proxy_cache_hits_by_arm.values()))

    # oracle_k collapses on arm7 (pre-hinge)
    ok_checked = ok_collapses = 0
    ok_details: Dict[str, Any] = {}
    for key in sorted(ora_by_key.keys()):
        rec_ok = ora_by_key[key]["oracle_k_arm7"]
        if rec_ok is not None:
            ok_details[key] = rec_ok
            if int(rec_ok["m_nodes"]) >= int(rec_ok["k_gt"]):
                ok_checked += 1
                if int(rec_ok["k_hat"]) < int(rec_ok["k_gt"]):
                    ok_collapses += 1

    all_key = f"all_{len(tb_pub)}"
    ora_out: Dict[str, Any] = {}
    ora_map_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    mr_map_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for oname, sfld, mrfld in (("C0_B1", "sc_b1", "mr_b1"), ("C1_v2", "sc_c1", "mr_c1"), ("F3_FRAME", "sc_f3", "mr_f3"), ("F3_SKIRT", "sc_sk", "mr_sk")):
        tb_o: List[Dict[str, Any]] = []
        tb_mr: List[Dict[str, Any]] = []
        omap: Dict[str, Dict[str, Any]] = {}
        mmap: Dict[str, Dict[str, Any]] = {}
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            o = ev_g05._score_oracle_matrix_g05(ora_by_key[key][sfld], gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc)
            o.update({k: pm[k] for k in ("arrangement_id", "archetype", "is_native_s0", "is_tight_pan", "is_faithful_mix", "is_short_med_release", "is_crisp_attack", "is_crisp_release", "n_tracks")})
            tb_o.append(o)
            omap[pm["arrangement_id"]] = o
            mr_m = ora_by_key[key][mrfld]
            if mr_m is not None:
                omr = ev_g05._score_oracle_matrix_g05(mr_m, gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc, binary_only=True)
                omr.update({k: pm[k] for k in ("arrangement_id", "is_native_s0", "is_faithful_mix", "n_tracks")})
                tb_mr.append(omr)
                mmap[pm["arrangement_id"]] = omr
        ora_map_by_name[oname] = omap
        mr_map_by_name[oname] = mmap
        ta_oct: Dict[str, int] = {}
        for cid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async", "M8_06_ctrl_dry_fm_harm_bloom_no_oct"):
            ck = f"TA::{cid}"
            if ck in ora_by_key:
                gt_p = {int(n["pitch_midi"]) for n in gt_store[ck]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = ora_by_key[ck][sfld]
                ta_oct[cid] = int(sum(1 for r in range(len(scm)) if any(scm[r, i] > 0.0 and (21 + i) not in gt_p and ((21 + i) % 12) in gt_pc for i in range(88))))
        ora_out[oname] = {
            all_key: ev_g04._agg_ora_slice(tb_o),
            "faithful_mixes": ev_g04._agg_ora_slice([x for x in tb_o if x["is_faithful_mix"]]),
            "native_s0": ev_g04._agg_ora_slice([x for x in tb_o if x["is_native_s0"]]),
            "varispeed_s_ne0": ev_g04._agg_ora_slice([x for x in tb_o if not x["is_native_s0"]]),
            "2trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 2]),
            "3trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 3]),
            "4trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 4]),
            "crisp_atk_T": ev_g04._agg_ora_slice([x for x in tb_o if x["is_crisp_attack"]]),
            "crisp_atk_F": ev_g04._agg_ora_slice([x for x in tb_o if not x["is_crisp_attack"]]),
            "short_med_rel_T": ev_g04._agg_ora_slice([x for x in tb_o if x.get("is_short_med_release") is True]),
            "short_med_rel_F": ev_g04._agg_ora_slice([x for x in tb_o if x.get("is_short_med_release") is False]),
            f"minrun2_{all_key}": ev_g04._agg_ora_slice(tb_mr, binary_only=True),
            "minrun2_faithful": ev_g04._agg_ora_slice([x for x in tb_mr if x["is_faithful_mix"]], binary_only=True),
            "oct_ctrl_halluc_frames": ta_oct,
            "per_item": tb_o,
        }

    # Oracle R0_01 == R0_02 scale invariance (float64)
    ora_scale_inv: Dict[str, Any] = {}
    k_r01, k_r02 = "TA::R0_01_scale_05x_3trk_plate", "TA::R0_02_scale_20x_3trk_plate"
    if k_r01 in ora_by_key and k_r02 in ora_by_key:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3"), ("F3_SKIRT", "sc_sk")):
            a_sc, b_sc = ora_by_key[k_r01][sfld], ora_by_key[k_r02][sfld]
            diff = float(np.max(np.abs(a_sc - b_sc))) if a_sc.size else 0.0
            ora_scale_inv[oname] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0), "same_sign": bool(np.array_equal(a_sc > 0.0, b_sc > 0.0))}

    arm_specs: List[Tuple[str, str, bool, str, bool, str]] = [
        ("arm1_b1", "continuity_baseline", False, "arm1_b1", False, "C0_B1"),
        ("arm1_b1_k1", "diagnostic_only", False, "arm1_b1", True, "C0_B1"),
        ("arm2_b2_c1v2_d15", "gating_baseline", False, "arm2_b2_c1v2_d15", False, "C1_v2"),
        ("arm2_s3b", "diagnostic_only", False, "arm2_s3b", False, "C1_v2"),
        ("arm2_k1", "diagnostic_only", False, "arm2_s3b", True, "C1_v2"),
        ("arm2_b2_no_async_d15", "diagnostic_only", False, "arm2_b2_no_async_d15", False, "C1_v2"),
        ("arm3_g3s2_f3_frame_d15", "gating_baseline", False, "arm3_g3s2_f3_frame_d15", False, "F3_FRAME"),
        ("arm3_s3b", "diagnostic_only", False, "arm3_s3b", False, "F3_FRAME"),
        ("arm3_k1", "diagnostic_only", False, "arm3_s3b", True, "F3_FRAME"),
        (INCUMBENT_ARM, "primary_baseline_incumbent", False, INCUMBENT_ARM, False, "F3_SKIRT"),
        ("arm5_s3b", "diagnostic_only", False, "arm5_s3b", False, "F3_SKIRT"),
        ("arm5_k1", "diagnostic_only", False, "arm5_s3b", True, "F3_SKIRT"),
        (S2B_DIAG_ARM, "diagnostic_only_not_selectable", False, S2B_DIAG_ARM, False, "F3_SKIRT"),
        ("arm6_s3b", "diagnostic_only_not_selectable", False, "arm6_s3b", False, "F3_SKIRT"),
        ("arm6_k1", "diagnostic_only_not_selectable", False, "arm6_s3b", True, "F3_SKIRT"),
        (SOLE_HEADLINE_ARM, "sole_headline_contender", True, SOLE_HEADLINE_ARM, False, "F3_SKIRT"),
        ("arm7_s3b", "diagnostic_only_not_selectable", False, "arm7_s3b", False, "F3_SKIRT"),
        ("arm7_k1", "diagnostic_only_not_selectable", False, "arm7_s3b", True, "F3_SKIRT"),
    ]

    def _get_ev(key: str, src_f: str, force_k1: bool) -> List[Dict[str, Any]]:
        evs = preds_locked[key][src_f]
        return [{**e, "track_id": "track_1"} for e in evs] if force_k1 else evs

    e2g = g03_s2_m.events_to_grid100
    arms_out: Dict[str, Any] = {}
    for arm_id, role, promo_ok, src_f, force_k1, own_ora in arm_specs:
        ta_rows: List[Dict[str, Any]] = []
        tb_rows: List[Dict[str, Any]] = []
        sc_tot: Dict[str, List[int]] = {}
        r06_shifts: Dict[str, Dict[str, int]] = {}
        tot_ov = tot_np = tot_sh = tot_sh_neof = 0

        for key in sorted(ta_pub.keys()):
            pm = ta_pub[key]
            eid = pm["excerpt_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            g100 = e2g(ev, pm["duration_s"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            off100 = ev_g05._match_off_tol(gt, ev, 0.100, 0.100, 0.20)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp, rtot = ev_g04._count_rest(g100, gt_store[key]["rest"])
            gs, gc_n, gtot = ev_g05._same_pitch_gaps_le_200ms(ev)
            dp = ev_g05._dur_profile(ev)
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
                extra["oct_halluc_dur_s"] = _oct_halluc_dur_s(gt, ev)
            elif eid in R0_06_MULTISHIFT_IDS:
                ce = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                te = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
                extra["clack_ev"] = ce; extra["trem_ev"] = te
                r06_shifts[eid] = {"clack_ev": ce, "trem_ev": te}
            elif eid in ("M1_08_ctrl_2trk_mod_bed_only", "M7_10_ctrl_perc_bleed_sparse"):
                extra["fp_ev"] = int(m50["fp"])
                extra.update(_decompose_ctrl_fps(gt, ev))
            elif eid == "M2_04_ctrl_hold_under_release":
                extra["quiet_note_max_end_s"] = round(max((float(e["offset_s"]) for e in ev), default=0.0), 4)
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = sorted({int(n["pitch_midi"]) for n in gt})
                extra["same_pitch_ev"] = int(sum(1 for e in ev if int(e["pitch_midi"]) in gt_p))
                extra["m50_tp"] = int(m50["tp"])
                extra["non_merge_ge5_tp"] = bool(extra["same_pitch_ev"] >= 5 and int(m50["tp"]) >= 5)
            elif eid == "M7_07_strum_colocated_octaves":
                extra["exact_frac"] = round(int(m50["tp"]) / max(1, len(gt)), 4)
            elif eid in ("M8_01_slow_atk_2trk_60ms", "M8_02_slow_atk_2trk_120ms_plate"):
                l250, _ = ev_g04._match_lags_and_sc(gt, ev, 0.250)
                lq = ev_g05._lag_quantiles_ms(l250)
                for tol in (100, 150, 200, 250):
                    extra[f"m{tol}"] = round(float(ev_g02.match_mirex_events(gt, ev, tol / 1000.0, False)["f1"]), 4)
                extra["lag250_sgn_p10_ms"] = lq["p10"]
                extra["lag250_sgn_p50_ms"] = lq["p50"]
                extra["lag250_sgn_p90_ms"] = lq["p90"]
            elif eid in ("M8_03_long_rel_onset_in_tail_400ms", "M8_04_long_rel_tightpan_3trk"):
                extra["m100"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.100, False)["f1"]), 4)
                extra["density"] = round(len(ev) / max(len(gt), 1), 3)
            elif eid == "M8_05_ctrl_vibrato_no_chatter_cross":
                extra["same_trk_gaps"] = gs
                extra["cross_trk_gaps"] = gc_n
                extra["total_gaps"] = gtot
            elif eid == "M8_06_ctrl_dry_fm_harm_bloom_no_oct":
                extra.update(ev_g05._m8_06_bloom_fps(gt, ev, 0.050))
            elif eid == "M8_09_ctrl_2trk_simul_oct_double":
                hi_gt = [n for n in gt if int(n.get("track_id", 0)) == 1]
                lo_gt = [n for n in gt if int(n.get("track_id", 0)) == 0]
                m_hi = ev_g02.match_mirex_events(hi_gt, ev, 0.050, False)
                m_lo = ev_g02.match_mirex_events(lo_gt, ev, 0.050, False)
                extra["upper_oct_tp"] = int(m_hi["tp"])
                extra["upper_oct_rec"] = round(int(m_hi["tp"]) / max(1, len(hi_gt)), 4)
                extra["lower_tp"] = int(m_lo["tp"])
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            ta_rows.append({
                "excerpt_id": eid, "tier": pm["tier"], "is_control": pm["is_control"],
                "rest_class": pm["rest_class"], "rest_twin_group": pm["rest_twin_group"],
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "off100": round(float(off100["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": int(det["k_gt"]), "k_hat": int(det["k_hat"]),
                "id_switches": int(det["id_switches"]), "rest_fp": rfp, "rest_tot": rtot,
                "same_pitch_gaps_le_200ms_same_trk": gs, "same_pitch_gaps_le_200ms_cross_trk": gc_n,
                "same_pitch_gaps_le_200ms_total": gtot, **dp, "extra": extra,
            })

        omap = ora_map_by_name[own_ora]
        mmap = mr_map_by_name[own_ora]
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            aid_m = pm["arrangement_id"]
            gt = gt_store[key]["gt"]
            am = gt_store[key]["am"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            g100 = e2g(ev, pm["duration_s"])
            pd_k = preds_locked[key]
            tr_key = "tracker_a7" if src_f.startswith("arm7") else ("tracker_a6" if src_f.startswith("arm6") else ("tracker_b3" if src_f.startswith("arm5") else ""))
            proxy_src = {
                "arm2_s3b": "arm2_b2_c1v2_d15",
                "arm3_s3b": "arm3_g3s2_f3_frame_d15",
                "arm5_s3b": INCUMBENT_ARM,
                "arm6_s3b": S2B_DIAG_ARM,
                "arm7_s3b": SOLE_HEADLINE_ARM,
            }.get(src_f, src_f)
            dg_stub = {
                "proxy": pd_k.get("proxy", {}).get(proxy_src, {}),
                "tracker": pd_k.get(tr_key, {}) if tr_key else {},
            }
            row, sc_cnt = ev_g05._score_tb_item_g05(aid_m, am, gt, ev, g100, dg_stub, ev_g04, ev_g03, ev_g02, ev_s2, b1_m)
            if aid_m in omap:
                row["ora_minus_m50_snd"] = round(float(omap[aid_m]["snd"]["f1"]) - float(row["m50_snd"]), 4)
            tb_rows.append(row)
            for sc, (tp, tot) in sc_cnt.items():
                box = sc_tot.setdefault(sc, [0, 0])
                box[0] += tp; box[1] += tot

        tb_slices = ev_g05._build_tb_slices_g05(tb_rows, omap, mmap, ev_g04, all_key=all_key) if tb_rows else {}
        if tb_rows:
            assert len(tb_slices) == 35, f"Expected 35 slices, got {len(tb_slices)}"
        sc_summary = {sc: {"tp": v[0], "n": v[1], "rec": round(v[0] / max(v[1], 1), 4)} for sc, v in sorted(sc_tot.items())}
        ta_by_tier: Dict[str, Any] = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "M8", "R0"):
            sub = [r for r in ta_rows if r["tier"] == tr]
            if sub:
                ta_by_tier[tr] = {
                    "n": len(sub),
                    "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                    "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                    "off100": round(float(np.mean([r["off100"] for r in sub])), 4),
                    "fr100": round(float(np.mean([r["fr100"] for r in sub])), 4),
                    "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                    "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                    "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                }
        ta9_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0") if t in ta_by_tier]
        ta8_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0") if t in ta_by_tier]
        ta9 = round(float(np.mean([ta_by_tier[t]["m50"] for t in ta9_t])), 4) if ta9_t else 0.0
        ta9_off50 = round(float(np.mean([ta_by_tier[t]["off50"] for t in ta9_t])), 4) if ta9_t else 0.0
        ta8 = round(float(np.mean([ta_by_tier[t]["m50"] for t in ta8_t])), 4) if ta8_t else 0.0
        rest_dec = ev_g04._summarize_rest_decoupled(ta_rows)

        if k_r01 in preds_locked and k_r02 in preds_locked:
            r0_g05 = _sanitize_r0(ev_g04._r0_compare(_get_ev(k_r01, src_f, force_k1), _get_ev(k_r02, src_f, force_k1), s3b_m._ari))
        else:
            r0_g05 = {}
        assert len(r06_shifts) == 3, f"Expected 3 R0_06 multishift items for {arm_id}, got {sorted(r06_shifts)}"

        arms_out[arm_id] = {
            "role": role,
            "promotion_eligible": promo_ok,
            "own_oracle": own_ora,
            "n_proxy_cache_hits": int(proxy_audit[src_f]["n_proxy_cache_hits"]) if src_f in proxy_audit else 0,
            "same_pitch_overlaps": tot_ov,
            "nonpos_dur_events": tot_np,
            "short_lt_40ms_events": tot_sh,
            "short_lt_40ms_non_eof": tot_sh_neof,
            "tier_b_slices": tb_slices,
            "tier_b_per_item": tb_rows,
            "tier_b_sounding_class": sc_summary,
            "tier_a_macro_9": ta9,
            "tier_a_macro_9_off50": ta9_off50,
            "tier_a_macro_8_compat": ta8,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_rest_decoupled": rest_dec,
            "r0_06_multishift": {
                "shifts": r06_shifts,
                "max_clack_ev": max(v["clack_ev"] for v in r06_shifts.values()),
                "max_trem_ev": max(v["trem_ev"] for v in r06_shifts.values()),
            },
            "r0_scale_inv_g05": r0_g05,
            "tier_a_per_item": ta_rows,
        }

    # Strictly ONE confirmatory test + exploratory paired stats (E4: stored 4-dp)
    def _pmap(aid: str) -> Dict[str, Dict[str, Any]]:
        return {r["arrangement_id"]: r for r in arms_out[aid]["tier_b_per_item"]}

    pm1, pm2, pm2na, pm3 = _pmap("arm1_b1"), _pmap("arm2_b2_c1v2_d15"), _pmap("arm2_b2_no_async_d15"), _pmap("arm3_g3s2_f3_frame_d15")
    pm5, pm6, pm7 = _pmap(INCUMBENT_ARM), _pmap(S2B_DIAG_ARM), _pmap(SOLE_HEADLINE_ARM)
    aids_all = sorted(pm7.keys())
    aids_1345 = [a for a in aids_all if int(pm7[a]["archetype"]) in (1, 3, 4, 5)]
    aids_1345_nosfz = [a for a in aids_1345 if int(pm7[a].get("n_sfz_tracks", 0)) == 0]

    a7_arr = np.asarray([float(pm7[a]["m50_snd"]) for a in aids_all], dtype=np.float64)
    a5_arr = np.asarray([float(pm5[a]["m50_snd"]) for a in aids_all], dtype=np.float64)
    diff_conf = np.round(a7_arr - a5_arr, 12) + 0.0
    conf_zero_var = False
    conf_t: Optional[float]
    conf_dz: Optional[float]
    if len(diff_conf) >= 2 and float(np.std(diff_conf, ddof=1)) > 0.0:
        tres = stats.ttest_1samp(diff_conf, 0.0, alternative="greater")
        conf_t, conf_p1 = float(tres.statistic), float(tres.pvalue)
        conf_dz = float(np.mean(diff_conf) / np.std(diff_conf, ddof=1))
    else:
        conf_zero_var = True
        conf_t = None
        conf_p1 = 0.0 if (len(diff_conf) and float(np.mean(diff_conf)) > 0.0) else 1.0
        conf_dz = None
    confirmatory_test = {
        "designation": "SOLE pre-designated confirmatory test (G05_CONTRACT.md:L170); all other tests strictly exploratory",
        "arm_a": SOLE_HEADLINE_ARM,
        "arm_b": INCUMBENT_ARM,
        "slice": all_key,
        "metric": "m50_snd",
        "test": "one_sided_paired_t_greater",
        "alpha": 0.05,
        "n": len(diff_conf),
        "df": max(0, len(diff_conf) - 1),
        "mean_diff_4dp": round(float(np.mean(diff_conf)), 4) if len(diff_conf) else 0.0,
        "t_stat": conf_t,
        "p1_gt": conf_p1,
        "cohen_dz": conf_dz,
        "zero_variance": conf_zero_var,
        "significant_alpha_005": bool(conf_p1 < 0.05),
    }

    def _pair(pma: Dict[str, Any], pmb: Dict[str, Any], ids: Sequence[str], metric: str) -> Dict[str, Any]:
        if len(ids) < 2:
            return {"n": len(ids), "note": "insufficient_n_for_paired_stats"}
        return ev_g05._paired_stats_g05([float(pma[a][metric]) for a in ids], [float(pmb[a][metric]) for a in ids])

    paired = {
        "exploratory_note": "Unadjusted exploratory statistics; only `confirmatory_test` is confirmatory.",
        "arm7_vs_arm5_m50_snd": _pair(pm7, pm5, aids_all, "m50_snd"),
        "arm7_vs_arm5_m100_snd": _pair(pm7, pm5, aids_all, "m100_snd"),
        "arm7_vs_arm5_off50_snd": _pair(pm7, pm5, aids_all, "off50_snd"),
        "arm7_vs_arm5_off100_snd": _pair(pm7, pm5, aids_all, "off100_snd"),
        "arm7_vs_arm5_fr100_snd": _pair(pm7, pm5, aids_all, "fr100_snd"),
        "arm7_vs_arm5_tf1_snd": _pair(pm7, pm5, aids_all, "track_f1_snd"),
        "arm7_vs_arm5_ari_snd": _pair(pm7, pm5, aids_all, "ari_snd"),
        "arm7_vs_arm6_s2b_m50_snd": _pair(pm7, pm6, aids_all, "m50_snd"),
        "arm7_vs_arm6_s2b_off50_snd": _pair(pm7, pm6, aids_all, "off50_snd"),
        "arm7_vs_arm6_s2b_tf1_snd": _pair(pm7, pm6, aids_all, "track_f1_snd"),
        "arm6_s2b_vs_arm5_m50_snd": _pair(pm6, pm5, aids_all, "m50_snd"),
        "arm6_s2b_vs_arm5_off50_snd": _pair(pm6, pm5, aids_all, "off50_snd"),
        "arm7_vs_arm3_g3s2_m50_snd": _pair(pm7, pm3, aids_all, "m50_snd"),
        "arm7_vs_arm2_b2_m50_snd": _pair(pm7, pm2, aids_all, "m50_snd"),
        "arm7_vs_arm1_b1_m50_snd": _pair(pm7, pm1, aids_all, "m50_snd"),
        "arm5_b3_vs_arm2_b2_m50_snd": _pair(pm5, pm2, aids_all, "m50_snd"),
        "arm5_b3_vs_arm3_g3s2_m50_snd": _pair(pm5, pm3, aids_all, "m50_snd"),
        "arm2_na_vs_arm2_m50_snd": _pair(pm2na, pm2, aids_all, "m50_snd"),
        "arm7_vs_arm5_arch_1345_m50_snd": _pair(pm7, pm5, aids_1345, "m50_snd"),
        "arm7_vs_arm5_arch_1345_no_sfz_m50_snd": _pair(pm7, pm5, aids_1345_nosfz, "m50_snd"),
        "arm7_vs_arm2_arch_1345_no_sfz_m50_snd": _pair(pm7, pm2, aids_1345_nosfz, "m50_snd"),
    }

    # Programmatic sorted outliers (E8 & E10)
    ta5_map = {r["excerpt_id"]: r for r in arms_out[INCUMBENT_ARM]["tier_a_per_item"]}
    ta7_map = {r["excerpt_id"]: r for r in arms_out[SOLE_HEADLINE_ARM]["tier_a_per_item"]}
    ta_diffs = sorted(
        [
            {"excerpt_id": eid, "b3_m50": ta5_map[eid]["m50"], "cand_m50": ta7_map[eid]["m50"], "delta_m50": round(ta7_map[eid]["m50"] - ta5_map[eid]["m50"], 4)}
            for eid in sorted(ta7_map)
            if ta7_map[eid]["m50"] != ta5_map[eid]["m50"]
        ],
        key=lambda d: (-d["delta_m50"], d["excerpt_id"]),
    )
    tb_diffs = sorted(
        [
            {
                "arrangement_id": a, "archetype": pm7[a]["archetype"],
                "is_crisp_attack": pm7[a]["is_crisp_attack"], "is_short_med_release": pm7[a].get("is_short_med_release"),
                "b3_m50_snd": pm5[a]["m50_snd"], "cand_m50_snd": pm7[a]["m50_snd"],
                "delta_m50_snd": round(pm7[a]["m50_snd"] - pm5[a]["m50_snd"], 4),
                "cand_m50_oct_sec": pm7[a]["m50_oct_sec"], "cand_lag250_sgn_p50_ms": pm7[a]["lag250_sgn_p50_ms"],
                "b3_off50_snd": pm5[a]["off50_snd"], "cand_off50_snd": pm7[a]["off50_snd"],
                "b3_ari_snd": pm5[a]["ari_snd"], "cand_ari_snd": pm7[a]["ari_snd"],
            }
            for a in aids_all
        ],
        key=lambda d: (-d["delta_m50_snd"], d["arrangement_id"]),
    )

    counts_obs = {
        "n_ta": len(ta_pub),
        "n_tb": len(tb_pub),
        "total_tb_gt": int(total_tb_gt),
        "n_tb_faithful": sum(1 for pm in tb_pub.values() if pm["is_faithful_mix"]),
        "n_tb_native": sum(1 for pm in tb_pub.values() if pm["is_native_s0"]),
        "n_tb_varispeed": sum(1 for pm in tb_pub.values() if not pm["is_native_s0"]),
        "n_tb_short_med_rel": sum(1 for pm in tb_pub.values() if pm.get("is_short_med_release") is True),
        "n_tb_tight_pan": sum(1 for pm in tb_pub.values() if pm["is_tight_pan"]),
        "n_tb_crisp_atk": sum(1 for pm in tb_pub.values() if pm["is_crisp_attack"]),
        "n_tb_crisp_rel80": sum(1 for pm in tb_pub.values() if pm["is_crisp_release"]),
        "n_tb_sfz_tracks_total": int(total_sfz_tracks),
        "n_controls": sum(1 for pm in ta_pub.values() if pm["is_control"]),
    }
    items_ok = True if args.dev_smoke else bool(counts_obs == EXPECTED_BLIND_COUNTS)

    sha_post = {k: sha256_file(v) for k, v in tracked_files.items()}
    sha_ok = bool(sha_pre == sha_post)
    s1_prelim = bool(sha_ok and seal_match and items_ok and controls_ok and splits_ok and seals_unopened_ok and all_proxy_hits_zero)

    safety_checks, s5_detail, gen_checks, cont_floor, verdict, dens_bounds = evaluate_f009_gates(
        arms_out["arm1_b1"], arms_out["arm2_b2_c1v2_d15"], arms_out["arm3_g3s2_f3_frame_d15"],
        arms_out[INCUMBENT_ARM], arms_out[SOLE_HEADLINE_ARM], all_key,
        ora_scale_inv, f1_max_inv_delta, ok_collapses, ok_checked,
        conf_p1, s1_prelim=s1_prelim, dev_smoke=bool(args.dev_smoke),
    )

    c_free_post = round(shutil.disk_usage(disk_anchor).free / 1e9, 3)
    res_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results_payload: Dict[str, Any] = {
        "schema": "g05_blind_v5_results_v1",
        "mode": mode_lbl,
        "utc_timestamp": res_ts,
        "authority": "F009_PRE_BLIND_LOCK.md / Entry 081 / Entry 082",
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "incumbent_arm": INCUMBENT_ARM,
        "s2b_diagnostic_arm": S2B_DIAG_ARM,
        "secondary_policy": "strict_zero_bank_phase_a_and_b_embedded_sounding_labels",
        "t11_reuse_disabled": True,
        "t11_fe_sharing_disabled": True,
        "t15_proxy_cache_disabled": True,
        "all_proxy_cache_hits_zero": all_proxy_hits_zero,
        "n_proxy_cache_hits_by_arm": n_proxy_cache_hits_by_arm,
        "proxy_audit_by_arm": proxy_audit,
        "blind_v5_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "manifest_splits_checked": manifest_splits_checked,
        "counts_observed": counts_obs,
        "items_ok": items_ok,
        "controls_present_23": controls_ok,
        "seals_unopened_pre": seals_unopened_ok,
        "workers": n_w,
        "cal_wall_s": cal_wall,
        "init_wall_s": init_wall,
        "phase_a_wall_s": phase_a_wall,
        "phase_b_oracle_wall_s": phase_b_oracle_wall,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "worker_pa_wall_s": {str(k): v for k, v in sorted(worker_pa_wall.items())},
        "worker_pb_wall_s": {str(k): v for k, v in sorted(worker_pb_wall.items())},
        "free_disk_gb_pre": c_free_pre,
        "free_disk_gb_post": c_free_post,
        "locked_cfg": LOCKED_CFG_DICT,
        "pre_grade_seal_sha256": seal_sha,
        "predictions_sha256": pred_sha,
        "pre_grade_seal_match": seal_match,
        "n_tracked_files": len(tracked_files),
        "sha_pre": sha_pre,
        "sha_post": sha_post,
        "sha_pre_eq_post": sha_ok,
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_arm7": {"collapses": ok_collapses, "checked": ok_checked, "details": ok_details},
        "oracle_r0_scale_inv": ora_scale_inv,
        "oracle_summary": ora_out,
        "tracker_counters_b3_all": dict(sorted(tracker_b3_all.items())),
        "tracker_counters_a6_all": dict(sorted(tracker_a6_all.items())),
        "tracker_counters_a7_all": dict(sorted(tracker_a7_all.items())),
        "tracker_counters_a7_tb": dict(sorted(tracker_a7_tb.items())),
        "audit_companions": {
            "total_tp50_b3": int(arms_out[INCUMBENT_ARM]["tier_b_slices"].get(all_key, {}).get("total_tp_snd", 0)),
            "total_tp50_cand": int(arms_out[SOLE_HEADLINE_ARM]["tier_b_slices"].get(all_key, {}).get("total_tp_snd", 0)),
            "total_tp50_delta": int(arms_out[SOLE_HEADLINE_ARM]["tier_b_slices"].get(all_key, {}).get("total_tp_snd", 0)) - int(arms_out[INCUMBENT_ARM]["tier_b_slices"].get(all_key, {}).get("total_tp_snd", 0)),
            "total_pred_b3": int(arms_out[INCUMBENT_ARM]["tier_b_slices"].get(all_key, {}).get("total_pred", 0)),
            "total_pred_cand": int(arms_out[SOLE_HEADLINE_ARM]["tier_b_slices"].get(all_key, {}).get("total_pred", 0)),
            "total_pred_delta": int(arms_out[SOLE_HEADLINE_ARM]["tier_b_slices"].get(all_key, {}).get("total_pred", 0)) - int(arms_out[INCUMBENT_ARM]["tier_b_slices"].get(all_key, {}).get("total_pred", 0)),
            "m8_09_off50_b3": s5_detail["scalars"]["m8_09_off50_b3"],
            "m8_09_off50_cand": s5_detail["scalars"]["m8_09_off50_cand"],
            "m7_07_bloom_raw_triggers": int(preds_locked.get("TA::M7_07_strum_colocated_octaves", {}).get("tracker_a7", {}).get("n_bloom_raw_triggers", 0)),
            "m7_07_bloom_applied_reroot": int(preds_locked.get("TA::M7_07_strum_colocated_octaves", {}).get("tracker_a7", {}).get("n_bloom_applied_reroot", 0)),
        },
        "density_bounds_used": dens_bounds,
        "confirmatory_test": confirmatory_test,
        "safety_checks": safety_checks,
        "s5_detail": s5_detail,
        "generalization_checks": gen_checks,
        "continuity_floor": cont_floor,
        "headline_verdict": verdict,
        "paired_comparisons": paired,
        "ta_outliers_cand_vs_b3": ta_diffs,
        "tb_outliers_cand_vs_b3": tb_diffs,
        "arms": arms_out,
    }

    recount_info = _clean_room_recount(
        pred_path, ta_man_p, tb_dir, tb_slug_map, tb_pub, ta_pub, all_key,
        results_payload, ev_g05, ev_g04, ev_g02, ev_s2, b1_m, g03_s2_m,
    )
    results_payload["clean_room_recount"] = recount_info
    if recount_info["recount_mismatches"] > 0:
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = "FAIL (keep B3)"

    nonfin = _check_nonfinite(results_payload) + _check_nonfinite(preds_locked)
    has_pd15 = _contains_post_d15_key(results_payload)
    results_payload["nonfinite_count"] = nonfin
    if nonfin > 0 or has_pd15:
        reason = f"nonfinite={nonfin},post_d15={has_pd15}"
        return _write_q_and_retire("FAILED_CHECK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", reason, [], 2)

    # Serialize ALL 5 payloads in memory & scan together BEFORE writing res_path!
    verdict = results_payload["headline_verdict"]
    res_text = json.dumps(results_payload, indent=2, sort_keys=True, allow_nan=False)
    res_bytes_lf = to_lf_bytes(res_text)
    res_sha = sha256_bytes(res_bytes_lf)

    verified = bool(
        sha_ok and seal_match and items_ok and controls_ok and splits_ok and seals_unopened_ok
        and all_proxy_hits_zero and nonfin == 0 and recount_info["recount_mismatches"] == 0
        and (not _contains_post_d15_key(results_payload))
    )
    rec_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    recount_payload = {
        "schema": "g05_blind_v5_recount_receipt_v1",
        "mode": mode_lbl,
        "utc_timestamp": rec_ts,
        "results_utc_timestamp": res_ts,
        "status": "VERIFIED" if verified else "FAILED_CHECK",
        "verified": verified,
        "all_checks_pass": verified,
        "sha_pre_eq_post": sha_ok,
        "n_tracked_files": len(tracked_files),
        "pre_grade_seal_match": seal_match,
        "items_ok": items_ok,
        "controls_present_23": controls_ok,
        "splits_ok": splits_ok,
        "manifest_splits_checked": manifest_splits_checked,
        "seals_unopened_pre": seals_unopened_ok,
        "t11_reuse_disabled": True,
        "t11_fe_sharing_disabled": True,
        "t15_proxy_cache_disabled": True,
        "all_proxy_cache_hits_zero": all_proxy_hits_zero,
        "n_proxy_cache_hits_by_arm": n_proxy_cache_hits_by_arm,
        "proxy_audit_by_arm": proxy_audit,
        "nonfinite_count": nonfin,
        "zero_leak_hits": 0,
        "zero_leak_details": [],
        "recount_arms": list(RECOUNT_ARMS),
        "recount_mismatches": recount_info["recount_mismatches"],
        "recount_details": recount_info["mismatch_details"],
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_arm7": {"collapses": ok_collapses, "checked": ok_checked},
        "blind_v5_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "headline_verdict": verdict,
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "artifacts": {
            pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
            seal_path.name: {"sha256": seal_sha, "bytes": seal_bytes},
            res_path.name: {"sha256": res_sha, "bytes": len(res_bytes_lf)},
        },
        "free_disk_gb": c_free_post,
        "total_wall_s": results_payload["total_wall_s"],
    }
    rec_text = json.dumps(recount_payload, indent=2, sort_keys=True, allow_nan=False)
    rec_bytes_lf = to_lf_bytes(rec_text)
    rec_sha = sha256_bytes(rec_bytes_lf)

    scan_bundle: Dict[str, str] = {
        pred_path.name: pred_text,
        seal_path.name: seal_text,
        res_path.name: res_text,
        rec_path.name: rec_text,
    }
    ret_bytes_lf: Optional[bytes] = None
    if not args.dev_smoke:
        ret_payload = {
            "schema": "g05_blind_v5_retirement_receipt_v1",
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "authority": "F009_PRE_BLIND_LOCK.md / Entry 081 / Entry 082",
            "status": "PERMANENTLY_RETIRED",
            "blind_v5_queries_opened": 1,
            "permanently_retired": True,
            "retries": 0,
            "original_seal_receipts_untouched": {
                k: sha_post[k] for k in (
                    "g05_seal_a", "g05_seal_b", "g05_priv_seal_a", "g05_priv_seal_b",
                    "g04_seal_a", "g04_seal_b", "g04_ret_receipt",
                    "g03_seal_a", "g03_seal_b", "g03_ret_receipt",
                    "g02_seal_a", "g02_seal_b", "g02_ret_receipt",
                    "g01_seal_a", "g01_seal_b",
                )
            },
            "retired_manifests_sha256": {"manifest_a": sha_post["manifest_a"], "manifest_b": sha_post["manifest_b"]},
            "outputs": {pred_path.name: pred_sha, seal_path.name: seal_sha, res_path.name: res_sha, rec_path.name: rec_sha},
            "headline_verdict": verdict,
        }
        ret_text = json.dumps(ret_payload, indent=2, sort_keys=True, allow_nan=False)
        ret_bytes_lf = to_lf_bytes(ret_text)
        scan_bundle[ret_path.name] = ret_text

    leak_hits = _zero_leak_scan(
        scan_bundle,
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=priv_tokens,
        patch_name_secrets=patch_name_secrets,
        seed_secrets=seed_secrets,
        engine_secrets=engine_secrets,
    )
    if leak_hits:
        return _write_q_and_retire("FAILED_LEAK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_b_5json_bundle_leak", leak_hits, 3)

    # Write results, recount, and (live) retirement receipt as exact LF bytes
    res_path.write_bytes(res_bytes_lf)
    assert sha256_file(res_path) == res_sha
    rec_path.write_bytes(rec_bytes_lf)
    assert sha256_file(rec_path) == rec_sha
    if ret_bytes_lf is not None:
        ret_path.write_bytes(ret_bytes_lf)
        if canon_ret_path.resolve() != ret_path.resolve():
            canon_ret_path.parent.mkdir(parents=True, exist_ok=True)
            canon_ret_path.write_bytes(ret_bytes_lf)

    print(f"\n=== G05 {mode_lbl} SUMMARY (verdict={verdict}, status={recount_payload['status']}, wall={results_payload['total_wall_s']}s) ===", flush=True)
    print(
        f"  Oracle TB snd ({all_key}): "
        + " | ".join(f"{on}={ora_out[on][all_key].get('snd_f1', 0):.4f}" for on in ("C0_B1", "C1_v2", "F3_FRAME", "F3_SKIRT")),
        flush=True,
    )
    t_str = f"{conf_t:.4f}" if conf_t is not None else "None(zero_var)"
    dz_str = f"{conf_dz:+.3f}" if conf_dz is not None else "None(zero_var)"
    print(f"  Confirmatory paired-t ({all_key} M50_snd cand vs B3): md4={confirmatory_test['mean_diff_4dp']:+.4f} t={t_str} p1={conf_p1:.6f} dz={dz_str}", flush=True)
    print(
        f"  Gates: S={sum(safety_checks.values())}/{len(safety_checks)} (S5 {s5_detail['n_gating_pass']}/{s5_detail['n_gating_clauses']}) "
        f"| G={sum(gen_checks.values())}/{len(gen_checks)} | C={sum(cont_floor.values())}/{len(cont_floor)}",
        flush=True,
    )
    for aid in RECOUNT_ARMS:
        ar = arms_out[aid]
        tb = ar["tier_b_slices"].get(all_key, {})
        tbf = ar["tier_b_slices"].get("faithful_mixes", {})
        rd = ar["tier_a_rest_decoupled"]
        tag = "*" if ar["promotion_eligible"] else ("+" if aid in GATING_BASELINE_ARMS else "-")
        print(
            f"  [{tag}] {aid:28s} | M50s={tb.get('m50_snd',0):.4f} faith={tbf.get('m50_snd',0) if tbf.get('n') else 0:.4f} "
            f"Off50={tb.get('off50_snd',0):.4f} Fr100={tb.get('fr100_snd',0):.4f} TF1s={tb.get('track_f1_snd',0):.4f} "
            f"TA9={ar['tier_a_macro_9']:.4f} ded={rd['dedicated_trap_fp']}/{rd['dedicated_trap_tot']} mix_dd={rd['mixed_reverb_dedup_fp']}/{rd['mixed_reverb_dedup_tot']}",
            flush=True,
        )
    return 0 if verified else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
