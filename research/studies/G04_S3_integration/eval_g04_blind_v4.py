#!/usr/bin/env python3
"""ONE-SHOT Hermetic `G04 blind_v4` Evaluator (`F-008` · `R71-Branch-G`, Zero-Bank, CPU-Only).

Implements Director Entry 070 (`DIRECTOR_LOG.md:L4480-4488`, `D-F008-1..D-F008-5`),
`G04_CONTRACT.md §5` (`b5214a49...`), and `F008_PRE_BLIND_LOCK.md`:
- `install_audit_guard()` strictly inside `main()`, `_worker_loop()`, and `run_selftest()`
  (`AST top_expr == []`).
- Zero hardcoded private directory paths or literals (`--tier-a-dir`, `--tier-b-dir`,
  and in live mode `--private-seal-a`, `--private-seal-b`, `--expected-lock-sha` are required).
- `allow_pickle=False` on every `np.load`; strict zero-bank in BOTH Phase A and Phase B;
  `FORBIDDEN_MAIN` blocks all `3` retired blind splits (`G01`, `G02`, `G03`), `blind_eval_*`
  dirs (exact allowlist strictly for `8` public receipt JSONs in `main()` only, never in
  workers), `general_separator_bank`, `AB-Lab`, `immutable_export`, `vault_recovery`, `rclone.conf`.
- **Strictly LIVE & UNCACHED on `G04 blind_v4` (`D-F008-4`):** `T1.1` cross-run reuse and
  `T1.5` `proxy_cache` are **structurally absent** (no CLI flags, `proxy_cache=None`
  unconditionally, fresh `s3a_cache={}` per song/arm, `n_proxy_cache_hits == 0` asserted).
- **Quadruple caller guard (`D-F008-4`):** explicit `WINNER_S3B_CFG`, `G04S1Config`,
  `G04S2Config`, `G04S3Config` asserted in `main()` and every worker.
- **Exact `D-F008-2` Lineup (Single `G04-S3` Contender — NO `s3b_b2_am_cd`!):**
  * `arm1_b1` (continuity floor, `C0_B1` oracle) + `[DIAG]` `arm1_b1_k1`
  * `arm2_b2_c1v2_d15` (official frozen champion `B2`, `C1_v2` oracle) + `[DIAG]` `arm2_s3b`, `arm2_k1`
  * `arm2_b2_no_async_d15` (`[DIAG-ONLY]`, `async_*` stripped, `CONTRACT:L124`, `C1_v2` oracle)
  * `arm3_g3s2_f3_frame_d15` (mandatory non-regression companion `G03-S2`, `F3_FRAME` oracle) + `[DIAG]` `arm3_s3b`, `arm3_k1`
  * `arm4_s3_0_ref_d15` (`[DIAG-ONLY]`, `promotion_eligible=False`, decomposes `S1` vs `S2+S3`, `F3_FRAME` oracle) + `[DIAG]` `arm4_s3b`, `arm4_k1`
  * `arm5_g04_s3b_b2_b1_d15` (**SOLE** headline contender & **SOLE** promotion-eligible arm, `s3b_b2_b1__c12`, `F3_SKIRT` oracle)
    + `[DIAG-ONLY, BARRED]` `arm5_ild_blend`, `arm5_s3b`, `arm5_k1`
- **Two-phase hermetic custody + leak-scan-before-write + independent clean-room recount:**
  * Phase A (`targets_opened=False`): workers receive ONLY sanitized `(key, suite, item_id, sr, scale, audio_abs)`.
    `pred_text` & `seal_text` are scanned in memory BEFORE writing `blind_v4_predictions.json` & `pre_grade_seal.json`.
  * Phase B: re-hashes `blind_v4_predictions.json`, loads GT, runs Phase B `S3a` oracles
    (`C0_B1`, `C1_v2`, `F3_FRAME`, `F3_SKIRT` + `min_run >= 2` on TB) + `oracle_k` (`forced_k = k_gt`) on `arm5 D15`,
    computes decoupled `S1..S5`, `G1..G6`, `C_floor`, and `4`-branch verdict using `_ge_d`/`_gt_d`,
    verifies `PRE == POST` across all `41` tracked SHAs (live mode), runs in-process clean-room recount
    (`recount_mismatches == 0`), scans `pred/seal/res/rec/ret` in memory BEFORE writing, and writes
    `g04_blind_v4_results.json`, `recount_receipt.json` (`items_ok` inside `verified`), and (live mode only)
    `blind_v4_retirement_receipt.json` (`blind_v4_queries_opened: 1, permanently_retired: true, retries: 0`).
"""
from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import tempfile
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_WAV = 8388608.0
MIDI_KEYS = list(range(21, 109))
SOLE_HEADLINE_ARM = "arm5_g04_s3b_b2_b1_d15"

# Exact public & seal SHA-256 registry (all 35 public files + 2 private seal SHAs + 2 blind manifest SHAs)
EXPECTED_PUBLIC_SHAS: Dict[str, str] = {
    # 10/10 frozen zero-byte-edit observer modules
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_S1": "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7",
    "G04_S2": "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca",
    "G04_S3": "18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683",
    # 6 helper evaluator scripts
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g03_dev": "c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "eval_g02_s3b": "47de3c629643e742a8bec5f5bda8211fd53a5b0a6b62b30a395a6011aeb48388",
    "eval_g04_s3": "5c5d14a81396e1bf5c845ed04704082b822319ea2610eab666ba1a8785a87e27",
    # 3 G04 Phase 0 certified triplet
    "G04_CONTRACT": "b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6",
    "build_g04_tier_a": "0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec",
    "build_g04_tier_b": "fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2",
    # 6 G04-S3 immutable closure records
    "G04_S3_PROTOCOL": "9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483",
    "G04_S3A_REPORT": "22734e83bca49006c2f8c5859ae2f734b53e0f90f12c9f6c3c9f8414e3d75fc7",
    "G04_S3B_ADDENDUM": "228bce18095cf52a59142b4d5ea5aba7194c152954b4d434f86b8d3e7ea3cb6e",
    "G04_S3B_REPORT": "26d613ab80e1b5336babfb581ef3be556420ace66f771b92d969da5e076eb16d",
    "g04_s3b_phase_b_results": "42dc4729ee2cacd821dce0c369dcfe45c6ca16cc084029b229c693d5d9b6beb3",
    "g04_s3b_phase_b_events": "647ea6c84a990d101f0e7d7745e5cc8399fc73d55dc1d6ce0b3e26e79262a602",
    # 2 public G04 seal receipts
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    # 6 prior G02/G03 receipts (4 seals + 2 retirement receipts)
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g02_ret_receipt": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g03_ret_receipt": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    # 2 prior G01 seals
    "g01_seal_a": "74c9d40aa8a4b4706b103c8744e4a85bb7cbf40f8c6d1c64fe9904c2fd026727",
    "g01_seal_b": "24427bda4645e8c10097268c15ed224a71dbf78373fb4c522093b595ace5196c",
}

EXPECTED_LIVE_SHAS: Dict[str, str] = {
    "manifest_a": "e578f7441984b1ec48e6f79442a5cd7087344dbffba4db5cddc0b52141058cc1",
    "manifest_b": "a9ac897d54dbe8becf5e995ae978800660efce76436d9fc5d9c090741fbc717a",
    "g04_priv_seal_a": "1878f9eafc4e637874e0ce82c1f7247ddaf47eb77c738e8d58fac61142a2defe",
    "g04_priv_seal_b": "ef6b007b0c70da7d16361467a88c068d82493dae141f9b03bdcf9f526c99fdab",
}

EXPECTED_DEV_MANIFEST_SHAS: Dict[str, str] = {
    "manifest_a": "f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435",
    "manifest_b": "4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337",
}

REQUIRED_18_CONTROLS: Tuple[str, ...] = (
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
    "R0_01_scale_05x_3trk_plate",
    "R0_02_scale_20x_3trk_plate",
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "R0_05_trap_fifth_tube_imd",
    "R0_06_trap_clack_and_tremolo",
)

EXPECTED_BLIND_COUNTS: Dict[str, int] = {
    "n_ta": 56,
    "n_tb": 12,
    "total_tb_gt": 2001,
    "n_tb_faithful": 5,
    "n_tb_native": 6,
    "n_tb_varispeed": 6,
    "n_tb_short_med_rel": 6,
    "n_tb_tight_pan": 2,
    "n_tb_crisp_atk": 10,
    "n_tb_crisp_rel80": 0,
    "n_controls": 18,
}

LOCKED_CFG_DICT: Dict[str, Any] = {
    "s3b_winner": {
        "use_s3a_c1": False, "use_s3b1_anchor": True, "use_s3b2_lockout": False,
        "use_fp1_trem_oct": True, "use_fp2_am_hall": True, "use_fp3_wallach": True,
        "use_fp4_order": True, "use_fp5_bass_rel": True, "max_poly": 8, "f1_variant": "D15",
    },
    "f3_frame": {
        "use_c1": False, "use_a": True, "use_b": True, "use_c": True,
        "use_c_fix1": True, "use_c_fix2": True, "use_c_hik": False,
        "use_d": False, "use_d_og": False, "use_d_tilt": False, "max_poly": 8,
    },
    "g03_s2": {"frame_mode": "f3", "use_s2_d": False, "max_poly": 8},
    "g04_s1_core_12": {
        "use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True,
        "use_r2b_ii_anov": False, "use_r3_swell": False,
        "use_r4_async": False, "use_r4_sub_only": False,
        "max_poly": 8, "f1_variant": "D15",
    },
    "g04_s2_ref": {"family": "f3kron", "s2a_mode": "none", "use_c1": False, "max_poly": 8},
    "g04_s2_skirt": {"family": "f3kron", "s2a_mode": "skirt", "use_c1": False, "max_poly": 8},
    "g04_s3_ref": {
        "extra_mode": "none", "causal_dict": False, "forward_async_nov": False,
        "use_b2_s7b_admit": False, "use_b2_am_cd": False,
        "use_d1_res_fullmix": False, "use_d2_s8_flank_rescue": False, "max_poly": 8,
    },
    "g04_s3_b2_b1": {
        "extra_mode": "none", "causal_dict": False, "forward_async_nov": True,
        "use_b2_s7b_admit": True, "use_b2_am_cd": False,
        "use_d1_res_fullmix": False, "use_d2_s8_flank_rescue": False, "max_poly": 8,
    },
    "t11_reuse_enabled": False,
    "t15_proxy_cache_enabled": False,
    "s3a_cache_policy": "fresh_empty_dict_per_song_and_arm",
}

FORBIDDEN_MAIN: Tuple[str, ...] = (
    "general_separator_bank",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_eval",
    "tier_a_blind_v2",
    "tier_b_blind_v2",
    "blind_eval_g02_v2",
    "tier_a_blind_v3",
    "tier_b_blind_v3",
    "blind_eval_g03_v3",
    "blind_eval_s3b",
    "blind_v2",
    "blind_v3",
    "custodian_" + "private/g01",
    "custodian_" + "private/g02",
    "custodian_" + "private/g03",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
    "vault_recovery",
    "rclone.conf",
)

FORBIDDEN_WORKER_PHASE_A: Tuple[str, ...] = FORBIDDEN_MAIN + (
    "arrangement_meta.json",
    "manifest.json",
    "physics_receipt",
    "seal_receipt",
    "private_seal",
    "exclude_hashes",
    "tier_a_g04_blind_seal",
    "tier_b_g04_blind_seal",
    "f008_pre_blind_lock",
    "pre_grade_seal",
    "retirement_receipt",
    "recount_receipt",
)

ALLOWED_PUBLIC_RECEIPT_SUFFIXES: Tuple[str, ...] = (
    "/studies/g04_s3_integration/eval_g04_blind_v4.py",
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "/benchmarks/g02/tier_a_g02_blind_seal_receipt.json",
    "/benchmarks/g02/tier_b_g02_blind_seal_receipt.json",
    "/benchmarks/g03/tier_a_g03_blind_seal_receipt.json",
    "/benchmarks/g03/tier_b_g03_blind_seal_receipt.json",
    "/benchmarks/g01/tier_a_blind_seal_receipt.json",
    "/benchmarks/g01/tier_b_seal_receipt.json",
)

LEAK_STATIC_TOKENS: Tuple[str, ...] = (
    "custodian_" + "private",
    "general_separator_bank",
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
    "tier_a_blind_v",
    "tier_b_blind_v",
    "exclude_hashes",
)

SAFE_DIR_SKIP_TOKENS: Set[str] = {
    "branch", "benchmarks", "r71-branch-g", "studies", "g04_s3_integration",
    "blind_eval_g04_v4", "tier_a_dev", "tier_b_dev", "tier_a", "tier_b",
    "blind_v4", "g04_blind_v4", "g04_blind_v4_results_v1",
    "g04_blind_v4_predictions_v1", "g04_blind_v4_pre_grade_seal_v1",
    "g04_blind_v4_recount_receipt_v1", "g04_blind_v4_retirement_receipt_v1",
}

NONFINITE_STRINGS: Set[str] = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}

# ---------------------------------------------------------------------------
# Audit guard & basic helpers
# ---------------------------------------------------------------------------
def _make_audit_hook(forbidden: Sequence[str], tag: str, allow_public_receipts: bool) -> Any:
    priv_tok = "custodian_" + "private"
    forb = tuple(str(x).lower() for x in forbidden)

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                if allow_public_receipts and ev in ("open", "os.stat") and (priv_tok not in s):
                    if any(s.endswith(suf) for suf in ALLOWED_PUBLIC_RECEIPT_SUFFIXES):
                        return
                for bad in forb:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path token: {bad}")

    return _hook


def install_audit_guard(forbidden: Sequence[str], tag: str, allow_public_receipts: bool = False) -> None:
    sys.addaudithook(_make_audit_hook(forbidden, tag, allow_public_receipts=allow_public_receipts))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ge_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) >= thr)


def _gt_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) > thr)


def _le_d(x: float, y: float, thr: float = 0.0) -> bool:
    return bool(round(float(x) - float(y), 6) <= thr)


def _paths() -> Dict[str, Path]:
    br = Path(__file__).resolve().parents[2]
    study = br / "studies" / "G04_S3_integration"
    return {
        "br": br,
        "study": study,
        "F008_PRE_BLIND_LOCK": study / "F008_PRE_BLIND_LOCK.md",
        "B1": br / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py",
        "S1b": br / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py",
        "S2b": br / "studies" / "G02_S2_track_clustering" / "g02_s2_clusterer.py",
        "S3a": br / "studies" / "G02_S3_dense_representation" / "g02_s3_observer.py",
        "S3b": br / "studies" / "G02_S3_dense_representation" / "g02_s3b_observer.py",
        "G03_S1": br / "studies" / "G03_F3_representation" / "g03_s1_observer.py",
        "G03_S2": br / "studies" / "G03_F3_representation" / "g03_s2_observer.py",
        "G04_S1": br / "studies" / "G04_S1_tracker_chassis" / "g04_s1_observer.py",
        "G04_S2": br / "studies" / "G04_S2_representation" / "g04_s2_observer.py",
        "G04_S3": study / "g04_s3_observer.py",
        "eval_g04_dev": br / "benchmarks" / "G04" / "eval_g04_dev.py",
        "eval_g03_dev": br / "benchmarks" / "G03" / "eval_g03_dev.py",
        "eval_g02_dev": br / "benchmarks" / "G02" / "eval_g02_dev.py",
        "eval_g02_s2": br / "studies" / "G02_S2_track_clustering" / "eval_g02_s2.py",
        "eval_g02_s3b": br / "studies" / "G02_S3_dense_representation" / "eval_g02_s3b.py",
        "eval_g04_s3": study / "eval_g04_s3.py",
        "G04_CONTRACT": br / "benchmarks" / "G04" / "G04_CONTRACT.md",
        "build_g04_tier_a": br / "benchmarks" / "G04" / "build_g04_tier_a.py",
        "build_g04_tier_b": br / "benchmarks" / "G04" / "build_g04_tier_b.py",
        "G04_S3_PROTOCOL": study / "G04_S3_PROTOCOL.md",
        "G04_S3A_REPORT": study / "G04_S3A_REPORT.md",
        "G04_S3B_ADDENDUM": study / "G04_S3B_ADDENDUM.md",
        "G04_S3B_REPORT": study / "G04_S3B_REPORT.md",
        "g04_s3b_phase_b_results": study / "dev_run_s3b" / "g04_s3b_phase_b_results.json",
        "g04_s3b_phase_b_events": study / "dev_run_s3b" / "g04_s3b_phase_b_events.json",
        "g04_seal_a": br / "benchmarks" / "G04" / "tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks" / "G04" / "tier_b_g04_blind_seal_receipt.json",
        "g02_seal_a": br / "benchmarks" / "G02" / "tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks" / "G02" / "tier_b_g02_blind_seal_receipt.json",
        "g02_ret_receipt": br / "studies" / "G02_S3_dense_representation" / "blind_eval_g02_v2" / "blind_v2_retirement_receipt.json",
        "g03_seal_a": br / "benchmarks" / "G03" / "tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks" / "G03" / "tier_b_g03_blind_seal_receipt.json",
        "g03_ret_receipt": br / "studies" / "G03_F3_representation" / "blind_eval_g03_v3" / "blind_v3_retirement_receipt.json",
        "g01_seal_a": br / "benchmarks" / "G01" / "tier_a_blind_seal_receipt.json",
        "g01_seal_b": br / "benchmarks" / "G01" / "tier_b_seal_receipt.json",
    }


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


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, str):
        return 1 if obj.strip().lower() in NONFINITE_STRINGS else 0
    if isinstance(obj, dict):
        return sum(_check_nonfinite(k) + _check_nonfinite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def _binom_ge(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / float(1 << n)


def _binom_le(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)


def _paired_wtl(a_vals: Sequence[float], b_vals: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    w = sum(1 for x, y in zip(a_vals, b_vals) if x - y > eps)
    l = sum(1 for x, y in zip(a_vals, b_vals) if y - x > eps)
    t = len(a_vals) - w - l
    n = w + l
    md = round(float(np.mean(np.asarray(a_vals) - np.asarray(b_vals))), 4) if a_vals else 0.0
    if n == 0:
        return {"w": w, "t": t, "l": l, "p1_notie": None, "p2_notie": None, "mean_diff": md}
    p1 = _binom_ge(w, n)
    p2 = min(1.0, 2.0 * min(p1, _binom_le(w, n)))
    return {"w": w, "t": t, "l": l, "p1_notie": round(p1, 6), "p2_notie": round(p2, 6), "mean_diff": md}


def _event_inv_delta(base_ev: Sequence[Dict[str, Any]], out_ev: Sequence[Dict[str, Any]]) -> float:
    sb = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in base_ev)
    so = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in out_ev)
    if len(sb) != len(so):
        return float("inf")
    md = 0.0
    for a, b in zip(sb, so):
        md = max(md, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return md


def _same_pitch_overlaps_and_dur(evs: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int, int, int]:
    """Return `(n_overlaps, n_nonpos_dur, n_short_lt_40ms, n_short_lt_40ms_non_eof)`."""
    by_k: Dict[int, List[Tuple[float, float]]] = {}
    nonpos = short = short_neof = 0
    for e in evs:
        on = float(e["onset_s"])
        off = float(e["offset_s"])
        d = off - on
        if d <= 0.0:
            nonpos += 1
        elif d < 0.040 - 1e-12:
            short += 1
            if off < dur_s - 0.005:
                short_neof += 1
        by_k.setdefault(int(e["pitch_midi"]), []).append((on, off))
    ov = 0
    for ivs in by_k.values():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i][1] > ivs[i + 1][0] + 1e-12:
                ov += 1
    return ov, nonpos, short, short_neof


def _oct_halluc_dur_s(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]]) -> float:
    """Total duration of octave-equivalent (`±12k`) non-GT events (aligned with `_octave_hallucinations`)."""
    gt_p = {int(n["pitch_midi"]) for n in gt}
    gt_pc = {p % 12 for p in gt_p}
    return round(float(sum(
        max(0.0, float(e["offset_s"]) - float(e["onset_s"]))
        for e in ev
        if int(e["pitch_midi"]) not in gt_p and (int(e["pitch_midi"]) % 12) in gt_pc
    )), 6)


def _decompose_ctrl_fps(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> Dict[str, int]:
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                err = abs(float(p["onset_s"]) - gon)
                if err <= tol_s + 1e-9:
                    pairs.append((err, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    gt_pitches = {int(g["pitch_midi"]) for g in gt_notes}
    wp = frag = oow = 0
    for pi, p in enumerate(pred_events):
        if pi in up:
            continue
        pp = int(p["pitch_midi"])
        pon = float(p["onset_s"])
        if pp not in gt_pitches:
            wp += 1
        elif any(int(g["pitch_midi"]) == pp and float(g["onset_s"]) - 0.050 <= pon <= float(g["offset_s"]) + 0.250 for g in gt_notes):
            frag += 1
        else:
            oow += 1
    return {"tp": len(up), "fp": wp + frag + oow, "wrong_pitch_fp": wp, "fragmentation_fp": frag, "same_pitch_out_of_window_fp": oow}


def _load_wav(ap: Path, sr: int, scale: float) -> np.ndarray:
    if ap.suffix.lower() == ".npy":
        w = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
        if w.ndim == 1:
            w = np.stack([w, w], axis=1)
        elif w.shape[1] == 1:
            w = np.repeat(w, 2, axis=1)
        return w[:, :2] * scale
    w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
    assert int(sr_in) == sr, f"Sample rate mismatch on {ap.name}: {sr_in} != {sr}"
    return (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale


# ---------------------------------------------------------------------------
# Quadruple caller guard (`D-F008-4`)
# ---------------------------------------------------------------------------
def build_and_assert_quadruple_cfgs(
    obs_s3: Any, par: Dict[str, Any], s2a_mode: str, is_contender: bool
) -> Tuple[Any, Any, Any, Any]:
    s3b_win = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_core = par["g04_s1"].G04S1Config(
        use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True,
        use_r2b_ii_anov=False, use_r3_swell=False,
        use_r4_async=False, use_r4_sub_only=False,
        max_poly=8, f1_variant="D15",
    )
    s2_cfg = par["g04_s2"].G04S2Config(family="f3kron", s2a_mode=s2a_mode, use_c1=False, max_poly=8)
    s3_cfg = obs_s3.G04S3Config(
        extra_mode="none", causal_dict=False,
        forward_async_nov=bool(is_contender),
        use_b2_s7b_admit=bool(is_contender),
        use_b2_am_cd=False,
        use_d1_res_fullmix=False, use_d2_s8_flank_rescue=False,
        max_poly=8,
    )
    assert_quadruple_caller_guard(s3b_win, g4_core, s2_cfg, s3_cfg, obs_s3, par["g04_s2"], expect_contender=is_contender)
    return s3b_win, g4_core, s2_cfg, s3_cfg


def assert_quadruple_caller_guard(
    s3b_cfg: Any, g4_cfg: Any, s2_cfg: Any, s3_cfg: Any,
    obs_s3: Any, g04_s2_mod: Any, expect_contender: Optional[bool] = None,
) -> None:
    if any(x is None for x in (s3b_cfg, g4_cfg, s2_cfg, s3_cfg)):
        raise ValueError("Quadruple caller guard: None config is forbidden!")
    obs_s3.validate_triple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, g04_s2_mod)
    if not isinstance(s3_cfg, obs_s3.G04S3Config):
        raise ValueError(f"Quadruple caller guard: s3_cfg must be G04S3Config, got {type(s3_cfg).__name__}")
    if bool(s3b_cfg.use_s3b2_lockout) or str(s3b_cfg.f1_variant) != "D15" or int(s3b_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: s3b_cfg must be explicit WINNER_S3B_CFG (lockout=False, D15, max_poly=8)")
    if not (g4_cfg.use_r1_plate and g4_cfg.use_r1_v2 and g4_cfg.use_r2a_restrike):
        raise ValueError("Quadruple caller guard: g4_cfg must enable core_12 (r1_plate, r1_v2, r2a_restrike)")
    if any((g4_cfg.use_r2b_ii_anov, g4_cfg.use_r3_swell, g4_cfg.use_r4_async, g4_cfg.use_r4_sub_only)):
        raise ValueError("Quadruple caller guard: g4_cfg has unexpected extra S1 flag enabled")
    if str(g4_cfg.f1_variant) != "D15" or int(g4_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: g4_cfg must be D15, max_poly=8")
    if str(s2_cfg.family) != "f3kron" or bool(s2_cfg.use_c1) or int(s2_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: s2_cfg must be f3kron, use_c1=False, max_poly=8")
    if str(s3_cfg.extra_mode) != "none" or bool(s3_cfg.causal_dict) or bool(s3_cfg.use_b2_am_cd):
        raise ValueError("Quadruple caller guard: F-008 forbids extra_mode/causal_dict/use_b2_am_cd")
    if bool(s3_cfg.use_d1_res_fullmix) or bool(s3_cfg.use_d2_s8_flank_rescue) or int(s3_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: F-008 forbids d1/d2 and requires max_poly=8")
    if expect_contender is True:
        if not (s3_cfg.forward_async_nov and s3_cfg.use_b2_s7b_admit and str(s2_cfg.s2a_mode) == "skirt"):
            raise ValueError("Quadruple caller guard: contender must be s3b_b2_b1__c12 (skirt + b2 + b1)")
    elif expect_contender is False:
        if s3_cfg.forward_async_nov or s3_cfg.use_b2_s7b_admit or str(s2_cfg.s2a_mode) != "none":
            raise ValueError("Quadruple caller guard: s3_0_ref must be none + all S3 flags False")


# ---------------------------------------------------------------------------
# Leak-scan-before-write (`D-F008-4`)
# ---------------------------------------------------------------------------
def _zero_leak_scan(
    texts: Dict[str, str],
    dynamic_secrets: Sequence[str],
    private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str],
    seed_secrets: Sequence[str] = (),
    engine_secrets: Sequence[str] = (),
) -> List[Dict[str, str]]:
    hits: List[Dict[str, str]] = []
    dyn_low = sorted({str(s).strip().lower() for s in dynamic_secrets if s and len(str(s).strip()) >= 6})
    pnm_low = sorted({str(s).strip().lower() for s in patch_name_secrets if s and len(str(s).strip()) >= 8})
    pnm_pats = [(tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])")) for tok in pnm_low]
    eng_low = sorted({str(s).strip().lower() for s in engine_secrets if s and len(str(s).strip()) >= 3})
    eng_pats = [(tok, re.compile(r"(?<![a-z0-9])" + re.escape(tok) + r"(?![a-z0-9])")) for tok in eng_low]
    seed_low = sorted({str(s).strip().lower() for s in seed_secrets if s and len(str(s).strip()) >= 6})
    seed_pats = [(tok, re.compile(r"(?<![a-z0-9.])" + re.escape(tok) + r"(?![a-z0-9.])")) for tok in seed_low]
    priv_low = sorted({
        str(s).replace("\\", "/").strip().lower()
        for s in private_dir_tokens
        if s and len(str(s).strip()) >= 6 and str(s).strip().lower() not in SAFE_DIR_SKIP_TOKENS
    })
    for fname, txt in texts.items():
        tl = txt.lower()
        for tok in LEAK_STATIC_TOKENS:
            if tok in tl:
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8]
                hits.append({"file": fname, "kind": "static", "token_sha8": th})
        for tok in priv_low:
            if tok in tl:
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8]
                hits.append({"file": fname, "kind": "private_path", "token_sha8": th})
        for tok in dyn_low:
            if tok in tl:
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_secret", "sha10": th})
        for tok, pat in pnm_pats:
            if pat.search(tl):
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_patch_name", "sha10": th})
        for tok, pat in eng_pats:
            if pat.search(tl):
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_engine", "sha10": th})
        for tok, pat in seed_pats:
            if pat.search(tl):
                th = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:10]
                hits.append({"file": fname, "kind": "dynamic_seed", "sha10": th})
    return hits


def _safe_write_scanned(
    path: Path, text: str, dynamic_secrets: Sequence[str], private_dir_tokens: Sequence[str],
    patch_name_secrets: Sequence[str], seed_secrets: Sequence[str] = (),
    engine_secrets: Sequence[str] = (),
) -> List[Dict[str, str]]:
    """Scan UTF-8 payload in memory BEFORE touching disk; write ONLY on `0` hits."""
    hits = _zero_leak_scan(
        {path.name: text},
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=private_dir_tokens,
        patch_name_secrets=patch_name_secrets,
        seed_secrets=seed_secrets,
        engine_secrets=engine_secrets,
    )
    if not hits:
        path.write_text(text, encoding="utf-8")
    return hits


# ---------------------------------------------------------------------------
# Sticky spawned worker (Phase A blind inference + Phase B oracle/oracle_k)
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


def _eval_minrun_oracle_mats_4(
    wav: np.ndarray, sr: int, clusters: Sequence[float],
    bb1: Any, cb1: Any, bs3: Any, cg3: Any, cg4: Any,
    b1: Any, s3a: Any, g03_s1: Any, obs_s3: Any,
    f3_frame_cfg: Any, s2_skirt_cfg: Any, s1_par: Dict[str, Any], par: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`min_run >= 2` (`>= 40 ms` at `20 ms` hop) persistence-filtered oracle for all `4` solvers."""
    dur_total = len(wav) / float(sr)
    n_c = len(clusters)
    mr_b1 = np.zeros((n_c, 88), dtype=np.float32)
    mr_c1 = np.zeros((n_c, 88), dtype=np.float32)
    mr_f3 = np.zeros((n_c, 88), dtype=np.float32)
    mr_sk = np.zeros((n_c, 88), dtype=np.float32)
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < n_c) else dur_total
        t_lim = min(t_nxt - 0.005, dur_total - 0.01)
        ts = [tc + 0.020 * j for j in (1, 2, 3, 4) if tc + 0.020 * j <= t_lim + 1e-9]
        if len(ts) < 2:
            ts = [min(tc + 0.020, max(0.0, dur_total - 0.01)), min(tc + 0.040, max(0.0, dur_total - 0.01))]
            if ts[1] <= ts[0] + 1e-6:
                continue
        acts = ([], [], [], [])
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if (t_nxt - tc) < 0.65 else None
        for t_j in ts:
            cs = np.array([int(round(t_j * sr))], dtype=np.int64)
            exb = bb1.extract(wav, centers_samp=cs, win_bounds=wb)
            _, sb, _ = b1.infer_frame_s3a(
                exb["V_mr"][0], exb["P_raw_db"][0], exb["TBCR_db"][0], exb["f_peak_h1"], cb1,
                h1_is_peak=exb["h1_is_peak"], mod_band_db=exb["mod_band_db"],
            )
            exs = bs3.extract(wav, centers_samp=cs, win_bounds=wb)
            _, s1c, _ = s3a.infer_frame_g02s3a(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg3,
                h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                cfg=s3a.DEFAULT_CFG, n_frames=1, t_span=0.0,
            )
            _, sf3, _ = g03_s1.infer_frame_g03s1(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg3,
                cfg=f3_frame_cfg, h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                n_frames=1, t_span=0.0, parents=s1_par, return_meta=False,
            )
            _, ssk, _ = obs_s3.infer_frame_g04s3(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg4,
                s2_cfg=s2_skirt_cfg, f3_cfg=f3_frame_cfg,
                h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                n_frames=1, t_span=0.0, parents=par, return_meta=False,
                extra_cands=None, async_novelty=None,
            )
            acts[0].append(sb > 0.0)
            acts[1].append(s1c > 0.0)
            acts[2].append(sf3 > 0.0)
            acts[3].append(ssk > 0.0)
        for out_m, al in zip((mr_b1, mr_c1, mr_f3, mr_sk), acts):
            ok = np.zeros(88, dtype=bool)
            for j in range(len(al) - 1):
                ok |= (al[j] & al[j + 1])
            out_m[ci] = ok.astype(np.float32)
    return mr_b1, mr_c1, mr_f3, mr_sk


def _worker_loop(
    wid: int,
    s3_obs_path: str,
    dev_smoke: bool,
    cal_pack: Dict[str, Any],
    work_q: Any,
    cmd_q: Any,
    res_q: Any,
) -> None:
    try:
        forb = FORBIDDEN_WORKER_PHASE_A + (("blind_v4", "custodian_" + "private") if dev_smoke else ())
        install_audit_guard(forb, f"BLIND_V4_W{wid}", allow_public_receipts=False)
        assert __debug__, "Worker MUST NOT run with -O / PYTHONOPTIMIZE"

        t_init = time.perf_counter()
        obs_s3 = load_mod("g04_s3_obs_bw", Path(s3_obs_path))
        par = obs_s3.load_parents(verify_sha=True)
        b1, s1b, s2b, s3a, s3b = par["b1"], par["s1b"], par["s2b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2 = par["g03_s1"], par["g03_s2"], par["g04_s2"]
        s1_par = {"b1": b1, "s3a": s3a}

        # Explicit quadruple caller guard inside EVERY worker
        f3_frame_cfg = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
        assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_d_tilt) and (not f3_frame_cfg.use_c1)
        cfg_b2 = g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
        cfg_na = g03_s2.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
        cfg_fr = g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
        s3b_win, g4_core, s2_ref_cfg, s3_ref_cfg = build_and_assert_quadruple_cfgs(obs_s3, par, "none", is_contender=False)
        _, _, s2_skirt_cfg, s3_cand_cfg = build_and_assert_quadruple_cfgs(obs_s3, par, "skirt", is_contender=True)

        bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
        bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
        bank48_s3 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441_s3 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48_b1, cal441_b1 = cal_pack["cal48_b1"], cal_pack["cal441_b1"]
        cal48_g3, cal441_g3 = cal_pack["cal48_g3"], cal_pack["cal441_g3"]
        cal48_g4, cal441_g4 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        N_B = int(b1.N_B)
        centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)
        init_s = round(time.perf_counter() - t_init, 2)

        res_q.put(("READY", wid, init_s))

        # Phase A: dynamic LPT work queue (strictly live, proxy_cache=None unconditionally!)
        store: Dict[str, Dict[str, Any]] = {}
        my_items: List[Dict[str, Any]] = []
        t_pa_w = time.perf_counter()
        while True:
            it = work_q.get()
            if it is None:
                break
            my_items.append(it)
            key = str(it["key"])
            sr = int(it["sr"])
            wav = _load_wav(Path(it["audio_abs"]), sr=sr, scale=float(it["scale"]))
            bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
            bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)

            fe = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)

            # Arm 1: B1
            t0 = time.perf_counter()
            ev_b1_r, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
            ev_b1 = _strip_events(ev_b1_r)
            w_b1 = round(time.perf_counter() - t0, 2)

            # Arm 2: B2 (C1_v2 + S3b WINNER + D15)
            t0 = time.perf_counter()
            ev_b2_s3b, _, _ = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_b2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            cl_b2, inv_b2 = g03_s2.cluster_events_s2b(wav, ev_b2_s3b, bs3, cg3, par, fe=fe, variants=("D15",))
            ev_b2_d15 = _strip_events(cl_b2["D15"])
            ev_b2_s3b_s = _strip_events(ev_b2_s3b)
            w_b2 = round(time.perf_counter() - t0, 2)

            # Arm 2 [DIAG]: B2 no_async
            t0 = time.perf_counter()
            ev_na_s3b, _, dg_na = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_na, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            cl_na, inv_na = g03_s2.cluster_events_s2b(wav, ev_na_s3b, bs3, cg3, par, fe=fe, variants=("D15",))
            ev_na_d15 = _strip_events(cl_na["D15"])
            w_na = round(time.perf_counter() - t0, 2)

            # Arm 3: G03-S2 (F3_FRAME + S3b WINNER + D15)
            t0 = time.perf_counter()
            ev_g3_s3b, _, dg_g3 = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_fr, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
            cl_g3, inv_g3 = g03_s2.cluster_events_s2b(wav, ev_g3_s3b, bs3, cg3, par, fe=fe, variants=("D15",))
            ev_g3_d15 = _strip_events(cl_g3["D15"])
            ev_g3_s3b_s = _strip_events(ev_g3_s3b)
            w_g3 = round(time.perf_counter() - t0, 2)

            # Arm 4 [DIAG]: s3_0_ref__c12 (G04-S1 core + F3-Kron none + S3 off + D15)
            t0 = time.perf_counter()
            ev_a4_s3b, _, dg_a4 = obs_s3.run_g04s3_track(
                wav, bs3, cg4, s2_cfg=s2_ref_cfg, s3b_cfg=s3b_win, g4_cfg=g4_core, s3_cfg=s3_ref_cfg,
                parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                proxy_cache=None, nmf_model_in=None,
            )
            assert int(dg_a4["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on arm4 {key}!"
            cl_a4, inv_a4 = g04_s2.cluster_events_s2b(wav, ev_a4_s3b, bs3, cg4, par, fe=fe, variants=("D15",))
            ev_a4_d15 = _strip_events(cl_a4["D15"])
            ev_a4_s3b_s = _strip_events(ev_a4_s3b)
            w_a4 = round(time.perf_counter() - t0, 2)

            # Arm 5 [SOLE CONTENDER]: s3b_b2_b1__c12 (G04-S1 core + F3-Kron skirt + B2 + B1 + D15)
            t0 = time.perf_counter()
            ev_a5_s3b, _, dg_a5 = obs_s3.run_g04s3_track(
                wav, bs3, cg4, s2_cfg=s2_skirt_cfg, s3b_cfg=s3b_win, g4_cfg=g4_core, s3_cfg=s3_cand_cfg,
                parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                proxy_cache=None, nmf_model_in=None,
            )
            assert int(dg_a5["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on arm5 {key}!"
            feats_a5 = s2b.extract_event_features(
                wav=wav, sr=sr, events=ev_a5_s3b, bank=bs3, cal=cg4,
                centers_hz=centers_hz, fe=fe,
                extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                hop_s=0.020, also_admission=True,
            ) if ev_a5_s3b else None
            if feats_a5 is not None:
                ev_a5_d15_r, _ = s3b.run_s2b_variant(ev_a5_s3b, feats_a5, "D15", s2b, forced_k=None)
                ev_a5_ild_r, _ = s3b.run_s2b_variant(ev_a5_s3b, feats_a5, "ild_blend", s2b, forced_k=None)
                ev_a5_d15 = _strip_events(ev_a5_d15_r)
                ev_a5_ild = _strip_events(ev_a5_ild_r)
            else:
                ev_a5_d15, ev_a5_ild = [], []
            ev_a5_s3b_s = _strip_events(ev_a5_s3b)
            inv_a5 = max(_event_inv_delta(ev_a5_s3b_s, ev_a5_d15), _event_inv_delta(ev_a5_s3b_s, ev_a5_ild))
            w_a5 = round(time.perf_counter() - t0, 2)

            max_inv = max(float(inv_b2), float(inv_na), float(inv_g3), float(inv_a4), float(inv_a5))
            assert max_inv == 0.0, f"F1 invariance violation on {key}: {max_inv}"

            store[key] = {
                "wav": wav, "sr": sr, "bb1": bb1, "cb1": cb1,
                "bs3": bs3, "cg3": cg3, "cg4": cg4,
                "ev_a5_s3b": ev_a5_s3b_s, "feats_a5": feats_a5,
            }
            del fe, fe10

            res_q.put(("PHASE_A_ITEM", wid, key, {
                "arm1_b1": ev_b1,
                "arm2_s3b": ev_b2_s3b_s,
                "arm2_b2_c1v2_d15": ev_b2_d15,
                "arm2_b2_no_async_d15": ev_na_d15,
                "arm3_s3b": ev_g3_s3b_s,
                "arm3_g3s2_f3_frame_d15": ev_g3_d15,
                "arm4_s3b": ev_a4_s3b_s,
                "arm4_s3_0_ref_d15": ev_a4_d15,
                "arm5_s3b": ev_a5_s3b_s,
                "arm5_g04_s3b_b2_b1_d15": ev_a5_d15,
                "arm5_ild_blend": ev_a5_ild,
                "f1_inv_delta": max_inv,
                "wall_s": {"b1": w_b1, "b2": w_b2, "no_async": w_na, "g3": w_g3, "a4": w_a4, "a5": w_a5},
                "proxy_a5": {k: int(v) for k, v in dg_a5["proxy"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                "proxy_a4": {k: int(v) for k, v in dg_a4["proxy"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                "proxy_g3": {k: int(v) for k, v in dg_g3["proxy"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                "proxy_na": {k: int(v) for k, v in dg_na["proxy"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                "tracker_a5": {k: int(v) for k, v in dg_a5["tracker"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                "causality_a5": str(dg_a5["causality"]),
            }))
            if it["suite"] == "TB":
                print(
                    f"  [Phase A W{wid:02d}] {key} wall b1={w_b1}s b2={w_b2}s na={w_na}s g3={w_g3}s a4={w_a4}s a5={w_a5}s",
                    flush=True,
                )

        res_q.put(("PHASE_A_DONE", wid, round(time.perf_counter() - t_pa_w, 2), [it["key"] for it in my_items]))

        # Wait for Phase B command or STOP
        while True:
            msg = cmd_q.get()
            if msg[0] == "STOP":
                break
            elif msg[0] == "PHASE_B_ORACLE":
                batch: Dict[str, Dict[str, Any]] = msg[1]
                t_pb_w = time.perf_counter()
                for it in my_items:
                    key = str(it["key"])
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
                        _, ssk, _ = obs_s3.infer_frame_g04s3(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg4,
                            s2_cfg=s2_skirt_cfg, f3_cfg=f3_frame_cfg,
                            h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            n_frames=fs["n_frames"], t_span=fs["t_span"], parents=par, return_meta=False,
                            extra_cands=None, async_novelty=None,
                        )
                        sc_sk[ci] = ssk

                    mr_b1 = mr_c1 = mr_f3 = mr_sk = None
                    if want_mr and len(clusters) > 0:
                        mr_b1, mr_c1, mr_f3, mr_sk = _eval_minrun_oracle_mats_4(
                            wav, sr, clusters, bb1, cb1, bs3, cg3, cg4,
                            b1, s3a, g03_s1, obs_s3, f3_frame_cfg, s2_skirt_cfg, s1_par, par,
                        )

                    ok_rec: Optional[Dict[str, int]] = None
                    if run_ok and k_gt >= 2 and st["feats_a5"] is not None and len(st["ev_a5_s3b"]) >= k_gt:
                        _, dgo = s3b.run_s2b_variant(st["ev_a5_s3b"], st["feats_a5"], "D15", s2b, forced_k=k_gt)
                        ok_rec = {"k_hat": int(dgo.get("k_hat", 0)), "m_nodes": int(dgo.get("m_nodes", k_gt)), "k_gt": k_gt}

                    res_q.put(("PHASE_B_ITEM", wid, key, {
                        "sc_b1": sc_b1, "sc_c1": sc_c1, "sc_f3": sc_f3, "sc_sk": sc_sk,
                        "mr_b1": mr_b1, "mr_c1": mr_c1, "mr_f3": mr_f3, "mr_sk": mr_sk,
                        "oracle_k_arm5": ok_rec,
                    }))
                    if it["suite"] == "TB":
                        print(f"  [Phase B W{wid:02d}] {key} clusters={len(clusters)} minrun={want_mr} ok={ok_rec}", flush=True)
                res_q.put(("PHASE_B_DONE", wid, round(time.perf_counter() - t_pb_w, 2)))
    except Exception:
        res_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _poll_queue(procs: Sequence[Any], res_q: Any, deadline: float, phase: str) -> Any:
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            raise TimeoutError(f"[{phase}] Timed out waiting for workers!")
        try:
            msg = res_q.get(timeout=min(10.0, rem))
        except queue.Empty:
            for p in procs:
                if (not p.is_alive()) and p.exitcode not in (None, 0):
                    for q2 in procs:
                        if q2.is_alive():
                            q2.terminate()
                    raise RuntimeError(f"[{phase}] Worker pid={p.pid} crashed with exitcode={p.exitcode}")
            continue
        if isinstance(msg, tuple) and msg and msg[0] == "ERR":
            for q2 in procs:
                if q2.is_alive():
                    q2.terminate()
            raise RuntimeError(f"[{phase}] Worker {msg[1]} raised:\n{msg[2]}")
        return msg


# ---------------------------------------------------------------------------
# Slice aggregation & F-008 decision logic (`G04_CONTRACT §5` + `D-F008-3`)
# ---------------------------------------------------------------------------
def _agg_tb_slice_f008(rows: Sequence[Dict[str, Any]], ora_map: Dict[str, Dict[str, Any]], ev_g04: Any) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out = dict(ev_g04._agg_tb_slice_g04(rows, ora_map))
    m50s = [float(r["m50_snd"]) for r in rows]
    loo = [float(np.mean(m50s[:i] + m50s[i + 1:])) for i in range(len(m50s))] if len(m50s) >= 2 else m50s
    out["m50_snd_mean_of_4dp"] = round(float(np.mean(m50s)), 6)
    out["m50_snd_loo_med"] = round(float(np.median(loo)), 4) if loo else None
    out["m100_minus_m50_snd"] = round(float(out["m100_snd"]) - float(out["m50_snd"]), 4)
    out["oct_gap_50_sec_vs_snd"] = round(float(out["m50_oct_sec"]) - float(out["m50_snd"]), 4)
    out["oct_gap_50_sec_vs_raw"] = round(float(out["m50_oct_sec"]) - float(out["m50_raw"]), 4)
    sw_all = int(sum(int(r["id_switches_snd"]) for r in rows))
    tp_all = int(sum(int(r["m50_snd_tp"]) for r in rows))
    out["idsw_per_tp_snd_all"] = round(sw_all / max(1, tp_all), 4)
    k2 = [r for r in rows if int(r["k_hat"]) >= 2]
    out["n_kge2"] = len(k2)
    if k2:
        sw2 = int(sum(int(r["id_switches_snd"]) for r in k2))
        tp2 = int(sum(int(r["m50_snd_tp"]) for r in k2))
        out["idsw_per_tp_snd_kge2"] = round(sw2 / max(1, tp2), 4)
        out["ari_snd_kge2"] = round(float(np.mean([float(r["ari_snd"]) for r in k2])), 4)
    else:
        out["idsw_per_tp_snd_kge2"] = None
        out["ari_snd_kge2"] = None
    return out


def _build_tb_slices_f008(rows: Sequence[Dict[str, Any]], ora_map: Dict[str, Dict[str, Any]], ev_g04: Any) -> Dict[str, Any]:
    sl: Dict[str, Any] = {
        "all_12": _agg_tb_slice_f008(rows, ora_map, ev_g04),
        "native_s0": _agg_tb_slice_f008([r for r in rows if r["is_native_s0"]], ora_map, ev_g04),
        "varispeed_s_ne0": _agg_tb_slice_f008([r for r in rows if not r["is_native_s0"]], ora_map, ev_g04),
        "vs_neg": _agg_tb_slice_f008([r for r in rows if int(r["shift_semis"]) < 0], ora_map, ev_g04),
        "vs_pos": _agg_tb_slice_f008([r for r in rows if int(r["shift_semis"]) > 0], ora_map, ev_g04),
        "faithful_mixes": _agg_tb_slice_f008([r for r in rows if r["is_faithful_mix"]], ora_map, ev_g04),
        "tight_pan": _agg_tb_slice_f008([r for r in rows if r["is_tight_pan"]], ora_map, ev_g04),
        "tight_pan_nat": _agg_tb_slice_f008([r for r in rows if r["is_tight_pan"] and r["is_native_s0"]], ora_map, ev_g04),
        "tight_pan_vs": _agg_tb_slice_f008([r for r in rows if r["is_tight_pan"] and not r["is_native_s0"]], ora_map, ev_g04),
        "short_med_rel_T": _agg_tb_slice_f008([r for r in rows if r.get("is_short_med_release") is True], ora_map, ev_g04),
        "short_med_rel_F": _agg_tb_slice_f008([r for r in rows if r.get("is_short_med_release") is False], ora_map, ev_g04),
        "crisp_rel80_T": _agg_tb_slice_f008([r for r in rows if r.get("is_crisp_release") is True], ora_map, ev_g04),
        "crisp_rel80_F": _agg_tb_slice_f008([r for r in rows if r.get("is_crisp_release") is False], ora_map, ev_g04),
        "crisp_atk_T": _agg_tb_slice_f008([r for r in rows if r.get("is_crisp_attack") is True], ora_map, ev_g04),
        "crisp_atk_F": _agg_tb_slice_f008([r for r in rows if r.get("is_crisp_attack") is False], ora_map, ev_g04),
        "nat_x_short_T": _agg_tb_slice_f008([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is True], ora_map, ev_g04),
        "nat_x_short_F": _agg_tb_slice_f008([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is False], ora_map, ev_g04),
        "vs_x_short_T": _agg_tb_slice_f008([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is True], ora_map, ev_g04),
        "vs_x_short_F": _agg_tb_slice_f008([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is False], ora_map, ev_g04),
        "2trk": _agg_tb_slice_f008([r for r in rows if int(r["n_tracks"]) == 2], ora_map, ev_g04),
        "3trk": _agg_tb_slice_f008([r for r in rows if int(r["n_tracks"]) == 3], ora_map, ev_g04),
        "4trk": _agg_tb_slice_f008([r for r in rows if int(r["n_tracks"]) == 4], ora_map, ev_g04),
    }
    for arch in range(1, 7):
        sl[f"arch_{arch}"] = _agg_tb_slice_f008([r for r in rows if int(r["archetype"]) == arch], ora_map, ev_g04)
    return sl


def mixed_reverb_s5_pass(cand_dedup_fp: int, b2_dedup_fp: int) -> Tuple[bool, int]:
    """`G04_CONTRACT.md:L119`: `0` when `B2==0`, else `0` or `<= floor(0.25 * B2)`."""
    cap = 0 if int(b2_dedup_fp) <= 0 else int(math.floor(0.25 * int(b2_dedup_fp)))
    return bool(int(cand_dedup_fp) <= cap), cap


def r0_06_trem_s5_pass(cand_trem_ev: int, b2_trem_ev: int) -> Tuple[bool, int]:
    """`D-F008-3` explicit `R0_06 trem_ev` cap: `<= max(3, B2_trem_ev + 1)`."""
    cap = max(3, int(b2_trem_ev) + 1)
    return bool(int(cand_trem_ev) <= cap), cap


def evaluate_f008_gates(
    a1: Dict[str, Any],
    a2: Dict[str, Any],
    a3: Dict[str, Any],
    a5: Dict[str, Any],
    ora_scale_inv: Dict[str, Any],
    f1_max_inv_delta: float,
    ok_collapses: int,
    ok_checked: int,
    s1_prelim: bool,
    dev_smoke: bool = False,
) -> Tuple[Dict[str, bool], Dict[str, Any], Dict[str, bool], Dict[str, bool], str, Dict[str, Any]]:
    """Compute `S1..S5`, `s5_detail`, `G1..G6`, `C_floor`, `4`-branch verdict, and `density_bounds`."""
    s1_all, s2_all, s3_all, s5_all = (
        a1["tier_b_slices"]["all_12"], a2["tier_b_slices"]["all_12"],
        a3["tier_b_slices"]["all_12"], a5["tier_b_slices"]["all_12"],
    )
    s1_f, s2_f, s5_f = (
        a1["tier_b_slices"]["faithful_mixes"], a2["tier_b_slices"]["faithful_mixes"],
        a5["tier_b_slices"]["faithful_mixes"],
    )
    ta2 = {r["excerpt_id"]: r for r in a2["tier_a_rows"]}
    ta5 = {r["excerpt_id"]: r for r in a5["tier_a_rows"]}

    # S2: R0 scale invariance (Phase A arm5 + Phase B F3_SKIRT & F3_FRAME)
    r0_5 = a5["r0_scale_inv"]
    ora_sk = ora_scale_inv.get("F3_SKIRT", {})
    ora_fr = ora_scale_inv.get("F3_FRAME", {})
    s2_ok = bool(
        r0_5.get("events_identical") and r0_5.get("tracks_exact")
        and float(r0_5.get("track_partition_ari", 0.0)) >= 1.0 - 1e-12
        and float(r0_5.get("max_dt_on", 1.0)) < 1e-12 and float(r0_5.get("max_dt_off", 1.0)) < 1e-12
        and float(ora_sk.get("max_abs_diff", 1.0)) < 1e-12 and bool(ora_sk.get("same_sign"))
        and float(ora_fr.get("max_abs_diff", 1.0)) < 1e-12 and bool(ora_fr.get("same_sign"))
    )

    # S3: event invariance, overlaps, durations
    s3_ok = bool(
        float(f1_max_inv_delta) == 0.0
        and int(a5["same_pitch_overlaps"]) == 0
        and int(a5["nonpos_dur_events"]) == 0
        and int(a5["short_lt_40ms_non_eof"]) == 0
        and int(a5["short_lt_40ms_events"]) <= max(2, int(a2["short_lt_40ms_events"]) + 1)
    )

    # S4: zero oracle-K collapse
    s4_ok = bool(int(ok_collapses) == 0 and int(ok_checked) > 0)

    # S5: decoupled rest + controls + density
    rd2, rd5 = a2["tier_a_rest_decoupled"], a5["tier_a_rest_decoupled"]
    ded_ok = bool(
        int(rd5["dedicated_trap_fp"]) == 0
        and int(rd5["dedicated_trap_tot"]) == int(rd2["dedicated_trap_tot"])
        and int(rd5["dedicated_trap_tot"]) > 0
    )
    mix_ok_fp, mix_cap = mixed_reverb_s5_pass(int(rd5["mixed_reverb_dedup_fp"]), int(rd2["mixed_reverb_dedup_fp"]))
    mix_tot_ok = bool(int(rd5["mixed_reverb_dedup_tot"]) == int(rd2["mixed_reverb_dedup_tot"]) and (int(rd5["mixed_reverb_dedup_tot"]) > 0 or dev_smoke))
    mix_ok = bool(mix_ok_fp and mix_tot_ok)

    # Per-item rest regressions
    rest_regs: List[Dict[str, Any]] = []
    for eid in sorted(rd5["per_item"].keys()):
        cfp = int(rd5["per_item"][eid]["fp"])
        bfp = int(rd2["per_item"].get(eid, {}).get("fp", 0))
        if cfp > bfp:
            rest_regs.append({"excerpt_id": eid, "rest_class": rd5["per_item"][eid]["rest_class"], "cand_fp": cfp, "b2_fp": bfp})

    def _get_ctrl_extra(tmap: Dict[str, Any], cid: str, key: str, default: int) -> int:
        if cid not in tmap:
            return default if dev_smoke else -999
        return int(tmap[cid].get("extra", {}).get(key, default if dev_smoke else -999))

    m6_07 = _get_ctrl_extra(ta5, "M6_07_ctrl_bright_single_no_oct", "oct_halluc_ev", 0)
    m6_08 = _get_ctrl_extra(ta5, "M6_08_ctrl_solo_then_chord_no_oct", "oct_halluc_ev", 0)
    m7_08 = _get_ctrl_extra(ta5, "M7_08_ctrl_single_pluck_no_oct_async", "oct_halluc_ev", 0)
    oct_ok = bool(m6_07 == 0 and m6_08 == 0 and m7_08 == 0)

    m7_06_sp = _get_ctrl_extra(ta5, "M7_06_ctrl_staccato_restrike_no_merge", "same_pitch_ev", 6)
    m7_06_tp = _get_ctrl_extra(ta5, "M7_06_ctrl_staccato_restrike_no_merge", "m50_tp", 6)
    m7_06_ok = bool(m7_06_sp >= 5 and m7_06_tp >= 5)

    m7_10_5 = _get_ctrl_extra(ta5, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m7_10_2 = _get_ctrl_extra(ta2, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m7_10_ok = bool(m7_10_5 >= 0 and m7_10_2 >= 0 and m7_10_5 <= m7_10_2)

    r06_c5 = _get_ctrl_extra(ta5, "R0_06_trap_clack_and_tremolo", "clack_ev", 0)
    r06_c2 = _get_ctrl_extra(ta2, "R0_06_trap_clack_and_tremolo", "clack_ev", 0)
    r06_clack_cap = max(1, r06_c2 + 1)
    r06_clack_ok = bool(r06_c5 >= 0 and r06_c2 >= 0 and r06_c5 <= r06_clack_cap)

    r06_t5 = _get_ctrl_extra(ta5, "R0_06_trap_clack_and_tremolo", "trem_ev", 2)
    r06_t2 = _get_ctrl_extra(ta2, "R0_06_trap_clack_and_tremolo", "trem_ev", 2)
    r06_trem_ok, r06_trem_cap = r0_06_trem_s5_pass(r06_t5, r06_t2)
    r06_trem_ok = bool(r06_t5 >= 0 and r06_t2 >= 0 and r06_trem_ok)

    m305_5 = int(ta5["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in ta5 else (1 if dev_smoke else 999)
    m305_2 = int(ta2["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in ta2 else (1 if dev_smoke else 0)
    m305_ok = bool(m305_5 <= max(1, m305_2))

    dens_min_lo = round(min(0.40, float(s2_all["dens_min"]) - 0.05), 3) if s2_all.get("n", 0) else 0.40
    dens_max_hi = round(max(1.85, float(s2_all["dens_max"]) + 0.15), 3) if s2_all.get("n", 0) else 1.85
    dm_mac = float(s5_all.get("density_macro", 0.0))
    dm_mic = float(s5_all.get("density_micro", 0.0))
    d_min = float(s5_all.get("dens_min", 0.0))
    d_max = float(s5_all.get("dens_max", 0.0))
    dens_ok = bool(
        _ge_d(dm_mac, 0.45) and _le_d(dm_mac, 1.40)
        and _ge_d(dm_mic, 0.40) and _le_d(dm_mic, 1.40)
        and _ge_d(d_min, dens_min_lo) and _le_d(d_max, dens_max_hi)
    )

    s5_ok = bool(ded_ok and mix_ok and oct_ok and m7_06_ok and m7_10_ok and r06_clack_ok and r06_trem_ok and m305_ok and dens_ok)
    s5_detail: Dict[str, Any] = {
        "dedicated_trap_ok": ded_ok,
        "mixed_reverb_ok": mix_ok,
        "mixed_reverb_cap": mix_cap,
        "mixed_reverb_cand_dedup_fp": int(rd5["mixed_reverb_dedup_fp"]),
        "mixed_reverb_b2_dedup_fp": int(rd2["mixed_reverb_dedup_fp"]),
        "incumbent_defect": bool(int(rd2["dedicated_trap_fp"]) > 0 or int(rd2["mixed_reverb_dedup_fp"]) > 0),
        "absolute_zero_mixed_reverb_readiness": bool(int(rd5["mixed_reverb_dedup_fp"]) == 0),
        "rest_per_item_regressions": rest_regs,
        "oct_controls_ok": oct_ok,
        "m6_07_oct": m6_07, "m6_08_oct": m6_08, "m7_08_oct": m7_08,
        "m7_06_ok": m7_06_ok, "m7_06_same_pitch_ev": m7_06_sp, "m7_06_m50_tp": m7_06_tp,
        "m7_10_ok": m7_10_ok, "m7_10_cand_fp": m7_10_5, "m7_10_b2_fp": m7_10_2, "m7_10_abs_zero": bool(m7_10_5 == 0),
        "r0_06_clack_ok": r06_clack_ok, "r0_06_clack_cand": r06_c5, "r0_06_clack_b2": r06_c2, "r0_06_clack_cap": r06_clack_cap,
        "r0_06_trem_ok": r06_trem_ok, "r0_06_trem_cand": r06_t5, "r0_06_trem_b2": r06_t2, "r0_06_trem_cap": r06_trem_cap,
        "r0_06_trem_le_b2": bool(r06_t5 <= r06_t2),
        "m3_05_ok": m305_ok, "m3_05_cand_k_hat": m305_5, "m3_05_b2_k_hat": m305_2,
        "density_ok": dens_ok,
    }
    safety_checks: Dict[str, bool] = {
        "S1_custody_and_integrity": bool(s1_prelim),
        "S2_scale_inv_r0_and_oracle": s2_ok,
        "S3_inv_overlap_dur": s3_ok,
        "S4_zero_oracle_k_collapse": s4_ok,
        "S5_rest_oct_traps_density": s5_ok,
    }

    # G1..G6 decoupled generalization (cand vs B2 + all_12 G03-S2 non-regression; TA8 excludes M4_DIAG)
    m5_5 = float(a5["tier_a_by_tier"].get("M5", {}).get("m50", 1.0 if dev_smoke else 0.0))
    m6_5 = float(a5["tier_a_by_tier"].get("M6", {}).get("m50", 0.0))
    m6_2 = float(a2["tier_a_by_tier"].get("M6", {}).get("m50", 0.0))
    m7_5 = float(a5["tier_a_by_tier"].get("M7", {}).get("m50", 0.0))
    m7_2 = float(a2["tier_a_by_tier"].get("M7", {}).get("m50", 0.0))

    has_f = bool(s5_f.get("n", 0) > 0 and s2_f.get("n", 0) > 0)
    g2_ok = bool(_ge_d(s5_f["m50_snd"], s2_f["m50_snd"], 0.0150)) if has_f else bool(dev_smoke)
    gen_checks: Dict[str, bool] = {
        "G1_all12_m50_snd": bool(_ge_d(s5_all["m50_snd"], s2_all["m50_snd"], 0.0100) and _ge_d(s5_all["m50_snd"], s3_all["m50_snd"], 0.0000)),
        "G2_faithful5_m50_snd": g2_ok,
        "G3_off50_snd": bool(_ge_d(s5_all["off50_snd"], s2_all["off50_snd"], -0.0050) and _ge_d(s5_all["off50_snd"], s3_all["off50_snd"], -0.0100)),
        "G4_fr100_snd": bool(_ge_d(s5_all["fr100_snd"], s2_all["fr100_snd"], 0.0000) and _ge_d(s5_all["fr100_snd"], s3_all["fr100_snd"], -0.0050)),
        "G5_track_f1_snd": bool(_ge_d(s5_all["track_f1_snd"], s2_all["track_f1_snd"], 0.0000) and _ge_d(s5_all["track_f1_snd"], s3_all["track_f1_snd"], -0.0050)),
        "G6_ta8_m5_m6_m7": bool(
            _ge_d(a5["tier_a_macro_8"], a2["tier_a_macro_8"], -0.0100)
            and _ge_d(a5["tier_a_macro_8"], a3["tier_a_macro_8"], -0.0100)
            and _ge_d(m5_5, 0.8500)
            and _ge_d(m6_5, m6_2, -0.0150)
            and _ge_d(m7_5, m7_2, 0.0000)
        ),
    }

    # Separate continuity floor C_floor (cand >= B1; zero extra +0.020 penalty if B2 < B1!)
    cf_faith = bool(_ge_d(s5_f["m50_snd"], s1_f["m50_snd"], 0.0000)) if (has_f and s1_f.get("n", 0) > 0) else bool(dev_smoke)
    cont_floor: Dict[str, bool] = {
        "C1_m50_ge_b1": _ge_d(s5_all["m50_snd"], s1_all["m50_snd"], 0.0000),
        "C2_faithful_ge_b1": cf_faith,
        "C3_off50_ge_b1": _ge_d(s5_all["off50_snd"], s1_all["off50_snd"], 0.0000),
        "C4_fr100_ge_b1": _ge_d(s5_all["fr100_snd"], s1_all["fr100_snd"], 0.0000),
        "C5_track_f1_ge_b1": _ge_d(s5_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0000),
        "C6_ta8_ge_b1": _ge_d(a5["tier_a_macro_8"], a1["tier_a_macro_8"], 0.0000),
    }

    verdict = compute_f008_verdict(safety_checks, gen_checks, cont_floor, s1_all, s2_all, s5_all)
    dens_bounds = {"macro": [0.45, 1.40], "micro": [0.40, 1.40], "dens_min_lo": dens_min_lo, "dens_max_hi": dens_max_hi}
    return safety_checks, s5_detail, gen_checks, cont_floor, verdict, dens_bounds


def compute_f008_verdict(
    sc: Dict[str, bool], gc: Dict[str, bool], cf: Dict[str, bool],
    s1_all: Dict[str, Any], s2_all: Dict[str, Any], s5_all: Dict[str, Any],
) -> str:
    if not all(sc.values()):
        return "FAIL (keep B2)"
    if all(gc.values()) and all(cf.values()):
        return "PASS (promote B3)"
    if (
        gc["G1_all12_m50_snd"] and gc["G2_faithful5_m50_snd"] and gc["G3_off50_snd"] and gc["G6_ta8_m5_m6_m7"]
        and _ge_d(s5_all["track_f1_snd"], s2_all["track_f1_snd"], -0.0050)
        and _ge_d(s5_all["fr100_snd"], s2_all["fr100_snd"], -0.0050)
        and bool(cf["C1_m50_ge_b1"])
        and bool(cf["C5_track_f1_ge_b1"])
    ):
        return "PARTIAL (promote B3)"
    if (
        _gt_d(s5_all["m50_snd"], s2_all["m50_snd"], 0.0000)
        and bool(cf["C1_m50_ge_b1"])
        and bool(cf["C5_track_f1_ge_b1"])
    ):
        return "PARTIAL (keep B2)"
    return "FAIL (keep B2)"


# ---------------------------------------------------------------------------
# In-process clean-room recount (`D-F008-5`)
# ---------------------------------------------------------------------------
def _clean_room_recount(
    pred_path: Path,
    ta_man_p: Path,
    tb_dir: Path,
    tb_slug_map: Dict[str, str],
    tb_pub: Dict[str, Dict[str, Any]],
    ta_pub: Dict[str, Dict[str, Any]],
    res_payload: Dict[str, Any],
    ev_g04: Any,
    ev_g02: Any,
    obs_g03_s2: Any,
) -> Dict[str, Any]:
    """Independently re-read predictions & GT from disk and verify headline `arm5` scalars."""
    preds_disk = json.loads(pred_path.read_text(encoding="utf-8"))["predictions"]
    ma = json.loads(ta_man_p.read_text(encoding="utf-8"))
    ta_by_eid = {str(r["excerpt_id"]): r for r in ma["records"]}

    mismatches: List[str] = []
    tb_m50_s: List[float] = []
    tb_m50_f: List[float] = []
    for key in sorted(tb_pub.keys()):
        slug = tb_slug_map[key]
        am = json.loads((tb_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        gt_snd = ev_g04._notes_variant_g04(am["notes"], "snd")
        ev = preds_disk[key][SOLE_HEADLINE_ARM]
        f1 = round(float(ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)["f1"]), 4)
        tb_m50_s.append(f1)
        if tb_pub[key]["is_faithful_mix"]:
            tb_m50_f.append(f1)

    rc_all_m50 = round(float(np.mean(tb_m50_s)), 4) if tb_m50_s else 0.0
    got_all_m50 = float(res_payload["arms"][SOLE_HEADLINE_ARM]["tier_b_slices"]["all_12"].get("m50_snd", 0.0))
    if rc_all_m50 != got_all_m50:
        mismatches.append(f"arm5 all_12 m50_snd: recount={rc_all_m50} != reported={got_all_m50}")

    if tb_m50_f:
        rc_f_m50 = round(float(np.mean(tb_m50_f)), 4)
        got_f_m50 = float(res_payload["arms"][SOLE_HEADLINE_ARM]["tier_b_slices"]["faithful_mixes"].get("m50_snd", 0.0))
        if rc_f_m50 != got_f_m50:
            mismatches.append(f"arm5 faithful m50_snd: recount={rc_f_m50} != reported={got_f_m50}")

    by_tier: Dict[str, List[float]] = collections.defaultdict(list)
    ta_rest_rows: List[Dict[str, Any]] = []
    for key in sorted(ta_pub.keys()):
        eid = ta_pub[key]["excerpt_id"]
        rec = ta_by_eid[eid]
        ev = preds_disk[key][SOLE_HEADLINE_ARM]
        f1 = round(float(ev_g02.match_mirex_events(rec["notes"], ev, 0.050, False)["f1"]), 4)
        by_tier[str(rec["tier"])].append(f1)
        g100 = obs_g03_s2.events_to_grid100(ev, float(rec["duration_s"]))
        rfp, rtot = ev_g04._count_rest(g100, rec.get("rest_windows_s", []))
        ta_rest_rows.append({
            "excerpt_id": eid, "rest_class": rec.get("rest_class"),
            "rest_twin_group": rec.get("rest_twin_group"),
            "rest_fp": rfp, "rest_tot": rtot,
        })
    g8 = [round(float(np.mean(by_tier[t])), 4) for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0") if t in by_tier]
    rc_ta8 = round(float(np.mean(g8)), 4) if g8 else 0.0
    got_ta8 = float(res_payload["arms"][SOLE_HEADLINE_ARM]["tier_a_macro_8"])
    if rc_ta8 != got_ta8:
        mismatches.append(f"arm5 TA8: recount={rc_ta8} != reported={got_ta8}")

    rc_rd = ev_g04._summarize_rest_decoupled(ta_rest_rows)
    got_rd = res_payload["arms"][SOLE_HEADLINE_ARM]["tier_a_rest_decoupled"]
    for rk in ("dedicated_trap_fp", "dedicated_trap_tot", "mixed_reverb_dedup_fp", "mixed_reverb_dedup_tot"):
        if int(rc_rd[rk]) != int(got_rd[rk]):
            mismatches.append(f"arm5 rest {rk}: recount={rc_rd[rk]} != reported={got_rd[rk]}")

    a1s = res_payload["arms"]["arm1_b1"]["tier_b_slices"]["all_12"]
    a2s = res_payload["arms"]["arm2_b2_c1v2_d15"]["tier_b_slices"]["all_12"]
    a5s = res_payload["arms"][SOLE_HEADLINE_ARM]["tier_b_slices"]["all_12"]
    rc_verd = compute_f008_verdict(res_payload["safety_checks"], res_payload["generalization_checks"], res_payload["continuity_floor"], a1s, a2s, a5s)
    if rc_verd != res_payload["headline_verdict"]:
        mismatches.append(f"verdict: recount={rc_verd} != reported={res_payload['headline_verdict']}")

    return {
        "recount_mismatches": len(mismatches),
        "mismatch_details": mismatches,
        "recount_arm5_all12_m50_snd": rc_all_m50,
        "recount_arm5_ta8": rc_ta8,
        "recount_verdict": rc_verd,
    }


def _check_seal_unopened(seal_p: Path, is_public: bool) -> Dict[str, Any]:
    """Fail-closed seal verification (`[C-B1]`): requires explicit opened/retired keys & numeric `private_seed`."""
    doc = json.loads(seal_p.read_text(encoding="utf-8"))
    if "blind_v4_queries_opened" not in doc or "permanently_retired" not in doc:
        raise AssertionError(f"Missing required seal keys (blind_v4_queries_opened/permanently_retired) in {seal_p.name}")
    opened = int(doc["blind_v4_queries_opened"])
    retired = bool(doc["permanently_retired"])
    seed_val: Optional[str] = None
    if not is_public:
        raw_seed = doc.get("private_seed") if doc.get("private_seed") is not None else doc.get("seed")
        if raw_seed is None or not str(raw_seed).strip().isdigit():
            raise AssertionError(f"Private seal {seal_p.name} missing numeric private_seed/seed!")
        seed_val = str(raw_seed).strip()
    return {"opened": opened, "retired": retired, "ok": bool(opened == 0 and not retired), "seed": seed_val}


def _build_parser() -> argparse.ArgumentParser:
    P = _paths()
    ap = argparse.ArgumentParser(description="ONE-SHOT hermetic G04 blind_v4 evaluator (F-008). Strictly live & uncached (no T1.1/T1.5).")
    ap.add_argument("--selftest", action="store_true", help="Run synthetic/public unit & contract checks (0 blind_v4 opens).")
    ap.add_argument("--tier-a-dir", type=Path, default=None, help="Path to Tier A G04 directory.")
    ap.add_argument("--tier-b-dir", type=Path, default=None, help="Path to Tier B G04 directory.")
    ap.add_argument("--private-seal-a", type=Path, default=None, help="Path to Tier A private G04 seal JSON (required in live mode).")
    ap.add_argument("--private-seal-b", type=Path, default=None, help="Path to Tier B private G04 seal JSON (required in live mode).")
    ap.add_argument("--out-dir", type=Path, default=P["study"] / "blind_eval_g04_v4")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--worker-timeout-s", type=float, default=7200.0)
    ap.add_argument("--expected-lock-sha", type=str, default="", help="Required in live mode: SHA-256 of F008_PRE_BLIND_LOCK.md.")
    ap.add_argument("--expected-eval-sha", type=str, default="", help="Optional: expected SHA-256 of eval_g04_blind_v4.py.")
    ap.add_argument("--dev-smoke", action="store_true", help="Public dev smoke mode (blocks blind_v4, opened=0, no retirement receipt).")
    ap.add_argument("--smoke-limit-a", type=int, default=0, help="Only with --dev-smoke.")
    ap.add_argument("--smoke-limit-b", type=int, default=0, help="Only with --dev-smoke.")
    return ap


def _validate_cli_and_args(args: argparse.Namespace) -> None:
    if (args.smoke_limit_a > 0 or args.smoke_limit_b > 0) and not args.dev_smoke:
        raise ValueError("--smoke-limit-* requires --dev-smoke!")
    if args.tier_a_dir is None or args.tier_b_dir is None:
        raise ValueError("--tier-a-dir and --tier-b-dir are required!")
    if not args.dev_smoke:
        if not str(args.expected_lock_sha).strip():
            raise ValueError("[F-008] --expected-lock-sha is MANDATORY in live mode!")
        if len(str(args.expected_lock_sha).strip()) != 64:
            raise ValueError("[F-008] --expected-lock-sha must be a full 64-hex SHA-256!")
        if args.private_seal_a is None or args.private_seal_b is None:
            raise ValueError("[F-008] --private-seal-a and --private-seal-b are MANDATORY in live mode (4/4 G04 seals)!")


# ---------------------------------------------------------------------------
# Self-test (`0` blind_v4 opens)
# ---------------------------------------------------------------------------
def _crash_worker_target() -> None:
    os._exit(17)


def run_selftest() -> int:
    install_audit_guard(FORBIDDEN_MAIN + ("blind_v4", "custodian_" + "private"), "F008_SELFTEST", allow_public_receipts=True)
    assert __debug__, "Selftest must NOT run with -O / PYTHONOPTIMIZE"
    t0 = time.perf_counter()
    self_p = Path(__file__).resolve()
    P = _paths()

    # 1. AST top-level expression check (except docstring & `if __name__ == "__main__":`)
    src = self_p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(self_p))
    bad_exprs = []
    for idx, node in enumerate(tree.body):
        if isinstance(node, ast.Expr):
            if idx == 0 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            bad_exprs.append(node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)):
            continue
        elif isinstance(node, ast.If):
            t_src = ast.get_source_segment(src, node.test) or ""
            if "__name__" in t_src and "__main__" in t_src:
                continue
            bad_exprs.append(node.lineno)
        else:
            bad_exprs.append(node.lineno)
    assert bad_exprs == [], f"AST top-level expressions found at lines {bad_exprs}"

    # 2. Zero T1.1/T1.5 flags & AST-verified unconditional proxy_cache=None
    ap = _build_parser()
    a_empty = ap.parse_args([])
    for opt in ap._option_string_actions:
        assert "reuse" not in opt and "proxy" not in opt and "cache" not in opt, f"Forbidden cache/reuse CLI flag: {opt}"
    assert not hasattr(a_empty, "proxy_cache") and not hasattr(a_empty, "reuse_s3a_dir") and not hasattr(a_empty, "reuse_s2a_dir")
    pc_kw = [kw for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords if kw.arg == "proxy_cache"]
    assert len(pc_kw) == 3, f"Expected 3 proxy_cache=None calls (arm4, arm5, selftest), got {len(pc_kw)}"
    assert all(isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in pc_kw), "Non-None proxy_cache call found!"

    # 3. CLI strictness in live mode
    for bad_argv in (
        [],
        ["--tier-a-dir", "x", "--tier-b-dir", "y"],
        ["--tier-a-dir", "x", "--tier-b-dir", "y", "--expected-lock-sha", "short"],
        ["--tier-a-dir", "x", "--tier-b-dir", "y", "--expected-lock-sha", "0" * 64],
        ["--tier-a-dir", "x", "--tier-b-dir", "y", "--smoke-limit-a", "2"],
    ):
        try:
            _validate_cli_and_args(ap.parse_args(bad_argv))
            raise AssertionError(f"Expected ValueError for {bad_argv}")
        except ValueError:
            pass
    _validate_cli_and_args(ap.parse_args(["--tier-a-dir", "x", "--tier-b-dir", "y", "--expected-lock-sha", "a" * 64, "--private-seal-a", "pa", "--private-seal-b", "pb"]))

    # 4. All 35 public EXPECTED_PUBLIC_SHAS match disk + cross-check G04 public seal embedded SHAs
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        got = sha256_file(P[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    sa_doc = json.loads(P["g04_seal_a"].read_text(encoding="utf-8"))
    sb_doc = json.loads(P["g04_seal_b"].read_text(encoding="utf-8"))
    assert sa_doc["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_a"]
    assert sb_doc["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_b"]
    assert sa_doc["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g04_priv_seal_a"]
    assert sb_doc["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g04_priv_seal_b"]
    assert sa_doc["blind_v4_queries_opened"] == 0 and sa_doc["permanently_retired"] is False
    assert sb_doc["blind_v4_queries_opened"] == 0 and sb_doc["permanently_retired"] is False
    print(f"[selftest] 1-4 AST/T1.1-T1.5/CLI/35-SHA+seal-crosscheck OK", flush=True)

    # 5. Audit guard checks (main vs worker hook)
    hm = _make_audit_hook(FORBIDDEN_MAIN, "T_MAIN", allow_public_receipts=True)
    hw = _make_audit_hook(FORBIDDEN_WORKER_PHASE_A, "T_WORK", allow_public_receipts=False)
    for bad_p in (
        "C:/x/general_separator_bank/foo.wav",
        "C:/x/benchmarks/G02/tier_a_blind_v2/manifest.json",
        "C:/x/benchmarks/G03/tier_b_blind_v3/manifest.json",
        "C:/x/studies/G03_F3_representation/blind_eval_g03_v3/g03_blind_v3_results.json",
        "C:/x/vault_recovery/k.json",
        "C:/x/rclone.conf",
        "C:/x/AB-Lab/foo",
    ):
        try:
            hm("open", (bad_p, "r"))
            raise AssertionError(f"Main hook failed to block {bad_p}")
        except PermissionError:
            pass
    # Exact allowlist passes in main, fails in worker
    ok_ret = "C:/x/studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json"
    hm("open", (ok_ret, "r"))
    try:
        hw("open", (ok_ret, "r"))
        raise AssertionError("Worker hook failed to block retirement receipt")
    except PermissionError:
        pass
    for wbad in ("C:/x/arrangement_meta.json", "C:/x/manifest.json", "C:/x/private_seal.json", "C:/x/F008_PRE_BLIND_LOCK.md"):
        try:
            hw("open", (wbad, "r"))
            raise AssertionError(f"Worker hook failed to block {wbad}")
        except PermissionError:
            pass

    # 6. _ge_d / _gt_d IEEE-754 tie tests
    assert _ge_d(0.2754, 0.2654, 0.0100) and not _ge_d(0.275399, 0.2654, 0.0100)
    assert _ge_d(0.3, 0.1, 0.2) and not _gt_d(0.3, 0.1, 0.2) and _gt_d(0.300001, 0.1, 0.2)

    # 7. Decoupled mixed_reverb & R0_06 trem_ev rules
    assert mixed_reverb_s5_pass(0, 0) == (True, 0)
    assert mixed_reverb_s5_pass(1, 0) == (False, 0)
    assert mixed_reverb_s5_pass(0, 3) == (True, 0)
    assert mixed_reverb_s5_pass(1, 3) == (False, 0)
    assert mixed_reverb_s5_pass(1, 4) == (True, 1)
    assert mixed_reverb_s5_pass(2, 4) == (False, 1)
    assert mixed_reverb_s5_pass(2, 8) == (True, 2)
    assert mixed_reverb_s5_pass(3, 8) == (False, 2)
    assert r0_06_trem_s5_pass(3, 2) == (True, 3)
    assert r0_06_trem_s5_pass(4, 2) == (False, 3)
    assert r0_06_trem_s5_pass(4, 3) == (True, 4)
    assert r0_06_trem_s5_pass(5, 3) == (False, 4)

    # 8. 4-branch verdict tests (incl. B2 < B1 decoupling & S5 override & C_floor)
    sc_ok = {k: True for k in ("S1_custody_and_integrity", "S2_scale_inv_r0_and_oracle", "S3_inv_overlap_dur", "S4_zero_oracle_k_collapse", "S5_rest_oct_traps_density")}
    gc_ok = {k: True for k in ("G1_all12_m50_snd", "G2_faithful5_m50_snd", "G3_off50_snd", "G4_fr100_snd", "G5_track_f1_snd", "G6_ta8_m5_m6_m7")}
    cf_ok = {k: True for k in ("C1_m50_ge_b1", "C2_faithful_ge_b1", "C3_off50_ge_b1", "C4_fr100_ge_b1", "C5_track_f1_ge_b1", "C6_ta8_ge_b1")}
    s1 = {"m50_snd": 0.25, "track_f1_snd": 0.10, "fr100_snd": 0.30}
    s2 = {"m50_snd": 0.24, "track_f1_snd": 0.20, "fr100_snd": 0.36}  # B2 < B1 dip!
    s5 = {"m50_snd": 0.255, "track_f1_snd": 0.24, "fr100_snd": 0.40}  # +0.015 vs B2, +0.005 vs B1 -> still PASS!
    assert compute_f008_verdict(sc_ok, gc_ok, cf_ok, s1, s2, s5) == "PASS (promote B3)"
    assert compute_f008_verdict({**sc_ok, "S5_rest_oct_traps_density": False}, gc_ok, cf_ok, s1, s2, s5) == "FAIL (keep B2)"
    assert compute_f008_verdict(sc_ok, gc_ok, {**cf_ok, "C3_off50_ge_b1": False}, s1, s2, s5) == "PARTIAL (promote B3)"
    assert compute_f008_verdict(sc_ok, {**gc_ok, "G5_track_f1_snd": False}, cf_ok, s1, s2, {**s5, "track_f1_snd": 0.195}) == "PARTIAL (promote B3)"
    assert compute_f008_verdict(sc_ok, {**gc_ok, "G1_all12_m50_snd": False}, cf_ok, s1, s2, {**s5, "m50_snd": 0.251}) == "PARTIAL (keep B2)"
    assert compute_f008_verdict(sc_ok, {**gc_ok, "G1_all12_m50_snd": False}, cf_ok, s1, s2, {**s5, "m50_snd": 0.239}) == "FAIL (keep B2)"

    # 9. Recursive non-finite check (float + string)
    assert _check_nonfinite({"a": 1.0, "b": [0, "ok"]}) == 0
    assert _check_nonfinite({"a": float("nan"), "b": ["Infinity", "-inf", float("-inf")]}) == 4

    # 10. Leak-scan-before-write refuses to create file on leak
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "should_not_exist.json"
        for payload, kw in (
            ('{"x": "keyscape"}', {}),
            ('{"x": "secret_slug_99"}', {"dynamic_secrets": ["secret_slug_99"]}),
            ('{"x": "foo VelvetPad bar"}', {"patch_name_secrets": ["VelvetPad"]}),
            ('{"x": 987654321}', {"seed_secrets": ["987654321"]}),
            ('{"x": "opaque_priv_dir_42"}', {"private_dir_tokens": ["opaque_priv_dir_42"]}),
        ):
            hits = _safe_write_scanned(
                tp, payload,
                dynamic_secrets=kw.get("dynamic_secrets", []),
                private_dir_tokens=kw.get("private_dir_tokens", []),
                patch_name_secrets=kw.get("patch_name_secrets", []),
                seed_secrets=kw.get("seed_secrets", []),
            )
            assert len(hits) >= 1 and (not tp.exists()), f"Leak scan failed on {payload}"
        # Word boundary: substring inside longer alphanumeric word does NOT false-positive for patch_name/engine
        hits_wb = _zero_leak_scan({"a": "foo VelvetPadExtra total_gt"}, [], [], ["VelvetPad"], engine_secrets=["tal"])
        assert hits_wb == []
        assert len(_zero_leak_scan({"a": '{"engine": "tal"}'}, [], [], [], engine_secrets=["tal"])) == 1
        tp_ok = Path(td) / "clean.json"
        assert _safe_write_scanned(tp_ok, '{"schema": "g04_blind_v4_results_v1", "ok": true}', ["secret_slug_99"], ["opaque_priv_dir_42", "blind_v4", "g04_blind_v4", "tier_a"], ["VelvetPad"], ["987654321"], ["tal"]) == []
        assert tp_ok.exists()
        # [C-B1] _check_seal_unopened: private_seed extraction + fail-closed missing keys + non-digit rejection
        ps_ok = Path(td) / "ps_ok.json"
        ps_ok.write_text('{"blind_v4_queries_opened": 0, "permanently_retired": false, "private_seed": 123456789}', encoding="utf-8")
        r_ps = _check_seal_unopened(ps_ok, is_public=False)
        assert r_ps["ok"] and r_ps["seed"] == "123456789"
        for bad_j in (
            '{"permanently_retired": false, "private_seed": 12345678}',
            '{"blind_v4_queries_opened": 0, "private_seed": 12345678}',
            '{"blind_v4_queries_opened": 0, "permanently_retired": false}',
            '{"blind_v4_queries_opened": 0, "permanently_retired": false, "private_seed": "PRIVATE_SEALED"}',
        ):
            bp = Path(td) / "ps_bad.json"
            bp.write_text(bad_j, encoding="utf-8")
            try:
                _check_seal_unopened(bp, is_public=False)
                raise AssertionError(f"Expected fail-closed rejection for {bad_j}")
            except AssertionError as exc:
                if "Expected fail-closed" in str(exc):
                    raise
        # [P-N4/A-N1/M-N2] _oct_halluc_dur_s covers -12/+12/+24 (all ±12k)
        gt_o = [{"pitch_midi": 60, "onset_s": 0.0, "offset_s": 1.0}]
        ev_o = [
            {"pitch_midi": 48, "onset_s": 0.0, "offset_s": 0.25},
            {"pitch_midi": 84, "onset_s": 0.5, "offset_s": 0.75},
            {"pitch_midi": 60, "onset_s": 0.0, "offset_s": 1.0},
        ]
        assert _oct_halluc_dur_s(gt_o, ev_o) == 0.5
    print(f"[selftest] 5-10 guard/IEEE/S5/verdict/NF/leak-before-write/C-B1/oct-dur OK", flush=True)

    # 11. Quadruple caller guard + synthetic parity check
    obs_s3 = load_mod("g04_s3_obs_st", P["G04_S3"])
    par = obs_s3.load_parents(verify_sha=True)
    s3b_w, g4_c, s2_sk, s3_c = build_and_assert_quadruple_cfgs(obs_s3, par, "skirt", is_contender=True)
    _, _, s2_rf, s3_r = build_and_assert_quadruple_cfgs(obs_s3, par, "none", is_contender=False)
    for bad_call in (
        lambda: assert_quadruple_caller_guard(s3b_w, g4_c, s2_sk, None, obs_s3, par["g04_s2"]),
        lambda: assert_quadruple_caller_guard(par["s3b"].S3bConfig(use_s3b2_lockout=True, f1_variant="D15", max_poly=8), g4_c, s2_sk, s3_c, obs_s3, par["g04_s2"]),
        lambda: assert_quadruple_caller_guard(s3b_w, g4_c, par["g04_s2"].G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=True), s3_c, obs_s3, par["g04_s2"]),
        lambda: assert_quadruple_caller_guard(s3b_w, g4_c, s2_sk, obs_s3.G04S3Config(forward_async_nov=True, use_b2_s7b_admit=True, use_b2_am_cd=True), obs_s3, par["g04_s2"]),
        lambda: assert_quadruple_caller_guard(s3b_w, g4_c, s2_sk, s3_r, obs_s3, par["g04_s2"], expect_contender=True),
    ):
        try:
            bad_call()
            raise AssertionError("Quadruple caller guard failed to reject bad config!")
        except ValueError:
            pass

    # 12. Verify R0_01/R0_02 dedup via max in eval_g04_dev._summarize_rest_decoupled
    ev_g04 = load_mod("eval_g04_dev_st", P["eval_g04_dev"])
    rd_t = ev_g04._summarize_rest_decoupled([
        {"excerpt_id": "R0_01_scale_05x_3trk_plate", "rest_class": "mixed_reverb", "rest_twin_group": "r0_scale", "rest_fp": 2, "rest_tot": 7},
        {"excerpt_id": "R0_02_scale_20x_3trk_plate", "rest_class": "mixed_reverb", "rest_twin_group": "r0_scale", "rest_fp": 0, "rest_tot": 7},
        {"excerpt_id": "M7_09_ctrl_dry_rest_post_rt60", "rest_class": "dedicated_trap", "rest_twin_group": None, "rest_fp": 0, "rest_tot": 7},
    ])
    assert rd_t["mixed_reverb_dedup_fp"] == 2 and rd_t["mixed_reverb_dedup_tot"] == 7 and rd_t["dedicated_trap_fp"] == 0

    # 13. Synthetic mini inference: infer_frame_g04s3 == infer_frame_g04s2 (skirt, 0.0 diff) & proxy_cache=None
    b48 = par["s3a"].MultiResParsevalBankS3(48000)
    base_g3 = par["g03_s2"].build_calibrations(par)
    cal48_g3 = base_g3["cal48"]
    wav_syn = obs_s3._make_synth_chord(48000, 0.65, [(60, 0.05, 0.55, -0.2, 1.0), (64, 0.05, 0.55, 0.2, 1.0)], par["b1"])
    f3_cfg = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=8)
    frs = _extract_oracle_frames(wav_syn, 48000, [0.05], b48)
    f0 = frs[0]
    _, sc_2, _ = par["g04_s2"].infer_frame_g04s2(
        f0["v6"], f0["p_raw_db"], f0["tbcr_db"], f0["f_peak_h1"], cal48_g3,
        cfg=s2_sk, f3_cfg=f3_cfg, h1_is_peak=f0["h1_is_peak"], mod_band_db=f0["mod_band_db"],
        n_frames=f0["n_frames"], t_span=f0["t_span"], parents=par, return_meta=False,
    )
    _, sc_3, _ = obs_s3.infer_frame_g04s3(
        f0["v6"], f0["p_raw_db"], f0["tbcr_db"], f0["f_peak_h1"], cal48_g3,
        s2_cfg=s2_sk, f3_cfg=f3_cfg, h1_is_peak=f0["h1_is_peak"], mod_band_db=f0["mod_band_db"],
        n_frames=f0["n_frames"], t_span=f0["t_span"], parents=par, return_meta=False,
        extra_cands=None, async_novelty=None,
    )
    assert float(np.max(np.abs(sc_2 - sc_3))) == 0.0, "infer_frame_g04s3 skirt != infer_frame_g04s2 skirt!"
    ev_syn, _, dg_syn = obs_s3.run_g04s3_track(
        wav_syn, b48, cal48_g3, s2_cfg=s2_sk, s3b_cfg=s3b_w, g4_cfg=g4_c, s3_cfg=s3_c,
        parents=par, return_grid=False, proxy_cache=None, nmf_model_in=None,
    )
    assert int(dg_syn["proxy"].get("n_proxy_cache_hits", 0)) == 0
    assert dg_syn["causality"] == "frame-local-f3kron"

    # 14. Worker crash detection via _poll_queue
    ctx = mp.get_context("spawn")
    rq = ctx.Queue()
    cp = ctx.Process(target=_crash_worker_target)
    cp.start()
    try:
        _poll_queue([cp], rq, time.perf_counter() + 30.0, "ST_CRASH")
        raise AssertionError("_poll_queue failed to detect crashed worker!")
    except RuntimeError as exc:
        assert "exitcode=17" in str(exc), f"Unexpected crash msg: {exc}"
    finally:
        cp.join(timeout=10)

    print(f"[selftest] ALL 14/14 PASS in {time.perf_counter() - t0:.2f}s (syn_ev={len(ev_syn)}, 0 blind opens)", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> int:
    ap = _build_parser()
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()

    _validate_cli_and_args(args)
    forb_main = FORBIDDEN_MAIN + (("blind_v4", "custodian_" + "private") if args.dev_smoke else ())
    install_audit_guard(forb_main, "BLIND_V4_MAIN", allow_public_receipts=True)
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_all = time.perf_counter()

    P = _paths()
    ta_dir = args.tier_a_dir.resolve()
    tb_dir = args.tier_b_dir.resolve()
    ta_man_p = ta_dir / "manifest.json"
    tb_man_p = tb_dir / "manifest.json"

    out_dir = args.out_dir.resolve()
    if args.dev_smoke and "blind_v4" in str(out_dir).lower():
        raise ValueError("[F-008 dev-smoke] Pass a --out-dir that does not contain 'blind_v4'!")
    ret_path = out_dir / "blind_v4_retirement_receipt.json"
    canon_ret_path = (P["study"] / "blind_eval_g04_v4" / "blind_v4_retirement_receipt.json").resolve()
    if not args.dev_smoke:
        for guard_p in (ret_path, canon_ret_path, out_dir / "recount_receipt.json", out_dir / "pre_grade_seal.json"):
            if guard_p.exists():
                raise RuntimeError(f"[F-008] Refusing re-run: prior one-shot artifact already exists: {guard_p.name}")

    # Build tracked PRE == POST SHA registry (41 files in live mode, 39 in dev-smoke)
    tracked_files: Dict[str, Path] = {
        "eval_g04_blind_v4": Path(__file__).resolve(),
        "F008_PRE_BLIND_LOCK": P["F008_PRE_BLIND_LOCK"],
        **{k: P[k] for k in EXPECTED_PUBLIC_SHAS},
        "manifest_a": ta_man_p,
        "manifest_b": tb_man_p,
    }
    if not args.dev_smoke:
        tracked_files["g04_priv_seal_a"] = args.private_seal_a.resolve()
        tracked_files["g04_priv_seal_b"] = args.private_seal_b.resolve()
        assert len(tracked_files) == 41, f"Expected 41 tracked live files, got {len(tracked_files)}"

    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        assert sha_pre[k] == exp, f"[F-008] SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    if args.expected_lock_sha:
        assert sha_pre["F008_PRE_BLIND_LOCK"] == args.expected_lock_sha.strip().lower(), (
            f"[F-008] F008_PRE_BLIND_LOCK SHA mismatch: {sha_pre['F008_PRE_BLIND_LOCK']}"
        )
    if args.expected_eval_sha:
        assert sha_pre["eval_g04_blind_v4"] == args.expected_eval_sha.strip().lower(), (
            f"[F-008] eval_g04_blind_v4 SHA mismatch: {sha_pre['eval_g04_blind_v4']}"
        )

    seed_secrets: List[str] = []
    if not args.dev_smoke:
        for k, exp in EXPECTED_LIVE_SHAS.items():
            assert sha_pre[k] == exp, f"[F-008] Live SHA mismatch on {k}: {sha_pre[k]} != {exp}"
        sa_pub = _check_seal_unopened(P["g04_seal_a"], is_public=True)
        sb_pub = _check_seal_unopened(P["g04_seal_b"], is_public=True)
        sa_prv = _check_seal_unopened(tracked_files["g04_priv_seal_a"], is_public=False)
        sb_prv = _check_seal_unopened(tracked_files["g04_priv_seal_b"], is_public=False)
        for nm, sd in (("pub_a", sa_pub), ("pub_b", sb_pub), ("priv_a", sa_prv), ("priv_b", sb_prv)):
            assert sd["ok"], f"[F-008] Seal {nm} is NOT unopened/unretired: opened={sd['opened']} retired={sd['retired']}"
            if sd["seed"]:
                seed_secrets.append(sd["seed"])
        assert len(seed_secrets) >= 2, f"[F-008] Expected >= 2 numeric private seeds from G04 private seals, got {len(seed_secrets)}"
        seals_unopened_ok = True
    else:
        for k, exp in EXPECTED_DEV_MANIFEST_SHAS.items():
            assert sha_pre[k] == exp, f"[F-008 dev-smoke] Dev manifest SHA mismatch on {k}: {sha_pre[k]} != {exp}"
        seals_unopened_ok = True

    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # Build private path leak tokens (zero hardcoding)
    priv_tokens: List[str] = []
    if not args.dev_smoke:
        for pth in (ta_dir, tb_dir, tracked_files["g04_priv_seal_a"], tracked_files["g04_priv_seal_b"]):
            priv_tokens.append(str(pth).replace("\\", "/"))
            priv_tokens.append(pth.name)
            for anc in (pth.parent, pth.parent.parent):
                if anc.name and len(anc.name) >= 8 and anc.name.lower() not in SAFE_DIR_SKIP_TOKENS:
                    priv_tokens.append(anc.name)
        # Startup false-positive probe on canonical schema/config boilerplate BEFORE spawning workers
        probe_txt = json.dumps({
            "schemas": list(SAFE_DIR_SKIP_TOKENS),
            "sole_headline_arm": SOLE_HEADLINE_ARM,
            "locked_cfg": LOCKED_CFG_DICT,
            "sha_pre": sha_pre,
            "controls": list(REQUIRED_18_CONTROLS),
            "keys": ["tier_a_macro_8", "tier_b_slices", "blind_v4_queries_opened", "total_gt", "total_pred"],
        }, allow_nan=False)
        probe_hits = _zero_leak_scan({"startup_probe": probe_txt}, [], priv_tokens, [], seed_secrets)
        assert not probe_hits, f"[F-008] Startup leak-scanner collision on boilerplate (fail-fast): {probe_hits[:10]}"

    # Load main helpers & assert quadruple caller guard + F3_FRAME_CFG in main()
    obs_s3_m = load_mod("g04_s3_obs_bm", P["G04_S3"])
    par_m = obs_s3_m.load_parents(verify_sha=True)
    f3_m_cfg = par_m["g03_s2"].make_f3_frame_cfg(par_m["g03_s1"], max_poly=8)
    assert f3_m_cfg.use_a and f3_m_cfg.use_b and f3_m_cfg.use_c and f3_m_cfg.use_c_fix1 and f3_m_cfg.use_c_fix2
    assert (not f3_m_cfg.use_c_hik) and (not f3_m_cfg.use_d_og) and (not f3_m_cfg.use_d) and (not f3_m_cfg.use_d_tilt) and (not f3_m_cfg.use_c1)
    build_and_assert_quadruple_cfgs(obs_s3_m, par_m, "none", is_contender=False)
    build_and_assert_quadruple_cfgs(obs_s3_m, par_m, "skirt", is_contender=True)
    ev_g04 = load_mod("eval_g04_dev_bm", P["eval_g04_dev"])
    ev_g03 = load_mod("eval_g03_dev_bm", P["eval_g03_dev"])
    ev_g02 = load_mod("eval_g02_dev_bm", P["eval_g02_dev"])
    ev_s2 = load_mod("eval_g02_s2_bm", P["eval_g02_s2"])
    b1_m, s3b_m, g03_s2_m = par_m["b1"], par_m["s3b"], par_m["g03_s2"]

    # Deterministic zero-shot calibration ONCE in main() (0 real audio; broadcast read-only)
    t_cal = time.perf_counter()
    bank48_b1 = b1_m.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1_m.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1_m.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1_m.calibrate_s3_zero_shot(bank441_b1)
    cals_g3 = g03_s2_m.build_calibrations(par_m)
    cal48_g4 = obs_s3_m.calibrate_g04s3_zero_shot(par_m["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=par_m))
    cal441_g4 = obs_s3_m.calibrate_g04s3_zero_shot(par_m["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=par_m))
    cal_pack = {
        "cal48_b1": cal48_b1, "cal441_b1": cal441_b1,
        "cal48_g3": cals_g3["cal48"], "cal441_g3": cals_g3["cal441"],
        "cal48_g4": cal48_g4, "cal441_g4": cal441_g4,
    }
    cal_wall = round(time.perf_counter() - t_cal, 2)
    print(f"[F-008] Zero-shot calibrations built in {cal_wall}s (0 real audio)", flush=True)

    # Inspect manifest split fields (C8 extension: EVERY loaded manifest inspected!)
    ma_raw = json.loads(ta_man_p.read_text(encoding="utf-8"))
    mb_raw = json.loads(tb_man_p.read_text(encoding="utf-8"))
    split_a = str(ma_raw.get("split", "missing_split"))
    split_b = str(mb_raw.get("split", "missing_split"))
    manifest_splits_checked = {"manifest_a": split_a, "manifest_b": split_b}
    if not args.dev_smoke:
        assert split_a == "blind_v4" and split_b == "blind_v4", f"[F-008] Live split mismatch: {manifest_splits_checked}"
        splits_ok = True
        for m_doc in (ma_raw, mb_raw):
            sv = str(m_doc.get("seed", "")).strip()
            if sv and sv != "PRIVATE_SEALED" and sv.isdigit():
                seed_secrets.append(sv)
    else:
        assert split_a == "dev" and split_b == "dev", f"[F-008 dev-smoke] Dev split mismatch: {manifest_splits_checked}"
        assert "blind" not in split_a.lower() and "blind" not in split_b.lower()
        splits_ok = True

    ta_recs = list(ma_raw["records"])
    if args.dev_smoke and args.smoke_limit_a > 0:
        must_set = set(REQUIRED_18_CONTROLS[:12]) | {
            "R0_01_scale_05x_3trk_plate", "R0_02_scale_20x_3trk_plate",
            "R0_03_trap_plate_rest", "R0_06_trap_clack_and_tremolo",
            "M3_01_2trk_poly_rest_octleap", "M3_05_ctrl_linked_stack_1trk",
            "M5_01_trap_slapback_mono_180ms", "M6_07_ctrl_bright_single_no_oct",
            "M6_08_ctrl_solo_then_chord_no_oct", "M7_06_ctrl_staccato_restrike_no_merge",
            "M7_08_ctrl_single_pluck_no_oct_async", "M7_09_ctrl_dry_rest_post_rt60",
            "M7_10_ctrl_perc_bleed_sparse", "M2_06_overlap_rel_plate_m8dB",
        }
        must = [r for r in ta_recs if r["excerpt_id"] in must_set]
        rest = [r for r in ta_recs if r not in must]
        ta_recs = (must + rest)[:max(len(must), args.smoke_limit_a)]
    tb_hdrs = list(mb_raw["arrangements"])
    if args.dev_smoke and args.smoke_limit_b > 0:
        tb_hdrs = tb_hdrs[:args.smoke_limit_b]

    if not args.dev_smoke:
        assert len(ta_recs) == EXPECTED_BLIND_COUNTS["n_ta"], f"Expected 56 TA, got {len(ta_recs)}"
        assert len(tb_hdrs) == EXPECTED_BLIND_COUNTS["n_tb"], f"Expected 12 TB, got {len(tb_hdrs)}"
        present_eids = {str(r["excerpt_id"]) for r in ta_recs}
        present_ctrls = {str(r["excerpt_id"]) for r in ta_recs if bool(r.get("is_control"))}
        missing_ctrls = sorted(set(REQUIRED_18_CONTROLS) - present_eids)
        unflagged_ctrls = sorted(set(REQUIRED_18_CONTROLS) - present_ctrls)
        assert not missing_ctrls, f"[F-008] Missing required controls: {missing_ctrls}"
        assert not unflagged_ctrls, f"[F-008] Controls not flagged is_control=True: {unflagged_ctrls}"
        assert len(present_ctrls) == 18, f"[F-008] Expected 18 is_control=True items, got {len(present_ctrls)}"
        controls_ok = True
    else:
        controls_ok = True

    # Phase A sanitized item list (NO notes, tracks, patch metadata, or rest windows!)
    worker_items: List[Dict[str, Any]] = []
    ta_pub: Dict[str, Dict[str, Any]] = {}
    tb_pub: Dict[str, Dict[str, Any]] = {}
    tb_slug_map: Dict[str, str] = {}
    phase_a_secrets: List[str] = []
    seen_ids: Set[str] = set()
    id_pat = re.compile(r"^g4d_\d{2}$" if args.dev_smoke else r"^g4b_\d{2}$")

    for rec in ta_recs:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        if rec.get("audio_sha256") and not args.dev_smoke:
            phase_a_secrets.append(str(rec["audio_sha256"]))
        worker_items.append({
            "key": key, "suite": "TA", "item_id": eid,
            "sr": int(rec["sample_rate"]), "scale": 1.0,
            "dur_s": float(rec["duration_s"]),
            "audio_abs": str((ta_dir / rec["audio_relpath"]).resolve()),
        })
        ta_pub[key] = {
            "excerpt_id": eid, "tier": str(rec["tier"]),
            "duration_s": float(rec["duration_s"]),
            "is_control": bool(rec.get("is_control", False)),
            "is_gating": bool(rec.get("is_gating", True)),
            "rest_class": rec.get("rest_class"),
            "rest_twin_group": rec.get("rest_twin_group"),
        }

    for hdr in tb_hdrs:
        slug = str(hdr["slug"])
        arr_id = str(hdr["arrangement_id"])
        assert id_pat.fullmatch(arr_id), f"Invalid sanitized arrangement_id: {arr_id}"
        assert arr_id not in seen_ids, f"Duplicate arrangement_id: {arr_id}"
        seen_ids.add(arr_id)
        key = f"TB::{arr_id}"
        tb_slug_map[key] = slug
        if not args.dev_smoke:
            phase_a_secrets.append(slug)
            if hdr.get("audio_sha256"):
                phase_a_secrets.append(str(hdr["audio_sha256"]))
        worker_items.append({
            "key": key, "suite": "TB", "item_id": arr_id,
            "sr": int(hdr["native_sr"]), "scale": FS_WAV,
            "dur_s": float(hdr["duration_s"]),
            "audio_abs": str((tb_dir / hdr["audio_relpath"]).resolve()),
        })
        tb_pub[key] = {
            "arrangement_id": arr_id,
            "archetype": int(hdr["archetype"]),
            "shift_semis": int(hdr["shift_semis"]),
            "bpm": float(hdr["bpm"]),
            "duration_s": float(hdr["duration_s"]),
            "n_tracks": int(hdr["n_tracks"]),
            "n_faithful_tracks": int(hdr["n_faithful_tracks"]),
            "is_faithful_mix": bool(int(hdr["n_faithful_tracks"]) == int(hdr["n_tracks"])),
            "is_native_s0": bool(hdr["is_native_s0"]),
            "is_tight_pan": bool(hdr["is_tight_pan"]),
            "is_crisp_attack": bool(hdr["is_crisp_attack"]),
            "is_crisp_release": bool(hdr["is_crisp_release"]),
            "is_short_med_release": hdr.get("is_short_med_release"),
            "median_release_lag_ms": hdr.get("median_release_lag_ms"),
        }
    del ma_raw, mb_raw

    # Dynamic LPT ordering: longest Tier B first, then longest Tier A
    tb_ws = sorted([it for it in worker_items if it["suite"] == "TB"], key=lambda d: (-d["dur_s"], d["key"]))
    ta_ws = sorted([it for it in worker_items if it["suite"] == "TA"], key=lambda d: (-d["dur_s"], d["key"]))
    ordered_items = tb_ws + ta_ws
    n_w = max(1, min(int(args.workers), len(ordered_items)))
    if not args.dev_smoke:
        assert n_w >= len(tb_ws), f"[F-008] Live mode requires --workers >= {len(tb_ws)} (1 worker per TB mix for Phase B parallel runtime), got {n_w}"

    mode_lbl = "DEV_SMOKE" if args.dev_smoke else "ONE_SHOT_BLIND_V4"
    print(f"[eval_g04_blind_v4] mode={mode_lbl} items={len(ordered_items)} (TA={len(ta_ws)}, TB={len(tb_ws)}) workers={n_w} C_free={c_free_pre}GB", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    pfx = "dev_smoke" if args.dev_smoke else "blind_v4"
    pred_path = out_dir / f"{pfx}_predictions.json"
    seal_path = out_dir / "pre_grade_seal.json"
    res_path = out_dir / f"g04_{pfx}_results.json"
    rec_path = out_dir / "recount_receipt.json"

    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    for it in ordered_items:
        work_q.put(it)
    for _ in range(n_w):
        work_q.put(None)
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    res_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_loop, args=(wid, str(P["G04_S3"]), bool(args.dev_smoke), cal_pack, work_q, cmd_qs[wid], res_q))
        for wid in range(n_w)
    ]

    try:
        t_init = time.perf_counter()
        for p in procs:
            p.start()
        ready = 0
        init_times: List[float] = []
        dl_init = time.perf_counter() + 300.0
        while ready < n_w:
            tag, _, iw = _poll_queue(procs, res_q, dl_init, "INIT")
            assert tag == "READY", f"Expected READY, got {tag}"
            init_times.append(float(iw))
            ready += 1
        init_wall = round(time.perf_counter() - t_init, 2)
        print(f"[Phase A] {n_w} isolated workers READY in {init_wall}s (targets_opened=False)", flush=True)

        # Collect Phase A stream
        t_pa = time.perf_counter()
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

        # Leak-scan-before-write for Phase A predictions & pre_grade_seal
        pred_payload = {
            "schema": "g04_blind_v4_predictions_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "locked_cfg": LOCKED_CFG_DICT,
            "phase_a_wall_s": phase_a_wall,
            "predictions": {k: preds_by_key[k] for k in sorted(preds_by_key)},
        }
        pred_text = json.dumps(pred_payload, sort_keys=True, allow_nan=False)
        h_pa = _safe_write_scanned(pred_path, pred_text, phase_a_secrets, priv_tokens, [], seed_secrets)
        if h_pa:
            raise RuntimeError(f"[F-008 LEAK QUARANTINE] Phase A predictions aborted before write: {h_pa[:10]}")
        pred_sha = sha256_file(pred_path)
        pred_bytes = pred_path.stat().st_size

        seal_payload = {
            "schema": "g04_blind_v4_pre_grade_seal_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "targets_opened": False,
            "predictions_sha256": pred_sha,
            "predictions_bytes": pred_bytes,
            "locked_cfg": LOCKED_CFG_DICT,
            "manifest_splits_checked": manifest_splits_checked,
            "sha_pre": sha_pre,
        }
        seal_text = json.dumps(seal_payload, indent=2, allow_nan=False)
        h_sl = _safe_write_scanned(seal_path, seal_text, phase_a_secrets, priv_tokens, [], seed_secrets)
        if h_sl:
            pred_path.unlink(missing_ok=True)
            raise RuntimeError(f"[F-008 LEAK QUARANTINE] pre_grade_seal aborted before write: {h_sl[:10]}")
        seal_sha = sha256_file(seal_path)
        print(f"[Phase A] SEALED predictions sha={pred_sha[:12]} ({pred_bytes} B) in {phase_a_wall}s (worker min/max={min(worker_pa_wall.values()):.1f}/{max(worker_pa_wall.values()):.1f}s)", flush=True)

        # --- PHASE B: Re-verify seal, THEN open GT & run 4 oracles + min_run>=2 + oracle_k ---
        pred_sha_check = sha256_file(pred_path)
        seal_match = bool(pred_sha_check == seal_payload["predictions_sha256"])
        assert seal_match, "pre_grade_seal predictions SHA mismatch!"
        preds_locked = json.loads(pred_path.read_text(encoding="utf-8"))["predictions"]

        ma_gt = json.loads(ta_man_p.read_text(encoding="utf-8"))
        mb_gt = json.loads(tb_man_p.read_text(encoding="utf-8"))
        gt_store: Dict[str, Dict[str, Any]] = {}
        dynamic_secrets: List[str] = list(phase_a_secrets)
        patch_name_secrets: List[str] = []
        engine_secrets: List[str] = []

        ta_by_eid = {str(r["excerpt_id"]): r for r in ma_gt["records"]}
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
        for key, pm in tb_pub.items():
            slug = tb_slug_map[key]
            am = json.loads((tb_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
            if not args.dev_smoke:
                for tr in am.get("tracks", []):
                    for sk in ("patch_id", "midi_sha256", "phrase_a_sha256", "phrase_b_sha256"):
                        if tr.get(sk):
                            dynamic_secrets.append(str(tr[sk]))
                    if tr.get("patch_name"):
                        patch_name_secrets.append(str(tr["patch_name"]))
                    if tr.get("engine"):
                        engine_secrets.append(str(tr["engine"]))
            gt = list(am["notes"])
            total_tb_gt += len(gt)
            gt_store[key] = {
                "gt": gt,
                "am": am,
                "rest": [],
                "k_gt": int(am["n_tracks"]),
                "clusters": ev_g04._clusters_from_notes(gt, 0.015),
                "run_oracle_k": True,
                "want_minrun": True,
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
        done = 0
        dl_pb = time.perf_counter() + float(args.worker_timeout_s)
        while done < n_w:
            msg = _poll_queue(procs, res_q, dl_pb, "PHASE_B")
            if msg[0] == "PHASE_B_ITEM":
                _, _, key, bdata = msg
                ora_by_key[key] = bdata
            elif msg[0] == "PHASE_B_DONE":
                done += 1
            else:
                raise RuntimeError(f"Unexpected Phase B tag: {msg[0]}")
        phase_b_oracle_wall = round(time.perf_counter() - t_pb, 2)
        print(f"[Phase B] Oracles (C0_B1+C1_v2+F3_FRAME+F3_SKIRT + min_run>=2) + oracle_k done in {phase_b_oracle_wall}s", flush=True)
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

    # S2b event-level invariance
    f1_max_inv_delta = 0.0
    for pd in preds_locked.values():
        f1_max_inv_delta = max(
            f1_max_inv_delta,
            float(pd.get("f1_inv_delta", 0.0)),
            _event_inv_delta(pd["arm2_s3b"], pd["arm2_b2_c1v2_d15"]),
            _event_inv_delta(pd["arm3_s3b"], pd["arm3_g3s2_f3_frame_d15"]),
            _event_inv_delta(pd["arm4_s3b"], pd["arm4_s3_0_ref_d15"]),
            _event_inv_delta(pd["arm5_s3b"], pd["arm5_g04_s3b_b2_b1_d15"]),
            _event_inv_delta(pd["arm5_s3b"], pd["arm5_ild_blend"]),
        )

    # oracle_k collapses on arm5 D15
    ok_checked = ok_collapses = 0
    ok_details: Dict[str, Any] = {}
    for key in sorted(ora_by_key.keys()):
        rec_ok = ora_by_key[key]["oracle_k_arm5"]
        if rec_ok is not None:
            ok_details[key] = rec_ok
            if int(rec_ok["m_nodes"]) >= int(rec_ok["k_gt"]):
                ok_checked += 1
                if int(rec_ok["k_hat"]) < int(rec_ok["k_gt"]):
                    ok_collapses += 1

    # Score Phase B Oracles (4 solvers + min_run >= 2)
    ora_out: Dict[str, Any] = {}
    ora_map_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for oname, sfld, mrfld in (
        ("C0_B1", "sc_b1", "mr_b1"),
        ("C1_v2", "sc_c1", "mr_c1"),
        ("F3_FRAME", "sc_f3", "mr_f3"),
        ("F3_SKIRT", "sc_sk", "mr_sk"),
    ):
        tb_o: List[Dict[str, Any]] = []
        tb_mr: List[Dict[str, Any]] = []
        omap: Dict[str, Dict[str, Any]] = {}
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            o = ev_g04._score_oracle_matrix_g04(ora_by_key[key][sfld], gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc)
            o.update({k: pm[k] for k in ("arrangement_id", "archetype", "is_native_s0", "is_tight_pan", "is_faithful_mix", "is_short_med_release", "is_crisp_release", "n_tracks")})
            tb_o.append(o)
            omap[pm["arrangement_id"]] = o
            mr_m = ora_by_key[key][mrfld]
            if mr_m is not None:
                omr = ev_g04._score_oracle_matrix_g04(mr_m, gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc, binary_only=True)
                omr.update({k: pm[k] for k in ("arrangement_id", "is_native_s0", "is_faithful_mix", "n_tracks")})
                tb_mr.append(omr)
        ora_map_by_name[oname] = omap
        ta_oct: Dict[str, int] = {}
        for cid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
            ck = f"TA::{cid}"
            if ck in ora_by_key:
                gt_p = {int(n["pitch_midi"]) for n in gt_store[ck]["gt"]}
                gt_pc = {p % 12 for p in gt_p}
                scm = ora_by_key[ck][sfld]
                ta_oct[cid] = int(sum(1 for r in range(len(scm)) if any(scm[r, i] > 0.0 and (21 + i) not in gt_p and ((21 + i) % 12) in gt_pc for i in range(88))))
        ora_out[oname] = {
            "all_12": ev_g04._agg_ora_slice(tb_o),
            "faithful_mixes": ev_g04._agg_ora_slice([x for x in tb_o if x["is_faithful_mix"]]),
            "native_s0": ev_g04._agg_ora_slice([x for x in tb_o if x["is_native_s0"]]),
            "varispeed_s_ne0": ev_g04._agg_ora_slice([x for x in tb_o if not x["is_native_s0"]]),
            "2trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 2]),
            "3trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 3]),
            "4trk": ev_g04._agg_ora_slice([x for x in tb_o if int(x["n_tracks"]) == 4]),
            "minrun2_all_12": ev_g04._agg_ora_slice(tb_mr, binary_only=True),
            "minrun2_faithful": ev_g04._agg_ora_slice([x for x in tb_mr if x["is_faithful_mix"]], binary_only=True),
            "oct_ctrl_halluc_frames": ta_oct,
            "per_item": tb_o,
        }

    # Oracle R0_01 == R0_02 scale invariance
    ora_scale_inv: Dict[str, Any] = {}
    k_r01 = "TA::R0_01_scale_05x_3trk_plate"
    k_r02 = "TA::R0_02_scale_20x_3trk_plate"
    if k_r01 in ora_by_key and k_r02 in ora_by_key:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3"), ("F3_SKIRT", "sc_sk")):
            a_sc, b_sc = ora_by_key[k_r01][sfld], ora_by_key[k_r02][sfld]
            diff = float(np.max(np.abs(a_sc - b_sc))) if a_sc.size else 0.0
            ora_scale_inv[oname] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0), "same_sign": bool(np.array_equal(a_sc > 0.0, b_sc > 0.0))}

    # Arm specs (D-F008-2)
    arm_specs = [
        ("arm1_b1", "continuity_baseline", False, "arm1_b1", False, "C0_B1"),
        ("arm1_b1_k1", "diagnostic_only", False, "arm1_b1", True, "C0_B1"),
        ("arm2_b2_c1v2_d15", "primary_baseline", False, "arm2_b2_c1v2_d15", False, "C1_v2"),
        ("arm2_s3b", "diagnostic_only", False, "arm2_s3b", False, "C1_v2"),
        ("arm2_k1", "diagnostic_only", False, "arm2_s3b", True, "C1_v2"),
        ("arm2_b2_no_async_d15", "diagnostic_only", False, "arm2_b2_no_async_d15", False, "C1_v2"),
        ("arm3_g3s2_f3_frame_d15", "non_regression_companion", False, "arm3_g3s2_f3_frame_d15", False, "F3_FRAME"),
        ("arm3_s3b", "diagnostic_only", False, "arm3_s3b", False, "F3_FRAME"),
        ("arm3_k1", "diagnostic_only", False, "arm3_s3b", True, "F3_FRAME"),
        ("arm4_s3_0_ref_d15", "diagnostic_only", False, "arm4_s3_0_ref_d15", False, "F3_FRAME"),
        ("arm4_s3b", "diagnostic_only", False, "arm4_s3b", False, "F3_FRAME"),
        ("arm4_k1", "diagnostic_only", False, "arm4_s3b", True, "F3_FRAME"),
        (SOLE_HEADLINE_ARM, "sole_headline_contender", True, SOLE_HEADLINE_ARM, False, "F3_SKIRT"),
        ("arm5_ild_blend", "diagnostic_only_not_selectable", False, "arm5_ild_blend", False, "F3_SKIRT"),
        ("arm5_s3b", "diagnostic_only_not_selectable", False, "arm5_s3b", False, "F3_SKIRT"),
        ("arm5_k1", "diagnostic_only_not_selectable", False, "arm5_s3b", True, "F3_SKIRT"),
    ]

    def _get_ev(key: str, src_f: str, force_k1: bool) -> List[Dict[str, Any]]:
        evs = preds_locked[key][src_f]
        return [{**e, "track_id": "track_1"} for e in evs] if force_k1 else evs

    arms_out: Dict[str, Any] = {}
    for arm_id, role, promo_ok, src_f, force_k1, own_ora in arm_specs:
        ta_rows: List[Dict[str, Any]] = []
        tb_rows: List[Dict[str, Any]] = []
        sc_tot: Dict[str, List[int]] = {}
        tot_ov = tot_np = tot_sh = tot_sh_neof = 0

        for key in sorted(ta_pub.keys()):
            pm = ta_pub[key]
            eid = pm["excerpt_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            g100 = g03_s2_m.events_to_grid100(ev, pm["duration_s"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp, rtot = ev_g04._count_rest(g100, gt_store[key]["rest"])
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
                extra["oct_halluc_dur_s"] = _oct_halluc_dur_s(gt, ev)
            elif eid == "R0_06_trap_clack_and_tremolo":
                extra["clack_ev"] = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                extra["trem_ev"] = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
            elif eid == "M1_08_ctrl_2trk_mod_bed_only":
                extra.update(_decompose_ctrl_fps(gt, ev, 0.050))
            elif eid == "M2_04_ctrl_hold_under_release":
                gq = [n for n in gt if int(n["track_id"]) == 1]
                if gq:
                    me = max((float(e["offset_s"]) for e in ev if int(e["pitch_midi"]) == int(gq[0]["pitch_midi"])), default=0.0)
                    extra["quiet_note_max_end_s"] = round(me, 4)
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = {int(n["pitch_midi"]) for n in gt}
                sp = int(sum(1 for e in ev if int(e["pitch_midi"]) in gt_p))
                extra["same_pitch_ev"] = sp
                extra["m50_tp"] = int(m50["tp"])
                extra["non_merge_ge5_tp"] = bool(sp >= 5 and int(m50["tp"]) >= 5)
            elif eid == "M7_07_strum_colocated_octaves":
                tp7, fp7, fn7 = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
                fr07 = Fraction(2 * tp7, max(1, 2 * tp7 + fp7 + fn7))
                extra["exact_frac"] = f"{fr07.numerator}/{fr07.denominator}"
            elif eid == "M7_10_ctrl_perc_bleed_sparse":
                extra["fp_ev"] = int(m50["fp"])
                extra.update(_decompose_ctrl_fps(gt, ev, 0.050))
            ta_rows.append({
                "excerpt_id": eid, "tier": pm["tier"], "is_control": pm["is_control"], "is_gating": pm["is_gating"],
                "rest_class": pm["rest_class"], "rest_twin_group": pm["rest_twin_group"],
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": det["k_gt"], "k_hat": det["k_hat"], "id_switches": det["id_switches"],
                "rest_fp": rfp, "rest_tot": rtot, "extra": extra,
            })

        omap = ora_map_by_name[own_ora]
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            aid = pm["arrangement_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            g100 = g03_s2_m.events_to_grid100(ev, pm["duration_s"])
            row, sc_cnt = ev_g04._score_tb_item(aid, pm, gt, ev, g100, ev_g03, ev_g02, ev_s2, b1_m)
            os_f1 = float(omap[aid]["snd"]["f1"])
            od_f1 = float(omap[aid]["snd_dbl"]["f1"])
            row["own_ora_snd_f1"] = round(os_f1, 4)
            row["own_ora_snd_dbl_f1"] = round(od_f1, 4)
            row["cap_own_ora_snd"] = round(float(row["m50_snd"]) / os_f1, 4) if os_f1 > 0.0 else 0.0
            row["cap_own_ora_snd_dbl"] = round(float(row["m50_snd_dbl"]) / od_f1, 4) if od_f1 > 0.0 else 0.0
            row["idsw_per_tp_snd"] = round(int(row["id_switches_snd"]) / max(1, int(row["m50_snd_tp"])), 4)
            tb_rows.append(row)
            for sc, (tp, tot) in sc_cnt.items():
                box = sc_tot.setdefault(sc, [0, 0])
                box[0] += int(tp); box[1] += int(tot)

        ta_by_tier: Dict[str, Any] = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "R0"):
            sub = [r for r in ta_rows if r["tier"] == tr]
            if sub:
                ta_by_tier[tr] = {
                    "n": len(sub),
                    "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                    "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                    "fr100": round(float(np.mean([r["fr100"] for r in sub])), 4),
                    "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                    "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                    "rest_tot": int(sum(r["rest_tot"] for r in sub)),
                }
        g8 = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0") if t in ta_by_tier]
        g7 = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "R0") if t in ta_by_tier]
        ta8 = round(float(np.mean([ta_by_tier[t]["m50"] for t in g8])), 4) if g8 else 0.0
        ta7 = round(float(np.mean([ta_by_tier[t]["m50"] for t in g7])), 4) if g7 else 0.0
        rest_dec = ev_g04._summarize_rest_decoupled(ta_rows)
        r0_inv = ev_g04._r0_compare(_get_ev(k_r01, src_f, force_k1), _get_ev(k_r02, src_f, force_k1), s3b_m._ari) if (k_r01 in ta_pub and k_r02 in ta_pub) else {}
        if r0_inv:
            r0_inv["bit_exact"] = bool(r0_inv.get("max_dt_on") == 0.0 and r0_inv.get("max_dt_off") == 0.0 and r0_inv.get("tracks_exact"))

        slices = _build_tb_slices_f008(tb_rows, omap, ev_g04)
        d2_mic = slices["2trk"].get("density_micro")
        d4_mic = slices["4trk"].get("density_micro")
        d2_mac = slices["2trk"].get("density_macro")
        d4_mac = slices["4trk"].get("density_macro")
        d24_mic = round(float(d2_mic) / float(d4_mic), 4) if (d2_mic and d4_mic and float(d4_mic) > 0.0) else None
        d24_mac = round(float(d2_mac) / float(d4_mac), 4) if (d2_mac and d4_mac and float(d4_mac) > 0.0) else None

        sc_recall = {
            k: {"n_notes": int(tot), "tp": int(tp), "recall": round(int(tp) / max(1, int(tot)), 4)}
            for k, (tp, tot) in sorted(sc_tot.items())
        }
        arms_out[arm_id] = {
            "role": role,
            "promotion_eligible": bool(promo_ok),
            "own_oracle": own_ora,
            "tier_b_slices": slices,
            "d2_over_d4_micro": d24_mic,
            "d2_over_d4_macro": d24_mac,
            "tier_b_per_item": tb_rows,
            "sounding_class_recall_agg": sc_recall,
            "tier_a_macro_8": ta8,
            "tier_a_macro_7_compat": ta7,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_rest_decoupled": rest_dec,
            "tier_a_rows": ta_rows,
            "r0_scale_inv": r0_inv,
            "same_pitch_overlaps": tot_ov,
            "nonpos_dur_events": tot_np,
            "short_lt_40ms_events": tot_sh,
            "short_lt_40ms_non_eof": tot_sh_neof,
        }

    # Aggregate proxy & tracker diagnostics
    proxy_a5_all: Dict[str, Any] = collections.Counter()
    proxy_a5_tb: Dict[str, Any] = collections.Counter()
    tracker_a5_all: Dict[str, int] = collections.Counter()
    min_mp_all: List[int] = []
    min_mp_tb: List[int] = []
    for key, pd in preds_locked.items():
        for k, v in pd["proxy_a5"].items():
            if k == "min_max_poly_seen":
                if int(pd["proxy_a5"].get("n_calls", 0)) > 0 and int(v) < 999:
                    min_mp_all.append(int(v))
                    if key.startswith("TB::"):
                        min_mp_tb.append(int(v))
                continue
            proxy_a5_all[k] += int(v)
            if key.startswith("TB::"):
                proxy_a5_tb[k] += int(v)
        for k in ("n_r4_s7b_admit", "n_r4_s7b_am_cd_rej", "n_d1_res_fm", "n_d2_s8_rescue"):
            tracker_a5_all[k] += int(pd["tracker_a5"].get(k, 0))
    proxy_a5_all["min_max_poly_seen"] = min(min_mp_all) if min_mp_all else None
    proxy_a5_tb["min_max_poly_seen"] = min(min_mp_tb) if min_mp_tb else None
    assert int(proxy_a5_all.get("n_proxy_cache_hits", 0)) == 0, "Nonzero T1.5 proxy_cache hits!"

    # Paired comparisons on TB
    aids = sorted(tb_pub[k]["arrangement_id"] for k in tb_pub)
    def _pim(arm: str) -> Dict[str, Dict[str, Any]]:
        return {r["arrangement_id"]: r for r in arms_out[arm]["tier_b_per_item"]}
    pm1, pm2, pmna, pm3, pm4, pm5 = (
        _pim("arm1_b1"), _pim("arm2_b2_c1v2_d15"), _pim("arm2_b2_no_async_d15"),
        _pim("arm3_g3s2_f3_frame_d15"), _pim("arm4_s3_0_ref_d15"), _pim(SOLE_HEADLINE_ARM),
    )
    paired = {
        "arm5_vs_arm2_m50_snd": _paired_wtl([pm5[a]["m50_snd"] for a in aids], [pm2[a]["m50_snd"] for a in aids]),
        "arm5_vs_arm3_g3s2_m50_snd": _paired_wtl([pm5[a]["m50_snd"] for a in aids], [pm3[a]["m50_snd"] for a in aids]),
        "arm5_vs_arm1_m50_snd": _paired_wtl([pm5[a]["m50_snd"] for a in aids], [pm1[a]["m50_snd"] for a in aids]),
        "arm5_vs_arm4_s3_0_ref_m50_snd": _paired_wtl([pm5[a]["m50_snd"] for a in aids], [pm4[a]["m50_snd"] for a in aids]),
        "arm5_vs_no_async_m50_snd": _paired_wtl([pm5[a]["m50_snd"] for a in aids], [pmna[a]["m50_snd"] for a in aids]),
        "arm4_vs_arm3_g3s2_m50_snd": _paired_wtl([pm4[a]["m50_snd"] for a in aids], [pm3[a]["m50_snd"] for a in aids]),
        "no_async_vs_arm2_m50_snd": _paired_wtl([pmna[a]["m50_snd"] for a in aids], [pm2[a]["m50_snd"] for a in aids]),
        "arm5_vs_arm2_tf1_snd": _paired_wtl([pm5[a]["track_f1_snd"] for a in aids], [pm2[a]["track_f1_snd"] for a in aids]),
        "arm5_vs_arm3_g3s2_tf1_snd": _paired_wtl([pm5[a]["track_f1_snd"] for a in aids], [pm3[a]["track_f1_snd"] for a in aids]),
        "arm5_vs_arm1_tf1_snd": _paired_wtl([pm5[a]["track_f1_snd"] for a in aids], [pm1[a]["track_f1_snd"] for a in aids]),
        "arm5_vs_arm2_off50_snd": _paired_wtl([pm5[a]["off50_snd"] for a in aids], [pm2[a]["off50_snd"] for a in aids]),
        "arm5_vs_arm3_g3s2_off50_snd": _paired_wtl([pm5[a]["off50_snd"] for a in aids], [pm3[a]["off50_snd"] for a in aids]),
        "arm5_vs_arm2_fr100_snd": _paired_wtl([pm5[a]["fr100_snd"] for a in aids], [pm2[a]["fr100_snd"] for a in aids]),
        "arm5_vs_arm3_g3s2_fr100_snd": _paired_wtl([pm5[a]["fr100_snd"] for a in aids], [pm3[a]["fr100_snd"] for a in aids]),
    }

    # Item counts check (`items_ok` goes INSIDE `verified`!)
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
        "n_controls": sum(1 for pm in ta_pub.values() if pm["is_control"]),
    }
    items_ok = True if args.dev_smoke else bool(counts_obs == EXPECTED_BLIND_COUNTS)

    # Verify PRE == POST SHAs
    sha_post = {k: sha256_file(v) for k, v in tracked_files.items()}
    sha_ok = bool(sha_pre == sha_post)

    s1_prelim = bool(sha_ok and seal_match and items_ok and controls_ok and splits_ok and seals_unopened_ok)
    safety_checks, s5_detail, gen_checks, cont_floor, verdict, dens_bounds = evaluate_f008_gates(
        arms_out["arm1_b1"], arms_out["arm2_b2_c1v2_d15"], arms_out["arm3_g3s2_f3_frame_d15"],
        arms_out[SOLE_HEADLINE_ARM], ora_scale_inv, f1_max_inv_delta, ok_collapses, ok_checked,
        s1_prelim=s1_prelim, dev_smoke=bool(args.dev_smoke),
    )

    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    results_payload: Dict[str, Any] = {
        "schema": "g04_blind_v4_results_v1",
        "mode": mode_lbl,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authority": "F008_PRE_BLIND_LOCK.md / Entry 070 / Entry 071",
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "secondary_policy": "strict_zero_bank_phase_a_and_b_embedded_sounding_labels",
        "t11_reuse_disabled": True,
        "t15_proxy_cache_disabled": True,
        "blind_v4_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "manifest_splits_checked": manifest_splits_checked,
        "counts_observed": counts_obs,
        "items_ok": items_ok,
        "controls_present_18": controls_ok,
        "seals_unopened_pre": seals_unopened_ok,
        "workers": n_w,
        "cal_wall_s": cal_wall,
        "init_wall_s": init_wall,
        "phase_a_wall_s": phase_a_wall,
        "phase_b_oracle_wall_s": phase_b_oracle_wall,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "worker_pa_wall_s": {str(k): v for k, v in sorted(worker_pa_wall.items())},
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
        "oracle_k_arm5": {"collapses": ok_collapses, "checked": ok_checked, "details": ok_details},
        "oracle_r0_scale_inv": ora_scale_inv,
        "oracle_summary": ora_out,
        "proxy_diagnostics_arm5": {"all": dict(sorted(proxy_a5_all.items())), "tb": dict(sorted(proxy_a5_tb.items()))},
        "tracker_s3_counters_arm5": dict(sorted(tracker_a5_all.items())),
        "density_bounds_used": dens_bounds,
        "safety_checks": safety_checks,
        "s5_detail": s5_detail,
        "generalization_checks": gen_checks,
        "continuity_floor": cont_floor,
        "headline_verdict": verdict,
        "paired_comparisons": paired,
        "arms": arms_out,
    }

    # In-process clean-room recount
    recount_info = _clean_room_recount(
        pred_path, ta_man_p, tb_dir, tb_slug_map, tb_pub, ta_pub,
        results_payload, ev_g04, ev_g02, g03_s2_m,
    )
    results_payload["clean_room_recount"] = recount_info
    if recount_info["recount_mismatches"] > 0:
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = "FAIL (keep B2)"

    nonfin = _check_nonfinite(results_payload) + _check_nonfinite(preds_locked)
    results_payload["nonfinite_count"] = nonfin
    if nonfin > 0:
        results_payload["safety_checks"]["S1_custody_and_integrity"] = False
        results_payload["headline_verdict"] = "FAIL (keep B2)"

    # Full leak-scan-before-write across pred, seal, and results
    res_text = json.dumps(results_payload, indent=2, allow_nan=False)
    leak_hits = _zero_leak_scan(
        {pred_path.name: pred_text, seal_path.name: seal_text, res_path.name: res_text},
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=priv_tokens,
        patch_name_secrets=patch_name_secrets,
        seed_secrets=seed_secrets,
        engine_secrets=engine_secrets,
    )
    if leak_hits:
        # Quarantine: do NOT write leaking res_path; unlink Phase A files if they hit dynamic secrets
        for h in leak_hits:
            if h["file"] == pred_path.name:
                pred_path.unlink(missing_ok=True)
            elif h["file"] == seal_path.name:
                seal_path.unlink(missing_ok=True)
        q_payload = {
            "schema": "g04_blind_v4_recount_receipt_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "FAILED_LEAK_QUARANTINED",
            "verified": False,
            "zero_leak_hits": len(leak_hits),
            "zero_leak_details": leak_hits[:30],
            "blind_v4_queries_opened": 0 if args.dev_smoke else 1,
            "permanently_retired": bool(not args.dev_smoke),
            "retries": 0,
            "headline_verdict": "FAIL (keep B2)",
        }
        rec_path.write_text(json.dumps(q_payload, indent=2, allow_nan=False), encoding="utf-8")
        if not args.dev_smoke:
            # GT was already opened in memory; enforce irreversible 0 -> 1 retirement even on quarantine
            q_ret = {
                "schema": "g04_blind_v4_retirement_receipt_v1",
                "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "authority": "F008_PRE_BLIND_LOCK.md / Entry 070 / Entry 071",
                "status": "PERMANENTLY_RETIRED_QUARANTINED",
                "blind_v4_queries_opened": 1,
                "permanently_retired": True,
                "retries": 0,
                "zero_leak_hits": len(leak_hits),
                "headline_verdict": "FAIL (keep B2)",
            }
            _safe_write_scanned(ret_path, json.dumps(q_ret, indent=2, allow_nan=False), dynamic_secrets, priv_tokens, patch_name_secrets, seed_secrets, engine_secrets)
        print(f"[F-008 LEAK QUARANTINE] {len(leak_hits)} leak hits detected before writing results! See recount_receipt.json", flush=True)
        return 3

    res_path.write_text(res_text, encoding="utf-8")
    res_sha = sha256_file(res_path)
    verdict = results_payload["headline_verdict"]

    verified = bool(
        sha_ok and seal_match and items_ok and controls_ok and splits_ok and seals_unopened_ok
        and nonfin == 0 and len(leak_hits) == 0 and recount_info["recount_mismatches"] == 0
    )
    recount_payload = {
        "schema": "g04_blind_v4_recount_receipt_v1",
        "mode": mode_lbl,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED" if verified else "FAILED_CHECK",
        "verified": verified,
        "all_checks_pass": verified,
        "sha_pre_eq_post": sha_ok,
        "n_tracked_files": len(tracked_files),
        "pre_grade_seal_match": seal_match,
        "items_ok": items_ok,
        "controls_present_18": controls_ok,
        "splits_ok": splits_ok,
        "manifest_splits_checked": manifest_splits_checked,
        "seals_unopened_pre": seals_unopened_ok,
        "t11_reuse_disabled": True,
        "t15_proxy_cache_disabled": True,
        "nonfinite_count": nonfin,
        "zero_leak_hits": 0,
        "zero_leak_details": [],
        "recount_mismatches": recount_info["recount_mismatches"],
        "recount_details": recount_info["mismatch_details"],
        "f1_max_inv_delta": f1_max_inv_delta,
        "oracle_k_arm5": {"collapses": ok_collapses, "checked": ok_checked},
        "blind_v4_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "headline_verdict": verdict,
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "artifacts": {
            pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
            seal_path.name: {"sha256": seal_sha, "bytes": seal_path.stat().st_size},
            res_path.name: {"sha256": res_sha, "bytes": res_path.stat().st_size},
        },
        "free_disk_gb": c_free_post,
        "total_wall_s": results_payload["total_wall_s"],
    }
    rec_text = json.dumps(recount_payload, indent=2, allow_nan=False)
    h_rc = _safe_write_scanned(rec_path, rec_text, dynamic_secrets, priv_tokens, patch_name_secrets, seed_secrets, engine_secrets)
    if h_rc:
        raise RuntimeError(f"[F-008 LEAK QUARANTINE] recount_receipt aborted: {h_rc[:10]}")
    rec_sha = sha256_file(rec_path)

    # Permanent retirement receipt (live mode ONLY; all 4 original G04 seal receipts stay untouched!)
    if not args.dev_smoke:
        ret_payload = {
            "schema": "g04_blind_v4_retirement_receipt_v1",
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "authority": "F008_PRE_BLIND_LOCK.md / Entry 070 / Entry 071",
            "status": "PERMANENTLY_RETIRED",
            "blind_v4_queries_opened": 1,
            "permanently_retired": True,
            "retries": 0,
            "original_seal_receipts_untouched": {
                "g04_seal_a": sha_post["g04_seal_a"],
                "g04_seal_b": sha_post["g04_seal_b"],
                "g04_priv_seal_a": sha_post["g04_priv_seal_a"],
                "g04_priv_seal_b": sha_post["g04_priv_seal_b"],
                "g03_seal_a": sha_post["g03_seal_a"],
                "g03_seal_b": sha_post["g03_seal_b"],
                "g03_ret_receipt": sha_post["g03_ret_receipt"],
                "g02_seal_a": sha_post["g02_seal_a"],
                "g02_seal_b": sha_post["g02_seal_b"],
                "g02_ret_receipt": sha_post["g02_ret_receipt"],
                "g01_seal_a": sha_post["g01_seal_a"],
                "g01_seal_b": sha_post["g01_seal_b"],
            },
            "retired_manifests_sha256": {
                "manifest_a": sha_post["manifest_a"],
                "manifest_b": sha_post["manifest_b"],
            },
            "outputs": {
                pred_path.name: pred_sha,
                seal_path.name: seal_sha,
                res_path.name: res_sha,
                rec_path.name: rec_sha,
            },
            "headline_verdict": verdict,
        }
        ret_text = json.dumps(ret_payload, indent=2, allow_nan=False)
        h_rt = _safe_write_scanned(ret_path, ret_text, dynamic_secrets, priv_tokens, patch_name_secrets, seed_secrets, engine_secrets)
        if h_rt:
            raise RuntimeError(f"[F-008 LEAK QUARANTINE] retirement_receipt aborted: {h_rt[:10]}")

    # Compact 100% sanitized summary
    print(f"\n=== G04 {mode_lbl} SUMMARY (verdict={verdict}, status={recount_payload['status']}, wall={results_payload['total_wall_s']}s) ===", flush=True)
    print(
        f"  Oracle TB snd: C0_B1={ora_out['C0_B1']['all_12'].get('snd_f1',0):.4f} | "
        f"C1_v2={ora_out['C1_v2']['all_12'].get('snd_f1',0):.4f} | "
        f"F3_FRAME={ora_out['F3_FRAME']['all_12'].get('snd_f1',0):.4f} | "
        f"F3_SKIRT={ora_out['F3_SKIRT']['all_12'].get('snd_f1',0):.4f}",
        flush=True,
    )
    for arm_id, role, promo_ok, _, _, _ in arm_specs:
        ar = arms_out[arm_id]
        tb = ar["tier_b_slices"]["all_12"]
        tbf = ar["tier_b_slices"]["faithful_mixes"]
        rd = ar["tier_a_rest_decoupled"]
        tag = "*" if promo_ok else ("+" if role in ("continuity_baseline", "primary_baseline", "non_regression_companion") else "-")
        print(
            f"  [{tag}] {arm_id:24s} | M50s={tb.get('m50_snd',0):.4f} faith={tbf.get('m50_snd',0) if tbf.get('n') else 0:.4f} "
            f"Off={tb.get('off50_snd',0):.4f} Fr={tb.get('fr100_snd',0):.4f} "
            f"TF1s={tb.get('track_f1_snd',0):.4f}(sw={tb.get('id_switches_snd',0):3d},sw/tp={tb.get('idsw_per_tp_snd_all',0):.3f},k={tb.get('exact_k','-')}) "
            f"dens={tb.get('density_macro',0):.3f}/{tb.get('density_micro',0):.3f}[{tb.get('dens_min',0)},{tb.get('dens_max',0)}] | "
            f"TA8={ar['tier_a_macro_8']:.4f} ded={rd['dedicated_trap_fp']}/{rd['dedicated_trap_tot']} mix_dd={rd['mixed_reverb_dedup_fp']}/{rd['mixed_reverb_dedup_tot']}",
            flush=True,
        )
    print(f"  safety={results_payload['safety_checks']}", flush=True)
    print(f"  gen   ={gen_checks}", flush=True)
    print(f"  cfloor={cont_floor}", flush=True)
    print(f"  sha_ok={sha_ok} ({len(tracked_files)}/{len(tracked_files)}) seal={seal_match} items_ok={items_ok} nonfin={nonfin} leaks=0 recount_mm={recount_info['recount_mismatches']} f1_inv={f1_max_inv_delta} ora_k={ok_collapses}/{ok_checked}", flush=True)
    return 0 if verified else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
