#!/usr/bin/env python3
"""F-010 One-Shot Live Uncached `G06 blind_v6` Evaluator (`R71-Branch-G`, CPU-Only).

Implements `benchmarks/G06/G06_CONTRACT.md v1.2` (`cd8b638b...`) sections 6-8,
`D-E086-3` (`E86-G1..G5`), `D-E087-6`, and `F010_PRE_BLIND_LOCK.md`:
- Sole headline promotion contender (`promotion_eligible=True`): `H1_V74_MERGED`
  (`StereoHarmNetV7Universal(d=256, h=8)`, `h1_v74_d256_best.pt` `eb40b75e...`,
  `h1_v7_model.py` `41ab21a3...`, `h1_v74_decoder.py` `a7dfc73d...`, `tau=35.0` frames).
- Sole official incumbent champion: `arm5_g04_s3b_b2_b1_d15` (`B3`), evaluated live &
  uncached alongside lineage comparators `arm1_b1` (`B1`), `arm2_b2_c1v2_d15` (`B2`), and
  `arm3_g3s2_f3_frame_d15` (`G03-S2`), with `fe_in=None, fe10_in=None, proxy_cache=None`.
- Single-pass `[DIAG-ONLY, NOT SELECTABLE]` ablations (`H1_V74_FULLPOOL_MERGED`,
  `H1_V74_V31DEC_MERGED`, `H1_V74_PASS1_MERGED`, `H1_V74_RAW`, `H1_V74_S3XC2`,
  `H1_V74_D15`, plus `k1` and `s3b` companions) strictly barred from substituting for
  `H1_V74_MERGED` in the promotion verdict.
- Two-phase hermetic execution (`START_PHASE_A` barrier -> sealed `blind_v6_predictions.json`
  & `pre_grade_seal.json` with `targets_opened=False` -> dynamic Phase B LPT work-stealing
  for `4` open-loop oracles + `min_run>=2` + `oracle_k` strictly after pre-grade seal SHA
  verification).
- Strict `5/5` retired blind lockout (`G01..G05`), zero bank/external-corpus reads,
  `21`-event audit guard (`sys.addaudithook` + explicit `os.stat`/`os.lstat` wrapping for
  CPython 3.11), worker audio-only blind restriction, `6`-key GT-free IPC payload (`0` slugs,
  `0` notes), atomic opaque `progress.json` unlinked in `finally`, all-5-JSON in-memory
  `_zero_leak_scan` before writing results (`exit 3` quarantine + mirrored retirement receipt),
  in-process clean-room recount across all `7` core arms, and permanent `0 -> 1` retirement.
- Pure import (`AST top_expr == []`), LF `cr=0`, trailing LF, `0` literal at-signs, `0/34`
  forbidden tokens, `assert __debug__`, CPU-only (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import platform
import posixpath
import queue
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy
from scipy import stats

# ---------------------------------------------------------------------------
# Constants, Cryptographic Pins & Custody Lists
# ---------------------------------------------------------------------------
FS_WAV: float = 8388608.0
BOOT_SEED: int = 20260610
BOOT_B: int = 10000

SOLE_HEADLINE_ARM: str = "H1_V74_MERGED"
INCUMBENT_ARM: str = "arm5_g04_s3b_b2_b1_d15"
FULLPOOL_DIAG_ARM: str = "H1_V74_FULLPOOL_MERGED"

RECOUNT_ARMS: Tuple[str, ...] = (
    "arm1_b1",
    "arm2_b2_c1v2_d15",
    "arm3_g3s2_f3_frame_d15",
    INCUMBENT_ARM,
    SOLE_HEADLINE_ARM,
    FULLPOOL_DIAG_ARM,
    "H1_V74_PASS1_MERGED",
)
PARAMETRIC_PROXY_ARMS: Tuple[str, ...] = (
    "arm1_b1",
    "arm2_b2_c1v2_d15",
    "arm3_g3s2_f3_frame_d15",
    INCUMBENT_ARM,
)
H1_INFER_ARMS: Tuple[str, ...] = (
    "H1_V74_MERGED",
    "H1_V74_FULLPOOL_MERGED",
    "H1_V74_V31DEC_MERGED",
    "H1_V74_PASS1_MERGED",
    "H1_V74_RAW",
    "H1_V74_S3XC2",
    "H1_V74_D15",
)
H1_ZERO_DRIFT_ARMS: Tuple[str, ...] = (
    "H1_V74_FULLPOOL_MERGED",
    "H1_V74_RAW",
    "H1_V74_S3XC2",
    "H1_V74_D15",
)

EXPECTED_PUBLIC_SHAS: Dict[str, str] = {
    # 13/13 Frozen observers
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
    "G05_S1": "76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745",
    "G05_S2": "85d149b14e5cc1abbbf20cd69a3ae001f9c3fd7db26ff665e41b3ab658cf06d5",
    "G05_S3": "3b60ef23e4597f04a9a6457247acfd13cd532837224ed48bd911d6d88bf1cb27",
    # Prior G01..G05 contracts, builders, evaluators, seals & retirements
    "G05_CONTRACT": "74fc4e110aa17d5ee39bc4bc6e497e1f522aa940bdb25ee2cf2a0a272bc95368",
    "G05_POOL_EXPANSION_PLAN": "e8c286e94167c4afb9a339712c83dd7c8bba0aaaa7d3acab7f46804e3974ea61",
    "build_g05_expansion": "c2585cf04f5598218d43c8e43fe84f58fd934b1fb81b09afeadc99861e7c64b1",
    "build_g05_tier_a": "7f1b5d2966580e4ebf8f80a76915902e49ee4ae58b7ba6dbe8bdc8d331a97f77",
    "build_g05_tier_b": "c7ac6d4b829ee2141b8ca5eb04b2828d0628b843163aac066e330c7ec152bd9d",
    "eval_g05_dev": "78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f",
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g03_dev": "c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91",
    "eval_g02_s3b": "47de3c629643e742a8bec5f5bda8211fd53a5b0a6b62b30a395a6011aeb48388",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "g01_adapter": "4eb9b9c255088620827ec3ed29fca6b3640ef3f2206af743974eac506ffd75e5",
    "g01_seal_a": "74c9d40aa8a4b4706b103c8744e4a85bb7cbf40f8c6d1c64fe9904c2fd026727",
    "g01_seal_b": "24427bda4645e8c10097268c15ed224a71dbf78373fb4c522093b595ace5196c",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g02_ret": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g03_ret": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    "g04_ret": "81b2389cc41faf44512fde4145a998ee67ff7d969370aa530aae1488a17b44ac",
    "g05_seal_a": "ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052",
    "g05_seal_b": "a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad",
    "g05_ret": "542f68dc463fd2c9e36fadd115e5edf3d5d798cb24262eebbc3efe6125f64002",
    "f009_lock": "69509fb396ee457214bc30b6cbdaba429dc1ce6cdeb330014f7bd447aeb1a3d9",
    "f009_eval": "630e0566d18f2c362437a5c554757c3cd0f96c695c8c3df773b564e6de10f3f5",
    "f009_report": "68b6f2b3766a4a4fc869575d0b6cbbf79e903272bc50f5d5075b4d84fa9087fb",
    # G06 charter, methodology, Phase 0a/0b/0c & public seals
    "G06_CONTRACT": "cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d",
    "MPS_v1": "be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0",
    "MPS_P8_v1_1": "b4cbf865d65c074cca589d518df64ccba294a5b1e71f51090cae4f1c7554254c",
    "G06_POOL_EXPANSION_PLAN": "37c9c8c702e389a49f2020a436978cd1c2737d0c7f675d9af698ddb809642ee5",
    "build_g06_expansion": "1af8946c0588cb76b525d0b394fae9bc89dc2d6439ca5456bae67f7ae31fc429",
    "build_g06_tier_a": "10e71c272cbd7ef8174a7ca93864166aa1b915f1659c44d6eb71ce129c86fce1",
    "build_g06_tier_b": "e4758e29f4c70c149c7c0abec08bebda06dd9727b5c6a9836276fc4cf5aec9e9",
    "run_g06_s0_funnel": "7d668b5df5fdea5afa818950109ddb4175711a5915da6d9f57956cf1c6be1a1a",
    "G06_S0_REPORT": "a2fff4bc156752efda948d18ea64a1bbc467c0c64f21ad9c6c364b5576c17f68",
    "g02_pitch_audit": "af7eb8436358ada84fef40b8a750667e1b9245c10609e190c3f0d9ae605b0208",
    "g06_s0_b3_events": "430c88d5f722e148ad6c17ad2af80e2619e5dc648e6577db534036c06e15a323",
    "g06_seal_a": "63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945",
    "g06_seal_b": "b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8",
    "g06_expansion_summary_public": "74dd18ec67af4a8d8f1c71e62eb27424a83c9ba37b0f9d63ec9b62b611904c57",
    "g06_ta_dev_manifest": "d555a850dea516883d74e01efd54999cd626952d0c5fa23733eed959e9667e3c",
    "g06_tb_dev_manifest": "153fa6e665dff01d3e6f3c22a9be105880b9278c6ecd580bf7d016eaac1fb5cc",
    "g06_sweep_manifest": "11c179f43d6432c93f122317b939e215fd2cc2996492765070717024652c8db5",
    "g06_phase0b_report": "c2512419ffe2235d98c5b6f64ddc908e89d2b824be7b1d9af8b0cdd1038969c4",
    "eval_g06_dev": "8be2fdb2fb88bc45963354f77210e043cf269f01fb79834f7c3df81e2fe2b353",
    "g06_phase0c_results": "8d283d99e4498f9c5f77bbcc29ea196e7ddb0dc26a61ac527060967157366cd3",
    "g06_phase0c_report": "1dfcf7083246a54d227cc662b49828d23e5fc6e1bdae30e4346948ec1c6cf662",
    # G06 S1/S3a/S3X clustering helpers
    "eval_g06_s1": "b39e2dd778415d9181f5f417ce483ea488372e0441c8c09e10ec7eb443968d68",
    "eval_g06_s3a": "d0ccc1926b96e5c107c1d975fdb674ceaf37f68801f70d5c80cea40007ebe157",
    "g06_s3a_clust_sc": "91da0f67d95937e244cf7124e82db9ba0dd8960561fa3b813919ca73cd9edcc7",
    "eval_g06_s3x": "67606366374fdd3ceb1e2b0be32ac49f744cded0a2785c5ee314cf3b838b276a",
    "g06_s3x_clust": "e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d",
    # H1-v7.4 frozen neural lineage + Exposure #9 certified artifacts
    "stereo_frontend_v31": "f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25",
    "h1_v31_model": "aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d",
    "h1_v5_res2pass_model": "4cfac915c4f878a6a5442094e37d5f462ced3ce042c3b36b99dd2404e3daf52d",
    "eval_g06_h1_v51": "23f32eb714cb303401f1283bfae0c78e8a1ea9b99579d48384364eee72b1e44a",
    "h1_v6_model": "2628f179e07aa35b9ca21e2444f3013e374856345e563f519a65d1bbc8f1cdb6",
    "eval_g06_h1_v6": "214593ee442c8914236bf1d2056c50c3305ae43d7e6db99b5dea9869888733e4",
    "h1_v7_model": "41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41",
    "eval_g06_h1_v7": "1b8dec81021efae3d72777e07784606465c1cfc9a0589ecb5604bbbda6dddf9c",
    "eval_g06_h1_v73": "13fcb14c543a5b58b79ced29141bc263ee426b16f55864b938c49d36489f86b4",
    "h1_v74_decoder": "a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa",
    "h1_v74_ckpt": "eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141",
    "h1_v74_exp35_offline": "4a8447498e2f2a69fdfd9c42a847efb32e80cd54aca99423331093c8821946d1",
    "eval_g06_h1_v74": "baa7e2ef3ef9eabf9b56151edb987aca83a45a0d2baa8ead078b896e18f675b7",
    "h1_v74_results": "ddc7bd70990b91218e550deac8c4c6b25f5e90b76bc916621c901ae5a604b419",
    "h1_v74_predictions": "5b1a04ab5fb359d5faaf70e29a8e0c9198545cf0ee8d17c285aa35b900262772",
    "h1_v74_report": "f07b156b84d32cc7941d8b3fad3c6c125d306f7a5efcc5d51007ece05156af0d",
}

EXPECTED_LIVE_SHAS: Dict[str, str] = {
    "manifest_a": "7ffab07d5e60edd472798418389de3cb88b03ad7e10bdda51e5526b8ff2c5574",
    "manifest_b": "fb26743fea82da436182d484abf8316aa44b95372b2a4577598fde27581ded18",
    "g06_priv_seal_a": "9c400202414a6cb460d56aa0d680fd991cf6c5f85ee368b316aa83e3cd31bcea",
    "g06_priv_seal_b": "0a822bf7cca0d7cdab7e8efc08e084b6b85a7d0d22bceca8926efef62cfddd9a",
}

EXPECTED_DEV_MANIFEST_SHAS: Dict[str, str] = {
    "manifest_a": EXPECTED_PUBLIC_SHAS["g06_ta_dev_manifest"],
    "manifest_b": EXPECTED_PUBLIC_SHAS["g06_tb_dev_manifest"],
}

REQUIRED_31_CONTROLS: Tuple[str, ...] = (
    "M1_08_ctrl_2trk_mod_bed_only",
    "M2_04_ctrl_hold_under_release",
    "M3_02_ctrl_center_pan_timbre",
    "M3_05_ctrl_linked_stack_1trk",
    "M5_01_trap_slapback_mono_180ms",
    "M5_02_trap_slapback_pingpong_375ms",
    "R0_01_scale_05x_3trk_plate",
    "R0_02_scale_20x_3trk_plate",
    "R0_03_trap_plate_rest",
    "R0_04_trap_hall_rest",
    "R0_05_trap_fifth_tube_imd",
    "R0_06_trap_clack_and_tremolo",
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
    "M9_01_ctrl_clean_4trk_wide",
    "M9_02_ctrl_4trk_tightpan",
    "M9_03_ctrl_homorhythmic_noncoll_5th",
    "M9_04_ctrl_copan_amfm_indep_2trk",
    "M9_05_ctrl_2hand_piano_1trk",
    "M9_06_ctrl_rolled_chord_1trk",
    "M9_10_ctrl_wet_fm_bloom_no_oct",
    "M9_12_ctrl_m8_06_shift_p1",
)

R0_06_MULTISHIFT_IDS: Tuple[str, ...] = (
    "R0_06_trap_clack_and_tremolo",
    "M8_07_ctrl_r0_06_multishift_p1",
    "M8_08_ctrl_r0_06_multishift_m2",
)

SWAP_AUDIT_TA_IDS: Tuple[str, ...] = (
    "R0_01_scale_05x_3trk_plate",
    "M3_02_ctrl_center_pan_timbre",
    "M9_01_ctrl_clean_4trk_wide",
    "M9_02_ctrl_4trk_tightpan",
)

EXPECTED_BLIND_COUNTS: Dict[str, int] = {
    "n_ta": 77,
    "n_tb": 36,
    "total_tb_gt": 5913,
    "n_tb_faithful": 24,
    "n_tb_native": 18,
    "n_tb_varispeed": 18,
    "n_tb_short_med_rel": 12,
    "n_tb_tight_pan": 12,
    "n_tb_crisp_atk": 24,
    "n_tb_crisp_rel80": 8,
    "n_tb_sfz_tracks_total": 1,
    "n_controls": 31,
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
    "h1_v74_sole_contender": {
        "architecture": "StereoHarmNetV7Universal(d_model=256, n_heads=8)",
        "n_params": 7642719,
        "ckpt_file": "h1_v74_d256_best.pt",
        "ckpt_sha256": EXPECTED_PUBLIC_SHAS["h1_v74_ckpt"],
        "model_sha256": EXPECTED_PUBLIC_SHAS["h1_v7_model"],
        "decoder_sha256": EXPECTED_PUBLIC_SHAS["h1_v74_decoder"],
        "tau_frames": 35.0,
        "chunk_s": 12.0,
        "use_merge": True,
        "use_v6_slow_body": True,
        "training_regime": "offline_disjoint_sf2_synth_and_custodian_1077_real_corpora_zero_vst3_zero_g06_zero_bank",
    },
    "caching": {"t11_fe_in": None, "t11_fe10_in": None, "t15_proxy_cache": None},
    "causality": {
        "arm5_b3": "causal-tracker-f3kron-plus-clip-d15",
        "H1_V74_MERGED": "noncausal-12s-chunk-neural-2pass-exp35-global-clust",
    },
}

_PRIV_TOK: str = "custodian_" + "private"
WORKER_IPC_KEYS: Tuple[str, ...] = ("audio_abs", "is_long", "key", "scale", "sr", "suite")
PHASE_A2_IPC_KEYS: Tuple[str, ...] = ("audio_abs", "h1_pred_unlabeled", "is_long", "key", "scale", "sr", "suite")
PHASE_B_IPC_KEYS: Tuple[str, ...] = (
    "audio_abs", "clusters", "h1_unlabeled", "is_long", "k_gt", "key",
    "opaque_idx", "run_oracle_k", "scale", "sr", "suite", "want_minrun",
)

FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.walk", "os.fwalk", "os.remove", "os.unlink", "os.rename", "os.replace",
    "os.link", "os.symlink", "os.mkdir", "os.rmdir",
    "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob", "glob.glob/2", "glob.iglob",
)
DIR_ENUM_EVENTS: Set[str] = {
    "os.listdir", "os.scandir", "os.walk", "os.fwalk",
    "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob", "glob.glob/2", "glob.iglob",
}
_OPEN_WRITE_FLAGS: int = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_APPEND", 8)
    | getattr(os, "O_CREAT", 256)
    | getattr(os, "O_TRUNC", 512)
)

_HARD_FORBIDDEN_ALWAYS: Tuple[str, ...] = (
    "general_separator_bank",
    "expansion_bank",
    "expansion_bank_v2",
    "external_eval",
    "build_external_eval",
    "r71_external_corpora",
    "external_corpora",
    "ab-lab",
    "immutable_export",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
    "exclude_hashes",
    "render_handoff",
    "run_song_pipeline",
)

FORBIDDEN_MAIN: Tuple[str, ...] = _HARD_FORBIDDEN_ALWAYS + (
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
    "tier_a_blind_v5",
    "tier_b_blind_v5",
    "blind_eval_g05_v5",
    "blind_v5",
    "blind_eval_s3b",
    _PRIV_TOK + "/g01",
    _PRIV_TOK + "/g02",
    _PRIV_TOK + "/g03",
    _PRIV_TOK + "/g04",
    _PRIV_TOK + "/g05",
    _PRIV_TOK + "/g06/expansion_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

FORBIDDEN_WORKER_EXTRA: Tuple[str, ...] = (
    "arrangement_meta.json",
    "manifest.json",
    "physics_receipt",
    "seal_receipt",
    "private_seal",
    "seal_private",
    "tier_a_g06_blind_seal",
    "tier_b_g06_blind_seal",
    "f010_pre_blind_lock",
    "pre_grade_seal",
    "retirement_receipt",
    "recount_receipt",
    "blind_eval_g06_v6",
    "coordination/board.json",
)

ALLOWED_PUBLIC_RECEIPT_SUFFIXES: Tuple[str, ...] = (
    "/studies/g06_f010_blind_v6/eval_g06_blind_v6.py",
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
    "/studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
    "/studies/g05_s3_clustering_rep/f009_pre_blind_lock.md",
    "/studies/g05_s3_clustering_rep/eval_g05_blind_v5.py",
    "/studies/g05_s3_clustering_rep/f009_report.md",
    "/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",
    "/benchmarks/g06/tier_b_g06_blind_seal_receipt.json",
)

# Exact quoted JSON keys containing `sfz` as intentional public schema tokens (exempted before `sfz` scan)
ALLOWED_SFZ_SCHEMA_KEYS: Tuple[str, ...] = (
    '"arch_1345_no_sfz":',
    '"n_sfz_gt0":',
    '"n_sfz_tracks":',
    '"n_tb_sfz_tracks_total":',
    '"h1_vs_b3_arch_1345_no_sfz_m50_snd":',
    '"h1_vs_b2_arch_1345_no_sfz_m50_snd":',
)

LEAK_STATIC_TOKENS: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "external_eval",
    "r71_external_corpora",
    "key" + "scape",
    "tri" + "lian",
    "omni" + "sphere",
    "dex" + "ed",
    "sur" + "ge",
    "_t" + "al_",
    "ta" + "l-u-no",
    "ta" + "luno",
    "spec" + "trasonics",
    "u-" + "he",
    "vs" + "co",
    "vs" + "co2",
    "sforz" + "ando",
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
    "g06_f010_blind_v6", "blind_eval_g06_v6",
    "tier_a_dev", "tier_b_dev", "tier_a", "tier_b",
    "blind_v6", "g06_blind_v6",
    "g06_blind_v6_predictions_v1",
    "g06_blind_v6_pre_grade_seal_v1",
    "g06_blind_v6_results_v1",
    "g06_blind_v6_recount_receipt_v1",
    "g06_blind_v6_retirement_receipt_v1",
}

NONFINITE_STRINGS: Set[str] = {
    "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
}

_SFZ_PAT: re.Pattern[str] = re.compile(r"(?<![a-z0-9])sfz(?![a-z0-9])")
_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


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
    raw = clean.encode("utf-8")
    if b"\x40" in raw:
        raise ValueError("Literal at-sign detected in emitted UTF-8 payload")
    return raw


def _load_mod_sha_verified(name: str, path: Path, expected_sha: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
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
        "lock": study / "F010_PRE_BLIND_LOCK.md",
        "default_out": study / "blind_eval_g06_v6",
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": br / "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": br / "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_S1": br / "studies/G04_S1_tracker_chassis/g04_s1_observer.py",
        "G04_S2": br / "studies/G04_S2_representation/g04_s2_observer.py",
        "G04_S3": br / "studies/G04_S3_integration/g04_s3_observer.py",
        "G05_S1": br / "studies/G05_S1_envelope_tracker/g05_s1_observer.py",
        "G05_S2": br / "studies/G05_S2_bloom_offset/g05_s2_observer.py",
        "G05_S3": br / "studies/G05_S3_clustering_rep/g05_s3_observer.py",
        "G05_CONTRACT": br / "benchmarks/G05/G05_CONTRACT.md",
        "G05_POOL_EXPANSION_PLAN": br / "benchmarks/G05/G05_POOL_EXPANSION_PLAN.md",
        "build_g05_expansion": br / "benchmarks/G05/build_g05_expansion.py",
        "build_g05_tier_a": br / "benchmarks/G05/build_g05_tier_a.py",
        "build_g05_tier_b": br / "benchmarks/G05/build_g05_tier_b.py",
        "eval_g05_dev": br / "benchmarks/G05/eval_g05_dev.py",
        "eval_g04_dev": br / "benchmarks/G04/eval_g04_dev.py",
        "eval_g03_dev": br / "benchmarks/G03/eval_g03_dev.py",
        "eval_g02_s3b": br / "studies/G02_S3_dense_representation/eval_g02_s3b.py",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
        "g01_adapter": br / "benchmarks/G01/g01_s04_adapter.py",
        "g01_seal_a": br / "benchmarks/G01/tier_a_blind_seal_receipt.json",
        "g01_seal_b": br / "benchmarks/G01/tier_b_seal_receipt.json",
        "g02_seal_a": br / "benchmarks/G02/tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks/G02/tier_b_g02_blind_seal_receipt.json",
        "g02_ret": br / "studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
        "g03_seal_a": br / "benchmarks/G03/tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks/G03/tier_b_g03_blind_seal_receipt.json",
        "g03_ret": br / "studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
        "g04_seal_a": br / "benchmarks/G04/tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks/G04/tier_b_g04_blind_seal_receipt.json",
        "g04_ret": br / "studies/G04_S3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
        "g05_seal_a": br / "benchmarks/G05/tier_a_g05_blind_seal_receipt.json",
        "g05_seal_b": br / "benchmarks/G05/tier_b_g05_blind_seal_receipt.json",
        "g05_ret": br / "studies/G05_S3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
        "f009_lock": br / "studies/G05_S3_clustering_rep/F009_PRE_BLIND_LOCK.md",
        "f009_eval": br / "studies/G05_S3_clustering_rep/eval_g05_blind_v5.py",
        "f009_report": br / "studies/G05_S3_clustering_rep/F009_REPORT.md",
        "G06_CONTRACT": br / "benchmarks/G06/G06_CONTRACT.md",
        "MPS_v1": br / "METHODOLOGY_PERCEPTUAL_SYNTHESIS.md",
        "MPS_P8_v1_1": br / "METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md",
        "G06_POOL_EXPANSION_PLAN": br / "benchmarks/G06/G06_POOL_EXPANSION_PLAN.md",
        "build_g06_expansion": br / "benchmarks/G06/build_g06_expansion.py",
        "build_g06_tier_a": br / "benchmarks/G06/build_g06_tier_a.py",
        "build_g06_tier_b": br / "benchmarks/G06/build_g06_tier_b.py",
        "run_g06_s0_funnel": br / "studies/G06_S0_funnel/run_g06_s0_funnel.py",
        "G06_S0_REPORT": br / "studies/G06_S0_funnel/G06_S0_REPORT.md",
        "g02_pitch_audit": br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json",
        "g06_s0_b3_events": br / "studies/G06_S0_funnel/run_s0_live/g06_s0_b3_events.json",
        "g06_seal_a": br / "benchmarks/G06/tier_a_g06_blind_seal_receipt.json",
        "g06_seal_b": br / "benchmarks/G06/tier_b_g06_blind_seal_receipt.json",
        "g06_expansion_summary_public": br / "benchmarks/G06/g06_expansion_summary_public.json",
        "g06_ta_dev_manifest": br / "benchmarks/G06/tier_a_dev/manifest.json",
        "g06_tb_dev_manifest": br / "benchmarks/G06/tier_b_dev/manifest.json",
        "g06_sweep_manifest": br / "benchmarks/G06/tier_a_dev_reverb_sweep/manifest.json",
        "g06_phase0b_report": br / "benchmarks/G06/G06_PHASE0B_REPORT.md",
        "eval_g06_dev": br / "benchmarks/G06/eval_g06_dev.py",
        "g06_phase0c_results": br / "benchmarks/G06/phase0c_baseline/g06_dev_baseline_results.json",
        "g06_phase0c_report": br / "benchmarks/G06/G06_PHASE0C_REPORT.md",
        "eval_g06_s1": br / "studies/G06_S1_upstream_rep/eval_g06_s1.py",
        "eval_g06_s3a": br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py",
        "g06_s3a_clust_sc": br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py",
        "eval_g06_s3x": br / "studies/G06_S3X_coupled_precision_clust/eval_g06_s3x.py",
        "g06_s3x_clust": br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py",
        "stereo_frontend_v31": br / "studies/G06_H1_v31_clean_bridge/stereo_frontend_v31.py",
        "h1_v31_model": br / "studies/G06_H1_v31_clean_bridge/h1_v31_model.py",
        "h1_v5_res2pass_model": br / "studies/G06_H1_v5_offline_leap/h1_v5_res2pass_model.py",
        "eval_g06_h1_v51": br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py",
        "h1_v6_model": br / "studies/G06_H1_v6_universal_leap/h1_v6_model.py",
        "eval_g06_h1_v6": br / "studies/G06_H1_v6_universal_leap/eval_g06_h1_v6.py",
        "h1_v7_model": br / "studies/G06_H1_v7_real_stems_universal/h1_v7_model.py",
        "eval_g06_h1_v7": br / "studies/G06_H1_v7_real_stems_universal/eval_g06_h1_v7.py",
        "eval_g06_h1_v73": br / "studies/G06_H1_v73_wet_dense_universal/eval_g06_h1_v73.py",
        "h1_v74_decoder": br / "studies/G06_H1_v74_pareto_reconcile/h1_v74_decoder.py",
        "h1_v74_ckpt": br / "studies/G06_H1_v74_pareto_reconcile/h1_v74_d256_best.pt",
        "h1_v74_exp35_offline": br / "studies/G06_H1_v74_pareto_reconcile/v74_exp35_offline_benchmark.json",
        "eval_g06_h1_v74": br / "studies/G06_H1_v74_pareto_reconcile/eval_g06_h1_v74.py",
        "h1_v74_results": br / "studies/G06_H1_v74_pareto_reconcile/run_h1_v74/g06_h1_v74_results.json",
        "h1_v74_predictions": br / "studies/G06_H1_v74_pareto_reconcile/run_h1_v74/g06_h1_v74_predictions.json",
        "h1_v74_report": br / "studies/G06_H1_v74_pareto_reconcile/G06_H1_V74_REPORT.md",
    }


# ---------------------------------------------------------------------------
# Audit Guard (`21` FS events + `os.stat`/`os.lstat` wrap; `D-E086-dir-enum` & `E86-G1`)
# ---------------------------------------------------------------------------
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
    forbidden_tokens: Sequence[str],
    label: str,
    allow_public_receipts: bool = False,
    worker_audio_only_blind: bool = False,
) -> Any:
    toks = tuple(str(t).replace("\\", "/").lower() for t in forbidden_tokens if t)
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES
    hard = _HARD_FORBIDDEN_ALWAYS

    def _block(ev: str, reason: str) -> None:
        _AUDIT_STATE["blocked"] += 1
        if len(_AUDIT_STATE["blocked_events"]) < 50:
            _AUDIT_STATE["blocked_events"].append(f"{label}:{ev}:{reason}")
        raise PermissionError(f"[{label}] Blocked {ev}: {reason}")

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for idx, raw in enumerate(args[:2]):
            if raw is None or isinstance(raw, (int, float, bool)):
                continue
            if ev == "open" and idx == 1 and isinstance(raw, str) and len(raw) <= 5 and set(raw.lower()) <= set("rwxabt+u"):
                continue
            try:
                s = os.fspath(raw)
                if isinstance(s, bytes):
                    s = s.decode("utf-8", errors="replace")
            except TypeError:
                continue
            sl = str(s).replace("\\", "/").lower()
            if not sl:
                continue
            sn = posixpath.normpath(sl)
            has_dotdot = ".." in sl.split("/")
            is_ro_ev = _is_open_ro(ev, args)

            if any(ht in sl for ht in hard):
                _block(ev, "hard_forbidden")

            # Block ALL directory listings/globs inside private/blind roots even in main (`D-E086-dir-enum`)
            if ev in DIR_ENUM_EVENTS and (_PRIV_TOK in sl or "tier_a_blind_v6" in sl or "tier_b_blind_v6" in sl):
                _block(ev, "dir_enum_in_private_or_blind")

            # Block ALL non-read-only writes/deletes/renames inside private/blind roots even in main (`[C-B4]`)
            if (_PRIV_TOK in sl or "tier_a_blind_v6" in sl or "tier_b_blind_v6" in sl) and not is_ro_ev:
                _block(ev, "non_ro_private_or_blind")

            # Block `..` path traversal touching protected receipts or blind/private paths
            if has_dotdot and (_PRIV_TOK in sl or "blind_v6" in sl or any(sn.endswith(sf) for sf in sufs)):
                _block(ev, "dotdot_traversal_protected")

            if allow_public_receipts and (not has_dotdot) and any(sn.endswith(sf) for sf in sufs):
                if _PRIV_TOK in sl:
                    _block(ev, "private_prefix_public_suffix")
                if not is_ro_ev:
                    _block(ev, "non_ro_public_receipt")
                continue

            for tok in toks:
                if tok in sl:
                    _block(ev, f"forbidden_tok:{tok}")

            if worker_audio_only_blind and ("tier_a_blind_v6" in sl or "tier_b_blind_v6" in sl or _PRIV_TOK in sl):
                is_audio = sl.endswith(".wav") or sl.endswith(".npy")
                if not (is_ro_ev and is_audio):
                    _block(ev, "worker_non_audio_blind")

    return _hook


def install_audit_guard(
    forbidden_tokens: Sequence[str],
    label: str,
    allow_public_receipts: bool = False,
    worker_audio_only_blind: bool = False,
) -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(
        forbidden_tokens,
        label=label,
        allow_public_receipts=allow_public_receipts,
        worker_audio_only_blind=worker_audio_only_blind,
    )
    sys.addaudithook(hook)
    # CPython 3.11 does not emit audit events for os.stat / os.lstat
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


# ---------------------------------------------------------------------------
# Comparators, Non-Finite, Audio I/O, Heartbeat & Event Helpers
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


def _int_only(d: Dict[str, Any]) -> Dict[str, int]:
    return {
        str(k): int(v)
        for k, v in d.items()
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool) and "_post_d15" not in str(k)
    }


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


def _get_win32_mem_gb() -> Tuple[Optional[float], Optional[float]]:
    """Return `(avail_phys_gb, avail_commit_gb)` via Win32 `GlobalMemoryStatusEx` (safe fallback)."""
    if sys.platform != "win32":
        return None, None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(ms.ullAvailPhys / 1e9, 3), round(ms.ullAvailPageFile / 1e9, 3)
    except Exception:
        pass
    return None, None


def _score_tb_pitch_and_chord_item(
    gt_snd: Sequence[Dict[str, Any]],
    ev_pri: Sequence[Dict[str, Any]],
    dur_s: float,
    tol_s: float = 0.050,
    hop_s: float = 0.10,
) -> Dict[str, Any]:
    """Post-seal `G06_CONTRACT.md §8.2` & `E88-G1` pitch-confusion + `[21, 108]` frame/chord item stats."""
    gt_88 = [n for n in gt_snd if 21 <= int(n["pitch_midi"]) <= 108]
    ev_88 = [e for e in ev_pri if 21 <= int(e["pitch_midi"]) <= 108]

    # Exact 1-to-1 greedy MIREX onset match (identical to eval_g02_dev.match_mirex_events)
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_88):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        for pi, p in enumerate(ev_88):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don <= tol_s + 1e-9:
                pairs.append((don, gi, pi))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)

    rem_pr = [(float(ev_88[pi]["onset_s"]), int(ev_88[pi]["pitch_midi"])) for pi in range(len(ev_88)) if pi not in up]
    conf = {"exact_snd": len(ug), "pm12": 0, "pm24": 0, "pm7_19": 0, "other_pc": 0, "fn": 0}
    for gi, g in enumerate(gt_88):
        if gi in ug:
            continue
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        near_p = {pp for pon, pp in rem_pr if abs(pon - gon) <= tol_s + 1e-9}
        if (gp - 12) in near_p or (gp + 12) in near_p:
            conf["pm12"] += 1
        elif (gp - 24) in near_p or (gp + 24) in near_p:
            conf["pm24"] += 1
        elif any((gp + d) in near_p for d in (-19, -7, 7, 19)):
            conf["pm7_19"] += 1
        elif near_p:
            conf["other_pc"] += 1
        else:
            conf["fn"] += 1

    # Framewise [21, 108] sets on 100 ms grid (matching Fr100_snd)
    n_fr = max(1, int(math.ceil(float(dur_s) / hop_s)))
    gt_sets: List[Set[int]] = [set() for _ in range(n_fr)]
    pr_sets: List[Set[int]] = [set() for _ in range(n_fr)]
    for g in gt_88:
        gp = int(g["pitch_midi"])
        f0 = max(0, int(math.floor(float(g["onset_s"]) / hop_s)))
        f1 = min(n_fr, int(math.ceil(float(g["offset_s"]) / hop_s)))
        for fi in range(f0, f1):
            gt_sets[fi].add(gp)
    for e in ev_88:
        ep = int(e["pitch_midi"])
        f0 = max(0, int(math.floor(float(e["onset_s"]) / hop_s)))
        f1 = min(n_fr, int(math.ceil(float(e["offset_s"]) / hop_s)))
        for fi in range(f0, f1):
            pr_sets[fi].add(ep)

    s_tp = s_fp = s_fn = o_tp = o_fp = o_fn = 0
    n_act_gt = n_exact_chord = n_exact_chord_pc = 0
    for pr, gt in zip(pr_sets, gt_sets):
        s_tp += len(pr & gt)
        s_fp += len(pr - gt)
        s_fn += len(gt - pr)
        ppc = {p % 12 for p in pr}
        gpc = {g % 12 for g in gt}
        o_tp += len(ppc & gpc)
        o_fp += len(ppc - gpc)
        o_fn += len(gpc - ppc)
        if gt:
            n_act_gt += 1
            if pr == gt:
                n_exact_chord += 1
            if ppc == gpc:
                n_exact_chord_pc += 1
    return {
        "n_gt_88": len(gt_88),
        "n_pred_88": len(ev_88),
        "conf": conf,
        "s_tp": s_tp, "s_fp": s_fp, "s_fn": s_fn,
        "o_tp": o_tp, "o_fp": o_fp, "o_fn": o_fn,
        "n_act_gt": n_act_gt,
        "n_exact_chord": n_exact_chord,
        "n_exact_chord_pc": n_exact_chord_pc,
        "gt_sets": gt_sets,
        "pr_sets": pr_sets,
    }


def _agg_tb_pitch_and_chord_slice(
    items: Sequence[Dict[str, Any]],
    seed: int = 20260621,
    n_shuf: int = 100,
) -> Dict[str, Any]:
    """Aggregate pitch-confusion, `[21, 108]` `oct_f1`, chance-corrected `oct_f1`, and `exact_chord_frame_rate`."""
    if not items:
        return {"n": 0}
    conf = {k: int(sum(int(it["conf"][k]) for it in items)) for k in ("exact_snd", "pm12", "pm24", "pm7_19", "other_pc", "fn")}
    n_gt = int(sum(int(it["n_gt_88"]) for it in items))
    s_tp = int(sum(int(it["s_tp"]) for it in items))
    s_fp = int(sum(int(it["s_fp"]) for it in items))
    s_fn = int(sum(int(it["s_fn"]) for it in items))
    o_tp = int(sum(int(it["o_tp"]) for it in items))
    o_fp = int(sum(int(it["o_fp"]) for it in items))
    o_fn = int(sum(int(it["o_fn"]) for it in items))
    n_act_gt = int(sum(int(it["n_act_gt"]) for it in items))
    n_ec = int(sum(int(it["n_exact_chord"]) for it in items))
    n_ec_pc = int(sum(int(it["n_exact_chord_pc"]) for it in items))

    def _f1(tp: float, fp: float, fn: float) -> float:
        d = 2.0 * tp + fp + fn
        return (2.0 * tp / d) if d > 0.0 else 0.0

    snd_f1 = _f1(s_tp, s_fp, s_fn)
    oct_f1 = _f1(o_tp, o_fp, o_fn)

    # Exact deterministic 12-class random-shuffle baseline matching `E88-G1` (`run_g06_s0_funnel.py`)
    frame_pairs: List[Tuple[Set[int], Set[int], int]] = []
    for it in items:
        for pr, gt in zip(it["pr_sets"], it["gt_sets"]):
            if pr or gt:
                gpc = {g % 12 for g in gt}
                ex_pc = {p % 12 for p in (pr & gt)}
                n_rem = len(pr - gt)
                frame_pairs.append((gpc, ex_pc, n_rem))
    rng = np.random.default_rng(seed)
    sh_f1s: List[float] = []
    for _ in range(n_shuf):
        utp = ufp = ufn = 0
        for gpc, ex_pc, n_rem in frame_pairs:
            if n_rem > 0:
                upc = ex_pc | {int(x) for x in rng.integers(0, 12, size=n_rem)}
            else:
                upc = ex_pc
            utp += len(upc & gpc)
            ufp += len(upc - gpc)
            ufn += len(gpc - upc)
        sh_f1s.append(_f1(utp, ufp, ufn))
    of1_sh = float(np.mean(sh_f1s)) if sh_f1s else 0.0
    oct_f1_cc = (oct_f1 - of1_sh) / max(1.0 - of1_sh, 1e-6)
    return {
        "n": len(items),
        "n_gt_88": n_gt,
        "n_pred_88": int(sum(int(it["n_pred_88"]) for it in items)),
        "exact_snd": conf["exact_snd"],
        "pm12": conf["pm12"],
        "pm24": conf["pm24"],
        "pm7_19": conf["pm7_19"],
        "other_pc": conf["other_pc"],
        "fn": conf["fn"],
        "rates": {k: round(conf[k] / max(n_gt, 1), 4) for k in ("exact_snd", "pm12", "pm24", "pm7_19", "other_pc", "fn")},
        "snd_f1_21_108": round(snd_f1, 4),
        "oct_f1_21_108": round(oct_f1, 4),
        "oct_f1_shuffle_12pc": round(of1_sh, 4),
        "oct_f1_excess": round(oct_f1 - of1_sh, 4),
        "oct_f1_chance_corr": round(oct_f1_cc, 4),
        "exact_chord_frame_rate": round(n_ec / max(n_act_gt, 1), 4),
        "exact_chord_pc_frame_rate": round(n_ec_pc / max(n_act_gt, 1), 4),
        "n_active_gt_frames": n_act_gt,
    }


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
            if "_post_d15" in str(k) or _contains_post_d15_key(v):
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


def _write_progress_atomic(
    prog_p: Path,
    phase: str,
    done_count: int,
    n_items: int,
    active_workers: int,
    t_start: float,
    last_completed_idx: Optional[int],
) -> None:
    """Opaque `E84-G9` + Entry 086b heartbeat (`0` slugs/paths/names/hashes/scores/GT counts)."""
    payload = {
        "phase": str(phase),
        "done_count": int(done_count),
        "n_items": int(n_items),
        "active_workers": int(active_workers),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last_completed_idx": int(last_completed_idx) if last_completed_idx is not None else None,
    }
    raw = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = prog_p.with_suffix(".json.tmp")
    delays = iter((0.025, 0.05, 0.1, 0.2, 0.4, 0.8))
    while True:
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, prog_p)
            return
        except PermissionError as exc:
            dly = next(delays, None)
            if dly is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                break
            time.sleep(dly)
        except OSError:
            break
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass


def _unlink_with_retry(p: Path) -> None:
    for dly in (0.0, 0.05, 0.15, 0.4, 0.8):
        if dly > 0.0:
            time.sleep(dly)
        try:
            if p.exists():
                p.unlink()
            return
        except PermissionError:
            continue
        except OSError:
            return


# ---------------------------------------------------------------------------
# Fail-Closed Seal Check (`E82-G1`/`E86-G1`) & Leak-Scan-Before-Write (All 5 JSONs)
# ---------------------------------------------------------------------------
def _check_seal_unopened(seal_p: Path, is_public: bool) -> Dict[str, Any]:
    doc = load_json_strict(seal_p)
    if not isinstance(doc, dict):
        raise AssertionError(f"Seal {seal_p.name} must be a JSON object")
    if "blind_v6_queries_opened" not in doc or "permanently_retired" not in doc:
        raise AssertionError(f"Missing required keys in {seal_p.name}")
    raw_open = doc["blind_v6_queries_opened"]
    raw_ret = doc["permanently_retired"]
    if isinstance(raw_open, bool) or not isinstance(raw_open, int):
        raise AssertionError(f"blind_v6_queries_opened must be int (not bool) in {seal_p.name}: {raw_open!r}")
    if not isinstance(raw_ret, bool):
        raise AssertionError(f"permanently_retired must be bool in {seal_p.name}: {raw_ret!r}")
    ret_raw = doc.get("retries", 0)
    if isinstance(ret_raw, bool) or not isinstance(ret_raw, int) or ret_raw != 0:
        raise AssertionError(f"retries invalid in {seal_p.name}: {ret_raw!r}")
    if "retired_blind_splits_opened" in doc:
        rb = doc["retired_blind_splits_opened"]
        if isinstance(rb, bool) or not isinstance(rb, int) or rb != 0:
            raise AssertionError(f"retired_blind_splits_opened invalid in {seal_p.name}: {rb!r}")
    for hk in ("file_hashes", "file_sha256"):
        hv = doc.get(hk)
        if hv is not None and not isinstance(hv, (dict, list)):
            raise AssertionError(f"{seal_p.name}: {hk} must be dict or list (E82-G1/E86-G1)")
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
        "ok": bool(raw_open == 0 and raw_ret is False and ret_raw == 0),
        "seed": seed_val,
    }


def _extract_hashes_from_field(hv: Any) -> List[str]:
    out: List[str] = []
    if isinstance(hv, dict):
        for v in hv.values():
            if isinstance(v, str) and len(v) >= 12:
                out.append(v)
    elif isinstance(hv, list):
        for item in hv:
            if isinstance(item, str) and len(item) >= 12:
                out.append(item)
            elif isinstance(item, dict):
                for v in item.values():
                    if isinstance(v, str) and len(v) >= 12:
                        out.append(v)
    return out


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
        if "\x40" in txt:
            hits.append({"file": fname, "kind": "literal_at_sign", "token_sha8": sha256_bytes(b"\x40")[:8]})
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
# Caller Guards (`B3` quadruple + `H1_V74` verified loader)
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


def _load_h1_v74_model_cpu(br: Path) -> Tuple[Any, Any, Any, Any]:
    import torch
    torch.set_num_threads(1)
    v74_dir = br / "studies/G06_H1_v74_pareto_reconcile"
    v7_dir = br / "studies/G06_H1_v7_real_stems_universal"
    v6_dir = br / "studies/G06_H1_v6_universal_leap"
    v5_dir = br / "studies/G06_H1_v5_offline_leap"
    v31_dir = br / "studies/G06_H1_v31_clean_bridge"
    for d in (str(v74_dir), str(v7_dir), str(v6_dir), str(v5_dir), str(v31_dir)):
        if d not in sys.path:
            sys.path.insert(0, d)
    _load_mod_sha_verified("stereo_frontend_v31", v31_dir / "stereo_frontend_v31.py", EXPECTED_PUBLIC_SHAS["stereo_frontend_v31"])
    _load_mod_sha_verified("h1_v31_model", v31_dir / "h1_v31_model.py", EXPECTED_PUBLIC_SHAS["h1_v31_model"])
    _load_mod_sha_verified("h1_v5_res2pass_model", v5_dir / "h1_v5_res2pass_model.py", EXPECTED_PUBLIC_SHAS["h1_v5_res2pass_model"])
    m6_mod = _load_mod_sha_verified("h1_v6_model", v6_dir / "h1_v6_model.py", EXPECTED_PUBLIC_SHAS["h1_v6_model"])
    m7_mod = _load_mod_sha_verified("h1_v7_model", v7_dir / "h1_v7_model.py", EXPECTED_PUBLIC_SHAS["h1_v7_model"])
    dec_mod = _load_mod_sha_verified("h1_v74_decoder", v74_dir / "h1_v74_decoder.py", EXPECTED_PUBLIC_SHAS["h1_v74_decoder"])
    ckpt_p = v74_dir / "h1_v74_d256_best.pt"
    if sha256_file(ckpt_p) != EXPECTED_PUBLIC_SHAS["h1_v74_ckpt"]:
        raise RuntimeError("h1_v74_d256_best.pt SHA mismatch!")
    sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    model = m7_mod.StereoHarmNetV7Universal(
        d_model=int(sd.get("d_model", 256)),
        n_heads=int(sd.get("n_heads", 8)),
    ).to(torch.device("cpu")).eval()
    model.load_state_dict(sd["model_state"])
    return m6_mod, m7_mod, dec_mod, model


# ---------------------------------------------------------------------------
# Pre-Registered `F-010` Gates & Gap-Free 4-Branch Verdict (`G06 §8.2`)
# ---------------------------------------------------------------------------
def mixed_reverb_s5_pass_f010(cand_fp: int, inc_fp: int) -> Tuple[bool, int]:
    cap = max(1, int(inc_fp) // 4)
    return bool(int(cand_fp) <= cap), cap


def r0_06_trem_s5_pass(cand_trem: int, inc_trem: int) -> Tuple[bool, int]:
    cap = max(3, int(inc_trem) + 1)
    return bool(int(cand_trem) <= cap), cap


def evaluate_f010_gates(
    a1: Dict[str, Any],
    a2: Dict[str, Any],
    a3: Dict[str, Any],
    a5: Dict[str, Any],
    cand: Dict[str, Any],
    all_key: str,
    ora_scale_inv: Dict[str, Any],
    f1_max_inv_delta: float,
    max_clust_note_drift: float,
    swap_inv_h1: Dict[str, Any],
    digital_silence_ev: int,
    ok_d15_collapses: int,
    ok_d15_checked: int,
    ok_s3x_collapses: int,
    ok_s3x_checked: int,
    h1_k1_collapses: int,
    confirmatory_test: Dict[str, Any],
    s1_prelim: bool,
    dev_smoke: bool = False,
) -> Tuple[Dict[str, bool], Dict[str, Any], Dict[str, bool], Dict[str, bool], bool, str, Dict[str, Any]]:
    """Evaluate `S1..S5`, non-dominated `G1..G6`, sanity floor `C1..C6`, & 4-branch `F-010` verdict."""
    s1_all = a1["tier_b_slices"].get(all_key, {})
    s2_all = a2["tier_b_slices"].get(all_key, {})
    s3_all = a3["tier_b_slices"].get(all_key, {})
    s5_all = a5["tier_b_slices"].get(all_key, {})
    sc_all = cand["tier_b_slices"].get(all_key, {})
    s1_f = a1["tier_b_slices"].get("faithful_mixes", {})
    s5_f = a5["tier_b_slices"].get("faithful_mixes", {})
    sc_f = cand["tier_b_slices"].get("faithful_mixes", {})

    # S2: R0 scale invariance (H1 + oracles) + L<->R channel swap invariance + 4/4 digital silence
    r0 = cand.get("r0_scale_inv_g06", {})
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
    min_sw_chk = 1 if dev_smoke else 40
    swap_ok = bool(
        int(swap_inv_h1.get("n_checked", 0)) >= min_sw_chk
        and float(swap_inv_h1.get("max_note_diff", 999.0)) == 0.0
        and float(swap_inv_h1.get("min_clust_ari", 0.0)) >= 1.0 - 1e-12
    )
    dig_ok = bool(int(digital_silence_ev) == 0)
    s2_ok = bool(r0_ok and ora_ok and swap_ok and dig_ok)

    # S3: F1 invariance (`0.0`), zero clustering note drift (`0.0`), and `E105-R1`
    sh_c = int(cand["short_lt_40ms_events"])
    sh_5 = int(a5["short_lt_40ms_events"])
    s3_ok = bool(
        float(f1_max_inv_delta) == 0.0
        and float(max_clust_note_drift) == 0.0
        and int(cand["same_pitch_overlaps"]) == 0
        and int(cand["nonpos_dur_events"]) == 0
        and int(cand["short_lt_40ms_non_eof"]) == 0
        and sh_c <= max(2, sh_5 + 1)
    )

    # S4: zero oracle_k collapse (D15 & S3X-C2 on H1 notes, >=36 live) + bounded H1 k=1 collapse (<= 2)
    min_ok_chk = 1 if dev_smoke else 36
    s4_ok = bool(
        int(ok_d15_collapses) == 0 and int(ok_d15_checked) >= min_ok_chk
        and int(ok_s3x_collapses) == 0 and int(ok_s3x_checked) >= min_ok_chk
        and int(h1_k1_collapses) <= 2
    )

    # S5 (`13` calibrated gating clauses + transparent non-gating companion flags)
    rdc = cand["tier_a_rest_decoupled"]
    rd5 = a5["tier_a_rest_decoupled"]
    ded_tot_ok = bool(int(rdc["dedicated_trap_tot"]) == int(rd5["dedicated_trap_tot"]) and int(rdc["dedicated_trap_tot"]) > 0)
    mix_tot_ok = bool(int(rdc["mixed_reverb_dedup_tot"]) == int(rd5["mixed_reverb_dedup_tot"]) and int(rdc["mixed_reverb_dedup_tot"]) > 0)
    ded_ok = bool(ded_tot_ok and int(rdc["dedicated_trap_fp"]) == 0)
    mix_pass, mix_cap = mixed_reverb_s5_pass_f010(int(rdc["mixed_reverb_dedup_fp"]), int(rd5["mixed_reverb_dedup_fp"]))
    mix_ok = bool(mix_tot_ok and mix_pass)

    rest_regs: List[Dict[str, Any]] = []
    for eid in sorted(rdc.get("per_item", {}).keys()):
        cfp = int(rdc["per_item"][eid]["fp"])
        bfp = int(rd5.get("per_item", {}).get(eid, {}).get("fp", 0))
        if cfp > bfp:
            rest_regs.append({"excerpt_id": eid, "rest_class": rdc["per_item"][eid]["rest_class"], "cand_fp": cfp, "b3_fp": bfp})

    tac = {r["excerpt_id"]: r for r in cand["tier_a_per_item"]}
    ta5 = {r["excerpt_id"]: r for r in a5["tier_a_per_item"]}

    def _ex(tmap: Dict[str, Any], cid: str, key: str, default: int) -> int:
        if cid not in tmap:
            return default if dev_smoke else -999
        return int(tmap[cid].get("extra", {}).get(key, default if dev_smoke else -999))

    m6_07 = _ex(tac, "M6_07_ctrl_bright_single_no_oct", "oct_halluc_ev", 0)
    m6_08 = _ex(tac, "M6_08_ctrl_solo_then_chord_no_oct", "oct_halluc_ev", 0)
    m7_08 = _ex(tac, "M7_08_ctrl_single_pluck_no_oct_async", "oct_halluc_ev", 0)
    oct_ok = bool(m6_07 == 0 and m6_08 == 0 and m7_08 == 0)

    m7_06_sp = _ex(tac, "M7_06_ctrl_staccato_restrike_no_merge", "same_pitch_ev", 6)
    m7_06_tp = _ex(tac, "M7_06_ctrl_staccato_restrike_no_merge", "m50_tp", 6)
    m7_06_ok = bool(m7_06_sp >= 5 and m7_06_tp >= 5)

    msc = cand["r0_06_multishift"]
    ms5 = a5["r0_06_multishift"]
    ms_complete = bool(len(msc.get("shifts", {})) == 3 and len(ms5.get("shifts", {})) == 3)
    cc, c5 = int(msc.get("max_clack_ev", 999)), int(ms5.get("max_clack_ev", 0))
    c_cap = max(1, c5 + 1)
    r06_clack_ok = bool(ms_complete and cc <= c_cap)
    tc, t5 = int(msc.get("max_trem_ev", 999)), int(ms5.get("max_trem_ev", 0))
    t_pass, t_cap = r0_06_trem_s5_pass(tc, t5)
    r06_trem_ok = bool(ms_complete and t_pass)

    m305_c = int(tac["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in tac else (1 if dev_smoke else 999)
    m305_5 = int(ta5["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) if "M3_05_ctrl_linked_stack_1trk" in ta5 else (1 if dev_smoke else 0)
    m305_ok = bool(m305_c <= max(1, m305_5))

    r805_c = tac.get("M8_05_ctrl_vibrato_no_chatter_cross")
    r805_5 = ta5.get("M8_05_ctrl_vibrato_no_chatter_cross")
    if r805_c is not None and r805_5 is not None:
        g805_sc = int(r805_c["same_pitch_gaps_le_200ms_same_trk"])
        g805_cc = int(r805_c["same_pitch_gaps_le_200ms_cross_trk"])
        g805_s5 = int(r805_5["same_pitch_gaps_le_200ms_same_trk"])
        g805_c5 = int(r805_5["same_pitch_gaps_le_200ms_cross_trk"])
        np805_c = int(r805_c["n_pred"])
        np805_5 = int(r805_5["n_pred"])
        ng805 = int(r805_5["n_gt"])
        m805_ok = bool(g805_sc <= max(1, g805_s5) and g805_cc <= max(1, g805_c5) and np805_c <= max(np805_5 + 1, ng805 + 2))
    else:
        g805_sc = g805_cc = g805_s5 = g805_c5 = np805_c = np805_5 = ng805 = 0
        m805_ok = bool(dev_smoke)

    # Dry FM bloom pair: max(M8_06, M9_12)
    r806_c, r806_5 = tac.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct"), ta5.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct")
    r912_c, r912_5 = tac.get("M9_12_ctrl_m8_06_shift_p1"), ta5.get("M9_12_ctrl_m8_06_shift_p1")
    if r806_c is not None and r806_5 is not None and r912_c is not None and r912_5 is not None:
        b806_c = int(r806_c["extra"]["oct_halluc_ev"]) + int(r806_c["extra"]["twelfth_halluc_ev"])
        b806_5 = int(r806_5["extra"]["oct_halluc_ev"]) + int(r806_5["extra"]["twelfth_halluc_ev"])
        b912_c = int(r912_c["extra"]["oct_halluc_ev"]) + int(r912_c["extra"]["twelfth_halluc_ev"])
        b912_5 = int(r912_5["extra"]["oct_halluc_ev"]) + int(r912_5["extra"]["twelfth_halluc_ev"])
        bpair_c, bpair_5 = max(b806_c, b912_c), max(b806_5, b912_5)
        b806_m50_c, b912_m50_c = float(r806_c["m50"]), float(r912_c["m50"])
        b806_m50_5, b912_m50_5 = float(r806_5["m50"]), float(r912_5["m50"])
        bloom_pair_ok = bool(
            bpair_c <= 2 and bpair_c <= bpair_5
            and _ge_d(b806_m50_c, 0.7000) and _ge_d(b912_m50_c, 0.7000)
        )
    else:
        b806_c = b806_5 = b912_c = b912_5 = bpair_c = bpair_5 = 0
        b806_m50_c = b912_m50_c = b806_m50_5 = b912_m50_5 = 0.0
        bloom_pair_ok = bool(dev_smoke)

    # Wet FM bloom (`M9_10`)
    r910_c, r910_5 = tac.get("M9_10_ctrl_wet_fm_bloom_no_oct"), ta5.get("M9_10_ctrl_wet_fm_bloom_no_oct")
    if r910_c is not None and r910_5 is not None:
        b910_c = int(r910_c["extra"]["oct_halluc_ev"]) + int(r910_c["extra"]["twelfth_halluc_ev"])
        b910_5 = int(r910_5["extra"]["oct_halluc_ev"]) + int(r910_5["extra"]["twelfth_halluc_ev"])
        m910_ok = bool(b910_c <= 2 and b910_c <= b910_5)
    else:
        b910_c = b910_5 = 0
        m910_ok = bool(dev_smoke)

    # M8_09 simultaneous octave doubling (non-vacuous k_hat == 2 per `G06_CONTRACT.md §6`)
    r809_c, r809_5 = tac.get("M8_09_ctrl_2trk_simul_oct_double"), ta5.get("M8_09_ctrl_2trk_simul_oct_double")
    if r809_c is not None and r809_5 is not None:
        u_recc = float(r809_c["extra"]["upper_oct_rec"])
        u_rec5 = float(r809_5["extra"]["upper_oct_rec"])
        k809_c, k809_5 = int(r809_c["k_hat"]), int(r809_5["k_hat"])
        off809_c, off809_5 = float(r809_c.get("off50", 0.0)), float(r809_5.get("off50", 0.0))
        m809_ok = bool(_ge_d(u_recc, 1.0000) and k809_c == 2)
    else:
        u_recc = u_rec5 = off809_c = off809_5 = 0.0
        k809_c = k809_5 = 0
        m809_ok = bool(dev_smoke)

    # M9_06 rolled chord single-track control (strict non-B3-coupled k_hat == 1 per `G06_CONTRACT.md §6`)
    r906_c, r906_5 = tac.get("M9_06_ctrl_rolled_chord_1trk"), ta5.get("M9_06_ctrl_rolled_chord_1trk")
    if r906_c is not None and r906_5 is not None:
        k906_c, k906_5 = int(r906_c["k_hat"]), int(r906_5["k_hat"])
        m906_m50_c = float(r906_c["m50"])
        m906_ok = bool(k906_c == 1 and _ge_d(m906_m50_c, 0.7000))
    else:
        k906_c = k906_5 = 0
        m906_m50_c = 0.0
        m906_ok = bool(dev_smoke)

    # Density bounds anchored to incumbent B3 (`a5`), `0.30` lower bound aligned to G06 dev (`B3 0.329`, `H1 0.3319`)
    dens_min_lo = round(min(0.30, float(s5_all["dens_min"]) - 0.05), 3) if s5_all.get("n", 0) else 0.30
    dens_max_hi = round(max(1.85, float(s5_all["dens_max"]) + 0.15), 3) if s5_all.get("n", 0) else 1.85
    dm_mac = float(sc_all.get("density_macro", 0.0))
    dm_mic = float(sc_all.get("density_micro", 0.0))
    d_min = float(sc_all.get("dens_min", 0.0))
    d_max = float(sc_all.get("dens_max", 0.0))
    dens_ok = bool(
        _ge_d(dm_mac, 0.45) and _le_d(dm_mac, 1.40)
        and _ge_d(dm_mic, 0.40) and _le_d(dm_mic, 1.40)
        and _ge_d(d_min, dens_min_lo) and _le_d(d_max, dens_max_hi)
    ) if sc_all.get("n", 0) else bool(dev_smoke)

    # Transparent non-gating companion scalars
    m7_10_c = _ex(tac, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m7_10_5 = _ex(ta5, "M7_10_ctrl_perc_bleed_sparse", "fp_ev", 0)
    m1_08_c = _ex(tac, "M1_08_ctrl_2trk_mod_bed_only", "fp_ev", 0)
    m1_08_5 = _ex(ta5, "M1_08_ctrl_2trk_mod_bed_only", "fp_ev", 0)
    k901_c = int(tac["M9_01_ctrl_clean_4trk_wide"]["k_hat"]) if "M9_01_ctrl_clean_4trk_wide" in tac else 0
    k902_c = int(tac["M9_02_ctrl_4trk_tightpan"]["k_hat"]) if "M9_02_ctrl_4trk_tightpan" in tac else 0
    k903_c = int(tac["M9_03_ctrl_homorhythmic_noncoll_5th"]["k_hat"]) if "M9_03_ctrl_homorhythmic_noncoll_5th" in tac else 0
    k904_c = int(tac["M9_04_ctrl_copan_amfm_indep_2trk"]["k_hat"]) if "M9_04_ctrl_copan_amfm_indep_2trk" in tac else 0
    k905_c = int(tac["M9_05_ctrl_2hand_piano_1trk"]["k_hat"]) if "M9_05_ctrl_2hand_piano_1trk" in tac else 0
    m911_sub_rec = float(tac["M9_11_sub_a0_bass"]["extra"]["sub_a0_rec"]) if "M9_11_sub_a0_bass" in tac else 0.0

    gating_clauses: Dict[str, bool] = {
        "dedicated_trap_ok": ded_ok,
        "mixed_reverb_ok": mix_ok,
        "oct_controls_ok": oct_ok,
        "m7_06_ok": m7_06_ok,
        "r0_06_multishift_clack_ok": r06_clack_ok,
        "r0_06_multishift_trem_ok": r06_trem_ok,
        "m3_05_ok": m305_ok,
        "m8_05_vibrato_no_chatter_ok": m805_ok,
        "m8_06_m9_12_fm_bloom_ok": bloom_pair_ok,
        "m9_10_wet_bloom_ok": m910_ok,
        "m8_09_upper_oct_rec_ok": m809_ok,
        "m9_06_rolled_chord_ok": m906_ok,
        "density_ok": dens_ok,
    }
    companion_flags: Dict[str, bool] = {
        "mixed_reverb_abs_zero": bool(int(rdc["mixed_reverb_dedup_fp"]) == 0),
        "m7_06_exact_6_of_6": bool(m7_06_sp == 6 and m7_06_tp == 6),
        "r0_06_multishift_trem_le_b3": bool(ms_complete and tc <= t5),
        "bloom_pair_abs_zero": bool(bpair_c == 0),
        "m9_10_abs_zero": bool(b910_c == 0),
        "m8_09_k_hat_eq_2": bool(k809_c == 2),
        "m9_01_k_hat_eq_4": bool(k901_c == 4),
        "m9_02_k_hat_ge_3": bool(k902_c >= 3),
        "m9_03_k_hat_eq_2": bool(k903_c == 2),
        "m9_05_2hand_k_hat_eq_1": bool(k905_c == 1),
        "m9_06_k_hat_eq_1": bool(k906_c == 1),
        "m7_10_fp_le_b3": bool(m7_10_c <= m7_10_5),
        "m1_08_abs_zero_fp": bool(m1_08_c == 0),
        "h1_k1_collapse_zero": bool(int(h1_k1_collapses) == 0),
    }
    s5_ok = bool(all(gating_clauses.values()))
    s5_detail: Dict[str, Any] = {
        "gating_clauses": gating_clauses,
        "n_gating_clauses": len(gating_clauses),
        "n_gating_pass": int(sum(1 for v in gating_clauses.values() if v)),
        "companion_flags": companion_flags,
        "scalars": {
            "mixed_reverb_cap": mix_cap,
            "mixed_reverb_cand_dedup_fp": int(rdc["mixed_reverb_dedup_fp"]),
            "mixed_reverb_b3_dedup_fp": int(rd5["mixed_reverb_dedup_fp"]),
            "rest_per_item_regressions": rest_regs,
            "m6_07_oct": m6_07, "m6_08_oct": m6_08, "m7_08_oct": m7_08,
            "m7_06_same_pitch_ev": m7_06_sp, "m7_06_m50_tp": m7_06_tp,
            "m7_10_cand_fp": m7_10_c, "m7_10_b3_fp": m7_10_5,
            "m1_08_cand_fp": m1_08_c, "m1_08_b3_fp": m1_08_5,
            "r0_06_ms_max_clack_cand": cc, "r0_06_ms_max_clack_b3": c5, "r0_06_ms_clack_cap": c_cap,
            "r0_06_ms_max_trem_cand": tc, "r0_06_ms_max_trem_b3": t5, "r0_06_ms_trem_cap": t_cap,
            "m3_05_cand_k_hat": m305_c, "m3_05_b3_k_hat": m305_5,
            "m8_05_same_cand": g805_sc, "m8_05_cross_cand": g805_cc, "m8_05_same_b3": g805_s5, "m8_05_cross_b3": g805_c5,
            "m8_05_n_pred_cand": np805_c, "m8_05_n_pred_b3": np805_5, "m8_05_n_gt": ng805,
            "m8_06_sum_cand": b806_c, "m8_06_sum_b3": b806_5, "m8_06_m50_cand": b806_m50_c, "m8_06_m50_b3": b806_m50_5,
            "m9_12_sum_cand": b912_c, "m9_12_sum_b3": b912_5, "m9_12_m50_cand": b912_m50_c, "m9_12_m50_b3": b912_m50_5,
            "bloom_pair_max_cand": bpair_c, "bloom_pair_max_b3": bpair_5,
            "m9_10_sum_cand": b910_c, "m9_10_sum_b3": b910_5,
            "m8_09_upper_oct_rec_cand": u_recc, "m8_09_upper_oct_rec_b3": u_rec5,
            "m8_09_k_hat_cand": k809_c, "m8_09_k_hat_b3": k809_5,
            "m8_09_off50_cand": off809_c, "m8_09_off50_b3": off809_5,
            "m9_01_k_hat_cand": k901_c, "m9_02_k_hat_cand": k902_c, "m9_03_k_hat_cand": k903_c,
            "m9_04_k_hat_cand": k904_c, "m9_05_k_hat_cand": k905_c,
            "m9_06_k_hat_cand": k906_c, "m9_06_k_hat_b3": k906_5, "m9_06_m50_cand": m906_m50_c,
            "m9_11_sub_a0_rec_cand": m911_sub_rec,
        },
    }

    safety_checks: Dict[str, bool] = {
        "S1_custody_and_integrity": bool(s1_prelim),
        "S2_scale_swap_silence_oracle_inv": s2_ok,
        "S3_invariance_overlap_dur": s3_ok,
        "S4_zero_collapse": s4_ok,
        "S5_controls_traps_density": s5_ok,
    }

    # Non-dominated Generalization Gates G1..G6 (`H1_V74_MERGED` vs Incumbent `B3`; strictly ONE confirmatory test!)
    btc = cand["tier_a_by_tier"]
    bt5 = a5["tier_a_by_tier"]
    m5_c = float(btc.get("M5", {}).get("m50", 1.0 if dev_smoke else 0.0))
    m6_c, m6_5 = float(btc.get("M6", {}).get("m50", 0.0)), float(bt5.get("M6", {}).get("m50", 0.0))
    m7_c, m7_5 = float(btc.get("M7", {}).get("m50", 0.0)), float(bt5.get("M7", {}).get("m50", 0.0))
    m8_c, m8_5 = float(btc.get("M8", {}).get("m50", 0.0)), float(bt5.get("M8", {}).get("m50", 0.0))
    m9_c, m9_5 = float(btc.get("M9", {}).get("m50", 0.0)), float(bt5.get("M9", {}).get("m50", 0.0))

    has_f = bool(sc_f.get("n", 0) > 0 and s5_f.get("n", 0) > 0)
    conf_p1 = float(confirmatory_test.get("p1_gt", 1.0))
    conf_md4 = float(confirmatory_test.get("mean_diff_4dp", 0.0))
    conf_sig = bool(math.isfinite(conf_p1) and conf_p1 < 0.05)
    tp50_delta = int(sc_all.get("total_tp50_snd", 0)) - int(s5_all.get("total_tp50_snd", 0))
    dmr = round(float(sc_all.get("micro_r_snd", 0.0)) - float(s5_all.get("micro_r_snd", 0.0)), 4)

    deg_ari_c = float(sc_all["deg_ari_excl"]) if sc_all.get("deg_ari_excl") is not None else float(sc_all.get("ari_snd", 0.0))
    deg_ari_5 = float(s5_all["deg_ari_excl"]) if s5_all.get("deg_ari_excl") is not None else float(s5_all.get("ari_snd", 0.0))

    gen_checks: Dict[str, bool] = {
        "G1_confirmatory_all36_m50_snd": bool(
            conf_sig and _ge_d(conf_md4, 0.0250) and tp50_delta > 0 and _ge_d(dmr, 0.0100)
        ),
        "G2_faithful24_m50_snd": bool(_ge_d(sc_f["m50_snd"], s5_f["m50_snd"], 0.0250)) if has_f else bool(dev_smoke),
        "G3_off50_snd": bool(_ge_d(sc_all["off50_snd"], s5_all["off50_snd"], 0.0200)),
        "G4_fr100_snd": bool(
            _ge_d(sc_all["fr100_snd"], s5_all["fr100_snd"], 0.0100)
            and _ge_d(sc_all["fr100_snd"], s2_all["fr100_snd"], 0.0000)
            and _ge_d(sc_all["fr100_snd"], s3_all["fr100_snd"], 0.0000)
        ),
        "G5_track_f1_and_ari_snd": bool(
            _ge_d(sc_all["track_f1_snd"], s5_all["track_f1_snd"], 0.0200)
            and _ge_d(sc_all["track_f1_snd"], s2_all["track_f1_snd"], 0.0000)
            and _ge_d(sc_all["track_f1_snd"], s3_all["track_f1_snd"], 0.0000)
            and _ge_d(deg_ari_c, deg_ari_5, 0.0200)
        ),
        "G6_ta10_and_tier_floors": bool(
            _ge_d(cand["tier_a_macro_10"], a5["tier_a_macro_10"], 0.0200)
            and _ge_d(m5_c, 0.5000)
            and _ge_d(m6_c, m6_5, -0.0150)
            and _ge_d(m7_c, m7_5, -0.0100)
            and _ge_d(m8_c, m8_5, 0.0100)
            and _ge_d(m9_c, m9_5, 0.0100)
        ),
    }

    # Separate Sanity Continuity Audit (`>= B1` & `beat_archived >= B2, G03-S2`; `G06 §8.2`)
    cf_faith = bool(_ge_d(sc_f["m50_snd"], s1_f["m50_snd"], 0.0000)) if (has_f and s1_f.get("n", 0) > 0) else bool(dev_smoke)
    cont_floor: Dict[str, bool] = {
        "C1_m50_ge_b1": _ge_d(sc_all["m50_snd"], s1_all["m50_snd"], 0.0000),
        "C2_faithful_ge_b1": cf_faith,
        "C3_off50_ge_b1": _ge_d(sc_all["off50_snd"], s1_all["off50_snd"], 0.0000),
        "C4_fr100_ge_b1": _ge_d(sc_all["fr100_snd"], s1_all["fr100_snd"], 0.0000),
        "C5_track_f1_ge_b1": _ge_d(sc_all["track_f1_snd"], s1_all["track_f1_snd"], 0.0000),
        "C6_ta10_ge_b1": _ge_d(cand["tier_a_macro_10"], a1["tier_a_macro_10"], 0.0000),
    }
    beat_archived = bool(
        _ge_d(sc_all["m50_snd"], s2_all["m50_snd"], 0.0000)
        and _ge_d(sc_all["m50_snd"], s3_all["m50_snd"], 0.0000)
    )
    faithful_nonreg = bool(_ge_d(sc_f["m50_snd"], s5_f["m50_snd"], 0.0000)) if has_f else bool(dev_smoke)

    verdict = compute_f010_verdict(
        safety_checks, gen_checks, cont_floor, beat_archived,
        conf_sig=conf_sig, conf_md4=conf_md4, tp50_delta=tp50_delta,
        faithful_nonreg=faithful_nonreg,
        s5_all=s5_all, sc_all=sc_all,
        deg_ari_5=deg_ari_5, deg_ari_c=deg_ari_c,
        ta10_5=float(a5["tier_a_macro_10"]), ta10_c=float(cand["tier_a_macro_10"]),
        m5_c=m5_c,
    )
    dens_bounds = {"macro": [0.45, 1.40], "micro": [0.40, 1.40], "dens_min_lo": dens_min_lo, "dens_max_hi": dens_max_hi}
    return safety_checks, s5_detail, gen_checks, cont_floor, beat_archived, verdict, dens_bounds


def compute_f010_verdict(
    sc: Dict[str, bool],
    gc: Dict[str, bool],
    cf: Dict[str, bool],
    beat_archived: bool,
    conf_sig: bool,
    conf_md4: float,
    tp50_delta: int,
    faithful_nonreg: bool,
    s5_all: Dict[str, Any],
    sc_all: Dict[str, Any],
    deg_ari_5: float,
    deg_ari_c: float,
    ta10_5: float,
    ta10_c: float,
    m5_c: float = 1.0,
) -> str:
    if not all(sc.values()):
        return "FAIL (keep B3)"
    if all(gc.values()) and all(cf.values()) and beat_archived:
        return "PASS (promote B4)"
    if (
        bool(conf_sig)
        and _ge_d(conf_md4, 0.0100)
        and int(tp50_delta) > 0
        and bool(faithful_nonreg)
        and _ge_d(sc_all["off50_snd"], s5_all["off50_snd"], 0.0000)
        and _ge_d(sc_all["fr100_snd"], s5_all["fr100_snd"], -0.0050)
        and _ge_d(sc_all["track_f1_snd"], s5_all["track_f1_snd"], 0.0000)
        and _ge_d(deg_ari_c, deg_ari_5, 0.0000)
        and _ge_d(ta10_c, ta10_5, 0.0000)
        and _ge_d(m5_c, 0.5000)
        and all(cf.values())
        and bool(beat_archived)
    ):
        return "PARTIAL (promote B4)"
    if (
        _ge_d(conf_md4, 0.0000)
        and int(tp50_delta) >= 0
        and bool(cf["C1_m50_ge_b1"])
        and bool(cf["C5_track_f1_ge_b1"])
    ):
        return "PARTIAL (keep B3)"
    return "FAIL (keep B3)"


# ---------------------------------------------------------------------------
# In-Process Clean-Room Recount (`G06_CONTRACT.md §8.1(10)`)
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
    ev_g06: Any,
    ev_g04: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
    g03_s2_m: Any,
) -> Dict[str, Any]:
    """Independently re-read predictions & GT from disk and recount ALL 7 core arms + S/G/C/verdict."""
    preds_disk = load_json_strict(pred_path)["predictions"]
    ma = load_json_strict(ta_man_p)
    ta_by_eid = {str(r["excerpt_id"]): r for r in ma["records"]}

    tb_gt_cache: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]] = {}
    for key in sorted(tb_pub.keys()):
        slug = tb_slug_map[key]
        am = load_json_strict(tb_dir / "arrangements" / slug / "arrangement_meta.json")
        gt_raw = list(am["notes"])
        gt_snd = ev_g06._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)
        tb_gt_cache[key] = (gt_raw, gt_snd, float(am["duration_s"]))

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
        deg_ari_l: List[float] = []
        tp50_sum = 0
        n_gt_sum = 0
        for key in sorted(tb_pub.keys()):
            gt_raw, gt_snd, dur = tb_gt_cache[key]
            ev = preds_disk[key][aid]
            ev_pri, _, _ = ev_g06._filter_sub_a0_for_primary(gt_raw, ev, tol_s=0.050)
            m50_r = ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, False)
            f1 = round(float(m50_r["f1"]), 4)
            tp50_sum += int(m50_r["tp"])
            n_gt_sum += len(gt_snd)
            o50 = round(float(ev_g02.match_mirex_events(gt_snd, ev_pri, 0.050, True)["f1"]), 4)
            g100 = g03_s2_m.events_to_grid100([e for e in ev_pri if 21 <= int(e["pitch_midi"]) <= 108], dur)
            fr = round(float(b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10).get("frame_f1", 0.0)), 4)
            det = ev_s2.score_track_detailed(gt_snd, ev_pri, tol_s=0.060)
            tf1 = float(det["track_f1"])
            is_deg, _ = ev_g06._is_deg_1x1_contingency(gt_snd, ev_pri, tol_s=0.060)
            if (not is_deg) and det.get("ari") is not None:
                deg_ari_l.append(float(det["ari"]))
            m50_l.append(f1); off50_l.append(o50); fr100_l.append(fr); tf1_l.append(tf1)
            if tb_pub[key]["is_faithful_mix"]:
                m50_f.append(f1)
        recounted_m50_by_arm[aid] = m50_l
        sl = res_payload["arms"][aid]["tier_b_slices"][all_key]
        if tp50_sum != int(sl.get("total_tp50_snd", -1)):
            mismatches.append(f"{aid} {all_key} total_tp50_snd: rc={tp50_sum} != got={sl.get('total_tp50_snd')}")
        rc_ur = round(tp50_sum / max(n_gt_sum, 1), 4)
        if rc_ur != float(sl.get("micro_r_snd", -1.0)):
            mismatches.append(f"{aid} {all_key} micro_r_snd: rc={rc_ur} != got={sl.get('micro_r_snd')}")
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
        if deg_ari_l:
            rc_da = round(float(np.mean(deg_ari_l)), 4)
            got_da = sl.get("deg_ari_excl")
            if got_da is None or rc_da != float(got_da):
                mismatches.append(f"{aid} {all_key} deg_ari_excl: rc={rc_da} != got={got_da}")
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
            g100_97 = ev_g06._events_to_grid100_97(ev, float(rec["duration_s"]))
            rfp, rtot, _ = ev_g06._count_rest_97(g100_97, rec.get("rest_windows_s", []))
            ta_rest_rows.append({
                "excerpt_id": eid, "rest_class": rec.get("rest_class"),
                "rest_twin_group": rec.get("rest_twin_group"), "rest_fp": rfp, "rest_tot": rtot,
            })
        g10 = [round(float(np.mean(by_tier[t])), 4) for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "R0") if t in by_tier]
        rc_ta10 = round(float(np.mean(g10)), 4) if g10 else 0.0
        got_ta10 = float(res_payload["arms"][aid]["tier_a_macro_10"])
        if rc_ta10 != got_ta10:
            mismatches.append(f"{aid} TA10: rc={rc_ta10} != got={got_ta10}")
        for sub_t in ("M5", "M6", "M7", "M8", "M9"):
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

    # Re-verify confirmatory one-sided paired-t & all S/G/C/verdict flags
    rc_conf_p1 = 1.0
    rc_conf_md4 = 0.0
    if SOLE_HEADLINE_ARM in recounted_m50_by_arm and INCUMBENT_ARM in recounted_m50_by_arm:
        a = np.asarray(recounted_m50_by_arm[SOLE_HEADLINE_ARM], dtype=np.float64)
        b = np.asarray(recounted_m50_by_arm[INCUMBENT_ARM], dtype=np.float64)
        d = np.round(a - b, 12) + 0.0
        rc_conf_md4 = round(float(np.mean(d)), 4) if len(d) else 0.0
        if len(d) >= 2 and float(np.std(d, ddof=1)) > 0.0:
            rc_conf_p1 = float(stats.ttest_1samp(d, 0.0, alternative="greater").pvalue)
        elif len(d) >= 2:
            rc_conf_p1 = 0.0 if float(np.mean(d)) > 0.0 else 1.0
        got_p1 = float(res_payload["confirmatory_test"]["p1_gt"])
        if not math.isclose(rc_conf_p1, got_p1, rel_tol=1e-9, abs_tol=1e-12):
            mismatches.append(f"confirmatory_t p1_gt: rc={rc_conf_p1} != got={got_p1}")
        if rc_conf_md4 != float(res_payload["confirmatory_test"]["mean_diff_4dp"]):
            mismatches.append(f"confirmatory_t md4: rc={rc_conf_md4} != got={res_payload['confirmatory_test']['mean_diff_4dp']}")

    arms = res_payload["arms"]
    rc_conf = {"p1_gt": rc_conf_p1, "mean_diff_4dp": rc_conf_md4}
    exp_spl = {"manifest_a": "dev", "manifest_b": "dev"} if (res_payload["mode"] == "DEV_SMOKE") else {"manifest_a": "blind_v6", "manifest_b": "blind_v6"}
    rc_s1_prelim = bool(
        res_payload.get("sha_pre_eq_post") is True
        and res_payload.get("pre_grade_seal_match") is True
        and res_payload.get("items_ok") is True
        and res_payload.get("controls_present_31") is True
        and res_payload.get("manifest_splits_checked") == exp_spl
        and res_payload.get("seals_unopened_pre") is True
        and res_payload.get("topup_used_zero") is True
        and res_payload.get("all_proxy_cache_hits_zero") is True
        and int(res_payload.get("audit_blocked_main", 1)) == 0
        and int(res_payload.get("audit_blocked_workers", 1)) == 0
    )
    rc_sc, rc_s5d, rc_gc, rc_cf, rc_ba, rc_verd, _ = evaluate_f010_gates(
        arms["arm1_b1"], arms["arm2_b2_c1v2_d15"], arms["arm3_g3s2_f3_frame_d15"],
        arms[INCUMBENT_ARM], arms[SOLE_HEADLINE_ARM], all_key,
        res_payload["oracle_r0_scale_inv"], float(res_payload["f1_max_inv_delta"]),
        float(res_payload["max_clust_note_drift"]),
        res_payload["swap_inv_h1_v74"], int(res_payload["digital_silence_events"]),
        int(res_payload["oracle_k_h1_d15"]["collapses"]), int(res_payload["oracle_k_h1_d15"]["checked"]),
        int(res_payload["oracle_k_h1_s3xc2"]["collapses"]), int(res_payload["oracle_k_h1_s3xc2"]["checked"]),
        int(res_payload["audit_companions"]["h1_k1_collapse_count"]),
        rc_conf,
        s1_prelim=rc_s1_prelim,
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
    if bool(rc_ba) != bool(res_payload["beat_archived"]):
        mismatches.append(f"beat_archived: rc={rc_ba} != got={res_payload['beat_archived']}")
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
# Decoupled Spawned Worker Pools (Zero-OOM RAM Isolation: `[C-B3]` / `[M-B3]`)
#   Pool A1 (`--h1-workers`, PyTorch ONLY, exits cleanly to return 100% RAM)
#   Pool A2+B (`--workers`, pure NumPy/SciPy, ZERO `import torch`)
# ---------------------------------------------------------------------------
def _worker_phase_a1_neural(
    wid: int,
    branch_dir: str,
    dev_smoke: bool,
    work_q_a1: Any,
    cmd_q: Any,
    res_q: Any,
) -> None:
    """Isolated PyTorch-only Phase A1 worker (`H1_V74` + `L<->R` swap + `44.1/48 kHz` silence)."""
    sys.dont_write_bytecode = True
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DISABLE_GPU_DSP"] = "1"
    try:
        forb = FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA
        if dev_smoke:
            forb = forb + ("tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6", _PRIV_TOK)
        install_audit_guard(
            forb,
            label=f"BLIND_V6_A1_W{wid}",
            allow_public_receipts=False,
            worker_audio_only_blind=(not dev_smoke),
        )
        assert __debug__, "Worker MUST NOT run with -O / PYTHONOPTIMIZE"

        t_init = time.perf_counter()
        import torch
        torch.set_num_threads(1)

        br = Path(branch_dir)
        ev3a = _load_mod_sha_verified("eval_g06_s3a_a1w6", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py", EXPECTED_PUBLIC_SHAS["eval_g06_s3a"])
        ev51 = _load_mod_sha_verified("eval_g06_h1_v51_a1w6", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EXPECTED_PUBLIC_SHAS["eval_g06_h1_v51"])
        _, _, dec_mod, model = _load_h1_v74_model_cpu(br)

        # Synthetic 8/8 digital silence check at BOTH 44100 Hz AND 48000 Hz on worker 0 (`[A-N1]/[P-N3]`)
        dig_sil_ev = 0
        if wid == 0:
            for sr_z in (44100, 48000):
                for dur_z in (0.5, 1.0, 1.5, 2.0):
                    wz = np.zeros((int(round(dur_z * sr_z)), 2), dtype=np.float64)
                    outs_z = dec_mod.transcribe_v74_single_pass_all(
                        model, wz, device=torch.device("cpu"), sr=sr_z, tau_frames=dec_mod.EMB_DECAY_TAU_FRAMES_V74
                    )
                    dig_sil_ev += sum(len(x) for x in outs_z)

        init_s = round(time.perf_counter() - t_init, 2)
        res_q.put(("READY_A1", wid, init_s, dig_sil_ev, str(torch.__version__)))

        start_msg = cmd_q.get()
        if start_msg[0] == "STOP":
            return
        assert start_msg[0] == "START_PHASE_A1", f"Expected START_PHASE_A1, got {start_msg[0]}"

        t_pa1 = time.perf_counter()
        while True:
            it = work_q_a1.get()
            if it is None:
                break
            assert set(it.keys()) == set(WORKER_IPC_KEYS), f"Unexpected Phase A1 IPC keys: {sorted(it.keys())}"
            key = str(it["key"])
            suite = str(it["suite"])
            sr = int(it["sr"])
            wav = _load_audio(Path(str(it["audio_abs"])), sr=sr, scale=float(it["scale"]))

            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            if skip_flags["empty_wav"] or skip_flags["wav_too_short"]:
                res_q.put(("PHASE_A1_ITEM", wid, key, {
                    "H1_V74_MERGED": [],
                    "H1_V74_FULLPOOL_MERGED": [],
                    "H1_V74_V31DEC_MERGED": [],
                    "H1_V74_PASS1_MERGED": [],
                    "H1_V74_RAW": [],
                    "h1_note_drift": {"H1_V74_FULLPOOL_MERGED": 0.0, "H1_V74_RAW": 0.0},
                    "swap_h1": None,
                    "skip_flags": skip_flags,
                    "w_h1": 0.0,
                }))
                continue

            t0 = time.perf_counter()
            rm, rr, rfp, rv31, rp1 = dec_mod.transcribe_v74_single_pass_all(
                model, wav, device=torch.device("cpu"), sr=sr, tau_frames=dec_mod.EMB_DECAY_TAU_FRAMES_V74,
            )
            ev_h1_m = _strip_events(ev51._sanitize_h1_events(rm, include_track=True))
            ev_h1_r = _strip_events(ev51._sanitize_h1_events(rr, include_track=True))
            ev_h1_fp = _strip_events(ev51._sanitize_h1_events(rfp, include_track=True))
            ev_h1_v31 = _strip_events(ev51._sanitize_h1_events(rv31, include_track=True))
            ev_h1_p1 = _strip_events(ev51._sanitize_h1_events(rp1, include_track=True))

            h1_drift = {
                "H1_V74_FULLPOOL_MERGED": float(_event_inv_delta(ev_h1_m, ev_h1_fp)),
                "H1_V74_RAW": float(_event_inv_delta(ev_h1_m, ev_h1_r)),
            }
            for da, dv in h1_drift.items():
                assert dv == 0.0, f"H1 note drift violation on {da} {key}: {dv}"

            # L <-> R channel swap audit on ALL TB mixes + 4 key TA controls
            eid_part = key.split("::", 1)[1] if "::" in key else key
            do_swap = (suite == "TB") or (eid_part in SWAP_AUDIT_TA_IDS)
            swap_h1: Optional[Dict[str, Any]] = None
            if do_swap and not skip_flags["zero_energy"]:
                rm_sw, rr_sw, rfp_sw, _, _ = dec_mod.transcribe_v74_single_pass_all(
                    model, wav[:, ::-1].copy(), device=torch.device("cpu"), sr=sr, tau_frames=dec_mod.EMB_DECAY_TAU_FRAMES_V74,
                )
                ev_m_sw = _strip_events(ev51._sanitize_h1_events(rm_sw, include_track=True))
                ev_r_sw = _strip_events(ev51._sanitize_h1_events(rr_sw, include_track=True))
                ev_fp_sw = _strip_events(ev51._sanitize_h1_events(rfp_sw, include_track=True))
                nd_m = float(_event_inv_delta(ev_h1_m, ev_m_sw))
                ari_m = float(ev3a._clust_partition_ari(ev_h1_m, ev_m_sw)) if len(ev_h1_m) == len(ev_m_sw) else 0.0
                nd_fp = float(_event_inv_delta(ev_h1_fp, ev_fp_sw))
                ari_fp = float(ev3a._clust_partition_ari(ev_h1_fp, ev_fp_sw)) if len(ev_h1_fp) == len(ev_fp_sw) else 0.0
                nd_r = float(_event_inv_delta(ev_h1_r, ev_r_sw))
                ari_r = float(ev3a._clust_partition_ari(ev_h1_r, ev_r_sw)) if len(ev_h1_r) == len(ev_r_sw) else 0.0
                swap_h1 = {
                    "note_diff_merged": nd_m, "ari_merged": ari_m,
                    "note_diff_fullpool": nd_fp, "ari_fullpool": ari_fp,
                    "note_diff_raw": nd_r, "ari_raw": ari_r,
                }
            w_h1 = round(time.perf_counter() - t0, 2)
            del wav
            res_q.put(("PHASE_A1_ITEM", wid, key, {
                "H1_V74_MERGED": ev_h1_m,
                "H1_V74_FULLPOOL_MERGED": ev_h1_fp,
                "H1_V74_V31DEC_MERGED": ev_h1_v31,
                "H1_V74_PASS1_MERGED": ev_h1_p1,
                "H1_V74_RAW": ev_h1_r,
                "h1_note_drift": h1_drift,
                "swap_h1": swap_h1,
                "skip_flags": skip_flags,
                "w_h1": w_h1,
            }))
            if suite == "TB":
                print(f"  [Phase A1-H1 W{wid:02d}] {key} wall h1={w_h1}s swap={swap_h1 is not None}", flush=True)

        res_q.put(("PHASE_A1_DONE", wid, round(time.perf_counter() - t_pa1, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        res_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _worker_phase_a2b_param(
    wid: int,
    branch_dir: str,
    dev_smoke: bool,
    cal_pack: Dict[str, Any],
    work_q_a2: Any,
    work_q_b: Any,
    cmd_q: Any,
    res_q: Any,
) -> None:
    """Pure-NumPy/SciPy spawned worker (`0` `torch` imports): Phase A2 (`B1..B3` + `H1` param clust) + Phase B LPT."""
    sys.dont_write_bytecode = True
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DISABLE_GPU_DSP"] = "1"
    try:
        forb = FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA
        if dev_smoke:
            forb = forb + ("tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6", _PRIV_TOK)
        install_audit_guard(
            forb,
            label=f"BLIND_V6_A2B_W{wid}",
            allow_public_receipts=False,
            worker_audio_only_blind=(not dev_smoke),
        )
        assert __debug__, "Worker MUST NOT run with -O / PYTHONOPTIMIZE"
        assert "torch" not in sys.modules, "Pure-NumPy worker MUST NOT import torch!"

        t_init = time.perf_counter()
        br = Path(branch_dir)
        obs_g5s3 = _load_mod_sha_verified("g05_s3_obs_bw6", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", EXPECTED_PUBLIC_SHAS["G05_S3"])
        ev_g05 = _load_mod_sha_verified("eval_g05_dev_bw6", br / "benchmarks/G05/eval_g05_dev.py", EXPECTED_PUBLIC_SHAS["eval_g05_dev"])
        ev_g04 = _load_mod_sha_verified("eval_g04_dev_bw6", br / "benchmarks/G04/eval_g04_dev.py", EXPECTED_PUBLIC_SHAS["eval_g04_dev"])
        clsc = _load_mod_sha_verified("g06_s3a_clust_bw6", br / "studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py", EXPECTED_PUBLIC_SHAS["g06_s3a_clust_sc"])
        clust_m = _load_mod_sha_verified("g06_s3x_clust_bw6", br / "studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py", EXPECTED_PUBLIC_SHAS["g06_s3x_clust"])
        ev51 = _load_mod_sha_verified("eval_g06_h1_v51_bw6", br / "studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py", EXPECTED_PUBLIC_SHAS["eval_g06_h1_v51"])

        par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1, s1b, s2b, s3a, s3b = par["b1"], par["s1b"], par["s2b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2, g04_s3 = par["g03_s1"], par["g03_s2"], par["g04_s2"], par["g04_s3"]
        s1_par = {"b1": b1, "s3a": s3a}
        s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}

        # Caller guards inside EVERY worker
        f3_frame_cfg = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
        assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_d_tilt) and (not f3_frame_cfg.use_c1)
        cfg_b2 = g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
        cfg_fr = g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
        b3_s3b, b3_g4, b3_s2, b3_s3 = build_and_assert_b3_cfgs(g04_s3, s3_par)

        bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
        bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
        bank48_s3 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441_s3 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48_b1, cal441_b1 = cal_pack["cal48_b1"], cal_pack["cal441_b1"]
        cal48_g3, cal441_g3 = cal_pack["cal48_g3"], cal_pack["cal441_g3"]
        cal48_g4, cal441_g4 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)
        assert "torch" not in sys.modules, "Pure-NumPy worker unexpectedly imported torch during init!"

        init_s = round(time.perf_counter() - t_init, 2)
        res_q.put(("READY_A2", wid, init_s))

        # E2 barrier: wait until ALL Pool A2 workers are READY before starting Phase A2
        start_msg = cmd_q.get()
        if start_msg[0] == "STOP":
            return
        assert start_msg[0] == "START_PHASE_A2", f"Expected START_PHASE_A2, got {start_msg[0]}"

        t_pa2 = time.perf_counter()
        while True:
            it = work_q_a2.get()
            if it is None:
                break
            assert set(it.keys()) == set(PHASE_A2_IPC_KEYS), f"Unexpected Phase A2 IPC keys: {sorted(it.keys())}"
            key = str(it["key"])
            suite = str(it["suite"])
            sr = int(it["sr"])
            unlbl = list(it["h1_pred_unlabeled"])
            wav = _load_audio(Path(str(it["audio_abs"])), sr=sr, scale=float(it["scale"]))

            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
            bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)

            if skip_flags["empty_wav"] or skip_flags["wav_too_short"]:
                res_q.put(("PHASE_A2_ITEM", wid, key, {
                    "arm1_b1": [], "arm2_s3b": [], "arm2_b2_c1v2_d15": [],
                    "arm3_s3b": [], "arm3_g3s2_f3_frame_d15": [],
                    "arm5_s3b": [], INCUMBENT_ARM: [],
                    "H1_V74_S3XC2": [], "H1_V74_D15": [],
                    "f1_inv_delta": 0.0,
                    "h1_note_drift": {"H1_V74_S3XC2": 0.0, "H1_V74_D15": 0.0},
                    "wall_s": {},
                    "proxy": {aid: {"n_proxy_cache_hits": 0, "n_calls": 0, "n_fit_frames": 0} for aid in PARAMETRIC_PROXY_ARMS},
                    "tracker_b3": {},
                }))
                continue

            # Arm 1: B1 (continuity floor)
            t0 = time.perf_counter()
            ev_b1_r, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
            ev_b1 = _strip_events(ev_b1_r)
            w_b1 = round(time.perf_counter() - t0, 2)

            # Arm 2: B2 (archived prior champion, live uncached)
            t0 = time.perf_counter()
            ev_b2_s3b, _, dg_b2 = g03_s2.run_g03s2_track(
                wav, bs3, cg3, cfg_b2, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
            )
            cl_b2, inv_b2 = g03_s2.cluster_events_s2b(wav, ev_b2_s3b, bs3, cg3, s3_par, fe=None, variants=("D15",))
            ev_b2_d15 = _strip_events(cl_b2["D15"])
            ev_b2_s3b_s = _strip_events(ev_b2_s3b)
            w_b2 = round(time.perf_counter() - t0, 2)

            # Arm 3: G03-S2 (archived companion, live uncached)
            t0 = time.perf_counter()
            ev_g3_s3b, _, dg_g3 = g03_s2.run_g03s2_track(
                wav, bs3, cg3, cfg_fr, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False,
            )
            cl_g3, inv_g3 = g03_s2.cluster_events_s2b(wav, ev_g3_s3b, bs3, cg3, s3_par, fe=None, variants=("D15",))
            ev_g3_d15 = _strip_events(cl_g3["D15"])
            ev_g3_s3b_s = _strip_events(ev_g3_s3b)
            w_g3 = round(time.perf_counter() - t0, 2)

            # Arm 5: B3 (SOLE OFFICIAL INCUMBENT CHAMPION, live uncached)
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

            for tag, dg in (("b2", dg_b2), ("g3", dg_g3)):
                assert int((dg or {}).get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0, f"T1.5 hit on {tag} {key}"

            # Parametric clustering ablations on identical H1_V74 notes (`S3X-C0` & `S3X-C2` ONLY per `[A-N2]`)
            t0 = time.perf_counter()
            if len(unlbl) > 0:
                fe_cur = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                f_base = clsc.extract_event_features_s3a(unlbl, cg4, centers_hz, fe_cur, s2b, use_unmix=False, compute_c3_cues=False)
                f_unmx = clsc.extract_event_features_s3a(unlbl, cg4, centers_hz, fe_cur, s2b, use_unmix=True, compute_c3_cues=True)
                ev_c0, _ = clust_m.assign_tracks_s3x_arm("S3X-C0", unlbl, f_base, s2b, clsc, forced_k=None)
                ev_c2, _ = clust_m.assign_tracks_s3x_arm("S3X-C2", unlbl, f_unmx, s2b, clsc, forced_k=None)
                ev_h1_d15 = _strip_events(ev51._sanitize_h1_events(ev_c0, include_track=True))
                ev_h1_s3x = _strip_events(ev51._sanitize_h1_events(ev_c2, include_track=True))
                del fe_cur, f_base, f_unmx
            else:
                ev_h1_d15 = []
                ev_h1_s3x = []
            w_hc = round(time.perf_counter() - t0, 2)

            h1_drift_p = {
                "H1_V74_S3XC2": float(_event_inv_delta(unlbl, ev_h1_s3x)),
                "H1_V74_D15": float(_event_inv_delta(unlbl, ev_h1_d15)),
            }
            for da, dv in h1_drift_p.items():
                assert dv == 0.0, f"H1 param clust note drift violation on {da} {key}: {dv}"

            max_inv = max(float(inv_b2), float(inv_g3), float(inv_b3))
            assert max_inv == 0.0, f"F1 invariance violation on {key}: {max_inv}"

            payload = {
                "arm1_b1": ev_b1,
                "arm2_s3b": ev_b2_s3b_s,
                "arm2_b2_c1v2_d15": ev_b2_d15,
                "arm3_s3b": ev_g3_s3b_s,
                "arm3_g3s2_f3_frame_d15": ev_g3_d15,
                "arm5_s3b": ev_b3_s3b_s,
                INCUMBENT_ARM: ev_b3_d15,
                "H1_V74_S3XC2": ev_h1_s3x,
                "H1_V74_D15": ev_h1_d15,
                "f1_inv_delta": max_inv,
                "h1_note_drift": h1_drift_p,
                "wall_s": {"b1": w_b1, "b2": w_b2, "g3": w_g3, "b3": w_b3, "h1_param_clust": w_hc},
                "proxy": {
                    "arm1_b1": {"n_proxy_cache_hits": 0, "n_calls": 0, "n_fit_frames": 0},
                    "arm2_b2_c1v2_d15": _int_only((dg_b2 or {}).get("proxy", {})),
                    "arm3_g3s2_f3_frame_d15": _int_only((dg_g3 or {}).get("proxy", {})),
                    INCUMBENT_ARM: _int_only((dg_b3 or {}).get("proxy", {})),
                },
                "tracker_b3": _int_only((dg_b3 or {}).get("tracker", {})),
            }
            assert not _contains_post_d15_key(payload), f"_post_d15 key leaked in worker payload for {key}"
            del wav
            res_q.put(("PHASE_A2_ITEM", wid, key, payload))
            if suite == "TB":
                print(f"  [Phase A2-Param W{wid:02d}] {key} wall b1={w_b1}s b2={w_b2}s g3={w_g3}s b3={w_b3}s h1c={w_hc}s", flush=True)

        res_q.put(("PHASE_A2_DONE", wid, round(time.perf_counter() - t_pa2, 2), int(_AUDIT_STATE["blocked"])))

        # Wait for START_PHASE_B (strictly AFTER pre_grade_seal.json is verified!) or STOP
        while True:
            msg = cmd_q.get()
            if msg[0] == "STOP":
                break
            if msg[0] == "START_PHASE_B":
                t_pb_w = time.perf_counter()
                while True:
                    bjob = work_q_b.get()
                    if bjob is None:
                        break
                    assert set(bjob.keys()) == set(PHASE_B_IPC_KEYS), f"Unexpected Phase B IPC keys: {sorted(bjob.keys())}"
                    key = str(bjob["key"])
                    suite = str(bjob["suite"])
                    sr = int(bjob["sr"])
                    clusters = bjob["clusters"]
                    k_gt = int(bjob["k_gt"])
                    run_ok = bool(bjob["run_oracle_k"])
                    want_mr = bool(bjob["want_minrun"])
                    h1_unlbl = bjob["h1_unlabeled"]

                    wav = _load_audio(Path(str(bjob["audio_abs"])), sr=sr, scale=float(bjob["scale"]))
                    bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
                    bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)

                    frs_b1 = ev_g04._extract_oracle_frames(wav, sr, clusters, bb1)
                    frs_s3 = ev_g04._extract_oracle_frames(wav, sr, clusters, bs3)

                    dt = np.float64 if key in ("TA::R0_01_scale_05x_3trk_plate", "TA::R0_02_scale_20x_3trk_plate") else np.float32
                    sc_b1 = np.zeros((len(clusters), 88), dtype=dt)
                    sc_c1 = np.zeros((len(clusters), 88), dtype=dt)
                    sc_f3 = np.zeros((len(clusters), 88), dtype=dt)
                    sc_sk = np.zeros((len(clusters), 88), dtype=dt)
                    for ci in range(len(clusters)):
                        fb, fs = frs_b1[ci], frs_s3[ci]
                        _, sb, _ = b1.infer_frame_s3a(
                            fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1,
                            h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"],
                        )
                        _, s1c, _ = s3a.infer_frame_g02s3a(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                            h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"],
                        )
                        _, sf3, _ = g03_s1.infer_frame_g03s1(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                            cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False,
                        )
                        _, ssk, _ = g04_s3.infer_frame_g04s3(
                            fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg4,
                            s2_cfg=b3_s2, f3_cfg=f3_frame_cfg,
                            h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                            n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s3_par, return_meta=False,
                            extra_cands=None, async_novelty=None,
                        )
                        sc_b1[ci] = sb.astype(dt)
                        sc_c1[ci] = s1c.astype(dt)
                        sc_f3[ci] = sf3.astype(dt)
                        sc_sk[ci] = ssk.astype(dt)

                    mr_b1 = mr_c1 = mr_f3 = mr_sk = None
                    if want_mr and len(clusters) > 0:
                        mr_b1, mr_c1, mr_f3, mr_sk = ev_g05._eval_minrun_oracle_mats_4(
                            wav, sr, clusters, bb1, cb1, bs3, cg3, cg4,
                            b1, s3a, g03_s1, g04_s3, f3_frame_cfg, b3_s2, s1_par, s3_par,
                        )

                    ok_d15: Optional[Dict[str, int]] = None
                    ok_s3x: Optional[Dict[str, int]] = None
                    if run_ok and k_gt >= 2 and len(h1_unlbl) >= k_gt:
                        fe_ok = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                        fb_ok = clsc.extract_event_features_s3a(h1_unlbl, cg4, centers_hz, fe_ok, s2b, use_unmix=False, compute_c3_cues=False)
                        fu_ok = clsc.extract_event_features_s3a(h1_unlbl, cg4, centers_hz, fe_ok, s2b, use_unmix=True, compute_c3_cues=True)
                        ev_ok0, dg_ok0 = clust_m.assign_tracks_s3x_arm("S3X-C0", h1_unlbl, fb_ok, s2b, clsc, forced_k=k_gt)
                        ev_ok2, dg_ok2 = clust_m.assign_tracks_s3x_arm("S3X-C2", h1_unlbl, fu_ok, s2b, clsc, forced_k=k_gt)
                        k_d15 = len({str(e["track_id"]) for e in ev_ok0})
                        k_s3x = len({str(e["track_id"]) for e in ev_ok2})
                        mn_d15 = int(dg_ok0.get("m_nodes", len(h1_unlbl)))
                        mn_s3x = int(dg_ok2.get("m_nodes", len(h1_unlbl)))
                        ok_d15 = {"k_hat": k_d15, "m_nodes": mn_d15, "k_gt": k_gt}
                        ok_s3x = {"k_hat": k_s3x, "m_nodes": mn_s3x, "k_gt": k_gt}
                        del fe_ok, fb_ok, fu_ok

                    del wav
                    res_q.put(("PHASE_B_ITEM", wid, key, {
                        "sc_b1": sc_b1, "sc_c1": sc_c1, "sc_f3": sc_f3, "sc_sk": sc_sk,
                        "mr_b1": mr_b1, "mr_c1": mr_c1, "mr_f3": mr_f3, "mr_sk": mr_sk,
                        "oracle_k_d15": ok_d15, "oracle_k_s3xc2": ok_s3x,
                        "opaque_idx": int(bjob["opaque_idx"]),
                    }))
                    if suite == "TB":
                        print(f"  [Phase B W{wid:02d}] {key} cl={len(clusters)} mr={want_mr} ok_d15={ok_d15} ok_s3x={ok_s3x}", flush=True)
                assert "torch" not in sys.modules, "Pure-NumPy worker imported torch during Phase B!"
                res_q.put(("PHASE_B_DONE", wid, round(time.perf_counter() - t_pb_w, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        res_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _poll_queue(procs: Sequence[Any], res_q: Any, deadline: float, phase: str) -> Any:
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            raise TimeoutError(f"[{phase}] Timed out waiting for workers")
        try:
            msg = res_q.get(timeout=min(10.0, rem))
        except queue.Empty:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    raise RuntimeError(f"[{phase}] Worker pid={p.pid} died with exitcode={p.exitcode}")
            continue
        if isinstance(msg, tuple) and msg and msg[0] == "ERR":
            raise RuntimeError(f"[{phase}] Worker {msg[1]} error:\n{msg[2]}")
        return msg


# ---------------------------------------------------------------------------
# CLI & Validation (`G06_CONTRACT.md §8.1`, `D-E086-3`, `D-E087-6`)
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="F-010 one-shot live uncached G06 blind_v6 evaluator.")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--tier-a-dir", type=Path, default=None)
    p.add_argument("--tier-b-dir", type=Path, default=None)
    p.add_argument("--private-seal-a", type=Path, default=None)
    p.add_argument("--private-seal-b", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--h1-workers", type=int, default=2)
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
    if args.h1_workers < 1 or args.h1_workers > 4:
        raise ValueError("--h1-workers must be in 1..4 (RAM-safe PyTorch pool)")
    if not args.dev_smoke:
        if args.private_seal_a is None or args.private_seal_b is None:
            raise ValueError("Live mode requires --private-seal-a and --private-seal-b")
        if not _is_hex64(args.expected_lock_sha):
            raise ValueError("Live mode requires full 64-hex --expected-lock-sha")
        if not _is_hex64(args.expected_eval_sha):
            raise ValueError("Live mode requires full 64-hex --expected-eval-sha")
        if int(args.workers) < 4:
            raise ValueError("Live mode requires --workers >= 4")
        if float(args.worker_timeout_s) < 600.0:
            raise ValueError("Live mode requires --worker-timeout-s >= 600.0")


# ---------------------------------------------------------------------------
# Self-Test (`20` Checks; ZERO `blind_v6` reads!)
# ---------------------------------------------------------------------------
def _crash_worker_target() -> None:
    os._exit(17)


def _ast_verify_no_cache(src_path: Path) -> None:
    src_b = src_path.read_bytes()
    assert b"\r" not in src_b and src_b.endswith(b"\n"), "Source must be LF with trailing newline"
    assert b"\x40" not in src_b, "Literal at-sign forbidden in source"
    tree = ast.parse(src_b.decode("utf-8"), filename=str(src_path))
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.Expr):
            if i == 0 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            raise AssertionError(f"Top-level side-effect Expr at line {node.lineno}")
        if isinstance(node, ast.If):
            t = ast.unparse(node.test)
            if t != "__name__ == '__main__'":
                raise AssertionError(f"Unexpected top-level If at line {node.lineno}: {t}")
    counts = {"run_g03s2_track": 0, "run_g04s3_track": 0}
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
                if fn == "run_g04s3_track":
                    if "proxy_cache" not in kws or not (isinstance(kws["proxy_cache"], ast.Constant) and kws["proxy_cache"].value is None):
                        raise AssertionError(f"{fn} line {node.lineno} must explicitly pass proxy_cache=None")
            if fn in ("make_s3a_proxy_g05s3", "make_s3a_proxy_g04s3"):
                raise AssertionError(f"Direct {fn} call forbidden at line {node.lineno}")
            if fn == "cluster_events_s2b":
                kws = {kw.arg: kw.value for kw in node.keywords}
                if "fe" not in kws or not (isinstance(kws["fe"], ast.Constant) and kws["fe"].value is None):
                    raise AssertionError(f"{fn} line {node.lineno} must explicitly pass fe=None")
    assert counts["run_g03s2_track"] >= 2 and counts["run_g04s3_track"] >= 1, f"Unexpected tracker call counts: {counts}"


def _build_startup_leak_probe_obj() -> Dict[str, Any]:
    """`E82-G2`: covers EVERY emitted top-level & nested schema key across all 5 JSONs + `progress.json`."""
    all_47_slices = [
        "2trk", "3trk", "4trk", "all_36", "arch_1", "arch_1345", "arch_1345_no_sfz",
        "arch_2", "arch_26", "arch_3", "arch_4", "arch_5", "arch_6", "arch_7",
        "atk_C_rel_L", "atk_C_rel_S", "atk_Sl_rel_L", "atk_Sl_rel_S",
        "crisp_atk_F", "crisp_atk_T", "crisp_rel80_F", "crisp_rel80_T",
        "env_C_L", "env_C_S", "env_Sl_L", "faithful_mixes",
        "ioi_fast_le150", "ioi_med_150_350", "ioi_slow_gt350",
        "n_sfz_gt0", "nat_x_short_F", "nat_x_short_T", "native_s0", "non_faithful",
        "short_med_rel_F", "short_med_rel_T",
        "tight_pan", "tight_pan_3trk", "tight_pan_4trk", "tight_pan_nat", "tight_pan_vs",
        "varispeed_s_ne0", "vs_neg", "vs_pos", "vs_x_short_F", "vs_x_short_T", "wide_pan",
    ]
    all_17_arms = [
        "arm1_b1", "arm1_b1_k1", "arm2_b2_c1v2_d15", "arm2_s3b",
        "arm3_g3s2_f3_frame_d15", "arm3_s3b", INCUMBENT_ARM, "arm5_s3b", "arm5_k1",
        SOLE_HEADLINE_ARM, FULLPOOL_DIAG_ARM, "H1_V74_V31DEC_MERGED", "H1_V74_PASS1_MERGED",
        "H1_V74_RAW", "H1_V74_S3XC2", "H1_V74_D15", "H1_V74_MERGED_K1",
    ]
    return {
        "schema_names": [
            "g06_blind_v6_predictions_v1",
            "g06_blind_v6_pre_grade_seal_v1",
            "g06_blind_v6_results_v1",
            "g06_blind_v6_recount_receipt_v1",
            "g06_blind_v6_retirement_receipt_v1",
        ],
        "progress_schema": {
            "phase": "phase_a1_neural", "done_count": 0, "n_items": 113,
            "active_workers": 8, "elapsed_s": 0.0, "utc_timestamp": "2026-12-21T00:00:00Z",
            "last_completed_idx": 0,
        },
        "predictions_top_keys": {
            "schema": "g06_blind_v6_predictions_v1", "mode": "LIVE_BLIND_V6", "utc_timestamp": "",
            "sole_headline_arm": SOLE_HEADLINE_ARM, "incumbent_arm": INCUMBENT_ARM, "n_items": 113,
            "predictions": {"TA::M1_01": {"f1_inv_delta": 0.0, "h1_note_drift": {}, "swap_h1": {}, "skip_flags": {}, "wall_s": {}, "proxy": {}, "tracker_b3": {}}},
        },
        "pre_grade_seal_top_keys": {
            "schema": "g06_blind_v6_pre_grade_seal_v1", "mode": "LIVE_BLIND_V6", "targets_opened": False,
            "predictions_sha256": "", "predictions_bytes": 0, "locked_cfg": LOCKED_CFG_DICT,
            "manifest_splits_checked": {"manifest_a": "blind_v6", "manifest_b": "blind_v6"},
            "sha_pre": {k: "" for k in list(EXPECTED_PUBLIC_SHAS.keys()) + ["eval_g06_blind_v6", "f010_pre_blind_lock", "g06_priv_seal_a", "g06_priv_seal_b", "manifest_a", "manifest_b"]},
        },
        "results_top_keys": {
            "authority": "F010_PRE_BLIND_LOCK.md / Entry 123 / Entry 124",
            "python_version": "", "numpy_version": "", "scipy_version": "", "torch_version": "",
            "sole_headline_arm": SOLE_HEADLINE_ARM, "incumbent_arm": INCUMBENT_ARM, "fullpool_diag_arm": FULLPOOL_DIAG_ARM,
            "secondary_policy": "strict_zero_bank_phase_a_and_b_embedded_sounding_labels",
            "t11_reuse_disabled": True, "t11_fe_sharing_disabled": True, "t15_proxy_cache_disabled": True,
            "all_proxy_cache_hits_zero": True, "n_proxy_cache_hits_by_arm": {}, "proxy_audit_by_arm": {},
            "audit_blocked_main": 0, "audit_blocked_workers": 0,
            "blind_v6_queries_opened": 1, "permanently_retired": True, "retries": 0,
            "retired_blind_queries": 0, "enrollment_files_touched": 0, "bank_files_touched": 0,
            "external_corpora_files_touched": 0, "topup_used_zero": True, "zero_leak_hits": 0,
            "counts_observed": {k: 0 for k in EXPECTED_BLIND_COUNTS},
            "items_ok": True, "controls_present_31": True, "seals_unopened_pre": True,
            "workers": 8, "h1_workers": 2, "cal_wall_s": 0.0, "init_wall_s": 0.0,
            "phase_a1_neural_wall_s": 0.0, "phase_a2_param_wall_s": 0.0, "phase_a_wall_s": 0.0,
            "phase_b_oracle_wall_s": 0.0, "total_wall_s": 0.0,
            "worker_pa1_wall_s": {}, "worker_pa2_wall_s": {}, "worker_pb_wall_s": {},
            "free_disk_gb_pre": 0.0, "free_disk_gb_post": 0.0, "free_ram_gb_pre": 0.0, "avail_commit_gb_pre": 0.0,
            "pre_grade_seal_sha256": "", "predictions_sha256": "", "pre_grade_seal_match": True,
            "n_tracked_files": 90, "sha_post": {}, "sha_pre_eq_post": True,
            "skip_counts": {"empty_wav": 0, "wav_too_short": 0, "zero_energy": 0},
            "f1_max_inv_delta": 0.0, "max_clust_note_drift": 0.0,
            "swap_inv_h1_v74": {"n_checked": 40, "max_note_diff": 0.0, "min_clust_ari": 1.0, "fullpool_max_note_diff": 0.0, "fullpool_min_clust_ari": 1.0, "raw_max_note_diff": 0.0, "raw_min_clust_ari": 1.0},
            "digital_silence_events": 0, "oracle_k_h1_d15": {"collapses": 0, "checked": 36, "details": {}},
            "oracle_k_h1_s3xc2": {"collapses": 0, "checked": 36, "details": {}},
            "oracle_r0_scale_inv": {"C0_B1": {}, "C1_v2": {}, "F3_FRAME": {}, "F3_SKIRT": {}},
            "oracle_summary": {"C0_B1": {}, "C1_v2": {}, "F3_FRAME": {}, "F3_SKIRT": {}},
            "tracker_counters_b3_all": {},
            "audit_companions": {
                "total_tp50_b3": 0, "total_tp50_cand": 0, "total_tp50_delta": 0,
                "total_pred_b3": 0, "total_pred_cand": 0, "total_pred_delta": 0,
                "delta_micro_r_snd": 0.0, "h1_k1_collapse_count": 0, "b3_k1_collapse_count": 0,
                "m8_09_off50_b3": 0.0, "m8_09_off50_cand": 0.0, "m9_11_sub_a0_rec_cand": 0.0,
            },
            "density_bounds_used": {"macro": [0.45, 1.40], "micro": [0.40, 1.40], "dens_min_lo": 0.30, "dens_max_hi": 1.85},
            "confirmatory_test": {"designation": "", "arm_a": SOLE_HEADLINE_ARM, "arm_b": INCUMBENT_ARM, "slice": "all_36", "metric": "m50_snd", "test": "one_sided_paired_t_greater", "alpha": 0.05, "n": 36, "df": 35, "mean_diff_4dp": 0.0, "t_stat": 0.0, "p1_gt": 0.0, "cohen_dz": 0.0, "zero_variance": False, "significant_alpha_005": True},
            "safety_checks": {"S1_custody_and_integrity": True, "S2_scale_swap_silence_oracle_inv": True, "S3_invariance_overlap_dur": True, "S4_zero_collapse": True, "S5_controls_traps_density": True},
            "s5_detail": {
                "gating_clauses": {
                    "dedicated_trap_ok": True, "mixed_reverb_ok": True, "oct_controls_ok": True, "m7_06_ok": True,
                    "r0_06_multishift_clack_ok": True, "r0_06_multishift_trem_ok": True, "m3_05_ok": True,
                    "m8_05_vibrato_no_chatter_ok": True, "m8_06_m9_12_fm_bloom_ok": True, "m9_10_wet_bloom_ok": True,
                    "m8_09_upper_oct_rec_ok": True, "m9_06_rolled_chord_ok": True, "density_ok": True,
                },
                "n_gating_clauses": 13, "n_gating_pass": 13,
                "companion_flags": {
                    "mixed_reverb_abs_zero": True, "m7_06_exact_6_of_6": True, "r0_06_multishift_trem_le_b3": True,
                    "bloom_pair_abs_zero": True, "m9_10_abs_zero": True, "m8_09_k_hat_eq_2": True,
                    "m9_01_k_hat_eq_4": True, "m9_02_k_hat_ge_3": True, "m9_03_k_hat_eq_2": True,
                    "m9_05_2hand_k_hat_eq_1": True, "m9_06_k_hat_eq_1": True, "m7_10_fp_le_b3": True,
                    "m1_08_abs_zero_fp": True, "h1_k1_collapse_zero": True,
                },
                "scalars": {
                    "mixed_reverb_cap": 1, "mixed_reverb_cand_dedup_fp": 0, "mixed_reverb_b3_dedup_fp": 0,
                    "rest_per_item_regressions": [], "m6_07_oct": 0, "m6_08_oct": 0, "m7_08_oct": 0,
                    "m7_06_same_pitch_ev": 6, "m7_06_m50_tp": 6, "m7_10_cand_fp": 0, "m7_10_b3_fp": 0,
                    "m1_08_cand_fp": 0, "m1_08_b3_fp": 0, "r0_06_ms_max_clack_cand": 0, "r0_06_ms_max_clack_b3": 0,
                    "r0_06_ms_clack_cap": 1, "r0_06_ms_max_trem_cand": 0, "r0_06_ms_max_trem_b3": 0, "r0_06_ms_trem_cap": 3,
                    "m3_05_cand_k_hat": 1, "m3_05_b3_k_hat": 1, "m8_05_same_cand": 0, "m8_05_cross_cand": 0,
                    "m8_05_same_b3": 0, "m8_05_cross_b3": 0, "m8_05_n_pred_cand": 0, "m8_05_n_pred_b3": 0, "m8_05_n_gt": 0,
                    "m8_06_sum_cand": 0, "m8_06_sum_b3": 0, "m8_06_m50_cand": 0.0, "m8_06_m50_b3": 0.0,
                    "m9_12_sum_cand": 0, "m9_12_sum_b3": 0, "m9_12_m50_cand": 0.0, "m9_12_m50_b3": 0.0,
                    "bloom_pair_max_cand": 0, "bloom_pair_max_b3": 0, "m9_10_sum_cand": 0, "m9_10_sum_b3": 0,
                    "m8_09_upper_oct_rec_cand": 1.0, "m8_09_upper_oct_rec_b3": 1.0, "m8_09_k_hat_cand": 2, "m8_09_k_hat_b3": 1,
                    "m8_09_off50_cand": 0.0, "m8_09_off50_b3": 0.0, "m9_01_k_hat_cand": 4, "m9_02_k_hat_cand": 3,
                    "m9_03_k_hat_cand": 2, "m9_04_k_hat_cand": 1, "m9_05_k_hat_cand": 1, "m9_06_k_hat_cand": 1,
                    "m9_06_k_hat_b3": 1, "m9_06_m50_cand": 1.0, "m9_11_sub_a0_rec_cand": 0.0,
                },
            },
            "generalization_checks": {
                "G1_confirmatory_all36_m50_snd": True, "G2_faithful24_m50_snd": True, "G3_off50_snd": True,
                "G4_fr100_snd": True, "G5_track_f1_and_ari_snd": True, "G6_ta10_and_tier_floors": True,
            },
            "continuity_floor": {
                "C1_m50_ge_b1": True, "C2_faithful_ge_b1": True, "C3_off50_ge_b1": True,
                "C4_fr100_ge_b1": True, "C5_track_f1_ge_b1": True, "C6_ta10_ge_b1": True,
            },
            "beat_archived": True, "headline_verdict": "PASS (promote B4)",
            "paired_comparisons": {
                "exploratory_note": "",
                "h1_vs_b3_m50_snd": {}, "h1_vs_b3_faithful_m50_snd": {},
                "h1_vs_b3_m100_snd": {}, "h1_vs_b3_m250_snd": {}, "h1_vs_b3_m50_snd_clock": {},
                "h1_vs_b3_off50_snd": {}, "h1_vs_b3_off100_snd": {}, "h1_vs_b3_fr100_snd": {},
                "h1_vs_b3_tf1_snd": {}, "h1_vs_b3_ari_snd": {}, "h1_vs_b3_deg_ari_excl": {},
                "h1_vs_b3_tight_pan_ari_snd": {}, "h1_vs_b3_tight_pan_deg_ari_excl": {},
                "h1_vs_fullpool_ari_snd": {}, "h1_vs_fullpool_deg_ari_excl": {},
                "h1_vs_fullpool_tight_pan_ari_snd": {}, "h1_vs_fullpool_tight_pan_deg_ari_excl": {},
                "h1_vs_fullpool_tf1_snd": {}, "h1_vs_pass1_m50_snd": {}, "h1_vs_v31dec_m50_snd": {},
                "h1_vs_h1_s3xc2_ari_snd": {}, "h1_vs_h1_s3xc2_deg_ari_excl": {},
                "h1_vs_h1_s3xc2_tight_pan_deg_ari_excl": {},
                "h1_vs_h1_d15_ari_snd": {}, "h1_vs_h1_d15_deg_ari_excl": {},
                "h1_vs_h1_d15_tight_pan_deg_ari_excl": {},
                "h1_vs_b2_m50_snd": {}, "h1_vs_g3s2_m50_snd": {}, "h1_vs_b1_m50_snd": {},
                "h1_vs_b3_arch_1345_m50_snd": {}, "h1_vs_b3_arch_1345_no_sfz_m50_snd": {},
                "h1_vs_b2_arch_1345_no_sfz_m50_snd": {},
            },
            "ta_outliers_cand_vs_b3": [], "tb_outliers_cand_vs_b3": [],
            "dev_smoke_parity": None, "clean_room_recount": {}, "nonfinite_count": 0,
            "arms": {
                aid: {
                    "role": "", "promotion_eligible": False, "own_oracle": "F3_SKIRT",
                    "n_proxy_cache_hits": 0, "same_pitch_overlaps": 0, "nonpos_dur_events": 0,
                    "short_lt_40ms_events": 0, "short_lt_40ms_non_eof": 0,
                    "tier_b_slices": {sl: {} for sl in all_47_slices},
                    "tier_b_pitch_and_chord_diag": {
                        "all_36": {
                            "n": 0, "n_gt_88": 0, "n_pred_88": 0,
                            "exact_snd": 0, "pm12": 0, "pm24": 0, "pm7_19": 0, "other_pc": 0, "fn": 0,
                            "rates": {}, "snd_f1_21_108": 0.0, "oct_f1_21_108": 0.0,
                            "oct_f1_shuffle_12pc": 0.0, "oct_f1_excess": 0.0, "oct_f1_chance_corr": 0.0,
                            "exact_chord_frame_rate": 0.0, "exact_chord_pc_frame_rate": 0.0, "n_active_gt_frames": 0,
                        }
                    },
                    "tier_b_per_item": [{"n_sfz_tracks": 0}], "tier_b_sounding_class": {},
                    "tier_a_macro_10": 0.0, "tier_a_macro_10_off50": 0.0, "tier_a_macro_9_compat": 0.0,
                    "tier_a_by_tier": {}, "tier_a_rest_decoupled": {}, "bloom_pair_m8_06_m9_12": {},
                    "r0_06_multishift": {}, "r0_scale_inv_g06": {}, "tier_a_per_item": [],
                }
                for aid in all_17_arms
            },
        },
        "required_31_controls": list(REQUIRED_31_CONTROLS),
        "recount_receipt_keys": {
            "schema": "g06_blind_v6_recount_receipt_v1", "status": "VERIFIED", "verified": True,
            "all_checks_pass": True, "recount_arms": list(RECOUNT_ARMS), "recount_mismatches": 0,
            "recount_details": [], "zero_leak_hits": 0, "zero_leak_details": [],
            "artifacts": {}, "free_disk_gb": 0.0, "free_ram_gb_pre": 0.0, "avail_commit_gb_pre": 0.0,
            "total_wall_s": 0.0, "results_utc_timestamp": "", "splits_ok": True,
        },
        "retirement_receipt_keys": {
            "schema": "g06_blind_v6_retirement_receipt_v1", "status": "PERMANENTLY_RETIRED",
            "blind_v6_queries_opened": 1, "permanently_retired": True, "retries": 0,
            "verified": True, "zero_leak_hits": 0, "artifacts": {},
        },
    }


def run_selftest() -> int:
    sys.dont_write_bytecode = True
    t0 = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DISABLE_GPU_DSP"] = "1"
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"
    P = _paths()

    # [01/21] & [02/21] AST, LF, zero at-signs, 0/34 forbidden tokens, zero cache CLI flags
    _ast_verify_no_cache(P["self"])
    evx = _load_mod_sha_verified("evx_st6", P["eval_g06_s3x"], EXPECTED_PUBLIC_SHAS["eval_g06_s3x"])
    src_low = P["self"].read_text(encoding="utf-8").lower()
    forb_hits = [tok for tok in evx._FORB_SUBSTRS if tok in src_low]
    assert not forb_hits, f"Forbidden tokens found in eval_g06_blind_v6.py: {forb_hits}"
    parser = _build_parser()
    for act in parser._actions:
        for opt in act.option_strings:
            ol = opt.lower()
            assert not any(bad in ol for bad in ("reuse", "proxy", "cache", "t11", "t15")), f"Forbidden CLI flag: {opt}"
    print("[ST 01/21] PASS AST clean, LF cr=0, 0 at-signs, 0/34 forbidden tokens, zero-cache kwargs")
    print("[ST 02/21] PASS Zero reuse/proxy/cache CLI flags")

    # [03/21] CLI validation (incl. --h1-workers 1..4 RAM-safe guard)
    for bad_argv in (
        [],
        ["--tier-a-dir", "a", "--tier-b-dir", "b"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--workers", "2"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--h1-workers", "0"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--h1-workers", "5"],
        ["--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb", "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--smoke-limit-a", "2"],
    ):
        try:
            _validate_cli_and_args(parser.parse_args(bad_argv))
            raise AssertionError(f"Expected ValueError for {bad_argv}")
        except ValueError:
            pass
    _validate_cli_and_args(parser.parse_args([
        "--tier-a-dir", "a", "--tier-b-dir", "b", "--private-seal-a", "sa", "--private-seal-b", "sb",
        "--expected-lock-sha", "a" * 64, "--expected-eval-sha", "b" * 64, "--workers", "8", "--h1-workers", "2",
    ]))
    _validate_cli_and_args(parser.parse_args(["--tier-a-dir", "a", "--tier-b-dir", "b", "--dev-smoke", "--workers", "2", "--h1-workers", "2", "--smoke-limit-a", "2", "--smoke-limit-b", "1"]))
    print("[ST 03/21] PASS CLI live/dev-smoke validation (mandatory lock/eval SHAs, workers>=4, h1-workers in 1..4)")

    # [04/21] All 84 frozen public SHAs + G06 public seals + topup_used == 0 + dev manifests
    bad_shas = []
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        got = sha256_file(P[k])
        if got != exp:
            bad_shas.append((k, got, exp))
    assert not bad_shas, f"Public SHA mismatches: {bad_shas}"
    sa = load_json_strict(P["g06_seal_a"])
    sb = load_json_strict(P["g06_seal_b"])
    exp_sum = load_json_strict(P["g06_expansion_summary_public"])
    tu = exp_sum.get("topup_used")
    assert type(tu) is int and tu == 0, f"Expected strict int topup_used == 0, got {tu!r}"
    assert sa["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_a"]
    assert sb["manifest_sha256"] == EXPECTED_LIVE_SHAS["manifest_b"]
    assert sa["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g06_priv_seal_a"]
    assert sb["private_seal_sha256"] == EXPECTED_LIVE_SHAS["g06_priv_seal_b"]
    assert _check_seal_unopened(P["g06_seal_a"], is_public=True)["ok"]
    assert _check_seal_unopened(P["g06_seal_b"], is_public=True)["ok"]
    print(f"[ST 04/21] PASS {len(EXPECTED_PUBLIC_SHAS)}/{len(EXPECTED_PUBLIC_SHAS)} frozen public SHAs + G06 seals unopened (0/False/0) + topup_used==0")

    # [05/21] Audit hook unit checks (21 FS events, D-E086-dir-enum + non-RO main guard, 5/5 retired blinds, worker audio-only)
    hm = _make_audit_hook(FORBIDDEN_MAIN, "ST_MAIN", allow_public_receipts=True)
    hw_live = _make_audit_hook(FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA, "ST_WL", allow_public_receipts=False, worker_audio_only_blind=True)
    hw_dev = _make_audit_hook(FORBIDDEN_MAIN + FORBIDDEN_WORKER_EXTRA + ("tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6", _PRIV_TOK), "ST_WD")
    for hk, ev, args in (
        (hm, "open", ("/x/general_separator_bank/a.wav", "rb")),
        (hm, "open", ("/x/expansion_bank_v2/a.wav", "rb")),
        (hm, "open", ("/x/r71_external_corpora_h1v7/a.wav", "rb")),
        (hm, "open", ("/x/tier_a_blind_v5/manifest.json", "r")),
        (hm, "open", ("/x/blind_eval_g05_v5/g05_blind_v5_results.json", "r")),
        (hm, "os.listdir", (f"/x/{_PRIV_TOK}/g06/tier_b_blind_v6",)),
        (hm, "os.scandir", (f"/x/{_PRIV_TOK}/g06/tier_a_blind_v6",)),
        (hm, "glob.glob", (f"/x/{_PRIV_TOK}/g06/*",)),
        (hm, "glob.glob/2", (f"/x/{_PRIV_TOK}/g06/*",)),
        (hm, "glob.iglob", (f"/x/{_PRIV_TOK}/g06/*",)),
        (hm, "os.fwalk", (f"/x/{_PRIV_TOK}/g06",)),
        (hm, "open", (f"/x/{_PRIV_TOK}/g06/private_seal.json", "wb")),
        (hm, "os.unlink", (f"/x/{_PRIV_TOK}/g06/private_seal.json",)),
        (hm, "os.replace", ("/tmp/a", "/x/tier_a_blind_v6/manifest.json")),
        (hm, "open", ("/branch/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "wb", 0)),
        (hm, "open", ("/branch/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", None, os.O_WRONLY)),
        (hm, "open", (f"/branch/{_PRIV_TOK}/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "rb")),
        (hm, "open", ("/foo/tier_b_blind_v6/../benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "rb")),
        (hm, "open", ("/x/ab-lab/studies/g06_f010_blind_v6/eval_g06_blind_v6.py", "rb")),
        (hm, "open", ("/x/exclude_hashes_g06.json", "rb")),
        (hm, "open", ("/x/gdrive_client.json", "rb")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g06/tier_b_blind_v6/manifest.json", "r")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g06/tier_a_blind_v6/a.npy", "wb")),
        (hw_live, "open", (f"/x/{_PRIV_TOK}/g06/tier_a_blind_v6/a.npy", None, os.O_RDWR)),
        (hw_live, "open", ("/x/coordination/board.json", "r")),
        (hw_dev, "open", (f"/x/{_PRIV_TOK}/g06/tier_a_blind_v6/a.npy", "rb")),
    ):
        try:
            hk(ev, args)
            raise AssertionError(f"Audit hook failed to block {(ev, args)}")
        except PermissionError:
            pass
    hm("open", ("/branch/benchmarks/g06/tier_a_g06_blind_seal_receipt.json", "rb"))
    hm("open", ("/branch/studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json", "rb"))
    hw_live("open", (f"/x/{_PRIV_TOK}/g06/tier_a_blind_v6/audio/01.npy", "rb"))
    hw_live("open", (f"/x/{_PRIV_TOK}/g06/tier_b_blind_v6/arrangements/s/mix.wav", "rb"))
    print("[ST 05/21] PASS 21-event audit hook (5/5 retired blinds, external corpora, dir-enum + non-RO main guard, worker audio-only)")

    # [06/21] Comparators & S5 helpers
    assert _ge_d(0.5075, 0.2448, 0.2627) and _gt_d(0.5075, 0.2448, 0.2626) and _le_d(0.3605, 0.3641, -0.0036)
    assert mixed_reverb_s5_pass_f010(0, 0) == (True, 1) and mixed_reverb_s5_pass_f010(1, 0) == (True, 1) and mixed_reverb_s5_pass_f010(2, 0) == (False, 1)
    assert mixed_reverb_s5_pass_f010(2, 8) == (True, 2) and mixed_reverb_s5_pass_f010(3, 8) == (False, 2)
    assert r0_06_trem_s5_pass(3, 2) == (True, 3) and r0_06_trem_s5_pass(4, 2) == (False, 3)
    print("[ST 06/21] PASS 6-dp IEEE-754 comparators & S5 mixed_reverb/R0_06 helpers")

    # [07/21] & [08/21] evaluate_f010_gates + 4-branch verdict + non-vacuous M8_09 / live coverage boundary checks
    def _mk_arm(m50, off50, fr, tf1, ari, ta10, tp50=1500, ur=0.48, m5=0.79, m8=0.94, m9=0.89, b806=0, b912=0, b910=0, m806_m=1.0, m912_m=1.0, u_rec=1.0, k809=2, k906=1, m906=1.0, sh=0, dmin=0.33, dmax=1.43):
        return {
            "tier_b_slices": {
                "all_36": {
                    "n": 36, "m50_snd": m50, "off50_snd": off50, "fr100_snd": fr,
                    "track_f1_snd": tf1, "ari_snd": ari, "deg_ari_excl": ari,
                    "total_tp50_snd": tp50, "micro_r_snd": ur,
                    "density_macro": 0.89, "density_micro": 0.87, "dens_min": dmin, "dens_max": dmax,
                },
                "faithful_mixes": {"n": 24, "m50_snd": m50 + 0.08},
            },
            "tier_a_macro_10": ta10,
            "tier_a_by_tier": {"M5": {"m50": m5}, "M6": {"m50": 0.98}, "M7": {"m50": 0.93}, "M8": {"m50": m8}, "M9": {"m50": m9}},
            "tier_a_rest_decoupled": {"dedicated_trap_fp": 0, "dedicated_trap_tot": 35, "mixed_reverb_dedup_fp": 0, "mixed_reverb_dedup_tot": 51, "per_item": {}},
            "r0_scale_inv_g06": {"events_identical": True, "tracks_exact": True, "track_partition_ari": 1.0, "max_dt_on": 0.0, "max_dt_off": 0.0},
            "r0_06_multishift": {"shifts": {k: {"clack_ev": 1, "trem_ev": 2} for k in R0_06_MULTISHIFT_IDS}, "max_clack_ev": 1, "max_trem_ev": 2},
            "same_pitch_overlaps": 0, "nonpos_dur_events": 0, "short_lt_40ms_events": sh, "short_lt_40ms_non_eof": 0,
            "tier_a_per_item": [
                {"excerpt_id": "M6_07_ctrl_bright_single_no_oct", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M6_08_ctrl_solo_then_chord_no_oct", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M7_08_ctrl_single_pluck_no_oct_async", "extra": {"oct_halluc_ev": 0}},
                {"excerpt_id": "M7_06_ctrl_staccato_restrike_no_merge", "extra": {"same_pitch_ev": 6, "m50_tp": 6}},
                {"excerpt_id": "M7_10_ctrl_perc_bleed_sparse", "extra": {"fp_ev": 3}},
                {"excerpt_id": "M1_08_ctrl_2trk_mod_bed_only", "extra": {"fp_ev": 0}},
                {"excerpt_id": "M3_05_ctrl_linked_stack_1trk", "k_hat": 1},
                {"excerpt_id": "M8_05_ctrl_vibrato_no_chatter_cross", "same_pitch_gaps_le_200ms_same_trk": 0, "same_pitch_gaps_le_200ms_cross_trk": 0, "n_pred": 2, "n_gt": 4},
                {"excerpt_id": "M8_06_ctrl_dry_fm_harm_bloom_no_oct", "m50": m806_m, "extra": {"oct_halluc_ev": b806, "twelfth_halluc_ev": 0}},
                {"excerpt_id": "M9_12_ctrl_m8_06_shift_p1", "m50": m912_m, "extra": {"oct_halluc_ev": b912, "twelfth_halluc_ev": 0}},
                {"excerpt_id": "M9_10_ctrl_wet_fm_bloom_no_oct", "m50": 0.75, "extra": {"oct_halluc_ev": b910, "twelfth_halluc_ev": 0}},
                {"excerpt_id": "M8_09_ctrl_2trk_simul_oct_double", "k_hat": k809, "off50": 1.0, "extra": {"upper_oct_rec": u_rec}},
                {"excerpt_id": "M9_01_ctrl_clean_4trk_wide", "k_hat": 4},
                {"excerpt_id": "M9_02_ctrl_4trk_tightpan", "k_hat": 3},
                {"excerpt_id": "M9_03_ctrl_homorhythmic_noncoll_5th", "k_hat": 2},
                {"excerpt_id": "M9_04_ctrl_copan_amfm_indep_2trk", "k_hat": 1},
                {"excerpt_id": "M9_05_ctrl_2hand_piano_1trk", "k_hat": 2},
                {"excerpt_id": "M9_06_ctrl_rolled_chord_1trk", "k_hat": k906, "m50": m906},
                {"excerpt_id": "M9_11_sub_a0_bass", "extra": {"sub_a0_rec": 0.0}},
            ],
        }
    os_ok = {"F3_SKIRT": {"max_abs_diff": 0.0, "same_sign": True}, "F3_FRAME": {"max_abs_diff": 0.0, "same_sign": True}}
    sw_ok = {"n_checked": 40, "max_note_diff": 0.0, "min_clust_ari": 1.0}
    a1 = _mk_arm(0.20, 0.04, 0.26, 0.08, 0.12, 0.70, tp50=800, ur=0.14)
    a2 = _mk_arm(0.22, 0.05, 0.37, 0.18, 0.36, 0.78, tp50=1000, ur=0.17)
    a3 = _mk_arm(0.23, 0.05, 0.38, 0.19, 0.35, 0.79, tp50=1050, ur=0.18)
    a5 = _mk_arm(0.2448, 0.0560, 0.4036, 0.1960, 0.3081, 0.7931, tp50=1200, ur=0.205, m5=1.0, m8=0.75, m9=0.73, b806=6, b912=6, b910=6, m806_m=0.36, m912_m=0.18, k809=1)
    ac = _mk_arm(0.5075, 0.2585, 0.6381, 0.4456, 0.6362, 0.9293, tp50=2800, ur=0.486, m5=0.7917, m8=0.94, m9=0.89, k809=2)
    sc, s5d, gc, cf, ba, v, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert v == "PASS (promote B4)" and all(sc.values()) and all(gc.values()) and all(cf.values()) and ba and s5d["n_gating_clauses"] == 13
    # Non-vacuous M8_09 k_hat == 2: k_hat = 1 MUST FAIL S5 even when B3 k_hat = 1 (`[P-B1]/[M-B1]`)
    ac_k1 = _mk_arm(0.5075, 0.2585, 0.6381, 0.4456, 0.6362, 0.9293, tp50=2800, ur=0.486, m5=0.7917, m8=0.94, m9=0.89, k809=1)
    sc_k1, s5d_k1, _, _, _, v_k1, _ = evaluate_f010_gates(a1, a2, a3, a5, ac_k1, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert (not s5d_k1["gating_clauses"]["m8_09_upper_oct_rec_ok"]) and (not sc_k1["S5_controls_traps_density"]) and v_k1 == "FAIL (keep B3)"
    # Non-B3-coupled M9_06 k_hat == 1 (`[P-N5]`)
    a5_k906_2 = _mk_arm(0.2448, 0.0560, 0.4036, 0.1960, 0.3081, 0.7931, tp50=1200, ur=0.205, k809=1, k906=2)
    ac_k906_2 = _mk_arm(0.5075, 0.2585, 0.6381, 0.4456, 0.6362, 0.9293, tp50=2800, ur=0.486, k809=2, k906=2)
    sc_906, s5d_906, _, _, _, v_906, _ = evaluate_f010_gates(a1, a2, a3, a5_k906_2, ac_k906_2, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert (not s5d_906["gating_clauses"]["m9_06_rolled_chord_ok"]) and (not sc_906["S5_controls_traps_density"]) and v_906 == "FAIL (keep B3)"
    # Live coverage floors: swap n_checked=39 fails S2; oracle_k checked=35 fails S4 (`[A-B1]/[C-B1]/[M-B2]`)
    sc_sw39, _, _, _, _, v_sw39, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, {"n_checked": 39, "max_note_diff": 0.0, "min_clust_ari": 1.0}, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert (not sc_sw39["S2_scale_swap_silence_oracle_inv"]) and v_sw39 == "FAIL (keep B3)"
    sc_ok35a, _, _, _, _, v_ok35a, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 35, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    sc_ok35b, _, _, _, _, v_ok35b, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 35, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert (not sc_ok35a["S4_zero_collapse"]) and v_ok35a == "FAIL (keep B3)" and (not sc_ok35b["S4_zero_collapse"]) and v_ok35b == "FAIL (keep B3)"
    # Pruning-only blocked even with big F1 lift
    ac_pr = _mk_arm(0.30, 0.15, 0.45, 0.30, 0.45, 0.85, tp50=1190, ur=0.200)
    _, _, gc_pr, _, _, v_pr, _ = evaluate_f010_gates(a1, a2, a3, a5, ac_pr, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 0.001, "mean_diff_4dp": 0.0552}, True)
    assert (not gc_pr["G1_confirmatory_all36_m50_snd"]) and v_pr == "FAIL (keep B3)"
    # PARTIAL (promote B4): +0.0180 significant lift (< +0.0250 PASS bar); M5 < 0.50 blocks PARTIAL (promote B4) (`[Mu-N3]`)
    ac_pp = _mk_arm(0.2628, 0.12, 0.44, 0.25, 0.40, 0.84, tp50=1350, ur=0.230, m5=0.75)
    _, _, _, _, _, v_pp, _ = evaluate_f010_gates(a1, a2, a3, a5, ac_pp, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 0.01, "mean_diff_4dp": 0.0180}, True)
    assert v_pp == "PARTIAL (promote B4)"
    ac_m5low = _mk_arm(0.2628, 0.12, 0.44, 0.25, 0.40, 0.84, tp50=1350, ur=0.230, m5=0.40)
    _, _, _, _, _, v_m5low, _ = evaluate_f010_gates(a1, a2, a3, a5, ac_m5low, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 0.01, "mean_diff_4dp": 0.0180}, True)
    assert v_m5low == "PARTIAL (keep B3)"
    # Non-significant -> PARTIAL (keep B3)
    _, _, _, _, _, v_pk, _ = evaluate_f010_gates(a1, a2, a3, a5, ac_pp, "all_36", os_ok, 0.0, 0.0, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 0.12, "mean_diff_4dp": 0.0180}, True)
    assert v_pk == "PARTIAL (keep B3)"
    # Swap failure -> S2 fails -> FAIL (keep B3)
    _, _, _, _, _, v_sw, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, {"n_checked": 40, "max_note_diff": 0.01, "min_clust_ari": 1.0}, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert v_sw == "FAIL (keep B3)"
    # Drift failure -> S3 fails -> FAIL (keep B3)
    _, _, _, _, _, v_dr, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.001, sw_ok, 0, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert v_dr == "FAIL (keep B3)"
    # Digital silence failure -> S2 fails -> FAIL (keep B3)
    _, _, _, _, _, v_ds, _ = evaluate_f010_gates(a1, a2, a3, a5, ac, "all_36", os_ok, 0.0, 0.0, sw_ok, 1, 0, 36, 0, 36, 0, {"p1_gt": 1e-10, "mean_diff_4dp": 0.2627}, True)
    assert v_ds == "FAIL (keep B3)"
    print("[ST 07/21] PASS S1..S5 (non-vacuous M8_09 k_hat==2, M9_06 k_hat==1, live 40/36 coverage floors), G1..G6, C1..C6")
    print("[ST 08/21] PASS 4-branch F-010 verdict (PASS/PARTIAL-promote+M5>=0.50/PARTIAL-keep/FAIL & pruning block)")

    # [09/21] Non-finite checker
    assert _check_nonfinite({"a": 1.0, "b": np.float32(2.0), "c": "ok"}) == 0
    assert _check_nonfinite({"a": float("nan"), "b": np.float32("inf"), "c": "NaN", "d": ["-inf"]}) == 4
    print("[ST 09/21] PASS Recursive non-finite checker (float, np.floating, strings)")

    # [10/21] Leak scanner (startup probe + sfz schema exemptions vs real leaks + literal at-sign)
    probe_txt = json.dumps(_build_startup_leak_probe_obj(), sort_keys=True)
    assert _zero_leak_scan({"startup_probe.json": probe_txt}, ["secret_slug_99"], ["g06_blind_v6", "my_priv_dir_xyz"], ["Super Warm Pad"], ["987654321"], ["sfz"]) == []
    for bad in ('"engine": "sfz"', '"foo_sfz_bar"', '{"patch": "cool_n_sfz_tracks_pad"}', '"vsco"', '"gdrive_client"', '"r71_external_corpora"', '"secret_slug_99"', '"my_priv_dir_xyz"', '"Super Warm Pad"', '"987654321"', '"k' + 'eyscape"', '"\x40director"'):
        assert len(_zero_leak_scan({"b.json": bad}, ["secret_slug_99"], ["my_priv_dir_xyz"], ["Super Warm Pad"], ["987654321"], ["sfz"])) >= 1, f"Missed leak: {bad}"
    print("[ST 10/21] PASS Leak scanner (E82-G2 full startup probe, sfz schema exemptions, at-signs, dynamic secrets)")

    # [11/21] Fail-closed _check_seal_unopened (incl. E82-G1/E86-G1 dict/list file_hashes & file_sha256)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        def _w(nm: str, obj: Any) -> Path:
            fp = tp / nm
            fp.write_bytes(to_lf_bytes(json.dumps(obj)))
            return fp
        assert _check_seal_unopened(_w("ok_d.json", {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "private_seed": "12345678", "file_sha256": {"a": "b"}}), False)["ok"]
        assert _check_seal_unopened(_w("ok_l.json", {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "private_seed": "12345678", "file_hashes": ["abc"]}), False)["ok"]
        for bad_obj in (
            {"blind_v6_queries_opened": False, "permanently_retired": False, "private_seed": "12345678"},
            {"blind_v6_queries_opened": 1, "permanently_retired": False, "private_seed": "12345678"},
            {"blind_v6_queries_opened": 0, "permanently_retired": True, "private_seed": "12345678"},
            {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 1, "private_seed": "12345678"},
            {"blind_v6_queries_opened": 0, "permanently_retired": False},
            {"blind_v6_queries_opened": 0, "permanently_retired": False, "private_seed": "12345678", "file_sha256": 123},
        ):
            r_ok = True
            try:
                r_ok = _check_seal_unopened(_w("bad.json", bad_obj), False)["ok"]
            except AssertionError:
                r_ok = False
            assert not r_ok, f"Seal should fail closed: {bad_obj}"
    print("[ST 11/21] PASS Fail-closed _check_seal_unopened (bool/opened/retries/missing seed/E86-G1)")

    # [12/21] R0 sanitize, overlap/dur 4-tuple, oct_halluc_dur_s, _contains_post_d15_key
    sr0 = _sanitize_r0({"max_dt_on": float("inf"), "max_dt_off": 0.0})
    assert sr0["max_dt_on"] is None and sr0["max_dt_off"] == 0.0
    assert _same_pitch_overlaps_and_dur([{"pitch_midi": 60, "onset_s": 0.0, "offset_s": 0.02}, {"pitch_midi": 60, "onset_s": 0.98, "offset_s": 1.0}], 1.0) == (0, 0, 2, 1)
    assert _oct_halluc_dur_s([{"pitch_midi": 60}], [{"pitch_midi": 72, "onset_s": 0.1, "offset_s": 0.35}, {"pitch_midi": 48, "onset_s": 0.0, "offset_s": 0.1}]) == 0.35
    assert _contains_post_d15_key({"a": {"_post_d15_pending": True}}) and not _contains_post_d15_key({"a": {"x": 1}})
    print("[ST 12/21] PASS R0 sanitize, 4-tuple overlap/dur, oct_halluc_dur_s & _post_d15 check")

    # [13/21] Atomic opaque progress.json write & unlink
    with tempfile.TemporaryDirectory() as td:
        pp = Path(td) / "progress.json"
        _write_progress_atomic(pp, "phase_a", 3, 113, 8, t0, 42)
        pj = load_json_strict(pp)
        assert pj["phase"] == "phase_a" and pj["done_count"] == 3 and pj["last_completed_idx"] == 42
        _unlink_with_retry(pp)
        assert not pp.exists()
    print("[ST 13/21] PASS Atomic opaque progress.json write & unlink")

    # [14/21] Load 13/13 frozen observers + G06 dev scorer & verify B3 quadruple guard
    obs_g5s3 = _load_mod_sha_verified("g05_s3_st6", P["G05_S3"], EXPECTED_PUBLIC_SHAS["G05_S3"])
    ev_g06 = _load_mod_sha_verified("ev_g06_st6", P["eval_g06_dev"], EXPECTED_PUBLIC_SHAS["eval_g06_dev"])
    ev_g05 = _load_mod_sha_verified("ev_g05_st6", P["eval_g05_dev"], EXPECTED_PUBLIC_SHAS["eval_g05_dev"])
    par = obs_g5s3.load_parents(verify_sha=True, branch_dir=P["branch"])
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
    b3_s3b, b3_g4, b3_s2, b3_s3 = build_and_assert_b3_cfgs(par["g04_s3"], s3_par)
    print("[ST 14/21] PASS 13/13 frozen observers & G06 scorer loaded; B3 quadruple guard verified")

    # [15/21] Load frozen H1_V74 model (`eb40b75e...`) on CPU
    import torch
    _, m7_mod, dec_mod, model = _load_h1_v74_model_cpu(P["branch"])
    n_p = sum(p.numel() for p in model.parameters())
    assert n_p == 7642719, f"Unexpected H1_V74 param count: {n_p}"
    print(f"[ST 15/21] PASS Frozen H1_V74 model loaded on CPU ({n_p:,} params)")

    # [16/21] Paired stats G06 + Clopper-Pearson
    ps = ev_g06._paired_stats_g06([0.50, 0.55, 0.45, 0.60], [0.25, 0.30, 0.25, 0.35], ev_g05, rng_seed=BOOT_SEED, n_boot=500)
    assert ps["wtl"] == "4/0/0" and "loo_med_diff" in ps and "trimmed10_mean_diff" in ps
    cp_lo, cp_hi = ev_g06._clopper_pearson(24, 36)
    assert cp_lo is not None and cp_hi is not None and 0.49 < cp_lo < 0.67 < cp_hi < 0.82
    print("[ST 16/21] PASS G06 paired stats (W/T/L, LOO, trim10) & Clopper-Pearson 95% CI")

    # [17/21] Synthetic live uncached mini-inference (B1, B2, G03-S2, B3, H1_V74 single-pass + c^0 + L<->R + 0 drift)
    sr = 48000
    t = np.arange(int(0.8 * sr), dtype=np.float64) / sr
    sig1 = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) * ((t >= 0.1) & (t <= 0.6))
    sig2 = 0.20 * np.sin(2.0 * math.pi * 330.0 * t) * ((t >= 0.15) & (t <= 0.65))
    wav = np.stack([sig1 + 0.3 * sig2, 0.3 * sig1 + sig2], axis=1)
    b1, s3a, g03_s2, g04_s2, g04_s3 = par["b1"], par["s3a"], par["g03_s2"], par["g04_s2"], par["g04_s3"]
    bb1 = b1.MultiResParsevalBankS3(sr=sr)
    cb1 = b1.calibrate_s3_zero_shot(bb1)
    cals_g3 = g03_s2.build_calibrations(s3_par)
    cg4 = g04_s3.calibrate_g04s3_zero_shot(g04_s2.calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
    bs3 = cals_g3["bank48"]
    b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
    g03_s2.run_g03s2_track(wav, bs3, cals_g3["cal48"], g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8), parents=s3_par, fe_in=None, fe10_in=None, return_grid=False)
    _, _, dg_b3 = g04_s3.run_g04s3_track(wav=wav, bank=bs3, cal=cg4, s2_cfg=b3_s2, s3b_cfg=b3_s3b, g4_cfg=b3_g4, s3_cfg=b3_s3, parents=s3_par, fe_in=None, fe10_in=None, return_grid=False, proxy_cache=None, nmf_model_in=None)
    assert int(dg_b3["proxy"].get("n_proxy_cache_hits", 0)) == 0
    rm05, rr05, rfp05, _, _ = dec_mod.transcribe_v74_single_pass_all(model, wav * 0.5, device=torch.device("cpu"), sr=sr)
    rm20, _, _, _, _ = dec_mod.transcribe_v74_single_pass_all(model, wav * 2.0, device=torch.device("cpu"), sr=sr)
    rmsw, _, _, _, _ = dec_mod.transcribe_v74_single_pass_all(model, wav[:, ::-1].copy(), device=torch.device("cpu"), sr=sr)
    ev3a = _load_mod_sha_verified("ev3a_st6", P["eval_g06_s3a"], EXPECTED_PUBLIC_SHAS["eval_g06_s3a"])
    assert len(rm05) > 0 and _event_inv_delta(rm05, rm20) == 0.0 and _event_inv_delta(rm05, rmsw) == 0.0
    assert _event_inv_delta(rm05, rfp05) == 0.0 and _event_inv_delta(rm05, rr05) == 0.0
    assert ev3a._clust_partition_ari(rm05, rm20) == 1.0 and ev3a._clust_partition_ari(rm05, rmsw) == 1.0
    print("[ST 17/21] PASS Synthetic live uncached mini-inference (B1..B3 + H1_V74 c^0/swap/0-drift exact)")

    # [18/21] 8/8 Digital silence on H1_V74 == 0 at BOTH 44100 Hz AND 48000 Hz (`[A-N1]/[P-N3]`)
    for sr_z in (44100, 48000):
        for dur_z in (0.5, 1.0, 1.5, 2.0):
            wz = np.zeros((int(round(dur_z * sr_z)), 2), dtype=np.float64)
            outs_z = dec_mod.transcribe_v74_single_pass_all(model, wz, device=torch.device("cpu"), sr=sr_z)
            assert sum(len(x) for x in outs_z) == 0
    print("[ST 18/21] PASS 8/8 synthetic digital silence == 0 events on H1_V74 (44.1 kHz & 48 kHz)")

    # [19/21] Verify REQUIRED_31_CONTROLS exact match against G06 tier_a_dev
    ma_dev = load_json_strict(P["g06_ta_dev_manifest"])
    dev_ctrls = sorted(str(r["excerpt_id"]) for r in ma_dev["records"] if bool(r.get("is_control")))
    assert dev_ctrls == sorted(REQUIRED_31_CONTROLS), f"REQUIRED_31_CONTROLS mismatch on dev!"
    print("[ST 19/21] PASS REQUIRED_31_CONTROLS exact match (31/31) against G06 tier_a_dev")

    # [20/21] Worker crash detection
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
    print("[ST 20/21] PASS Worker crash detection (os._exit(17))")

    # [21/21] Post-seal E88-G1 pitch-confusion + [21, 108] oct_f1 + exact_chord_frame_rate (`[Mu-F010-B1]`)
    gt_syn = [
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.50},
        {"pitch_midi": 64, "onset_s": 0.10, "offset_s": 0.50},
        {"pitch_midi": 67, "onset_s": 0.60, "offset_s": 0.90},
        {"pitch_midi": 55, "onset_s": 1.00, "offset_s": 1.30},
        {"pitch_midi": 48, "onset_s": 1.40, "offset_s": 1.70},
        {"pitch_midi": 50, "onset_s": 1.80, "offset_s": 2.00},
    ]
    pr_syn = [
        {"pitch_midi": 60, "onset_s": 0.11, "offset_s": 0.50},  # exact
        {"pitch_midi": 76, "onset_s": 0.10, "offset_s": 0.50},  # +12 of 64
        {"pitch_midi": 91, "onset_s": 0.60, "offset_s": 0.90},  # +24 of 67
        {"pitch_midi": 62, "onset_s": 1.00, "offset_s": 1.30},  # +7 of 55
        {"pitch_midi": 51, "onset_s": 1.40, "offset_s": 1.70},  # other_pc of 48
        # 50 missing -> fn
    ]
    it_d = _score_tb_pitch_and_chord_item(gt_syn, pr_syn, dur_s=2.1)
    ag_d = _agg_tb_pitch_and_chord_slice([it_d], seed=20260621, n_shuf=50)
    assert ag_d["exact_snd"] == 1 and ag_d["pm12"] == 1 and ag_d["pm24"] == 1 and ag_d["pm7_19"] == 1 and ag_d["other_pc"] == 1 and ag_d["fn"] == 1
    assert sum(ag_d[k] for k in ("exact_snd", "pm12", "pm24", "pm7_19", "other_pc", "fn")) == ag_d["n_gt_88"] == 6
    assert 0.0 <= ag_d["oct_f1_21_108"] <= 1.0 and 0.0 <= ag_d["exact_chord_frame_rate"] <= 1.0 and ag_d["oct_f1_21_108"] > ag_d["snd_f1_21_108"]
    print("[ST 21/21] PASS Post-seal E88-G1 pitch-confusion + [21,108] oct_f1 + chance-corr + exact_chord_frame_rate")
    print(f"\nALL 21/21 SELFTESTS PASSED in {time.perf_counter() - t0:.2f}s (0 blind_v6 reads)")
    return 0


# ---------------------------------------------------------------------------
# Main (Two-Phase Hermetic Evaluation + Dynamic Phase B LPT)
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    sys.dont_write_bytecode = True
    t_all = time.perf_counter()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DISABLE_GPU_DSP"] = "1"
    assert __debug__, "Must NOT run with -O / PYTHONOPTIMIZE"

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    _validate_cli_and_args(args)

    P = _paths()
    forb_main = FORBIDDEN_MAIN + (("tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6", _PRIV_TOK) if args.dev_smoke else ())
    install_audit_guard(forb_main, label="BLIND_V6_MAIN", allow_public_receipts=True, worker_audio_only_blind=False)

    out_dir = (args.out_dir if args.out_dir is not None else P["default_out"]).resolve()
    if args.dev_smoke and ("blind_v6" in out_dir.name.lower() or "blind_eval" in out_dir.name.lower()):
        raise ValueError("--dev-smoke --out-dir basename MUST NOT contain 'blind_v6' or 'blind_eval'")
    out_low = str(out_dir).replace("\\", "/").lower()
    if "ab-lab" in out_low or "immutable_export" in out_low:
        raise ValueError(f"Forbidden --out-dir outside branch: {out_dir}")

    ta_dir = args.tier_a_dir.resolve()
    tb_dir = args.tier_b_dir.resolve()
    ta_man_p = ta_dir / "manifest.json"
    tb_man_p = tb_dir / "manifest.json"
    pfx = "dev_smoke" if args.dev_smoke else "blind_v6"
    pred_path = out_dir / f"{pfx}_predictions.json"
    seal_path = out_dir / "pre_grade_seal.json"
    res_path = out_dir / f"g06_{pfx}_results.json"
    rec_path = out_dir / "recount_receipt.json"
    ret_path = out_dir / "blind_v6_retirement_receipt.json"
    canon_ret_path = P["default_out"] / "blind_v6_retirement_receipt.json"
    prog_path = out_dir / "progress.json"

    # Start guard (live mode ONLY; `[C-N6]` explicit benchmarks containment check)
    if not args.dev_smoke:
        br_res = P["branch"].resolve()
        st_res = P["study"].resolve()
        bm_res = br_res / "benchmarks"
        if (
            not out_dir.is_relative_to(br_res)
            or out_dir.is_relative_to(bm_res)
            or out_dir in (br_res, st_res)
            or _PRIV_TOK in out_low
            or "/benchmarks" in out_low
        ):
            raise ValueError(f"Live mode --out-dir must be a dedicated study output subdir: {out_dir}")
        for guard_p in (ret_path, canon_ret_path, rec_path, seal_path, pred_path, res_path):
            if guard_p.exists():
                raise RuntimeError(f"[F-010 START GUARD] Refusing re-run; existing artifact: {guard_p.name}")

    # Tracked files PRE-SHA check
    tracked_files: Dict[str, Path] = {k: P[k] for k in EXPECTED_PUBLIC_SHAS}
    tracked_files["eval_g06_blind_v6"] = P["self"]
    if not args.dev_smoke:
        tracked_files["f010_pre_blind_lock"] = P["lock"]
        tracked_files["g06_priv_seal_a"] = args.private_seal_a.resolve()
        tracked_files["g06_priv_seal_b"] = args.private_seal_b.resolve()
        tracked_files["manifest_a"] = ta_man_p
        tracked_files["manifest_b"] = tb_man_p
    else:
        if P["lock"].exists():
            tracked_files["f010_pre_blind_lock"] = P["lock"]
        tracked_files["manifest_a"] = ta_man_p
        tracked_files["manifest_b"] = tb_man_p

    sha_pre = {k: sha256_file(v) for k, v in tracked_files.items()}
    for k, exp in EXPECTED_PUBLIC_SHAS.items():
        if sha_pre[k] != exp:
            raise RuntimeError(f"[F-010] Public SHA mismatch {k}: {sha_pre[k]} != {exp}")
    if not args.dev_smoke:
        for k, exp in EXPECTED_LIVE_SHAS.items():
            if sha_pre[k] != exp:
                raise RuntimeError(f"[F-010] Live SHA mismatch {k}: {sha_pre[k]} != {exp}")
        if sha_pre["f010_pre_blind_lock"] != args.expected_lock_sha.strip().lower():
            raise RuntimeError(f"[F-010] --expected-lock-sha mismatch: {sha_pre['f010_pre_blind_lock']}")
        if sha_pre["eval_g06_blind_v6"] != args.expected_eval_sha.strip().lower():
            raise RuntimeError(f"[F-010] --expected-eval-sha mismatch: {sha_pre['eval_g06_blind_v6']}")
    else:
        for k, exp in EXPECTED_DEV_MANIFEST_SHAS.items():
            if sha_pre[k] != exp:
                raise RuntimeError(f"[F-010 dev-smoke] Dev manifest SHA mismatch {k}: {sha_pre[k]} != {exp}")

    # Fail-closed unopened seal checks + collect private dir & seed secrets
    priv_tokens: List[str] = []
    seed_secrets: List[str] = []
    seal_extra_secrets: List[str] = []
    pub_sa_chk = _check_seal_unopened(P["g06_seal_a"], is_public=True)
    pub_sb_chk = _check_seal_unopened(P["g06_seal_b"], is_public=True)
    seals_unopened_ok = bool(pub_sa_chk["ok"] and pub_sb_chk["ok"])
    if not args.dev_smoke:
        prv_sa_p = args.private_seal_a.resolve()
        prv_sb_p = args.private_seal_b.resolve()
        prv_sa_chk = _check_seal_unopened(prv_sa_p, is_public=False)
        prv_sb_chk = _check_seal_unopened(prv_sb_p, is_public=False)
        seals_unopened_ok = bool(seals_unopened_ok and prv_sa_chk["ok"] and prv_sb_chk["ok"])
        assert seals_unopened_ok, "[F-010] One or more G06 seals are already opened/retired!"
        for s in (prv_sa_chk["seed"], prv_sb_chk["seed"]):
            if s:
                seed_secrets.append(s)
        assert len(seed_secrets) >= 2, "[F-010] Failed to extract both private seeds!"
        for sn in (prv_sa_p.name, prv_sb_p.name):
            if sn and len(sn) >= 6:
                priv_tokens.append(sn)
        pub_known_hashes: Set[str] = set(EXPECTED_PUBLIC_SHAS.values()) | set(EXPECTED_LIVE_SHAS.values())
        for psp in (P["g06_seal_a"], P["g06_seal_b"]):
            pd_pub = load_json_strict(psp)
            for hk in ("file_sha256", "file_hashes"):
                pub_known_hashes.update(_extract_hashes_from_field(pd_pub.get(hk)))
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
            for hk in ("file_sha256", "file_hashes"):
                for fv in _extract_hashes_from_field(qd.get(hk)):
                    if fv not in pub_known_hashes:
                        seal_extra_secrets.extend((fv, fv[:12]))
        for dp in (ta_dir, tb_dir, prv_sa_p.parent, prv_sb_p.parent):
            for part in dp.parts:
                if part and len(part) >= 6 and part.lower() not in SAFE_DIR_SKIP_TOKENS:
                    priv_tokens.append(part)
        # Fail-fast `E82-G2` startup leak-scanner probe BEFORE spawning workers
        probe_hits = _zero_leak_scan(
            {"startup_probe.json": json.dumps(_build_startup_leak_probe_obj(), sort_keys=True)},
            dynamic_secrets=seal_extra_secrets, private_dir_tokens=priv_tokens,
            patch_name_secrets=[], seed_secrets=seed_secrets, engine_secrets=["sfz"],
        )
        if probe_hits:
            raise RuntimeError(f"[F-010 STARTUP PROBE FAILED] {probe_hits}")
    else:
        assert seals_unopened_ok, "[F-010 dev-smoke] Public G06 seals unexpectedly opened!"

    # Assert strict int `topup_used == 0` in `g06_expansion_summary_public.json` (`[C-B2]`)
    exp_sum_doc = load_json_strict(P["g06_expansion_summary_public"])
    tu_val = exp_sum_doc.get("topup_used")
    topup_used_zero = bool(type(tu_val) is int and tu_val == 0)
    assert topup_used_zero, f"[F-010] Expected strict int topup_used == 0, got {tu_val!r}"

    disk_anchor = out_dir.anchor or "C:\\"
    c_free_pre = round(shutil.disk_usage(disk_anchor).free / 1e9, 3)
    assert c_free_pre >= 10.0, f"Disk free {c_free_pre} GB < 10.0 GB floor!"
    free_ram_gb_pre, avail_commit_gb_pre = _get_win32_mem_gb()
    print(f"[eval_g06_blind_v6] Pre-flight disk={c_free_pre}GB free_ram={free_ram_gb_pre}GB avail_commit={avail_commit_gb_pre}GB", flush=True)

    # Load frozen modules (SHA-verified) & build zero-shot synthetic calibrations once
    obs_g5s3_m = _load_mod_sha_verified("g05_s3_m6", P["G05_S3"], EXPECTED_PUBLIC_SHAS["G05_S3"])
    ev_g06 = _load_mod_sha_verified("ev_g06_m6", P["eval_g06_dev"], EXPECTED_PUBLIC_SHAS["eval_g06_dev"])
    ev_g05 = _load_mod_sha_verified("ev_g05_m6", P["eval_g05_dev"], EXPECTED_PUBLIC_SHAS["eval_g05_dev"])
    ev_g04 = _load_mod_sha_verified("ev_g04_m6", P["eval_g04_dev"], EXPECTED_PUBLIC_SHAS["eval_g04_dev"])
    ev_g03 = _load_mod_sha_verified("ev_g03_m6", P["eval_g03_dev"], EXPECTED_PUBLIC_SHAS["eval_g03_dev"])
    ev_g02 = _load_mod_sha_verified("ev_g02_m6", P["eval_g02_dev"], EXPECTED_PUBLIC_SHAS["eval_g02_dev"])
    ev_s2 = _load_mod_sha_verified("ev_s2_m6", P["eval_g02_s2"], EXPECTED_PUBLIC_SHAS["eval_g02_s2"])
    par_m = obs_g5s3_m.load_parents(verify_sha=True, branch_dir=P["branch"])
    s3_par_m = {k: par_m[k] for k in par_m if k not in ("g04_s3", "g05_s1", "g05_s2")}
    build_and_assert_b3_cfgs(par_m["g04_s3"], s3_par_m)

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
    print(f"[eval_g06_blind_v6] Calibrations built in {cal_wall}s (0 real audio)", flush=True)

    # Phase A: load sanitized headers ONLY (NO notes/tracks/rest stored in Phase A dicts!)
    ma_raw = load_json_strict(ta_man_p)
    mb_raw = load_json_strict(tb_man_p)
    split_a, split_b = str(ma_raw.get("split", "")), str(mb_raw.get("split", ""))
    manifest_splits_checked = {"manifest_a": split_a, "manifest_b": split_b}
    if not args.dev_smoke:
        assert split_a == "blind_v6" and split_b == "blind_v6", f"Live split mismatch: {manifest_splits_checked}"
        for m_doc in (ma_raw, mb_raw):
            sv = str(m_doc.get("seed", "")).strip()
            if sv and sv != "PRIVATE_SEALED" and sv.isdigit() and len(sv) >= 6:
                seed_secrets.append(sv)
    else:
        assert split_a == "dev" and split_b == "dev" and "blind" not in split_a.lower() and "blind" not in split_b.lower()
    splits_ok = True

    ta_recs = list(ma_raw["records"])
    if args.dev_smoke and args.smoke_limit_a > 0:
        must_set = set(REQUIRED_31_CONTROLS) | {"M3_01_2trk_poly_rest_octleap", "M2_06_overlap_rel_plate_m8dB", "M9_11_sub_a0_bass"}
        must = [r for r in ta_recs if r["excerpt_id"] in must_set]
        rest = [r for r in ta_recs if r not in must]
        ta_recs = (must + rest)[:max(len(must), int(args.smoke_limit_a))]
    tb_hdrs = list(mb_raw["arrangements"])
    if args.dev_smoke and args.smoke_limit_b > 0:
        tb_hdrs = tb_hdrs[:int(args.smoke_limit_b)]

    if not args.dev_smoke:
        assert len(ta_recs) == EXPECTED_BLIND_COUNTS["n_ta"], f"Expected 77 TA, got {len(ta_recs)}"
        assert len(tb_hdrs) == EXPECTED_BLIND_COUNTS["n_tb"], f"Expected 36 TB, got {len(tb_hdrs)}"
        present_eids = {str(r["excerpt_id"]) for r in ta_recs}
        present_ctrls = {str(r["excerpt_id"]) for r in ta_recs if bool(r.get("is_control"))}
        missing_c = sorted(set(REQUIRED_31_CONTROLS) - present_eids)
        unflagged_c = sorted(set(REQUIRED_31_CONTROLS) - present_ctrls)
        assert not missing_c, f"Missing required controls: {missing_c}"
        assert not unflagged_c, f"Controls missing is_control=True: {unflagged_c}"
        assert len(present_ctrls) == 31, f"Expected 31 is_control=True items, got {len(present_ctrls)}"
    controls_ok = True

    sort_items: List[Tuple[int, float, Dict[str, Any]]] = []
    ta_pub: Dict[str, Dict[str, Any]] = {}
    tb_pub: Dict[str, Dict[str, Any]] = {}
    tb_slug_map: Dict[str, str] = {}
    phase_a_secrets: List[str] = list(seal_extra_secrets)
    seen_ids: Set[str] = set()
    id_pat = re.compile(r"^g6d_\d{2}$" if args.dev_smoke else r"^g6b_\d{2}$")

    for rec in ta_recs:
        eid = str(rec["excerpt_id"])
        key = f"TA::{eid}"
        dur_s = float(rec["duration_s"])
        if rec.get("audio_sha256") and not args.dev_smoke:
            sv = str(rec["audio_sha256"])
            phase_a_secrets.extend((sv, sv[:12]))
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
            "audio_abs": w_it["audio_abs"], "sr": w_it["sr"], "scale": 1.0,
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
                sv = str(hdr["audio_sha256"])
                phase_a_secrets.extend((sv, sv[:12]))
        w_it = {
            "audio_abs": str((tb_dir / hdr["audio_relpath"]).resolve()),
            "is_long": True,
            "key": key,
            "scale": FS_WAV,
            "sr": int(hdr.get("native_sr", 48000)),
            "suite": "TB",
        }
        sort_items.append((0, -dur_s, w_it))
        tb_pub[key] = {
            "arrangement_id": arr_id, "archetype": int(hdr["archetype"]),
            "duration_s": dur_s, "n_tracks": int(hdr["n_tracks"]),
            "shift_semis": int(hdr.get("shift_semis", 0)),
            "is_native_s0": bool(hdr.get("is_native_s0", int(hdr.get("shift_semis", 0)) == 0)),
            "is_tight_pan": bool(hdr.get("is_tight_pan", False)),
            "is_faithful_mix": bool(hdr.get("is_faithful_mix", False)),
            "is_short_med_release": hdr.get("is_short_med_release"),
            "is_crisp_attack": bool(hdr.get("is_crisp_attack", False)),
            "is_crisp_release": bool(hdr.get("is_crisp_release", False)),
            "env": hdr.get("env"),
            "median_ioi_ms": hdr.get("median_ioi_ms"),
            "n_sfz_tracks": int(hdr.get("n_sfz_tracks", 0)),
            "audio_abs": w_it["audio_abs"], "sr": w_it["sr"], "scale": FS_WAV,
        }

    del ma_raw, mb_raw
    sort_items.sort(key=lambda x: (x[0], x[1], x[2]["key"]))
    ordered_w_items = [x[2] for x in sort_items]
    n_total_items = len(ordered_w_items)

    # Shuffled opaque indices for non-leaking `progress.json`
    rng_op = random.Random(20260621)
    op_idxs = list(range(n_total_items))
    rng_op.shuffle(op_idxs)
    opaque_idx_by_key = {it["key"]: oi for it, oi in zip(ordered_w_items, op_idxs)}

    out_dir.mkdir(parents=True, exist_ok=True)
    mode_lbl = "DEV_SMOKE" if args.dev_smoke else "LIVE_BLIND_V6"
    n_w = min(int(args.workers), max(1, n_total_items))
    n_h1 = min(int(args.h1_workers), max(1, n_total_items))
    print(f"[eval_g06_blind_v6] Starting {mode_lbl}: {len(ta_pub)} TA + {len(tb_pub)} TB = {n_total_items} items, h1_workers={n_h1}, param_workers={n_w}", flush=True)

    ctx = mp.get_context("spawn")

    def _write_q_and_retire(status_rec: str, status_ret: str, reason: str, leak_list: List[Dict[str, str]], code: int) -> int:
        for pp in (pred_path, seal_path):
            _unlink_with_retry(pp)
        q_rec = {
            "schema": "g06_blind_v6_recount_receipt_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": status_rec,
            "verified": False,
            "quarantine_reason": reason,
            "zero_leak_hits": len(leak_list),
            "zero_leak_details": leak_list[:30],
            "blind_v6_queries_opened": 0 if args.dev_smoke else 1,
            "permanently_retired": bool(not args.dev_smoke),
            "retries": 0,
            "headline_verdict": "FAIL (keep B3)",
        }
        rec_path.write_bytes(to_lf_bytes(json.dumps(q_rec, indent=2, sort_keys=True, allow_nan=False)))
        if not args.dev_smoke:
            q_ret = {
                "schema": "g06_blind_v6_retirement_receipt_v1",
                "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "authority": "F010_PRE_BLIND_LOCK.md / Entry 123 / Entry 124",
                "status": status_ret,
                "quarantine_reason": reason,
                "blind_v6_queries_opened": 1,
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
        print(f"[F-010 QUARANTINE] {status_rec} ({reason}, leaks={len(leak_list)})! Exit {code}.", flush=True)
        return int(code)

    audit_blocked_workers = 0
    digital_silence_ev = 0
    torch_version_str = "unknown"
    preds_a1: Dict[str, Dict[str, Any]] = {}
    worker_pa1_wall: Dict[int, float] = {}
    worker_pa2_wall: Dict[int, float] = {}
    worker_pb_wall: Dict[int, float] = {}
    targets_opened_flag = False

    # === POOL A1 (PyTorch-Only Neural Pool; joins & EXITS completely before Pool A2+B spawns!) ===
    work_q_a1 = ctx.Queue()
    res_q_a1 = ctx.Queue()
    cmd_qs_a1 = [ctx.Queue() for _ in range(n_h1)]
    for w_it in ordered_w_items:
        work_q_a1.put(w_it)
    for _ in range(n_h1):
        work_q_a1.put(None)
    procs_a1 = [
        ctx.Process(
            target=_worker_phase_a1_neural,
            args=(wid, str(P["branch"]), bool(args.dev_smoke), work_q_a1, cmd_qs_a1[wid], res_q_a1),
        )
        for wid in range(n_h1)
    ]
    for p in procs_a1:
        p.start()
    try:
        t_init_a1 = time.perf_counter()
        ready_a1 = 0
        dl_init_a1 = time.perf_counter() + 600.0
        while ready_a1 < n_h1:
            msg = _poll_queue(procs_a1, res_q_a1, dl_init_a1, "INIT_A1")
            assert msg[0] == "READY_A1", f"Unexpected INIT_A1 tag: {msg[0]}"
            _, wid, _, d_ev, tv = msg
            digital_silence_ev += int(d_ev)
            if tv:
                torch_version_str = str(tv)
            ready_a1 += 1
        init_a1_wall = round(time.perf_counter() - t_init_a1, 2)
        print(f"[Phase A1-H1] {n_h1}/{n_h1} neural workers READY in {init_a1_wall}s (torch={torch_version_str}, dig_sil_ev={digital_silence_ev})", flush=True)

        t_pa1 = time.perf_counter()
        for q in cmd_qs_a1:
            q.put(("START_PHASE_A1",))
        done_a1 = 0
        last_hb = 0.0
        dl_pa1 = time.perf_counter() + float(args.worker_timeout_s)
        while done_a1 < n_h1:
            msg = _poll_queue(procs_a1, res_q_a1, dl_pa1, "PHASE_A1")
            if msg[0] == "PHASE_A1_ITEM":
                _, _, key, p_a1 = msg
                preds_a1[key] = p_a1
                now_i = time.perf_counter()
                if now_i - last_hb >= 2.0 or len(preds_a1) >= n_total_items:
                    _write_progress_atomic(prog_path, "phase_a1_neural", len(preds_a1), n_total_items, n_h1 - done_a1, t_all, opaque_idx_by_key[key])
                    last_hb = now_i
            elif msg[0] == "PHASE_A1_DONE":
                _, wid, ww, blk = msg
                worker_pa1_wall[int(wid)] = float(ww)
                audit_blocked_workers += int(blk)
                done_a1 += 1
            else:
                raise RuntimeError(f"Unexpected Phase A1 tag: {msg[0]}")
        phase_a1_wall = round(time.perf_counter() - t_pa1, 2)
        assert len(preds_a1) == n_total_items, f"Phase A1 count mismatch: {len(preds_a1)} != {n_total_items}"
    finally:
        for q in cmd_qs_a1:
            try:
                q.put(("STOP",))
            except Exception:
                pass
        for p in procs_a1:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
                p.join(timeout=15)
    print(f"[Phase A1-H1] EXITED all {n_h1} neural workers cleanly in {phase_a1_wall}s (100% PyTorch RAM reclaimed; worker min/max={min(worker_pa1_wall.values()):.1f}/{max(worker_pa1_wall.values()):.1f}s)", flush=True)

    # === POOL A2+B (Pure-NumPy/SciPy Pool, ZERO `import torch`: Phase A2 -> Seal -> Phase B LPT) ===
    work_q_a2 = ctx.Queue()
    work_q_b = ctx.Queue()
    res_q = ctx.Queue()
    cmd_qs = [ctx.Queue() for _ in range(n_w)]
    for w_it in ordered_w_items:
        key = str(w_it["key"])
        h1_unlbl_a2 = [
            {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])}
            for e in preds_a1[key][SOLE_HEADLINE_ARM]
        ]
        work_q_a2.put({**w_it, "h1_pred_unlabeled": h1_unlbl_a2})
    for _ in range(n_w):
        work_q_a2.put(None)

    procs = [
        ctx.Process(
            target=_worker_phase_a2b_param,
            args=(wid, str(P["branch"]), bool(args.dev_smoke), cal_pack, work_q_a2, work_q_b, cmd_qs[wid], res_q),
        )
        for wid in range(n_w)
    ]
    for p in procs:
        p.start()

    try:
        t_init_a2 = time.perf_counter()
        ready_a2 = 0
        dl_init_a2 = time.perf_counter() + 600.0
        while ready_a2 < n_w:
            msg = _poll_queue(procs, res_q, dl_init_a2, "INIT_A2")
            assert msg[0] == "READY_A2", f"Unexpected INIT_A2 tag: {msg[0]}"
            ready_a2 += 1
        init_a2_wall = round(time.perf_counter() - t_init_a2, 2)
        init_wall = round(init_a1_wall + init_a2_wall, 2)
        print(f"[Phase A2-Param] {n_w}/{n_w} pure-NumPy workers READY in {init_a2_wall}s (0 torch imports)", flush=True)

        t_pa2 = time.perf_counter()
        for q in cmd_qs:
            q.put(("START_PHASE_A2",))

        preds_a2: Dict[str, Dict[str, Any]] = {}
        done_a2 = 0
        last_hb = 0.0
        dl_pa2 = time.perf_counter() + float(args.worker_timeout_s)
        while done_a2 < n_w:
            msg = _poll_queue(procs, res_q, dl_pa2, "PHASE_A2")
            if msg[0] == "PHASE_A2_ITEM":
                _, _, key, p_a2 = msg
                preds_a2[key] = p_a2
                now_i = time.perf_counter()
                if now_i - last_hb >= 2.0 or len(preds_a2) >= n_total_items:
                    _write_progress_atomic(prog_path, "phase_a2_param", len(preds_a2), n_total_items, n_w - done_a2, t_all, opaque_idx_by_key[key])
                    last_hb = now_i
            elif msg[0] == "PHASE_A2_DONE":
                _, wid, ww, blk = msg
                worker_pa2_wall[int(wid)] = float(ww)
                audit_blocked_workers += int(blk)
                done_a2 += 1
            else:
                raise RuntimeError(f"Unexpected Phase A2 tag: {msg[0]}")
        phase_a2_wall = round(time.perf_counter() - t_pa2, 2)
        phase_a_wall = round(phase_a1_wall + phase_a2_wall, 2)
        assert len(preds_a2) == n_total_items, f"Phase A2 count mismatch: {len(preds_a2)} != {n_total_items}"

        # Merge Phase A1 + Phase A2 into unified GT-free Phase A predictions dict
        preds_phase_a: Dict[str, Dict[str, Any]] = {}
        for key in sorted(preds_a1.keys()):
            d1 = preds_a1[key]
            d2 = preds_a2[key]
            merged_drift = dict(d1["h1_note_drift"])
            merged_drift.update(d2["h1_note_drift"])
            merged_wall = dict(d2["wall_s"])
            merged_wall["h1"] = d1["w_h1"]
            preds_phase_a[key] = {
                "arm1_b1": d2["arm1_b1"],
                "arm2_s3b": d2["arm2_s3b"],
                "arm2_b2_c1v2_d15": d2["arm2_b2_c1v2_d15"],
                "arm3_s3b": d2["arm3_s3b"],
                "arm3_g3s2_f3_frame_d15": d2["arm3_g3s2_f3_frame_d15"],
                "arm5_s3b": d2["arm5_s3b"],
                INCUMBENT_ARM: d2[INCUMBENT_ARM],
                "H1_V74_MERGED": d1["H1_V74_MERGED"],
                "H1_V74_FULLPOOL_MERGED": d1["H1_V74_FULLPOOL_MERGED"],
                "H1_V74_V31DEC_MERGED": d1["H1_V74_V31DEC_MERGED"],
                "H1_V74_PASS1_MERGED": d1["H1_V74_PASS1_MERGED"],
                "H1_V74_RAW": d1["H1_V74_RAW"],
                "H1_V74_S3XC2": d2["H1_V74_S3XC2"],
                "H1_V74_D15": d2["H1_V74_D15"],
                "f1_inv_delta": d2["f1_inv_delta"],
                "h1_note_drift": merged_drift,
                "swap_h1": d1["swap_h1"],
                "skip_flags": d1["skip_flags"],
                "wall_s": merged_wall,
                "proxy": d2["proxy"],
                "tracker_b3": d2["tracker_b3"],
            }
        del preds_a1, preds_a2

        # Seal Phase A predictions & pre_grade_seal.json (`targets_opened=False`) BEFORE opening any GT!
        pred_payload = {
            "schema": "g06_blind_v6_predictions_v1",
            "mode": mode_lbl,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sole_headline_arm": SOLE_HEADLINE_ARM,
            "incumbent_arm": INCUMBENT_ARM,
            "n_items": len(preds_phase_a),
            "predictions": preds_phase_a,
        }
        if _contains_post_d15_key(pred_payload) or _check_nonfinite(pred_payload) > 0:
            return _write_q_and_retire("FAILED_CHECK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_a_post_d15_or_nonfinite", [], 2)
        pred_text = json.dumps(pred_payload, sort_keys=True, allow_nan=False)
        h_pa = _safe_write_lf_scanned(pred_path, pred_text, phase_a_secrets, priv_tokens, [], seed_secrets, ["sfz"])
        if h_pa:
            return _write_q_and_retire("FAILED_LEAK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_a_predictions_leak", h_pa, 3)
        pred_sha = sha256_file(pred_path)
        pred_bytes = pred_path.stat().st_size

        seal_payload = {
            "schema": "g06_blind_v6_pre_grade_seal_v1",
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
        print(f"[Phase A] SEALED predictions sha={pred_sha[:12]} ({pred_bytes} B) in {phase_a_wall}s (A1={phase_a1_wall}s, A2={phase_a2_wall}s, A2 worker min/max={min(worker_pa2_wall.values()):.1f}/{max(worker_pa2_wall.values()):.1f}s)", flush=True)

        # --- PHASE B: Re-verify pre_grade_seal, THEN open GT & run dynamic LPT Phase B ---
        seal_match = bool(sha256_file(pred_path) == seal_payload["predictions_sha256"])
        assert seal_match, "pre_grade_seal predictions SHA mismatch!"
        preds_locked = load_json_strict(pred_path)["predictions"]

        targets_opened_flag = True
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
                "is_long": False,
            }

        total_tb_gt = 0
        total_sfz_tracks = 0
        for key, pm in tb_pub.items():
            slug = tb_slug_map[key]
            am = load_json_strict(tb_dir / "arrangements" / slug / "arrangement_meta.json")
            total_sfz_tracks += int(am.get("n_sfz_tracks", 0))
            if not args.dev_smoke:
                if am.get("audio_sha256"):
                    sv = str(am["audio_sha256"])
                    dynamic_secrets.extend((sv, sv[:12]))
                for tr in am.get("tracks", []):
                    for sk in ("patch_id", "midi_sha256", "phrase_a_sha256", "phrase_b_sha256", "audio_sha256"):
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
                "is_long": True,
            }

        # Populate Phase B dynamic LPT queue STRICTLY AFTER pre_grade_seal verification!
        pb_jobs: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for key in sorted(gt_store.keys()):
            gs = gt_store[key]
            pm = tb_pub[key] if key.startswith("TB::") else ta_pub[key]
            is_l = bool(gs["is_long"])
            h1_ev = preds_locked[key][SOLE_HEADLINE_ARM]
            h1_unlbl = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in h1_ev]
            jb = {
                "audio_abs": str(pm["audio_abs"]),
                "clusters": gs["clusters"],
                "h1_unlabeled": h1_unlbl,
                "is_long": is_l,
                "k_gt": int(gs["k_gt"]),
                "key": key,
                "opaque_idx": int(opaque_idx_by_key[key]),
                "run_oracle_k": bool(gs["run_oracle_k"]),
                "scale": float(pm["scale"]),
                "sr": int(pm["sr"]),
                "suite": "TB" if is_l else "TA",
                "want_minrun": bool(gs["want_minrun"]),
            }
            pb_jobs.append((0 if is_l else 1, -(len(gs["clusters"]) * max(1, int(gs["k_gt"]))), key, jb))
        pb_jobs.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, _, jb in pb_jobs:
            work_q_b.put(jb)
        for _ in range(n_w):
            work_q_b.put(None)

        t_pb = time.perf_counter()
        for q in cmd_qs:
            q.put(("START_PHASE_B",))

        ora_by_key: Dict[str, Dict[str, Any]] = {}
        done_b = 0
        last_hb = 0.0
        dl_pb = time.perf_counter() + float(args.worker_timeout_s)
        while done_b < n_w:
            msg = _poll_queue(procs, res_q, dl_pb, "PHASE_B")
            if msg[0] == "PHASE_B_ITEM":
                _, _, key, bdata = msg
                ora_by_key[key] = bdata
                now_i = time.perf_counter()
                if now_i - last_hb >= 2.0 or len(ora_by_key) >= n_total_items:
                    _write_progress_atomic(prog_path, "phase_b", len(ora_by_key), n_total_items, n_w - done_b, t_all, bdata.get("opaque_idx"))
                    last_hb = now_i
            elif msg[0] == "PHASE_B_DONE":
                _, wid, ww, blk = msg
                worker_pb_wall[int(wid)] = float(ww)
                audit_blocked_workers += int(blk)
                done_b += 1
            else:
                raise RuntimeError(f"Unexpected Phase B tag: {msg[0]}")
        phase_b_oracle_wall = round(time.perf_counter() - t_pb, 2)
        print(f"[Phase B] Dynamic LPT oracles (4 + min_run>=2) + oracle_k done in {phase_b_oracle_wall}s (worker min/max={min(worker_pb_wall.values()):.1f}/{max(worker_pb_wall.values()):.1f}s)", flush=True)
    except BaseException as exc:
        # `[C-N2]` Post-GT crash retirement mirror so a crashed live blind run can NEVER be re-run
        if targets_opened_flag and (not args.dev_smoke):
            crash_ret = {
                "schema": "g06_blind_v6_retirement_receipt_v1",
                "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "authority": "F010_PRE_BLIND_LOCK.md / Entry 123 / Entry 124",
                "status": "PERMANENTLY_RETIRED_CRASHED",
                "crash_type": type(exc).__name__,
                "blind_v6_queries_opened": 1,
                "permanently_retired": True,
                "retries": 0,
                "headline_verdict": "FAIL (keep B3)",
            }
            cb = to_lf_bytes(json.dumps(crash_ret, indent=2, sort_keys=True, allow_nan=False))
            try:
                ret_path.write_bytes(cb)
                if canon_ret_path.resolve() != ret_path.resolve():
                    canon_ret_path.parent.mkdir(parents=True, exist_ok=True)
                    canon_ret_path.write_bytes(cb)
            except Exception:
                pass
        raise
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
        _unlink_with_retry(prog_path)
        _unlink_with_retry(prog_path.with_suffix(".json.tmp"))

    # Invariance, proxy, skip, swap, & drift audits across ALL items
    f1_max_inv_delta = 0.0
    max_clust_note_drift = 0.0
    proxy_audit: Dict[str, Dict[str, int]] = {
        aid: {"n_proxy_cache_hits": 0, "n_items_checked": 0, "n_calls": 0, "n_fit_frames": 0}
        for aid in PARAMETRIC_PROXY_ARMS
    }
    tracker_b3_all: Dict[str, int] = collections.defaultdict(int)
    skip_counts: Dict[str, int] = {"empty_wav": 0, "wav_too_short": 0, "zero_energy": 0}
    swap_checked = 0
    swap_max_nd = 0.0
    swap_min_ari = 1.0
    swap_max_nd_fp = 0.0
    swap_min_ari_fp = 1.0
    swap_max_nd_raw = 0.0
    swap_min_ari_raw = 1.0

    for key, pd in sorted(preds_locked.items()):
        f1_max_inv_delta = max(
            f1_max_inv_delta,
            float(pd.get("f1_inv_delta", 0.0)),
            _event_inv_delta(pd["arm2_s3b"], pd["arm2_b2_c1v2_d15"]),
            _event_inv_delta(pd["arm3_s3b"], pd["arm3_g3s2_f3_frame_d15"]),
            _event_inv_delta(pd["arm5_s3b"], pd[INCUMBENT_ARM]),
        )
        for ha in H1_ZERO_DRIFT_ARMS:
            max_clust_note_drift = max(
                max_clust_note_drift,
                float(pd.get("h1_note_drift", {}).get(ha, 0.0)),
                _event_inv_delta(pd[SOLE_HEADLINE_ARM], pd[ha]),
            )
        sf_d = pd.get("skip_flags", {})
        for sk in skip_counts:
            if sf_d.get(sk):
                skip_counts[sk] += 1
        sw = pd.get("swap_h1")
        if sw is not None:
            swap_checked += 1
            swap_max_nd = max(swap_max_nd, float(sw["note_diff_merged"]))
            swap_min_ari = min(swap_min_ari, float(sw["ari_merged"]))
            swap_max_nd_fp = max(swap_max_nd_fp, float(sw["note_diff_fullpool"]))
            swap_min_ari_fp = min(swap_min_ari_fp, float(sw["ari_fullpool"]))
            swap_max_nd_raw = max(swap_max_nd_raw, float(sw["note_diff_raw"]))
            swap_min_ari_raw = min(swap_min_ari_raw, float(sw["ari_raw"]))
        for aid in PARAMETRIC_PROXY_ARMS:
            pdict = pd.get("proxy", {}).get(aid, {})
            hits = int(pdict.get("n_proxy_cache_hits", 0))
            assert hits == 0, f"Non-zero proxy_cache hit on {aid} {key}: {hits}"
            proxy_audit[aid]["n_proxy_cache_hits"] += hits
            proxy_audit[aid]["n_items_checked"] += 1
            proxy_audit[aid]["n_calls"] += int(pdict.get("n_calls", 0))
            proxy_audit[aid]["n_fit_frames"] += int(pdict.get("n_fit_frames", 0))
        for k, v in pd.get("tracker_b3", {}).items():
            tracker_b3_all[k] += int(v)

    n_proxy_cache_hits_by_arm = {aid: int(proxy_audit[aid]["n_proxy_cache_hits"]) for aid in sorted(proxy_audit)}
    all_proxy_hits_zero = bool(all(v == 0 for v in n_proxy_cache_hits_by_arm.values()))
    swap_inv_h1 = {
        "n_checked": swap_checked,
        "max_note_diff": swap_max_nd,
        "min_clust_ari": swap_min_ari,
        "fullpool_max_note_diff": swap_max_nd_fp,
        "fullpool_min_clust_ari": swap_min_ari_fp,
        "raw_max_note_diff": swap_max_nd_raw,
        "raw_min_clust_ari": swap_min_ari_raw,
    }

    # oracle_k collapse checks (D15 & S3X-C2 on H1_V74_MERGED notes)
    ok_d15_checked = ok_d15_collapses = 0
    ok_s3x_checked = ok_s3x_collapses = 0
    ok_d15_details: Dict[str, Any] = {}
    ok_s3x_details: Dict[str, Any] = {}
    for key in sorted(ora_by_key.keys()):
        r_d15 = ora_by_key[key]["oracle_k_d15"]
        if r_d15 is not None:
            ok_d15_details[key] = r_d15
            if int(r_d15["m_nodes"]) >= int(r_d15["k_gt"]):
                ok_d15_checked += 1
                if int(r_d15["k_hat"]) < int(r_d15["k_gt"]):
                    ok_d15_collapses += 1
        r_s3x = ora_by_key[key]["oracle_k_s3xc2"]
        if r_s3x is not None:
            ok_s3x_details[key] = r_s3x
            if int(r_s3x["m_nodes"]) >= int(r_s3x["k_gt"]):
                ok_s3x_checked += 1
                if int(r_s3x["k_hat"]) < int(r_s3x["k_gt"]):
                    ok_s3x_collapses += 1

    # Open-loop 4 oracles (`C0_B1`, `C1_v2`, `F3_FRAME`, `F3_SKIRT`) + `min_run >= 2`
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
            o = ev_g06._score_oracle_matrix_g06(ora_by_key[key][sfld], gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc)
            o.update({k: pm[k] for k in ("arrangement_id", "archetype", "is_native_s0", "is_tight_pan", "is_faithful_mix", "is_short_med_release", "is_crisp_attack", "is_crisp_release", "n_tracks", "env")})
            tb_o.append(o)
            omap[pm["arrangement_id"]] = o
            mr_m = ora_by_key[key][mrfld]
            if mr_m is not None:
                omr = ev_g06._score_oracle_matrix_g06(mr_m, gt_store[key]["clusters"], gt_store[key]["gt"], ev_g02.auroc_and_prauc, binary_only=True)
                omr.update({k: pm[k] for k in ("arrangement_id", "is_native_s0", "is_faithful_mix", "n_tracks")})
                tb_mr.append(omr)
                mmap[pm["arrangement_id"]] = omr
        ora_map_by_name[oname] = omap
        mr_map_by_name[oname] = mmap
        ta_oct: Dict[str, int] = {}
        for cid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async", "M8_06_ctrl_dry_fm_harm_bloom_no_oct", "M9_10_ctrl_wet_fm_bloom_no_oct", "M9_12_ctrl_m8_06_shift_p1"):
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
            "env_C_S": ev_g04._agg_ora_slice([x for x in tb_o if x.get("env") == "C_S"]),
            "env_C_L": ev_g04._agg_ora_slice([x for x in tb_o if x.get("env") == "C_L"]),
            "env_Sl_L": ev_g04._agg_ora_slice([x for x in tb_o if x.get("env") == "Sl_L"]),
            f"minrun2_{all_key}": ev_g04._agg_ora_slice(tb_mr, binary_only=True),
            "minrun2_faithful": ev_g04._agg_ora_slice([x for x in tb_mr if x["is_faithful_mix"]], binary_only=True),
            "oct_ctrl_halluc_frames": ta_oct,
            "per_item": tb_o,
        }

    # Oracle R0_01 == R0_02 scale invariance (`float64`)
    ora_scale_inv: Dict[str, Any] = {}
    k_r01, k_r02 = "TA::R0_01_scale_05x_3trk_plate", "TA::R0_02_scale_20x_3trk_plate"
    if k_r01 in ora_by_key and k_r02 in ora_by_key:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3"), ("F3_SKIRT", "sc_sk")):
            a_sc, b_sc = ora_by_key[k_r01][sfld], ora_by_key[k_r02][sfld]
            diff = float(np.max(np.abs(a_sc - b_sc))) if a_sc.size else 0.0
            ora_scale_inv[oname] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0), "same_sign": bool(np.array_equal(a_sc > 0.0, b_sc > 0.0))}

    # Score all 17 arms (`5` core + `12` `[DIAG-ONLY, NOT SELECTABLE]`)
    arm_specs: List[Tuple[str, str, bool, str, bool, str]] = [
        ("arm1_b1", "continuity_baseline", False, "arm1_b1", False, "C0_B1"),
        ("arm1_b1_k1", "diagnostic_only_not_selectable", False, "arm1_b1", True, "C0_B1"),
        ("arm2_b2_c1v2_d15", "gating_baseline", False, "arm2_b2_c1v2_d15", False, "C1_v2"),
        ("arm2_s3b", "diagnostic_only_not_selectable", False, "arm2_s3b", False, "C1_v2"),
        ("arm3_g3s2_f3_frame_d15", "gating_baseline", False, "arm3_g3s2_f3_frame_d15", False, "F3_FRAME"),
        ("arm3_s3b", "diagnostic_only_not_selectable", False, "arm3_s3b", False, "F3_FRAME"),
        (INCUMBENT_ARM, "primary_baseline_incumbent", False, INCUMBENT_ARM, False, "F3_SKIRT"),
        ("arm5_s3b", "diagnostic_only_not_selectable", False, "arm5_s3b", False, "F3_SKIRT"),
        ("arm5_k1", "diagnostic_only_not_selectable", False, INCUMBENT_ARM, True, "F3_SKIRT"),
        (SOLE_HEADLINE_ARM, "sole_headline_contender", True, SOLE_HEADLINE_ARM, False, "F3_SKIRT"),
        (FULLPOOL_DIAG_ARM, "diagnostic_only_not_selectable", False, FULLPOOL_DIAG_ARM, False, "F3_SKIRT"),
        ("H1_V74_V31DEC_MERGED", "diagnostic_only_not_selectable", False, "H1_V74_V31DEC_MERGED", False, "F3_SKIRT"),
        ("H1_V74_PASS1_MERGED", "diagnostic_only_not_selectable", False, "H1_V74_PASS1_MERGED", False, "F3_SKIRT"),
        ("H1_V74_RAW", "diagnostic_only_not_selectable", False, "H1_V74_RAW", False, "F3_SKIRT"),
        ("H1_V74_S3XC2", "diagnostic_only_not_selectable", False, "H1_V74_S3XC2", False, "F3_SKIRT"),
        ("H1_V74_D15", "diagnostic_only_not_selectable", False, "H1_V74_D15", False, "F3_SKIRT"),
        ("H1_V74_MERGED_K1", "diagnostic_only_not_selectable", False, SOLE_HEADLINE_ARM, True, "F3_SKIRT"),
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
        bloom_pair: Dict[str, int] = {}
        tot_ov = tot_np = tot_sh = tot_sh_neof = 0

        for key in sorted(ta_pub.keys()):
            pm = ta_pub[key]
            eid = pm["excerpt_id"]
            gt = gt_store[key]["gt"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            is_m911 = (eid == "M9_11_sub_a0_bass")
            ev_88 = [e for e in ev if 21 <= int(e["pitch_midi"]) <= 108]
            g100 = e2g(ev_88, pm["duration_s"])
            g100_97 = ev_g06._events_to_grid100_97(ev, pm["duration_s"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            off100 = ev_g05._match_off_tol(gt, ev, 0.100, 0.100, 0.20)
            oc50 = ev_g06._onset_conditioned_offsets(gt, ev, 0.050, 0.050, 0.20)
            gt_88 = [n for n in gt if 21 <= int(n["pitch_midi"]) <= 108]
            fr = b1_m._score_frame_grid_100ms(g100, gt_88, hop_s=0.10) if gt_88 else {"frame_f1": 0.0}
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp, rtot, sub_rfp = ev_g06._count_rest_97(g100_97, gt_store[key]["rest"])
            n_sub_fp = 0 if is_m911 else int(sum(1 for e in ev if int(e["pitch_midi"]) < 21))
            gs, gc_n, gtot = ev_g05._same_pitch_gaps_le_200ms(ev)
            dp = ev_g05._dur_profile(ev)
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
                extra["oct_halluc_dur_s"] = _oct_halluc_dur_s(gt, ev)
                extra["fp_decomp"] = ev_g06._decompose_ctrl_fps_g06(gt, ev)
            elif eid in R0_06_MULTISHIFT_IDS:
                ce = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                te = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
                extra["clack_ev"] = ce; extra["trem_ev"] = te
                r06_shifts[eid] = {"clack_ev": ce, "trem_ev": te}
            elif eid in ("M1_08_ctrl_2trk_mod_bed_only", "M7_10_ctrl_perc_bleed_sparse"):
                extra["fp_ev"] = int(m50["fp"])
                extra["fp_decomp"] = ev_g06._decompose_ctrl_fps_g06(gt, ev)
            elif eid == "M2_04_ctrl_hold_under_release":
                extra["quiet_note_max_end_s"] = round(max((float(e["offset_s"]) for e in ev), default=0.0), 4)
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = sorted({int(n["pitch_midi"]) for n in gt})
                extra["same_pitch_ev"] = int(sum(1 for e in ev if int(e["pitch_midi"]) in gt_p))
                extra["m50_tp"] = int(m50["tp"])
                extra["non_merge_ge5_tp"] = bool(extra["same_pitch_ev"] >= 5 and int(m50["tp"]) >= 5)
            elif eid in ("M8_06_ctrl_dry_fm_harm_bloom_no_oct", "M9_10_ctrl_wet_fm_bloom_no_oct", "M9_12_ctrl_m8_06_shift_p1"):
                bf = ev_g05._m8_06_bloom_fps(gt, ev, 0.050)
                extra.update(bf)
                if eid in ("M8_06_ctrl_dry_fm_harm_bloom_no_oct", "M9_12_ctrl_m8_06_shift_p1"):
                    bloom_pair[eid] = int(bf["oct_halluc_ev"] + bf["twelfth_halluc_ev"])
            elif eid == "M8_09_ctrl_2trk_simul_oct_double":
                hi_gt = [n for n in gt if int(n.get("track_id", 0)) == 1]
                lo_gt = [n for n in gt if int(n.get("track_id", 0)) == 0]
                m_hi = ev_g02.match_mirex_events(hi_gt, ev, 0.050, False)
                m_lo = ev_g02.match_mirex_events(lo_gt, ev, 0.050, False)
                extra["upper_oct_tp"] = int(m_hi["tp"])
                extra["upper_oct_rec"] = round(int(m_hi["tp"]) / max(1, len(hi_gt)), 4)
                extra["lower_tp"] = int(m_lo["tp"])
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            elif eid == "M9_09_quiet_bass_under_chord":
                bass_gt = [n for n in gt if int(n["pitch_midi"]) <= 45]
                mb = ev_g02.match_mirex_events(bass_gt, ev, 0.050, False)
                extra["quiet_bass_tp"] = int(mb["tp"])
                extra["quiet_bass_n"] = len(bass_gt)
                extra["quiet_bass_rec"] = round(int(mb["tp"]) / max(1, len(bass_gt)), 4)
            elif is_m911:
                sub_gt = [n for n in gt if 16 <= int(n["pitch_midi"]) <= 20]
                in_gt = [n for n in gt if int(n["pitch_midi"]) >= 21]
                ms = ev_g02.match_mirex_events(sub_gt, ev, 0.050, False)
                mi = ev_g02.match_mirex_events(in_gt, ev, 0.050, False)
                extra["sub_a0_tp"] = int(ms["tp"]); extra["sub_a0_n"] = len(sub_gt)
                extra["sub_a0_rec"] = round(int(ms["tp"]) / max(1, len(sub_gt)), 4)
                extra["in_range_tp"] = int(mi["tp"]); extra["in_range_n"] = len(in_gt)
                extra["fr100_88"] = round(float(fr.get("frame_f1", 0.0)), 4)
                extra["fr100_12_108"] = round(float(ev_g06._score_frame_grid_100ms_97(g100_97, gt, hop_s=0.10)["frame_f1"]), 4)
            elif eid in ("M9_01_ctrl_clean_4trk_wide", "M9_02_ctrl_4trk_tightpan"):
                extra["k_hat_eq_4"] = bool(int(det["k_hat"]) == 4)
            elif eid in ("M9_03_ctrl_homorhythmic_noncoll_5th", "M9_04_ctrl_copan_amfm_indep_2trk", "M9_07_async_duo_2trk", "M9_08_unison_crossing_2trk"):
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            elif eid in ("M9_05_ctrl_2hand_piano_1trk", "M9_06_ctrl_rolled_chord_1trk"):
                extra["k_hat_eq_1"] = bool(int(det["k_hat"]) == 1)
            ta_rows.append({
                "excerpt_id": eid, "tier": pm["tier"], "is_control": pm["is_control"],
                "rest_class": pm["rest_class"], "rest_twin_group": pm["rest_twin_group"],
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "off100": round(float(off100["f1"]), 4),
                "off50_given_on": oc50["off_given_on"], "off50_signed_med_ms": oc50["signed_med_ms"],
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": int(det["k_gt"]), "k_hat": int(det["k_hat"]),
                "id_switches": int(det["id_switches"]), "rest_fp": rfp, "rest_tot": rtot,
                "sub_a0_rest_fp": sub_rfp, "n_sub_a0_unmatched_fp": n_sub_fp,
                "same_pitch_gaps_le_200ms_same_trk": gs, "same_pitch_gaps_le_200ms_cross_trk": gc_n,
                "same_pitch_gaps_le_200ms_total": gtot, **dp, "extra": extra,
            })

        omap = ora_map_by_name[own_ora]
        mmap = mr_map_by_name[own_ora]
        proxy_src = {"arm2_s3b": "arm2_b2_c1v2_d15", "arm3_s3b": "arm3_g3s2_f3_frame_d15", "arm5_s3b": INCUMBENT_ARM}.get(src_f, src_f)
        pc_items_by_aid: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        for key in sorted(tb_pub.keys()):
            pm = tb_pub[key]
            aid_m = pm["arrangement_id"]
            gt = gt_store[key]["gt"]
            am = gt_store[key]["am"]
            ev = _get_ev(key, src_f, force_k1)
            ov, npd, shd, shn = _same_pitch_overlaps_and_dur(ev, pm["duration_s"])
            tot_ov += ov; tot_np += npd; tot_sh += shd; tot_sh_neof += shn
            ev_88 = [e for e in ev if 21 <= int(e["pitch_midi"]) <= 108]
            g100 = e2g(ev_88, pm["duration_s"])
            pd_k = preds_locked[key]
            dg_stub = {
                "proxy": pd_k.get("proxy", {}).get(proxy_src, {}),
                "tracker": pd_k.get("tracker_b3", {}) if src_f.startswith("arm5") else {},
            }
            row, sc_cnt = ev_g06._score_tb_item_g06(aid_m, am, gt, ev, g100, dg_stub, ev_g05, ev_g04, ev_g03, ev_g02, ev_s2, b1_m)
            if aid_m in omap:
                row["ora_minus_m50_snd"] = round(float(omap[aid_m]["snd"]["f1"]) - float(row["m50_snd"]), 4)
            tb_rows.append(row)
            gt_snd_pc = ev_g06._notes_variant_g06(gt, "snd", allow_sub_a0=False)
            ev_pri_pc, _, _ = ev_g06._filter_sub_a0_for_primary(gt, ev, tol_s=0.050)
            pc_items_by_aid[aid_m] = (pm, _score_tb_pitch_and_chord_item(gt_snd_pc, ev_pri_pc, pm["duration_s"]))
            for sc, (tp, tot) in sc_cnt.items():
                box = sc_tot.setdefault(sc, [0, 0])
                box[0] += tp; box[1] += tot

        tb_slices = ev_g06._build_tb_slices_g06(tb_rows, omap, mmap, ev_g05, ev_g04, all_key=all_key) if tb_rows else {}
        if tb_rows:
            assert len(tb_slices) == 47, f"Expected 47 G06 slices, got {len(tb_slices)}"
        # Additive post-seal `G06_CONTRACT.md §8.2` & `E88-G1` pitch-confusion + [21,108] oct_f1 + chord diag (`[Mu-F010-B1]`)
        tb_pitch_chord_diag: Dict[str, Any] = {}
        if pc_items_by_aid:
            pc_all = [v[1] for _, v in sorted(pc_items_by_aid.items())]
            pc_slice_defs: List[Tuple[str, List[Dict[str, Any]]]] = [
                (all_key, pc_all),
                ("faithful_mixes", [it for pm, it in pc_items_by_aid.values() if pm["is_faithful_mix"]]),
                ("non_faithful", [it for pm, it in pc_items_by_aid.values() if not pm["is_faithful_mix"]]),
                ("env_C_S", [it for pm, it in pc_items_by_aid.values() if pm.get("env") == "C_S"]),
                ("env_C_L", [it for pm, it in pc_items_by_aid.values() if pm.get("env") == "C_L"]),
                ("env_Sl_L", [it for pm, it in pc_items_by_aid.values() if pm.get("env") == "Sl_L"]),
                ("2trk", [it for pm, it in pc_items_by_aid.values() if int(pm["n_tracks"]) == 2]),
                ("3trk", [it for pm, it in pc_items_by_aid.values() if int(pm["n_tracks"]) == 3]),
                ("4trk", [it for pm, it in pc_items_by_aid.values() if int(pm["n_tracks"]) == 4]),
                ("tight_pan", [it for pm, it in pc_items_by_aid.values() if pm["is_tight_pan"]]),
                ("wide_pan", [it for pm, it in pc_items_by_aid.values() if not pm["is_tight_pan"]]),
            ]
            for snm, sitems in pc_slice_defs:
                tb_pitch_chord_diag[snm] = _agg_tb_pitch_and_chord_slice(sitems, seed=20260621, n_shuf=100)
        sc_summary = {sc: {"tp": v[0], "n": v[1], "rec": round(v[0] / max(v[1], 1), 4)} for sc, v in sorted(sc_tot.items())}
        ta_by_tier: Dict[str, Any] = {}
        for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "M8", "M9", "R0"):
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
        ta10_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "R0") if t in ta_by_tier]
        ta9_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0") if t in ta_by_tier]
        ta10 = round(float(np.mean([ta_by_tier[t]["m50"] for t in ta10_t])), 4) if ta10_t else 0.0
        ta10_off50 = round(float(np.mean([ta_by_tier[t]["off50"] for t in ta10_t])), 4) if ta10_t else 0.0
        ta9 = round(float(np.mean([ta_by_tier[t]["m50"] for t in ta9_t])), 4) if ta9_t else 0.0
        rest_dec = ev_g04._summarize_rest_decoupled(ta_rows)

        if k_r01 in preds_locked and k_r02 in preds_locked:
            r0_g06 = _sanitize_r0(ev_g04._r0_compare(_get_ev(k_r01, src_f, force_k1), _get_ev(k_r02, src_f, force_k1), s3b_m._ari))
        else:
            r0_g06 = {}
        assert len(r06_shifts) == 3, f"Expected 3 R0_06 multishift items for {arm_id}, got {sorted(r06_shifts)}"
        assert len(bloom_pair) == 2, f"Expected 2 M8_06/M9_12 bloom-pair items for {arm_id}, got {sorted(bloom_pair)}"

        # E82-G4: index proxy_audit[proxy_src] so mirror arms report parent proxy counts
        arms_out[arm_id] = {
            "role": role,
            "promotion_eligible": promo_ok,
            "own_oracle": own_ora,
            "n_proxy_cache_hits": int(proxy_audit[proxy_src]["n_proxy_cache_hits"]) if proxy_src in proxy_audit else 0,
            "same_pitch_overlaps": tot_ov,
            "nonpos_dur_events": tot_np,
            "short_lt_40ms_events": tot_sh,
            "short_lt_40ms_non_eof": tot_sh_neof,
            "tier_b_slices": tb_slices,
            "tier_b_pitch_and_chord_diag": tb_pitch_chord_diag,
            "tier_b_per_item": tb_rows,
            "tier_b_sounding_class": sc_summary,
            "tier_a_macro_10": ta10,
            "tier_a_macro_10_off50": ta10_off50,
            "tier_a_macro_9_compat": ta9,
            "tier_a_by_tier": ta_by_tier,
            "tier_a_rest_decoupled": rest_dec,
            "bloom_pair_m8_06_m9_12": {"counts": bloom_pair, "max_oct_plus_12th": max(bloom_pair.values(), default=0)},
            "r0_06_multishift": {
                "shifts": r06_shifts,
                "max_clack_ev": max(v["clack_ev"] for v in r06_shifts.values()),
                "max_trem_ev": max(v["trem_ev"] for v in r06_shifts.values()),
            },
            "r0_scale_inv_g06": r0_g06,
            "tier_a_per_item": ta_rows,
        }

    # Strictly ONE pre-designated confirmatory test (`G06_CONTRACT.md §8.2`) + exploratory paired stats
    def _pmap(aid: str) -> Dict[str, Dict[str, Any]]:
        return {r["arrangement_id"]: r for r in arms_out[aid]["tier_b_per_item"]}

    pm1, pm2, pm3, pm5 = _pmap("arm1_b1"), _pmap("arm2_b2_c1v2_d15"), _pmap("arm3_g3s2_f3_frame_d15"), _pmap(INCUMBENT_ARM)
    pm_h1, pm_fp, pm_p1, pm_v31 = _pmap(SOLE_HEADLINE_ARM), _pmap(FULLPOOL_DIAG_ARM), _pmap("H1_V74_PASS1_MERGED"), _pmap("H1_V74_V31DEC_MERGED")
    pm_s3x, pm_d15 = _pmap("H1_V74_S3XC2"), _pmap("H1_V74_D15")
    aids_all = sorted(pm_h1.keys())
    aids_faithful = [a for a in aids_all if bool(pm_h1[a]["is_faithful_mix"])]
    aids_1345 = [a for a in aids_all if int(pm_h1[a]["archetype"]) in (1, 3, 4, 5)]
    aids_1345_nosfz = [a for a in aids_1345 if int(pm_h1[a].get("n_sfz_tracks", 0)) == 0]
    aids_tight = [a for a in aids_all if bool(pm_h1[a]["is_tight_pan"])]

    h1_arr = np.asarray([float(pm_h1[a]["m50_snd"]) for a in aids_all], dtype=np.float64)
    b3_arr = np.asarray([float(pm5[a]["m50_snd"]) for a in aids_all], dtype=np.float64)
    diff_conf = np.round(h1_arr - b3_arr, 12) + 0.0
    conf_zero_var = False
    conf_t: Optional[float]
    conf_dz: Optional[float]
    if len(diff_conf) >= 2 and float(np.std(diff_conf, ddof=1)) > 0.0:
        tres = stats.ttest_1samp(diff_conf, 0.0, alternative="greater")
        conf_t, conf_p1 = float(tres.statistic), float(tres.pvalue)
        conf_dz = float(np.mean(diff_conf) / np.std(diff_conf, ddof=1))
    elif len(diff_conf) >= 2:
        conf_zero_var = True
        conf_t = None
        conf_p1 = 0.0 if float(np.mean(diff_conf)) > 0.0 else 1.0
        conf_dz = None
    else:
        conf_zero_var = True
        conf_t = None
        conf_p1 = 1.0
        conf_dz = None
    confirmatory_test = {
        "designation": "SOLE pre-designated confirmatory test (G06_CONTRACT.md §8.2); all other tests strictly exploratory",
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

    def _pair(pma: Dict[str, Any], pmb: Dict[str, Any], ids: Sequence[str], metric: str, excl_deg_1x1: bool = False) -> Dict[str, Any]:
        vs = [
            (float(pma[a][metric]), float(pmb[a][metric]))
            for a in ids
            if pma[a].get(metric) is not None and pmb[a].get(metric) is not None
            and (not excl_deg_1x1 or (not bool(pma[a].get("is_deg_1x1", False)) and not bool(pmb[a].get("is_deg_1x1", False))))
        ]
        if len(vs) < 2:
            return {"n": len(vs), "note": "insufficient_n_for_paired_stats"}
        return ev_g06._paired_stats_g06([x[0] for x in vs], [x[1] for x in vs], ev_g05, rng_seed=BOOT_SEED, n_boot=BOOT_B)

    paired = {
        "exploratory_note": "Unadjusted exploratory statistics; only `confirmatory_test` is confirmatory.",
        "h1_vs_b3_m50_snd": _pair(pm_h1, pm5, aids_all, "m50_snd"),
        "h1_vs_b3_faithful_m50_snd": _pair(pm_h1, pm5, aids_faithful, "m50_snd"),
        "h1_vs_b3_m100_snd": _pair(pm_h1, pm5, aids_all, "m100_snd"),
        "h1_vs_b3_m250_snd": _pair(pm_h1, pm5, aids_all, "m250_snd"),
        "h1_vs_b3_m50_snd_clock": _pair(pm_h1, pm5, aids_all, "m50_snd_clock"),
        "h1_vs_b3_off50_snd": _pair(pm_h1, pm5, aids_all, "off50_snd"),
        "h1_vs_b3_off100_snd": _pair(pm_h1, pm5, aids_all, "off100_snd"),
        "h1_vs_b3_fr100_snd": _pair(pm_h1, pm5, aids_all, "fr100_snd"),
        "h1_vs_b3_tf1_snd": _pair(pm_h1, pm5, aids_all, "track_f1_snd"),
        "h1_vs_b3_ari_snd": _pair(pm_h1, pm5, aids_all, "ari_snd"),
        "h1_vs_b3_deg_ari_excl": _pair(pm_h1, pm5, aids_all, "ari_snd", excl_deg_1x1=True),
        "h1_vs_b3_tight_pan_ari_snd": _pair(pm_h1, pm5, aids_tight, "ari_snd"),
        "h1_vs_b3_tight_pan_deg_ari_excl": _pair(pm_h1, pm5, aids_tight, "ari_snd", excl_deg_1x1=True),
        "h1_vs_fullpool_ari_snd": _pair(pm_h1, pm_fp, aids_all, "ari_snd"),
        "h1_vs_fullpool_deg_ari_excl": _pair(pm_h1, pm_fp, aids_all, "ari_snd", excl_deg_1x1=True),
        "h1_vs_fullpool_tight_pan_ari_snd": _pair(pm_h1, pm_fp, aids_tight, "ari_snd"),
        "h1_vs_fullpool_tight_pan_deg_ari_excl": _pair(pm_h1, pm_fp, aids_tight, "ari_snd", excl_deg_1x1=True),
        "h1_vs_fullpool_tf1_snd": _pair(pm_h1, pm_fp, aids_all, "track_f1_snd"),
        "h1_vs_pass1_m50_snd": _pair(pm_h1, pm_p1, aids_all, "m50_snd"),
        "h1_vs_v31dec_m50_snd": _pair(pm_h1, pm_v31, aids_all, "m50_snd"),
        "h1_vs_h1_s3xc2_ari_snd": _pair(pm_h1, pm_s3x, aids_all, "ari_snd"),
        "h1_vs_h1_s3xc2_deg_ari_excl": _pair(pm_h1, pm_s3x, aids_all, "ari_snd", excl_deg_1x1=True),
        "h1_vs_h1_s3xc2_tight_pan_deg_ari_excl": _pair(pm_h1, pm_s3x, aids_tight, "ari_snd", excl_deg_1x1=True),
        "h1_vs_h1_d15_ari_snd": _pair(pm_h1, pm_d15, aids_all, "ari_snd"),
        "h1_vs_h1_d15_deg_ari_excl": _pair(pm_h1, pm_d15, aids_all, "ari_snd", excl_deg_1x1=True),
        "h1_vs_h1_d15_tight_pan_deg_ari_excl": _pair(pm_h1, pm_d15, aids_tight, "ari_snd", excl_deg_1x1=True),
        "h1_vs_b2_m50_snd": _pair(pm_h1, pm2, aids_all, "m50_snd"),
        "h1_vs_g3s2_m50_snd": _pair(pm_h1, pm3, aids_all, "m50_snd"),
        "h1_vs_b1_m50_snd": _pair(pm_h1, pm1, aids_all, "m50_snd"),
        "h1_vs_b3_arch_1345_m50_snd": _pair(pm_h1, pm5, aids_1345, "m50_snd"),
        "h1_vs_b3_arch_1345_no_sfz_m50_snd": _pair(pm_h1, pm5, aids_1345_nosfz, "m50_snd"),
        "h1_vs_b2_arch_1345_no_sfz_m50_snd": _pair(pm_h1, pm2, aids_1345_nosfz, "m50_snd"),
    }

    # Programmatic sorted outliers
    ta5_map = {r["excerpt_id"]: r for r in arms_out[INCUMBENT_ARM]["tier_a_per_item"]}
    tac_map = {r["excerpt_id"]: r for r in arms_out[SOLE_HEADLINE_ARM]["tier_a_per_item"]}
    ta_diffs = sorted(
        [
            {"excerpt_id": eid, "b3_m50": ta5_map[eid]["m50"], "cand_m50": tac_map[eid]["m50"], "delta_m50": round(tac_map[eid]["m50"] - ta5_map[eid]["m50"], 4)}
            for eid in sorted(tac_map)
            if tac_map[eid]["m50"] != ta5_map[eid]["m50"]
        ],
        key=lambda d: (-d["delta_m50"], d["excerpt_id"]),
    )
    tb_diffs = sorted(
        [
            {
                "arrangement_id": a, "archetype": pm_h1[a]["archetype"], "env": pm_h1[a].get("env"),
                "is_tight_pan": pm_h1[a]["is_tight_pan"], "is_faithful_mix": pm_h1[a]["is_faithful_mix"],
                "b3_m50_snd": pm5[a]["m50_snd"], "cand_m50_snd": pm_h1[a]["m50_snd"],
                "delta_m50_snd": round(pm_h1[a]["m50_snd"] - pm5[a]["m50_snd"], 4),
                "b3_off50_snd": pm5[a]["off50_snd"], "cand_off50_snd": pm_h1[a]["off50_snd"],
                "b3_tf1_snd": pm5[a]["track_f1_snd"], "cand_tf1_snd": pm_h1[a]["track_f1_snd"],
                "b3_ari_snd": pm5[a]["ari_snd"], "cand_ari_snd": pm_h1[a]["ari_snd"],
                "fullpool_ari_snd": pm_fp[a]["ari_snd"],
                "b3_k_hat": pm5[a]["k_hat"], "cand_k_hat": pm_h1[a]["k_hat"], "k_gt": pm_h1[a]["n_tracks"],
            }
            for a in aids_all
        ],
        key=lambda d: (-d["delta_m50_snd"], d["arrangement_id"]),
    )

    h1_k1_collapses = int(sum(1 for a in aids_all if int(pm_h1[a]["n_tracks"]) >= 2 and int(pm_h1[a]["n_pred"]) >= 2 and int(pm_h1[a]["k_hat"]) <= 1))
    b3_k1_collapses = int(sum(1 for a in aids_all if int(pm5[a]["n_tracks"]) >= 2 and int(pm5[a]["n_pred"]) >= 2 and int(pm5[a]["k_hat"]) <= 1))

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
    audit_blocked_main = int(_AUDIT_STATE["blocked"])
    s1_prelim = bool(
        sha_ok and seal_match and items_ok and controls_ok and splits_ok
        and seals_unopened_ok and topup_used_zero and all_proxy_hits_zero
        and audit_blocked_main == 0 and audit_blocked_workers == 0
    )

    safety_checks, s5_detail, gen_checks, cont_floor, beat_archived, verdict, dens_bounds = evaluate_f010_gates(
        arms_out["arm1_b1"], arms_out["arm2_b2_c1v2_d15"], arms_out["arm3_g3s2_f3_frame_d15"],
        arms_out[INCUMBENT_ARM], arms_out[SOLE_HEADLINE_ARM], all_key,
        ora_scale_inv, f1_max_inv_delta, max_clust_note_drift, swap_inv_h1, digital_silence_ev,
        ok_d15_collapses, ok_d15_checked, ok_s3x_collapses, ok_s3x_checked, h1_k1_collapses,
        confirmatory_test, s1_prelim=s1_prelim, dev_smoke=bool(args.dev_smoke),
    )

    # Automatic dev-smoke parity check against frozen phase0c_baseline & run_h1_v74 (TB + TA per `[Mu-N5]`)!
    dev_smoke_parity: Optional[Dict[str, Any]] = None
    if args.dev_smoke:
        b_ref = load_json_strict(P["g06_phase0c_results"])
        h_ref = load_json_strict(P["h1_v74_predictions"])["events_by_pub_key"]
        p_diffs: List[str] = []
        n_b_chk = n_h_chk = n_ta_chk = 0
        for b_arm in ("arm1_b1", "arm2_b2_c1v2_d15", "arm3_g3s2_f3_frame_d15", INCUMBENT_ARM):
            ref_tb = {r["arrangement_id"]: r for r in b_ref["arms"][b_arm]["g06_tb_per_item"]}
            for r in arms_out[b_arm]["tier_b_per_item"]:
                aid_m = r["arrangement_id"]
                for mk in ("m50_snd", "off50_snd", "fr100_snd", "track_f1_snd"):
                    n_b_chk += 1
                    if float(r[mk]) != float(ref_tb[aid_m][mk]):
                        p_diffs.append(f"BASE {b_arm} {aid_m} {mk}: got={r[mk]} != ref={ref_tb[aid_m][mk]}")
            ref_ta = {r["excerpt_id"]: r for r in b_ref["arms"][b_arm].get("g06_ta_all_rows", [])}
            for r in arms_out[b_arm]["tier_a_per_item"]:
                eid = r["excerpt_id"]
                if eid in ref_ta:
                    n_ta_chk += 1
                    if float(r["m50"]) != float(ref_ta[eid]["m50"]):
                        p_diffs.append(f"BASE_TA {b_arm} {eid} m50: got={r['m50']} != ref={ref_ta[eid]['m50']}")
        for key in sorted(tb_pub.keys()):
            aid_m = tb_pub[key]["arrangement_id"]
            rk = f"G06_TB::{aid_m}"
            for ha in H1_INFER_ARMS:
                n_h_chk += 1
                got_ev = preds_locked[key][ha]
                ref_ev = _strip_events(h_ref[rk][ha])
                if got_ev != ref_ev:
                    p_diffs.append(f"H1 {ha} {aid_m}: event list mismatch (len {len(got_ev)} vs {len(ref_ev)})")
        evx_par = _load_mod_sha_verified("evx_par6", P["eval_g06_s3x"], EXPECTED_PUBLIC_SHAS["eval_g06_s3x"])
        clust_ta_prefs = set(evx_par.CLUST_TA_CTRL_PREFS) | {"R0_01", "R0_02"}
        for key in sorted(ta_pub.keys()):
            eid = ta_pub[key]["excerpt_id"]
            pref = "_".join(eid.split("_")[:2])
            rk = f"G06_TA::{pref}"
            if rk in h_ref:
                for ha in H1_INFER_ARMS:
                    n_ta_chk += 1
                    got_ev = preds_locked[key][ha]
                    ref_ev = _strip_events(h_ref[rk][ha])
                    if ha in ("H1_V74_S3XC2", "H1_V74_D15") and pref not in clust_ta_prefs:
                        # Frozen eval_g06_h1_v74 only ran S3X-C0/C2 on TB + CLUST_TA_CTRL_PREFS + R0; check exact note parity
                        if _event_inv_delta(got_ev, ref_ev) != 0.0:
                            p_diffs.append(f"H1_TA {ha} {eid}: note drift vs ref")
                    elif got_ev != ref_ev:
                        p_diffs.append(f"H1_TA {ha} {eid}: event list mismatch (len {len(got_ev)} vs {len(ref_ev)})")
        dev_smoke_parity = {
            "n_base_checks": n_b_chk,
            "n_h1_checks": n_h_chk,
            "n_ta_checks": n_ta_chk,
            "n_diffs": len(p_diffs),
            "diffs": p_diffs[:20],
        }
        print(f"[dev-smoke parity] BASE_TB={n_b_chk}, H1_TB={n_h_chk}, TA={n_ta_chk}, diffs={len(p_diffs)}", flush=True)
        if p_diffs:
            print("  PARITY DIFFS:", p_diffs[:10], flush=True)

    c_free_post = round(shutil.disk_usage(disk_anchor).free / 1e9, 3)
    res_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    b3_s = arms_out[INCUMBENT_ARM]["tier_b_slices"].get(all_key, {})
    h1_s = arms_out[SOLE_HEADLINE_ARM]["tier_b_slices"].get(all_key, {})
    results_payload: Dict[str, Any] = {
        "schema": "g06_blind_v6_results_v1",
        "mode": mode_lbl,
        "utc_timestamp": res_ts,
        "authority": "F010_PRE_BLIND_LOCK.md / Entry 123 / Entry 124",
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
        "torch_version": torch_version_str,
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "incumbent_arm": INCUMBENT_ARM,
        "fullpool_diag_arm": FULLPOOL_DIAG_ARM,
        "secondary_policy": "strict_zero_bank_phase_a_and_b_embedded_sounding_labels",
        "t11_reuse_disabled": True,
        "t11_fe_sharing_disabled": True,
        "t15_proxy_cache_disabled": True,
        "all_proxy_cache_hits_zero": all_proxy_hits_zero,
        "n_proxy_cache_hits_by_arm": n_proxy_cache_hits_by_arm,
        "proxy_audit_by_arm": proxy_audit,
        "audit_blocked_main": audit_blocked_main,
        "audit_blocked_workers": audit_blocked_workers,
        "blind_v6_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "external_corpora_files_touched": 0,
        "topup_used_zero": topup_used_zero,
        "zero_leak_hits": 0,
        "manifest_splits_checked": manifest_splits_checked,
        "counts_observed": counts_obs,
        "items_ok": items_ok,
        "controls_present_31": controls_ok,
        "seals_unopened_pre": seals_unopened_ok,
        "workers": n_w,
        "h1_workers": n_h1,
        "cal_wall_s": cal_wall,
        "init_wall_s": init_wall,
        "phase_a1_neural_wall_s": phase_a1_wall,
        "phase_a2_param_wall_s": phase_a2_wall,
        "phase_a_wall_s": phase_a_wall,
        "phase_b_oracle_wall_s": phase_b_oracle_wall,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "worker_pa1_wall_s": {str(k): v for k, v in sorted(worker_pa1_wall.items())},
        "worker_pa2_wall_s": {str(k): v for k, v in sorted(worker_pa2_wall.items())},
        "worker_pb_wall_s": {str(k): v for k, v in sorted(worker_pb_wall.items())},
        "free_disk_gb_pre": c_free_pre,
        "free_disk_gb_post": c_free_post,
        "free_ram_gb_pre": free_ram_gb_pre,
        "avail_commit_gb_pre": avail_commit_gb_pre,
        "locked_cfg": LOCKED_CFG_DICT,
        "pre_grade_seal_sha256": seal_sha,
        "predictions_sha256": pred_sha,
        "pre_grade_seal_match": seal_match,
        "n_tracked_files": len(tracked_files),
        "sha_pre": sha_pre,
        "sha_post": sha_post,
        "sha_pre_eq_post": sha_ok,
        "skip_counts": skip_counts,
        "f1_max_inv_delta": f1_max_inv_delta,
        "max_clust_note_drift": max_clust_note_drift,
        "swap_inv_h1_v74": swap_inv_h1,
        "digital_silence_events": digital_silence_ev,
        "oracle_k_h1_d15": {"collapses": ok_d15_collapses, "checked": ok_d15_checked, "details": ok_d15_details},
        "oracle_k_h1_s3xc2": {"collapses": ok_s3x_collapses, "checked": ok_s3x_checked, "details": ok_s3x_details},
        "oracle_r0_scale_inv": ora_scale_inv,
        "oracle_summary": ora_out,
        "tracker_counters_b3_all": dict(sorted(tracker_b3_all.items())),
        "audit_companions": {
            "total_tp50_b3": int(b3_s.get("total_tp50_snd", 0)),
            "total_tp50_cand": int(h1_s.get("total_tp50_snd", 0)),
            "total_tp50_delta": int(h1_s.get("total_tp50_snd", 0)) - int(b3_s.get("total_tp50_snd", 0)),
            "total_pred_b3": int(b3_s.get("total_pred", 0)),
            "total_pred_cand": int(h1_s.get("total_pred", 0)),
            "total_pred_delta": int(h1_s.get("total_pred", 0)) - int(b3_s.get("total_pred", 0)),
            "delta_micro_r_snd": round(float(h1_s.get("micro_r_snd", 0.0)) - float(b3_s.get("micro_r_snd", 0.0)), 4),
            "h1_k1_collapse_count": h1_k1_collapses,
            "b3_k1_collapse_count": b3_k1_collapses,
            "m8_09_off50_b3": s5_detail["scalars"]["m8_09_off50_b3"],
            "m8_09_off50_cand": s5_detail["scalars"]["m8_09_off50_cand"],
            "m9_11_sub_a0_rec_cand": s5_detail["scalars"]["m9_11_sub_a0_rec_cand"],
        },
        "density_bounds_used": dens_bounds,
        "confirmatory_test": confirmatory_test,
        "safety_checks": safety_checks,
        "s5_detail": s5_detail,
        "generalization_checks": gen_checks,
        "continuity_floor": cont_floor,
        "beat_archived": beat_archived,
        "headline_verdict": verdict,
        "paired_comparisons": paired,
        "ta_outliers_cand_vs_b3": ta_diffs,
        "tb_outliers_cand_vs_b3": tb_diffs,
        "dev_smoke_parity": dev_smoke_parity,
        "arms": arms_out,
    }

    recount_info = _clean_room_recount(
        pred_path, ta_man_p, tb_dir, tb_slug_map, tb_pub, ta_pub, all_key,
        results_payload, ev_g06, ev_g04, ev_g02, ev_s2, b1_m, g03_s2_m,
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

    parity_ok = True if (dev_smoke_parity is None) else bool(dev_smoke_parity["n_diffs"] == 0)
    verified = bool(
        sha_ok and seal_match and items_ok and controls_ok and splits_ok and seals_unopened_ok and topup_used_zero
        and all_proxy_hits_zero and audit_blocked_main == 0 and audit_blocked_workers == 0
        and nonfin == 0 and recount_info["recount_mismatches"] == 0 and parity_ok
        and (not _contains_post_d15_key(results_payload))
    )
    rec_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    recount_payload = {
        "schema": "g06_blind_v6_recount_receipt_v1",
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
        "controls_present_31": controls_ok,
        "splits_ok": splits_ok,
        "manifest_splits_checked": manifest_splits_checked,
        "seals_unopened_pre": seals_unopened_ok,
        "topup_used_zero": topup_used_zero,
        "t11_reuse_disabled": True,
        "t11_fe_sharing_disabled": True,
        "t15_proxy_cache_disabled": True,
        "all_proxy_cache_hits_zero": all_proxy_hits_zero,
        "n_proxy_cache_hits_by_arm": n_proxy_cache_hits_by_arm,
        "proxy_audit_by_arm": proxy_audit,
        "audit_blocked_main": audit_blocked_main,
        "audit_blocked_workers": audit_blocked_workers,
        "nonfinite_count": nonfin,
        "zero_leak_hits": 0,
        "zero_leak_details": [],
        "recount_arms": list(RECOUNT_ARMS),
        "recount_mismatches": recount_info["recount_mismatches"],
        "recount_details": recount_info["mismatch_details"],
        "f1_max_inv_delta": f1_max_inv_delta,
        "max_clust_note_drift": max_clust_note_drift,
        "swap_inv_h1_v74": swap_inv_h1,
        "digital_silence_events": digital_silence_ev,
        "oracle_k_h1_d15": {"collapses": ok_d15_collapses, "checked": ok_d15_checked},
        "oracle_k_h1_s3xc2": {"collapses": ok_s3x_collapses, "checked": ok_s3x_checked},
        "blind_v6_queries_opened": 0 if args.dev_smoke else 1,
        "permanently_retired": bool(not args.dev_smoke),
        "retries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "external_corpora_files_touched": 0,
        "headline_verdict": verdict,
        "sole_headline_arm": SOLE_HEADLINE_ARM,
        "dev_smoke_parity": dev_smoke_parity,
        "artifacts": {
            pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
            seal_path.name: {"sha256": seal_sha, "bytes": seal_bytes},
            res_path.name: {"sha256": res_sha, "bytes": len(res_bytes_lf)},
        },
        "free_disk_gb": c_free_post,
        "free_ram_gb_pre": free_ram_gb_pre,
        "avail_commit_gb_pre": avail_commit_gb_pre,
        "total_wall_s": results_payload["total_wall_s"],
    }
    rec_text = json.dumps(recount_payload, indent=2, sort_keys=True, allow_nan=False)
    rec_bytes_lf = to_lf_bytes(rec_text)
    rec_sha = sha256_bytes(rec_bytes_lf)

    ret_text: Optional[str] = None
    ret_bytes_lf: Optional[bytes] = None
    if not args.dev_smoke:
        ret_payload = {
            "schema": "g06_blind_v6_retirement_receipt_v1",
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "authority": "F010_PRE_BLIND_LOCK.md / Entry 123 / Entry 124",
            "status": "PERMANENTLY_RETIRED",
            "blind_v6_queries_opened": 1,
            "permanently_retired": True,
            "retries": 0,
            "sole_headline_arm": SOLE_HEADLINE_ARM,
            "incumbent_arm": INCUMBENT_ARM,
            "headline_verdict": verdict,
            "verified": verified,
            "zero_leak_hits": 0,
            "artifacts": {
                pred_path.name: {"sha256": pred_sha, "bytes": pred_bytes},
                seal_path.name: {"sha256": seal_sha, "bytes": seal_bytes},
                res_path.name: {"sha256": res_sha, "bytes": len(res_bytes_lf)},
                rec_path.name: {"sha256": rec_sha, "bytes": len(rec_bytes_lf)},
            },
        }
        ret_text = json.dumps(ret_payload, indent=2, sort_keys=True, allow_nan=False)
        ret_bytes_lf = to_lf_bytes(ret_text)

    scan_bundle: Dict[str, str] = {
        pred_path.name: pred_path.read_text(encoding="utf-8"),
        seal_path.name: seal_path.read_text(encoding="utf-8"),
        res_path.name: res_text,
        rec_path.name: rec_text,
    }
    if ret_text is not None:
        scan_bundle[ret_path.name] = ret_text

    bundle_hits = _zero_leak_scan(
        scan_bundle,
        dynamic_secrets=dynamic_secrets,
        private_dir_tokens=priv_tokens,
        patch_name_secrets=patch_name_secrets,
        seed_secrets=seed_secrets,
        engine_secrets=engine_secrets + ["sfz"],
    )
    if bundle_hits:
        return _write_q_and_retire("FAILED_LEAK_QUARANTINED", "PERMANENTLY_RETIRED_QUARANTINED", "phase_b_5json_bundle_leak", bundle_hits, 3)

    res_path.write_bytes(res_bytes_lf)
    rec_path.write_bytes(rec_bytes_lf)
    if ret_bytes_lf is not None:
        ret_path.write_bytes(ret_bytes_lf)
        if canon_ret_path.resolve() != ret_path.resolve():
            canon_ret_path.parent.mkdir(parents=True, exist_ok=True)
            canon_ret_path.write_bytes(ret_bytes_lf)

    print(
        f"\n[eval_g06_blind_v6] {mode_lbl} COMPLETE: verified={verified} verdict={verdict!r} "
        f"M50({all_key}): H1={h1_s.get('m50_snd')} vs B3={b3_s.get('m50_snd')} "
        f"(md4={confirmatory_test['mean_diff_4dp']:+.4f}, p1={confirmatory_test['p1_gt']:.3e}) "
        f"recount_mm={recount_info['recount_mismatches']} leaks=0 wall={results_payload['total_wall_s']}s",
        flush=True,
    )
    return 0 if verified else 2


if __name__ == "__main__":
    raise SystemExit(main())
