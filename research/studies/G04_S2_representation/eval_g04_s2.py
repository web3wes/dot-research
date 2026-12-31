#!/usr/bin/env python3
"""`G04-S2` Two-Phase `dev`-Only Evaluator (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements Director Entry 065 (`#496`, unanimous 6/6 `AUTO-GO G04-S2a`) & frozen
`G04_S2_PROTOCOL.md` (`v1.1`, `75b7e993...`):
- `0` `blind_v4` queries, `0` retired blind reads (`G01/G02/G03`), `0` real audio enrolled,
  `0` `general_separator_bank` reads during inference or grading.
- `install_audit_guard()` strictly inside `main()` (`allow_ret_receipts=True`) and
  worker functions (`allow_ret_receipts=False`) (`AST top_expr == []`).
- `allow_pickle=False` on every `np.load`; zero hardcoded private directory literals.
- Exact `39`-file `PRE == POST` SHA pinning (`C-N1`, `§6 L196`).
- Exact `fractions.Fraction` gate checks for integer-count / exact-rational comparisons.
- **Phase A (`148` items):** Open-loop oracle ablation (`10` primary arms + `s2c_2_se_ild`
  auto-stacked on best safety-passing `S2-A`, sharing `step1_caches` across `F3-Kron` arms),
  `M6_05/06` prefix-ablated pairs, frozen `rest_frames` split (`true_silent` `r_t <= 1e-6` vs
  `wet_tail` `r_t > 1e-6`), `0/2` synthetic silent-frame check, `R0_01/02` scale invariance,
  `L <-> R` swap invariance (gated `< 1e-12` for `nmf_v2`, logged non-blocking for `S2-A/C2`),
  pre- vs post-prune counts, and native `48 kHz` parabolic inharmonicity `AUROC` probe.
- **Phase B (`288` items):** Paired `2x2` closed-loop `30`-mix `dev` shield
  `{s2_0, best S2-A/C2 [, best S2-B/C1]} x {s1b_0_parity, s1b_core_12}` with mandatory
  dual caller guard (Entry 064 `#488 §3`, `D-S2-8`), fresh `s3a_cache={}` per song/arm,
  all `38` `G04-S1b` chassis gates + `other_wrong_pitch_ev == 0` on `M6_07/08` + `M7_08 oct==0`.
"""
from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

FS_WAV = 8388608.0
MIDI_KEYS = list(range(21, 109))
FAITHFUL_HI_SNR_4 = {"g3d_04", "g3d_06", "g3d_07", "g3d_10"}
G01_TIER_B_SLUGS = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)
ALLOWED_PREEXIST_SHORT_40MS: Set[Tuple[str, int, float, float]] = {
    ("G02_TA::M1_03_3trk_center_m6dB", 58, 2.77, 2.8),
}
SWAP_CHECK_KEYS = (
    "G04_TA::R0_01_scale_05x_3trk_plate",
    "G04_TA::M6_07_ctrl_bright_single_no_oct",
)
R0_F64_KEYS = (
    "G04_TA::R0_01_scale_05x_3trk_plate",
    "G04_TA::R0_02_scale_20x_3trk_plate",
    "G03_TA::R0_01_scale_05x_3trk_plate",
    "G03_TA::R0_02_scale_20x_3trk_plate",
)

FORBIDDEN_TOKENS = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "blind_eval_s3b",
    "blind_eval_g02_v2",
    "blind_eval_g03_v3",
    "tier_a_blind",
    "tier_b_blind",
    "blind_v2",
    "blind_v3",
    "blind_v4",
)

ALLOWED_PUBLIC_RET_FILES = (
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
)

# 37 pinned files (+ dynamic g04_s2_observer & eval_g04_s2 = 39 total PRE == POST)
EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_S1": "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7",
    "G04_CONTRACT": "b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6",
    "build_g04_tier_a": "0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec",
    "build_g04_tier_b": "fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    "g02_ret": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_ret": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    "g04_ta_dev_manifest": "f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435",
    "g04_sw_dev_manifest": "90382029e6d56ac187b52ae9bc15028e6e1132188136c7b7c91d16f9c338ab67",
    "g04_tb_dev_manifest": "4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g04_s1": "a2a7f9400e0877ba9e14a472bcbe239c464dc8cd205d2daf1e6344957a1328ab",
    "G04_S1_PROTOCOL": "dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e",
    "G04_S1A_REPORT": "195210f56f3dac68197564636e93929bf9a4fc55ad69851a02ee46f6a33a0426",
    "G04_S1B_ADDENDUM": "7ed424054730b6428a163a84bb7ed753573700536e7e545e7ae956c94c773ab8",
    "G04_S1B_REPORT": "c997caaa588400c06c22a20979c6827357928865710106323e8b222c57d5b400",
    "g04_s1a_results": "13b28f8e7b6f219e2019c38effb465d2138aa780daa4006a9b6e81719bdf28ca",
    "g04_s1a_events": "d505f26b417d15a71917c7a8bb901b6235a816de140abe80b1b8423edd3717eb",
    "g04_s1b_results": "ba34c955bc5e7ee942db9ba06afbb5053aabf43da002f2c1be34016df1f993da",
    "g04_s1b_events": "6a399b5885ad23d6d7e2eb490d7cebb972bb732f20e95596f479eca6b2afc39b",
    "g03_s1b_results": "25672424249ecf9fca8318f34f67c1101eeb710112d38de583bead46321d6c54",
    "g04_dev_baseline_results": "750c6a605b3078219b23ad9cb501dbcd2dadefcbf68bc7d9d2a7fb9a00fbec40",
    "G04_S2_PROTOCOL": "75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c",
}

EXPECTED_SHAS_S2B_EXTRA: Dict[str, str] = {
    "G04_S2A_REPORT": "2b4dbebca192fafb98833831fd315cddc7c280bcb0f68a8a94005394ee937143",
    "g04_s2a_phase_a_results": "c2588147cc383bb07c7802953720811cd7c75fcdf01d74c75a672239ba022c57",
    "g04_s2a_phase_b_results": "81273f29cc2a1439e1c0195c57850a2ccb82e9573f3bc02e7a59befb75dadcd1",
    "g04_s2a_phase_b_events": "66107ef7e2d47cbd269cb5a91ac8052fe92118524db4a5c8aca3cbe6f34101aa",
    "G04_S2B_ADDENDUM": "68e61e3cb2211f82451e9865f900876a7d8252217c7ca892da3b389d6ea5628a",
}

PHASE_A_ARMS_PASS1: List[Tuple[str, Dict[str, Any], int]] = [
    # (arm_id, G04S2Config kwargs, complexity_rank)
    ("s2_0_f3kron_ref", {"family": "f3kron", "s2a_mode": "none"}, 0),
    ("s2a_1_skirt", {"family": "f3kron", "s2a_mode": "skirt"}, 1),
    ("s2a_2_free", {"family": "f3kron", "s2a_mode": "free"}, 1),
    ("s2a_3_corrob", {"family": "f3kron", "s2a_mode": "corrob"}, 1),
    ("s2b_0_nmf_legacy", {"family": "nmf_legacy"}, 4),
    ("s2b_1_pf_norm_abg", {"family": "nmf_v2", "n_sources": 4}, 4),
    ("s2b_2_eq", {"family": "nmf_v2", "use_eq": True, "n_sources": 4}, 5),
    ("s2b_3_oct_gate", {"family": "nmf_v2", "use_eq": True, "use_oct_gate": True, "n_sources": 4}, 6),
    ("s2b_3_m6", {"family": "nmf_v2", "use_eq": True, "use_oct_gate": True, "n_sources": 6}, 8),
    ("s2c_1_two_regime", {"family": "nmf_v2", "use_eq": True, "use_oct_gate": True, "use_two_regime": True, "n_sources": 4}, 7),
]

PHASE_A_ARMS_S2B_PASS1: List[Tuple[str, Dict[str, Any], int]] = [
    ("s2_0_f3kron_ref", {"family": "f3kron", "s2a_mode": "none"}, 0),
    ("s2a_1_skirt", {"family": "f3kron", "s2a_mode": "skirt"}, 1),
    ("s2a_1_step2only", {"family": "f3kron", "s2a_mode": "skirt_step2only"}, 1),
    ("s2a_1_skirt12", {"family": "f3kron", "s2a_mode": "skirt12"}, 1),
    ("s2a_1_fl15", {"family": "f3kron", "s2a_mode": "skirt_fl15"}, 1),
    ("s2b_0_nmf_legacy", {"family": "nmf_legacy"}, 4),
    ("s2b_ctrl_leg_hp", {"family": "nmf_v2", "n_sources": 4, "lam_l1": 1.5, "tau_h": 0.22}, 4),
    ("s2b_ls_base", {"family": "nmf_v2", "use_logsum": True, "use_eq": True, "mu_eq_override": 40.0, "n_sources": 4, "n_iter": 60, "use_oct_gate": False}, 5),
    ("s2b_ls_oct", {"family": "nmf_v2", "use_logsum": True, "use_eq": True, "mu_eq_override": 40.0, "n_sources": 4, "n_iter": 60, "use_oct_gate": True, "use_s2b_tb1_post_fix": True, "delta_oct_rel": True, "use_suboct_swap": True}, 6),
    ("s2b_ls_m6", {"family": "nmf_v2", "use_logsum": True, "use_eq": True, "mu_eq_override": 40.0, "n_sources": 6, "n_iter": 60, "use_oct_gate": True, "use_s2b_tb1_post_fix": True, "delta_oct_rel": True, "use_suboct_swap": True}, 8),
]

S2A_FAMILY = ("s2a_1_skirt", "s2a_2_free", "s2a_3_corrob", "s2c_2_se_ild")
S2B_FAMILY = ("s2b_1_pf_norm_abg", "s2b_2_eq", "s2b_3_oct_gate", "s2b_3_m6", "s2c_1_two_regime")

S2A_FAMILY_S2B = ("s2a_1_skirt", "s2a_1_step2only", "s2a_1_skirt12", "s2a_1_fl15", "s2c_2_pred_ild")
S2B_FAMILY_S2B = ("s2b_ctrl_leg_hp", "s2b_ls_base", "s2b_ls_oct", "s2b_ls_m6", "s2b_hybrid_prop")
NMF_V2_SWAP_GATED = {
    "s2b_1_pf_norm_abg", "s2b_2_eq", "s2b_3_oct_gate", "s2b_3_m6", "s2c_1_two_regime",
    "s2b_ctrl_leg_hp", "s2b_ls_base", "s2b_ls_oct", "s2b_ls_m6",
}

T11_SENTINEL_KEYS: Tuple[str, ...] = (
    "G04_TB::g4d_01",
    "G04_TB::g4d_05",
    "G04_TA::M7_08_ctrl_single_pluck_no_oct_async",
    "G04_TA::R0_01_scale_05x_3trk_plate",
    "G04_TA::R0_02_scale_20x_3trk_plate",
    "G02_TB::g2d_01_2trk_keyscape_trilian_clean",
    "G02_TB::g2d_02_2trk_synth_pad_pluck_plate",
    "G02_TB::g2d_03_3trk_continuous_bed_lead_reentry",
    "G02_TB::g2d_04_3trk_acoustic_keys_bass_fm",
    "G02_TB::g2d_05_3trk_dense_fm_buscomp",
    "G02_TB::g2d_06_4trk_fullband_plate_comp",
)
T11_SENTINEL_SET: Set[str] = set(T11_SENTINEL_KEYS)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_audit_guard(tag: str, allow_ret_receipts: bool = False) -> None:
    priv_tok = "custodian_" + "private"

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                if priv_tok in s:
                    raise PermissionError(f"[{tag}] Blocked {ev} on private dir: {s}")
                if allow_ret_receipts and ev in ("open", "os.stat") and any(s.endswith(a) for a in ALLOWED_PUBLIC_RET_FILES):
                    return
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad} in {s}")

    sys.addaudithook(_hook)


def _ge_d(x: float, y: float) -> bool:
    return round(float(x) - float(y), 6) >= 0.0


def _gt_d(x: float, y: float) -> bool:
    return round(float(x) - float(y), 6) > 0.0


def _le_d(x: float, y: float) -> bool:
    return round(float(y) - float(x), 6) >= 0.0


def _load_wav(audio_abs: str, scale: float, sr_exp: Optional[int] = None) -> np.ndarray:
    p = Path(audio_abs)
    if p.suffix.lower() == ".npy":
        w = np.load(str(p), allow_pickle=False).astype(np.float64, copy=False)
    else:
        w, sr_in = sf.read(str(p), dtype="float64", always_2d=True)
        if sr_exp is not None:
            assert int(sr_in) == int(sr_exp), f"sr mismatch {sr_in} != {sr_exp} on {p}"
    if w.ndim == 1:
        w = np.stack([w, w], axis=1)
    elif w.shape[1] == 1:
        w = np.repeat(w, 2, axis=1)
    else:
        w = w[:, :2]
    if abs(scale - 1.0) > 1e-12:
        w = w * float(scale)
    return w


def _build_39_tracked_paths(br: Path, s2_dir: Path, self_p: Path, run_tag: str = "s2a") -> Dict[str, Path]:
    s1_dir = br / "studies/G04_S1_tracker_chassis"
    d = {
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": br / "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": br / "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_S1": s1_dir / "g04_s1_observer.py",
        "G04_CONTRACT": br / "benchmarks/G04/G04_CONTRACT.md",
        "build_g04_tier_a": br / "benchmarks/G04/build_g04_tier_a.py",
        "build_g04_tier_b": br / "benchmarks/G04/build_g04_tier_b.py",
        "g02_seal_a": br / "benchmarks/G02/tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks/G02/tier_b_g02_blind_seal_receipt.json",
        "g03_seal_a": br / "benchmarks/G03/tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks/G03/tier_b_g03_blind_seal_receipt.json",
        "g04_seal_a": br / "benchmarks/G04/tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks/G04/tier_b_g04_blind_seal_receipt.json",
        "g02_ret": br / "studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
        "g03_ret": br / "studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
        "g04_ta_dev_manifest": br / "benchmarks/G04/tier_a_dev/manifest.json",
        "g04_sw_dev_manifest": br / "benchmarks/G04/tier_a_dev_reverb_sweep/manifest.json",
        "g04_tb_dev_manifest": br / "benchmarks/G04/tier_b_dev/manifest.json",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
        "eval_g04_dev": br / "benchmarks/G04/eval_g04_dev.py",
        "eval_g04_s1": s1_dir / "eval_g04_s1.py",
        "G04_S1_PROTOCOL": s1_dir / "G04_S1_PROTOCOL.md",
        "G04_S1A_REPORT": s1_dir / "G04_S1A_REPORT.md",
        "G04_S1B_ADDENDUM": s1_dir / "G04_S1B_ADDENDUM.md",
        "G04_S1B_REPORT": s1_dir / "G04_S1B_REPORT.md",
        "g04_s1a_results": s1_dir / "dev_run_s1a/g04_s1a_results.json",
        "g04_s1a_events": s1_dir / "dev_run_s1a/g04_s1a_events.json",
        "g04_s1b_results": s1_dir / "dev_run_s1b/g04_s1b_results.json",
        "g04_s1b_events": s1_dir / "dev_run_s1b/g04_s1b_events.json",
        "g03_s1b_results": br / "studies/G03_F3_representation/dev_run_s1b/g03_s1b_results.json",
        "g04_dev_baseline_results": br / "benchmarks/G04/phase0b_baseline/g04_dev_baseline_results.json",
        "G04_S2_PROTOCOL": s2_dir / "G04_S2_PROTOCOL.md",
        "g04_s2_observer": s2_dir / "g04_s2_observer.py",
        "eval_g04_s2": self_p,
    }
    if run_tag == "s2b":
        d.update({
            "G04_S2A_REPORT": s2_dir / "G04_S2A_REPORT.md",
            "g04_s2a_phase_a_results": s2_dir / "dev_run_s2a/g04_s2a_phase_a_results.json",
            "g04_s2a_phase_b_results": s2_dir / "dev_run_s2a/g04_s2a_phase_b_results.json",
            "g04_s2a_phase_b_events": s2_dir / "dev_run_s2a/g04_s2a_phase_b_events.json",
            "G04_S2B_ADDENDUM": s2_dir / "G04_S2B_ADDENDUM.md",
        })
    return d


def _collect_stream(
    procs: Sequence[Any],
    q: Any,
    item_tag: str,
    done_tag: str,
    timeout_s: float,
    join_procs: bool = False,
) -> Tuple[Dict[str, Any], List[float], Dict[str, Any], Dict[int, float]]:
    raw: Dict[str, Any] = {}
    inits: List[float] = []
    meta_w: Dict[str, Any] = {}
    work_times: Dict[int, float] = {}
    done = 0
    n_p = len(procs)
    t_start = time.perf_counter()
    while done < n_p:
        try:
            msg = q.get(timeout=15.0)
        except queue.Empty:
            for p in procs:
                if (not p.is_alive()) and p.exitcode not in (None, 0):
                    for q2 in procs:
                        if q2.is_alive():
                            q2.terminate()
                    raise RuntimeError(f"Worker pid={p.pid} crashed with exitcode={p.exitcode}")
            if time.perf_counter() - t_start > timeout_s:
                for q2 in procs:
                    if q2.is_alive():
                        q2.terminate()
                raise TimeoutError(f"Workers timed out after {timeout_s}s (done={done}/{n_p})")
            continue
        tag = msg[0]
        if tag == "ERR":
            for q2 in procs:
                if q2.is_alive():
                    q2.terminate()
            raise RuntimeError(f"Worker {msg[1]} error:\n{msg[2]}")
        if tag == item_tag:
            _, k, v = msg
            raw[k] = v
        elif tag == done_tag:
            _, wid, init_s, mw, ws = msg
            inits.append(float(init_s))
            work_times[int(wid)] = float(ws)
            if mw is not None:
                meta_w = mw
            done += 1
        else:
            raise RuntimeError(f"Unexpected queue tag: {tag!r}")
    if join_procs:
        for p in procs:
            p.join(timeout=60)
            if p.exitcode != 0:
                raise RuntimeError(f"Worker pid={p.pid} exited {p.exitcode}")
    return raw, inits, meta_w, work_times


def _clusters_from_notes(gt_notes: Sequence[Dict[str, Any]], gap_s: float) -> List[float]:
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    cl: List[float] = []
    for on in onsets:
        if not cl or (on - cl[-1]) > gap_s:
            cl.append(on)
    return cl


def _extract_frames_a(wav: np.ndarray, sr: int, clusters: Sequence[float], bank: Any, is_g01_sync: bool = False) -> List[Dict[str, Any]]:
    dur_tot = len(wav) / float(sr)
    if is_g01_sync:
        c_pts = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
        ex = bank.extract(wav, centers_samp=c_pts)
        return [{
            "v6": np.mean(ex["V_mr"], axis=0), "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0), "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"],
            "n_frames": int(len(c_pts)), "t_span": float(c_pts[-1] - c_pts[0]) / float(sr),
        }]
    frs: List[Dict[str, Any]] = []
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else dur_tot
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        lo_t = min(tc + 0.025, max(0.0, dur_tot - 0.01))
        hi_t = max(lo_t, t_hi)
        c_pts = np.unique(np.clip(np.linspace(lo_t, hi_t, 3), 0.0, max(0.0, dur_tot - 0.01)) * sr).astype(np.int64)
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
        ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
        frs.append({
            "v6": np.mean(ex["V_mr"], axis=0), "p_raw_db": np.median(ex["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex["TBCR_db"], axis=0), "f_peak_h1": ex["f_peak_h1"],
            "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
        })
    return frs


def _extract_rest_frames(wav: np.ndarray, sr: int, rest_windows: Sequence[Sequence[float]], bank: Any) -> List[Dict[str, Any]]:
    rfrs: List[Dict[str, Any]] = []
    dur_tot = len(wav) / float(sr)
    for t0r, t1r in rest_windows:
        tt = float(t0r) + 0.12
        while tt <= float(t1r) - 0.12:
            t_hi = min(tt + 0.24, float(t1r) - 0.02)
            if t_hi > tt + 0.02:
                c_pts = np.unique(np.clip(np.linspace(tt, t_hi, 3), 0.0, max(0.0, dur_tot - 0.01)) * sr).astype(np.int64)
                wb = (int(float(t0r) * sr), int(min(len(wav), float(t1r) * sr)))
                ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
                rfrs.append({
                    "v6": np.mean(ex["V_mr"], axis=0), "p_raw_db": np.median(ex["P_raw_db"], axis=0),
                    "tbcr_db": np.median(ex["TBCR_db"], axis=0), "f_peak_h1": ex["f_peak_h1"],
                    "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"],
                    "n_frames": max(1, int(len(c_pts))),
                    "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
                })
            tt += 0.25
    return rfrs


def _run_phase_a_arm_on_frames(
    obs: Any,
    par: Dict[str, Any],
    cfg: Any,
    f3_cfg: Any,
    frames: List[Dict[str, Any]],
    rest_frames: List[Dict[str, Any]],
    cal: Dict[str, Any],
    s1_caches: Optional[List[Dict[str, Any]]],
    rest_s1_caches: Optional[List[Dict[str, Any]]],
    s_ref_it: Optional[float] = None,
    extra_cands_list: Optional[List[List[int]]] = None,
    rest_extra_cands_list: Optional[List[List[int]]] = None,
    want_nmf_H: bool = False,
) -> Tuple[np.ndarray, List[List[int]], List[int], Dict[str, Any]]:
    T = len(frames)
    N_B = int(par["b1"].N_B)
    diag: Dict[str, Any] = {}
    if cfg.family in ("f3kron", "hybrid"):
        use_cfg = dataclasses.replace(cfg, family="f3kron") if cfg.family == "hybrid" else cfg
        sc_mat = np.zeros((T, 88), dtype=np.float64)
        se_tot = {"band_eval": 0, "band_pass": 0, "chimera_eval": 0}
        for ci, fr in enumerate(frames):
            s1c = s1_caches[ci] if s1_caches is not None else None
            xc = extra_cands_list[ci] if (extra_cands_list is not None and ci < len(extra_cands_list)) else None
            _, sc, _, mf = obs.infer_frame_g04s2(
                fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal,
                cfg=use_cfg, f3_cfg=f3_cfg, h1_is_peak=fr["h1_is_peak"], mod_band_db=fr["mod_band_db"],
                n_frames=fr["n_frames"], t_span=fr["t_span"], step1_cache=s1c, parents=par, return_meta=True,
                extra_cands=xc,
            )
            sc_mat[ci] = sc
            ss = mf.get("se_ild_stats") if isinstance(mf, dict) else None
            if ss:
                for sk in se_tot:
                    se_tot[sk] += int(ss.get(sk, 0))
        r_fp_vec: List[int] = []
        for ri, rfr in enumerate(rest_frames):
            if s_ref_it is not None and float(np.mean(rfr["v6"][:, :N_B])) <= obs.SILENT_RT_THR * float(s_ref_it):
                r_fp_vec.append(0)
                continue
            rs1 = rest_s1_caches[ri] if rest_s1_caches is not None else None
            rxc = rest_extra_cands_list[ri] if (rest_extra_cands_list is not None and ri < len(rest_extra_cands_list)) else None
            sr_l, _, _, mf = obs.infer_frame_g04s2(
                rfr["v6"], rfr["p_raw_db"], rfr["tbcr_db"], rfr["f_peak_h1"], cal,
                cfg=use_cfg, f3_cfg=f3_cfg, h1_is_peak=rfr["h1_is_peak"], mod_band_db=rfr["mod_band_db"],
                n_frames=rfr["n_frames"], t_span=rfr["t_span"], step1_cache=rs1, parents=par, return_meta=True,
                extra_cands=rxc,
            )
            r_fp_vec.append(1 if len(sr_l) > 0 else 0)
            ss = mf.get("se_ild_stats") if isinstance(mf, dict) else None
            if ss:
                for sk in se_tot:
                    se_tot[sk] += int(ss.get(sk, 0))
        if use_cfg.use_se_ild:
            diag["se_ild_stats"] = se_tot
        return sc_mat, [], r_fp_vec, diag

    if cfg.family == "nmf_legacy":
        g03_s1 = par["g03_s1"]
        _, sc_mat = g03_s1.infer_song_f3_nmf(frames, cal, n_sources=4, n_iter=45, parents={"b1": par["b1"], "s3a": par["s3a"]})
        r_fp_vec = []
        if rest_frames:
            if s_ref_it is not None:
                act_ri = [ri for ri, rfr in enumerate(rest_frames) if float(np.mean(rfr["v6"][:, :N_B])) > obs.SILENT_RT_THR * float(s_ref_it)]
                r_fp_vec = [0] * len(rest_frames)
                if act_ri:
                    s_all, _ = g03_s1.infer_song_f3_nmf(frames + [rest_frames[ri] for ri in act_ri], cal, n_sources=4, n_iter=45, parents={"b1": par["b1"], "s3a": par["s3a"]})
                    for j, ri in enumerate(act_ri):
                        r_fp_vec[ri] = 1 if len(s_all[T + j]) > 0 else 0
            else:
                s_all, _ = g03_s1.infer_song_f3_nmf(frames + rest_frames, cal, n_sources=4, n_iter=45, parents={"b1": par["b1"], "s3a": par["s3a"]})
                r_fp_vec = [1 if len(st) > 0 else 0 for st in s_all[T:]]
        return sc_mat.astype(np.float64), [], r_fp_vec, diag

    if cfg.family == "nmf_v2":
        _, sc_mat, H_full, aux = obs.infer_song_f3_nmf_v2(frames, cal, cfg=cfg, parents=par, cap_max_poly=False)
        r_fp_vec = []
        H_rest = None
        if rest_frames:
            if want_nmf_H:
                sr_list, _, _, H_rest = obs.score_frames_frozen_f3_nmf_v2(rest_frames, aux, cal, cfg, parents=par, cap_max_poly=False, return_H=True)
            else:
                sr_list, _, _ = obs.score_frames_frozen_f3_nmf_v2(rest_frames, aux, cal, cfg, parents=par, cap_max_poly=False)
            r_fp_vec = [1 if len(st) > 0 else 0 for st in sr_list]
        am = np.asarray(aux["alpha_m"], dtype=np.float64)
        am_mean = np.mean(am, axis=(0, 1)) if am.size > 0 else np.zeros(7, dtype=np.float64)
        gb = np.asarray(aux["g_b"], dtype=np.float64)
        gb_lo = float(np.min(gb)) if gb.size > 0 else 1.0
        gb_hi = float(np.max(gb)) if gb.size > 0 else 1.0
        gb_span_db = float(10.0 * math.log10(max(gb_hi, 1e-30) / max(gb_lo, 1e-30)))
        diag = {
            "mean_a_bg": round(float(aux["mean_a_bg"]), 6),
            "max_a_bg": round(float(aux["max_a_bg"]), 6),
            "n_reg0": int(aux["n_reg0"]),
            "n_reg1": int(aux["n_reg1"]),
            "two_regime_tied": bool(aux["two_regime_tied"]),
            "theta": [round(float(x), 5) for x in aux["theta"]],
            "g_b_minmax": [round(gb_lo, 5), round(gb_hi, 5)],
            "g_b_db_span": round(gb_span_db, 4),
            "alpha_m_mean": [round(float(x), 5) for x in am_mean],
            "a01_share": round(float(am_mean[0] + am_mean[1]), 5) if am_mean.size >= 2 else 0.0,
            "n_pruned": int(sum(len(p) for p in aux["pre_prune_S_list"]) - int(np.sum(sc_mat > 0.0))) if aux["pre_prune_S_list"] else 0,
            "refit_abg_on_prune": bool(aux["refit_abg_on_prune"]),
        }
        if want_nmf_H:
            diag["_H_full"] = H_full
            diag["_H_rest"] = H_rest
            diag["_tau_h"] = float(aux.get("tau_h", 0.10))
        return sc_mat.astype(np.float64), aux["pre_prune_S_list"], r_fp_vec, diag

    raise ValueError(f"Unknown family {cfg.family}")


def _worker_fn_a_persistent(
    wid: int,
    obs_path: str,
    cal48: Dict[str, Any],
    cal441: Dict[str, Any],
    pass1_specs: List[Tuple[str, Dict[str, Any]]],
    work_q: Any,
    cmd_q: Any,
    out_q: Any,
    run_tag: str,
) -> None:
    try:
        install_audit_guard(f"G04_S2A_W{wid}", allow_ret_receipts=False)
        assert __debug__, "Worker must NOT run with -O!"
        t_init = time.perf_counter()
        obs = load_mod("g04_s2_observer_wa", Path(obs_path))
        par = obs.load_parents(verify_sha=True)
        bank48 = par["s3a"].MultiResParsevalBankS3(48000)
        bank441 = par["s3a"].MultiResParsevalBankS3(44100)
        b1 = par["b1"]
        N_B = int(b1.N_B)
        f3_cfg = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=8)
        cfgs_p1 = [(aid, obs.G04S2Config(**kw)) for aid, kw in pass1_specs]
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()

        def _make_sil_frames() -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[Dict[str, Any]]]:
            c_s = np.array([int(t * 48000) for t in (0.15, 0.30, 0.45)], dtype=np.int64)
            def _ex(w: np.ndarray) -> Dict[str, Any]:
                ex = bank48.extract(w, centers_samp=c_s)
                return {
                    "v6": np.mean(ex["V_mr"], 0), "p_raw_db": np.median(ex["P_raw_db"], 0),
                    "tbcr_db": np.median(ex["TBCR_db"], 0), "f_peak_h1": ex["f_peak_h1"],
                    "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"], "n_frames": 3, "t_span": 0.30,
                }
            amp_ref = 0.5 * FS_WAV
            t_arr = np.arange(48000, dtype=np.float64) / 48000.0
            mono_ref = amp_ref * np.sin(2.0 * math.pi * 440.0 * t_arr)
            w_ref = np.stack([mono_ref, mono_ref], axis=1)
            w_z = np.zeros((48000, 2), dtype=np.float64)
            w_n = np.random.default_rng(0).normal(0.0, 1e-4 * amp_ref, (48000, 2))
            fr_ref = _ex(w_ref)
            r_frs = [_ex(w_z), _ex(w_n)]
            s_ref_s = max(float(np.mean(fr_ref["v6"][:, :N_B])), 1e-300)
            noref_frs = [_ex(w_z), _ex(np.random.default_rng(0).normal(0.0, 1e-4, (48000, 2)))]
            return fr_ref, r_frs, s_ref_s, noref_frs

        def _eval_silent(cfgs_sub: Sequence[Tuple[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int]]:
            sil_fp: Dict[str, int] = {}
            wn_nr: Dict[str, int] = {}
            fr_ref, r_frs, s_ref_s, noref_frs = _make_sil_frames()
            for aid, cfg in cfgs_sub:
                if run_tag == "s2b":
                    xc_ref = rxc_ref = xc_nr = None
                    if cfg.family == "hybrid":
                        hc = obs.make_hybrid_nmf_cfg(cfg)
                        _, _, Hr, ar = obs.infer_song_f3_nmf_v2([fr_ref], cal48, cfg=hc, parents=par, cap_max_poly=False)
                        th = float(ar.get("tau_h", 0.10))
                        xc_ref = [obs.extract_nmf_ls_proposals(Hr[0], th, int(cfg.hybrid_top_k), -0.5)]
                        _, _, _, Hrr = obs.score_frames_frozen_f3_nmf_v2(r_frs, ar, cal48, hc, parents=par, cap_max_poly=False, return_H=True)
                        rxc_ref = [obs.extract_nmf_ls_proposals(Hrr[j], th, int(cfg.hybrid_top_k), -0.5) for j in range(len(r_frs))]
                        _, _, Hnr, anr = obs.infer_song_f3_nmf_v2(noref_frs, cal48, cfg=hc, parents=par, cap_max_poly=False)
                        th2 = float(anr.get("tau_h", 0.10))
                        xc_nr = [obs.extract_nmf_ls_proposals(Hnr[j], th2, int(cfg.hybrid_top_k), -0.5) for j in range(len(noref_frs))]
                    _, _, rfp, _ = _run_phase_a_arm_on_frames(obs, par, cfg, f3_cfg, [fr_ref], r_frs, cal48, None, None, s_ref_it=s_ref_s, extra_cands_list=xc_ref, rest_extra_cands_list=rxc_ref)
                    sil_fp[aid] = int(sum(rfp))
                    sc_nr, _, _, _ = _run_phase_a_arm_on_frames(obs, par, cfg, f3_cfg, noref_frs, [], cal48, None, None, s_ref_it=None, extra_cands_list=xc_nr)
                    wn_nr[aid] = int(sum(1 for r in range(len(noref_frs)) if np.any(sc_nr[r] > 0.0)))
                else:
                    sc_s, _, _, _ = _run_phase_a_arm_on_frames(obs, par, cfg, f3_cfg, noref_frs, [], cal48, None, None)
                    sil_fp[aid] = int(sum(1 for r in range(len(noref_frs)) if np.any(sc_s[r] > 0.0)))
            return sil_fp, wn_nr

        meta_w: Optional[Dict[str, Any]] = None
        if wid == 0:
            sil_fp, wn_nr = _eval_silent(cfgs_p1)
            meta_w = {
                "silent_fp_2": sil_fp,
                "white_noise_no_ref": wn_nr,
                "cal48_g04s2": dict(cal48["g04s2_null_diag"]),
                "cal441_g04s2": dict(cal441["g04s2_null_diag"]),
                "cal48_g03_nmf": {"lam": cal48["g03_nmf_lam_l1"], "tau": cal48["g03_nmf_tau_h"]},
                "cal441_g03_nmf": {"lam": cal441["g03_nmf_lam_l1"], "tau": cal441["g03_nmf_tau_h"]},
                "pins": list(obs.PIN_IDS),
            }

        local_cache: Dict[str, Dict[str, Any]] = {}
        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"])
            sr = int(it["sr"])
            bk, ck = (bank48, cal48) if sr == 48000 else (bank441, cal441)
            wav = _load_wav(it["audio_abs"], float(it["scale"]), sr_exp=sr)
            frames = _extract_frames_a(wav, sr, it["clusters"], bk, is_g01_sync=bool(it.get("is_g01_sync", False)))
            rest_frames = _extract_rest_frames(wav, sr, it.get("rest_windows", []), bk)

            s_ref_it: Optional[float] = None
            rest_r_t: List[float] = []
            if rest_frames:
                if frames:
                    fms = np.array([float(np.mean(fr["v6"][:, :N_B])) for fr in frames], dtype=np.float64)
                    s_ref_it = max(float(np.percentile(fms, 90.0)), 1e-300)
                else:
                    s_ref_it = 1e-300
                rest_r_t = [float(np.mean(rfr["v6"][:, :N_B])) / s_ref_it for rfr in rest_frames]

            s1_caches = [{} for _ in range(len(frames))]
            rest_s1_caches = [{} for _ in range(len(rest_frames))]
            keep_f64 = key in R0_F64_KEYS
            do_swap = key in SWAP_CHECK_KEYS
            sw_frames = _extract_frames_a(wav[:, ::-1], sr, it["clusters"], bk, is_g01_sync=False) if do_swap else []
            sw_s1_caches = [{} for _ in range(len(sw_frames))] if do_swap else None
            pct = it.get("prefix_chord_t")
            chord_idxs = [ci for ci, tc in enumerate(it["clusters"]) if float(tc) >= float(pct)] if pct is not None else []
            s_ref_gate = s_ref_it if run_tag == "s2b" else None

            scores_by: Dict[str, np.ndarray] = {}
            pre_by: Dict[str, List[List[int]]] = {}
            rfp_by: Dict[str, List[int]] = {}
            diag_by: Dict[str, Any] = {}
            swap_diff_by: Dict[str, float] = {}
            pref_by: Dict[str, Any] = {}
            ls_props: Optional[List[List[int]]] = None
            ls_rest_props: Optional[List[List[int]]] = None
            ls_sw_props: Optional[List[List[int]]] = None

            for aid, cfg in cfgs_p1:
                want_h = (aid == "s2b_ls_oct")
                sc_mat, pre_l, rfp, dg = _run_phase_a_arm_on_frames(
                    obs, par, cfg, f3_cfg, frames, rest_frames, ck, s1_caches, rest_s1_caches,
                    s_ref_it=s_ref_gate, want_nmf_H=want_h,
                )
                if want_h:
                    Hf = dg.pop("_H_full", None)
                    Hr = dg.pop("_H_rest", None)
                    th = float(dg.pop("_tau_h", 0.10))
                    if Hf is not None:
                        ls_props = [obs.extract_nmf_ls_proposals(Hf[ci], th, 12, -0.5) for ci in range(len(frames))]
                    if Hr is not None:
                        ls_rest_props = [obs.extract_nmf_ls_proposals(Hr[ri], th, 12, -0.5) for ri in range(len(rest_frames))]
                    else:
                        ls_rest_props = [[] for _ in range(len(rest_frames))]
                scores_by[aid] = sc_mat.astype(np.float64 if (keep_f64 or do_swap) else np.float32)
                if (pre_l and it["eid"].startswith(("M6_07", "M6_08", "M7_08"))) or (pre_l and it["suite"] == "G01_SC"):
                    pre_by[aid] = pre_l
                rfp_by[aid] = rfp
                diag_by[aid] = dg
                if do_swap:
                    sc_sw, _, _, dg_sw = _run_phase_a_arm_on_frames(
                        obs, par, cfg, f3_cfg, sw_frames, [], ck, sw_s1_caches, None, want_nmf_H=want_h,
                    )
                    if want_h:
                        Hsw = dg_sw.pop("_H_full", None)
                        dg_sw.pop("_H_rest", None)
                        th_sw = float(dg_sw.pop("_tau_h", 0.10))
                        if Hsw is not None:
                            ls_sw_props = [obs.extract_nmf_ls_proposals(Hsw[ci], th_sw, 12, -0.5) for ci in range(len(sw_frames))]
                    swap_diff_by[aid] = float(np.max(np.abs(sc_mat - sc_sw)))
                if chord_idxs and cfg.family in ("nmf_v2", "nmf_legacy"):
                    sub_frs = [frames[ci] for ci in chord_idxs]
                    sc_np, _, _, _ = _run_phase_a_arm_on_frames(obs, par, cfg, f3_cfg, sub_frs, [], ck, None, None)
                    pref_by[aid] = {
                        "chord_idxs": chord_idxs,
                        "no_prefix": [[21 + i for i in range(88) if sc_np[j, i] > 0.0] for j in range(len(chord_idxs))],
                        "with_prefix": [[21 + i for i in range(88) if sc_mat[ci, i] > 0.0] for ci in chord_idxs],
                    }
            del wav
            local_cache[key] = {
                "it": it, "sr": sr, "frames": frames, "rest_frames": rest_frames,
                "s_ref_gate": s_ref_gate, "s1_caches": s1_caches, "rest_s1_caches": rest_s1_caches,
                "sw_frames": sw_frames, "sw_s1_caches": sw_s1_caches,
                "keep_f64": keep_f64, "do_swap": do_swap,
                "ls_props": ls_props, "ls_rest_props": ls_rest_props, "ls_sw_props": ls_sw_props,
            }
            out_q.put(("ITEM_P1", key, {
                "scores": scores_by, "pre_prune": pre_by, "rest_fp_vec": rfp_by,
                "rest_r_t": rest_r_t, "diag": diag_by, "swap_diff": swap_diff_by, "prefix": pref_by,
            }))
            if it["suite"] in ("G04_TB", "G03_TB", "G02_TB", "G01_TB"):
                print(f"  [A1-W{wid:02d}] {key} T={len(frames)} arms={len(cfgs_p1)}", flush=True)

        out_q.put(("DONE_P1", wid, init_s, meta_w, round(time.perf_counter() - t_work, 2)))

        # Wait for Pass 2 command on same alive worker (audit hook still active!)
        cmd = cmd_q.get()
        if cmd is None:
            return
        tag_c, p2_specs = cmd
        assert tag_c == "PASS2"
        t_w2 = time.perf_counter()
        cfgs_p2 = [(aid, obs.G04S2Config(**kw)) for aid, kw in p2_specs]
        meta2: Optional[Dict[str, Any]] = None
        if wid == 0:
            s2, w2 = _eval_silent(cfgs_p2)
            meta2 = {"silent_fp_2": s2, "white_noise_no_ref": w2}
        for key in sorted(local_cache.keys()):
            st = local_cache[key]
            ck = cal48 if int(st["sr"]) == 48000 else cal441
            frames = st["frames"]; rest_frames = st["rest_frames"]
            ls_p = st["ls_props"]; ls_rp = st["ls_rest_props"]; ls_sp = st["ls_sw_props"]
            if any(c.family == "hybrid" for _, c in cfgs_p2) and ls_p is None:
                hc = obs.make_hybrid_nmf_cfg()
                _, _, _, dgh = _run_phase_a_arm_on_frames(obs, par, hc, f3_cfg, frames, rest_frames, ck, None, None, s_ref_it=st["s_ref_gate"], want_nmf_H=True)
                Hf = dgh.pop("_H_full"); Hr = dgh.pop("_H_rest"); th = float(dgh.pop("_tau_h", 0.10))
                ls_p = [obs.extract_nmf_ls_proposals(Hf[ci], th, 12, -0.5) for ci in range(len(frames))]
                ls_rp = [obs.extract_nmf_ls_proposals(Hr[ri], th, 12, -0.5) for ri in range(len(rest_frames))] if Hr is not None else [[] for _ in range(len(rest_frames))]
                if st["do_swap"]:
                    _, _, _, dgs = _run_phase_a_arm_on_frames(obs, par, hc, f3_cfg, st["sw_frames"], [], ck, None, None, want_nmf_H=True)
                    Hsw = dgs.pop("_H_full"); ths = float(dgs.pop("_tau_h", 0.10))
                    ls_sp = [obs.extract_nmf_ls_proposals(Hsw[ci], ths, 12, -0.5) for ci in range(len(st["sw_frames"]))]
            scores_by = {}; pre_by = {}; rfp_by = {}; diag_by = {}; swap_diff_by = {}; pref_by = {}
            for aid, cfg in cfgs_p2:
                xc = ls_p if cfg.family == "hybrid" else None
                rxc = ls_rp if cfg.family == "hybrid" else None
                sc_mat, pre_l, rfp, dg = _run_phase_a_arm_on_frames(
                    obs, par, cfg, f3_cfg, frames, rest_frames, ck,
                    st["s1_caches"], st["rest_s1_caches"],
                    s_ref_it=st["s_ref_gate"], extra_cands_list=xc, rest_extra_cands_list=rxc,
                )
                scores_by[aid] = sc_mat.astype(np.float64 if (st["keep_f64"] or st["do_swap"]) else np.float32)
                if pre_l:
                    pre_by[aid] = pre_l
                rfp_by[aid] = rfp
                diag_by[aid] = dg
                if st["do_swap"]:
                    sxc = ls_sp if cfg.family == "hybrid" else None
                    sc_sw, _, _, _ = _run_phase_a_arm_on_frames(
                        obs, par, cfg, f3_cfg, st["sw_frames"], [], ck, st["sw_s1_caches"], None, extra_cands_list=sxc,
                    )
                    swap_diff_by[aid] = float(np.max(np.abs(sc_mat - sc_sw)))
            out_q.put(("ITEM_P2", key, {
                "scores": scores_by, "pre_prune": pre_by, "rest_fp_vec": rfp_by,
                "diag": diag_by, "swap_diff": swap_diff_by, "prefix": pref_by,
            }))
        out_q.put(("DONE_P2", wid, 0.0, meta2, round(time.perf_counter() - t_w2, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _auroc_prauc(yt: np.ndarray, ys: np.ndarray) -> Tuple[float, float]:
    yt = yt.astype(np.int32).ravel()
    ys = ys.astype(np.float64).ravel()
    np_ = int(np.sum(yt == 1))
    nn_ = int(np.sum(yt == 0))
    if np_ == 0 or nn_ == 0:
        return 0.0, 0.0
    order = np.argsort(-ys, kind="mergesort")
    yt_s, ys_s = yt[order], ys[order]
    dist = np.where(np.diff(ys_s) != 0)[0]
    ti = np.r_[dist, len(yt_s) - 1]
    tps = np.cumsum(yt_s)[ti].astype(np.float64)
    fps = (1 + ti - tps).astype(np.float64)
    fpr = np.r_[0.0, fps] / nn_
    tpr = np.r_[0.0, tps] / np_
    au = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / np_
    pr = float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))
    return round(au, 4), round(pr, 4)


def _score_matrix_a(sc_mat: np.ndarray, clusters: Sequence[float], gt: Sequence[Dict[str, Any]], is_sync: bool = False, include_p12: bool = False) -> Dict[str, Any]:
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys: List[np.ndarray] = []
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci].astype(np.float64)
        pred = {21 + i for i in range(88) if sc[i] > 0.0}
        if is_sync:
            raw = {int(n["pitch_midi"]) for n in gt}
            snd, dbl, faith = set(raw), set(raw), set(raw)
        else:
            raw, snd, dbl, faith = set(), set(), set(), set()
            for n in gt:
                if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
                    kp = int(n["pitch_midi"])
                    ks = int(n.get("sounding_pitch_midi", kp))
                    scc = str(n.get("sounding_class", "faithful_0"))
                    raw.add(kp); snd.add(ks); dbl.add(ks)
                    if scc == "octave_doubled_0_m12" and kp - 12 >= 21:
                        dbl.add(kp - 12)
                    elif include_p12 and scc == "octave_doubled_0_p12" and kp + 12 <= 108:
                        dbl.add(kp + 12)
                    elif scc == "octave_doubled_0_m24" and kp - 24 >= 21:
                        dbl.add(kp - 24)
                    if scc == "faithful_0":
                        faith.add(kp)
        for m, gs in (("raw", raw), ("snd", snd), ("snd_dbl", dbl)):
            tp = len(pred & gs); fp = len(pred - gs); fn = len(gs - pred)
            counts[m][0] += tp; counts[m][1] += fp; counts[m][2] += fn
            if pred == gs:
                counts[m][3] += 1
            yt[m].append(np.array([1 if k in gs else 0 for k in MIDI_KEYS], dtype=np.int32))
        ys.append(sc)
        pp, gp = {p % 12 for p in pred}, {p % 12 for p in raw}
        counts["oct"][0] += len(pp & gp); counts["oct"][1] += len(pp - gp); counts["oct"][2] += len(gp - pp)
        if pp == gp:
            counts["oct"][3] += 1
        f_tp += len(pred & faith); f_fn += len(faith - pred)
    out: Dict[str, Any] = {"n_clusters": len(clusters)}
    ysc = np.concatenate(ys) if ys else np.zeros(0)
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        d: Dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if m != "oct" and ys:
            au, pr = _auroc_prauc(np.concatenate(yt[m]), ysc)
            d["auroc"] = au; d["pr_auc"] = pr
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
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
    return out


def _oct_and_other_frames(sc_mat: np.ndarray, gt: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    gt_p = {int(n["pitch_midi"]) for n in gt}
    gt_pc = {p % 12 for p in gt_p}
    oct_fr = 0
    oth_fr = 0
    oth_tot = 0
    for r in range(len(sc_mat)):
        pred = [21 + i for i in range(88) if sc_mat[r, i] > 0.0]
        if any((k not in gt_p) and ((k % 12) in gt_pc) for k in pred):
            oct_fr += 1
        oths = [k for k in pred if (k not in gt_p) and ((k % 12) not in gt_pc)]
        if oths:
            oth_fr += 1
            oth_tot += len(oths)
    return oct_fr, oth_fr, oth_tot


def _run_inharmonicity_probe(items: Sequence[Dict[str, Any]], meta_store: Dict[str, Any]) -> Dict[str, Any]:
    """Optional read-only native-sr parabolic inharmonicity AUROC probe (`§3` item 3, diagnostic only)."""
    def _measure_note(mono: np.ndarray, sr: int, onset_s: float, offset_s: float, k: int) -> Optional[Tuple[float, float]]:
        t0 = onset_s + 0.03
        t1 = min(offset_s - 0.01, onset_s + 0.35, len(mono) / float(sr))
        if t1 - t0 < 0.08:
            return None
        seg = mono[int(t0 * sr):int(t1 * sr)]
        if seg.size < 512:
            return None
        n_fft = 32768
        w = np.hanning(seg.size)
        spec = np.fft.rfft(seg * w, n=n_fft)
        mag_db = 20.0 * np.log10(np.abs(spec) + 1e-30)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
        df = float(sr) / float(n_fft)
        f0 = 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))
        hs: List[int] = []
        f_hats: List[float] = []
        for h in range(1, 7):
            fh = h * f0
            if fh >= 0.42 * sr:
                break
            lo_f = fh * (2.0 ** (-35.0 / 1200.0))
            hi_f = fh * (2.0 ** (35.0 / 1200.0))
            i0 = max(1, int(math.floor(lo_f / df)))
            i1 = min(len(mag_db) - 2, int(math.ceil(hi_f / df)))
            if i1 <= i0:
                continue
            pk = i0 + int(np.argmax(mag_db[i0:i1 + 1]))
            b0 = max(0, pk - 40); b1 = min(len(mag_db), pk + 41)
            if mag_db[pk] < float(np.median(mag_db[b0:b1])) + 8.0:
                continue
            y_l, y_c, y_r = float(mag_db[pk - 1]), float(mag_db[pk]), float(mag_db[pk + 1])
            den = y_l - 2.0 * y_c + y_r
            delta = 0.5 * (y_l - y_r) / den if abs(den) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
            hs.append(h)
            f_hats.append((pk + delta) * df)
        if len(hs) < 4:
            return None
        h_arr = np.array(hs, dtype=np.float64)
        fh_arr = np.array(f_hats, dtype=np.float64)
        x = h_arr * h_arr
        y = (fh_arr / h_arr) ** 2
        A = np.stack([np.ones_like(x), x], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        c0 = max(float(coef[0]), 1e-12)
        b_hat = float(coef[1]) / c0
        pred_f = h_arr * np.sqrt(np.maximum(c0 * (1.0 + b_hat * x), 1e-12))
        rmse_ct = float(np.sqrt(np.mean((1200.0 * np.log2(np.maximum(fh_arr, 1e-12) / pred_f)) ** 2)))
        return b_hat, rmse_ct

    def _summarize(pos_vals: List[Tuple[float, float]], neg_vals: List[Tuple[float, float]]) -> Dict[str, Any]:
        if not pos_vals or not neg_vals:
            return {"n_pos": len(pos_vals), "n_neg": len(neg_vals), "auroc_b": None, "auroc_abs_b": None, "auroc_rmse_ct": None}
        yt = np.array([1] * len(pos_vals) + [0] * len(neg_vals), dtype=np.int32)
        all_v = pos_vals + neg_vals
        au_b, _ = _auroc_prauc(yt, np.array([v[0] for v in all_v]))
        au_ab, _ = _auroc_prauc(yt, np.array([abs(v[0]) for v in all_v]))
        au_rm, _ = _auroc_prauc(yt, np.array([v[1] for v in all_v]))
        return {
            "n_pos": len(pos_vals), "n_neg": len(neg_vals),
            "pos_b_med": round(float(np.median([v[0] for v in pos_vals])), 6),
            "neg_b_med": round(float(np.median([v[0] for v in neg_vals])), 6),
            "pos_rmse_med": round(float(np.median([v[1] for v in pos_vals])), 3),
            "neg_rmse_med": round(float(np.median([v[1] for v in neg_vals])), 3),
            "auroc_b": au_b, "auroc_abs_b": au_ab, "auroc_rmse_ct": au_rm,
        }

    syn_pos: List[Tuple[float, float]] = []
    syn_neg: List[Tuple[float, float]] = []
    real_pos: List[Tuple[float, float]] = []
    real_neg: List[Tuple[float, float]] = []
    for it in items:
        suite = it["suite"]
        eid = it["eid"]
        if suite == "G04_TA" and eid.startswith(("M7_07", "M6_01", "M6_07", "M6_08", "M7_08")):
            wav = _load_wav(it["audio_abs"], float(it["scale"]), sr_exp=int(it["sr"]))
            mono = 0.5 * (wav[:, 0] + wav[:, 1])
            is_pos = eid.startswith(("M7_07", "M6_01"))
            gt = meta_store[it["key"]]["gt"]
            for n in gt:
                m = _measure_note(mono, int(it["sr"]), float(n["onset_s"]), float(n["offset_s"]), int(n["pitch_midi"]))
                if m is not None:
                    (syn_pos if is_pos else syn_neg).append(m)
        elif suite in ("G04_TB", "G03_TB") and (len(real_pos) < 200 or len(real_neg) < 200):
            gt = meta_store[it["key"]]["gt"]
            cands = [n for n in gt if str(n.get("sounding_class", "")) in ("octave_doubled_0_m12", "faithful_0") and (float(n["offset_s"]) - float(n["onset_s"])) >= 0.15]
            if not cands:
                continue
            wav = _load_wav(it["audio_abs"], float(it["scale"]), sr_exp=int(it["sr"]))
            mono = 0.5 * (wav[:, 0] + wav[:, 1])
            for n in cands:
                scc = str(n["sounding_class"])
                if scc == "octave_doubled_0_m12" and len(real_pos) >= 200:
                    continue
                if scc == "faithful_0" and len(real_neg) >= 200:
                    continue
                on, off, kp = float(n["onset_s"]), float(n["offset_s"]), int(n["pitch_midi"])
                if any(o is not n and (int(o["pitch_midi"]) % 12 == kp % 12) and float(o["onset_s"]) < min(off, on + 0.25) and float(o["offset_s"]) > on + 0.03 for o in gt):
                    continue
                m = _measure_note(mono, int(it["sr"]), on, off, kp)
                if m is not None:
                    (real_pos if scc == "octave_doubled_0_m12" else real_neg).append(m)
    return {
        "synthetic_g04_ta": _summarize(syn_pos, syn_neg),
        "real_patch_g03_g04_tb": _summarize(real_pos, real_neg),
    }


def _build_phase_a_catalog(br: Path, root: Path, helpers: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}

    g4b_dir = br / "benchmarks/G04/tier_b_dev"
    m4b = json.loads((g4b_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m4b.get("split") == "dev"
    for hdr in m4b["arrangements"]:
        am = json.loads((g4b_dir / "arrangements" / hdr["slug"] / "arrangement_meta.json").read_text(encoding="utf-8"))
        aid = str(am["arrangement_id"]); key = f"G04_TB::{aid}"; gt = list(am["notes"]); cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "G04_TB", "eid": aid, "sr": int(am["native_sr"]), "scale": FS_WAV,
                      "audio_abs": str((g4b_dir / am["audio_relpath"]).resolve()), "clusters": cl, "weight": len(cl)})
        meta[key] = {"am": am, "gt": gt, "clusters": cl}

    g4a_dir = br / "benchmarks/G04/tier_a_dev"
    m4a = json.loads((g4a_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m4a.get("split") == "dev"
    for rec in m4a["records"]:
        eid = str(rec["excerpt_id"]); key = f"G04_TA::{eid}"; gt = list(rec["notes"]); cl = _clusters_from_notes(gt, 0.008)
        rws = [[float(a), float(b)] for a, b in rec.get("rest_windows_s", [])]
        pct = 3.25 if eid.startswith("M6_05") else (3.10 if eid.startswith("M6_06") else None)
        items.append({"key": key, "suite": "G04_TA", "eid": eid, "sr": int(rec.get("sample_rate", 48000)), "scale": 1.0,
                      "audio_abs": str((g4a_dir / rec["audio_relpath"]).resolve()), "clusters": cl,
                      "rest_windows": rws, "prefix_chord_t": pct, "weight": max(2, len(cl) + 2 * len(rws))})
        meta[key] = {"rec": rec, "gt": gt, "clusters": cl}

    g3b_dir = br / "benchmarks/G03/tier_b_dev"
    m3b = json.loads((g3b_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m3b.get("split") == "dev"
    for hdr in m3b["arrangements"]:
        am = json.loads((g3b_dir / "arrangements" / hdr["slug"] / "arrangement_meta.json").read_text(encoding="utf-8"))
        aid = str(am["arrangement_id"]); key = f"G03_TB::{aid}"; gt = list(am["notes"]); cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "G03_TB", "eid": aid, "sr": int(am["native_sr"]), "scale": FS_WAV,
                      "audio_abs": str((g3b_dir / am["audio_relpath"]).resolve()), "clusters": cl, "weight": len(cl)})
        meta[key] = {"am": am, "gt": gt, "clusters": cl}

    g3a_dir = br / "benchmarks/G03/tier_a_dev"
    m3a = json.loads((g3a_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m3a.get("split") == "dev"
    for rec in m3a["records"]:
        eid = str(rec["excerpt_id"]); key = f"G03_TA::{eid}"; gt = list(rec["notes"]); cl = _clusters_from_notes(gt, 0.008)
        rws = [[float(a), float(b)] for a, b in rec.get("rest_windows_s", [])]
        pct = 3.25 if eid.startswith("M6_05") else (3.10 if eid.startswith("M6_06") else None)
        items.append({"key": key, "suite": "G03_TA", "eid": eid, "sr": int(rec["sample_rate"]), "scale": 1.0,
                      "audio_abs": str((g3a_dir / rec["audio_relpath"]).resolve()), "clusters": cl,
                      "rest_windows": rws, "prefix_chord_t": pct, "weight": max(2, len(cl) + 2 * len(rws))})
        meta[key] = {"rec": rec, "gt": gt, "clusters": cl}

    g2_aud = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    g2_cls: Dict[Tuple[str, int], str] = {(str(t["slug"]), int(t["track_id"])): str(t["classification"]) for t in g2_aud["tracks"]}
    g2b_dir = br / "benchmarks/G02/tier_b_dev"
    m2b = json.loads((g2b_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m2b.get("split") == "dev"
    for hdr in m2b["arrangements"]:
        slug = str(hdr["slug"]); am = json.loads((g2b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        key = f"G02_TB::{slug}"; gt = []
        for n in am["notes"]:
            kp = int(n["pitch_midi"]); cls = g2_cls.get((slug, int(n.get("track_id", 0))), "faithful_0")
            ks = kp - 12 if cls == "transposed_m12" else (kp + 12 if cls == "transposed_p12" else kp)
            gt.append({**n, "sounding_pitch_midi": max(21, min(108, ks)), "sounding_class": cls})
        cl = _clusters_from_notes(gt, 0.015)
        items.append({"key": key, "suite": "G02_TB", "eid": slug, "sr": int(am["native_sr"]), "scale": FS_WAV,
                      "audio_abs": str((g2b_dir / am["audio_relpath"]).resolve()), "clusters": cl, "weight": len(cl)})
        meta[key] = {"am": am, "gt": gt, "clusters": cl}

    g1_dir = br / "benchmarks/G01/dev"
    m1 = json.loads((g1_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m1.get("split") == "dev"
    for rec in m1["records"]:
        if (rec["num_frames"] == 84000 and rec["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
                and len({round(float(n["onset_s"]), 3) for n in rec["notes"]}) == 1 and bool(rec["is_control"])):
            eid = str(rec["excerpt_id"]); key = f"G01_SC::{eid}"; gt = list(rec["notes"])
            items.append({"key": key, "suite": "G01_SC", "eid": eid, "sr": int(rec["sample_rate"]), "scale": 1.0,
                          "audio_abs": str((g1_dir / rec["audio_path"]).resolve()), "clusters": [0.0], "is_g01_sync": True, "weight": 1})
            meta[key] = {"rec": rec, "gt": gt, "clusters": [0.0]}

    g1b_dir = root / "agent-sound-search/gt_benchmark/arrangements"
    for slug in G01_TIER_B_SLUGS:
        gd = g1b_dir / slug
        pg = json.loads((gd / "production_graph.json").read_text(encoding="utf-8"))
        gt = []
        for tn, ti in pg["tracks"].items():
            gt.extend(helpers.parse_midi_notes(gd / ti["midi"], tn))
        gt.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        cl = _clusters_from_notes(gt, 0.015); key = f"G01_TB::{slug}"
        items.append({"key": key, "suite": "G01_TB", "eid": slug, "sr": 44100, "scale": FS_WAV,
                      "audio_abs": str((gd / "mix.wav").resolve()), "clusters": cl, "weight": len(cl)})
        meta[key] = {"slug": slug, "gt": gt, "clusters": cl}

    assert len(items) == 148, f"Expected 148 Phase A items, got {len(items)}"
    return items, meta


def _score_phase_a_arm(aid: str, raw: Dict[str, Any], items: Sequence[Dict[str, Any]], meta: Dict[str, Any], silent_fp_2: Optional[int]) -> Dict[str, Any]:
    g4b: Dict[str, Any] = {}
    g4a: Dict[str, Any] = {}
    g3b: Dict[str, Any] = {}
    g3a: Dict[str, Any] = {}
    g2b_list: List[Dict[str, Any]] = []
    g1b_list: List[Dict[str, Any]] = []
    g1_sc_fp = 0
    g1_sc_bad: List[str] = []
    g1_sc_pre_fp = 0
    rest_stats = {"g04": {"sil_n": 0, "sil_fp": 0, "wet_n": 0, "wet_fp": 0, "min_r_t": None},
                  "g03": {"sil_n": 0, "sil_fp": 0, "wet_n": 0, "wet_fp": 0, "min_r_t": None}}
    n_pruned_tot = 0
    pref_ctrl: Dict[str, Any] = {}
    swap_diffs: Dict[str, float] = {}
    n_reg0_tot = n_reg1_tot = 0
    a_bg_means: List[float] = []
    alpha_rows: List[List[float]] = []
    a01_vals: List[float] = []
    gb_spans: List[float] = []
    gb_spans_g04: List[float] = []
    se_agg = {"band_eval": 0, "band_pass": 0, "chimera_eval": 0}
    has_se_agg = False
    g_b_lo = float("inf"); g_b_hi = 0.0

    for it in sorted(items, key=lambda d: d["key"]):
        key = it["key"]; suite = it["suite"]; eid = it["eid"]
        rec = raw[key]
        scm = rec["scores"][aid]
        dg = rec["diag"].get(aid, {})
        n_pruned_tot += int(dg.get("n_pruned", 0))
        n_reg0_tot += int(dg.get("n_reg0", 0))
        n_reg1_tot += int(dg.get("n_reg1", 0))
        if "mean_a_bg" in dg:
            a_bg_means.append(float(dg["mean_a_bg"]))
        if "alpha_m_mean" in dg:
            alpha_rows.append([float(x) for x in dg["alpha_m_mean"]])
        if "a01_share" in dg:
            a01_vals.append(float(dg["a01_share"]))
        if "g_b_db_span" in dg:
            gs = float(dg["g_b_db_span"])
            gb_spans.append(gs)
            if suite in ("G04_TB", "G04_TA"):
                gb_spans_g04.append(gs)
        if "se_ild_stats" in dg:
            has_se_agg = True
            for sk in se_agg:
                se_agg[sk] += int(dg["se_ild_stats"].get(sk, 0))
        if "g_b_minmax" in dg:
            g_b_lo = min(g_b_lo, float(dg["g_b_minmax"][0]))
            g_b_hi = max(g_b_hi, float(dg["g_b_minmax"][1]))
        if aid in rec["swap_diff"]:
            swap_diffs[key] = float(rec["swap_diff"][aid])
        if aid in rec["prefix"]:
            pref_ctrl[key] = rec["prefix"][aid]

        if suite in ("G04_TA", "G03_TA") and rec["rest_r_t"]:
            rs = rest_stats["g04" if suite == "G04_TA" else "g03"]
            for rt, fp_b in zip(rec["rest_r_t"], rec["rest_fp_vec"][aid]):
                if rs["min_r_t"] is None or rt < rs["min_r_t"]:
                    rs["min_r_t"] = float(rt)
                if rt <= 1e-6:
                    rs["sil_n"] += 1; rs["sil_fp"] += int(fp_b)
                else:
                    rs["wet_n"] += 1; rs["wet_fp"] += int(fp_b)

        if suite == "G04_TB":
            am = meta[key]["am"]
            o = _score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"], include_p12=True)
            o.update({"arrangement_id": eid, "n_tracks": am["n_tracks"], "is_native_s0": am["is_native_s0"],
                      "is_tight_pan": bool(am.get("is_tight_pan", False)),
                      "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"])})
            g4b[eid] = o
        elif suite == "G04_TA":
            o = _score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"])
            o["tier"] = meta[key]["rec"]["tier"]
            if eid.startswith(("M6_07", "M6_08", "M7_08")):
                of, otf, ott = _oct_and_other_frames(scm, meta[key]["gt"])
                o.update({"oct_halluc_frames": of, "other_wrong_pitch_frames": otf, "other_wrong_pitch_total": ott})
                if aid in rec["pre_prune"]:
                    gt_p = {int(n["pitch_midi"]) for n in meta[key]["gt"]}
                    gt_pc = {p % 12 for p in gt_p}
                    o["pre_prune_oct_frames"] = int(sum(1 for pr in rec["pre_prune"][aid] if any((k not in gt_p) and ((k % 12) in gt_pc) for k in pr)))
            g4a[eid] = o
        elif suite == "G03_TB":
            am = meta[key]["am"]
            o = _score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"], include_p12=False)
            o.update({"arrangement_id": eid, "n_tracks": am["n_tracks"], "is_native_s0": am["is_native_s0"],
                      "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
                      "is_hi_snr_4": eid in FAITHFUL_HI_SNR_4})
            g3b[eid] = o
        elif suite == "G03_TA":
            o = _score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"])
            o["tier"] = meta[key]["rec"]["tier"]
            if eid.startswith(("M6_07", "M6_08")):
                of, otf, ott = _oct_and_other_frames(scm, meta[key]["gt"])
                o.update({"oct_halluc_frames": of, "other_wrong_pitch_frames": otf, "other_wrong_pitch_total": ott})
                if aid in rec["pre_prune"]:
                    gt_p = {int(n["pitch_midi"]) for n in meta[key]["gt"]}
                    gt_pc = {p % 12 for p in gt_p}
                    o["pre_prune_oct_frames"] = int(sum(1 for pr in rec["pre_prune"][aid] if any((k not in gt_p) and ((k % 12) in gt_pc) for k in pr)))
            g3a[eid] = o
        elif suite == "G02_TB":
            g2b_list.append(_score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"]))
        elif suite == "G01_SC":
            o = _score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"], is_sync=True)
            if o["raw"]["fp"] > 0:
                g1_sc_fp += 1; g1_sc_bad.append(eid)
            if aid in rec["pre_prune"]:
                gt_p = {int(n["pitch_midi"]) for n in meta[key]["gt"]}
                if any(k not in gt_p for k in rec["pre_prune"][aid][0]):
                    g1_sc_pre_fp += 1
        elif suite == "G01_TB":
            g1b_list.append(_score_matrix_a(scm, meta[key]["clusters"], meta[key]["gt"]))

    v4 = list(g4b.values())
    g4b_sl = {
        "all_8": _agg_ora_slice(v4),
        "2trk": _agg_ora_slice([v for v in v4 if v["n_tracks"] == 2]),
        "3trk": _agg_ora_slice([v for v in v4 if v["n_tracks"] == 3]),
        "4trk": _agg_ora_slice([v for v in v4 if v["n_tracks"] == 4]),
        "faithful_mixes": _agg_ora_slice([v for v in v4 if v["is_faithful_mix"]]),
        "native_s0": _agg_ora_slice([v for v in v4 if v["is_native_s0"]]),
        "varispeed_s_ne0": _agg_ora_slice([v for v in v4 if not v["is_native_s0"]]),
        "tight_pan": _agg_ora_slice([v for v in v4 if v["is_tight_pan"]]),
        "tight_pan_nat": _agg_ora_slice([v for v in v4 if v["is_tight_pan"] and v["is_native_s0"]]),
        "tight_pan_vs": _agg_ora_slice([v for v in v4 if v["is_tight_pan"] and not v["is_native_s0"]]),
    }
    v3 = list(g3b.values())
    g3b_sl = {
        "all_12": _agg_ora_slice(v3),
        "2trk": _agg_ora_slice([v for v in v3 if v["n_tracks"] == 2]),
        "3trk": _agg_ora_slice([v for v in v3 if v["n_tracks"] == 3]),
        "4trk": _agg_ora_slice([v for v in v3 if v["n_tracks"] == 4]),
        "faithful_mixes": _agg_ora_slice([v for v in v3 if v["is_faithful_mix"]]),
        "faithful_hi_snr_4": _agg_ora_slice([v for v in v3 if v["is_hi_snr_4"]]),
    }

    def _ta_tiers(d: Dict[str, Any], names: Sequence[str]) -> Tuple[float, Dict[str, float]]:
        bt = {t: round(float(np.mean([v["raw"]["f1"] for v in d.values() if v["tier"] == t])), 4) for t in names if any(v["tier"] == t for v in d.values())}
        return round(float(np.mean(list(bt.values()))), 4) if bt else 0.0, bt

    g4_ta8, g4_bt = _ta_tiers(g4a, ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0"))
    g3_ta7, g3_bt = _ta_tiers(g3a, ("M1", "M2", "M3", "M4", "M5", "M6", "R0"))

    def _r0(prefix: str) -> Dict[str, Any]:
        k1 = f"{prefix}::R0_01_scale_05x_3trk_plate"
        k2 = f"{prefix}::R0_02_scale_20x_3trk_plate"
        s1, s2 = raw[k1]["scores"][aid], raw[k2]["scores"][aid]
        return {"max_abs_diff": float(np.max(np.abs(s1 - s2))), "same_sign": bool(np.array_equal(s1 > 0.0, s2 > 0.0))}

    return {
        "g04_tb_slices": g4b_sl,
        "g04_tb_per_item": {k: {"snd_f1": v["snd"]["f1"], "raw_f1": v["raw"]["f1"], "snd_dbl_f1": v["snd_dbl"]["f1"]} for k, v in g4b.items()},
        "g04_ta_macro_8": g4_ta8, "g04_ta_by_tier": g4_bt,
        "g04_ta_ctrls": {k: g4a[k] for k in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async", "R0_05_trap_fifth_tube_imd", "M1_02_3trk_binaural_m12dB", "M1_04_3trk_center_m12dB") if k in g4a},
        "g03_tb_slices": g3b_sl,
        "g03_tb_per_item": {k: {"snd_f1": v["snd"]["f1"], "raw_f1": v["raw"]["f1"]} for k, v in g3b.items()},
        "g03_ta_macro_7": g3_ta7, "g03_ta_by_tier": g3_bt,
        "g03_ta_ctrls": {k: g3a[k] for k in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "R0_05_trap_fifth_tube_imd") if k in g3a},
        "g02_tb": _agg_ora_slice(g2b_list),
        "g01_tb": _agg_ora_slice(g1b_list),
        "g01_sync_ctrl": {"fp_cnt_18": g1_sc_fp, "pre_prune_fp_18": g1_sc_pre_fp, "bad_ids": g1_sc_bad},
        "rest_split": rest_stats,
        "silent_fp_2": silent_fp_2,
        "r0_g04": _r0("G04_TA"),
        "r0_g03": _r0("G03_TA"),
        "swap_lr_max_diff": max(swap_diffs.values()) if swap_diffs else None,
        "swap_lr_per_item": swap_diffs,
        "prefix_ctrl": pref_ctrl,
        "nmf_diag": {
            "n_pruned_tot": n_pruned_tot, "n_reg0_tot": n_reg0_tot, "n_reg1_tot": n_reg1_tot,
            "mean_a_bg": round(float(np.mean(a_bg_means)), 6) if a_bg_means else None,
            "g_b_minmax": [round(g_b_lo, 5), round(g_b_hi, 5)] if g_b_hi > 0 else None,
            "g_b_db_span_mean": round(float(np.mean(gb_spans)), 4) if gb_spans else None,
            "g_b_db_span_g04_mean": round(float(np.mean(gb_spans_g04)), 4) if gb_spans_g04 else None,
            "g_b_db_span_max": round(float(np.max(gb_spans)), 4) if gb_spans else None,
            "alpha_m_mean": [round(float(x), 4) for x in np.mean(np.array(alpha_rows), axis=0)] if alpha_rows else None,
            "alpha_m_min": [round(float(x), 4) for x in np.min(np.array(alpha_rows), axis=0)] if alpha_rows else None,
            "alpha_m_max": [round(float(x), 4) for x in np.max(np.array(alpha_rows), axis=0)] if alpha_rows else None,
            "a01_share_mean": round(float(np.mean(a01_vals)), 4) if a01_vals else None,
            "a01_share_minmax": [round(float(np.min(a01_vals)), 4), round(float(np.max(a01_vals)), 4)] if a01_vals else None,
        },
        "se_ild_diag": se_agg if has_se_agg else None,
    }


def _eval_phase_a_gates(aid: str, row: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, bool]:
    c4 = row["g04_ta_ctrls"]; c3 = row["g03_ta_ctrls"]
    rc4 = ref["g04_ta_ctrls"]
    rs4, rs3 = row["rest_split"]["g04"], row["rest_split"]["g03"]
    rr4, rr3 = ref["rest_split"]["g04"], ref["rest_split"]["g03"]
    is_nmf_v2 = aid in NMF_V2_SWAP_GATED
    return {
        "r0_g04_inv": (row["r0_g04"]["max_abs_diff"] < 1e-12) and bool(row["r0_g04"]["same_sign"]),
        "r0_g03_inv": (row["r0_g03"]["max_abs_diff"] < 1e-12) and bool(row["r0_g03"]["same_sign"]),
        "swap_lr_inv": (row["swap_lr_max_diff"] is not None and row["swap_lr_max_diff"] < 1e-12) if is_nmf_v2 else True,
        "silent_2_zero": (row["silent_fp_2"] == 0) if row["silent_fp_2"] is not None else True,
        "g04_m6_07_clean": Fraction(c4["M6_07_ctrl_bright_single_no_oct"]["oct_halluc_frames"], 1) == 0 and Fraction(c4["M6_07_ctrl_bright_single_no_oct"]["other_wrong_pitch_total"], 1) == 0,
        "g04_m6_08_clean": Fraction(c4["M6_08_ctrl_solo_then_chord_no_oct"]["oct_halluc_frames"], 1) == 0 and Fraction(c4["M6_08_ctrl_solo_then_chord_no_oct"]["other_wrong_pitch_total"], 1) == 0,
        "g03_m6_07_clean": Fraction(c3["M6_07_ctrl_bright_single_no_oct"]["oct_halluc_frames"], 1) == 0 and Fraction(c3["M6_07_ctrl_bright_single_no_oct"]["other_wrong_pitch_total"], 1) == 0,
        "g03_m6_08_clean": Fraction(c3["M6_08_ctrl_solo_then_chord_no_oct"]["oct_halluc_frames"], 1) == 0 and Fraction(c3["M6_08_ctrl_solo_then_chord_no_oct"]["other_wrong_pitch_total"], 1) == 0,
        "g04_m7_08_oct_0": Fraction(c4["M7_08_ctrl_single_pluck_no_oct_async"]["oct_halluc_frames"], 1) == 0,
        "g01_sync_le_1_18": Fraction(row["g01_sync_ctrl"]["fp_cnt_18"], 18) <= Fraction(1, 18),
        "r0_05_imd_ge_08": _ge_d(c4["R0_05_trap_fifth_tube_imd"]["raw"]["f1"], 0.800) and _ge_d(c3["R0_05_trap_fifth_tube_imd"]["raw"]["f1"], 0.800),
        "rest_true_silent_0": (rs4["sil_fp"] == 0) and (rs3["sil_fp"] == 0),
        "rest_wet_tail_parity": (rs4["wet_fp"] <= rr4["wet_fp"]) and (rs3["wet_fp"] <= rr3["wet_fp"]),
        "noncol_g3d_02": _ge_d(row["g03_tb_per_item"]["g3d_02"]["snd_f1"], 0.4900),
        "noncol_g3d_08": _ge_d(row["g03_tb_per_item"]["g3d_08"]["snd_f1"], 0.3200),
        "noncol_m1_02": _ge_d(c4["M1_02_3trk_binaural_m12dB"]["raw"]["f1"], rc4["M1_02_3trk_binaural_m12dB"]["raw"]["f1"] - 0.10),
        "noncol_m1_04": _ge_d(c4["M1_04_3trk_center_m12dB"]["raw"]["f1"], rc4["M1_04_3trk_center_m12dB"]["raw"]["f1"] - 0.10),
    }


def _rank_key_a(aid: str, row: Dict[str, Any], complexity: int) -> Tuple[float, float, float, float, float, int]:
    return (
        float(row["g04_tb_slices"]["all_8"]["snd_f1"]),
        float(row["g04_tb_slices"]["4trk"]["snd_f1"]),
        float(row["g03_tb_slices"]["all_12"]["snd_f1"]),
        float(row["g02_tb"]["snd_f1"]),
        float(row["g04_ta_macro_8"]),
        -int(complexity),
    )


def _strip_events(evs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"]), "track_id": str(e.get("track_id", "track_1"))}
        for e in evs
    ]


def _worker_fn_b(
    wid: int,
    obs_path: str,
    cal48: Dict[str, Any],
    cal441: Dict[str, Any],
    work_q: Any,
    use_proxy_cache: bool,
    out_q: Any,
) -> None:
    try:
        install_audit_guard(f"G04_S2B_W{wid}", allow_ret_receipts=False)
        assert __debug__, "Worker must NOT run with -O!"
        t_init = time.perf_counter()
        obs = load_mod("g04_s2_observer_wb", Path(obs_path))
        par = obs.load_parents(verify_sha=True)
        bank48 = par["s3a"].MultiResParsevalBankS3(48000)
        bank441 = par["s3a"].MultiResParsevalBankS3(44100)
        s1b, s3b, b1 = par["s1b"], par["s3b"], par["b1"]
        win_s3b = par["g03_s2"].make_winner_s3b_cfg(s3b, use_s3a_c1=False, max_poly=8)
        g4_map = {
            "s1b_0_parity": par["g04_s1"].G04S1Config(max_poly=8, f1_variant="D15"),
            "s1b_core_12": par["g04_s1"].G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15"),
        }
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()
        n_done = 0

        while True:
            job = work_q.get()
            if job is None:
                break
            it, arms_for_item = job
            key = str(it["key"]); sr = int(it["sr"])
            bank = bank48 if sr == 48000 else bank441
            cal = cal48 if sr == 48000 else cal441
            wav = _load_wav(it["audio_abs"], float(it.get("scale", 1.0)), sr_exp=sr)
            fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, int(b1.N_B), hop_s=0.010)
            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
            need_cluster = it["suite"] != "G04_SW"

            # T1.5: group by rep_name; strictly fresh proxy_cache per (1 song, 1 S2 rep, 1 worker)
            rep_groups: Dict[str, List[Tuple[str, Dict[str, Any], str]]] = {}
            for aid, s2_kw, ch_name in arms_for_item:
                rep_name = aid.rsplit("__", 1)[0]
                rep_groups.setdefault(rep_name, []).append((aid, s2_kw, ch_name))

            for rep_name, grp in rep_groups.items():
                s2_cfg = obs.G04S2Config(**grp[0][1])
                rep_proxy_cache: Optional[Dict[bytes, Any]] = {} if use_proxy_cache else None
                nmf_model = None
                if s2_cfg.family in ("nmf_v2", "hybrid"):
                    fit_cfg = s2_cfg if s2_cfg.family == "nmf_v2" else obs.make_hybrid_nmf_cfg(s2_cfg)
                    nmf_model = obs._fit_song_nmf_model_for_tracker(wav, bank, cal, fit_cfg, fe, par)
                for aid, _, ch_name in grp:
                    g4_cfg = g4_map[ch_name]
                    t0 = time.perf_counter()
                    ev, _, dg = obs.run_g04s2_track(
                        wav, bank, cal, s2_cfg=s2_cfg, s3b_cfg=win_s3b, g4_cfg=g4_cfg,
                        parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                        proxy_cache=rep_proxy_cache, nmf_model_in=nmf_model,
                    )
                    if need_cluster:
                        cl, inv = obs.cluster_events_s2b(wav, ev, bank, cal, par, fe=fe, variants=("D15",))
                        rec["events"][aid] = _strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"][aid] = _strip_events(ev)
                    rec["diag"][aid] = {"tracker": dg["tracker"], "proxy": dg["proxy"], "nmf_song": dg.get("nmf_song")}
                    rec["wall_s"][aid] = round(time.perf_counter() - t0, 2)
                del rep_proxy_cache, nmf_model

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
            del wav, fe, fe10
            n_done += 1
            out_q.put(("ITEM", key, rec))
            if it["is_long"]:
                print(f"  [B-W{wid:02d}] #{n_done} {key} arms={len(arms_for_item)} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, None, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _score_g02_tb_per_item(
    aid: str,
    raw_res: Dict[str, Any],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    cls_map: Dict[Tuple[str, int], str],
    g03_s2: Any,
    ev_g02_s3b: Any,
    ev_g02: Any,
    ev_s2: Any,
    b1_m: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for it in sorted(items, key=lambda d: d["key"]):
        if it["suite"] != "G02_TB":
            continue
        key = it["key"]; eid = it["eid"]; dur = float(it["dur_s"])
        if key not in raw_res or aid not in raw_res[key]["events"]:
            continue
        ev = raw_res[key]["events"][aid]
        gt = meta_store[key]["gt"]
        g100 = g03_s2.events_to_grid100(ev, dur)
        m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
        off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
        snd_50 = ev_g02_s3b._match_snd_event_f1(gt, ev, cls_map, eid, "snd", 0.050, False)
        fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
        det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
        rows.append({
            "slug": eid, "n_gt": len(gt), "n_pred": len(ev),
            "m50_raw": round(float(m50["f1"]), 4), "m50_snd": snd_50["f1"],
            "off50_raw": round(float(off50["f1"]), 4), "fr100_raw": round(float(fr.get("frame_f1", 0.0)), 4),
            "track_f1": det["track_f1"], "id_switches": det["id_switches"],
        })
    agg = {
        "n": len(rows),
        "m50_raw": round(float(np.mean([r["m50_raw"] for r in rows])), 4) if rows else 0.0,
        "m50_snd": round(float(np.mean([r["m50_snd"] for r in rows])), 4) if rows else 0.0,
        "track_f1": round(float(np.mean([r["track_f1"] for r in rows])), 4) if rows else 0.0,
        "id_switches": int(sum(r["id_switches"] for r in rows)),
    }
    return rows, agg


def _oct_halluc_dur_s(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]]) -> float:
    gt_p = {int(n["pitch_midi"]) for n in gt}
    oct_p = {p + 12 for p in gt_p} - gt_p
    return round(float(sum(max(0.0, float(e["offset_s"]) - float(e["onset_s"])) for e in ev if int(e["pitch_midi"]) in oct_p)), 6)


def _check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_check_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_check_nonfinite(v) for v in obj)
    return 0


def run_phase_a(args: argparse.Namespace, br: Path, root: Path, obs_p: Path, out_dir: Path, sha_pre: Dict[str, str], tracked: Dict[str, Path], helpers: Any, cal48: Dict[str, Any], cal441: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB!"
    items, meta = _build_phase_a_catalog(br, root, helpers)
    is_s2b = (args.run_tag == "s2b")
    base_arms = PHASE_A_ARMS_S2B_PASS1 if is_s2b else PHASE_A_ARMS_PASS1
    s2a_fam = S2A_FAMILY_S2B if is_s2b else S2A_FAMILY
    s2b_fam = S2B_FAMILY_S2B if is_s2b else S2B_FAMILY

    if args.arms == "all":
        pass1_specs = [(a, kw) for a, kw, _ in base_arms]
        comp_map = {a: c for a, _, c in base_arms}
    else:
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        pass1_specs = [(a, kw) for a, kw, _ in base_arms if a in want]
        comp_map = {a: c for a, _, c in base_arms if a in want}
        assert pass1_specs

    items_sorted = sorted(items, key=lambda d: (-int(d["weight"]), d["key"]))
    items_key_sorted = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sorted)))

    print(f"[Phase A Pass 1] tag={args.run_tag} items={len(items)} arms={[a for a,_ in pass1_specs]} workers={nw} dynamic_q=True C_free={c_free_pre}GB", flush=True)
    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    for it in items_sorted:
        work_q.put(it)
    for _ in range(nw):
        work_q.put(None)
    cmd_qs = [ctx.Queue() for _ in range(nw)]
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_fn_a_persistent, args=(wid, str(obs_p), cal48, cal441, pass1_specs, work_q, cmd_qs[wid], out_q, args.run_tag))
        for wid in range(nw)
    ]
    for p in procs:
        p.start()
    raw, inits, meta_w, wt1 = _collect_stream(procs, out_q, "ITEM_P1", "DONE_P1", args.worker_timeout_s, join_procs=False)
    w1_s = round(time.perf_counter() - t0, 2)
    print(f"[Phase A Pass 1] done in {w1_s}s (init max={max(inits):.1f}s, worker min/max={min(wt1.values()):.1f}/{max(wt1.values()):.1f}s)", flush=True)

    rows_out: Dict[str, Any] = {}
    sil_map = dict(meta_w.get("silent_fp_2", {}))
    wn_nr_map = dict(meta_w.get("white_noise_no_ref", {}))
    for aid, _ in pass1_specs:
        rows_out[aid] = _score_phase_a_arm(aid, raw, items_key_sorted, meta, sil_map.get(aid))

    ref = rows_out["s2_0_f3kron_ref"] if "s2_0_f3kron_ref" in rows_out else next(iter(rows_out.values()))
    gates: Dict[str, Dict[str, bool]] = {aid: _eval_phase_a_gates(aid, rows_out[aid], ref) for aid in rows_out}

    se_ild_base = "s2_0_f3kron_ref"
    s2a_p1_cands = ("s2a_1_skirt", "s2a_1_step2only", "s2a_1_skirt12", "s2a_1_fl15") if is_s2b else ("s2a_1_skirt", "s2a_2_free", "s2a_3_corrob")
    s2a_passers = [a for a in s2a_p1_cands if a in rows_out and all(gates[a].values())]
    if s2a_passers:
        se_ild_base = max(s2a_passers, key=lambda a: _rank_key_a(a, rows_out[a], comp_map[a]))

    kw_map = {a: dict(kw) for a, kw, _ in base_arms}
    want_set = {x.strip() for x in args.arms.split(",")} if args.arms != "all" else None
    p2_specs: List[Tuple[str, Dict[str, Any]]] = []
    if is_s2b:
        base_mode = kw_map[se_ild_base].get("s2a_mode", "none")
        if args.arms == "all" or (want_set and "s2c_2_pred_ild" in want_set):
            spec_c2 = ("s2c_2_pred_ild", {"family": "f3kron", "s2a_mode": base_mode, "use_se_ild": True, "se_ild_predictive": True, "se_ild_floor": 0.08})
            p2_specs.append(spec_c2)
            kw_map["s2c_2_pred_ild"] = dict(spec_c2[1])
            comp_map["s2c_2_pred_ild"] = comp_map[se_ild_base] + 1
        if args.arms == "all" or (want_set and "s2b_hybrid_prop" in want_set):
            spec_hy = ("s2b_hybrid_prop", {"family": "hybrid", "s2a_mode": base_mode, "hybrid_top_k": 12})
            p2_specs.append(spec_hy)
            kw_map["s2b_hybrid_prop"] = dict(spec_hy[1])
            comp_map["s2b_hybrid_prop"] = 7
    else:
        if args.arms == "all" or (want_set and "s2c_2_se_ild" in want_set):
            base_mode = kw_map[se_ild_base].get("s2a_mode", "none")
            spec_c2 = ("s2c_2_se_ild", {"family": "f3kron", "s2a_mode": base_mode, "use_se_ild": True})
            p2_specs.append(spec_c2)
            kw_map["s2c_2_se_ild"] = dict(spec_c2[1])
            comp_map["s2c_2_se_ild"] = comp_map[se_ild_base] + 1

    wt2: Dict[int, float] = {}
    if p2_specs:
        t_p2 = time.perf_counter()
        print(f"[Phase A Pass 2] persistent_workers={nw} base={se_ild_base} (s2a_mode={kw_map[se_ild_base].get('s2a_mode','none')}) arms={[a for a,_ in p2_specs]}", flush=True)
        for cq in cmd_qs:
            cq.put(("PASS2", p2_specs))
        raw2, _, meta2, wt2 = _collect_stream(procs, out_q, "ITEM_P2", "DONE_P2", args.worker_timeout_s, join_procs=True)
        for k in sorted(raw2.keys()):
            v = raw2[k]
            for fld in ("scores", "pre_prune", "rest_fp_vec", "diag", "swap_diff", "prefix"):
                raw[k][fld].update(v[fld])
        sil_map.update(meta2.get("silent_fp_2", {}))
        wn_nr_map.update(meta2.get("white_noise_no_ref", {}))
        for aid, _ in p2_specs:
            rows_out[aid] = _score_phase_a_arm(aid, raw, items_key_sorted, meta, sil_map.get(aid))
            gates[aid] = _eval_phase_a_gates(aid, rows_out[aid], ref)
        print(f"[Phase A Pass 2] done in {time.perf_counter()-t_p2:.2f}s (worker min/max={min(wt2.values()):.1f}/{max(wt2.values()):.1f}s)", flush=True)
    else:
        for cq in cmd_qs:
            cq.put(None)
        for p in procs:
            p.join(timeout=60)
            if p.exitcode != 0:
                raise RuntimeError(f"Worker pid={p.pid} exited {p.exitcode}")

    if args.skip_inharm_probe:
        inharm_probe: Dict[str, Any] = {"skipped": True, "reason": "parked_mono_probe_Entry066"}
        print("[Phase A] Skipped parked native-sr mono parabolic inharmonicity probe (--skip-inharm-probe).", flush=True)
    else:
        print("[Phase A] Running native-sr parabolic inharmonicity AUROC probe...", flush=True)
        inharm_probe = _run_inharmonicity_probe(items_key_sorted, meta)

    adv_s2a = [
        a for a in s2a_fam if a in rows_out and all(gates[a].values())
        and _ge_d(rows_out[a]["g04_tb_slices"]["all_8"]["snd_f1"], ref["g04_tb_slices"]["all_8"]["snd_f1"] - 0.002)
        and _ge_d(rows_out[a]["g03_tb_slices"]["all_12"]["snd_f1"], ref["g03_tb_slices"]["all_12"]["snd_f1"] - 0.002)
        and _ge_d(rows_out[a]["g02_tb"]["snd_f1"], ref["g02_tb"]["snd_f1"] - 0.002)
    ]
    adv_s2b = [
        a for a in s2b_fam if a in rows_out and all(gates[a].values())
        and _gt_d(rows_out[a]["g04_tb_slices"]["all_8"]["snd_f1"], 0.4655)
        and _gt_d(rows_out[a]["g04_tb_slices"]["4trk"]["snd_f1"], 0.3344)
        and _gt_d(rows_out[a]["g03_tb_slices"]["all_12"]["snd_f1"], 0.4686)
    ]
    best_s2a = max(adv_s2a, key=lambda a: _rank_key_a(a, rows_out[a], comp_map[a])) if adv_s2a else None
    best_s2b = max(adv_s2b, key=lambda a: _rank_key_a(a, rows_out[a], comp_map[a])) if adv_s2b else None
    best_tighter_s2a = None
    if is_s2b:
        t_cands = [a for a in ("s2a_1_step2only", "s2a_1_skirt12", "s2a_1_fl15") if a in rows_out and all(gates[a].values())]
        if t_cands:
            best_tighter_s2a = max(t_cands, key=lambda a: _rank_key_a(a, rows_out[a], comp_map[a]))
    milestone_plus_d = [a for a in s2b_fam if a in rows_out and all(gates[a].values()) and _gt_d(rows_out[a]["g03_tb_slices"]["all_12"]["snd_f1"], 0.4752)]

    parity: Dict[str, Any] = {}
    if "s2_0_f3kron_ref" in rows_out:
        r0 = rows_out["s2_0_f3kron_ref"]
        parity["s2_0_g04_diff"] = round(float(r0["g04_tb_slices"]["all_8"]["snd_f1"]) - 0.4655, 6)
        parity["s2_0_g03_diff"] = round(float(r0["g03_tb_slices"]["all_12"]["snd_f1"]) - 0.4686, 6)
        parity["s2_0_g02_diff"] = round(float(r0["g02_tb"]["snd_f1"]) - 0.5538, 6)
    if "s2b_0_nmf_legacy" in rows_out:
        parity["s2b_0_g03_diff"] = round(float(rows_out["s2b_0_nmf_legacy"]["g03_tb_slices"]["all_12"]["snd_f1"]) - 0.3449, 6)

    sha_post = {k: sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)

    cal_meta_out = {k: v for k, v in meta_w.items() if k not in ("silent_fp_2", "white_noise_no_ref")}
    cal_meta_out["silent_fp_2"] = dict(sorted(sil_map.items()))
    if wn_nr_map:
        cal_meta_out["white_noise_no_ref"] = dict(sorted(wn_nr_map.items()))

    payload: Dict[str, Any] = {
        "schema": "g04_s2_phase_a_v1",
        "run_tag": args.run_tag,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "wall_pass1_s": w1_s,
        "workers": nw,
        "worker_times_p1_s": {str(k): v for k, v in sorted(wt1.items())},
        "worker_times_p2_s": {str(k): v for k, v in sorted(wt2.items())},
        "n_items": len(items),
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": {k: sha_post[k] for k in sorted(sha_post)},
        "cal_meta": cal_meta_out,
        "se_ild_base": se_ild_base,
        "parity": parity,
        "advancement": {
            "g03_binding_bar": 0.4686,
            "g03_milestone_bar": 0.4752,
            "s2a_advancing": adv_s2a,
            "best_s2a": best_s2a,
            "best_tighter_s2a": best_tighter_s2a,
            "s2b_advancing": adv_s2b,
            "best_s2b": best_s2b,
            "s2b_milestone_plus_d": milestone_plus_d,
            "arm_configs": {k: kw_map[k] for k in sorted(kw_map)},
        },
        "inharmonicity_probe": inharm_probe,
        "gates": {k: gates[k] for k in sorted(gates)},
        "rows": {k: rows_out[k] for k in sorted(rows_out)},
    }
    nf = int(_check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"g04_{args.run_tag}_phase_a_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({out_p.stat().st_size} B, sha={sha256_file(out_p)}) | SHA {len(sha_post)}/{len(tracked)} | NF={nf} | C_free={c_free_post}GB | wall={payload['wall_s']}s")
    print(f"[PARITY] {json.dumps(parity)}")
    print(f"[ADV] best_s2a={best_s2a} best_tighter_s2a={best_tighter_s2a} (all={adv_s2a}) | best_s2b={best_s2b} (all={adv_s2b}) | +D_milestone={milestone_plus_d}")
    print(f"[SILENT] silent_fp_2={cal_meta_out['silent_fp_2']} | wn_no_ref={cal_meta_out.get('white_noise_no_ref')}")
    print("\n| Arm | `G4_8` | `4trk` | `2trk` | `tp` | `TA8` | `G3_12` | `G3_4t` | `G2` | `G1` | `G1sc` | `M6_7/8` | `M708` | `sil/wet` | `R0` | `SW` | Gates | Fail |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    arm_order = [a for a, _ in pass1_specs] + [a for a, _ in p2_specs]
    for aid in arm_order:
        r = rows_out[aid]; g4s = r["g04_tb_slices"]; g3s = r["g03_tb_slices"]
        c4 = r["g04_ta_ctrls"]; rs = r["rest_split"]
        sw = r["swap_lr_max_diff"]; r0m = max(r["r0_g04"]["max_abs_diff"], r["r0_g03"]["max_abs_diff"])
        fails = [gk for gk, gv in gates[aid].items() if not gv]
        nok = len(gates[aid]) - len(fails); ntot = len(gates[aid])
        m67 = c4["M6_07_ctrl_bright_single_no_oct"]["oct_halluc_frames"] + c4["M6_07_ctrl_bright_single_no_oct"]["other_wrong_pitch_total"]
        m68 = c4["M6_08_ctrl_solo_then_chord_no_oct"]["oct_halluc_frames"] + c4["M6_08_ctrl_solo_then_chord_no_oct"]["other_wrong_pitch_total"]
        m78 = c4["M7_08_ctrl_single_pluck_no_oct_async"]["oct_halluc_frames"]
        sil_w = f"{rs['g04']['sil_fp']+rs['g03']['sil_fp']}/{rs['g04']['wet_fp']+rs['g03']['wet_fp']}"
        print(f"| `{aid}` | `{g4s['all_8']['snd_f1']:.4f}` | `{g4s['4trk']['snd_f1']:.4f}` | `{g4s['2trk']['snd_f1']:.4f}` | `{g4s['tight_pan']['snd_f1']:.4f}` | `{r['g04_ta_macro_8']:.4f}` | `{g3s['all_12']['snd_f1']:.4f}` | `{g3s['4trk']['snd_f1']:.4f}` | `{r['g02_tb']['snd_f1']:.4f}` | `{r['g01_tb']['raw_f1']:.4f}` | `{r['g01_sync_ctrl']['fp_cnt_18']}/18` | `{m67}/{m68}` | `{m78}` | `{sil_w}` | `{r0m:.1e}` | `{(sw if sw is not None else -1):.1e}` | `{nok}/{ntot}` | `{','.join(fails) if fails else 'none'}` |")
    return payload


def run_phase_b(args: argparse.Namespace, br: Path, root: Path, obs_p: Path, out_dir: Path, sha_pre: Dict[str, str], tracked: Dict[str, Path], phase_a_res: Optional[Dict[str, Any]], cal48: Dict[str, Any], cal441: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB!"
    s2_dir = obs_p.parent
    is_s2b = (args.run_tag == "s2b")

    pa_path = args.phase_a_json or (out_dir / f"g04_{args.run_tag}_phase_a_results.json")
    if phase_a_res is None and pa_path.is_file():
        phase_a_res = json.loads(pa_path.read_text(encoding="utf-8"))

    if phase_a_res is not None:
        par_a = phase_a_res.get("parity", {})
        for pk, pv in par_a.items():
            assert abs(float(pv)) == 0.0, f"Hard stop before Phase B: Phase A parity mismatch {pk}={pv}"

    base_arms = PHASE_A_ARMS_S2B_PASS1 if is_s2b else PHASE_A_ARMS_PASS1
    kw_map: Dict[str, Dict[str, Any]] = {a: dict(kw) for a, kw, _ in base_arms}
    if phase_a_res is not None:
        kw_map.update(phase_a_res.get("advancement", {}).get("arm_configs", {}))

    if args.phase_b_arms:
        reps = [x.strip() for x in args.phase_b_arms.split(",") if x.strip()]
    else:
        assert phase_a_res is not None, "Need --phase-a-json or --phase-b-arms for Phase B!"
        adv = phase_a_res["advancement"]
        reps = ["s2_0_f3kron_ref"]
        if is_s2b:
            if "s2a_1_skirt" in kw_map:
                reps.append("s2a_1_skirt")
            bt = adv.get("best_tighter_s2a")
            if bt and bt not in reps:
                reps.append(str(bt))
            if adv.get("best_s2b") and str(adv["best_s2b"]) not in reps and len(reps) < 4:
                reps.append(str(adv["best_s2b"]))
        else:
            if adv.get("best_s2a"):
                reps.append(str(adv["best_s2a"]))
            if adv.get("best_s2b"):
                reps.append(str(adv["best_s2b"]))
    if is_s2b:
        assert len(reps) <= 4, f"G04-S2b Phase B cap <= 4 reps (<= 8 arms), got {reps}"

    arm_list: List[Tuple[str, Dict[str, Any], str]] = []
    for rep in reps:
        for ch in ("s1b_0_parity", "s1b_core_12"):
            tag_ch = "p0" if ch == "s1b_0_parity" else "c12"
            arm_list.append((f"{rep}__{tag_ch}", dict(kw_map[rep]), ch))

    # T1.1: Optional SHA-pinned s2_0 reuse from dev_run_s2a (strictly dev-only!)
    s2a_reuse_dir: Optional[Path] = None
    s2a_res: Optional[Dict[str, Any]] = None
    s2a_events: Optional[Dict[str, Any]] = None
    reuse_s2_0 = False
    if args.reuse_s2_0_from is not None and "s2_0_f3kron_ref" in reps:
        cand_d = args.reuse_s2_0_from
        if not cand_d.is_dir():
            cand_d = s2_dir / args.reuse_s2_0_from
        res_s2a_p = cand_d / "g04_s2a_phase_b_results.json"
        ev_s2a_p = cand_d / "g04_s2a_phase_b_events.json"
        got_r = sha256_file(res_s2a_p)
        got_e = sha256_file(ev_s2a_p)
        assert got_r == EXPECTED_SHAS_S2B_EXTRA["g04_s2a_phase_b_results"], f"T1.1 SHA mismatch results: {got_r}"
        assert got_e == EXPECTED_SHAS_S2B_EXTRA["g04_s2a_phase_b_events"], f"T1.1 SHA mismatch events: {got_e}"
        s2a_res = json.loads(res_s2a_p.read_text(encoding="utf-8"))
        s2a_events = json.loads(ev_s2a_p.read_text(encoding="utf-8"))
        s2a_reuse_dir = cand_d
        reuse_s2_0 = True
        print(f"[T1.1] Verified s2a SHAs ({got_r[:8]}/{got_e[:8]}); reusing s2_0_f3kron_ref with 11 live sentinels (22 runs).", flush=True)

    ev_g04 = load_mod("eval_g04_dev_s2m", br / "benchmarks/G04/eval_g04_dev.py")
    ev_g03 = load_mod("eval_g03_dev_s2m", br / "benchmarks/G03/eval_g03_dev.py")
    ev_g02_s3b = load_mod("eval_g02_s3b_s2m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py")
    ev_g02 = load_mod("eval_g02_dev_s2m", br / "benchmarks/G02/eval_g02_dev.py")
    ev_s2 = load_mod("eval_g02_s2_s2m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py")
    helpers = load_mod("g01_adapter_s2m", br / "benchmarks/G01/g01_s04_adapter.py")
    g03_s2 = load_mod("g03_s2_s2m", br / "studies/G03_F3_representation/g03_s2_observer.py")
    b1_m = load_mod("b1_s2m", br / "studies/G01_S3_unified_tracker/g01_s3_observer.py")
    s3b_m = load_mod("s3b_s2m", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py")

    audit = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}
    items, meta_store, _ = ev_g04._build_catalog(br, root, helpers, True, True)
    for it in items:
        it["clusters"] = None; it["want_minrun"] = False

    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    nw = max(1, min(int(args.workers), len(items_sched)))
    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    n_jobs = 0
    for it in items_sched:
        key = str(it["key"])
        arms_i = [
            a for a in arm_list
            if not (reuse_s2_0 and a[0].startswith("s2_0_f3kron_ref__") and key not in T11_SENTINEL_SET)
        ]
        if arms_i:
            work_q.put((it, arms_i))
            n_jobs += 1
    for _ in range(nw):
        work_q.put(None)

    print(f"[Phase B] tag={args.run_tag} items={len(items)} jobs={n_jobs} arms={[a for a,_,_ in arm_list]} workers={nw} reuse_s2_0={reuse_s2_0} proxy_cache={bool(args.proxy_cache)} C_free={c_free_pre}GB", flush=True)
    out_q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn_b, args=(wid, str(obs_p), cal48, cal441, work_q, bool(args.proxy_cache), out_q)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw_res, inits, _, wt_b = _collect_stream(procs, out_q, "ITEM", "DONE", args.worker_timeout_s, join_procs=True)
    w_s = round(time.perf_counter() - t0, 2)
    print(f"[Phase B] workers done in {w_s}s (init max={max(inits):.1f}s, worker min/max={min(wt_b.values()):.1f}/{max(wt_b.values()):.1f}s)", flush=True)

    p0b = json.loads((br / "benchmarks/G04/phase0b_baseline/g04_dev_baseline_results.json").read_text(encoding="utf-8"))
    s1b_res = json.loads((br / "studies/G04_S1_tracker_chassis/dev_run_s1b/g04_s1b_results.json").read_text(encoding="utf-8"))
    ora_f3 = p0b["oracles"]["F3_FRAME"]["tier_b_per_item"]

    arms_out: Dict[str, Any] = {}
    proxy_sum: Dict[str, Dict[str, Any]] = {}
    gates: Dict[str, Dict[str, bool]] = {}
    t11_info: Dict[str, Any] = {"s2_0_reused_from_s2a": False}

    if reuse_s2_0:
        assert s2a_res is not None and s2a_events is not None
        g04_sentinels = [k for k in T11_SENTINEL_KEYS if k.startswith(("G04_TB::", "G04_TA::"))]
        max_sent_diff = 0.0
        g02_par_map: Dict[str, Any] = {}
        for ch_tag in ("p0", "c12"):
            ak = f"s2_0_f3kron_ref__{ch_tag}"
            for sk in g04_sentinels:
                ev_new = raw_res[sk]["events"][ak]
                ev_old = s2a_events[sk][ak]
                if len(ev_new) != len(ev_old):
                    raise RuntimeError(f"[T1.1 HARD STOP] {ak} {sk} len mismatch {len(ev_new)} != {len(ev_old)}")
                for ea, eb in zip(ev_new, ev_old):
                    if int(ea["pitch_midi"]) != int(eb["pitch_midi"]) or str(ea["track_id"]) != str(eb["track_id"]):
                        raise RuntimeError(f"[T1.1 HARD STOP] {ak} {sk} event mismatch {ea} != {eb}")
                    d_t = max(abs(float(ea["onset_s"]) - float(eb["onset_s"])), abs(float(ea["offset_s"]) - float(eb["offset_s"])))
                    max_sent_diff = max(max_sent_diff, d_t)
            g2_rows, g2_agg = _score_g02_tb_per_item(ak, raw_res, items, meta_store, cls_map, g03_s2, ev_g02_s3b, ev_g02, ev_s2, b1_m)
            old_g2 = s2a_res["arms"][ak]["shield"]["g02_tb"]
            for fk in ("n", "m50_raw", "m50_snd", "track_f1", "id_switches"):
                d_v = abs(float(g2_agg[fk]) - float(old_g2[fk]))
                max_sent_diff = max(max_sent_diff, d_v)
            g02_par_map[ak] = {"live": g2_agg, "s2a": old_g2}
            if max_sent_diff != 0.0:
                raise RuntimeError(f"[T1.1 HARD STOP] {ak} sentinel diff {max_sent_diff} != 0.0 — run full live 288-item s2_0!")
            scored_r = copy.deepcopy(s2a_res["arms"][ak])
            scored_r["shield"]["g02_tb"]["per_item"] = g2_rows
            scored_r["short_lt_40ms_detail"]["short_lt_40ms_tuples"] = "inherited_from_s2a_unlogged"
            arms_out[ak] = scored_r
            proxy_sum[ak] = copy.deepcopy(s2a_res["proxy_summary"][ak])
            gates[ak] = copy.deepcopy(s2a_res["gates"][ak])
        t11_info = {
            "s2_0_reused_from_s2a": True,
            "s2_0_source_dir": str(s2a_reuse_dir),
            "s2_0_sentinel_ids": list(T11_SENTINEL_KEYS),
            "s2_0_n_sentinel_runs": 2 * len(T11_SENTINEL_KEYS),
            "s2_0_sentinel_max_diff": float(max_sent_diff),
            "s2_0_g02_tb_parity": g02_par_map,
        }
        print(f"[T1.1] PASS 22/22 sentinel runs exact max_diff={max_sent_diff}", flush=True)

    for aid, s2_kw, ch_name in arm_list:
        if reuse_s2_0 and aid.startswith("s2_0_f3kron_ref__"):
            continue
        scored = ev_g04._score_arm(
            aid, raw_res, items, meta_store, ora_f3, cls_map, g03_s2, ev_g03, ev_g02_s3b, ev_g02, ev_s2, b1_m, s3b_m, helpers,
        )
        g2_rows, _ = _score_g02_tb_per_item(aid, raw_res, items, meta_store, cls_map, g03_s2, ev_g02_s3b, ev_g02, ev_s2, b1_m)
        if "g02_tb" in scored["shield"]:
            scored["shield"]["g02_tb"]["per_item"] = g2_rows
        k06 = "G04_TA::M7_06_ctrl_staccato_restrike_no_merge"
        m06 = ev_g02.match_mirex_events(meta_store[k06]["gt"], raw_res[k06]["events"][aid], 0.050, False)
        ex06 = scored["g04_ta_key_ctrls"]["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]
        ex06["m50_tp"] = int(m06["tp"]); ex06["non_merge_ge5_tp"] = bool(int(ex06["same_pitch_ev"]) >= 5 and int(m06["tp"]) >= 5)
        k08 = "G04_TA::M7_08_ctrl_single_pluck_no_oct_async"
        ex08 = scored["g04_ta_key_ctrls"]["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
        ex08["oct_halluc_dur_s"] = _oct_halluc_dur_s(meta_store[k08]["gt"], raw_res[k08]["events"][aid])
        g3_m6_oct: Dict[str, Any] = {}
        for it in sorted(items, key=lambda d: d["key"]):
            if it["suite"] == "G03_TA" and it["eid"].startswith(("M6_07", "M6_08")):
                g3_m6_oct[it["eid"]] = ev_g03._octave_hallucinations(meta_store[it["key"]]["gt"], raw_res[it["key"]]["events"][aid])
        scored["shield"]["g03_ta"]["m6_07_08_oct"] = g3_m6_oct
        g04_short = non_eof_short = 0
        short_tuples: List[List[Any]] = []
        for it in sorted(items, key=lambda d: d["key"]):
            dur_it = float(it["dur_s"])
            for e in raw_res[it["key"]]["events"][aid]:
                on_s = float(e["onset_s"]); off_s = float(e["offset_s"])
                if off_s - on_s < 0.040 - 1e-12:
                    short_tuples.append([str(it["key"]), int(e["pitch_midi"]), round(on_s, 6), round(off_s, 6)])
                    if it["suite"].startswith("G04_"):
                        g04_short += 1
                    if off_s < dur_it - 0.005:
                        non_eof_short += 1
        short_tuples.sort()
        scored["short_lt_40ms_detail"] = {
            "g04_short_lt_40ms": g04_short, "short_lt_40ms_non_eof": non_eof_short,
            "subset_of_allowed_preexist": bool({tuple(x) for x in short_tuples} <= ALLOWED_PREEXIST_SHORT_40MS),
            "short_lt_40ms_tuples": short_tuples,
        }
        for sk in ("G03", "G02"):
            rk1 = f"{sk}_TA::R0_01_scale_05x_3trk_plate"; rk2 = f"{sk}_TA::R0_02_scale_20x_3trk_plate"
            scored[f"r0_scale_inv_{sk.lower()}"] = ev_g04._r0_compare(raw_res[rk1]["events"][aid], raw_res[rk2]["events"][aid], s3b_m._ari)
        tb_rows = scored["g04_tb_per_item"]
        smf = [r for r in tb_rows if r.get("is_short_med_release") is False]
        smf_dm = round(sum(r["n_pred"] for r in smf) / max(1, sum(r["n_gt"] for r in smf)), 4) if smf else 0.0
        d2 = float(scored["g04_tb_slices"]["2trk"]["density_micro"]); d4 = float(scored["g04_tb_slices"]["4trk"]["density_micro"])
        scored["g04_s2_extra"] = {"short_med_rel_F_density_micro": smf_dm, "d2_over_d4": round(d2 / max(d4, 1e-12), 4)}
        arms_out[aid] = scored

        ps: Dict[str, Any] = collections.Counter()
        min_mp: List[int] = []
        for it in sorted(items, key=lambda d: d["key"]):
            prx = raw_res[it["key"]]["diag"][aid]["proxy"]
            for pk, pv in prx.items():
                if pk == "min_max_poly_seen":
                    if int(prx.get("n_calls", 0)) > 0 and int(pv) < 999:
                        min_mp.append(int(pv))
                elif isinstance(pv, (int, np.integer)):
                    ps[pk] += int(pv)
        ps_d = dict(sorted(ps.items())); ps_d["min_max_poly_seen"] = min(min_mp) if min_mp else None
        proxy_sum[aid] = ps_d

        is_core = (ch_name == "s1b_core_12")
        is_ref = aid.startswith("s2_0_f3kron_ref__")
        a = scored; s = a["g04_tb_slices"]["all_8"]; rd = a["g04_ta_rest"]; kc = a["g04_ta_key_ctrls"]; sh = a["shield"]; sd = a["short_lt_40ms_detail"]
        ta_map = {r["excerpt_id"]: r for r in a["g04_ta_all_rows"]}
        g4_m67 = kc["M6_07_ctrl_bright_single_no_oct"]["extra"]; g4_m68 = kc["M6_08_ctrl_solo_then_chord_no_oct"]["extra"]
        g: Dict[str, bool] = {
            "g04_r0_exact": bool(a["r0_scale_inv_g04"].get("events_identical")) and bool(a["r0_scale_inv_g04"].get("tracks_exact")),
            "g03_r0_exact": bool(a["r0_scale_inv_g03"].get("events_identical")) and bool(a["r0_scale_inv_g03"].get("tracks_exact")),
            "g02_r0_exact": bool(a["r0_scale_inv_g02"].get("events_identical")) and bool(a["r0_scale_inv_g02"].get("tracks_exact")),
            "no_overlaps": int(a["same_pitch_overlaps"]) == 0,
            "no_nonpos": int(a["nonpos_dur"]) == 0,
            "g04_short_lt_40ms_0": int(sd["g04_short_lt_40ms"]) == 0,
            "short_lt_40ms_non_eof_0": int(sd["short_lt_40ms_non_eof"]) == 0,
            "short_lt_40ms_subset_preexist": bool(sd["subset_of_allowed_preexist"]),
            "g04_ded_rest_0": int(rd["dedicated_trap_fp"]) == 0 and int(rd["dedicated_trap_tot"]) == 35,
            "g04_mix_rest_0": int(rd["mixed_reverb_dedup_fp"]) == 0 and int(rd["mixed_reverb_dedup_tot"]) == 51,
            "g04_m6_07_08_oct_0": int(g4_m67["oct_halluc_ev"]) == 0 and int(g4_m68["oct_halluc_ev"]) == 0,
            "g04_m6_07_08_other_0": int(g4_m67.get("other_wrong_pitch_ev", 0)) == 0 and int(g4_m68.get("other_wrong_pitch_ev", 0)) == 0,
            "g03_m6_07_08_oct_0": len(g3_m6_oct) == 2 and all(int(v.get("oct_halluc_ev", 99)) == 0 for v in g3_m6_oct.values()),
            "g03_m6_07_08_other_0": len(g3_m6_oct) == 2 and all(int(v.get("other_wrong_pitch_ev", 99)) == 0 for v in g3_m6_oct.values()),
            "m7_08_oct_ok": (int(ex08["oct_halluc_ev"]) <= 1 if is_ref else int(ex08["oct_halluc_ev"]) == 0) and _le_d(ex08["oct_halluc_dur_s"], 0.04 if is_ref else 0.0),
            "m7_08_other_le_1": int(ex08["other_wrong_pitch_ev"]) <= 1,
            "m7_06_ok": bool(ex06["non_merge_ge5_tp"]) if is_core else (int(ex06["same_pitch_ev"]) >= 3),
            "m7_03_ok": (int(kc["M7_03_plate_overlap_m6dB_rt14"]["n_pred"]) == 3) if is_core else True,
            "m7_10_fp_le_1": int(kc["M7_10_ctrl_perc_bleed_sparse"]["extra"]["fp_ev"]) <= 1,
            "m1_08_fp_le_5": int(kc["M1_08_ctrl_2trk_mod_bed_only"]["extra"]["fp_ev"]) <= 5,
            "r0_06_ok": int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["clack_ev"]) <= 1 and int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"]) <= 3,
            "m2_04_off_ge_05": _ge_d(kc["M2_04_ctrl_hold_under_release"]["off50"], 0.50),
            "m3_05_k1": int(kc["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) == 1,
            "m5_01_02_1": _ge_d(kc["M5_01_trap_slapback_mono_180ms"]["m50"], 1.0) and _ge_d(kc["M5_02_trap_slapback_pingpong_375ms"]["m50"], 1.0),
            "m5_03_04_1": _ge_d(ta_map["M5_03_restrike_260ms_ffff"]["m50"], 1.0) and _ge_d(ta_map["M5_04_restrike_500ms_ffmf"]["m50"], 1.0),
            "sweep_ok": (int(a["reverb_sweep"]["rest_fp"]) <= 1) if is_core else (int(a["reverb_sweep"]["rest_fp"]) <= 6),
            "g03_rest_0": int(sh["g03_ta"]["rest_fp"]) == 0 and int(sh["g03_ta"]["rest_tot"]) == 54,
            "g02_rest_0": int(sh["g02_ta"]["rest_fp"]) == 0 and int(sh["g02_ta"]["rest_tot"]) == 54,
            "g01_rest_0": int(sh["g01_ta_a5"]["rest_fp"]) == 0 and int(sh["g01_ta_a5"]["rest_tot"]) == 36,
            "g01_a5_sync_0": int(sh["g01_ta_a5"]["sync_ctrl_fp"]) == 0,
            "g03_tb_nonreg": _ge_d(sh["g03_tb"]["all_12"]["m50_snd"], 0.2817),
            "g03_ta7_nonreg": _ge_d(sh["g03_ta"]["ta7"], 0.7783),
            "g02_tb_nonreg": _ge_d(sh["g02_tb"]["m50_snd"], 0.4475),
            "g01_tb_nonreg": _ge_d(sh["g01_tb"]["m50"], 0.3982),
            "ta8_nonreg": _ge_d(a["g04_ta_macro_8"], 0.7950),
            "floor_m50": _ge_d(s["m50_snd"], 0.2500),
            "floor_off50": _ge_d(s["off50_snd"], 0.0900),
            "floor_fr100": _ge_d(s["fr100_snd"], 0.3800),
            "floor_tf1": _ge_d(s["track_f1_snd"], 0.2200),
            "cap_2trk_dens": _le_d(a["g04_tb_slices"]["2trk"]["density_micro"], 1.1500),
            "cap_all8_dens": _le_d(s["density_micro"], 1.1000),
        }
        gates[aid] = g

    parity: Dict[str, Any] = {}
    for ch_tag, ref_key in (("p0", "s1b_0_parity"), ("c12", "s1b_core_12")):
        ak = f"s2_0_f3kron_ref__{ch_tag}"
        if ak in arms_out and ref_key in s1b_res["arms"]:
            a_got = arms_out[ak]["g04_tb_slices"]["all_8"]["m50_snd"]
            a_ref = s1b_res["arms"][ref_key]["g04_tb_slices"]["all_8"]["m50_snd"]
            parity[f"{ak}_m50_diff"] = round(float(a_got) - float(a_ref), 8)
            g3_got = arms_out[ak]["shield"]["g03_tb"]["all_12"]["m50_snd"]
            g3_ref = s1b_res["arms"][ref_key]["shield"]["g03_tb"]["all_12"]["m50_snd"]
            parity[f"{ak}_g03_diff"] = round(float(g3_got) - float(g3_ref), 8)

    sha_post = {k: sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    f1_max = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)

    arm_ids_ord = [a for a, _, _ in arm_list]
    payload: Dict[str, Any] = {
        "schema": "g04_s2_phase_b_v1",
        "run_tag": args.run_tag,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "wall_workers_s": w_s,
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt_b.items())},
        "proxy_cache_enabled": bool(args.proxy_cache),
        "t11_reuse": t11_info,
        "n_items": len(items),
        "reps_run": reps,
        "arms_run": arm_ids_ord,
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": {k: sha_post[k] for k in sorted(sha_post)},
        "f1_max_inv_delta": f1_max,
        "parity": parity,
        "proxy_summary": {k: proxy_sum[k] for k in arm_ids_ord},
        "gates": {k: gates[k] for k in arm_ids_ord},
        "arms": {k: arms_out[k] for k in arm_ids_ord},
    }
    nf = int(_check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / f"g04_{args.run_tag}_phase_b_results.json"
    ev_p = out_dir / f"g04_{args.run_tag}_phase_b_events.json"
    res_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ev_dump: Dict[str, Dict[str, Any]] = {}
    for it in sorted(items, key=lambda d: d["key"]):
        if it["suite"] not in ("G04_TB", "G04_TA"):
            continue
        k = it["key"]
        ev_k: Dict[str, Any] = {}
        for aid in arm_ids_ord:
            if reuse_s2_0 and aid.startswith("s2_0_f3kron_ref__"):
                assert s2a_events is not None
                ev_k[aid] = s2a_events[k][aid]
            else:
                ev_k[aid] = raw_res[k]["events"][aid]
        ev_dump[k] = ev_k
    ev_p.write_text(json.dumps(ev_dump), encoding="utf-8")
    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={sha256_file(res_p)})")
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={sha256_file(ev_p)}) | SHA {len(sha_post)}/{len(tracked)} | F1_INV={f1_max} | NF={nf} | C_free={c_free_post}GB | wall={payload['wall_s']}s")
    print(f"[PARITY] {json.dumps(parity)}")
    print("\n| Arm | `M50s` | `Off` | `Fr` | `TF1` | `ARI` | `d4` | `d2/4` | `smF` | `TA8` | `sw` | `M708` | `G3` | `G2` | `G1` | Gates | Note |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for aid, _, ch_name in arm_list:
        a = arms_out[aid]; s = a["g04_tb_slices"]["all_8"]; ex = a["g04_s2_extra"]; kc = a["g04_ta_key_ctrls"]; sh = a["shield"]
        fails = [gk for gk, gv in gates[aid].items() if not gv]
        nok = len(gates[aid]) - len(fails); ntot = len(gates[aid])
        d4 = a["g04_tb_slices"]["4trk"]["density_micro"]
        e8 = kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
        note = "(is_ref/p0-relaxed)" if aid.startswith("s2_0_f3kron_ref__") else ("(p0-relaxed)" if ch_name != "s1b_core_12" else "")
        if fails:
            note = (note + " " if note else "") + "FAIL:" + ",".join(fails)
        print(f"| `{aid}` | `{s['m50_snd']:.4f}` | `{s['off50_snd']:.4f}` | `{s['fr100_snd']:.4f}` | `{s['track_f1_snd']:.4f}` | `{s['ari_snd']:.4f}` | `{d4:.4f}` | `{ex['d2_over_d4']:.3f}` | `{ex['short_med_rel_F_density_micro']:.4f}` | `{a['g04_ta_macro_8']:.4f}` | `{a['reverb_sweep']['rest_fp']}` | `{e8['oct_halluc_ev']}(oth={e8['other_wrong_pitch_ev']})` | `{sh['g03_tb']['all_12']['m50_snd']:.4f}` | `{sh['g02_tb']['m50_snd']:.4f}` | `{sh['g01_tb']['m50']:.4f}` | `{nok}/{ntot}` | {note} |")
    return payload


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert __debug__, "Must NOT run with -O!"
    ap = argparse.ArgumentParser(description="G04-S2 two-phase dev evaluator (0 blind_v4 queries).")
    ap.add_argument("--phase", choices=("a", "b", "all"), default="a")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--arms", default="all", help="Phase A arms or 'all'.")
    ap.add_argument("--phase-a-json", type=Path, default=None)
    ap.add_argument("--phase-b-arms", default="", help="Comma-separated Phase B representation IDs override.")
    ap.add_argument("--worker-timeout-s", type=float, default=5400.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--run-tag", default="s2a")
    ap.add_argument("--skip-inharm-probe", action="store_true", help="Skip parked native-sr mono parabolic inharmonicity probe.")
    ap.add_argument("--reuse-s2-0-from", type=Path, default=None, help="T1.1 dev-only SHA-pinned s2_0 Phase B reuse directory.")
    ap.add_argument("--proxy-cache", action="store_true", help="T1.5 dev-only per-(song,rep,worker) S3aProxyG04S2 cache.")
    args = ap.parse_args()

    if "blind" in str(args.run_tag).lower():
        assert args.reuse_s2_0_from is None and (not args.proxy_cache), "T1.1 and T1.5 are strictly dev-only!"

    install_audit_guard("G04_S2_MAIN", allow_ret_receipts=True)
    br = Path(__file__).resolve().parents[2]
    root = br.parent.parent
    s2_dir = Path(__file__).resolve().parent
    self_p = Path(__file__).resolve()
    obs_p = s2_dir / "g04_s2_observer.py"
    out_dir = args.out_dir or (s2_dir / f"dev_run_{args.run_tag}")

    tracked = _build_39_tracked_paths(br, s2_dir, self_p, run_tag=args.run_tag)
    exp_n = 44 if args.run_tag == "s2b" else 39
    assert len(tracked) == exp_n, f"Expected {exp_n} tracked files, got {len(tracked)}"
    exp_map = dict(EXPECTED_SHAS)
    if args.run_tag == "s2b":
        exp_map.update(EXPECTED_SHAS_S2B_EXTRA)
    sha_pre: Dict[str, str] = {}
    for k, p in tracked.items():
        got = sha256_file(p)
        if k in exp_map:
            assert got == exp_map[k], f"PRE SHA mismatch for {k}: {got} != {exp_map[k]}"
        sha_pre[k] = got

    # T1.3: Build calibrations once in main() and broadcast read-only cal dicts to workers
    t_cal = time.perf_counter()
    obs_m = load_mod("g04_s2_observer_main", obs_p)
    par_m = obs_m.load_parents(verify_sha=True)
    cals_m = obs_m.build_calibrations(par_m)
    cal48, cal441 = cals_m["cal48"], cals_m["cal441"]
    del cals_m
    print(f"[T1.3] Built cal48 & cal441 once in main() in {time.perf_counter()-t_cal:.2f}s", flush=True)

    helpers = load_mod("g01_adapter_s2a_main", br / "benchmarks/G01/g01_s04_adapter.py")
    pa_res = None
    if args.phase in ("a", "all"):
        pa_res = run_phase_a(args, br, root, obs_p, out_dir, sha_pre, tracked, helpers, cal48, cal441)
    if args.phase in ("b", "all"):
        run_phase_b(args, br, root, obs_p, out_dir, sha_pre, tracked, pa_res, cal48, cal441)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
