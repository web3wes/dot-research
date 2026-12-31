#!/usr/bin/env python3
"""`G06` Phase 0c Dev Baseline & Oracle Evaluator (`R71-Branch-G`, `dev` ONLY, Zero-Bank, CPU-Only).

Implements `benchmarks/G06/G06_CONTRACT.md v1.2` (`cd8b638b...`) sections 4, 8, and 9,
Entry 084 (`D-E084-5`), and Entry 085 (`D-E085-4`):
- `0` `blind_v6` queries, `0` retired blind reads (`G01/G02/G03/G04/G05`), `0` real audio enrolled,
  `0` `general_separator_bank`, `expansion_bank`, or `expansion_bank_v2` reads.
- `sys.addaudithook` (`16` FS events) plus explicit `os.stat` / `os.lstat` wrapping (CPython 3.11)
  installed strictly inside `main()` (`allow_public_receipts=True`) and `_worker_fn()`
  (`allow_public_receipts=False`); pure import (`AST top_expr == []`).
- Blocks `os.listdir`, `os.scandir`, `glob.glob`, `pathlib.Path.glob`, `pathlib.Path.rglob` on
  forbidden paths in both `main()` and workers; `_is_open_ro` guards read-only receipt access.
- `allow_pickle=False` on `np.load`; `allow_nan=False` on JSON; zero hardcoded private literals;
  zero literal at-sign characters in source or emitted JSON; LF `cr=0` UTF-8.
- `PRE == POST` SHA-256 pinning across all `53` hardcoded anchors (`13/13` frozen observers,
  `G01..G05` public receipts, `G02..G05` retirement receipts, `F-009 v1.1` package, `G06`
  frozen charter/methodology/Phase 0a/0b artifacts, `eval_g02..g05_dev`) plus self, `G06`
  public blind seal receipts (asserting `opened == 0` int, `permanently_retired is False`,
  `retries == 0`, handling `dict`/`list` `file_hashes` per `E82-G1`), and active `dev` manifests.
- Default `5` passes (`G06_CONTRACT.md:L303`): `b1`, `b2_c1v2`, `f3_frame`, `b3` (sole official
  champion), and `s2b_ref` (`arm6_s2b_a1a_a2b_postd15`, strictly `[REF-ONLY]`), plus optional
  `b2_no_async` and `s3a_ref` (`arm7_g05_s3a_b1_flux_eo`, strictly `[REF-ONLY]`).
- `4` open-loop frame oracles (`C0_B1`, `C1_v2`, `F3_FRAME`, `F3_SKIRT`) + `min_run >= 2`
  persistence-filtered oracles on `G06 Tier B dev` (`18` mixes).
- Supports `97`-key `[12, 108]` and `88`-key `[21, 108]` grids; lifts `>= 21` clamp to `>= 12`
  strictly for `M9_11` and `snd_dbl`; tracks `n_sub_a0_shadow_hits` / `n_sub_a0_unmatched_fp`.
- Fixes inherited `eval_g04_dev.py:L1137-1138` raw `gt` on `G02_TB` (`track_f1_snd`, `fr100_snd`).
- Emits `G06 §8.2` metrics: onset-conditioned `off50_given_on` / `off100_given_on`, signed and
  absolute median offset error, `n_matched` (`None` when `0`), onset-agnostic offset error,
  `total_tp50_delta` / `total_pred_delta`, `micro_r_snd` / `micro_p_snd`, `m50_snd_clock`,
  `deg_ari_excl`, `k_hat` histograms, `E83-G4` `same_pitch_unmatched_fp`, non-`bof_eof` skip
  counters, within-mix & within-suite duration strata (`D-E085-4(g)`), signed interval-collision
  slices, `all_60` / `prior_42` / `g06_18` split summaries, `TA10` (`77` excerpts, `31` controls,
  `M9_01..12`, `max(M8_06, M9_12)`), `72`-excerpt reverb sweep, exact two-sided Clopper-Pearson
  `95%` CIs, `W/T/L` triplets, `LOO` & trimmed-mean companions, and `B=10,000` bootstrap.
- Atomic opaque `progress.json` inside `--out-dir` (`E84-G9`, shuffled `last_completed_idx`,
  unlinked in `finally` on both clean and error exits).
- Optional automatic `B3` parity check against `run_s0_live/g06_s0_b3_events.json` (`107/107` sanitized keys, `0` diffs; requires `--include-shield`).
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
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
import soundfile as sf
from scipy import stats

FS_WAV = 8388608.0
BOOT_SEED = 20260609
BOOT_B = 10000
_PRIV_TOK = "custodian_" + "private"
_OPEN_WRITE_FLAGS = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_CREAT", 0x100)
    | getattr(os, "O_TRUNC", 0x200)
    | getattr(os, "O_APPEND", 0x400)
)
NONFINITE_STRINGS: Set[str] = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}

M9_CONTROL_PREFIXES_8: Set[str] = {
    "M9_01", "M9_02", "M9_03", "M9_04", "M9_05", "M9_06", "M9_10", "M9_12",
}
REQUIRED_CONTROL_PREFIXES_31: Set[str] = {
    "M1_08", "M2_04", "M3_02", "M3_05", "M5_01", "M5_02",
    "M6_07", "M6_08", "M7_06", "M7_08", "M7_09", "M7_10",
    "R0_01", "R0_02", "R0_03", "R0_04", "R0_05", "R0_06",
    "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
} | M9_CONTROL_PREFIXES_8

FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.walk", "os.rename", "os.replace", "os.remove", "os.unlink",
    "os.link", "os.symlink", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
)

_HARD_FORBIDDEN_ALWAYS: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "external_eval",
    "ab-lab",
    "immutable_export",
    "vault_recovery",
    "rclone.conf",
)

FORBIDDEN_DEV: Tuple[str, ...] = _HARD_FORBIDDEN_ALWAYS + (
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_eval",
    "tier_a_blind",
    "tier_b_blind",
    "tier_a_blind_v2",
    "tier_b_blind_v2",
    "blind_eval_g02_v2",
    "tier_a_blind_v3",
    "tier_b_blind_v3",
    "blind_eval_g03_v3",
    "tier_a_blind_v4",
    "tier_b_blind_v4",
    "blind_eval_g04_v4",
    "tier_a_blind_v5",
    "tier_b_blind_v5",
    "blind_eval_g05_v5",
    "tier_a_blind_v6",
    "tier_b_blind_v6",
    "blind_eval_g06_v6",
    "blind_eval_s3b",
    "blind_v2",
    "blind_v3",
    "blind_v4",
    "blind_v5",
    "blind_v6",
    "expansion_bank_v2",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "render_handoff",
    "run_song_pipeline",
    "seal_receipt",
    "retirement_receipt",
    "recount_receipt",
    "private_seal",
    "seal_private",
    "pre_grade_seal",
    "exclude_hashes",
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

EXPECTED_SHAS: Dict[str, str] = {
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
}

DEFAULT_PASS_NAMES: Tuple[str, ...] = ("b1", "b2_c1v2", "f3_frame", "b3", "s2b_ref")
ALL_PASS_NAMES: Tuple[str, ...] = ("b1", "b2_c1v2", "b2_no_async", "f3_frame", "b3", "s2b_ref", "s3a_ref")
ARM_MAP: Tuple[Tuple[str, str, str], ...] = (
    ("b1", "arm1_b1", "C0_B1"),
    ("b2_c1v2", "arm2_b2_c1v2_d15", "C1_v2"),
    ("b2_no_async", "arm2_b2_no_async_d15", "C1_v2"),
    ("f3_frame", "arm3_g3s2_f3_frame_d15", "F3_FRAME"),
    ("b3", "arm5_g04_s3b_b2_b1_d15", "F3_SKIRT"),
    ("s2b_ref", "arm6_s2b_a1a_a2b_postd15", "F3_SKIRT"),
    ("s3a_ref", "arm7_g05_s3a_b1_flux_eo", "F3_SKIRT"),
)

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# ---------------------------------------------------------------------------
# Audit Guard, Hashing & JSON Hygiene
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


def _make_audit_hook(tag: str, allow_public_receipts: bool) -> Any:
    forb = FORBIDDEN_DEV
    hard = _HARD_FORBIDDEN_ALWAYS
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for idx, raw in enumerate(args[:2]):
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
            if any(ht in s for ht in hard):
                _AUDIT_STATE["blocked"] += 1
                if len(_AUDIT_STATE["blocked_events"]) < 50:
                    _AUDIT_STATE["blocked_events"].append(f"{tag}:{ev}:hard")
                raise PermissionError(f"[{tag}] Blocked {ev} on hard-forbidden path")
            sn = posixpath.normpath(s)
            has_dotdot = ".." in s.split("/")
            if allow_public_receipts and _is_open_ro(ev, args) and not has_dotdot:
                if any(sn.endswith(sf) for sf in sufs):
                    continue
            for bad in forb:
                if bad in s:
                    _AUDIT_STATE["blocked"] += 1
                    if len(_AUDIT_STATE["blocked_events"]) < 50:
                        _AUDIT_STATE["blocked_events"].append(f"{tag}:{ev}:{bad}")
                    raise PermissionError(f"[{tag}] Blocked {ev} on forbidden token: {bad}")

    return _hook


def install_audit_guard(tag: str, allow_public_receipts: bool = False) -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(tag, allow_public_receipts=allow_public_receipts)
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


def _check_nonfinite(obj: Any) -> int:
    if obj is None or isinstance(obj, (bool, int, np.integer)):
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
        return 0 if bool(np.all(np.isfinite(obj))) else int(obj.size - int(np.sum(np.isfinite(obj))))
    return 0


def _contains_post_d15_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "_post_d15" in str(k) or _contains_post_d15_key(v):
                return True
    elif isinstance(obj, (list, tuple)):
        return any(_contains_post_d15_key(v) for v in obj)
    return False


def write_json_lf(p: Path, obj: Any) -> str:
    txt = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    raw = txt.encode("utf-8")
    assert b"\r" not in raw, f"CR found in {p}"
    assert b"\x40" not in raw, f"Literal at-sign found in {p}"
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_progress_atomic(
    prog_p: Path,
    phase: str,
    done_count: int,
    n_items: int,
    active_workers: int,
    t_start: float,
    last_completed_idx: Optional[int],
) -> None:
    """Opaque `E84-G9` heartbeat (`0` slugs/paths/names/hashes/scores/GT counts; shuffled idx)."""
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


def _check_seal_receipt(rc: Dict[str, Any], label: str) -> None:
    """Verify `G06` public blind seal receipt (`opened == 0` int, `retired is False`, `E82-G1`)."""
    qo_raw = rc.get("blind_v6_queries_opened", rc.get("queries_opened", -1))
    assert type(qo_raw) is int and qo_raw == 0, f"{label}: queries_opened={qo_raw!r} != 0 (int)!"
    assert rc.get("permanently_retired") is False, f"{label}: permanently_retired != False!"
    ret_raw = rc.get("retries", 0)
    assert type(ret_raw) is int and ret_raw == 0, f"{label}: retries={ret_raw!r} != 0!"
    fh = rc.get("file_hashes")
    if fh is not None:
        assert isinstance(fh, (dict, list)), f"{label}: file_hashes must be dict or list (E82-G1)"


# ---------------------------------------------------------------------------
# Caller Guards (`B3` sole champion; `s2b_ref` / `s3a_ref` strictly `[REF-ONLY]`)
# ---------------------------------------------------------------------------
def build_and_assert_b3_cfgs(obs_s3: Any, par: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    s3b_win = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_core = par["g04_s1"].G04S1Config(
        use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True,
        use_r2b_ii_anov=False, use_r3_swell=False,
        use_r4_async=False, use_r4_sub_only=False,
        max_poly=8, f1_variant="D15",
    )
    s2_cfg = par["g04_s2"].G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=False, max_poly=8)
    s3_cfg = obs_s3.G04S3Config(
        extra_mode="none", causal_dict=False,
        forward_async_nov=True, use_b2_s7b_admit=True,
        use_b2_am_cd=False, use_d1_res_fullmix=False, use_d2_s8_flank_rescue=False,
        max_poly=8,
    )
    obs_s3.validate_triple_caller_guard(s3b_win, g4_core, s2_cfg, par["g04_s2"])
    assert isinstance(s3_cfg, obs_s3.G04S3Config)
    assert s3_cfg.extra_mode == "none" and not s3_cfg.causal_dict and not s3_cfg.use_b2_am_cd
    assert s3_cfg.forward_async_nov and s3_cfg.use_b2_s7b_admit and int(s3_cfg.max_poly) == 8
    return s3b_win, g4_core, s2_cfg, s3_cfg


def build_and_assert_g05s3_ref_cfgs(obs_g5s3: Any, par: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Any, Any]:
    up6 = obs_g5s3.make_g05_s2_winner_cfgs(par)
    cfg_s2b = obs_g5s3.G05S3Config()
    cfg_s3a = obs_g5s3.G05S3Config(bloom_mode="flux_eo")
    obs_g5s3.validate_septuple_caller_guard(*up6, cfg_s2b, par)
    obs_g5s3.validate_septuple_caller_guard(*up6, cfg_s3a, par)
    assert cfg_s2b.bloom_mode == "none" and cfg_s2b.f1_base == "D15" and not cfg_s2b.has_cluster_mod()
    assert cfg_s3a.bloom_mode == "flux_eo" and cfg_s3a.f1_base == "D15" and not cfg_s3a.has_cluster_mod()
    return up6, cfg_s2b, cfg_s3a


# ---------------------------------------------------------------------------
# `G06` Note Variants, Sub-A0 Shadow Handling & Oracle Scoring
# ---------------------------------------------------------------------------
def _notes_variant_g06(gt_notes: Sequence[Dict[str, Any]], mode: str, allow_sub_a0: bool = False) -> List[Dict[str, Any]]:
    """Lifts `>= 21` clamp to `>= 12` strictly for `snd_dbl` (and `M9_11` when `allow_sub_a0=True`)."""
    lo_pri = 12 if allow_sub_a0 else 21
    out: List[Dict[str, Any]] = []
    for n in gt_notes:
        kp = int(n["pitch_midi"])
        ks = int(n.get("sounding_pitch_midi", kp))
        sc = str(n.get("sounding_class", "faithful_0"))
        if mode == "raw":
            if lo_pri <= kp <= 108:
                out.append(dict(n))
        elif mode == "snd":
            if lo_pri <= ks <= 108:
                out.append({**n, "pitch_midi": ks})
        elif mode == "snd_all":
            if 12 <= ks <= 108:
                out.append({**n, "pitch_midi": ks})
        elif mode == "snd_dbl":
            if 12 <= ks <= 108:
                out.append({**n, "pitch_midi": ks})
            if sc == "octave_doubled_0_m12" and kp - 12 >= 12:
                out.append({**n, "pitch_midi": kp - 12})
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                out.append({**n, "pitch_midi": kp + 12})
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 12:
                out.append({**n, "pitch_midi": kp - 24})
            elif sc == "octave_doubled_0_p24" and kp + 24 <= 108:
                out.append({**n, "pitch_midi": kp + 24})
        elif mode == "faithful_only":
            if sc == "faithful_0" and lo_pri <= kp <= 108:
                out.append(dict(n))
        else:
            raise ValueError(mode)
    return out


def _sub_a0_shadow_notes(gt_notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sh: List[Dict[str, Any]] = []
    for n in gt_notes:
        kp = int(n["pitch_midi"])
        ks = int(n.get("sounding_pitch_midi", kp))
        sc = str(n.get("sounding_class", "faithful_0"))
        if 12 <= ks < 21:
            sh.append({**n, "pitch_midi": ks})
        if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
            sh.append({**n, "pitch_midi": kp - 12})
        elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
            sh.append({**n, "pitch_midi": kp - 24})
    return sh


def _filter_sub_a0_for_primary(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    tol_s: float = 0.050,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Exclude `k < 21` predictions matching true sub-A0 shadows from primary `[21, 108]` FP; keep unmatched `k < 21` FPs."""
    sub_ev = [e for e in pred_events if int(e["pitch_midi"]) < 21]
    if not sub_ev:
        return list(pred_events), 0, 0
    shadows = _sub_a0_shadow_notes(gt_notes)
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(shadows):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                d = abs(float(p["onset_s"]) - gon)
                if d <= tol_s + 1e-9:
                    pairs.append((d, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    kept = [p for pi, p in enumerate(pred_events) if pi not in up]
    n_hits = len(up)
    n_unm = len(sub_ev) - n_hits
    return kept, n_hits, n_unm


def _g02_transpose_pitch(k: int, cl: str) -> int:
    if cl == "transposed_m12":
        return k - 12
    if cl == "transposed_p12":
        return k + 12
    if cl == "transposed_m24":
        return k - 24
    if cl == "transposed_p24":
        return k + 24
    return k


def _g02_annotate_snd(gt_notes: Sequence[Dict[str, Any]], cls_map: Dict[Tuple[str, int], str], slug: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for g in gt_notes:
        k = int(g["pitch_midi"])
        tid = int(g["track_id"])
        cl = cls_map.get((slug, tid), "faithful_0")
        out.append({**g, "sounding_pitch_midi": _g02_transpose_pitch(k, cl), "sounding_class": cl})
    return out


def _g02_notes_snd(gt_notes: Sequence[Dict[str, Any]], cls_map: Dict[Tuple[str, int], str], slug: str) -> List[Dict[str, Any]]:
    """Map `G02_TB` written notes to sounding pitch via `cls_map` (fixes `eval_g04_dev.py:L1137-1138`)."""
    out: List[Dict[str, Any]] = []
    for g in gt_notes:
        k = int(g["pitch_midi"])
        tid = int(g["track_id"])
        cl = cls_map.get((slug, tid), "faithful_0")
        kt = _g02_transpose_pitch(k, cl)
        if 21 <= kt <= 108:
            out.append({**g, "pitch_midi": kt})
    return out


def _events_to_grid100_97(events: Sequence[Dict[str, Any]], dur_s: float) -> np.ndarray:
    """`97`-key `[12, 108]` `100 ms` raster matching `g03_s2.events_to_grid100` (cols `9..96` == `MIDI 21..108`)."""
    n_100 = max(1, int(math.floor(float(dur_s) / 0.10)))
    grid = np.full((n_100, 97), -1.0, dtype=np.float64)
    for ev in events:
        ki = int(ev["pitch_midi"]) - 12
        if 0 <= ki < 97:
            i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
            if i1 > i0:
                grid[i0:i1, ki] = 1.0
    return grid


def _score_frame_grid_100ms_97(grid97: np.ndarray, gt_notes: Sequence[Dict[str, Any]], hop_s: float = 0.10) -> Dict[str, Any]:
    """`97`-key `[12, 108]` `100 ms` frame scorer matching `g01_s3._score_frame_grid_100ms`."""
    t_len = int(grid97.shape[0])
    tp = fp = fn = 0
    for t in range(t_len):
        tc = (t + 0.5) * hop_s
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if 12 <= int(n["pitch_midi"]) <= 108 and float(n["onset_s"]) <= tc < float(n["offset_s"])}
        pr_act = {12 + i for i in range(97) if float(grid97[t, i]) > 0.0}
        tp += len(gt_act & pr_act)
        fp += len(pr_act - gt_act)
        fn += len(gt_act - pr_act)
    p = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"frame_prec": round(p, 4), "frame_rec": round(r, 4), "frame_f1": round(f1, 4)}


def _count_rest_97(grid97: np.ndarray, rest_windows: Sequence[Sequence[float]]) -> Tuple[int, int, int]:
    """Count `100 ms` rest-window FPs across all `97` keys `[12, 108]`, plus `sub_a0_rfp` (`k < 21`)."""
    rfp = rtot = sub_rfp = 0
    for t0r, t1r in rest_windows:
        f0 = int(math.ceil(float(t0r) / 0.10))
        f1i = min(len(grid97), int(math.floor(float(t1r) / 0.10)))
        if f1i > f0:
            rtot += (f1i - f0)
            rfp += int(np.sum(np.any(grid97[f0:f1i] > 0.0, axis=1)))
            sub_rfp += int(np.sum(np.any(grid97[f0:f1i, :9] > 0.0, axis=1)))
    return rfp, rtot, sub_rfp


def _sanitize_mix_id(key: str) -> str:
    """Match `run_g06_s0_funnel.py:L297-309` sanitized key format for `B3` parity."""
    if "::" not in key:
        return key
    suite, eid = key.split("::", 1)
    if suite == "G01_TB":
        m = re.match(r"^(gt_\d+)", eid)
        return f"G01_TB::{m.group(1)}" if m else f"G01_TB::{eid[:8]}"
    if suite == "G02_TB":
        m = re.match(r"^(g2d_\d+)", eid)
        return f"G02_TB::{m.group(1)}" if m else f"G02_TB::{eid[:8]}"
    return key


def _active_sets_at_g06(gt_notes: Sequence[Dict[str, Any]], tc: float, allow_sub_a0: bool = False) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    lo_pri = 12 if allow_sub_a0 else 21
    raw: Set[int] = set()
    snd: Set[int] = set()
    dbl: Set[int] = set()
    faith: Set[int] = set()
    for n in gt_notes:
        if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            if lo_pri <= kp <= 108:
                raw.add(kp)
            if lo_pri <= ks <= 108:
                snd.add(ks)
            if 12 <= ks <= 108:
                dbl.add(ks)
            if sc == "octave_doubled_0_m12" and kp - 12 >= 12:
                dbl.add(kp - 12)
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                dbl.add(kp + 12)
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 12:
                dbl.add(kp - 24)
            elif sc == "octave_doubled_0_p24" and kp + 24 <= 108:
                dbl.add(kp + 24)
            if sc == "faithful_0" and lo_pri <= kp <= 108:
                faith.add(kp)
    return raw, snd, dbl, faith


def _score_oracle_matrix_g06(
    sc_mat: np.ndarray,
    clusters: Sequence[float],
    gt_notes: Sequence[Dict[str, Any]],
    auroc_fn: Any,
    binary_only: bool = False,
    allow_sub_a0: bool = False,
) -> Dict[str, Any]:
    """Supports both `88`-key `[21, 108]` and `97`-key `[12, 108]`; uses `snd` for `g_pc`."""
    n_cols = int(sc_mat.shape[1]) if sc_mat.ndim == 2 else 88
    assert n_cols in (88, 97), f"Expected 88 or 97 oracle columns, got {n_cols}"
    midi_lo = 12 if n_cols == 97 else 21
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys_m = {m: [] for m in ("raw", "snd", "snd_dbl")}
    pri_col0 = 9 if (n_cols == 97 and not allow_sub_a0) else 0
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci]
        pred_all = {midi_lo + i for i in range(n_cols) if sc[i] > 0.0}
        raw, snd, dbl, faith = _active_sets_at_g06(gt_notes, tc, allow_sub_a0=allow_sub_a0)
        pred_pri = pred_all if allow_sub_a0 else ({p for p in pred_all if p >= 21} | {p for p in pred_all if p < 21 and p not in dbl})
        for m, gset, pset in (("raw", raw, pred_pri), ("snd", snd, pred_pri), ("snd_dbl", dbl, pred_all)):
            tp = len(pset & gset)
            fp = len(pset - gset)
            fn = len(gset - pset)
            counts[m][0] += tp
            counts[m][1] += fp
            counts[m][2] += fn
            if pset == gset:
                counts[m][3] += 1
            if not binary_only:
                c0 = 0 if m == "snd_dbl" else pri_col0
                yt[m].append(np.array([1 if (midi_lo + k) in gset else 0 for k in range(c0, n_cols)], dtype=np.int32))
                ys_m[m].append(sc[c0:].astype(np.float64))
        p_pc = {p % 12 for p in pred_pri}
        g_pc = {p % 12 for p in snd}
        counts["oct"][0] += len(p_pc & g_pc)
        counts["oct"][1] += len(p_pc - g_pc)
        counts["oct"][2] += len(g_pc - p_pc)
        if p_pc == g_pc:
            counts["oct"][3] += 1
        f_tp += len(pred_pri & faith)
        f_fn += len(faith - pred_pri)
    out: Dict[str, Any] = {"n_clusters": len(clusters), "n_cols": n_cols}
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        d: Dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if (not binary_only) and m != "oct" and ys_m[m]:
            yt_cat = np.concatenate(yt[m])
            ys_cat = np.concatenate(ys_m[m])
            if 0 < int(np.sum(yt_cat)) < len(yt_cat):
                au, pr = auroc_fn(yt_cat, ys_cat)
                d["auroc"] = round(float(au), 4)
                d["pr_auc"] = round(float(pr), 4)
            else:
                d["auroc"] = None
                d["pr_auc"] = None
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
    out["faithful_trk_n"] = f_tp + f_fn
    return out


# ---------------------------------------------------------------------------
# `G06 §8.2` Metrics: Offsets, FP Decomp (`E83-G4`), Duration, Collisions, ARI
# ---------------------------------------------------------------------------
def _onset_conditioned_offsets(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    onset_tol_s: float,
    off_tol_min_s: float,
    off_tol_frac: float = 0.20,
) -> Dict[str, Any]:
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                don = abs(float(p["onset_s"]) - gon)
                if don <= onset_tol_s + 1e-9:
                    pairs.append((don, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    errs_ms: List[float] = []
    ok_cnt = 0
    for _, gi, pi in pairs:
        if gi in ug or pi in up:
            continue
        ug.add(gi)
        up.add(pi)
        g, p = gt_notes[gi], pred_events[pi]
        gdur = max(0.0, float(g["offset_s"]) - float(g["onset_s"]))
        doff = float(p["offset_s"]) - float(g["offset_s"])
        errs_ms.append(doff * 1000.0)
        if abs(doff) <= max(off_tol_min_s, off_tol_frac * gdur) + 1e-9:
            ok_cnt += 1
    n_m = len(errs_ms)
    if n_m == 0:
        return {"n_matched": 0, "n_off_ok": 0, "off_given_on": None, "signed_med_ms": None, "abs_med_ms": None}
    arr = np.asarray(errs_ms, dtype=np.float64)
    return {
        "n_matched": n_m,
        "n_off_ok": ok_cnt,
        "off_given_on": round(ok_cnt / float(n_m), 4),
        "signed_med_ms": round(float(np.median(arr)), 2),
        "abs_med_ms": round(float(np.median(np.abs(arr))), 2),
    }


def _onset_agnostic_offsets(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    off_tol_min_s: float = 0.050,
    off_tol_frac: float = 0.20,
) -> Dict[str, Any]:
    """Same-pitch 1-to-1 match requiring `overlap > 0` and `|dt_off| <= tol_off` (no onset gate)."""
    pairs: List[Tuple[float, int, int, float]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon, goff = int(g["pitch_midi"]), float(g["onset_s"]), float(g["offset_s"])
        tol = max(off_tol_min_s, off_tol_frac * max(0.0, goff - gon))
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            pon, poff = float(p["onset_s"]), float(p["offset_s"])
            if min(goff, poff) <= max(gon, pon):
                continue
            doff = poff - goff
            if abs(doff) <= tol + 1e-9:
                pairs.append((abs(doff), gi, pi, doff * 1000.0))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    errs_ms: List[float] = []
    for _, gi, pi, ems in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            errs_ms.append(ems)
    tp = len(errs_ms)
    prec = tp / max(len(pred_events), 1) if pred_events else 0.0
    rec = tp / max(len(gt_notes), 1) if gt_notes else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    arr = np.asarray(errs_ms, dtype=np.float64) if errs_ms else np.zeros(0)
    return {
        "tp": tp,
        "f1": round(f1, 4),
        "signed_med_ms": round(float(np.median(arr)), 2) if tp > 0 else None,
        "abs_med_ms": round(float(np.median(np.abs(arr))), 2) if tp > 0 else None,
    }


def _decompose_ctrl_fps_g06(
    gt: Sequence[Dict[str, Any]],
    ev: Sequence[Dict[str, Any]],
    tol_s: float = 0.050,
) -> Dict[str, int]:
    """`E83-G4`: exact partition `oct_fp + fifth_twelfth_fp + other_fp + same_pitch_unmatched_fp == fp_ev`."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(ev):
            if int(p["pitch_midi"]) == gp:
                d = abs(float(p["onset_s"]) - gon)
                if d <= tol_s + 1e-9:
                    pairs.append((d, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    gt_p = {int(n["pitch_midi"]) for n in gt}
    oct_fp = fifth_fp = other_fp = same_p_fp = 0
    for pi, e in enumerate(ev):
        if pi in up:
            continue
        p = int(e["pitch_midi"])
        if p in gt_p:
            same_p_fp += 1
        elif any((p - g) in (-24, -12, 12, 24) for g in gt_p):
            oct_fp += 1
        elif any((p - g) in (-19, -7, 7, 19, 31) for g in gt_p):
            fifth_fp += 1
        else:
            other_fp += 1
    fp_ev = len(ev) - len(up)
    assert oct_fp + fifth_fp + other_fp + same_p_fp == fp_ev, "E83-G4 FP partition mismatch!"
    return {
        "tp_ev": len(up),
        "fp_ev": fp_ev,
        "oct_fp": oct_fp,
        "fifth_twelfth_fp": fifth_fp,
        "same_pitch_unmatched_fp": same_p_fp,
        "other_fp": other_fp,
    }


def _is_deg_1x1_contingency(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.060) -> Tuple[bool, int]:
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                d = abs(float(p["onset_s"]) - gon)
                if d <= tol_s + 1e-9:
                    pairs.append((d, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    gt_trks: Set[str] = set()
    pr_trks: Set[str] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
            gt_trks.add(str(gt_notes[gi].get("track_id", 0)))
            pr_trks.add(str(pred_events[pi].get("track_id", "track_1")))
    tp = len(up)
    is_deg = (tp == 0) or (len(gt_trks) <= 1 and len(pr_trks) <= 1)
    return is_deg, tp


def _duration_and_collision_counts(
    gt_snd: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    tol_s: float = 0.050,
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """Greedy nearest-`|dt|` matching; onset-active collisions (`run_g06_s0_funnel.py:L1467`, incl. same-track)."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_snd):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                d = abs(float(p["onset_s"]) - gon)
                if d <= tol_s + 1e-9:
                    pairs.append((d, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    dur_bins = {"le100": [0, 0], "100_250": [0, 0], "250_600": [0, 0], "gt600": [0, 0]}
    col_bins = {k: [0, 0] for k in ("none", "0", "-12", "-19", "-24", "-7", "+7", "+12", "+19", "+24", "upper_shadow", "lower_only")}
    spans = [(float(g["onset_s"]), float(g["offset_s"]), int(g["pitch_midi"])) for g in gt_snd]
    for gi, (gon, goff, gp) in enumerate(spans):
        hit = 1 if gi in ug else 0
        dms = max(0.0, goff - gon) * 1000.0
        dk = "le100" if dms <= 100.0 else ("100_250" if dms <= 250.0 else ("250_600" if dms <= 600.0 else "gt600"))
        dur_bins[dk][0] += hit
        dur_bins[dk][1] += 1
        diffs: Set[int] = set()
        for mi, (mon, moff, mp_k) in enumerate(spans):
            if mi == gi:
                continue
            if mon <= gon + 0.015 and moff > gon + 0.010:
                d = mp_k - gp
                if d in (0, -12, -19, -24, -7, 7, 12, 19, 24):
                    diffs.add(d)
        if not diffs:
            col_bins["none"][0] += hit
            col_bins["none"][1] += 1
        for d in diffs:
            sk = f"+{d}" if d > 0 else str(d)
            col_bins[sk][0] += hit
            col_bins[sk][1] += 1
        has_up = bool(diffs & {-12, -19, -24})
        has_lo = bool(diffs & {12, 19, 24})
        if has_up:
            col_bins["upper_shadow"][0] += hit
            col_bins["upper_shadow"][1] += 1
        elif has_lo:
            col_bins["lower_only"][0] += hit
            col_bins["lower_only"][1] += 1
    return dur_bins, col_bins


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def _paired_stats_g06(
    a_4dp: Sequence[float],
    b_4dp: Sequence[float],
    ev_g05: Any,
    rng_seed: int = BOOT_SEED,
    n_boot: int = BOOT_B,
) -> Dict[str, Any]:
    out = dict(ev_g05._paired_stats_g05(a_4dp, b_4dp, rng_seed=rng_seed, n_boot=n_boot))
    d = np.round(np.asarray(a_4dp, dtype=np.float64) - np.asarray(b_4dp, dtype=np.float64), 12) + 0.0
    n = len(d)
    if n >= 2:
        loo = [float(np.mean(np.delete(d, i))) for i in range(n)]
        out["loo_med_diff"] = round(float(np.median(loo)), 4)
        out["trimmed10_mean_diff"] = round(float(stats.trim_mean(d, 0.10)), 4)
    else:
        out["loo_med_diff"] = out["mean_diff_4dp"]
        out["trimmed10_mean_diff"] = out["mean_diff_4dp"]
    st = out["sign_test"]
    out["wtl"] = f"{st['w']}/{st['t']}/{st['l']}"
    return out


# ---------------------------------------------------------------------------
# TB Item Scoring, Aggregation & Slices (`47` slices)
# ---------------------------------------------------------------------------
def _extract_track_attack_lags_s(am: Dict[str, Any]) -> Dict[str, float]:
    """Read `t["quality"]["median_attack_lag_ms"] / r_speed` (matching `run_g06_s0_funnel.py:L1394-1402`)."""
    r_speed = float(am.get("r_speed", 1.0) or 1.0)
    if not (math.isfinite(r_speed) and r_speed > 0.0):
        r_speed = 1.0
    trk_lag: Dict[str, float] = {}
    for t in am.get("tracks", []):
        tid = str(t.get("track_id", ""))
        q = t.get("quality", {}) if isinstance(t.get("quality"), dict) else {}
        if q.get("atk_is_default_999"):
            continue
        if int(q.get("n_atk_obs", 1) or 0) <= 0:
            continue
        av = q.get("median_attack_lag_ms")
        if av is None and t.get("attack_lag_ms") is not None:
            av = t.get("attack_lag_ms")
        if av is not None and math.isfinite(float(av)) and float(av) < 900.0:
            trk_lag[tid] = (float(av) / r_speed) / 1000.0
    return trk_lag


def _compute_m50_snd_clock(
    am: Dict[str, Any],
    gt_snd: Sequence[Dict[str, Any]],
    ev_pri: Sequence[Dict[str, Any]],
    match_fn: Any,
) -> Tuple[Optional[float], int]:
    trk_lag = _extract_track_attack_lags_s(am)
    if not trk_lag:
        return None, 0
    gt_clk: List[Dict[str, Any]] = []
    for n in gt_snd:
        lag = trk_lag.get(str(n.get("track_id", "")), 0.0)
        on_s = float(n["onset_s"]) + lag
        off_s = max(float(n["offset_s"]), on_s + 0.02)
        gt_clk.append({**n, "onset_s": on_s, "offset_s": off_s})
    return round(float(match_fn(gt_clk, ev_pri, 0.050, False)["f1"]), 4), len(trk_lag)


def _score_tb_item_g06(
    eid: str, am: Dict[str, Any], gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]],
    g100: np.ndarray, dg: Dict[str, Any], ev_g05: Any, ev_g04: Any, ev_g03: Any, ev_g02: Any, ev_s2: Any, b1_m: Any,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, int]]]:
    ev_pri, n_sub_hits, n_sub_unm = _filter_sub_a0_for_primary(gt, ev, tol_s=0.050)
    row, sc_cnt = ev_g05._score_tb_item_g05(eid, am, gt, ev_pri, g100, dg, ev_g04, ev_g03, ev_g02, ev_s2, b1_m)
    gt_snd = _notes_variant_g06(gt, "snd", allow_sub_a0=False)
    gt_dbl = _notes_variant_g06(gt, "snd_dbl", allow_sub_a0=True)
    has_sub_ev = any(int(e["pitch_midi"]) < 21 for e in ev)
    if has_sub_ev:
        for t_ms, t_s in ((100, 0.100), (150, 0.150), (200, 0.200), (250, 0.250)):
            ev_t, _, _ = _filter_sub_a0_for_primary(gt, ev, tol_s=t_s)
            row[f"m{t_ms}_snd"] = round(float(ev_g02.match_mirex_events(gt_snd, ev_t, t_s, False)["f1"]), 4)
        ev_100, _, _ = _filter_sub_a0_for_primary(gt, ev, tol_s=0.100)
        row["off100_snd"] = round(float(ev_g05._match_off_tol(gt_snd, ev_100, 0.100, 0.100, 0.20)["f1"]), 4)
    else:
        ev_100 = ev_pri
    g100_97_pri = _events_to_grid100_97(ev_pri, float(am["duration_s"]))
    row["fr100_snd_97"] = round(float(_score_frame_grid_100ms_97(g100_97_pri, gt_snd, hop_s=0.10)["frame_f1"]), 4)
    m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
    row["m50_snd_dbl"] = round(float(m50_d["f1"]), 4)
    row["n_sub_a0_shadow_hits"] = int(n_sub_hits)
    row["n_sub_a0_unmatched_fp"] = int(n_sub_unm)
    row["env"] = am.get("env")
    row["median_ioi_ms"] = am.get("median_ioi_ms")

    # Sound-clock `m50_snd_clock` (per-track `quality.median_attack_lag_ms / r_speed`)
    m50_clk, n_trk_obs = _compute_m50_snd_clock(am, gt_snd, ev_pri, ev_g02.match_mirex_events)
    row["m50_snd_clock"] = m50_clk
    row["m50_snd_clock_n_trk_obs"] = int(n_trk_obs)

    # Onset-conditioned & onset-agnostic offsets (`G06 §8.2`)
    oc50 = _onset_conditioned_offsets(gt_snd, ev_pri, 0.050, 0.050, 0.20)
    oc100 = _onset_conditioned_offsets(gt_snd, ev_100, 0.100, 0.100, 0.20)
    oa50 = _onset_agnostic_offsets(gt_snd, ev_pri, 0.050, 0.20)
    row["off50_given_on"] = oc50["off_given_on"]
    row["off50_err_signed_med_ms"] = oc50["signed_med_ms"]
    row["off50_err_abs_med_ms"] = oc50["abs_med_ms"]
    row["off50_n_matched"] = oc50["n_matched"]
    row["off100_given_on"] = oc100["off_given_on"]
    row["off100_err_signed_med_ms"] = oc100["signed_med_ms"]
    row["off100_err_abs_med_ms"] = oc100["abs_med_ms"]
    row["off100_n_matched"] = oc100["n_matched"]
    row["off50_agnostic_f1"] = oa50["f1"]
    row["off50_agnostic_signed_med_ms"] = oa50["signed_med_ms"]

    # Degenerate 1x1 ARI exclusion
    is_deg, _ = _is_deg_1x1_contingency(gt_snd, ev_pri, tol_s=0.060)
    row["is_deg_1x1"] = bool(is_deg)

    # Duration & signed interval-collision counts (`D-E085-4(g)`)
    db, cb = _duration_and_collision_counts(gt_snd, ev_pri, tol_s=0.050)
    row["dur_counts"] = db
    row["col_counts"] = cb
    return row, sc_cnt


def _agg_tb_slice_g06(
    rows: Sequence[Dict[str, Any]],
    ora_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_map: Optional[Dict[str, Dict[str, Any]]],
    ev_g05: Any,
    ev_g04: Any,
) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out = dict(ev_g05._agg_tb_slice_g05(rows, ora_map, mr2_map, ev_g04))
    n = len(rows)

    def _m(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    def _med(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.median(vs)), 2) if vs else None

    tp50 = int(sum(int(r["m50_snd_tp"]) for r in rows))
    n_gt = int(sum(int(r["n_gt"]) for r in rows))
    n_pr = int(sum(int(r["n_pred"]) for r in rows))
    mr = tp50 / max(n_gt, 1)
    mp_v = tp50 / max(n_pr, 1)
    out["total_tp50_snd"] = tp50
    out["total_gt"] = n_gt
    out["total_pred"] = n_pr
    out["micro_r_snd"] = round(mr, 4)
    out["micro_p_snd"] = round(mp_v, 4)
    out["micro_f1_snd"] = round(2.0 * mr * mp_v / (mr + mp_v), 4) if (mr + mp_v) > 0 else 0.0
    out["m50_snd_clock"] = _m("m50_snd_clock")
    out["off50_given_on"] = _m("off50_given_on")
    out["off100_given_on"] = _m("off100_given_on")
    out["off50_err_signed_med_ms"] = _med("off50_err_signed_med_ms")
    out["off50_err_abs_med_ms"] = _med("off50_err_abs_med_ms")
    out["off100_err_signed_med_ms"] = _med("off100_err_signed_med_ms")
    out["off100_err_abs_med_ms"] = _med("off100_err_abs_med_ms")
    out["off50_agnostic_f1"] = _m("off50_agnostic_f1")
    out["off50_agnostic_signed_med_ms"] = _med("off50_agnostic_signed_med_ms")
    out["n_sub_a0_shadow_hits"] = int(sum(int(r.get("n_sub_a0_shadow_hits", 0)) for r in rows))
    out["n_sub_a0_unmatched_fp"] = int(sum(int(r.get("n_sub_a0_unmatched_fp", 0)) for r in rows))

    # Degenerate 1x1 excluded ARI
    non_deg = [r for r in rows if (not r.get("is_deg_1x1", False)) and r.get("ari_snd") is not None]
    out["deg_ari_excl_n"] = len(non_deg)
    out["deg_ari_excl"] = round(float(np.mean([float(r["ari_snd"]) for r in non_deg])), 4) if non_deg else None

    # Exact-k Clopper-Pearson & k_hat histogram
    ek_n = int(sum(int(r["exact_k"]) for r in rows))
    out["exact_k_n"] = ek_n
    if n <= 36:
        lo, hi = _clopper_pearson(ek_n, n)
        out["exact_k_cp95"] = [lo, hi]
    kh = collections.Counter(int(r["k_hat"]) for r in rows)
    out["k_hat_hist"] = {str(k): int(v) for k, v in sorted(kh.items())}

    # Non-floor-censored off50 count
    out["off50_nonzero_n"] = int(sum(1 for r in rows if float(r.get("off50_snd", 0.0)) > 0.0))

    # Pooled & within-mix duration strata (`D-E085-4(g)`)
    d_tot = {k: [0, 0] for k in ("le100", "100_250", "250_600", "gt600")}
    wm_diffs: List[float] = []
    for r in rows:
        dc = r.get("dur_counts", {})
        for k in d_tot:
            if k in dc:
                d_tot[k][0] += int(dc[k][0])
                d_tot[k][1] += int(dc[k][1])
        if dc.get("le100", [0, 0])[1] >= 5 and dc.get("gt600", [0, 0])[1] >= 5:
            wm_diffs.append(dc["gt600"][0] / dc["gt600"][1] - dc["le100"][0] / dc["le100"][1])
    out["dur_strata_rec"] = {k: {"tp": v[0], "n": v[1], "rec": round(v[0] / v[1], 4) if v[1] > 0 else None} for k, v in d_tot.items()}
    out["dur_within_mix_gt600_minus_le100"] = {"m": len(wm_diffs), "mean": round(float(np.mean(wm_diffs)), 4) if wm_diffs else None}

    # Signed interval-collision recall
    c_tot = {k: [0, 0] for k in ("none", "0", "-12", "-19", "-24", "-7", "+7", "+12", "+19", "+24", "upper_shadow", "lower_only")}
    for r in rows:
        cc = r.get("col_counts", {})
        for k in c_tot:
            if k in cc:
                c_tot[k][0] += int(cc[k][0])
                c_tot[k][1] += int(cc[k][1])
    out["collision_rec"] = {k: {"tp": v[0], "n": v[1], "rec": round(v[0] / v[1], 4) if v[1] > 0 else None} for k, v in c_tot.items()}
    return out


def _build_tb_slices_g06(
    rows: Sequence[Dict[str, Any]],
    ora_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_map: Optional[Dict[str, Dict[str, Any]]],
    ev_g05: Any,
    ev_g04: Any,
    all_key: str = "all_18",
) -> Dict[str, Any]:
    """Exact `47` `G06` slices (extends `G05` with `arch_7`, `non_faithful`, `tight_pan_{3,4}trk`, `n_sfz_gt0`, `C_S/C_L/Sl_L`, `ioi_*`)."""
    def _a(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return _agg_tb_slice_g06(sub, ora_map, mr2_map, ev_g05, ev_g04)

    sl: Dict[str, Any] = {
        all_key: _a(rows),
        "native_s0": _a([r for r in rows if r["is_native_s0"]]),
        "varispeed_s_ne0": _a([r for r in rows if not r["is_native_s0"]]),
        "vs_neg": _a([r for r in rows if int(r["shift_semis"]) < 0]),
        "vs_pos": _a([r for r in rows if int(r["shift_semis"]) > 0]),
        "faithful_mixes": _a([r for r in rows if r["is_faithful_mix"]]),
        "non_faithful": _a([r for r in rows if not r["is_faithful_mix"]]),
        "n_sfz_gt0": _a([r for r in rows if int(r.get("n_sfz_tracks", 0)) > 0]),
        "wide_pan": _a([r for r in rows if not r["is_tight_pan"]]),
        "tight_pan": _a([r for r in rows if r["is_tight_pan"]]),
        "tight_pan_3trk": _a([r for r in rows if r["is_tight_pan"] and int(r["n_tracks"]) == 3]),
        "tight_pan_4trk": _a([r for r in rows if r["is_tight_pan"] and int(r["n_tracks"]) == 4]),
        "tight_pan_nat": _a([r for r in rows if r["is_tight_pan"] and r["is_native_s0"]]),
        "tight_pan_vs": _a([r for r in rows if r["is_tight_pan"] and not r["is_native_s0"]]),
        "short_med_rel_T": _a([r for r in rows if r.get("is_short_med_release") is True]),
        "short_med_rel_F": _a([r for r in rows if r.get("is_short_med_release") is False]),
        "crisp_rel80_T": _a([r for r in rows if r.get("is_crisp_release") is True]),
        "crisp_rel80_F": _a([r for r in rows if r.get("is_crisp_release") is False]),
        "crisp_atk_T": _a([r for r in rows if r.get("is_crisp_attack") is True]),
        "crisp_atk_F": _a([r for r in rows if r.get("is_crisp_attack") is False]),
        "nat_x_short_T": _a([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is True]),
        "nat_x_short_F": _a([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is False]),
        "vs_x_short_T": _a([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is True]),
        "vs_x_short_F": _a([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is False]),
        "2trk": _a([r for r in rows if int(r["n_tracks"]) == 2]),
        "3trk": _a([r for r in rows if int(r["n_tracks"]) == 3]),
        "4trk": _a([r for r in rows if int(r["n_tracks"]) == 4]),
    }
    for arch in range(1, 8):
        sl[f"arch_{arch}"] = _a([r for r in rows if int(r["archetype"]) == arch])
    sl["atk_C_rel_S"] = _a([r for r in rows if r.get("is_crisp_attack") is True and r.get("is_short_med_release") is True])
    sl["atk_C_rel_L"] = _a([r for r in rows if r.get("is_crisp_attack") is True and r.get("is_short_med_release") is False])
    sl["atk_Sl_rel_S"] = _a([r for r in rows if r.get("is_crisp_attack") is False and r.get("is_short_med_release") is True])
    sl["atk_Sl_rel_L"] = _a([r for r in rows if r.get("is_crisp_attack") is False and r.get("is_short_med_release") is False])
    sl["arch_1345"] = _a([r for r in rows if int(r["archetype"]) in (1, 3, 4, 5)])
    sl["arch_26"] = _a([r for r in rows if int(r["archetype"]) in (2, 6)])
    sl["arch_1345_no_sfz"] = _a([r for r in rows if int(r["archetype"]) in (1, 3, 4, 5) and int(r.get("n_sfz_tracks", 0)) == 0])
    sl["ioi_fast_le150"] = _a([r for r in rows if r.get("median_ioi_ms") is not None and float(r["median_ioi_ms"]) <= 150.0])
    sl["ioi_med_150_350"] = _a([r for r in rows if r.get("median_ioi_ms") is not None and 150.0 < float(r["median_ioi_ms"]) <= 350.0])
    sl["ioi_slow_gt350"] = _a([r for r in rows if r.get("median_ioi_ms") is not None and float(r["median_ioi_ms"]) > 350.0])
    sl["env_C_S"] = _a([r for r in rows if r.get("env") == "C_S"])
    sl["env_C_L"] = _a([r for r in rows if r.get("env") == "C_L"])
    sl["env_Sl_L"] = _a([r for r in rows if r.get("env") == "Sl_L"])
    assert len(sl) == 47, f"Expected 47 G06 slices, got {len(sl)}"
    return sl


# ---------------------------------------------------------------------------
# Worker & Stream Collector
# ---------------------------------------------------------------------------
def _worker_fn(
    wid: int,
    branch_dir: str,
    cal_pack: Dict[str, Any],
    run_passes: Sequence[str],
    run_minrun: bool,
    share_fe: bool,
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        install_audit_guard(f"G06_DEV_W{wid}", allow_public_receipts=False)
        assert __debug__, "Worker MUST NOT run with -O!"
        t_init = time.perf_counter()
        br = Path(branch_dir)
        obs_g5s3 = load_mod("g05_s3_obs_g6w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", EXPECTED_SHAS["G05_S3"])
        ev_g05 = load_mod("eval_g05_dev_g6w", br / "benchmarks/G05/eval_g05_dev.py", EXPECTED_SHAS["eval_g05_dev"])
        ev_g04 = load_mod("eval_g04_dev_g6w", br / "benchmarks/G04/eval_g04_dev.py", EXPECTED_SHAS["eval_g04_dev"])
        par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1, s1b, s3a, s3b = par["b1"], par["s1b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2, g04_s3 = par["g03_s1"], par["g03_s2"], par["g04_s2"], par["g04_s3"]
        s1_par = {"b1": b1, "s3a": s3a}
        s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}

        f3_frame_cfg = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        cfg_b2 = g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
        cfg_na = g03_s2.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
        cfg_fr = g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
        b3_s3b, b3_g4, b3_s2, b3_s3 = build_and_assert_b3_cfgs(g04_s3, s3_par)
        up6, cfg_s2b, cfg_s3a = build_and_assert_g05s3_ref_cfgs(obs_g5s3, par)
        u_s3b, u_g4, u_s2, u_s3, u_s1, u_s2g = up6

        bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
        bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
        bank48_s3 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441_s3 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48_b1, cal441_b1 = cal_pack["cal48_b1"], cal_pack["cal441_b1"]
        cal48_g3, cal441_g3 = cal_pack["cal48_g3"], cal_pack["cal441_g3"]
        cal48_g4, cal441_g4 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        N_B = int(b1.N_B)
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()

        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"])
            ap = Path(it["audio_abs"])
            sr = int(it["sr"])
            scale = float(it["scale"])
            if ap.suffix.lower() == ".npy":
                w_raw = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
                wav = (np.stack([w_raw, w_raw], axis=1) if w_raw.ndim == 1 else w_raw[:, :2]) * scale
            else:
                with ap.open("rb") as fh:
                    w_raw, sr_in = sf.read(fh, dtype="float64", always_2d=True)
                assert int(sr_in) == sr
                wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale

            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
            bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)
            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0, "skip_flags": skip_flags, "opaque_idx": int(it["opaque_idx"])}
            need_cluster = not it["suite"].endswith("_SW")

            if skip_flags["empty_wav"] or skip_flags["wav_too_short"]:
                out_q.put(("ITEM", wid, key, rec))
                continue

            if "b1" in run_passes:
                t0 = time.perf_counter()
                ev_b1, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
                rec["events"]["arm1_b1"] = _strip_events(ev_b1)
                rec["wall_s"]["b1"] = round(time.perf_counter() - t0, 2)

            need_fe = any(p in run_passes for p in ("b2_c1v2", "b2_no_async", "f3_frame", "b3", "s2b_ref", "s3a_ref"))
            fe = fe10 = None
            if need_fe and share_fe:
                fe = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                fe10 = s3b.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)

            for pkey, aid, cfg in (("b2_c1v2", "arm2_b2_c1v2_d15", cfg_b2), ("b2_no_async", "arm2_b2_no_async_d15", cfg_na), ("f3_frame", "arm3_g3s2_f3_frame_d15", cfg_fr)):
                if pkey not in run_passes:
                    continue
                t0 = time.perf_counter()
                ev_x, _, dg_x = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg, parents=s3_par, fe_in=fe, fe10_in=fe10, return_grid=False)
                if need_cluster:
                    cl, inv = g03_s2.cluster_events_s2b(wav, ev_x, bs3, cg3, s3_par, fe=fe, variants=("D15",))
                    rec["events"][aid] = _strip_events(cl["D15"])
                    rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                else:
                    rec["events"][aid] = _strip_events(ev_x)
                rec["diag"][aid] = {"proxy": _int_only(dg_x.get("proxy", {}))}
                rec["wall_s"][pkey] = round(time.perf_counter() - t0, 2)

            if "b3" in run_passes:
                t0 = time.perf_counter()
                ev_b3, _, dg_b3 = g04_s3.run_g04s3_track(
                    wav, bs3, cg4, s2_cfg=b3_s2, s3b_cfg=b3_s3b, g4_cfg=b3_g4, s3_cfg=b3_s3,
                    parents=s3_par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=None, nmf_model_in=None,
                )
                assert int(dg_b3["proxy"].get("n_proxy_cache_hits", 0)) == 0
                if need_cluster:
                    cl, inv = g04_s2.cluster_events_s2b(wav, ev_b3, bs3, cg4, s3_par, fe=fe, variants=("D15",))
                    rec["events"]["arm5_g04_s3b_b2_b1_d15"] = _strip_events(cl["D15"])
                    rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                else:
                    rec["events"]["arm5_g04_s3b_b2_b1_d15"] = _strip_events(ev_b3)
                rec["diag"]["arm5_g04_s3b_b2_b1_d15"] = {
                    "proxy": _int_only(dg_b3.get("proxy", {})),
                    "tracker": _int_only(dg_b3.get("tracker", {})),
                    "causality": str(dg_b3.get("causality", "")),
                }
                rec["wall_s"]["b3"] = round(time.perf_counter() - t0, 2)

            for pkey, aid, gcfg, exp_c in (
                ("s2b_ref", "arm6_s2b_a1a_a2b_postd15", cfg_s2b, "frame-local-f3kron+env-bt+hinge-off-post-d15"),
                ("s3a_ref", "arm7_g05_s3a_b1_flux_eo", cfg_s3a, "frame-local-f3kron+env-bt+hinge-off-post-d15+bloom-la187ms"),
            ):
                if pkey not in run_passes:
                    continue
                t0 = time.perf_counter()
                ev_pre, _, dg_base = obs_g5s3.run_g05s3_track(
                    wav=wav, bank=bs3, cal=cg4, s2_cfg=u_s2, s3b_cfg=u_s3b, g4_cfg=u_g4, s3_cfg=u_s3,
                    s1_cfg=u_s1, s2_g05_cfg=u_s2g, s3_g05_cfg=gcfg,
                    parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=None,
                )
                assert int(dg_base.get("proxy", {}).get("n_proxy_cache_hits", 0)) == 0
                if need_cluster:
                    ev_cl, inv, _ = obs_g5s3.cluster_events_g05s3(wav, ev_pre, bs3, cg4, gcfg, par, fe=fe, feats_in=None)
                    rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                else:
                    ev_cl = ev_pre
                dg_fin = copy.deepcopy(dg_base)
                ev_fin = _strip_events(obs_g5s3.apply_post_d15_hinge_g05s3(ev_cl, dg_fin, par))
                assert not dg_fin["tracker"].get("_post_d15_pending", False), f"_post_d15_pending on {aid} {key}"
                caus = str(dg_base.get("causality", ""))
                assert caus == exp_c, f"causality mismatch on {aid}: {caus!r} != {exp_c!r}"
                rec["events"][aid] = ev_fin
                rec["diag"][aid] = {
                    "proxy": _int_only(dg_base.get("proxy", {})),
                    "tracker": _int_only(dg_fin.get("tracker", {})),
                    "causality": caus,
                    "ref_only": True,
                }
                rec["wall_s"][pkey] = round(time.perf_counter() - t0, 2)
            del fe, fe10

            clusters = it.get("clusters")
            if clusters is not None:
                t0 = time.perf_counter()
                frs_b1 = ev_g04._extract_oracle_frames(wav, sr, clusters, bb1)
                frs_s3 = ev_g04._extract_oracle_frames(wav, sr, clusters, bs3)
                dt = np.float64 if key in ("G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate") else np.float32
                sc_b1 = np.zeros((len(clusters), 88), dtype=dt)
                sc_c1 = np.zeros((len(clusters), 88), dtype=dt)
                sc_f3 = np.zeros((len(clusters), 88), dtype=dt)
                sc_sk = np.zeros((len(clusters), 88), dtype=dt)
                for ci in range(len(clusters)):
                    fb, fs = frs_b1[ci], frs_s3[ci]
                    _, sb, _ = b1.infer_frame_s3a(fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1, h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"])
                    _, s1c, _ = s3a.infer_frame_g02s3a(fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"], cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"])
                    _, sf3, _ = g03_s1.infer_frame_g03s1(fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3, cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"], n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False)
                    _, ssk, _ = g04_s3.infer_frame_g04s3(fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg4, s2_cfg=b3_s2, f3_cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"], n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s3_par, return_meta=False, extra_cands=None, async_novelty=None)
                    sc_b1[ci], sc_c1[ci], sc_f3[ci], sc_sk[ci] = sb.astype(dt), s1c.astype(dt), sf3.astype(dt), ssk.astype(dt)
                rec["sc_b1"], rec["sc_c1"], rec["sc_f3"], rec["sc_sk"] = sc_b1, sc_c1, sc_f3, sc_sk
                if run_minrun and it.get("want_minrun") and len(clusters) > 0:
                    mb1, mc1, mf3, msk = ev_g05._eval_minrun_oracle_mats_4(
                        wav, sr, clusters, bb1, cb1, bs3, cg3, cg4,
                        b1, s3a, g03_s1, g04_s3, f3_frame_cfg, b3_s2, s1_par, s3_par,
                    )
                    rec["mr_b1"], rec["mr_c1"], rec["mr_f3"], rec["mr_sk"] = mb1, mc1, mf3, msk
                rec["wall_s"]["oracle"] = round(time.perf_counter() - t0, 2)

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance delta on {key}: {rec['f1_inv_delta']}"
            del wav
            out_q.put(("ITEM", wid, key, rec))
            if it["is_long"]:
                print(f"  [W{wid:02d}] {key} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _collect_stream(
    procs: Sequence[Any],
    out_q: Any,
    timeout_s: float,
    n_items: int,
    prog_p: Path,
    t_start: float,
) -> Tuple[Dict[str, Dict[str, Any]], List[float], Dict[int, float]]:
    raw: Dict[str, Dict[str, Any]] = {}
    inits: List[float] = []
    wt: Dict[int, float] = {}
    done: Set[int] = set()
    nw = len(procs)
    deadline = time.perf_counter() + timeout_s
    last_hb = 0.0
    try:
        while len(done) < nw:
            now = time.perf_counter()
            if now > deadline:
                raise TimeoutError(f"Workers timed out after {timeout_s}s; done={len(done)}/{nw}")
            try:
                msg = out_q.get(timeout=min(15.0, max(0.5, deadline - now)))
            except queue.Empty:
                for wid, p in enumerate(procs):
                    if wid not in done and not p.is_alive():
                        raise RuntimeError(f"Worker {wid} died unexpectedly exitcode={p.exitcode}")
                if time.perf_counter() - last_hb >= 30.0:
                    _write_progress_atomic(prog_p, "eval", len(raw), n_items, nw - len(done), t_start, None)
                    last_hb = time.perf_counter()
                continue
            tag = msg[0]
            if tag == "ITEM":
                _, _, key, rec = msg
                raw[key] = rec
                now_i = time.perf_counter()
                if now_i - last_hb >= 2.0 or len(raw) >= n_items:
                    _write_progress_atomic(prog_p, "eval", len(raw), n_items, nw - len(done), t_start, rec.get("opaque_idx"))
                    last_hb = now_i
            elif tag == "DONE":
                _, wid, init_s, w_s = msg
                done.add(int(wid))
                inits.append(float(init_s))
                wt[int(wid)] = float(w_s)
            elif tag == "ERR":
                _, wid, tb = msg
                raise RuntimeError(f"Worker {wid} failed:\n{tb}")
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
        return raw, inits, wt
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)


# ---------------------------------------------------------------------------
# Catalog & Arm Scoring
# ---------------------------------------------------------------------------
def _build_catalog_g06(
    br: Path, root: Path, helpers: Any, ev_g05: Any, ev_g04: Any, include_shield: bool, include_sweep: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Path]]:
    items: List[Dict[str, Any]] = []
    meta_store: Dict[str, Any] = {}
    mpaths: Dict[str, Path] = {}

    # 1. G06 Tier B dev (18)
    g6b_dir = br / "benchmarks/G06/tier_b_dev"
    g6b_mp = g6b_dir / "manifest.json"
    mpaths["g06_tb_dev_manifest"] = g6b_mp
    mb6 = json.loads(g6b_mp.read_text(encoding="utf-8"))
    assert mb6.get("split") == "dev"
    for hdr in mb6["arrangements"]:
        slug, aid = str(hdr["slug"]), str(hdr["arrangement_id"])
        am = json.loads((g6b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        assert am.get("split") == "dev"
        gt = list(am["notes"])
        cl = ev_g04._clusters_from_notes(gt, 0.015)
        key = f"G06_TB::{aid}"
        items.append({
            "key": key, "suite": "G06_TB", "eid": aid, "sr": int(am["native_sr"]),
            "dur_s": float(am["duration_s"]), "scale": FS_WAV,
            "audio_abs": str((g6b_dir / am["audio_relpath"]).resolve()),
            "is_long": True, "clusters": cl, "want_minrun": True,
        })
        meta_store[key] = {"gt": gt, "am": am, "clusters": cl}
    n_g6b = sum(1 for x in items if x["suite"] == "G06_TB")
    assert n_g6b in (18, 12), f"Expected 18 (or 12 tier-1/2) G06 TB dev mixes, got {n_g6b}"

    # 2. G06 Tier A dev (77)
    g6a_dir = br / "benchmarks/G06/tier_a_dev"
    g6a_mp = g6a_dir / "manifest.json"
    mpaths["g06_ta_dev_manifest"] = g6a_mp
    ma6 = json.loads(g6a_mp.read_text(encoding="utf-8"))
    assert ma6.get("split") == "dev"
    for rec in ma6["records"]:
        eid = str(rec["excerpt_id"])
        gt = list(rec["notes"])
        cl = ev_g04._clusters_from_notes(gt, 0.008)
        key = f"G06_TA::{eid}"
        items.append({
            "key": key, "suite": "G06_TA", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
            "dur_s": float(rec["duration_s"]), "scale": 1.0,
            "audio_abs": str((g6a_dir / rec["audio_relpath"]).resolve()),
            "is_long": False, "clusters": cl, "want_minrun": False,
        })
        meta_store[key] = {"gt": gt, "rec": rec, "rest": list(rec.get("rest_windows_s", [])), "clusters": cl}
    g6_ta_recs = [meta_store[x["key"]]["rec"] for x in items if x["suite"] == "G06_TA"]
    assert len(g6_ta_recs) == 77, f"Expected 77 G06 TA dev excerpts, got {len(g6_ta_recs)}"
    ctrl_prefs = {"_".join(r["excerpt_id"].split("_")[:2]) for r in g6_ta_recs if r.get("is_control")}
    assert sum(1 for r in g6_ta_recs if r.get("is_control")) == 31 and ctrl_prefs == REQUIRED_CONTROL_PREFIXES_31

    # 3. G06 dev reverb sweep (72)
    if include_sweep:
        sw_dir = br / "benchmarks/G06/tier_a_dev_reverb_sweep"
        sw_mp = sw_dir / "manifest.json"
        mpaths["g06_sweep_manifest"] = sw_mp
        msw = json.loads(sw_mp.read_text(encoding="utf-8"))
        assert len(msw["records"]) == 72, f"Expected 72 G06 sweep records, got {len(msw['records'])}"
        for rec in msw["records"]:
            eid = str(rec["excerpt_id"])
            key = f"G06_SW::{eid}"
            items.append({
                "key": key, "suite": "G06_SW", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
                "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((sw_dir / rec["audio_relpath"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

    # 4. Optional G05..G01 dev shield (`42` prior TB mixes -> `60` total TB)
    if include_shield:
        sh_items, sh_meta, sh_mp = ev_g05._build_catalog_g05(br, root, helpers, ev_g04, include_shield=True, include_sweep=False)
        for it in sh_items:
            it["clusters"] = None
            it["want_minrun"] = False
            items.append(it)
        meta_store.update(sh_meta)
        mpaths.update(sh_mp)

    # Shuffled opaque indices (`E84-G9`, never raw LPT rank)
    rng = random.Random(20260619)
    idxs = list(range(len(items)))
    rng.shuffle(idxs)
    for it, oi in zip(items, idxs):
        it["opaque_idx"] = oi
    return items, meta_store, mpaths


def _score_arm_g06(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    ora_tb_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_tb_map: Optional[Dict[str, Dict[str, Any]]],
    cls_map: Dict[Tuple[str, int], str],
    mods: Dict[str, Any],
) -> Dict[str, Any]:
    ev_g05, ev_g04, ev_g03, ev_g02_s3b, ev_g02, ev_s2 = mods["ev_g05"], mods["ev_g04"], mods["ev_g03"], mods["ev_g02_s3b"], mods["ev_g02"], mods["ev_s2"]
    g03_s2, b1_m, s3b_m, helpers = mods["g03_s2"], mods["b1_m"], mods["s3b_m"], mods["helpers"]
    e2g = g03_s2.events_to_grid100

    g6_ta_rows: List[Dict[str, Any]] = []
    g6_tb_rows: List[Dict[str, Any]] = []
    g6_sw_rows: List[Dict[str, Any]] = []
    g6_sc_tot: Dict[str, List[int]] = {}
    tot_ov = tot_nonpos = tot_short = 0
    tot_hits = tot_calls = tot_adm = 0
    has_adm = False
    r06_shifts: Dict[str, Dict[str, int]] = {}
    bloom_pair: Dict[str, int] = {}

    for it in items:
        key, suite, eid, dur = it["key"], it["suite"], it["eid"], float(it["dur_s"])
        if not suite.startswith("G06_") or arm_id not in raw_res[key]["events"]:
            continue
        ev = raw_res[key]["events"][arm_id]
        dg = raw_res[key]["diag"].get(arm_id, {})
        tot_hits += int(dg.get("proxy", {}).get("n_proxy_cache_hits", 0))
        tot_calls += int(dg.get("proxy", {}).get("n_calls", 0))
        if "n_r4_s7b_admit" in dg.get("tracker", {}):
            has_adm = True
            tot_adm += int(dg["tracker"]["n_r4_s7b_admit"])
        ov, np_d, sh_d = ev_g04._same_pitch_overlaps_and_dur(ev)
        tot_ov += ov
        tot_nonpos += np_d
        tot_short += sh_d
        ev_88 = [e for e in ev if 21 <= int(e["pitch_midi"]) <= 108]
        g100 = e2g(ev_88, dur)
        g100_97 = _events_to_grid100_97(ev, dur)
        gt = meta_store[key]["gt"]

        if suite == "G06_TB":
            row, sc_cnt = _score_tb_item_g06(eid, meta_store[key]["am"], gt, ev, g100, dg, ev_g05, ev_g04, ev_g03, ev_g02, ev_s2, b1_m)
            if ora_tb_map and eid in ora_tb_map:
                row["ora_minus_m50_snd"] = round(float(ora_tb_map[eid]["snd"]["f1"]) - float(row["m50_snd"]), 4)
            g6_tb_rows.append(row)
            for sc, (tp, tot) in sc_cnt.items():
                box = g6_sc_tot.setdefault(sc, [0, 0])
                box[0] += tp
                box[1] += tot
        elif suite == "G06_TA":
            rec = meta_store[key]["rec"]
            is_m911 = (eid == "M9_11_sub_a0_bass")
            # Pass unfiltered `ev` so `k < 21` hallucinations are scored as FPs (0 sub-A0 shadows exist outside M9_11)
            ev_use = ev
            m50 = ev_g02.match_mirex_events(gt, ev_use, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev_use, 0.050, True)
            off100 = ev_g05._match_off_tol(gt, ev_use, 0.100, 0.100, 0.20)
            oc50 = _onset_conditioned_offsets(gt, ev_use, 0.050, 0.050, 0.20)
            gt_88 = [n for n in gt if 21 <= int(n["pitch_midi"]) <= 108]
            fr = b1_m._score_frame_grid_100ms(g100, gt_88, hop_s=0.10) if gt_88 else {"frame_f1": 0.0}
            det = ev_s2.score_track_detailed(gt, ev_use, tol_s=0.060)
            rfp, rtot, sub_rfp = _count_rest_97(g100_97, meta_store[key]["rest"])
            n_sub_fp = 0 if is_m911 else int(sum(1 for e in ev if int(e["pitch_midi"]) < 21))
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev_use))
                extra["fp_decomp"] = _decompose_ctrl_fps_g06(gt, ev_use)
            elif eid in ("R0_06_trap_clack_and_tremolo", "M8_07_ctrl_r0_06_multishift_p1", "M8_08_ctrl_r0_06_multishift_m2"):
                ce = int(sum(1 for e in ev_use if e["onset_s"] < 1.0))
                te = int(sum(1 for e in ev_use if e["onset_s"] >= 1.0))
                extra["clack_ev"] = ce
                extra["trem_ev"] = te
                r06_shifts[eid] = {"clack_ev": ce, "trem_ev": te}
            elif eid in ("M1_08_ctrl_2trk_mod_bed_only", "M7_10_ctrl_perc_bleed_sparse"):
                extra["fp_ev"] = int(m50["fp"])
                extra["fp_decomp"] = _decompose_ctrl_fps_g06(gt, ev_use)
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = {int(n["pitch_midi"]) for n in gt}
                extra["same_pitch_ev"] = int(sum(1 for e in ev_use if int(e["pitch_midi"]) in gt_p))
                extra["m50_tp"] = int(m50["tp"])
                extra["non_merge_ge5_tp"] = bool(extra["same_pitch_ev"] >= 5 and int(m50["tp"]) >= 5)
            elif eid in ("M8_06_ctrl_dry_fm_harm_bloom_no_oct", "M9_10_ctrl_wet_fm_bloom_no_oct", "M9_12_ctrl_m8_06_shift_p1"):
                bf = ev_g05._m8_06_bloom_fps(gt, ev_use, 0.050)
                extra.update(bf)
                if eid in ("M8_06_ctrl_dry_fm_harm_bloom_no_oct", "M9_12_ctrl_m8_06_shift_p1"):
                    bloom_pair[eid] = int(bf["oct_halluc_ev"] + bf["twelfth_halluc_ev"])
            elif eid == "M8_09_ctrl_2trk_simul_oct_double":
                hi_gt = [n for n in gt if int(n.get("track_id", 0)) == 1]
                lo_gt = [n for n in gt if int(n.get("track_id", 0)) == 0]
                m_hi = ev_g02.match_mirex_events(hi_gt, ev_use, 0.050, False)
                m_lo = ev_g02.match_mirex_events(lo_gt, ev_use, 0.050, False)
                extra["upper_oct_tp"] = int(m_hi["tp"])
                extra["upper_oct_rec"] = round(int(m_hi["tp"]) / max(1, len(hi_gt)), 4)
                extra["lower_tp"] = int(m_lo["tp"])
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            elif eid == "M9_09_quiet_bass_under_chord":
                bass_gt = [n for n in gt if int(n["pitch_midi"]) <= 45]
                mb = ev_g02.match_mirex_events(bass_gt, ev_use, 0.050, False)
                extra["quiet_bass_tp"] = int(mb["tp"])
                extra["quiet_bass_n"] = len(bass_gt)
                extra["quiet_bass_rec"] = round(int(mb["tp"]) / max(1, len(bass_gt)), 4)
            elif is_m911:
                sub_gt = [n for n in gt if 16 <= int(n["pitch_midi"]) <= 20]
                in_gt = [n for n in gt if int(n["pitch_midi"]) >= 21]
                ms = ev_g02.match_mirex_events(sub_gt, ev_use, 0.050, False)
                mi = ev_g02.match_mirex_events(in_gt, ev_use, 0.050, False)
                extra["sub_a0_tp"] = int(ms["tp"])
                extra["sub_a0_n"] = len(sub_gt)
                extra["sub_a0_rec"] = round(int(ms["tp"]) / max(1, len(sub_gt)), 4)
                extra["in_range_tp"] = int(mi["tp"])
                extra["in_range_n"] = len(in_gt)
                extra["fr100_88"] = round(float(fr.get("frame_f1", 0.0)), 4)
                extra["fr100_12_108"] = round(float(_score_frame_grid_100ms_97(g100_97, gt, hop_s=0.10)["frame_f1"]), 4)
            elif eid in ("M9_01_ctrl_clean_4trk_wide", "M9_02_ctrl_4trk_tightpan"):
                extra["k_hat_eq_4"] = bool(int(det["k_hat"]) == 4)
            elif eid in ("M9_03_ctrl_homorhythmic_noncoll_5th", "M9_04_ctrl_copan_amfm_indep_2trk", "M9_07_async_duo_2trk", "M9_08_unison_crossing_2trk"):
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            elif eid in ("M9_05_ctrl_2hand_piano_1trk", "M9_06_ctrl_rolled_chord_1trk"):
                extra["k_hat_eq_1"] = bool(int(det["k_hat"]) == 1)
            g6_ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"], "is_control": bool(rec.get("is_control", False)),
                "rest_class": rec.get("rest_class"), "rest_twin_group": rec.get("rest_twin_group"),
                "n_gt": len(gt), "n_pred": len(ev_use),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "off100": round(float(off100["f1"]), 4),
                "off50_given_on": oc50["off_given_on"], "off50_signed_med_ms": oc50["signed_med_ms"],
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": int(det["k_gt"]), "k_hat": int(det["k_hat"]),
                "id_switches": int(det["id_switches"]), "rest_fp": rfp, "rest_tot": rtot,
                "sub_a0_rest_fp": sub_rfp, "n_sub_a0_unmatched_fp": n_sub_fp, "extra": extra,
            })
        elif suite == "G06_SW":
            rec = meta_store[key]["rec"]
            rfp, rtot, sub_rfp = _count_rest_97(g100_97, meta_store[key]["rest"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            n_sub_fp = int(sum(1 for e in ev if int(e["pitch_midi"]) < 21))
            g6_sw_rows.append({
                "excerpt_id": eid, "template": str(rec["template"]), "shift_semis": int(rec["shift_semis"]),
                "wet_db": float(rec["wet_db"]), "rest_fp": rfp, "rest_tot": rtot,
                "sub_a0_rest_fp": sub_rfp, "n_sub_a0_unmatched_fp": n_sub_fp,
                "m50": round(float(m50["f1"]), 4), "n_pred": len(ev),
            })

    all_key = f"all_{len(g6_tb_rows)}" if g6_tb_rows else "all_18"
    g6_tb_slices = _build_tb_slices_g06(g6_tb_rows, ora_tb_map, mr2_tb_map, ev_g05, ev_g04, all_key=all_key) if g6_tb_rows else {}
    g6_sc_summary = {sc: {"tp": v[0], "n": v[1], "rec": round(v[0] / max(v[1], 1), 4)} for sc, v in sorted(g6_sc_tot.items())}

    g6_ta_by_tier: Dict[str, Any] = {}
    for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "M8", "M9", "R0"):
        sub = [r for r in g6_ta_rows if r["tier"] == tr]
        if sub:
            g6_ta_by_tier[tr] = {
                "n": len(sub),
                "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                "off100": round(float(np.mean([r["off100"] for r in sub])), 4),
                "fr100": round(float(np.mean([r["fr100"] for r in sub])), 4),
                "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
            }
    ta10_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "R0") if t in g6_ta_by_tier]
    ta9_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0") if t in g6_ta_by_tier]
    ta10 = round(float(np.mean([g6_ta_by_tier[t]["m50"] for t in ta10_t])), 4) if ta10_t else 0.0
    ta9 = round(float(np.mean([g6_ta_by_tier[t]["m50"] for t in ta9_t])), 4) if ta9_t else 0.0
    rest_dec = ev_g04._summarize_rest_decoupled(g6_ta_rows)

    k01, k02 = "G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate"
    if k01 in raw_res and k02 in raw_res and arm_id in raw_res[k01]["events"] and arm_id in raw_res[k02]["events"]:
        r0_g06 = dict(ev_g04._r0_compare(raw_res[k01]["events"][arm_id], raw_res[k02]["events"][arm_id], s3b_m._ari))
        for fk in ("max_dt_on", "max_dt_off"):
            if isinstance(r0_g06.get(fk), float) and not math.isfinite(r0_g06[fk]):
                r0_g06[fk] = None
    else:
        r0_g06 = {}

    if g6_ta_rows:
        assert len(r06_shifts) == 3, f"Expected 3 R0_06 multishift items, got {sorted(r06_shifts)}"
        assert len(bloom_pair) == 2, f"Expected 2 M8_06/M9_12 bloom-pair items, got {sorted(bloom_pair)}"

    sw_summary: Dict[str, Any] = {}
    if g6_sw_rows:
        by_tw: Dict[str, List[int]] = {}
        by_tm: Dict[str, List[int]] = {}
        for r in g6_sw_rows:
            tk = f"{r['template']}_at_{r['wet_db']:+.0f}dB"
            b = by_tw.setdefault(tk, [0, 0, 0, 0])
            b[0] += r["rest_fp"]
            b[1] += r["rest_tot"]
            b[2] += int(r["rest_fp"] > 0)
            b[3] += 1
            bt = by_tm.setdefault(str(r["template"]), [0, 0, 0, 0])
            bt[0] += r["rest_fp"]
            bt[1] += r["rest_tot"]
            bt[2] += int(r["rest_fp"] > 0)
            bt[3] += 1
        sw_summary = {
            "n_items": len(g6_sw_rows),
            "rest_fp": int(sum(r["rest_fp"] for r in g6_sw_rows)),
            "rest_tot": int(sum(r["rest_tot"] for r in g6_sw_rows)),
            "n_items_with_fp": int(sum(1 for r in g6_sw_rows if r["rest_fp"] > 0)),
            "by_template": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tm.items())},
            "by_template_wet": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tw.items())},
            "failing_items": [r for r in g6_sw_rows if r["rest_fp"] > 0],
        }

    # Optional prior shield (`G05..G01`, `42` prior TB mixes) + `eval_g04_dev:L1137-1138` `G02_TB` sounding-pitch fix
    shield_out: Dict[str, Any] = {}
    cross_suite: Dict[str, Any] = {}
    sh_its = [it for it in items if not it["suite"].startswith("G06_")]
    if sh_its:
        sc5 = ev_g05._score_arm_g05(arm_id, raw_res, sh_its, meta_store, None, None, cls_map, mods)
        shield_out = dict(sc5["shield"])
        if sc5["g05_tb_per_item"]:
            shield_out["g05_tb"] = {"all_12": sc5["g05_tb_slices"]["all_12"]}
        if sc5["g05_ta_all_rows"]:
            shield_out["g05_ta"] = {"ta9": sc5["g05_ta_macro_9"], "rest": sc5["g05_ta_rest"]}
        # Fix `G02_TB` sounding-pitch `track_f1_snd` & `fr100_snd` (`eval_g04_dev.py:L1137-1138`)
        g2_fixed: List[Dict[str, Any]] = []
        for it in sh_its:
            if it["suite"] == "G02_TB" and arm_id in raw_res[it["key"]]["events"]:
                ev2 = raw_res[it["key"]]["events"][arm_id]
                gt2 = meta_store[it["key"]]["gt"]
                gt2_annot = _g02_annotate_snd(gt2, cls_map, it["eid"])
                gt2_snd = _g02_notes_snd(gt2, cls_map, it["eid"])
                ev2_50, _, _ = _filter_sub_a0_for_primary(gt2_annot, ev2, tol_s=0.050)
                ev2_60, _, _ = _filter_sub_a0_for_primary(gt2_annot, ev2, tol_s=0.060)
                g100_2 = e2g([e for e in ev2 if 21 <= int(e["pitch_midi"]) <= 108], float(it["dur_s"]))
                det_r = ev_s2.score_track_detailed(gt2, ev2_60, tol_s=0.060)
                det_s = ev_s2.score_track_detailed(gt2_snd, ev2_60, tol_s=0.060)
                fr_s = b1_m._score_frame_grid_100ms(g100_2, gt2_snd, hop_s=0.10)
                m50_s = ev_g02_s3b._match_snd_event_f1(gt2, ev2_50, cls_map, it["eid"], "snd", 0.050, False)
                g2_fixed.append({
                    "slug": it["eid"],
                    "m50_snd": round(float(m50_s["f1"]), 4),
                    "track_f1_raw": det_r["track_f1"],
                    "track_f1_snd": det_s["track_f1"],
                    "id_switches_snd": int(det_s["id_switches"]),
                    "fr100_snd": round(float(fr_s.get("frame_f1", 0.0)), 4),
                })
        if g2_fixed:
            shield_out["g02_tb_snd_fixed"] = {
                "n": len(g2_fixed),
                "m50_snd": round(float(np.mean([r["m50_snd"] for r in g2_fixed])), 4),
                "track_f1_raw": round(float(np.mean([r["track_f1_raw"] for r in g2_fixed])), 4),
                "track_f1_snd": round(float(np.mean([r["track_f1_snd"] for r in g2_fixed])), 4),
                "fr100_snd": round(float(np.mean([r["fr100_snd"] for r in g2_fixed])), 4),
                "per_item": g2_fixed,
            }
        # Collect per-mix unrounded `m50_snd` for `prior_N` vs `g06` vs `all_N` (avoids replicated 4-dp rounding drift)
        prior_by_suite: Dict[str, List[float]] = {k: [] for k in ("G01", "G02", "G03", "G04", "G05")}
        prior_per_item: Dict[str, float] = {}
        for it in sh_its:
            su = it["suite"]
            if su not in ("G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB"):
                continue
            if arm_id not in raw_res[it["key"]]["events"]:
                continue
            ev_i = raw_res[it["key"]]["events"][arm_id]
            gt_i = meta_store[it["key"]]["gt"]
            if su == "G01_TB":
                f1_i = float(helpers.match_mirex_events(gt_i, ev_i, onset_tol_s=0.050, check_offset=False)["f1"])
            elif su == "G02_TB":
                gt2_a = _g02_annotate_snd(gt_i, cls_map, it["eid"])
                ev2_p, _, _ = _filter_sub_a0_for_primary(gt2_a, ev_i, tol_s=0.050)
                f1_i = float(ev_g02_s3b._match_snd_event_f1(gt_i, ev2_p, cls_map, it["eid"], "snd", 0.050, False)["f1"])
            else:
                gt_s = _notes_variant_g06(gt_i, "snd", allow_sub_a0=False)
                ev_p, _, _ = _filter_sub_a0_for_primary(gt_i, ev_i, tol_s=0.050)
                f1_i = float(ev_g02.match_mirex_events(gt_s, ev_p, 0.050, False)["f1"])
            sn_key = su[:3]
            prior_by_suite[sn_key].append(f1_i)
            prior_per_item[_sanitize_mix_id(it["key"])] = round(f1_i, 4)
        prior_vals = [v for sk in ("G01", "G02", "G03", "G04", "G05") for v in prior_by_suite[sk]]
        suite_m: Dict[str, Tuple[int, float]] = {}
        for sk in ("G01", "G02", "G03", "G04", "G05"):
            if prior_by_suite[sk]:
                suite_m[sk] = (len(prior_by_suite[sk]), round(float(np.mean(prior_by_suite[sk])), 4))
        g6_vs = [float(r["m50_snd"]) for r in g6_tb_rows]
        if g6_vs:
            suite_m["G06"] = (len(g6_vs), round(float(np.mean(g6_vs)), 4))
        if prior_vals:
            n_pr_m = len(prior_vals)
            cross_suite["prior_42_m50_snd" if n_pr_m == 42 else f"prior_{n_pr_m}_m50_snd"] = round(float(np.mean(prior_vals)), 4)
            cross_suite["n_prior"] = n_pr_m
            cross_suite["prior_per_item_m50_snd"] = prior_per_item
        if prior_vals and g6_vs:
            n_all = len(prior_vals) + len(g6_vs)
            all_mean = round(float(np.mean(prior_vals + g6_vs)), 4)
            cross_suite[f"all_{n_all}_m50_snd"] = all_mean
            cross_suite["all_dev_m50_snd"] = all_mean
            cross_suite["n_all"] = n_all
            raw_suite_means = [float(np.mean(prior_by_suite[sk])) for sk in ("G01", "G02", "G03", "G04", "G05") if prior_by_suite[sk]] + [float(np.mean(g6_vs))]
            cross_suite["macro6_m50_snd"] = round(float(np.mean(raw_suite_means)), 4)
        cross_suite["by_suite"] = {k: {"n": v[0], "m50_snd": v[1]} for k, v in sorted(suite_m.items())}

    return {
        "n_proxy_cache_hits": int(tot_hits),
        "n_proxy_calls": int(tot_calls),
        "n_r4_s7b_admit": int(tot_adm) if has_adm else None,
        "r4_s7b_admit_rate": round(tot_adm / max(1, tot_calls), 6) if has_adm else None,
        "g06_tb_all_key": all_key,
        "g06_tb_slices": g6_tb_slices,
        "g06_tb_per_item": g6_tb_rows,
        "g06_tb_sounding_class": g6_sc_summary,
        "g06_ta_macro_10": ta10,
        "g06_ta_macro_9_compat": ta9,
        "g06_ta_by_tier": g6_ta_by_tier,
        "g06_ta_rest": rest_dec,
        "g06_ta_m9_rows": [r for r in g6_ta_rows if r["tier"] == "M9"],
        "bloom_pair_m8_06_m9_12": {
            "counts": bloom_pair,
            "max_oct_plus_12th": max(bloom_pair.values(), default=0),
        },
        "r0_06_multishift": {
            "shifts": r06_shifts,
            "max_clack_ev": max((v["clack_ev"] for v in r06_shifts.values()), default=0),
            "max_trem_ev": max((v["trem_ev"] for v in r06_shifts.values()), default=0),
        },
        "g06_ta_all_rows": g6_ta_rows,
        "r0_scale_inv_g06": r0_g06,
        "reverb_sweep": sw_summary,
        "shield": shield_out,
        "cross_suite": cross_suite,
        "same_pitch_overlaps": tot_ov,
        "nonpos_dur": tot_nonpos,
        "short_lt_40ms": tot_short,
    }


def _tracked_paths(br: Path, self_p: Path) -> Dict[str, Path]:
    return {
        "eval_g06_dev": self_p,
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
    }


def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest must NOT run with -O!"
    src_b = self_p.read_bytes()
    assert b"\r" not in src_b and src_b.endswith(b"\n"), "eval_g06_dev.py must be LF with trailing newline"
    assert b"\x40" not in src_b, "Unexpected literal at-sign in eval_g06_dev.py"
    tree = ast.parse(src_b.decode("utf-8"))
    top_expr = [
        n for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    assert top_expr == [], f"Non-docstring top-level expressions: {top_expr}"

    # Audit hook tests
    hm = _make_audit_hook("T_MAIN", allow_public_receipts=True)
    hw = _make_audit_hook("T_WORK", allow_public_receipts=False)
    for bad in (
        "x/tier_b_blind_v6/m.json", "x/tier_a_blind_v5/m.json", "x/blind_eval_g05_v5/r.json",
        f"x/{_PRIV_TOK}/a", "x/general_separator_bank/b", "x/expansion_bank_v2/c", "x/external_eval/d",
    ):
        for ev in ("open", "os.stat", "os.listdir", "os.scandir", "glob.glob"):
            args = (bad, "r") if ev == "open" else (bad,)
            for h in (hm, hw):
                try:
                    h(ev, args)
                    raise AssertionError(f"Hook failed to block {ev} on {bad}")
                except PermissionError:
                    pass
    pub = "/benchmarks/g06/tier_a_g06_blind_seal_receipt.json"
    hm("open", (pub, "rb"))
    hm("os.stat", (pub,))
    for bad_ev in (("open", (pub, "wb")), ("os.remove", (pub,))):
        try:
            hm(*bad_ev)
            raise AssertionError(f"Main hook allowed {bad_ev}")
        except PermissionError:
            pass
    try:
        hw("open", (pub, "rb"))
        raise AssertionError("Worker hook allowed public receipt!")
    except PermissionError:
        pass
    try:
        hm("open", (f"/{_PRIV_TOK}{pub}", "rb"))
        raise AssertionError("Main hook allowed private-prefixed receipt!")
    except PermissionError:
        pass

    # Metric unit tests
    gt = [{"pitch_midi": 28, "onset_s": 0.10, "offset_s": 0.60, "sounding_class": "octave_doubled_0_m12", "track_id": 0}]
    assert [n["pitch_midi"] for n in _notes_variant_g06(gt, "snd")] == [28]
    assert sorted(n["pitch_midi"] for n in _notes_variant_g06(gt, "snd_dbl")) == [16, 28]
    ev_mix = [
        {"pitch_midi": 16, "onset_s": 0.11, "offset_s": 0.55},  # matches shadow
        {"pitch_midi": 15, "onset_s": 0.11, "offset_s": 0.55},  # unmatched sub-A0 FP
        {"pitch_midi": 28, "onset_s": 0.10, "offset_s": 0.62},
    ]
    try:
        hm("open", (f"/foo/tier_b_blind_v6/..{pub}", "rb"))
        raise AssertionError("Main hook allowed .. traversal to receipt!")
    except PermissionError:
        pass
    kept, nh, nu = _filter_sub_a0_for_primary(gt, ev_mix, tol_s=0.050)
    assert (len(kept), nh, nu) == (2, 1, 1)

    oc = _onset_conditioned_offsets(
        [{"pitch_midi": 60, "onset_s": 0.0, "offset_s": 0.5}],
        [{"pitch_midi": 60, "onset_s": 0.02, "offset_s": 0.54}],
        0.050, 0.050, 0.20,
    )
    assert oc["n_matched"] == 1 and oc["off_given_on"] == 1.0 and oc["signed_med_ms"] == 40.0
    oa = _onset_agnostic_offsets(
        [{"pitch_midi": 60, "onset_s": 0.0, "offset_s": 0.5}],
        [{"pitch_midi": 60, "onset_s": 0.30, "offset_s": 0.52}],
        0.050, 0.20,
    )
    assert oa["tp"] == 1 and oa["f1"] == 1.0
    fp_d = _decompose_ctrl_fps_g06(
        [{"pitch_midi": 48, "onset_s": 0.1, "offset_s": 0.5}],
        [
            {"pitch_midi": 48, "onset_s": 0.11, "offset_s": 0.5},
            {"pitch_midi": 48, "onset_s": 0.35, "offset_s": 0.5},
            {"pitch_midi": 60, "onset_s": 0.12, "offset_s": 0.4},
            {"pitch_midi": 67, "onset_s": 0.12, "offset_s": 0.4},
            {"pitch_midi": 50, "onset_s": 0.12, "offset_s": 0.4},
        ],
    )
    assert fp_d == {"tp_ev": 1, "fp_ev": 4, "oct_fp": 1, "fifth_twelfth_fp": 1, "same_pitch_unmatched_fp": 1, "other_fp": 1}
    assert _is_deg_1x1_contingency([{"pitch_midi": 60, "onset_s": 0.0, "track_id": 0}], [{"pitch_midi": 60, "onset_s": 0.01, "track_id": "t1"}]) == (True, 1)
    assert _is_deg_1x1_contingency([{"pitch_midi": 60, "onset_s": 0.0, "track_id": 0}, {"pitch_midi": 64, "onset_s": 0.0, "track_id": 1}], [{"pitch_midi": 60, "onset_s": 0.01, "track_id": "t1"}, {"pitch_midi": 64, "onset_s": 0.01, "track_id": "t1"}]) == (False, 2)
    lo, hi = _clopper_pearson(0, 12)
    assert lo == 0.0 and 0.25 < hi < 0.28
    assert _g02_notes_snd([{"pitch_midi": 48, "track_id": 1, "onset_s": 0.0, "offset_s": 0.5}], {("g2d_01", 1): "transposed_m12"}, "g2d_01")[0]["pitch_midi"] == 36
    _check_seal_receipt({"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": {}}, "ok_dict")
    _check_seal_receipt({"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": []}, "ok_list")
    try:
        _check_seal_receipt({"blind_v6_queries_opened": False, "permanently_retired": False}, "bool_trap")
        raise AssertionError("Failed to reject bool queries_opened!")
    except AssertionError as exc:
        assert "bool_trap" in str(exc)

    # 97-key vs 88-key oracle check
    sc97 = np.zeros((1, 97), dtype=np.float64)
    sc97[0, 16 - 12] = 1.0
    sc97[0, 28 - 12] = 1.0
    o97 = _score_oracle_matrix_g06(sc97, [0.15], gt, None, binary_only=True, allow_sub_a0=False)
    assert o97["snd"]["tp"] == 1 and o97["snd"]["fp"] == 0 and o97["snd_dbl"]["tp"] == 2
    g97_sub = _events_to_grid100_97([{"pitch_midi": 16, "onset_s": 0.2, "offset_s": 0.4}], 1.0)
    assert _count_rest_97(g97_sub, [[0.1, 0.5]]) == (2, 4, 2)
    assert _score_frame_grid_100ms_97(g97_sub, [{"pitch_midi": 16, "onset_s": 0.2, "offset_s": 0.4}])["frame_f1"] == 1.0
    gt_col = [
        {"pitch_midi": 48, "onset_s": 0.0, "offset_s": 1.0},
        {"pitch_midi": 55, "onset_s": 0.005, "offset_s": 0.2},
        {"pitch_midi": 60, "onset_s": 0.5, "offset_s": 0.8},
    ]
    _, cb_t = _duration_and_collision_counts(gt_col, [{"pitch_midi": 48, "onset_s": 0.0, "offset_s": 1.0}])
    assert cb_t["+7"] == [1, 1] and cb_t["-7"] == [0, 1] and cb_t["+12"] == [0, 0] and cb_t["-12"] == [0, 1] and cb_t["none"] == [0, 0]
    assert _sanitize_mix_id("G01_TB::gt_01_slug") == "G01_TB::gt_01"
    assert _sanitize_mix_id("G02_TB::g2d_03_slug") == "G02_TB::g2d_03"
    assert _sanitize_mix_id("G05_TA::M1_01") == "G05_TA::M1_01"
    assert len(REQUIRED_CONTROL_PREFIXES_31) == 31

    # Slices + SHA pins + caller guards
    install_audit_guard("G06_DEV_ST", allow_public_receipts=True)
    tp = _tracked_paths(br, self_p)
    assert len(EXPECTED_SHAS) == 53
    for k, exp in EXPECTED_SHAS.items():
        got = sha256_file(tp[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    ev_g05 = load_mod("eval_g05_dev_st", br / "benchmarks/G05/eval_g05_dev.py", EXPECTED_SHAS["eval_g05_dev"])
    ev_g04 = load_mod("eval_g04_dev_st", br / "benchmarks/G04/eval_g04_dev.py", EXPECTED_SHAS["eval_g04_dev"])
    ev_g02_st = load_mod("eval_g02_dev_st", br / "benchmarks/G02/eval_g02_dev.py", EXPECTED_SHAS["eval_g02_dev"])
    o97_au = _score_oracle_matrix_g06(sc97, [0.15], gt, ev_g02_st.auroc_and_prauc, binary_only=False, allow_sub_a0=False)
    assert o97_au["snd"]["auroc"] == 1.0 and o97_au["snd_dbl"]["auroc"] == 1.0
    am_clk = {"r_speed": 1.2599, "tracks": [{"track_id": 0, "quality": {"median_attack_lag_ms": 63.0, "n_atk_obs": 4}}]}
    gt_clk_in = [{"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.50, "track_id": 0}]
    ev_clk_in = [{"pitch_midi": 60, "onset_s": 0.19, "offset_s": 0.50}]
    assert ev_g02_st.match_mirex_events(gt_clk_in, ev_clk_in, 0.050, False)["f1"] == 0.0
    assert _compute_m50_snd_clock(am_clk, gt_clk_in, ev_clk_in, ev_g02_st.match_mirex_events) == (1.0, 1)
    am_clk_bad = {"r_speed": 1.0, "tracks": [{"track_id": 0, "quality": {"median_attack_lag_ms": 63.0, "atk_is_default_999": True}}]}
    assert _compute_m50_snd_clock(am_clk_bad, gt_clk_in, ev_clk_in, ev_g02_st.match_mirex_events) == (None, 0)
    dummy = {
        "arrangement_id": "g6d_01", "archetype": 7, "shift_semis": 0, "n_tracks": 4, "n_sfz_tracks": 0,
        "mean_k_active": 2.0, "is_faithful_mix": True, "is_native_s0": True, "is_tight_pan": True,
        "is_crisp_attack": True, "is_crisp_release": True, "is_short_med_release": True,
        "median_ioi_ms": 200.0, "n_gt": 10, "n_pred": 10, "density": 1.0,
        "m50_raw": 0.5, "m50_snd": 0.5, "m50_snd_tp": 5, "m50_snd_p": 0.5, "m50_snd_r": 0.5,
        "m50_snd_dbl": 0.5, "m50_oct_sec": 0.5, "r50_faithful_trk": 0.5,
        "m100_snd": 0.5, "m150_snd": 0.5, "m200_snd": 0.5, "m250_snd": 0.5, "off50_snd": 0.2, "off100_snd": 0.3,
        "fr100_snd": 0.6, "fr100_minus_m50_snd": 0.1, "track_f1_raw": 0.5, "track_f1_snd": 0.5,
        "id_switches_snd": 1, "tp60_snd": 5, "ari_snd": 0.5, "k_gt": 4, "k_hat": 3, "exact_k": 0,
        "is_deg_1x1": False, "lag50_abs_med_ms": 5.0, "lag50_signed_med_ms": 2.0,
        "lag100_abs_med_ms": 5.0, "lag100_sgn_p10_ms": 0.0, "lag100_sgn_p50_ms": 2.0, "lag100_sgn_p90_ms": 5.0,
        "lag250_sgn_p10_ms": 0.0, "lag250_sgn_p50_ms": 2.0, "lag250_sgn_p90_ms": 5.0,
        "same_pitch_gaps_le_200ms_same_trk": 0, "same_pitch_gaps_le_200ms_cross_trk": 0,
        "same_pitch_gaps_le_200ms_total": 0, "frac_dur_le_100ms": 0.2, "med_dur_ms": 200.0,
        "p90_dur_ms": 400.0, "max_dur_ms": 500.0, "dur_counts": {}, "col_counts": {},
    }
    sl = _build_tb_slices_g06([dummy], None, None, ev_g05, ev_g04, all_key="all_18")
    assert len(sl) == 47 and sl["all_18"]["exact_k_cp95"] == [0.0, 0.975]
    ps = _paired_stats_g06([0.4, 0.5, 0.6, 0.7], [0.3, 0.4, 0.6, 0.6], ev_g05, n_boot=200)
    assert ps["wtl"] == "3/1/0" and ps["mean_diff_4dp"] == 0.075

    obs_g5s3 = load_mod("g05_s3_obs_st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", EXPECTED_SHAS["G05_S3"])
    par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
    build_and_assert_b3_cfgs(par["g04_s3"], s3_par)
    build_and_assert_g05s3_ref_cfgs(obs_g5s3, par)
    print("[eval_g06_dev selftest] PASS (ast=pure, audit_hook+stat=OK, sub_a0_97key=OK, rest97=OK, clock_lag=OK, col_p7=OK, offsets=OK, e83g4=OK, slices=47, shas=53/53, guards=OK)")
    return 0


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06 Phase 0c dev baseline & oracle evaluator (0 blind_v6 queries).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "benchmarks/G06/phase0c_baseline")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--passes", type=str, default=",".join(DEFAULT_PASS_NAMES))
    ap.add_argument("--include-shield", action="store_true", help="Also run G05..G01 dev shield (42 prior TB -> 60 total).")
    ap.add_argument("--no-sweep", action="store_true", help="Skip 72-excerpt G06 dev reverb sweep.")
    ap.add_argument("--no-minrun", action="store_true", help="Skip min_run>=2 persistence-filtered oracle.")
    ap.add_argument("--no-fe-cache", action="store_true", help="Disable dev-only shared fe/fe10 front-end cache.")
    ap.add_argument("--check-b3-parity", action="store_true", help="Assert 0-diff B3 parity vs G06-S0 frozen events on overlapping keys.")
    ap.add_argument("--worker-timeout-s", type=float, default=14400.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = args.out_dir.resolve()
    br_res = br.resolve()
    if br_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {br_res}")
    if "blind" in str(out_res).lower() or _PRIV_TOK in str(out_res).lower():
        raise ValueError("--out-dir cannot target a blind or private path in dev evaluator!")

    run_passes = [x.strip() for x in args.passes.split(",") if x.strip()]
    for x in run_passes:
        if x not in ALL_PASS_NAMES:
            raise ValueError(f"Unknown pass {x}; allowed: {ALL_PASS_NAMES}")
    if args.check_b3_parity and ((not args.include_shield) or ("b3" not in run_passes)):
        raise ValueError("--check-b3-parity requires --include-shield and 'b3' in --passes")

    install_audit_guard("G06_DEV_MAIN", allow_public_receipts=True)
    t_all = time.perf_counter()

    tracked = _tracked_paths(br, self_p)
    for sk, fn in (("g06_seal_a", "tier_a_g06_blind_seal_receipt.json"), ("g06_seal_b", "tier_b_g06_blind_seal_receipt.json")):
        sp = br / "benchmarks/G06" / fn
        assert sp.is_file(), f"Missing required sealed public receipt: {fn}"
        tracked[sk] = sp
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in EXPECTED_SHAS.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # Transient `coordination/board.json` CPU reservation (hold `cpu` lock across `try`, atomic restore if sole diff)
    board_p = root / "coordination/board.json"
    board_orig: Optional[bytes] = None
    board_before_dict: Optional[Dict[str, Any]] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    out_res.mkdir(parents=True, exist_ok=True)
    prog_p = out_res / "progress.json"
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_g6m", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_before_dict = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {"agent": "gemini", "task": "eval_g06_dev", "pid": os.getpid()}
                bd["active"]["cpu"] = dict(board_own_entry)

        obs_g5s3 = load_mod("g05_s3_obs_g6m", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", EXPECTED_SHAS["G05_S3"])
        par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        b1_m, g03_s2_m, g04_s3_m = par["b1"], par["g03_s2"], par["g04_s3"]
        s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
        build_and_assert_b3_cfgs(g04_s3_m, s3_par)
        build_and_assert_g05s3_ref_cfgs(obs_g5s3, par)

        t_cal = time.perf_counter()
        cal48_b1 = b1_m.calibrate_s3_zero_shot(b1_m.MultiResParsevalBankS3(sr=48000))
        cal441_b1 = b1_m.calibrate_s3_zero_shot(b1_m.MultiResParsevalBankS3(sr=44100))
        cals_g3 = g03_s2_m.build_calibrations(s3_par)
        cal48_g4 = g04_s3_m.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
        cal441_g4 = g04_s3_m.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par))
        cal_pack = {"cal48_b1": cal48_b1, "cal441_b1": cal441_b1, "cal48_g3": cals_g3["cal48"], "cal441_g3": cals_g3["cal441"], "cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
        print(f"[eval_g06_dev] Calibrations built in {time.perf_counter()-t_cal:.2f}s (0 real audio)", flush=True)

        mods = {
            "ev_g05": load_mod("eval_g05_dev_g6m", br / "benchmarks/G05/eval_g05_dev.py", EXPECTED_SHAS["eval_g05_dev"]),
            "ev_g04": load_mod("eval_g04_dev_g6m", br / "benchmarks/G04/eval_g04_dev.py", EXPECTED_SHAS["eval_g04_dev"]),
            "ev_g03": load_mod("eval_g03_dev_g6m", br / "benchmarks/G03/eval_g03_dev.py", EXPECTED_SHAS["eval_g03_dev"]),
            "ev_g02_s3b": load_mod("eval_g02_s3b_g6m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py", EXPECTED_SHAS["eval_g02_s3b"]),
            "ev_g02": load_mod("eval_g02_dev_g6m", br / "benchmarks/G02/eval_g02_dev.py", EXPECTED_SHAS["eval_g02_dev"]),
            "ev_s2": load_mod("eval_g02_s2_g6m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py", EXPECTED_SHAS["eval_g02_s2"]),
            "helpers": load_mod("g01_adapter_g6m", br / "benchmarks/G01/g01_s04_adapter.py", EXPECTED_SHAS["g01_adapter"]),
            "g03_s2": g03_s2_m, "b1_m": b1_m, "s3b_m": par["s3b"],
        }
        cls_map: Dict[Tuple[str, int], str] = {}
        if args.include_shield:
            audit = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
            cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        items, meta_store, mpaths = _build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], args.include_shield, not args.no_sweep)
        for k, mp_p in mpaths.items():
            tracked[k] = mp_p
            sha_pre[k] = sha256_file(mp_p)

        items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
        items_ks = sorted(items, key=lambda d: d["key"])
        nw = max(1, min(int(args.workers), len(items_sched)))
        print(f"[eval_g06_dev] items={len(items)} workers={nw} passes={run_passes} shield={args.include_shield} sweep={not args.no_sweep} C_free={c_free_pre}GB", flush=True)

        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        for it in items_sched:
            wq.put(it)
        for _ in range(nw):
            wq.put(None)
        procs = [
            ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, run_passes, not args.no_minrun, not args.no_fe_cache, wq, oq))
            for wid in range(nw)
        ]
        _write_progress_atomic(prog_p, "init", 0, len(items), nw, t_all, None)
        for p in procs:
            p.start()
        raw_res, inits, wt = _collect_stream(procs, oq, args.worker_timeout_s, len(items), prog_p, t_all)
        print(f"[eval_g06_dev] workers done in {time.perf_counter()-t_all:.2f}s (init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

        skip_counts = {"empty_wav": 0, "wav_too_short": 0, "zero_energy": 0}
        for v in raw_res.values():
            sf_d = v.get("skip_flags", {})
            for sk in skip_counts:
                skip_counts[sk] += int(bool(sf_d.get(sk, False)))

        npz_d: Dict[str, np.ndarray] = {}
        for k in sorted(raw_res):
            if "sc_b1" in raw_res[k]:
                for tag in ("b1", "c1", "f3", "sk"):
                    npz_d[f"{k}__{tag}"] = raw_res[k][f"sc_{tag}"]
                npz_d[f"{k}__clusters"] = np.asarray(meta_store[k]["clusters"], dtype=np.float64)
                if "mr_b1" in raw_res[k]:
                    for tag in ("b1", "c1", "f3", "sk"):
                        npz_d[f"{k}__mr_{tag}"] = raw_res[k][f"mr_{tag}"]
        npz_p = out_res / "g06_dev_oracle_scores.npz"
        np.savez_compressed(npz_p, **npz_d)

        ora_out: Dict[str, Any] = {}
        ora_tb: Dict[str, Dict[str, Dict[str, Any]]] = {}
        mr2_tb: Dict[str, Dict[str, Dict[str, Any]]] = {}
        g6_ta_keys = sorted(k for k in meta_store if k.startswith("G06_TA::"))
        g6_tb_keys = sorted(k for k in meta_store if k.startswith("G06_TB::"))
        for oname, sfld, mrfld in (("C0_B1", "sc_b1", "mr_b1"), ("C1_v2", "sc_c1", "mr_c1"), ("F3_FRAME", "sc_f3", "mr_f3"), ("F3_SKIRT", "sc_sk", "mr_sk")):
            ta_o: Dict[str, Any] = {}
            for k in g6_ta_keys:
                if sfld not in raw_res[k]:
                    continue
                rec = meta_store[k]["rec"]
                eid = rec["excerpt_id"]
                o = _score_oracle_matrix_g06(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, allow_sub_a0=(eid == "M9_11_sub_a0_bass"))
                o["tier"] = rec["tier"]
                ta_o[eid] = o
            tb_o: Dict[str, Dict[str, Any]] = {}
            tb_m: Dict[str, Dict[str, Any]] = {}
            for k in g6_tb_keys:
                if sfld not in raw_res[k]:
                    continue
                am = meta_store[k]["am"]
                aid = am["arrangement_id"]
                o = _score_oracle_matrix_g06(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc)
                for fk in ("arrangement_id", "archetype", "env", "shift_semis", "is_native_s0", "is_tight_pan", "is_short_med_release", "is_crisp_release", "is_crisp_attack", "n_tracks"):
                    o[fk] = am.get(fk)
                tb_o[aid] = o
                if mrfld in raw_res[k]:
                    tb_m[aid] = _score_oracle_matrix_g06(raw_res[k][mrfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, binary_only=True)
            ora_tb[oname] = tb_o
            mr2_tb[oname] = tb_m
            vals = list(tb_o.values())
            ora_out[oname] = {
                "tier_b_all": mods["ev_g04"]._agg_ora_slice(vals),
                "tier_b_minrun2": mods["ev_g04"]._agg_ora_slice(list(tb_m.values()), binary_only=True) if tb_m else {},
                "tier_b_per_item": tb_o,
                "tier_a_per_item": ta_o,
            }

        ora_scale = {}
        k01, k02 = "G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate"
        if k01 in raw_res and k02 in raw_res:
            for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3"), ("F3_SKIRT", "sc_sk")):
                if sfld in raw_res[k01] and sfld in raw_res[k02]:
                    ora_scale[oname] = float(np.max(np.abs(raw_res[k01][sfld] - raw_res[k02][sfld])))

        arms_out: Dict[str, Any] = {}
        active_arms: List[str] = []
        for pkey, aid, oname in ARM_MAP:
            if pkey in run_passes:
                arms_out[aid] = _score_arm_g06(aid, raw_res, items_ks, meta_store, ora_tb.get(oname), mr2_tb.get(oname), cls_map, mods)
                active_arms.append(aid)

        paired: Dict[str, Any] = {}
        for aa in active_arms:
            if aa == "arm5_g04_s3b_b2_b1_d15" or "arm5_g04_s3b_b2_b1_d15" not in arms_out:
                continue
            bb = "arm5_g04_s3b_b2_b1_d15"
            ma = {r["arrangement_id"]: r for r in arms_out[aa]["g06_tb_per_item"]}
            mb = {r["arrangement_id"]: r for r in arms_out[bb]["g06_tb_per_item"]}
            shared_aids = sorted(set(ma) & set(mb))
            if shared_aids:
                for mk in ("m50_snd", "m100_snd", "off50_snd", "off100_snd", "fr100_snd", "track_f1_snd"):
                    ps = _paired_stats_g06([ma[x][mk] for x in shared_aids], [mb[x][mk] for x in shared_aids], mods["ev_g05"])
                    ps["total_tp50_delta"] = int(sum(ma[x]["m50_snd_tp"] - mb[x]["m50_snd_tp"] for x in shared_aids))
                    ps["total_pred_delta"] = int(sum(ma[x]["n_pred"] - mb[x]["n_pred"] for x in shared_aids))
                    paired[f"{aa}_vs_{bb}__{mk}"] = ps

        b3_parity: Dict[str, Any] = {"checked": False}
        if args.check_b3_parity:
            ref_p = tracked["g06_s0_b3_events"]
            assert ref_p.is_file()
            ref_ev = json.loads(ref_p.read_text(encoding="utf-8"))
            raw_by_san: Dict[str, str] = {}
            for rk in raw_res:
                sk = _sanitize_mix_id(rk)
                if sk in ref_ev:
                    assert sk not in raw_by_san, f"Sanitized key collision: {sk} ({raw_by_san[sk]} vs {rk})"
                    raw_by_san[sk] = rk
            overlap = sorted(k for k in ref_ev if k in raw_by_san and "arm5_g04_s3b_b2_b1_d15" in raw_res[raw_by_san[k]]["events"])
            assert len(overlap) == len(ref_ev) and len(overlap) > 0, f"B3 parity incomplete overlap: {len(overlap)}/{len(ref_ev)}"
            diffs = [k for k in overlap if raw_res[raw_by_san[k]]["events"]["arm5_g04_s3b_b2_b1_d15"] != ref_ev[k]]
            b3_parity = {"checked": True, "n_expected": len(ref_ev), "n_overlap": len(overlap), "n_diffs": len(diffs), "diff_keys": diffs[:20]}
            assert len(diffs) == 0, f"B3 parity diffs: {diffs[:10]}"

        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

        payload: Dict[str, Any] = {
            "schema": "g06_dev_baseline_results_v1",
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2),
            "workers": nw,
            "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
            "passes": run_passes,
            "arms_run": active_arms,
            "sole_official_champion": "arm5_g04_s3b_b2_b1_d15",
            "ref_only_arms": [a for a in active_arms if a in ("arm6_s2b_a1a_a2b_postd15", "arm7_g05_s3a_b1_flux_eo")],
            "include_shield": bool(args.include_shield),
            "include_sweep": bool(not args.no_sweep),
            "include_minrun": bool(not args.no_minrun),
            "share_fe_dev_only": bool(not args.no_fe_cache),
            "n_items": len(items),
            "skip_counts": skip_counts,
            "audit_blocked": int(_AUDIT_STATE["blocked"]),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "sha_pre_eq_post": True,
            "n_shas_verified": len(sha_post),
            "shas_verified": sha_post,
            "b3_parity": b3_parity,
            "f1_max_inv_delta": max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0),
            "n_proxy_cache_hits_by_arm": {a: int(arms_out[a]["n_proxy_cache_hits"]) for a in active_arms},
            "oracle_scale_inv_g06": ora_scale,
            "oracles": ora_out,
            "paired_stats": paired,
            "arms": arms_out,
        }
        assert not _contains_post_d15_key(payload), "Leaked _post_d15 key in payload!"
        assert _check_nonfinite(payload) == 0, "Non-finite value in payload!"
        payload["nonfinite_count"] = 0

        res_p = out_res / "g06_dev_baseline_results.json"
        res_sha = write_json_lf(res_p, payload)
        ev_dump = {k: {a: raw_res[k]["events"][a] for a in active_arms if a in raw_res[k]["events"]} for k in sorted(raw_res) if k.startswith(("G06_TB::", "G06_TA::"))}
        ev_p = out_res / "g06_dev_baseline_events.json"
        ev_sha = write_json_lf(ev_p, ev_dump)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})")
        print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={ev_sha})")
        print(f"[SAVED] {npz_p} ({npz_p.stat().st_size} B, sha={sha256_file(npz_p)})")
        return 0
    finally:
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
                try:
                    with bmod.lock("board", 8):
                        cur = json.loads(board_p.read_text(encoding="utf-8"))
                        if cur.get("active", {}).get("cpu") == board_own_entry:
                            cur["active"].pop("cpu", None)
                            if cur == board_before_dict and board_orig is not None:
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_g6_", suffix=".tmp")
                                try:
                                    with os.fdopen(fd, "wb") as tfh:
                                        tfh.write(board_orig)
                                    delays = iter((0.025, 0.05, 0.1, 0.2, 0.4))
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
                                        os.unlink(tmp_name)
                except OSError:
                    pass
                if not restored_verbatim:
                    try:
                        with bmod.transaction() as bd:
                            if bd.get("active", {}).get("cpu") == board_own_entry:
                                bd["active"].pop("cpu", None)
                    except OSError:
                        pass
        finally:
            board_stack.close()


if __name__ == "__main__":
    raise SystemExit(main())
