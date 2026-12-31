#!/usr/bin/env python3
"""`G06-S0` Step-0 Lossless Representation-vs-Observer Funnel + Stage 0b `A-I` Probe.

Authorized by Director Entry 084 (`DIRECTOR_LOG.md:L6330-6458`, `#778`, `D-E084-2..3`)
implementing byte-frozen `benchmarks/G06/G06_CONTRACT.md v1.2` (`§3`, `§10.2`) and
`METHODOLOGY_PERCEPTUAL_SYNTHESIS.md v1.0` (plus additive Principle 8 schema fields).

Hard invariants:
- Strictly `dev` ONLY (`42` `G01-G05 dev` TB mixes [`6,719` primary GT notes] + `65`
  `G05 TA dev` + `12` deterministic synthetic noise/reverb controls; `0` new VST renders,
  `0` blind reads, `0` retired blind reads, `0` bank reads, `0` tuned parameters).
- `FORBIDDEN_MAIN` audit hook covers BOTH Stages `0-4` and Stage `0b` in `main()` and
  every worker, blocking all `5/5` retired blind splits (`G01..G05`), `blind_v6`, the
  private custodian root (incl. `listdir`/`scandir`/`glob`/`rglob`), `general_separator_bank`,
  `expansion_bank`, `expansion_bank_v2`, `ab-lab`, `immutable_export`, etc.
- Writes strictly inside `--out-dir` (validated under `studies/G06_S0_funnel/`).
- Strictly anonymous sanitized IDs in every output JSON/JSONL (`0` vendor/engine/patch/slug
  leaks, `0` literal at-sign handles, `0` non-finite `NaN`/`Inf`, `cr=0` LF UTF-8).
- Pure import (`AST top_expr == []`), `allow_pickle=False`, `allow_nan=False`, CPU-only,
  `PYTHONOPTIMIZE` stripped (`__debug__ == True` asserted), single execution (`0` retries).
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import inspect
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
from scipy import signal as sp_signal

# ---------------------------------------------------------------------------
# Constants & Pinned Hashes
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "g06_s0_funnel_v1.0"
ETA_PA_CSW = 1e-3
FS_REF = 32768.0
NOISE_SEED = 20260600
SHUFFLE_SEED = 20260602
SHUFFLE_B = 200
BOOT_CI_SEED = 20260603
BOOT_CI_B = 2000
STAGE0B_FAMS: Tuple[str, ...] = ("B_frft_ridge", "C_gd_scat", "E_mod_plv", "F_bicoh_hpl", "G_recurrence", "I_erb_smr")
STAGE0B_META: Dict[str, Dict[str, str]] = {
    "B_frft_ridge": {"family": "B", "evidence_class": "Internal", "info_cost": "Summary", "causality": "local_window"},
    "C_gd_scat": {"family": "C", "evidence_class": "Internal", "info_cost": "Summary", "causality": "local_window"},
    "E_mod_plv": {"family": "E", "evidence_class": "Internal", "info_cost": "Summary", "causality": "local_window_0.5s"},
    "F_bicoh_hpl": {"family": "F", "evidence_class": "Internal", "info_cost": "Summary", "causality": "local_plus_noncausal_G_pool"},
    "G_recurrence": {"family": "G", "evidence_class": "Internal", "info_cost": "Summary", "causality": "non_causal_clip_context"},
    "I_erb_smr": {"family": "I", "evidence_class": "Internal", "info_cost": "Summary", "causality": "local_window"},
}
INTERVAL_TAGS: Tuple[int, ...] = (0, -12, 12, -19, 19, -24, 24, -7, 7)

_PRIV_TOK = "custodian_" + "private"
_FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.walk", "os.fwalk", "pathlib.Path.glob", "pathlib.Path.rglob",
    "glob.glob", "glob.glob/2", "glob.iglob", "os.rename", "os.replace", "os.remove",
    "os.unlink", "os.link", "os.symlink", "shutil.copyfile", "shutil.rmtree",
)
FORBIDDEN_MAIN: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "expansion_bank_v2",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_",
    "tier_a_blind",
    "tier_b_blind",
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
    "tier_a_blind_v6",
    "tier_b_blind_v6",
    "blind_v6",
    "blind_eval_s3b",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
    "exclude_hashes",
    "private_seal",
    "seal_private",
    "pre_grade_seal",
    "recount_receipt",
    "retirement_receipt",
    "seal_receipt",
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
    "/benchmarks/g05/tier_a_g05_blind_seal_receipt.json",
    "/benchmarks/g05/tier_b_g05_blind_seal_receipt.json",
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "/studies/g04_s3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    "/studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
)
# Exact 13/13 frozen observers from G06_CONTRACT.md §1.1 + key pinned docs
PINNED_FILES: Dict[str, Tuple[str, str]] = {
    "obs_B1": ("studies/G01_S3_unified_tracker/g01_s3_observer.py", "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"),
    "obs_S1b": ("studies/G02_S1_residual_tracker/g02_s1_observer.py", "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"),
    "obs_S2b": ("studies/G02_S2_track_clustering/g02_s2_clusterer.py", "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2"),
    "obs_S3a": ("studies/G02_S3_dense_representation/g02_s3_observer.py", "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"),
    "obs_B2": ("studies/G02_S3_dense_representation/g02_s3b_observer.py", "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16"),
    "obs_G03_S1": ("studies/G03_F3_representation/g03_s1_observer.py", "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7"),
    "obs_G03_S2": ("studies/G03_F3_representation/g03_s2_observer.py", "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154"),
    "obs_G04_S1": ("studies/G04_S1_tracker_chassis/g04_s1_observer.py", "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7"),
    "obs_G04_S2": ("studies/G04_S2_representation/g04_s2_observer.py", "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca"),
    "obs_G04_S3_B3": ("studies/G04_S3_integration/g04_s3_observer.py", "18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683"),
    "obs_G05_S1": ("studies/G05_S1_envelope_tracker/g05_s1_observer.py", "76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745"),
    "obs_G05_S2": ("studies/G05_S2_bloom_offset/g05_s2_observer.py", "85d149b14e5cc1abbbf20cd69a3ae001f9c3fd7db26ff665e41b3ab658cf06d5"),
    "obs_G05_S3": ("studies/G05_S3_clustering_rep/g05_s3_observer.py", "3b60ef23e4597f04a9a6457247acfd13cd532837224ed48bd911d6d88bf1cb27"),
    "eval_g05_dev": ("benchmarks/G05/eval_g05_dev.py", "78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f"),
    "g05_seal_a": ("benchmarks/G05/tier_a_g05_blind_seal_receipt.json", "ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052"),
    "g05_seal_b": ("benchmarks/G05/tier_b_g05_blind_seal_receipt.json", "a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad"),
    "g05_ret_receipt": ("studies/G05_S3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json", "542f68dc463fd2c9e36fadd115e5edf3d5d798cb24262eebbc3efe6125f64002"),
    "f009_lock": ("studies/G05_S3_clustering_rep/F009_PRE_BLIND_LOCK.md", "69509fb396ee457214bc30b6cbdaba429dc1ce6cdeb330014f7bd447aeb1a3d9"),
    "f009_report": ("studies/G05_S3_clustering_rep/F009_REPORT.md", "68b6f2b3766a4a4fc869575d0b6cbbf79e903272bc50f5d5075b4d84fa9087fb"),
    "g06_contract": ("benchmarks/G06/G06_CONTRACT.md", "cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d"),
    "meth_synth_v1": ("METHODOLOGY_PERCEPTUAL_SYNTHESIS.md", "be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0"),
    "meth_p8_v1": ("METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md", "539d95da0c052814567e65940f0cc4311a85a66b15b4abf8e5970908220a1229"),
    "dev_patch_audit": ("studies/G02_S3_dense_representation/dev_patch_pitch_audit.json", "af7eb8436358ada84fef40b8a750667e1b9245c10609e190c3f0d9ae605b0208"),
}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}
RUN_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
FORBIDDEN_TAG_TOKENS: Tuple[str, ...] = ("blind", "private", "seal", "secret", "vault")
_VENDOR_SCAN_TOKENS: Tuple[str, ...] = (
    "keyscape", "trilian", "omnisphere", "dexed", "surge", "vital", "spectrasonics",
    "kontakt", "serum", "massive", "pianoteq", "ivory", "addictive", "sforzando",
    "custodian_" + "private", "general_separator_bank", "expansion_bank", "rclone",
)


# ---------------------------------------------------------------------------
# Basic IO, Audit & Sanitization Utilities
# ---------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _reject_const(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def load_json_strict(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def write_json_lf(p: Path, obj: Any, indent: Optional[int] = 2) -> str:
    txt = json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False) + "\n"
    raw = txt.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return sha256_file(p)


def write_jsonl_lf(p: Path, rows: Sequence[Dict[str, Any]]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with p.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            assert b"\r" not in line
            fh.write(line)
            h.update(line)
    return h.hexdigest()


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


def _is_open_ro(ev: str, args: Tuple[Any, ...]) -> bool:
    if ev == "open":
        mode = str(args[1]) if len(args) >= 2 and args[1] is not None else "r"
        return all(ch not in mode for ch in ("w", "a", "+", "x"))
    if ev == "os.open":
        flags = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else 0
        return (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)) == 0
    return ev in ("os.stat", "os.lstat")


def install_audit_hook(tag: str, allow_public_receipts: bool) -> None:
    if _AUDIT_STATE["installed"]:
        return

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in _FS_AUDIT_EVENTS:
            return
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)):
                try:
                    s = os.fsdecode(a).replace("\\", "/").lower()
                except Exception:
                    continue
                if not s:
                    continue
                if allow_public_receipts and (_PRIV_TOK not in s) and _is_open_ro(ev, args):
                    if any(s.endswith(suf) for suf in ALLOWED_PUBLIC_RECEIPT_SUFFIXES):
                        continue
                for bad in FORBIDDEN_MAIN:
                    if bad in s:
                        _AUDIT_STATE["blocked"] += 1
                        if len(_AUDIT_STATE["blocked_events"]) < 50:
                            _AUDIT_STATE["blocked_events"].append(f"{tag}:{ev}:{bad}")
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden token: {bad}")

    sys.addaudithook(_hook)
    # CPython 3.11 does not emit an audit event for os.stat/os.lstat; guard them explicitly
    _orig_stat = os.stat
    _orig_lstat = os.lstat

    def _guard_stat(orig_fn: Any, ev_name: str) -> Any:
        def _wrapped(path: Any, *a: Any, **kw: Any) -> Any:
            _hook(ev_name, (path,))
            return orig_fn(path, *a, **kw)
        return _wrapped

    os.stat = _guard_stat(_orig_stat, "os.stat")  # type: ignore[assignment]
    os.lstat = _guard_stat(_orig_lstat, "os.lstat")  # type: ignore[assignment]
    _AUDIT_STATE["installed"] = True


def validate_out_dir(p: Path, study_dir: Path) -> Path:
    res = p.resolve()
    st = study_dir.resolve()
    if st not in res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {st}, got {res}")
    rel = str(res.relative_to(st)).replace("\\", "/")
    if not all(RUN_TAG_RE.fullmatch(seg) for seg in rel.split("/")):
        raise ValueError(f"Invalid --out-dir segment: {rel!r}")
    low = rel.lower()
    for bad in FORBIDDEN_TAG_TOKENS + (_PRIV_TOK,):
        if bad in low:
            raise ValueError(f"Forbidden token {bad!r} in --out-dir: {rel!r}")
    return res


def sanitize_mix_id(suite: str, eid: str) -> str:
    """Return strictly anonymous short mix ID (`0` vendor/engine names)."""
    if suite == "G01_TB":
        m = re.match(r"^(gt_\d+)", eid)
        return f"G01_TB::{m.group(1)}" if m else f"G01_TB::{eid[:8]}"
    if suite == "G02_TB":
        m = re.match(r"^(g2d_\d+)", eid)
        return f"G02_TB::{m.group(1)}" if m else f"G02_TB::{eid[:8]}"
    if suite in ("G03_TB", "G04_TB", "G05_TB"):
        return f"{suite}::{eid}"
    if suite == "G05_TA":
        return f"G05_TA::{eid}"
    return f"{suite}::{eid}"


def _sf(x: Any, nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def midi_to_hz(k: float) -> float:
    return 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))


def _assert_no_nonfinite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nonfinite(v, f"{path}[{i}]")


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    assert n == 1, f"Hook {tag}: expected 1 match, got {n}"
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# In-Memory Instrumentation of Frozen Modules (0 Byte Edits to Disk!)
# ---------------------------------------------------------------------------
def build_instrumented_d15(s2b_mod: Any) -> Tuple[Any, Any]:
    """Return `(assign_tracks_inst, extract_iso_flags)` without modifying frozen `g02_s2_clusterer.py`."""
    src = inspect.getsource(s2b_mod.assign_tracks_g02s2)
    src = _replace_once(
        src,
        "    # Post-BIC merges (skipped when `forced_k` is requested so oracle-K diagnostics inspect exact `K_gt`!)\n",
        "    _k_s4 = int(len(mus)); _k_s5 = int(len(mus)); _k_s6 = int(len(mus))\n"
        "    # Post-BIC merges (skipped when `forced_k` is requested so oracle-K diagnostics inspect exact `K_gt`!)\n",
        "d15_init",
    )
    src = _replace_once(
        src,
        "        # Step 5: Guarded singleton merge (`len(events_in_v) == 1`, un-averaged `||x_v - mu_u||_2 / sigma_0 <= singleton_z`)\n",
        "        _k_s4 = int(len(mus))\n"
        "        # Step 5: Guarded singleton merge (`len(events_in_v) == 1`, un-averaged `||x_v - mu_u||_2 / sigma_0 <= singleton_z`)\n",
        "d15_s4",
    )
    src = _replace_once(
        src,
        "        # Step 6: Symmetric common-fate linked-stack merge (`f_co_sym >= 0.70`, vectorized NumPy!)\n",
        "        _k_s5 = int(len(mus))\n"
        "        # Step 6: Symmetric common-fate linked-stack merge (`f_co_sym >= 0.70`, vectorized NumPy!)\n",
        "d15_s5",
    )
    src = _replace_once(
        src,
        "    # Step 7: Canonical `track_id` ordering by `(min_onset_s, min_pitch_midi)`\n",
        "    if enable_post_merges and forced_k is None:\n"
        "        _k_s6 = int(len(mus))\n"
        "    # Step 7: Canonical `track_id` ordering by `(min_onset_s, min_pitch_midi)`\n",
        "d15_s6",
    )
    src = _replace_once(
        src,
        '            "n_cl_edges": sum(len(s) for s in cl_adj) // 2,\n        }',
        '            "n_cl_edges": sum(len(s) for s in cl_adj) // 2,\n'
        '            "k_s1_nodes": int(n_m),\n'
        '            "k_s4": int(_k_s4),\n'
        '            "k_s5": int(_k_s5),\n'
        '            "k_s6": int(_k_s6),\n'
        '            "forced_k_used": (int(forced_k) if forced_k is not None else None),\n'
        "        }",
        "d15_diag",
    )
    ns = dict(s2b_mod.__dict__)
    exec(compile(src, "<d15_inst>", "exec"), ns)
    fn_d15 = ns["assign_tracks_g02s2"]

    src_ex = inspect.getsource(s2b_mod.extract_event_features)
    src_ex = _replace_once(
        src_ex,
        "    also_admission: bool = True,\n) -> Dict[str, np.ndarray]:",
        "    also_admission: bool = True,\n    _iso_sink: Optional[List[bool]] = None,\n) -> Dict[str, np.ndarray]:",
        "ex_sig",
    )
    src_ex = _replace_once(
        src_ex,
        "        if len(iso_vals) > 0 and float(np.max(iso_vals)) == 0.0:\n",
        "        if _iso_sink is not None:\n"
        "            _iso_sink.append(bool(len(iso_vals) == 0 or float(np.max(iso_vals)) == 0.0))\n"
        "        if len(iso_vals) > 0 and float(np.max(iso_vals)) == 0.0:\n",
        "ex_iso",
    )
    ns_ex = dict(s2b_mod.__dict__)
    exec(compile(src_ex, "<ex_inst>", "exec"), ns_ex)
    return fn_d15, ns_ex["extract_event_features"]


def build_instrumented_infer_g04s3(obs_s3: Any, g04_s2: Any) -> Any:
    """Compile `infer_frame_g04s3` copy adding `force_feasible_set` (`ok_tonal` bypass) & `_diag_sink`."""
    obs_s3._get_infer_frame_g04s3(g04_s2)
    src = str(obs_s3._COMPILED_INFER_SRC)
    src = _replace_once(
        src,
        "    s3_stats: Optional[Dict[str, int]] = None,\n) -> Any:",
        "    s3_stats: Optional[Dict[str, int]] = None,\n"
        "    force_feasible_set: Optional[Set[int]] = None,\n"
        "    _s0_diag_sink: Optional[Dict[str, Any]] = None,\n) -> Any:",
        "inf_s0_sig",
    )
    src = _replace_once(
        src,
        "            if ok_tonal:\n                feasible.append(k)\n",
        "            if ok_tonal or (force_feasible_set is not None and k in force_feasible_set):\n"
        "                feasible.append(k)\n"
        "            if _s0_diag_sink is not None:\n"
        "                _s0_diag_sink.setdefault('ok_tonal_set', set())\n"
        "                if ok_tonal: _s0_diag_sink['ok_tonal_set'].add(int(k))\n",
        "inf_s0_ok",
    )
    src = _replace_once(
        src,
        "        cand_s1 = [k for _, k in pre_rank[:14]]\n",
        "        cand_s1 = [k for _, k in pre_rank[:14]]\n"
        "        if force_feasible_set is not None:\n"
        "            _cs = set(cand_s1)\n"
        "            for _kf in sorted(force_feasible_set):\n"
        "                if _kf not in _cs: cand_s1.append(_kf); _cs.add(_kf)\n"
        "        if _s0_diag_sink is not None:\n"
        "            _s0_diag_sink['cand_s1_set'] = set(cand_s1)\n",
        "inf_s0_pr",
    )
    src = _replace_once(
        src,
        "            shortlist.append((sc_pre, k2))\n",
        "            if _s0_diag_sink is not None:\n"
        "                _s0_diag_sink.setdefault('step2_shortlist', set()).add(int(k2))\n"
        "            shortlist.append((sc_pre, k2))\n",
        "inf_s0_s2",
    )
    ns = dict(g04_s2.__dict__)
    ns["is_flanked_12"] = obs_s3.is_flanked_12
    ns["c5_suboct_allows"] = obs_s3.c5_suboct_allows
    ns["eval_b2_candidate"] = obs_s3.eval_b2_candidate
    ns["eval_d2_candidate"] = obs_s3.eval_d2_candidate
    exec(compile(src, "<g04s3_s0_inst>", "exec"), ns)
    return ns["infer_frame_g04s2"]


def eval_step0_clauses(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    cal: Dict[str, Any],
    b1_m: Any,
) -> Dict[int, Dict[str, Any]]:
    """Exact sequential mirror of `g04_s2_observer.py:L705-786` returning per-key clause records."""
    N_B = int(b1_m.N_B)
    ALL_PITCHES = list(b1_m.ALL_PITCHES)
    bmask_harm = cal["bmask_harm"]
    flat_h1 = float(cal["flat_floor_h1"])
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    out: Dict[int, Dict[str, Any]] = {}
    feasible: List[int] = []
    h1_pass = np.zeros(len(ALL_PITCHES), dtype=bool)
    for ki, k in enumerate(ALL_PITCHES):
        p_ref = float(np.max(p_raw_db[ki, 1:4]))
        h1_rel = float(h1_powers[ki] - p_ref) if p_ref > -190.0 else 0.0
        t1 = float(tb_h1[ki])
        ph1 = float(h1_powers[ki])
        dr_h1 = ph1 - p_frame_max
        if k >= 97:
            odd_med = -20.0
            n_real_h = 0
            ok_tonal = (t1 >= 12.0) and (dr_h1 >= -18.0)
            if ok_tonal:
                clause = "pass_step0_hi"
            elif t1 < 12.0:
                clause = "fail_k97_tb_lt12"
            else:
                clause = "fail_k97_dr_lt_m18"
        else:
            odd_vals = [float(tbcr_db[ki, hi]) for hi in (0, 2, 4) if tbcr_db[ki, hi] > -19.0]
            odd_med = float(np.median(odd_vals)) if odd_vals else -20.0
            n_real_h = sum(1 for hi in range(6) if tbcr_db[ki, hi] >= 7.5 and p_raw_db[ki, hi] >= p_frame_max - 36.0)
            c1 = (t1 >= 10.0 and odd_med >= 8.0 and n_real_h >= 2)
            c2 = (t1 >= 7.5 and n_real_h >= 3 and h1_rel >= -10.0 and dr_h1 >= -25.0)
            c3 = (t1 >= 12.0 and n_real_h >= 2 and dr_h1 >= -25.0)
            c4 = (t1 >= 12.0 and h1_rel >= -8.0 and dr_h1 >= -3.0)
            ok_tonal = bool(c1 or c2 or c3 or c4)
            if ok_tonal:
                clause = "pass_step0"
            elif t1 < 7.5:
                clause = "fail_tb_h1_lt7.5"
            elif n_real_h < 2:
                clause = "fail_n_real_h_lt2"
            elif dr_h1 < -25.0 and odd_med < 8.0:
                clause = "fail_dr_lt_m25_and_odd_med"
            elif t1 < 10.0 and n_real_h < 3:
                clause = "fail_tb_7.5_10_nreal_lt3"
            elif h1_rel < -10.0 and t1 < 12.0 and odd_med < 8.0:
                clause = "fail_h1_rel_and_odd_med"
            else:
                clause = "fail_step0_combo"
        hp = bool((h1_rel >= flat_h1) and (t1 >= 6.0))
        h1_pass[ki] = hp
        if ok_tonal:
            feasible.append(k)
        out[int(k)] = {
            "tb_h1": t1,
            "odd_med": odd_med,
            "n_real_h": int(n_real_h),
            "h1_rel": h1_rel,
            "dr_h1_db": dr_h1,
            "ok_tonal": ok_tonal,
            "h1_pass": hp,
            "step0_clause": clause,
            "in_prerank14": False,
        }
    v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
    pre_rank = [
        (float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum + 0.05 * max(0.0, (float(h1_powers[k - 21]) - p_frame_max + 25.0) / 25.0), k)
        for k in feasible if h1_pass[k - 21]
    ]
    if not pre_rank:
        pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
    pre_rank.sort(reverse=True)
    for _, k in pre_rank[:14]:
        out[int(k)]["in_prerank14"] = True
    return out


# ---------------------------------------------------------------------------
# Stage 0 — Dual-Q Pitch-Adaptive Complex Stereo-Whitened Bank (`PA-CSW`)
# ---------------------------------------------------------------------------
def _cov_to_bloch6(C: np.ndarray) -> np.ndarray:
    """Map `2x2` Hermitian covariance `C` (or `(..., 2, 2)`) to `6`-ch Bloch preserving `P6[0]+P6[1]=tr(C)`."""
    pl = np.real(C[..., 0, 0])
    pr = np.real(C[..., 1, 1])
    re_lr = np.real(C[..., 0, 1])
    im_lr = np.imag(C[..., 0, 1])
    pm = 0.5 * (pl + pr + 2.0 * re_lr)
    ps = 0.5 * (pl + pr - 2.0 * re_lr)
    pcp = 0.5 * (pl + pr + 2.0 * im_lr)
    pcm = 0.5 * (pl + pr - 2.0 * im_lr)
    return np.stack([pl, pr, pm, ps, pcp, pcm], axis=-1)


def _stokes_unit_and_eig(C: np.ndarray) -> Tuple[np.ndarray, float, Optional[float]]:
    """Return `(u_3d, tr_C, lam1_over_lam2)` with exact degree-`0` invariance and zero-guards."""
    tr = float(np.real(C[0, 0] + C[1, 1]))
    if tr <= 0.0:
        return np.zeros(3, dtype=np.float64), 0.0, None
    s1 = float(np.real(C[0, 0] - C[1, 1])) / tr
    s2 = float(2.0 * np.real(C[0, 1])) / tr
    s3 = float(2.0 * np.imag(C[0, 1])) / tr
    u = np.array([s1, s2, s3], dtype=np.float64)
    evs = np.linalg.eigvalsh(0.5 * (C + C.conj().T))
    l2 = max(float(evs[0]), 0.0)
    l1 = max(float(evs[1]), 0.0)
    ratio = None if l2 <= 1e-18 * tr else min(l1 / l2, 1e6)
    return u, tr, ratio


def _snr_sp_from_cov(C: np.ndarray, B: np.ndarray, p_ref: float, eta: float = ETA_PA_CSW) -> float:
    """Exact degree-`0` `10 log10 lambda_max(B_reg^{-1/2} C B_reg^{-1/2})` with homogeneous loading."""
    Ch = 0.5 * (C + C.conj().T)
    Bh = 0.5 * (B + B.conj().T)
    tr_c = float(np.real(Ch[0, 0] + Ch[1, 1]))
    tr_b = float(np.real(Bh[0, 0] + Bh[1, 1]))
    if tr_c <= 0.0 and tr_b <= 0.0:
        return 0.0
    reg = eta * max(tr_b, tr_c, p_ref)
    if reg <= 0.0:
        return 0.0
    Breg = Bh + reg * np.eye(2, dtype=np.complex128)
    evals, evecs = np.linalg.eigh(Breg)
    evals = np.maximum(evals, reg * 1e-12)
    inv_sqrt = (evecs / np.sqrt(evals)[None, :]) @ evecs.conj().T
    M = inv_sqrt @ Ch @ inv_sqrt
    M = 0.5 * (M + M.conj().T)
    lam_max = float(np.max(np.linalg.eigvalsh(M)))
    if lam_max <= 0.0:
        return -100.0
    return float(10.0 * math.log10(lam_max))


def _demod_frames(wav: np.ndarray, sr: int, centers: np.ndarray, freq_hz: float, L_samp: int, win: np.ndarray, w_norm: float) -> np.ndarray:
    """Return `Z` shape `(M, 2)` complex128 with `|Z|^2 = A^2 / 2` for `A cos(2 pi f t + phi)`."""
    n_s = len(wav)
    half = L_samp // 2
    idx_rel = np.arange(L_samp, dtype=np.float64) - half
    osc = (win * np.exp((-2j * math.pi * freq_hz / float(sr)) * idx_rel)) * w_norm  # (L,)
    M = len(centers)
    Z = np.zeros((M, 2), dtype=np.complex128)
    for mi, c in enumerate(centers):
        s0 = int(c) - half
        s1 = s0 + L_samp
        if s0 >= 0 and s1 <= n_s:
            seg = wav[s0:s1]
            Z[mi, 0] = np.dot(seg[:, 0], osc)
            Z[mi, 1] = np.dot(seg[:, 1], osc)
        else:
            a0 = max(0, s0)
            a1 = min(n_s, s1)
            if a1 > a0:
                o0 = a0 - s0
                o1 = o0 + (a1 - a0)
                seg = wav[a0:a1]
                Z[mi, 0] = np.dot(seg[:, 0], osc[o0:o1])
                Z[mi, 1] = np.dot(seg[:, 1], osc[o0:o1])
    return Z


class WinCache:
    def __init__(self) -> None:
        self._d: Dict[int, Tuple[np.ndarray, float]] = {}

    def get(self, L: int) -> Tuple[np.ndarray, float]:
        v = self._d.get(L)
        if v is None:
            w = np.hanning(L).astype(np.float64)
            sw = max(float(np.sum(w)), 1e-30)
            v = (w, math.sqrt(2.0) / sw)
            self._d[L] = v
        return v


def pa_csw_cov_at_freq(
    wav: np.ndarray,
    sr: int,
    centers: np.ndarray,
    freq_hz: float,
    n_cyc: float,
    wcache: WinCache,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute `(C, B, Z_sig)` at `freq_hz` (`None` if `freq_hz >= 0.5 * sr` or `<= 5 Hz`)."""
    f_nyq = 0.5 * float(sr)
    if freq_hz <= 5.0 or freq_hz >= f_nyq - 1.0:
        return None
    L_s = float(np.clip(n_cyc / freq_hz, 0.024, 0.280))
    L_samp = max(16, int(round(L_s * sr)))
    win, w_norm = wcache.get(L_samp)
    Z_sig = _demod_frames(wav, sr, centers, freq_hz, L_samp, win, w_norm)
    C = (Z_sig.T @ Z_sig.conj()) / float(max(len(centers), 1))
    # Off-harmonic guard sidebands strictly outside Hann mainlobe first null (`+-2/L, +-2.5/L`)
    df_null = float(sr) / float(L_samp)
    b_list: List[np.ndarray] = []
    for mult in (-2.5, -2.0, 2.0, 2.5):
        fb = freq_hz + mult * df_null
        if 8.0 < fb < f_nyq - 1.0:
            Zb = _demod_frames(wav, sr, centers, fb, L_samp, win, w_norm)
            b_list.append(Zb)
    if not b_list:
        B = np.zeros((2, 2), dtype=np.complex128)
    else:
        Z_all = np.vstack(b_list)
        B = (Z_all.T @ Z_all.conj()) / float(len(Z_all))
    return C, B, Z_sig


def cluster_probe_centers(tc: float, t_nxt: float, dur_total: float, sr: int, n_frames: int = 5) -> np.ndarray:
    """Build `n_frames >= 2` `5 ms`-spaced probe centers strictly inside `[tc + 0.025, t_hi]`."""
    dur = max(0.05, t_nxt - tc)
    t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
    lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
    hi_t = max(lo_t, min(t_hi, max(0.0, dur_total - 0.01)))
    if hi_t - lo_t >= 0.020:
        ts = np.linspace(lo_t, hi_t, n_frames)
    else:
        mid = 0.5 * (lo_t + hi_t)
        ts = np.clip(mid + (np.arange(n_frames) - n_frames // 2) * 0.005, 0.0, max(0.0, dur_total - 0.005))
    return np.clip(np.round(ts * sr).astype(np.int64), 0, max(0, int(round(dur_total * sr)) - 1))


class FastPaCswBank:
    """Bucketed `rfft` `PA-CSW` bank covering all `N_B` `S3_CENTERS` for Stage 2 `F3_SKIRT` cross."""

    def __init__(self, sr: int, centers_hz: np.ndarray, key_h_band: np.ndarray, n_cyc: float = 10.0) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(sr)
        self.centers_hz = np.asarray(centers_hz, dtype=np.float64)
        self.key_h_band = np.asarray(key_h_band, dtype=np.int32)
        self.n_b = len(self.centers_hz)
        # Quantize `L(f)` into exact `0.024 s` for high freq + 18 log-spaced buckets in `[0.024, 0.280] s`
        grid_L = np.geomspace(0.024, 0.280, 19)
        L_raw = np.clip(n_cyc / np.maximum(self.centers_hz, 1.0), 0.024, 0.280)
        b_assign = np.argmin(np.abs(np.log(L_raw[:, None] / grid_L[None, :])), axis=1)
        self.buckets: List[Dict[str, Any]] = []
        for bi_g in sorted(set(int(x) for x in b_assign)):
            idxs = np.flatnonzero((b_assign == bi_g) & (self.centers_hz < self.f_nyq - 1.0))
            if len(idxs) == 0:
                continue
            L_s = float(grid_L[bi_g])
            L_samp = max(16, int(round(L_s * sr)))
            nfft = 1 << int(math.ceil(math.log2(max(2 * L_samp, 2048))))
            win = np.hanning(L_samp).astype(np.float64)
            scale = 2.0 / (max(float(np.sum(win)), 1e-30) ** 2)
            df = float(sr) / float(nfft)
            df_null = float(sr) / float(L_samp)
            fcs = self.centers_hz[idxs]
            sig_bins = np.clip(np.round(fcs / df).astype(np.int64), 1, nfft // 2 - 1)
            bg_bins_list = []
            for mult in (-2.5, -2.0, 2.0, 2.5):
                bb = np.clip(np.round((fcs + mult * df_null) / df).astype(np.int64), 1, nfft // 2 - 1)
                bg_bins_list.append(bb)
            self.buckets.append({
                "idxs": idxs, "L_samp": L_samp, "nfft": nfft, "win": win,
                "scale": scale, "df": df, "sig_bins": sig_bins,
                "bg_bins": np.stack(bg_bins_list, axis=1),  # (K, 4)
            })
        # Precompute `88` key H1 bin pointers for fast sub-bin peak estimate
        self.h1_hz = np.array([midi_to_hz(k) for k in range(21, 109)], dtype=np.float64)

    def extract_cluster(self, wav: np.ndarray, centers: np.ndarray, p_ref: float) -> Tuple[Dict[str, Any], np.ndarray]:
        """Return `(frame_dict_for_f3, snr_sp_88)` where `v6` has exact `(6, 2*N_B)` `P6[0]+P6[1]=tr(C)`."""
        n_s = len(wav)
        M = len(centers)
        v6 = np.zeros((6, 2 * self.n_b), dtype=np.float64)
        snr_b = np.zeros(self.n_b, dtype=np.float64)
        for bk in self.buckets:
            L = bk["L_samp"]
            half = L // 2
            win = bk["win"]
            nfft = bk["nfft"]
            bufL = np.zeros((M, L), dtype=np.float64)
            bufR = np.zeros((M, L), dtype=np.float64)
            for mi, c in enumerate(centers):
                s0 = int(c) - half
                s1 = s0 + L
                a0 = max(0, s0)
                a1 = min(n_s, s1)
                if a1 > a0:
                    o0 = a0 - s0
                    o1 = o0 + (a1 - a0)
                    bufL[mi, o0:o1] = wav[a0:a1, 0] * win[o0:o1]
                    bufR[mi, o0:o1] = wav[a0:a1, 1] * win[o0:o1]
            ZL = np.fft.rfft(bufL, n=nfft, axis=1)
            ZR = np.fft.rfft(bufR, n=nfft, axis=1)
            sc = bk["scale"]
            sb = bk["sig_bins"]
            bb = bk["bg_bins"]  # (K, 4)
            idxs = bk["idxs"]
            # Signal covariance (K, 2, 2)
            zLs = ZL[:, sb]  # (M, K)
            zRs = ZR[:, sb]
            cLL = np.mean(zLs.real * zLs.real + zLs.imag * zLs.imag, axis=0) * sc
            cRR = np.mean(zRs.real * zRs.real + zRs.imag * zRs.imag, axis=0) * sc
            cLR = np.mean(zLs * np.conj(zRs), axis=0) * sc
            # Background covariance (K, 2, 2)
            zLb = ZL[:, bb]  # (M, K, 4)
            zRb = ZR[:, bb]
            bLL = np.mean(zLb.real * zLb.real + zLb.imag * zLb.imag, axis=(0, 2)) * sc
            bRR = np.mean(zRb.real * zRb.real + zRb.imag * zRb.imag, axis=(0, 2)) * sc
            bLR = np.mean(zLb * np.conj(zRb), axis=(0, 2)) * sc

            C_arr = np.zeros((len(idxs), 2, 2), dtype=np.complex128)
            B_arr = np.zeros((len(idxs), 2, 2), dtype=np.complex128)
            C_arr[:, 0, 0] = cLL; C_arr[:, 1, 1] = cRR; C_arr[:, 0, 1] = cLR; C_arr[:, 1, 0] = np.conj(cLR)
            B_arr[:, 0, 0] = bLL; B_arr[:, 1, 1] = bRR; B_arr[:, 0, 1] = bLR; B_arr[:, 1, 0] = np.conj(bLR)
            v6[:, idxs] = _cov_to_bloch6(C_arr).T
            v6[:, self.n_b + idxs] = _cov_to_bloch6(B_arr).T
            for j, b_idx in enumerate(idxs):
                snr_b[b_idx] = _snr_sp_from_cov(C_arr[j], B_arr[j], p_ref, ETA_PA_CSW)

        tot_h = v6[0, :self.n_b] + v6[1, :self.n_b]
        tot_b = v6[0, self.n_b:] + v6[1, self.n_b:]
        p_raw_db = np.full((88, 12), -200.0, dtype=np.float64)
        tbcr_db = np.full((88, 12), -20.0, dtype=np.float64)
        snr_88 = np.zeros(88, dtype=np.float64)
        for ki in range(88):
            b0 = int(self.key_h_band[ki, 0])
            if b0 >= 0:
                snr_88[ki] = float(snr_b[b0])
            for hi in range(12):
                bj = int(self.key_h_band[ki, hi])
                if bj >= 0:
                    ph = max(float(tot_h[bj]), 1e-300)
                    pb = max(float(tot_b[bj]), 1e-300)
                    p_raw_db[ki, hi] = 10.0 * math.log10(ph / (2.0 * FS_REF * FS_REF))
                    tbcr_db[ki, hi] = 10.0 * math.log10(ph / pb)
        t_sp = float(centers[-1] - centers[0]) / float(self.sr) if M >= 2 else 0.0
        fr = {
            "v6": v6,
            "p_raw_db": p_raw_db,
            "tbcr_db": tbcr_db,
            "f_peak_h1": self.h1_hz.copy(),
            "h1_is_peak": np.ones(88, dtype=bool),
            "mod_band_db": np.zeros(self.n_b, dtype=np.float64),
            "n_frames": max(1, M),
            "t_span": t_sp,
        }
        return fr, snr_88


# ---------------------------------------------------------------------------
# Stage 0b — 6 Orthogonal Degree-0 Gain-Invariant Internal Families (A-I)
# ---------------------------------------------------------------------------
def _hz_to_erb(f_hz: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(1.0 + 0.00437 * np.maximum(f_hz, 0.0))


def _clip_recurrence_features(wav: np.ndarray, sr: int, wcache: WinCache) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `50 ms`-hop 88-key degree-`0` normalized log-energy frames for Family `G` recurrence."""
    hop = max(1, int(round(0.050 * sr)))
    n_s = len(wav)
    n_fr = max(1, n_s // hop)
    times = (np.arange(n_fr) * hop + hop // 2).astype(np.float64) / float(sr)
    nfft = 4096
    L = min(nfft, int(round(0.092 * sr)))
    win = np.hanning(L).astype(np.float64)
    half = L // 2
    df = float(sr) / float(nfft)
    bins = np.clip(np.round(np.array([midi_to_hz(k) for k in range(21, 109)]) / df).astype(np.int64), 1, nfft // 2 - 1)
    # Multi-harmonic (`h=1,2`) power for robustness (L <-> R symmetric!)
    bins2 = np.clip(bins * 2, 1, nfft // 2 - 1)
    E = np.zeros((n_fr, 88), dtype=np.float64)
    for fi in range(n_fr):
        c = fi * hop + hop // 2
        s0 = c - half; s1 = s0 + L
        a0 = max(0, s0); a1 = min(n_s, s1)
        if a1 <= a0:
            continue
        bL = np.zeros(L, dtype=np.float64); bR = np.zeros(L, dtype=np.float64)
        o0 = a0 - s0; o1 = o0 + (a1 - a0)
        bL[o0:o1] = wav[a0:a1, 0] * win[o0:o1]
        bR[o0:o1] = wav[a0:a1, 1] * win[o0:o1]
        pL = np.abs(np.fft.rfft(bL, n=nfft)) ** 2
        pR = np.abs(np.fft.rfft(bR, n=nfft)) ** 2
        pt = pL + pR
        E[fi] = pt[bins] + 0.35 * pt[bins2]
    # Exact degree-0 normalization: divide each frame by frame mean (zero-guarded)
    fmean = np.mean(E, axis=1, keepdims=True)
    # `z_norm` is per-key contrast `E / fmean` (0 if frame silent)
    z_norm = np.where(fmean > 0.0, E / np.where(fmean > 0.0, fmean, 1.0), 0.0)
    # Log-compressed unit-L2 embedding for cosine similarity (homogeneous floor = 1e-4 since mean=1)
    emb = np.where(fmean > 0.0, np.log(z_norm + 1e-4) - math.log(1e-4), 0.0)
    enorm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_u = np.where(enorm > 0.0, emb / np.where(enorm > 0.0, enorm, 1.0), 0.0)
    return times, emb_u, z_norm


def _compute_bicoherence_hpl(
    wav: np.ndarray,
    sr: int,
    f1: float,
    tc_list: Sequence[float],
    dur_total: float,
) -> Tuple[Optional[float], Optional[float], int]:
    """Hinich-normalized squared bicoherence `b^2(f1, f1)` & `B_k`-detrended circular HPL.

    - Requires `n_seg >= 4` overlapping segments and `2 * f1 < 0.5 * sr`; else returns `(None, None, n_seg)`.
    - Strictly `L <-> R` symmetrized, exact `0.5x` degree-`0` gain invariant, `0`-guarded (never `NaN`).
    """
    f_nyq = 0.5 * float(sr)
    if f1 <= 10.0 or 2.0 * f1 >= f_nyq - 1.0:
        return None, None, 0
    n_s = len(wav)
    L_s = float(np.clip(8.0 / f1, 0.040, 0.160))
    L = max(32, int(round(L_s * sr)))
    if L > n_s:
        return None, None, 0
    hop = max(16, L // 2)
    win = np.hanning(L).astype(np.float64)
    idx = np.arange(L, dtype=np.float64) - (L // 2)
    e1 = win * np.exp((-2j * math.pi * f1 / float(sr)) * idx)
    e2 = win * np.exp((-2j * math.pi * (2.0 * f1) / float(sr)) * idx)
    # Collect segment centers round-robin across `tc_list` so recurrent `G` anchors contribute independent hits
    per_anchor: List[List[int]] = []
    seen: Set[int] = set()
    max_per = 3 if len(tc_list) >= 4 else (4 if len(tc_list) >= 2 else 12)
    for t_anchor in tc_list:
        t0 = max(0.0, t_anchor + 0.02)
        t1 = min(dur_total - 0.01, t_anchor + 0.45)
        c = int(round(t0 * sr))
        c_end = int(round(t1 * sr))
        al: List[int] = []
        while c <= c_end and len(al) < max_per:
            if c - L // 2 >= 0 and c - L // 2 + L <= n_s:
                bk = c // hop
                if bk not in seen:
                    seen.add(bk)
                    al.append(c)
            c += hop
        if al:
            per_anchor.append(al)
    used_c: List[int] = []
    for k_i in range(max_per):
        for al in per_anchor:
            if k_i < len(al) and len(used_c) < 24:
                used_c.append(al[k_i])
    n_seg = len(used_c)
    if n_seg < 4:
        return None, None, n_seg
    b2_num_sum = 0.0
    b2_den_sum = 0.0
    hpl_num_sum = 0.0
    hpl_den_sum = 0.0
    for ch in (0, 1):
        z1 = np.empty(n_seg, dtype=np.complex128)
        z2 = np.empty(n_seg, dtype=np.complex128)
        for si, c in enumerate(used_c):
            s0 = c - L // 2
            seg = wav[s0 : s0 + L, ch]
            z1[si] = np.dot(seg, e1)
            z2[si] = np.dot(seg, e2)
        # Energy-weighted Hinich squared bicoherence (exact degree-0, L<->R symmetric, hard-pan safe)
        num = abs(np.mean((z1 * z1) * np.conj(z2))) ** 2
        den = float(np.mean(np.abs(z1 * z1) ** 2) * np.mean(np.abs(z2) ** 2))
        if den > 0.0:
            b2_num_sum += min(num, den)
            b2_den_sum += den
        # Wrapped circular cross-harmonic PLV detrended for linear `B_k > 0` / vibrato phase slope
        a1 = np.abs(z1); a2 = np.abs(z2)
        valid = (a1 > 0.0) & (a2 > 0.0)
        w_ch = float(np.mean(a1 * a2))
        if int(np.sum(valid)) >= 4 and w_ch > 0.0:
            u = ((z2[valid] / a2[valid]) * np.conj(z1[valid] / a1[valid]) ** 2)
            step = np.sum(u[1:] * np.conj(u[:-1]))
            if abs(step) > 0.0:
                w_lin = cmath_phase(step)
                u_det = u * np.exp(-1j * w_lin * np.arange(len(u), dtype=np.float64))
                hpl_num_sum += w_ch * float(np.clip(abs(np.mean(u_det)), 0.0, 1.0))
                hpl_den_sum += w_ch
    b2_out = float(np.clip(b2_num_sum / b2_den_sum, 0.0, 1.0)) if b2_den_sum > 0.0 else 0.0
    hpl_out = float(np.clip(hpl_num_sum / hpl_den_sum, 0.0, 1.0)) if hpl_den_sum > 0.0 else 0.0
    return b2_out, hpl_out, n_seg


def cmath_phase(z: complex) -> float:
    return math.atan2(float(np.imag(z)), float(np.real(z)))


def compute_stage0b_cluster(
    wav: np.ndarray,
    sr: int,
    tc: float,
    t_nxt: float,
    dur_total: float,
    p_ref: float,
    rec_times: np.ndarray,
    rec_emb: np.ndarray,
    rec_znorm: np.ndarray,
    query_keys: Sequence[int],
) -> Dict[int, Dict[str, Optional[float]]]:
    """Compute exact degree-`0` gain-invariant Stage 0b scores for `query_keys` at cluster `tc`.

    Returns `{k: {B_frft_ridge, C_gd_scat, E_mod_plv, F_bicoh_hpl, F_b2, F_1mb2, F_hpl, F_nseg,
                  G_recurrence, G_best_t, I_erb_smr}}`.
    """
    n_s = len(wav)
    f_nyq = 0.5 * float(sr)
    out: Dict[int, Dict[str, Optional[float]]] = {}
    if not query_keys:
        return out

    # Shared local segment for `B` (FrFT/chirplet), `C` (GD + wavelet scattering), and `I` (ERB SMR)
    t_c = min(tc + 0.06, max(0.0, dur_total - 0.02))
    c_samp = int(round(t_c * sr))
    L_loc = max(512, int(round(0.120 * sr)))
    half = L_loc // 2
    seg_L = np.zeros(L_loc, dtype=np.float64)
    seg_R = np.zeros(L_loc, dtype=np.float64)
    s0 = c_samp - half; s1 = s0 + L_loc
    a0 = max(0, s0); a1 = min(n_s, s1)
    if a1 > a0:
        o0 = a0 - s0; o1 = o0 + (a1 - a0)
        seg_L[o0:o1] = wav[a0:a1, 0]
        seg_R[o0:o1] = wav[a0:a1, 1]
    e_loc = float(np.sum(seg_L * seg_L + seg_R * seg_R))
    norm_loc = math.sqrt(e_loc) if e_loc > 0.0 else 0.0

    # Precompute `B` chirplet spectra across 5 tilt rates (semitones per `0.1 s`: `-1, -0.5, 0, +0.5, +1`)
    win_loc = np.hanning(L_loc).astype(np.float64)
    nfft_loc = 1 << int(math.ceil(math.log2(max(2 * L_loc, 4096))))
    df_loc = float(sr) / float(nfft_loc)
    t_rel = (np.arange(L_loc, dtype=np.float64) - half) / float(sr)
    # 5 frequency-independent linear chirp rates `alpha` (Hz/s) scaled nicely around mid-register;
    # for exact FrFT tilt per key, compute 5-rate FFTs on `seg * exp(-i pi alpha t^2)`
    alphas = (-80.0, -30.0, 0.0, 30.0, 80.0)
    chirp_p: List[np.ndarray] = []
    if e_loc > 0.0:
        wL = seg_L * win_loc; wR = seg_R * win_loc
        for al in alphas:
            if al == 0.0:
                zL0 = np.fft.rfft(wL, n=nfft_loc)
                zR0 = np.fft.rfft(wR, n=nfft_loc)
                p0 = (zL0.real ** 2 + zL0.imag ** 2) + (zR0.real ** 2 + zR0.imag ** 2)
            else:
                ph = np.exp((-1j * math.pi * al) * (t_rel * t_rel))
                zL_c = np.fft.fft(wL * ph, n=nfft_loc)[: nfft_loc // 2 + 1]
                zR_c = np.fft.fft(wR * ph, n=nfft_loc)[: nfft_loc // 2 + 1]
                p0 = (zL_c.real ** 2 + zL_c.imag ** 2) + (zR_c.real ** 2 + zR_c.imag ** 2)
            chirp_p.append(p0)
        zL_base = np.fft.rfft(wL, n=nfft_loc)
        zR_base = np.fft.rfft(wR, n=nfft_loc)
    else:
        zL_base = np.zeros(nfft_loc // 2 + 1, dtype=np.complex128)
        zR_base = np.zeros(nfft_loc // 2 + 1, dtype=np.complex128)
        for _ in alphas:
            chirp_p.append(np.zeros(nfft_loc // 2 + 1, dtype=np.float64))

    # Precompute `I` pure-relative ERB/Bark masking curve (NO fixed absolute-SPL TQ(f)!)
    freqs_loc = np.arange(nfft_loc // 2 + 1, dtype=np.float64) * df_loc
    p_tot_loc = chirp_p[2]  # alpha = 0 (L+R symmetric)
    erb_centers = np.linspace(float(_hz_to_erb(np.array([25.0]))[0]), float(_hz_to_erb(np.array([min(16000.0, f_nyq - 10.0)]))[0]), 40)
    erb_bins = _hz_to_erb(freqs_loc)
    E_erb = np.zeros(len(erb_centers), dtype=np.float64)
    if e_loc > 0.0:
        assign_e = np.argmin(np.abs(erb_bins[:, None] - erb_centers[None, :]), axis=1)
        for ei in range(len(erb_centers)):
            E_erb[ei] = float(np.sum(p_tot_loc[assign_e == ei]))
        # Schroeder/Zwicker spreading matrix excluding self-band (`d != 0`) so `SMR` measures masking by OTHER bands
        diff_e = erb_centers[:, None] - erb_centers[None, :]  # target - masker
        spread_db = np.where(diff_e > 0.0, -24.0 * diff_e, np.where(diff_e < 0.0, 12.0 * diff_e, -200.0))
        S_mat = 10.0 ** (spread_db / 10.0)
        E_mask = S_mat @ E_erb  # homogeneous degree-`+2`!
    else:
        E_mask = np.zeros(len(erb_centers), dtype=np.float64)

    # Precompute `G` top-3 recurrent timestamps with strict anti-self-match `|dt| > 0.5 s`
    g_fi = int(np.argmin(np.abs(rec_times - t_c))) if len(rec_times) > 0 else 0
    if len(rec_times) > 0 and float(np.linalg.norm(rec_emb[g_fi])) > 0.0:
        sims = rec_emb @ rec_emb[g_fi]
        valid_g = np.abs(rec_times - t_c) > 0.5
        if np.any(valid_g):
            v_idx = np.flatnonzero(valid_g)
            v_sims = sims[v_idx]
            order = np.argsort(-v_sims)[:3]
            top_g_idx = v_idx[order]
            top_g_sim = np.maximum(v_sims[order], 0.0)
            rec_anchors = [float(rec_times[ii]) for ii in top_g_idx if float(sims[ii]) > 0.1]
        else:
            top_g_idx = np.zeros(0, dtype=np.int64)
            top_g_sim = np.zeros(0, dtype=np.float64)
            rec_anchors = []
    else:
        top_g_idx = np.zeros(0, dtype=np.int64)
        top_g_sim = np.zeros(0, dtype=np.float64)
        rec_anchors = []

    # Precompute `C` & `E` short-time `5 ms`-hop magnitude/complex bank over `[tc, tc + 0.5 s]`
    hop_e = max(1, int(round(0.005 * sr)))
    n_e = 64  # `320 ms` window at `5 ms` hop -> covers `2-18 Hz` modulation nicely
    t_e_start = min(tc, max(0.0, dur_total - n_e * 0.005))
    c_e0 = int(round(t_e_start * sr))
    nfft_e = 2048
    L_e = min(nfft_e, int(round(0.032 * sr)))
    half_e = L_e // 2
    win_e = np.hanning(L_e).astype(np.float64)
    df_e = float(sr) / float(nfft_e)
    env_mag = np.zeros((n_e, nfft_e // 2 + 1), dtype=np.float64)
    if e_loc > 0.0:
        for ei in range(n_e):
            cc = c_e0 + ei * hop_e
            a0e = max(0, cc - half_e); a1e = min(n_s, cc - half_e + L_e)
            if a1e <= a0e:
                continue
            bL = np.zeros(L_e, dtype=np.float64); bR = np.zeros(L_e, dtype=np.float64)
            o0e = a0e - (cc - half_e); o1e = o0e + (a1e - a0e)
            bL[o0e:o1e] = wav[a0e:a1e, 0] * win_e[o0e:o1e]
            bR[o0e:o1e] = wav[a0e:a1e, 1] * win_e[o0e:o1e]
            zLe = np.fft.rfft(bL, n=nfft_e); zRe = np.fft.rfft(bR, n=nfft_e)
            env_mag[ei] = np.sqrt((zLe.real ** 2 + zLe.imag ** 2) + (zRe.real ** 2 + zRe.imag ** 2))
    # Modulation frequency axis (`5 ms` hop -> `200 Hz` sr; bins in `2..18 Hz`)
    mod_freqs = np.fft.rfftfreq(n_e, d=float(hop_e) / float(sr))
    mod_mask = (mod_freqs >= 2.0) & (mod_freqs <= 18.0)

    # Morlet-like 2nd-order scattering frequency for `C` (`4` & `12 Hz` normalized envelope ratios `S2/S1`)
    s2_mask = (mod_freqs >= 3.0) & (mod_freqs <= 24.0)

    p_ref_loc = float(np.mean(p_tot_loc)) * 1e-10 if e_loc > 0.0 else 0.0
    p_ref_erb = float(np.mean(E_erb)) * 1e-10 if e_loc > 0.0 else 0.0

    for k in query_keys:
        f1 = midi_to_hz(k)
        if f1 >= f_nyq - 1.0:
            out[int(k)] = {f: None for f in STAGE0B_FAMS}
            out[int(k)].update({"F_b2": None, "F_1mb2": None, "F_hpl": None, "F_nseg": None, "G_best_t": None})
            continue
        b_idx = int(np.clip(round(f1 / df_loc), 2, len(freqs_loc) - 3))
        if e_loc <= 0.0:
            b_score = 0.0
            c_score = 0.0
            e_score = 0.0
            i_score = 0.0
        else:
            # (i) Family B: FrFT/chirplet peak-to-sideband contrast (max across 5 tilt rates)
            best_b = 0.0
            for cp in chirp_p:
                pk = float(np.max(cp[b_idx - 1 : b_idx + 2]))
                sb_lo = float(np.mean(cp[max(1, b_idx - 10) : max(2, b_idx - 4)]))
                sb_hi = float(np.mean(cp[min(len(cp) - 2, b_idx + 5) : min(len(cp), b_idx + 11)]))
                bg = 0.5 * (sb_lo + sb_hi) + p_ref_loc
                if bg > 0.0:
                    val = pk / bg
                    if val > best_b:
                        best_b = val
            b_score = float(10.0 * math.log10(max(best_b, 1e-10))) if best_b > 0.0 else 0.0

            # (ii) Family C: group-delay arrival phase consistency + normalized scattering `S1/||x||`, `S2/S1`
            gd_vals = []
            for zb in (zL_base, zR_base):
                sl = zb[b_idx - 2 : b_idx + 3]
                num_g = abs(np.sum(sl[1:] * np.conj(sl[:-1])))
                den_g = float(np.sum(np.abs(sl[1:]) * np.abs(sl[:-1])))
                gd_vals.append(num_g / den_g if den_g > 0.0 else 0.0)
            gd_coh = 0.5 * (gd_vals[0] + gd_vals[1])
            be = int(np.clip(round(f1 / df_e), 1, env_mag.shape[1] - 1))
            env1 = env_mag[:, be]
            s1 = float(np.mean(env1))
            s1_norm = (s1 / (norm_loc * math.sqrt(L_e))) if (s1 > 0.0 and norm_loc > 0.0) else 0.0
            if s1 > 0.0:
                sp_e = np.abs(np.fft.rfft(env1))
                s2_ratio = float(np.mean(sp_e[s2_mask])) / (s1 * n_e) if np.any(s2_mask) else 0.0
            else:
                s2_ratio = 0.0
            # Stable tonal scattering score: high `gd_coh`, low transient modulation `S2/S1`
            c_score = float(gd_coh * (1.0 / (1.0 + s2_ratio)) * min(1.0 + 10.0 * s1_norm, 2.0))

            # (iii) Family E: `2-18 Hz` modulation spectrum with homogeneous `eps` & cross-partial `PLV_mod`
            if s1 > 0.0:
                eps_h1 = 1e-4 * s1
                m1 = np.fft.rfft(np.log(env1 + eps_h1))
                m1_band = m1[mod_mask]
                plv_list: List[float] = []
                for h_i in (2, 3, 4):
                    if h_i * f1 >= f_nyq - 1.0:
                        continue
                    bh = int(np.clip(round(h_i * f1 / df_e), 1, env_mag.shape[1] - 1))
                    eh = env_mag[:, bh]
                    sh = float(np.mean(eh))
                    if sh > 0.0:
                        mh = np.fft.rfft(np.log(eh + 1e-4 * sh))[mod_mask]
                        p_prod = m1_band * np.conj(mh)
                        a_prod = np.abs(p_prod)
                        okm = a_prod > 0.0
                        if np.any(okm):
                            plv_list.append(float(abs(np.mean(p_prod[okm] / a_prod[okm]))))
                plv_mod = float(np.mean(plv_list)) if plv_list else 0.0
                mod_e_tot = float(np.sum(np.abs(m1[1:]) ** 2))
                mod_e_band = float(np.sum(np.abs(m1_band) ** 2))
                mod_frac = mod_e_band / mod_e_tot if mod_e_tot > 0.0 else 0.0
                e_score = float(0.5 * plv_mod + 0.5 * mod_frac)
            else:
                e_score = 0.0

            # (vi) Family I: pure-relative ERB/Bark `SMR_dB` (NO fixed absolute-SPL `TQ(f)`!)
            ek = int(np.argmin(np.abs(erb_centers - float(_hz_to_erb(np.array([f1]))[0]))))
            esig = float(E_erb[ek])
            emask = float(E_mask[ek])
            if esig <= 0.0 and emask <= 0.0:
                i_score = 0.0
            else:
                i_score = float(10.0 * math.log10(max(esig, p_ref_erb * 1e-6) / max(emask, p_ref_erb)))

        # (v) Family G: song-wide recurrence (`|dt| > 0.5 s`, non-causal clip context)
        ki = int(k) - 21
        if len(top_g_idx) > 0 and 0 <= ki < 88:
            g_vals = top_g_sim * rec_znorm[top_g_idx, ki]
            best_gi = int(np.argmax(g_vals))
            g_score = float(g_vals[best_gi])
            g_best_t = float(rec_times[top_g_idx[best_gi]]) if g_score > 0.0 else None
        else:
            g_score = 0.0
            g_best_t = None

        # (iv) Family F: Hinich bicoherence (`n_seg >= 4`, local + `G` recurrent pool) & detrended circular HPL
        b2, hpl, nseg = _compute_bicoherence_hpl(wav, sr, f1, [tc] + rec_anchors, dur_total)
        # Note: for detection of tonal note vs noise, `max(b2, hpl)` is strong; for `octave_doubled_0_p12` vs overtone, `1 - b2` is logged too!
        f_score = (0.5 * (b2 + hpl)) if (b2 is not None and hpl is not None) else None

        out[int(k)] = {
            "B_frft_ridge": b_score,
            "C_gd_scat": c_score,
            "E_mod_plv": e_score,
            "F_bicoh_hpl": f_score,
            "F_b2": b2,
            "F_1mb2": (1.0 - b2) if b2 is not None else None,
            "F_hpl": hpl,
            "F_nseg": float(nseg),
            "G_recurrence": g_score,
            "G_best_t": g_best_t,
            "I_erb_smr": i_score,
        }
    return out


# ---------------------------------------------------------------------------
# Matching, AUROC & Chance-Corrected Octave Shuffle Helpers
# ---------------------------------------------------------------------------
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    ok = np.isfinite(ys)
    yt = yt[ok]; ys = ys[ok]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    # Mann-Whitney U with exact tie handling (average ranks)
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]; yt_s = yt[order]
    n = len(ys_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    r_pos = float(np.sum(ranks[yt_s == 1]))
    u = r_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u / float(n_pos * n_neg))


def bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, seed: int = BOOT_CI_SEED, B: int = BOOT_CI_B) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    est = compute_auroc(y_true, y_score)
    if est is None:
        return None, None, None
    yt = np.asarray(y_true, dtype=np.int32); ys = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.flatnonzero(yt == 1); neg_idx = np.flatnonzero(yt == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return est, None, None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        a = compute_auroc(np.concatenate([np.ones(len(pi), dtype=np.int32), np.zeros(len(ni), dtype=np.int32)]),
                          np.concatenate([ys[pi], ys[ni]]))
        if a is not None:
            vals.append(a)
    if not vals:
        return est, None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def chance_corrected_octave(
    pred_sets: Sequence[Set[int]],
    gt_sets: Sequence[Set[int]],
    seed: int = SHUFFLE_SEED,
    B: int = SHUFFLE_B,
) -> Dict[str, Any]:
    """Compute exact `snd`, `oct`, confusion counts, and `12`-class random-shuffle chance baseline."""
    s_tp = s_fp = s_fn = 0
    o_tp = o_fp = o_fn = 0
    conf = {"exact_snd": 0, "pm12": 0, "pm24": 0, "pm7_pm19": 0, "other_pc": 0, "fn": 0}
    # Pool of all non-exact predicted pitch classes across frames (for distribution-preserving companion)
    fp_pc_pool: List[int] = []
    for pr, gt in zip(pred_sets, gt_sets):
        s_tp += len(pr & gt); s_fp += len(pr - gt); s_fn += len(gt - pr)
        ppc = {p % 12 for p in pr}; gpc = {g % 12 for g in gt}
        o_tp += len(ppc & gpc); o_fp += len(ppc - gpc); o_fn += len(gpc - ppc)
        conf["exact_snd"] += len(pr & gt)
        rem_gt = gt - pr
        rem_pr = pr - gt
        for p in rem_pr:
            fp_pc_pool.append(p % 12)
        for g in rem_gt:
            if ((g - 12) in rem_pr) or ((g + 12) in rem_pr):
                conf["pm12"] += 1
            elif ((g - 24) in rem_pr) or ((g + 24) in rem_pr):
                conf["pm24"] += 1
            elif any((g + d) in rem_pr for d in (-19, -7, 7, 19)):
                conf["pm7_pm19"] += 1
            elif rem_pr:
                conf["other_pc"] += 1
            else:
                conf["fn"] += 1

    def _f1_r(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        return f, p, r

    snd_f1, snd_p, snd_r = _f1_r(s_tp, s_fp, s_fn)
    oct_f1, oct_p, oct_r = _f1_r(o_tp, o_fp, o_fn)

    rng = np.random.default_rng(seed)
    pool_arr = np.asarray(fp_pc_pool, dtype=np.int32) if fp_pc_pool else np.arange(12, dtype=np.int32)
    f1_sh_u = []; r_sh_u = []
    f1_sh_d = []; r_sh_d = []
    for _ in range(B):
        utp = ufp = ufn = 0
        dtp = dfp = dfn = 0
        for pr, gt in zip(pred_sets, gt_sets):
            gpc = {g % 12 for g in gt}
            exact_pc = {p % 12 for p in (pr & gt)}
            n_rem = len(pr - gt)
            if n_rem > 0:
                upc = exact_pc | {int(x) for x in rng.integers(0, 12, size=n_rem)}
                dpc = exact_pc | {int(pool_arr[x]) for x in rng.integers(0, len(pool_arr), size=n_rem)}
            else:
                upc = exact_pc; dpc = exact_pc
            utp += len(upc & gpc); ufp += len(upc - gpc); ufn += len(gpc - upc)
            dtp += len(dpc & gpc); dfp += len(dpc - gpc); dfn += len(gpc - dpc)
        fu, _, ru = _f1_r(utp, ufp, ufn)
        fd, _, rd = _f1_r(dtp, dfp, dfn)
        f1_sh_u.append(fu); r_sh_u.append(ru)
        f1_sh_d.append(fd); r_sh_d.append(rd)

    of1_sh = float(np.mean(f1_sh_u))
    or_sh = float(np.mean(r_sh_u))
    of1_sh_d = float(np.mean(f1_sh_d))
    or_sh_d = float(np.mean(r_sh_d))
    return {
        "snd_f1": snd_f1, "snd_p": snd_p, "snd_r": snd_r,
        "oct_f1": oct_f1, "oct_p": oct_p, "oct_r": oct_r,
        "oct_f1_shuffle": of1_sh, "oct_r_shuffle": or_sh,
        "shuffle_f1_contrib": of1_sh - snd_f1,
        "excess_share_unif": (oct_r - or_sh) / max(oct_r - snd_r, 1e-6),
        "oct_f1_shuffle_dist": of1_sh_d, "oct_r_shuffle_dist": or_sh_d,
        "excess_share_dist": (oct_r - or_sh_d) / max(oct_r - snd_r, 1e-6),
        "confusion": conf,
        "s_tp": s_tp, "s_fp": s_fp, "s_fn": s_fn,
    }


def make_noise_controls(median_rms: float, sr: int = 44100, dur_s: float = 4.0) -> List[Tuple[str, np.ndarray]]:
    """Deterministic `12` stereo noise/reverb controls (`6` broadband pink/white, `6` pink + decay tail)."""
    rng = np.random.default_rng(NOISE_SEED)
    n = int(round(dur_s * sr))
    out: List[Tuple[str, np.ndarray]] = []
    # Simple 1/f-like filter (Voss/Butterworth LPF cascade)
    b_lp, a_lp = sp_signal.butter(1, 300.0 / (0.5 * sr))
    b_rv, a_rv = sp_signal.butter(2, 1200.0 / (0.5 * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    for i in range(12):
        w = rng.standard_normal((n, 2))
        if i % 3 == 0:
            x = w  # white
            kind = "white"
        else:
            x = sp_signal.lfilter(b_lp, a_lp, w, axis=0)
            kind = "pink"
        if i >= 6:
            # Add diffuse exponentially decaying tail burst
            env = np.exp(-t / 1.2)
            x = sp_signal.lfilter(b_rv, a_rv, w, axis=0) * env[:, None] + 0.1 * x
            kind = "reverb_tail"
        rms = math.sqrt(max(float(np.mean(x * x)), 1e-30))
        x = x * (median_rms / rms)
        out.append((f"noise_{i:02d}_{kind}", x))
    return out


# ---------------------------------------------------------------------------
# Sounding-Pitch & Note Normalization Across G01..G05 + G05 TA
# ---------------------------------------------------------------------------
def build_normalized_gt(
    suite: str,
    eid: str,
    gt_raw: Sequence[Dict[str, Any]],
    am: Dict[str, Any],
    cls_map: Dict[Tuple[str, int], str],
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Return `(norm_notes, n_sub_a0_shadow, n_super_c8_shadow)` using strictly sanitized `track_id`."""
    r_speed = float(am.get("r_speed", 1.0)) if am else 1.0
    if not (math.isfinite(r_speed) and r_speed > 0.0):
        r_speed = 1.0
    trk_list = list(am.get("tracks", [])) if am else []
    trk_atk_ms: Dict[Any, Optional[float]] = {}
    n_sub_shadow = 0
    n_sup_shadow = 0
    for ti, td in enumerate(trk_list):
        tid_k = td.get("track_id", ti)
        n_sub_shadow += int(td.get("n_sub_a0_doubled_notes", 0) or 0)
        n_sup_shadow += int(td.get("n_super_c8_doubled_notes", 0) or 0)
        q = td.get("quality", {}) if isinstance(td.get("quality"), dict) else {}
        if q.get("atk_is_default_999"):
            trk_atk_ms[tid_k] = None
        else:
            av = q.get("median_attack_lag_ms")
            if av is not None and math.isfinite(float(av)) and float(av) < 900.0:
                trk_atk_ms[tid_k] = float(av) / r_speed
            else:
                trk_atk_ms[tid_k] = None

    # Canonical anonymous track mapping `t0, t1, ...`
    raw_tids = sorted({str(n.get("track_id", "0")) for n in gt_raw})
    tid_anon = {rt: f"t{i}" for i, rt in enumerate(raw_tids)}

    notes: List[Dict[str, Any]] = []
    for ni, n in enumerate(gt_raw):
        kp = int(n["pitch_midi"])
        rtid = n.get("track_id", "0")
        if suite in ("G03_TB", "G04_TB", "G05_TB"):
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
        elif suite == "G02_TB":
            sc = str(cls_map.get((eid, int(rtid)), "faithful_0"))
            if sc == "transposed_m12":
                ks = kp - 12
            elif sc == "transposed_p12":
                ks = kp + 12
            else:
                ks = kp
        else:
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
        on = float(n["onset_s"])
        off = float(n["offset_s"])
        dur_ms = max(0.0, (off - on) * 1000.0)
        atk_ms = trk_atk_ms.get(rtid, trk_atk_ms.get(str(rtid), None))
        notes.append({
            "idx": ni,
            "track_anon": tid_anon[str(rtid)],
            "track_raw_str": str(rtid),
            "pitch_written": kp,
            "pitch_snd": ks,
            "sounding_class": sc,
            "onset_s": on,
            "offset_s": off,
            "dur_ms": dur_ms,
            "attack_lag_ms": atk_ms,
            "is_sub_a0": bool(ks < 21),
            "is_super_c8": bool(ks > 108),
        })

    # Compute per-track `ioi_ms`, `polyphony_at_on`, and `interval_collisions`
    by_trk: Dict[str, List[int]] = collections.defaultdict(list)
    for i, n in enumerate(notes):
        by_trk[n["track_anon"]].append(i)
    for idxs in by_trk.values():
        idxs.sort(key=lambda ii: (notes[ii]["onset_s"], notes[ii]["pitch_snd"], ii))
        prev_on: Optional[float] = None
        for ii in idxs:
            if prev_on is None:
                notes[ii]["ioi_ms"] = None
            else:
                dt = (notes[ii]["onset_s"] - prev_on) * 1000.0
                notes[ii]["ioi_ms"] = dt if dt > 1e-6 else None
            if prev_on is None or (notes[ii]["onset_s"] - prev_on) > 0.005:
                prev_on = notes[ii]["onset_s"]

    for i, n in enumerate(notes):
        t0 = n["onset_s"]
        ks = n["pitch_snd"]
        poly = 0
        colls: Set[int] = set()
        for j, m in enumerate(notes):
            if m["onset_s"] <= t0 + 0.015 and m["offset_s"] > t0 + 0.010:
                poly += 1
                if j != i:
                    d = m["pitch_snd"] - ks
                    if d in INTERVAL_TAGS:
                        colls.add(int(d))
        n["polyphony_at_on"] = max(1, poly)
        n["interval_collisions"] = sorted(colls)
    return notes, n_sub_shadow, n_sup_shadow


def _bucket_db(v: Optional[float]) -> Optional[str]:
    if v is None:
        return None
    if v >= 0.0:
        return "unmasked"
    if v >= -12.0:
        return "partially_masked"
    if v >= -20.0:
        return "buried"
    return "deep_buried"


def _bucket_dur(dur_ms: float) -> str:
    if dur_ms <= 100.0:
        return "le_100"
    if dur_ms <= 250.0:
        return "100_250"
    if dur_ms <= 600.0:
        return "250_600"
    return "gt_600"


# ---------------------------------------------------------------------------
# Worker Process (Per-Mix Stages 0..4 + Stage 0b)
# ---------------------------------------------------------------------------
def _worker_fn(
    wid: int,
    br_str: str,
    cal_pack: Dict[str, Any],
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        assert __debug__, "Worker must run without -O!"
        install_audit_hook(f"G06_S0_W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        obs_s3 = load_mod("g04_s3_s0w", br / "studies/G04_S3_integration/g04_s3_observer.py")
        ev5 = load_mod("ev5_s0w", br / "benchmarks/G05/eval_g05_dev.py")
        ev4 = load_mod("ev4_s0w", br / "benchmarks/G04/eval_g04_dev.py")
        ev2 = load_mod("ev2_s0w", br / "benchmarks/G02/eval_g02_dev.py")
        evs2 = load_mod("evs2_s0w", br / "studies/G02_S2_track_clustering/eval_g02_s2.py")
        par = obs_s3.load_parents(verify_sha=False)
        b1, s1b, s2b, s3a, s3b = par["b1"], par["s1b"], par["s2b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2 = par["g03_s1"], par["g03_s2"], par["g04_s2"]
        N_B = int(b1.N_B)
        s3b_win, g4_core, s2_skirt_cfg, s3_b3_cfg = ev5.build_and_assert_quadruple_b3_cfgs(obs_s3, par)
        f3_cfg_8 = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        f3_cfg_16 = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=16)
        s2_skirt_16 = g04_s2.G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=False, max_poly=16)

        fn_d15_inst, fn_ex_inst = build_instrumented_d15(s2b)
        fn_inf_inst = build_instrumented_infer_g04s3(obs_s3, g04_s2)

        banks_s1 = {48000: s3a.MultiResParsevalBankS3(48000), 44100: s3a.MultiResParsevalBankS3(44100)}
        banks_s0 = {
            48000: FastPaCswBank(48000, b1.S3_CENTERS, banks_s1[48000].key_h_band, n_cyc=10.0),
            44100: FastPaCswBank(44100, b1.S3_CENTERS, banks_s1[44100].key_h_band, n_cyc=10.0),
        }
        cals_g4 = {48000: cal_pack["cal48_g4"], 44100: cal_pack["cal441_g4"]}
        centers_hz = np.asarray(b1.S3_CENTERS, dtype=np.float64)
        wcache = WinCache()

        def _run_d15_bundle(wav_in: np.ndarray, sr_in: int, bank_in: Any, cal_in: Any, fe_in: Any, evs_in: Sequence[Dict[str, Any]], forced_k: Optional[int]) -> Dict[str, Any]:
            base = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in evs_in]
            if not base:
                return {"events": [], "diag": {"k_hat": 0, "k_bic": 0, "k_s1_nodes": 0, "k_s4": 0, "k_s5": 0, "k_s6": 0, "m_nodes": 0, "m_eff": 0.0, "d_eff": 1.0, "b_mono": 1.0, "std_ild": 0.0}, "iso_zero_flags": []}
            iso_flags: List[bool] = []
            feats = fn_ex_inst(
                wav=wav_in, sr=sr_in, events=base, bank=bank_in, cal=cal_in,
                centers_hz=centers_hz, fe=fe_in, extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
                hop_s=0.020, also_admission=True, _iso_sink=iso_flags,
            )
            ev_out, dg = fn_d15_inst(
                base, feats["raw"], feats["mask"], feats["conf"],
                event_cues_mode="dur_coon", forced_k=forced_k, return_diagnostics=True,
            )
            return {"events": ev_out, "diag": dg, "iso_zero_flags": iso_flags}

        while True:
            job = work_q.get()
            if job is None:
                break
            t0_job = time.perf_counter()
            suite = str(job["suite"])
            raw_key = str(job["raw_key"])
            mix_id = str(job["mix_id"])
            sr = int(job["sr"])
            scale = float(job["scale"])
            notes: List[Dict[str, Any]] = job["notes"]
            is_tb = suite.endswith("_TB")
            is_ta = (suite == "G05_TA")

            if job.get("audio_abs") is not None:
                ap = Path(job["audio_abs"])
                if ap.suffix.lower() == ".npy":
                    wr = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
                    wav = (np.stack([wr, wr], axis=1) if wr.ndim == 1 else wr[:, :2]) * scale
                else:
                    wr, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
                    assert int(sr_in) == sr
                    wav = (np.repeat(wr, 2, axis=1) if wr.shape[1] == 1 else wr[:, :2]) * scale
            else:
                wav = np.asarray(job["wav_arr"], dtype=np.float64)

            dur_s = len(wav) / float(sr)
            p_ref = float(np.mean(wav * wav)) * 1e-12
            bank1 = banks_s1[sr]
            bank0 = banks_s0[sr]
            cal4 = cals_g4[sr]

            # Build clusters
            gt_snd_evs = [
                {"pitch_midi": int(n["pitch_snd"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"]),
                 "track_id": str(n["track_anon"]), "sounding_pitch_midi": int(n["pitch_snd"]), "sounding_class": str(n["sounding_class"])}
                for n in notes
            ]
            gt_snd_inrange = [e for e in gt_snd_evs if 21 <= e["pitch_midi"] <= 108]
            gap_s = 0.015 if is_tb else 0.008
            clusters = ev4._clusters_from_notes(gt_snd_evs, gap_s) if gt_snd_evs else list(np.linspace(0.4, max(0.4, dur_s - 0.5), 6))

            # ---- Stage 0 & 1 & 2 ----
            frs_s1 = ev4._extract_oracle_frames(wav, sr, clusters, bank1) if clusters else []
            n_cl = len(clusters)
            sc_s1_f3 = np.full((n_cl, 88), -1.0, dtype=np.float64)
            sc_s1_f3_16 = np.full((n_cl, 88), -1.0, dtype=np.float64)
            sc_s1_f3_byp = np.full((n_cl, 88), -1.0, dtype=np.float64)
            sc_s0_f3 = np.full((n_cl, 88), -1.0, dtype=np.float64)
            snr_s0_88 = np.zeros((n_cl, 88), dtype=np.float64)
            tbcr_s1_88 = np.full((n_cl, 88), -20.0, dtype=np.float64)
            dp_s0_88 = np.full((n_cl, 88), -200.0, dtype=np.float64)
            step0_by_cl: List[Dict[int, Dict[str, Any]]] = []
            step2_sl_by_cl: List[Set[int]] = []
            act_gt_by_cl: List[Set[int]] = []
            act_notes_by_cl: List[List[int]] = []

            for ci, tc in enumerate(clusters):
                t_nxt = clusters[ci + 1] if (ci + 1 < n_cl) else dur_s
                c_pts5 = cluster_probe_centers(tc, t_nxt, dur_s, sr, n_frames=5)
                act_idxs = [i for i, n in enumerate(notes) if n["onset_s"] <= tc + 0.015 and n["offset_s"] > tc + 0.030]
                act_notes_by_cl.append(act_idxs)
                act_ks = {int(notes[i]["pitch_snd"]) for i in act_idxs if 21 <= int(notes[i]["pitch_snd"]) <= 108}
                act_gt_by_cl.append(act_ks)

                fs1 = frs_s1[ci]
                tbcr_s1_88[ci] = fs1["tbcr_db"][:, 0]
                s0_map = eval_step0_clauses(fs1["v6"], fs1["p_raw_db"], fs1["tbcr_db"], cal4, b1)
                step0_by_cl.append(s0_map)

                sink: Dict[str, Any] = {}
                _, s_sk, _ = fn_inf_inst(
                    fs1["v6"], fs1["p_raw_db"], fs1["tbcr_db"], fs1["f_peak_h1"], cal4,
                    cfg=s2_skirt_cfg, f3_cfg=f3_cfg_8,
                    h1_is_peak=fs1["h1_is_peak"], mod_band_db=fs1["mod_band_db"],
                    n_frames=fs1["n_frames"], t_span=fs1["t_span"], parents=par, return_meta=False,
                    _s0_diag_sink=sink,
                )
                sc_s1_f3[ci] = s_sk
                step2_sl_by_cl.append(set(sink.get("step2_shortlist", set())))

                fs0, snr88 = bank0.extract_cluster(wav, c_pts5, p_ref)
                snr_s0_88[ci] = snr88
                pmax0 = float(np.max(fs0["p_raw_db"][:, :4]))
                dp_s0_88[ci] = fs0["p_raw_db"][:, 0] - pmax0

                if is_tb:
                    # `F3_SKIRT` on Stage-0 bank (`2x2` representation x solver cross)
                    _, s_s0f3, _ = fn_inf_inst(
                        fs0["v6"], fs0["p_raw_db"], fs0["tbcr_db"], fs0["f_peak_h1"], cal4,
                        cfg=s2_skirt_cfg, f3_cfg=f3_cfg_8,
                        h1_is_peak=fs0["h1_is_peak"], mod_band_db=fs0["mod_band_db"],
                        n_frames=fs0["n_frames"], t_span=fs0["t_span"], parents=par, return_meta=False,
                    )
                    sc_s0_f3[ci] = s_s0f3
                    # `ok_tonal` bypassed on GT pitches (Stage 2 & `E84-G8` `(R1)`)
                    _, s_byp, _ = fn_inf_inst(
                        fs1["v6"], fs1["p_raw_db"], fs1["tbcr_db"], fs1["f_peak_h1"], cal4,
                        cfg=s2_skirt_cfg, f3_cfg=f3_cfg_8,
                        h1_is_peak=fs1["h1_is_peak"], mod_band_db=fs1["mod_band_db"],
                        n_frames=fs1["n_frames"], t_span=fs1["t_span"], parents=par, return_meta=False,
                        force_feasible_set=act_ks,
                    )
                    sc_s1_f3_byp[ci] = s_byp
                    # `max_poly = 16`
                    _, s_16, _ = fn_inf_inst(
                        fs1["v6"], fs1["p_raw_db"], fs1["tbcr_db"], fs1["f_peak_h1"], cal4,
                        cfg=s2_skirt_16, f3_cfg=f3_cfg_16,
                        h1_is_peak=fs1["h1_is_peak"], mod_band_db=fs1["mod_band_db"],
                        n_frames=fs1["n_frames"], t_span=fs1["t_span"], parents=par, return_meta=False,
                    )
                    sc_s1_f3_16[ci] = s_16

            # Exact Stage 0 dual-Q (`N_cyc in {4, 10}`) per GT note (`k in [12, 108]`, `h=1..8 < f_Nyq`)
            note_s0: List[Dict[str, Any]] = []
            # Map each GT note to its onset cluster (closest cluster with `tc >= onset - 0.015`, else nearest)
            note_onset_cl: List[int] = []
            for n in notes:
                if not clusters:
                    note_onset_cl.append(-1)
                    continue
                on = n["onset_s"]
                ci_best = int(np.argmin(np.abs(np.asarray(clusters) - on)))
                note_onset_cl.append(ci_best)

            for ni, n in enumerate(notes):
                ci = note_onset_cl[ni]
                if ci < 0:
                    note_s0.append({"snr_sp_db": None, "snr_sp_q4": None, "snr_sp_q10": None, "snr_sp_max_h1_8": None, "dp_h1_db": None, "lam_ratio": None, "d_stokes": None})
                    continue
                tc = clusters[ci]
                t_nxt = clusters[ci + 1] if (ci + 1 < n_cl) else dur_s
                c_pts5 = cluster_probe_centers(tc, t_nxt, dur_s, sr, n_frames=5)
                ks = int(n["pitch_snd"])
                f0 = midi_to_hz(ks)
                if 12 <= ks <= 108 and f0 < 0.5 * sr - 1.0:
                    r4 = pa_csw_cov_at_freq(wav, sr, c_pts5, f0, 4.0, wcache)
                    r10 = pa_csw_cov_at_freq(wav, sr, c_pts5, f0, 10.0, wcache)
                    s4 = _snr_sp_from_cov(r4[0], r4[1], p_ref) if r4 is not None else None
                    s10 = _snr_sp_from_cov(r10[0], r10[1], p_ref) if r10 is not None else None
                    snr_h1 = max(v for v in (s4, s10) if v is not None) if (s4 is not None or s10 is not None) else None
                    if r10 is not None:
                        uc, trc, lrat = _stokes_unit_and_eig(r10[0])
                        ub, trb, _ = _stokes_unit_and_eig(r10[1])
                        dst = float(np.linalg.norm(uc - ub)) if (trc > 0.0 and trb > 0.0) else 0.0
                    else:
                        lrat, dst = None, None
                    # `h = 1..8 < f_Nyq` max `SNR_sp`
                    h_snrs: List[float] = []
                    if snr_h1 is not None:
                        h_snrs.append(snr_h1)
                    if is_tb:
                        for hi in range(2, 9):
                            fh = hi * f0
                            if fh >= 0.5 * sr - 1.0:
                                break
                            rh = pa_csw_cov_at_freq(wav, sr, c_pts5, fh, 10.0, wcache)
                            if rh is not None:
                                h_snrs.append(_snr_sp_from_cov(rh[0], rh[1], p_ref))
                    smax = max(h_snrs) if h_snrs else None
                    dp_h1 = float(dp_s0_88[ci, ks - 21]) if 21 <= ks <= 108 else None
                    note_s0.append({"snr_sp_db": snr_h1, "snr_sp_q4": s4, "snr_sp_q10": s10, "snr_sp_max_h1_8": smax, "dp_h1_db": dp_h1, "lam_ratio": lrat, "d_stokes": dst})
                else:
                    note_s0.append({"snr_sp_db": None, "snr_sp_q4": None, "snr_sp_q10": None, "snr_sp_max_h1_8": None, "dp_h1_db": None, "lam_ratio": None, "d_stokes": None})

            # ---- Stage 3 & 4 (Live frozen B3 + D15 4a..4d) ----
            fe = s1b.extract_bloch6_temporal_front_end(bank1, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank1, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
            # Sanity check `g01_s3:L450` vs `L354` `2x` factor (`P_tot` vs `V6_tot[0]+V6_tot[1]`)
            v6_sum = fe["V6_tot"][:, 0, :] + fe["V6_tot"][:, 1, :]
            pos_m = v6_sum > 1e-18
            ptot_ratio = float(np.median(v6_sum[pos_m] / np.maximum(fe["P_tot"][pos_m], 1e-30))) if np.any(pos_m) else None

            ev_b3_raw, _, dg_b3 = obs_s3.run_g04s3_track(
                wav, bank1, cal4, s2_cfg=s2_skirt_cfg, s3b_cfg=s3b_win, g4_cfg=g4_core, s3_cfg=s3_b3_cfg,
                parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                proxy_cache=None, nmf_model_in=None,
            )
            assert int(dg_b3["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"Unexpected proxy hit on {mix_id}!"
            cl_b3, inv_b3 = g04_s2.cluster_events_s2b(wav, ev_b3_raw, bank1, cal4, par, fe=fe, variants=("D15",))
            assert inv_b3 == 0.0, f"D15 inv delta {inv_b3} on {mix_id}"
            ev_b3 = ev5._strip_events(cl_b3["D15"])
            g100_b3 = g03_s2.events_to_grid100(ev_b3, dur_s)

            # Stage 4 (4a, 4b, 4c, 4d)
            k_gt = len({n["track_anon"] for n in notes if 21 <= n["pitch_snd"] <= 108})
            st4: Dict[str, Any] = {}
            if is_tb or (is_ta and k_gt >= 1):
                for mname, src_evs, fk in (
                    ("4a_gt", gt_snd_inrange, None),
                    ("4b_gt_fk", gt_snd_inrange, max(1, k_gt)),
                    ("4c_b3", ev_b3, None),
                    ("4d_b3_fk", ev_b3, max(1, k_gt)),
                ):
                    if (not is_tb) and mname != "4a_gt":
                        continue
                    b_res = _run_d15_bundle(wav, sr, bank1, cal4, fe, src_evs, fk)
                    if mname == "4c_b3":
                        # Verify instrumented `D15` matches untouched `ev_b3` exact `track_id`!
                        assert [(e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in b_res["events"]] == [
                            (e["pitch_midi"], e["onset_s"], e["offset_s"], e["track_id"]) for e in ev_b3
                        ], f"D15 instrumentation mismatch on {mix_id}!"
                    det = evs2.score_track_detailed(gt_snd_inrange, b_res["events"], tol_s=0.060) if gt_snd_inrange else None
                    # Check degenerate 1x1 contingency for `deg_ari_excl`
                    is_deg_1x1 = False
                    if det is not None:
                        n_m_gt = int(det.get("n_matched_gt_tracks", 0))
                        # Count unique matched predicted tracks directly
                        used_p: Set[int] = set(); pr_t_set: Set[str] = set()
                        for g in gt_snd_inrange:
                            gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
                            bj, be = -1, 1e9
                            for pi, p in enumerate(b_res["events"]):
                                if pi in used_p or int(p["pitch_midi"]) != gp:
                                    continue
                                err = abs(float(p["onset_s"]) - gon)
                                if err <= 0.060 and err < be:
                                    bj, be = pi, err
                            if bj >= 0:
                                used_p.add(bj); pr_t_set.add(str(b_res["events"][bj]["track_id"]))
                        is_deg_1x1 = (int(det["n_matched"]) == 0) or (n_m_gt <= 1 and len(pr_t_set) <= 1)
                    iso_f = b_res["iso_zero_flags"]
                    dg = b_res["diag"]
                    rec4 = {
                        "k_gt": k_gt,
                        "k_hat": int(dg["k_hat"]),
                        "k_s1_nodes": int(dg.get("k_s1_nodes", dg["m_nodes"])),
                        "k_bic": int(dg.get("k_bic", dg["k_hat"])),
                        "k_s4": int(dg.get("k_s4", dg["k_hat"])),
                        "k_s5": int(dg.get("k_s5", dg["k_hat"])),
                        "k_s6": int(dg.get("k_s6", dg["k_hat"])),
                        "m_nodes": int(dg["m_nodes"]),
                        "m_eff": _sf(dg.get("m_eff")),
                        "d_eff": _sf(dg.get("d_eff")),
                        "b_mono": _sf(dg.get("b_mono")),
                        "std_ild": _sf(dg.get("std_ild")),
                        "iso_zero_rate": _sf(sum(1 for x in iso_f if x) / max(len(iso_f), 1)) if iso_f else None,
                        "oracle_k_collapse": bool(fk is not None and int(dg["m_nodes"]) >= fk and int(dg["k_hat"]) != fk),
                        "exact_k": int(int(dg["k_hat"]) == k_gt),
                        "track_f1": _sf(det["track_f1"]) if det else None,
                        "ari": _sf(det["ari"]) if det else None,
                        "deg_ari_excl": None if (det is None or is_deg_1x1) else _sf(det["ari"]),
                        "n_matched": int(det["n_matched"]) if det else 0,
                        "is_deg_1x1": bool(is_deg_1x1),
                    }
                    # `M8_09` upper-octave `iso == 0` fallback rate (`P-G06S0-P3`)
                    if is_ta and raw_key.endswith("M8_09_ctrl_2trk_simul_oct_double") and mname == "4a_gt" and iso_f:
                        p_med = float(np.median([e["pitch_midi"] for e in gt_snd_inrange]))
                        up_flags = [fl for e, fl in zip(gt_snd_inrange, iso_f) if e["pitch_midi"] > p_med]
                        rec4["m8_09_upper_iso_zero_rate"] = _sf(sum(1 for x in up_flags if x) / max(len(up_flags), 1)) if up_flags else None
                        rec4["m8_09_upper_n"] = len(up_flags)
                    st4[mname] = rec4

            # ---- Stage 0b (`A-I` Cross-Family Unique-Separability Probe) ----
            rec_times, rec_emb, rec_znorm = _clip_recurrence_features(wav, sr, wcache)
            s0b_pos_rows: List[Dict[str, Any]] = []  # `F3_SKIRT`-missed GT notes on TB
            s0b_neg_rows: List[Dict[str, Any]] = []  # negative control keys (noise / R0_03/04 / M6_07/08 / M7_08 / M8_06)
            s0b_oct_rows: List[Dict[str, Any]] = []  # `octave_doubled_0_p12` (y=1) vs no-oct upper overtone (y=0)
            s0b_r0_scores: Optional[Dict[str, List[Optional[float]]]] = None
            note_s0b_map: Dict[int, Dict[str, Optional[float]]] = {}

            is_r0_scale = is_ta and (job["eid"].startswith("R0_01_") or job["eid"].startswith("R0_02_"))
            is_r0_sil = is_ta and (job["eid"].startswith("R0_03_") or job["eid"].startswith("R0_04_"))
            is_no_oct_ctrl = is_ta and any(job["eid"].startswith(px) for px in ("M6_07_", "M6_08_", "M7_08_", "M8_06_"))
            is_noise = (suite == "NOISE_CTRL")

            if is_tb:
                # Probe every GT note at its onset cluster that is `F3_SKIRT`-missed (plus `octave_doubled_0_p12` hits!)
                by_cl_q: Dict[int, Set[int]] = collections.defaultdict(set)
                for ni, n in enumerate(notes):
                    ci = note_onset_cl[ni]
                    ks = int(n["pitch_snd"])
                    if ci < 0 or not (21 <= ks <= 108):
                        continue
                    in_f3 = bool(sc_s1_f3[ci, ks - 21] > 0.0)
                    if (not in_f3) or n["sounding_class"] == "octave_doubled_0_p12":
                        by_cl_q[ci].add(ks)
                    if n["sounding_class"] == "octave_doubled_0_p12" and n["pitch_written"] + 12 <= 108:
                        by_cl_q[ci].add(ks)
                for ci, qks in by_cl_q.items():
                    tc = clusters[ci]
                    t_nxt = clusters[ci + 1] if (ci + 1 < n_cl) else dur_s
                    res_0b = compute_stage0b_cluster(wav, sr, tc, t_nxt, dur_s, p_ref, rec_times, rec_emb, rec_znorm, sorted(qks))
                    for ni, n in enumerate(notes):
                        if note_onset_cl[ni] == ci:
                            ks = int(n["pitch_snd"])
                            if ks in res_0b:
                                note_s0b_map[ni] = res_0b[ks]
                                in_f3 = bool(sc_s1_f3[ci, ks - 21] > 0.0)
                                if not in_f3:
                                    s0b_pos_rows.append({"mix_id": mix_id, "ni": ni, "k": ks, "scores": res_0b[ks]})
                                if n["sounding_class"] == "octave_doubled_0_p12" and ks + 12 <= 108:
                                    # Check if the upper octave is independent (`F_1mb2`, `E`, `B`, `C`, `G`, `I`)
                                    s0b_oct_rows.append({"y": 1, "mix_id": mix_id, "k": ks, "scores": res_0b[ks]})
            elif is_r0_scale:
                # Probe fixed 12 keys at cluster 0 to verify exact `R0_01` vs `R0_02` `0.5x`/`2.0x` degree-`0` invariance!
                qks = [36, 43, 48, 55, 60, 64, 67, 72, 76, 79, 84, 91]
                tc = clusters[0]; t_nxt = clusters[1] if n_cl > 1 else dur_s
                res_0b = compute_stage0b_cluster(wav, sr, tc, t_nxt, dur_s, p_ref, rec_times, rec_emb, rec_znorm, qks)
                s0b_r0_scores = {f: [res_0b[k][f] for k in qks] for f in STAGE0B_FAMS}
            elif is_noise or is_r0_sil:
                # Sample 18 evenly spaced keys across `21..108` at each cluster (for silence rest windows on R0_03/04, use post-note rest `t >= 1.5 s`)
                qks = list(range(24, 105, 5))
                probe_ts = [float(0.5 * (rw[0] + rw[1])) for rw in job.get("rest", []) if rw[1] - rw[0] >= 0.25] if is_r0_sil else clusters
                for pt in probe_ts[:6]:
                    res_0b = compute_stage0b_cluster(wav, sr, pt, min(dur_s, pt + 0.5), dur_s, p_ref, rec_times, rec_emb, rec_znorm, qks)
                    for k in qks:
                        s0b_neg_rows.append({"src": "r0_sil" if is_r0_sil else "noise", "k": k, "scores": res_0b[k]})
            elif is_no_oct_ctrl:
                # Upper-octave overtone keys (`kp + 12`, `0` GT!) as both negative FP guard & `y=0` overtone AUROC
                for ci, tc in enumerate(clusters):
                    t_nxt = clusters[ci + 1] if (ci + 1 < n_cl) else dur_s
                    act_p = {int(notes[i]["pitch_snd"]) for i in act_notes_by_cl[ci]}
                    qks_up = sorted({p + 12 for p in act_p if 21 <= p + 12 <= 108 and (p + 12) not in act_p})
                    qks_base = sorted({p for p in act_p if 21 <= p <= 96 and (p + 12) not in act_p})
                    q_all = sorted(set(qks_up) | set(qks_base))
                    if not q_all:
                        continue
                    res_0b = compute_stage0b_cluster(wav, sr, tc, t_nxt, dur_s, p_ref, rec_times, rec_emb, rec_znorm, q_all)
                    for ku in qks_up:
                        s0b_neg_rows.append({"src": "no_oct_ctrl", "k": ku, "scores": res_0b[ku]})
                    for kb in qks_base:
                        s0b_oct_rows.append({"y": 0, "mix_id": mix_id, "k": kb, "scores": res_0b[kb]})

            # ---- Per-note Stage 1/3 attribution & mix-level Stage 2/3 metrics (TB) ----
            mix_rec: Dict[str, Any] = {
                "mix_id": mix_id, "suite": suite, "sr": sr, "dur_s": _sf(dur_s, 3),
                "n_tracks": int(job.get("n_tracks", k_gt)), "k_gt": k_gt,
                "n_gt": len(notes), "n_clusters": n_cl,
                "n_sub_a0_primary": sum(1 for n in notes if n["is_sub_a0"]),
                "n_super_c8_primary": sum(1 for n in notes if n["is_super_c8"]),
                "n_sub_a0_shadow": int(job.get("n_sub_shadow", 0)),
                "n_super_c8_shadow": int(job.get("n_sup_shadow", 0)),
                "is_tight_pan": job.get("is_tight_pan"),
                "archetype": job.get("archetype"),
                "pans": job.get("pans"),
                "ptot_2x_ratio": _sf(ptot_ratio, 6),
                "b3_n_pred": len(ev_b3),
                "b3_n_r4_s7b_admit": int(dg_b3["tracker"].get("n_r4_s7b_admit", 0)),
                "stage4": st4,
                "wall_s": round(time.perf_counter() - t0_job, 2),
            }

            note_rows: List[Dict[str, Any]] = []
            s2_mix: Dict[str, Any] = {}
            s3_mix: Dict[str, Any] = {}
            stage2_raw: Optional[Dict[str, Any]] = None

            if is_tb:
                # Stage 2 metrics
                def _score_sc(mat: np.ndarray, thr: float = 0.0) -> Tuple[List[Set[int]], Dict[str, float]]:
                    psets = [{21 + i for i in range(88) if mat[ci, i] > thr} for ci in range(n_cl)]
                    tp = fp = fn = 0
                    for ps, gs in zip(psets, act_gt_by_cl):
                        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
                    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
                    return psets, {"tp": tp, "fp": fp, "fn": fn, "prec": p, "rec": r, "f1": f1}

                ps_s1, m_s1 = _score_sc(sc_s1_f3, 0.0)
                _, m_s1_16 = _score_sc(sc_s1_f3_16, 0.0)
                _, m_s1_byp = _score_sc(sc_s1_f3_byp, 0.0)
                _, m_s0_f3 = _score_sc(sc_s0_f3, 0.0)
                # `K_t`-oracle top-K per frame on `snr_s0_88` and `tbcr_s1_88`
                kt_s0_tp = kt_s1_tp = kt_tot = 0
                for ci in range(n_cl):
                    gs = act_gt_by_cl[ci]
                    kt = len(gs)
                    if kt == 0:
                        continue
                    kt_tot += kt
                    top0 = set(int(21 + x) for x in np.argsort(-snr_s0_88[ci])[:kt])
                    top1 = set(int(21 + x) for x in np.argsort(-tbcr_s1_88[ci])[:kt])
                    kt_s0_tp += len(top0 & gs)
                    kt_s1_tp += len(top1 & gs)
                mix_seed_off = int(hashlib.sha256(mix_id.encode("utf-8")).hexdigest()[:8], 16) % 100000
                cc_oct = chance_corrected_octave(ps_s1, act_gt_by_cl, seed=SHUFFLE_SEED + mix_seed_off, B=SHUFFLE_B)
                s2_mix = {
                    "s1_f3_skirt": {k: _sf(v) if isinstance(v, float) else int(v) for k, v in m_s1.items()},
                    "s1_f3_mp16": {k: _sf(v) if isinstance(v, float) else int(v) for k, v in m_s1_16.items()},
                    "s1_f3_ok_tonal_bypass": {k: _sf(v) if isinstance(v, float) else int(v) for k, v in m_s1_byp.items()},
                    "s0_f3_skirt": {k: _sf(v) if isinstance(v, float) else int(v) for k, v in m_s0_f3.items()},
                    "s0_snr_kt_oracle_rec": _sf(kt_s0_tp / max(kt_tot, 1)),
                    "s1_tbcr_kt_oracle_rec": _sf(kt_s1_tp / max(kt_tot, 1)),
                    "kt_s0_tp": kt_s0_tp, "kt_s1_tp": kt_s1_tp, "kt_tot": kt_tot,
                    "chance_oct": {k: (_sf(v) if isinstance(v, float) else v) for k, v in cc_oct.items()},
                }
                # Threshold sweep grid for Stage-0 `SNR_sp` & Stage-1 `TBCR_db` matched detector (pooled in main)
                thrs_snr = [-6.0, -3.0, 0.0, 3.0, 5.0, 7.5, 10.0, 12.0, 15.0, 18.0, 22.0]
                sw_s0 = []; sw_s1 = []
                for th in thrs_snr:
                    _, d0 = _score_sc(snr_s0_88, th)
                    _, d1 = _score_sc(tbcr_s1_88, th)
                    sw_s0.append([d0["tp"], d0["fp"], d0["fn"]])
                    sw_s1.append([d1["tp"], d1["fp"], d1["fn"]])
                stage2_raw = {"thrs": thrs_snr, "sw_s0": sw_s0, "sw_s1": sw_s1}

                # Stage 3 `B3` metrics
                m50 = ev2.match_mirex_events(gt_snd_inrange, ev_b3, 0.050, False)
                m100 = ev2.match_mirex_events(gt_snd_inrange, ev_b3, 0.100, False)
                m150 = ev2.match_mirex_events(gt_snd_inrange, ev_b3, 0.150, False)
                m200 = ev2.match_mirex_events(gt_snd_inrange, ev_b3, 0.200, False)
                m250 = ev2.match_mirex_events(gt_snd_inrange, ev_b3, 0.250, False)
                fr100 = b1._score_frame_grid_100ms(g100_b3, gt_snd_inrange, hop_s=0.10)
                lags250, _ = ev4._match_lags_and_sc(gt_snd_inrange, ev_b3, 0.250)
                med_lag250_ms = float(np.median(lags250)) if lags250 else 0.0
                # `M50_shift`: shift `ev_b3` by `-med_lag250_ms`
                ev_shifted = [
                    {**e, "onset_s": float(e["onset_s"]) - med_lag250_ms / 1000.0, "offset_s": float(e["offset_s"]) - med_lag250_ms / 1000.0}
                    for e in ev_b3
                ]
                m50_shift = ev2.match_mirex_events(gt_snd_inrange, ev_shifted, 0.050, False)
                # `M50_snd_clock`: shift each GT note by track `-6 dB` attack lag when known
                gt_snd_clk = []
                for n in notes:
                    if not (21 <= n["pitch_snd"] <= 108):
                        continue
                    al = float(n["attack_lag_ms"]) / 1000.0 if n["attack_lag_ms"] is not None else 0.0
                    gt_snd_clk.append({
                        "pitch_midi": int(n["pitch_snd"]), "onset_s": float(n["onset_s"]) + al,
                        "offset_s": max(float(n["offset_s"]), float(n["onset_s"]) + al + 0.02),
                        "track_id": n["track_anon"],
                    })
                m50_clk = ev2.match_mirex_events(gt_snd_clk, ev_b3, 0.050, False)

                # Greedy 1-to-1 per-note match set at `50 ms` and `250 ms`
                def _matched_gt_map(tol_s: float) -> Dict[int, float]:
                    pairs = []
                    for gi, n in enumerate(notes):
                        if not (21 <= n["pitch_snd"] <= 108):
                            continue
                        gp, gon = int(n["pitch_snd"]), float(n["onset_s"])
                        for pi, p in enumerate(ev_b3):
                            if int(p["pitch_midi"]) == gp:
                                err = abs(float(p["onset_s"]) - gon)
                                if err <= tol_s + 1e-9:
                                    pairs.append((err, gi, pi))
                    pairs.sort()
                    ug: Dict[int, float] = {}; up: Set[int] = set()
                    for _, gi, pi in pairs:
                        if gi not in ug and pi not in up:
                            ug[gi] = (float(ev_b3[pi]["onset_s"]) - float(notes[gi]["onset_s"])) * 1000.0
                            up.add(pi)
                    return ug

                match50 = _matched_gt_map(0.050)
                match250 = _matched_gt_map(0.250)
                pred_by_p: Dict[int, List[float]] = collections.defaultdict(list)
                for p in ev_b3:
                    pred_by_p[int(p["pitch_midi"])].append(float(p["onset_s"]))

                s3_mix = {
                    "m50_snd": _sf(m50["f1"]), "m50_tp": int(m50["tp"]), "m50_r": _sf(m50["rec"]), "m50_p": _sf(m50["prec"]),
                    "m100_snd": _sf(m100["f1"]), "m150_snd": _sf(m150["f1"]),
                    "m200_snd": _sf(m200["f1"]), "m250_snd": _sf(m250["f1"]),
                    "fr100_snd": _sf(fr100["frame_f1"]),
                    "m50_shift": _sf(m50_shift["f1"]), "m50_snd_clock": _sf(m50_clk["f1"]),
                    "med_lag250_ms": _sf(med_lag250_ms, 3),
                    "n_lags250": len(lags250),
                    "has_atk_lag": bool(suite != "G01_TB"),
                }

                # Assemble individually addressable per-note records (`6,719` total)
                for ni, n in enumerate(notes):
                    ci = note_onset_cl[ni]
                    ks = int(n["pitch_snd"])
                    in_rng = (21 <= ks <= 108)
                    ns0 = note_s0[ni]
                    s0c = step0_by_cl[ci].get(ks) if (ci >= 0 and in_rng) else None
                    in_s2_sl = bool(ci >= 0 and ks in step2_sl_by_cl[ci]) if in_rng else False
                    in_f3 = bool(ci >= 0 and in_rng and sc_s1_f3[ci, ks - 21] > 0.0)
                    # Check if active in `g100_b3` during note span
                    if in_rng:
                        i0 = max(0, int(math.floor(n["onset_s"] / 0.10)))
                        i1 = min(g100_b3.shape[0], int(math.ceil(n["offset_s"] / 0.10)))
                        in_g100 = bool(i1 > i0 and np.any(g100_b3[i0:i1, ks - 21] > 0.0))
                    else:
                        in_g100 = False
                    in_m50 = ni in match50
                    in_m250 = ni in match250
                    lag_ms = match50.get(ni, match250.get(ni, None))
                    # Nearest same-pitch predicted event anywhere in mix
                    if in_rng and pred_by_p.get(ks):
                        diffs = [abs(pt - n["onset_s"]) * 1000.0 for pt in pred_by_p[ks]]
                        min_dt_same_ms = float(min(diffs))
                    else:
                        min_dt_same_ms = None
                    # Wrong octave emitted within `50 ms`
                    wrong_oct = False
                    for dp in (-24, -12, 12, 24):
                        if any(abs(pt - n["onset_s"]) <= 0.050 for pt in pred_by_p.get(ks + dp, ())):
                            wrong_oct = True
                            break

                    # Mutually exclusive `rung_lost`
                    if not in_rng:
                        rung = "stage0_out_of_range"
                        clause = "sub_a0" if ks < 21 else "super_c8"
                    elif in_m50:
                        rung = "recovered_m50"
                        clause = "recovered"
                    elif ns0["snr_sp_db"] is not None and ns0["snr_sp_db"] < -20.0:
                        rung = "stage0_deep_buried"
                        clause = "snr_sp_lt_m20"
                    elif s0c is not None and (not s0c["ok_tonal"]):
                        rung = "stage1_step0_gate"
                        clause = str(s0c["step0_clause"])
                    elif s0c is not None and (not s0c["in_prerank14"]) and (not in_s2_sl) and (not in_f3):
                        rung = "stage1_prerank14"
                        clause = "dropped_prerank14"
                    elif (not in_s2_sl) and (not in_f3):
                        rung = "stage1_step2_residual"
                        clause = "dropped_step2_res"
                    elif not in_f3:
                        rung = "stage2_f3_solver"
                        clause = "rejected_f3_skirt"
                    elif in_m250:
                        rung = "stage3_lag_50_250"
                        clause = "lag_50_250ms"
                    elif wrong_oct:
                        rung = "stage3_wrong_octave"
                        clause = "wrong_octave_50ms"
                    elif in_g100:
                        rung = "stage3_active_unemitted"
                        clause = "sustain_glue_or_gate"
                    elif min_dt_same_ms is not None and min_dt_same_ms > 250.0:
                        rung = "stage3_lag_gt250"
                        clause = "lag_gt_250ms"
                    else:
                        rung = "stage3_unemitted_other"
                        clause = "not_emitted_by_b3"

                    # Stage-3 exclusive partition for `B3`-missed `M50` notes (`(a)..(e)`)
                    if in_m50 or not in_rng:
                        s3_part = None
                    elif (not in_m50) and in_m250:
                        s3_part = "d_lag_50_250"
                    elif wrong_oct:
                        s3_part = "c_wrong_octave"
                    elif in_f3 or in_g100:
                        s3_part = "b_active_unemitted"
                    elif min_dt_same_ms is not None and min_dt_same_ms > 250.0:
                        s3_part = "e_lag_gt_250"
                    else:
                        s3_part = "a_never_active_frame"

                    note_rows.append({
                        "mix_id": mix_id,
                        "track_id": n["track_anon"],
                        "sounding_class": n["sounding_class"],
                        "pitch_midi": ks,
                        "pitch_written": n["pitch_written"],
                        "onset_s": _sf(n["onset_s"], 4),
                        "offset_s": _sf(n["offset_s"], 4),
                        "dur_ms": _sf(n["dur_ms"], 2),
                        "dur_bucket": _bucket_dur(n["dur_ms"]),
                        "ioi_ms": _sf(n["ioi_ms"], 2),
                        "polyphony_at_on": int(n["polyphony_at_on"]),
                        "attack_lag_ms": _sf(n["attack_lag_ms"], 2),
                        "interval_collisions": n["interval_collisions"],
                        "is_sub_a0": bool(n["is_sub_a0"]),
                        "rung_lost": rung,
                        "exact_clause": clause,
                        "s3_miss_part": s3_part,
                        "snr_sp_db": _sf(ns0["snr_sp_db"], 3),
                        "snr_sp_bucket": _bucket_db(ns0["snr_sp_db"]),
                        "dp_h1_db": _sf(ns0["dp_h1_db"], 3),
                        "dp_h1_bucket": _bucket_db(ns0["dp_h1_db"]),
                        "tbcr_db": _sf(s0c["tb_h1"], 3) if s0c else None,
                        "ok_tonal": bool(s0c["ok_tonal"]) if s0c else None,
                        "in_prerank14": bool(s0c["in_prerank14"]) if s0c else None,
                        "in_step2_sl": bool(in_s2_sl),
                        "in_f3_skirt": bool(in_f3),
                        "in_m50": bool(in_m50),
                        "in_m250": bool(in_m250),
                        "onset_lag_ms": _sf(lag_ms, 2),
                        "s0b_scores": {f: _sf(note_s0b_map[ni].get(f), 4) for f in STAGE0B_FAMS} if ni in note_s0b_map else None,
                        # Principle 8 provenance fields (read-only diagnostic emits no inferred items)
                        "evidence_status": "measured" if in_m50 else "abstained",
                        "inference_source": "none",
                        "inference_confidence": None,
                    })

            mix_rec["stage2"] = s2_mix
            mix_rec["stage3"] = s3_mix
            out_q.put(("ITEM", wid, raw_key, {
                "mix_rec": mix_rec,
                "note_rows": note_rows,
                "ev_b3": ev_b3,
                "s0b_pos": s0b_pos_rows,
                "s0b_neg": s0b_neg_rows,
                "s0b_oct": s0b_oct_rows,
                "s0b_r0": s0b_r0_scores,
                "stage2_raw": stage2_raw,
                "snr_noise_ctrl": snr_s0_88.tolist() if is_noise else None,
                "tbcr_noise_ctrl": tbcr_s1_88.tolist() if is_noise else None,
            }))
            del wav, fe, fe10
            if is_tb:
                print(f"  [W{wid:02d}] {mix_id} n_gt={len(notes)} wall={mix_rec['wall_s']}s", flush=True)
        out_q.put(("DONE", wid, int(_AUDIT_STATE["blocked"])))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


# ---------------------------------------------------------------------------
# Stage 0b Aggregation (Sequential + LOO + AUROC CI)
# ---------------------------------------------------------------------------
def aggregate_stage0b(
    pos_rows: Sequence[Dict[str, Any]],
    neg_rows: Sequence[Dict[str, Any]],
    oct_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute matched-FP (`FPR in {0.01, 0.05}` + `0` oct FP on `M6_07/08/M7_08`) unique recovery."""
    n_pos = len(pos_rows)
    noise_neg = [r for r in neg_rows if r["src"] in ("noise", "r0_sil")]
    oct_neg = [r for r in neg_rows if r["src"] == "no_oct_ctrl"]
    res_by_fpr: Dict[str, Any] = {}
    for fpr in (0.01, 0.05):
        tag = f"fpr_{int(round(fpr * 100)):02d}"
        thrs: Dict[str, Optional[float]] = {}
        caught: Dict[str, Set[int]] = {}
        ind_rec: Dict[str, float] = {}
        ind_oct_fp: Dict[str, int] = {}
        for fam in STAGE0B_FAMS:
            nv = sorted(float(r["scores"][fam]) for r in noise_neg if r["scores"].get(fam) is not None and math.isfinite(float(r["scores"][fam])))
            if not nv:
                thrs[fam] = None; caught[fam] = set(); ind_rec[fam] = 0.0; ind_oct_fp[fam] = 0
                continue
            q_idx = min(len(nv) - 1, max(0, int(math.ceil((1.0 - fpr) * len(nv))) - 1))
            thr = float(nv[q_idx])
            thrs[fam] = _sf(thr, 6)
            cs = {i for i, r in enumerate(pos_rows) if r["scores"].get(fam) is not None and float(r["scores"][fam]) > thr}
            caught[fam] = cs
            ind_rec[fam] = _sf(len(cs) / max(n_pos, 1))
            ind_oct_fp[fam] = sum(1 for r in oct_neg if r["scores"].get(fam) is not None and float(r["scores"][fam]) > thr)

        # Pairwise `6x6` Jaccard & overlap count
        overlap: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for f1 in STAGE0B_FAMS:
            overlap[f1] = {}
            for f2 in STAGE0B_FAMS:
                inter = len(caught[f1] & caught[f2])
                uni = len(caught[f1] | caught[f2])
                overlap[f1][f2] = {"n_inter": inter, "jaccard": _sf(inter / max(uni, 1))}

        # Sequential greedy marginal unique recall
        rem = set(STAGE0B_FAMS)
        covered: Set[int] = set()
        seq_order: List[Dict[str, Any]] = []
        seq_marginal: Dict[str, float] = {}
        while rem:
            best_f = max(sorted(rem), key=lambda f: (len(caught[f] - covered), f))
            gain = len(caught[best_f] - covered)
            covered |= caught[best_f]
            rem.remove(best_f)
            g_rate = gain / max(n_pos, 1)
            seq_marginal[best_f] = _sf(g_rate)
            seq_order.append({"family": best_f, "gain_n": gain, "marginal_rec": _sf(g_rate), "cum_rec": _sf(len(covered) / max(n_pos, 1))})

        # Leave-one-out (LOO) unique recall
        loo_unique: Dict[str, Dict[str, Any]] = {}
        for f in STAGE0B_FAMS:
            others: Set[int] = set()
            for g in STAGE0B_FAMS:
                if g != f:
                    others |= caught[g]
            uniq = len(caught[f] - others)
            loo_unique[f] = {"unique_n": uniq, "unique_rec": _sf(uniq / max(n_pos, 1))}

        res_by_fpr[tag] = {
            "fpr_target": fpr,
            "thresholds": thrs,
            "individual_rec": ind_rec,
            "individual_no_oct_ctrl_fp": ind_oct_fp,
            "n_no_oct_ctrl_keys": len(oct_neg),
            "union_rec": _sf(len(covered) / max(n_pos, 1)),
            "union_n": len(covered),
            "sequential_greedy": seq_order,
            "sequential_marginal_rec": seq_marginal,
            "loo_unique": loo_unique,
            "overlap_matrix": overlap,
        }

    # `octave_doubled_0_p12` vs `M6_07/08/M7_08/M8_06` overtone AUROC (+ bootstrap 95% CI)
    n_oct_pos = sum(1 for r in oct_rows if r["y"] == 1)
    n_oct_neg = sum(1 for r in oct_rows if r["y"] == 0)
    oct_auroc: Dict[str, Any] = {"n_pos": n_oct_pos, "n_neg": n_oct_neg, "by_metric": {}}
    for mkey in list(STAGE0B_FAMS) + ["F_b2", "F_1mb2", "F_hpl"]:
        ys = []; yt = []
        for r in oct_rows:
            v = r["scores"].get(mkey)
            if v is not None and math.isfinite(float(v)):
                ys.append(float(v)); yt.append(int(r["y"]))
        if ys:
            est, lo, hi = bootstrap_auroc_ci(np.asarray(yt), np.asarray(ys), seed=BOOT_CI_SEED + len(mkey))
            # Also note direction vs 0.5
            oct_auroc["by_metric"][mkey] = {
                "auroc": _sf(est), "ci95_lo": _sf(lo), "ci95_hi": _sf(hi),
                "n_valid_pos": int(sum(1 for t in yt if t == 1)),
                "n_valid_neg": int(sum(1 for t in yt if t == 0)),
            }
        else:
            oct_auroc["by_metric"][mkey] = {"auroc": None, "ci95_lo": None, "ci95_hi": None, "n_valid_pos": 0, "n_valid_neg": 0}

    return {
        "n_pos_f3_missed_notes": n_pos,
        "n_neg_noise_r0_keys": len(noise_neg),
        "n_neg_no_oct_ctrl_keys": len(oct_neg),
        "meta": STAGE0B_META,
        "matched_fp": res_by_fpr,
        "octave_doubled_0_p12_auroc": oct_auroc,
    }


# ---------------------------------------------------------------------------
# Self-Test (`0` Real Audio Touched!)
# ---------------------------------------------------------------------------
def _check_ast_hygiene(self_p: Path) -> None:
    raw = self_p.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n"), "Script must be LF cr=0 with trailing newline"
    src = raw.decode("utf-8")
    tree = ast.parse(src)
    top_expr = [
        n.lineno for n in tree.body
        if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and n.lineno <= 30)
    ]
    assert not top_expr, f"AST top_expr not empty: {top_expr}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
            ok = any(kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in node.keywords)
            assert ok, f"np.load without allow_pickle=False at line {node.lineno}"
    # No literal private-root token in source
    assert ("custodian" + "_private") not in src, "Hardcoded private-root literal forbidden"


def run_selftest(br: Path, self_p: Path) -> int:
    print("[G06-S0 selftest] Starting (0 real audio)...", flush=True)
    assert __debug__, "Must NOT run with -O!"
    _check_ast_hygiene(self_p)
    print("  [PASS 1] AST/LF/allow_pickle/private-literal hygiene")

    install_audit_hook("G06_S0_SELFTEST", allow_public_receipts=False)
    for bad_p in (
        br / "benchmarks/G05/tier_a_blind_v5/manifest.json",
        br / "benchmarks/G01/blind_eval/foo",
        br / ("custodian_" + "private"),
        br / "expansion_bank_v2/x.flac",
        br.parent / "immutable_export/x",
        br.parents[1] / "AB-Lab/x",
    ):
        blocked = False
        try:
            os.stat(str(bad_p))
        except PermissionError:
            blocked = True
        assert blocked, f"Audit hook failed to block {bad_p}"
    blocked_ld = False
    try:
        os.listdir(str(br / ("custodian_" + "private")))
    except PermissionError:
        blocked_ld = True
    assert blocked_ld, "Audit hook failed to block listdir on private root"
    print("  [PASS 2] FORBIDDEN_MAIN audit hook blocks blind/private/bank/listdir")

    # Sanitizer & validator
    assert sanitize_mix_id("G02_TB", "g2d_01_2trk_keyscape_trilian_clean") == "G02_TB::g2d_01"
    assert sanitize_mix_id("G01_TB", "gt_01_same_synth_pad_arp_1") == "G01_TB::gt_01"
    assert sanitize_mix_id("G05_TB", "g5d_07") == "G05_TB::g5d_07"
    for bad_tag in ("blind_x", "private_y", "seal_z", "a b", "../x"):
        ok_rej = False
        try:
            validate_out_dir(self_p.parent / bad_tag, self_p.parent)
        except ValueError:
            ok_rej = True
        assert ok_rej, f"validate_out_dir failed to reject {bad_tag}"
    print("  [PASS 3] Anonymous mix ID sanitizer & --out-dir validation")

    # Load frozen B1 & check `_cov_to_bloch6` algebra
    obs_s3 = load_mod("g04_s3_st", br / "studies/G04_S3_integration/g04_s3_observer.py")
    par = obs_s3.load_parents(verify_sha=True)
    b1, s2b, g04_s2 = par["b1"], par["s2b"], par["g04_s2"]
    zL = np.array([0.7 - 0.3j]); zR = np.array([-0.2 + 0.5j])
    C_t = np.array([[zL[0]*np.conj(zL[0]), zL[0]*np.conj(zR[0])], [zR[0]*np.conj(zL[0]), zR[0]*np.conj(zR[0])]])
    p6_ref = b1._bloch6_from_z(zL, zR, 1.0)[:, 0]
    p6_got = _cov_to_bloch6(C_t)
    assert np.max(np.abs(p6_ref - p6_got)) < 1e-14, f"Bloch6 mismatch: {p6_ref} vs {p6_got}"
    assert abs((p6_got[0] + p6_got[1]) - np.real(np.trace(C_t))) < 1e-14
    print("  [PASS 4] _cov_to_bloch6 matches b1._bloch6_from_z & P6[0]+P6[1]=tr(C) (<1e-14)")

    # PA-CSW solo tone, scaling, silence, stereo unmasking, Nyquist guard
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    wc = WinCache()
    c5 = np.array([sr + i * int(0.005 * sr) for i in range(-2, 3)], dtype=np.int64)
    for k_t in (36, 57, 72, 96):
        f = midi_to_hz(k_t)
        w = np.stack([np.cos(2 * math.pi * f * t), np.cos(2 * math.pi * f * t)], axis=1) * FS_REF
        pr = float(np.mean(w * w)) * 1e-12
        C, B, _ = pa_csw_cov_at_freq(w, sr, c5, f, 10.0, wc)
        snr = _snr_sp_from_cov(C, B, pr)
        assert snr >= 18.0, f"Solo k={k_t} SNR_sp={snr:.2f} < 18 dB"
        # `0.5x` invariance
        C2, B2, _ = pa_csw_cov_at_freq(0.5 * w, sr, c5, f, 10.0, wc)
        snr2 = _snr_sp_from_cov(C2, B2, 0.25 * pr)
        assert abs(snr - snr2) < 1e-12, f"PA-CSW 0.5x diff {abs(snr - snr2)}"
    # Silence == 0.0
    wz = np.zeros((sr, 2), dtype=np.float64)
    Cz, Bz, _ = pa_csw_cov_at_freq(wz, sr, c5[:5] // 2, 440.0, 10.0, wc)
    assert _snr_sp_from_cov(Cz, Bz, 0.0) == 0.0
    # Nyquist guard
    assert pa_csw_cov_at_freq(wz, sr, c5[:5] // 2, 6 * midi_to_hz(108), 10.0, wc) is None
    # Stereo unmasking: quiet tone (R) at 440 Hz vs loud masker (L) at 440 + 2/L Hz
    L_s = float(np.clip(10.0 / 440.0, 0.024, 0.280))
    fm = 440.0 + 2.0 / L_s
    sig = 0.1 * np.cos(2 * math.pi * 440.0 * t + 0.3)
    msk = 1.0 * np.cos(2 * math.pi * fm * t + 1.1)
    w_sep = np.stack([msk, sig], axis=1)
    w_cop = np.stack([msk + sig, msk + sig], axis=1)
    Cs, Bs, _ = pa_csw_cov_at_freq(w_sep, sr, c5, 440.0, 10.0, wc)
    Cc, Bc, _ = pa_csw_cov_at_freq(w_cop, sr, c5, 440.0, 10.0, wc)
    snr_sep = _snr_sp_from_cov(Cs, Bs, float(np.mean(w_sep ** 2)) * 1e-12)
    snr_cop = _snr_sp_from_cov(Cc, Bc, float(np.mean(w_cop ** 2)) * 1e-12)
    assert snr_sep > snr_cop + 8.0, f"Stereo unmask failed: sep={snr_sep:.2f} vs cop={snr_cop:.2f}"
    # FastPaCswBank Parseval scaling parity
    bk1 = b1.MultiResParsevalBankS3(sr)
    bk0 = FastPaCswBank(sr, b1.S3_CENTERS, bk1.key_h_band, n_cyc=10.0)
    wa = np.stack([np.cos(2 * math.pi * 440.0 * t), np.cos(2 * math.pi * 440.0 * t)], axis=1) * FS_REF
    fr0, _ = bk0.extract_cluster(wa, c5, float(np.mean(wa ** 2)) * 1e-12)
    assert abs(float(fr0["p_raw_db"][69 - 21, 0]) - (-3.0103)) < 0.25, f"Parseval mismatch: {fr0['p_raw_db'][69-21,0]}"
    print(f"  [PASS 5] PA-CSW solo/0.5x/silence/Nyquist/stereo-unmask ({snr_sep:.1f} vs {snr_cop:.1f} dB)/Parseval")

    # Stage 0b `0.5x` degree-`0` gain invariance + `L <-> R` symmetry + silence
    t4 = np.arange(sr * 4, dtype=np.float64) / float(sr)
    env_a = np.where((t4 >= 0.3) & (t4 <= 1.2), 1.0, 0.0) + np.where((t4 >= 2.1) & (t4 <= 3.0), 1.0, 0.0)
    wL = env_a * (np.cos(2 * math.pi * 220.0 * t4) + 0.6 * np.cos(2 * math.pi * 440.0 * t4 + 0.2)) * (1.0 + 0.2 * np.sin(2 * math.pi * 6.0 * t4))
    wR = env_a * (0.4 * np.cos(2 * math.pi * 220.0 * t4 + 0.5) + 0.3 * np.cos(2 * math.pi * 660.0 * t4))
    ws = np.stack([wL, wR], axis=1)
    rt1, re1, rz1 = _clip_recurrence_features(ws, sr, wc)
    rt2, re2, rz2 = _clip_recurrence_features(0.5 * ws, sr, wc)
    rt3, re3, rz3 = _clip_recurrence_features(ws[:, ::-1], sr, wc)
    r_base = compute_stage0b_cluster(ws, sr, 0.3, 2.0, 4.0, float(np.mean(ws ** 2)) * 1e-12, rt1, re1, rz1, [57, 60, 69])
    r_half = compute_stage0b_cluster(0.5 * ws, sr, 0.3, 2.0, 4.0, 0.25 * float(np.mean(ws ** 2)) * 1e-12, rt2, re2, rz2, [57, 60, 69])
    r_swap = compute_stage0b_cluster(ws[:, ::-1], sr, 0.3, 2.0, 4.0, float(np.mean(ws ** 2)) * 1e-12, rt3, re3, rz3, [57, 60, 69])
    max_d_half = 0.0; max_d_swap = 0.0
    for k in (57, 60, 69):
        for f in STAGE0B_FAMS:
            v1, v2, v3 = r_base[k][f], r_half[k][f], r_swap[k][f]
            assert (v1 is None) == (v2 is None) == (v3 is None)
            if v1 is not None:
                max_d_half = max(max_d_half, abs(v1 - v2))
                max_d_swap = max(max_d_swap, abs(v1 - v3))
    assert max_d_half < 1e-12, f"Stage 0b 0.5x violation: {max_d_half}"
    assert max_d_swap < 1e-12, f"Stage 0b L<->R swap violation: {max_d_swap}"
    # Family G anti-self-match check
    assert r_base[57]["G_best_t"] is not None and abs(r_base[57]["G_best_t"] - 0.36) > 0.5, f"G self-match: {r_base[57]}"
    env_iso = np.where((t4 >= 0.3) & (t4 <= 0.6), 1.0, 0.0)
    w_iso = np.stack([env_iso * np.cos(2 * math.pi * 220.0 * t4)] * 2, axis=1)
    rti, rei, rzi = _clip_recurrence_features(w_iso, sr, wc)
    ri = compute_stage0b_cluster(w_iso, sr, 0.3, 4.0, 4.0, float(np.mean(w_iso ** 2)) * 1e-12, rti, rei, rzi, [57])
    assert ri[57]["G_recurrence"] == 0.0 and ri[57]["G_best_t"] is None, f"G matched itself on isolated burst: {ri[57]}"
    # Family F bicoherence `n_seg < 4` -> `None`, phase-locked vs independent
    b_short, _, ns_short = _compute_bicoherence_hpl(ws[: int(0.05 * sr)], sr, 220.0, [0.0], 0.05)
    assert b_short is None and ns_short < 4
    b_lock, hpl_lock, ns_lock = _compute_bicoherence_hpl(ws, sr, 220.0, [0.3], 4.0)
    assert b_lock is not None and b_lock > 0.85, f"Phase-locked b2={b_lock} (n_seg={ns_lock})"
    # Independent phase per burst across 10 short repeats
    rng = np.random.default_rng(7)
    w_ind = np.zeros((sr * 6, 2), dtype=np.float64)
    anchors = []
    for bi in range(10):
        ta = 0.2 + bi * 0.55
        anchors.append(ta)
        i0 = int(ta * sr); i1 = i0 + int(0.09 * sr)
        tt = np.arange(i1 - i0) / float(sr)
        p1, p2 = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
        s = np.cos(2 * math.pi * 220.0 * tt + p1) + 0.6 * np.cos(2 * math.pi * 440.0 * tt + p2)
        w_ind[i0:i1, 0] = s; w_ind[i0:i1, 1] = s
    b_ind, _, ns_ind = _compute_bicoherence_hpl(w_ind, sr, 220.0, anchors, 6.0)
    assert b_ind is not None and b_ind < 0.45, f"Independent-phase b2={b_ind} (n_seg={ns_ind})"
    print(f"  [PASS 6] Stage 0b 0.5x ({max_d_half:.1e}), L<->R ({max_d_swap:.1e}), G anti-self-match, F b2 ({b_lock:.2f} vs {b_ind:.2f})")

    # Instrumented D15 exact parity
    fn_d15, fn_ex = build_instrumented_d15(s2b)
    evs_t = [
        {"pitch_midi": 48, "onset_s": 0.1, "offset_s": 0.6},
        {"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.6},
        {"pitch_midi": 64, "onset_s": 0.8, "offset_s": 1.3},
        {"pitch_midi": 72, "onset_s": 0.8, "offset_s": 1.3},
    ]
    raw_t = np.array([[0.8, 0.1]*6 + [0.2], [-0.8, 0.2]*6 + [0.1], [0.75, 0.12]*6 + [0.18], [-0.75, 0.22]*6 + [0.12]], dtype=np.float64)
    o_ref, d_ref = s2b.assign_tracks_g02s2(evs_t, raw_t, event_cues_mode="dur_coon", return_diagnostics=True)
    o_ins, d_ins = fn_d15(evs_t, raw_t, event_cues_mode="dur_coon", return_diagnostics=True)
    assert o_ref == o_ins and d_ins["k_hat"] == d_ref["k_hat"] and "k_s4" in d_ins
    print("  [PASS 7] Instrumented D15 exact 0-diff parity")

    # Instrumented infer_frame_g04s3 compiles cleanly
    _ = build_instrumented_infer_g04s3(obs_s3, g04_s2)
    print("  [PASS 8] Instrumented infer_frame_g04s3 compiled cleanly")

    # Chance-corrected octave baseline sanity
    gts = [{48, 55, 64} for _ in range(40)]
    prs_oct = [{60, 67, 76} for _ in range(40)]
    cc1 = chance_corrected_octave(prs_oct, gts, seed=1, B=100)
    # Exact analytic 12-class chance recall for |gt|=3, |pred|=3: 1 - (11/12)^3 = 0.2303 -> excess = 0.7697
    assert 0.70 < cc1["excess_share_unif"] < 0.84 and cc1["confusion"]["pm12"] == 120, f"cc1={cc1}"
    prs_rnd = [{48, 50, 53} for _ in range(40)]
    cc0 = chance_corrected_octave(prs_rnd, gts, seed=2, B=100)
    assert cc0["shuffle_f1_contrib"] > 0.0
    print(f"  [PASS 9] Chance-corrected octave (excess={cc1['excess_share_unif']:.2f}, contrib={cc0['shuffle_f1_contrib']:.3f})")

    # JSON `allow_nan=False` check
    ok_nan = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        ok_nan = True
    assert ok_nan
    assert json.dumps({"x": None}, allow_nan=False) == '{"x": null}'
    print("  [PASS 10] JSON rejects NaN and emits null; ALL 10/10 SELFTESTS PASSED!", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    self_p = Path(__file__).resolve()
    study_dir = self_p.parent
    br = self_p.parents[2]
    root = br.parents[1]

    ap = argparse.ArgumentParser(description="G06-S0 lossless representation-vs-observer funnel + Stage 0b A-I probe.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=study_dir / "run_s0_live")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--timeout-s", type=float, default=7200.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_dir = validate_out_dir(args.out_dir, study_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty --out-dir (single-run 0-retry rule): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    install_audit_hook("G06_S0_MAIN", allow_public_receipts=True)
    t_all = time.perf_counter()

    c_free_pre = round(shutil.disk_usage(out_dir.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # PRE SHA-256 verification of pinned files (`13/13` observers + key docs/seals)
    tracked: Dict[str, Path] = {"self_script": self_p}
    for k, (rel, _) in PINNED_FILES.items():
        tracked[k] = br / rel
    for g in ("G02", "G03", "G04", "G05"):
        tracked[f"{g}_tb_dev_manifest"] = br / f"benchmarks/{g}/tier_b_dev/manifest.json"
    tracked["G05_ta_dev_manifest"] = br / "benchmarks/G05/tier_a_dev/manifest.json"
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, (_, exp) in PINNED_FILES.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g05_seal_a", "g05_seal_b"):
        rc = load_json_strict(tracked[sk])
        qo = rc.get("blind_v5_queries_opened", rc.get("queries_opened"))
        assert type(qo) is int and qo == 0, f"{sk} queries_opened={qo!r}"
        assert rc.get("permanently_retired") is False, f"{sk} permanently_retired != False"
    print(f"[G06-S0] PRE SHA verified ({len(sha_pre)} files, 13/13 observers exact, G05 seals 0/False, C: {c_free_pre} GB)", flush=True)

    # Load frozen modules & zero-shot calibrations
    ev5 = load_mod("ev5_s0m", br / "benchmarks/G05/eval_g05_dev.py")
    ev4 = load_mod("ev4_s0m", br / "benchmarks/G04/eval_g04_dev.py")
    hlp = load_mod("hlp_s0m", br / "benchmarks/G01/g01_s04_adapter.py")
    obs_s3 = load_mod("g04_s3_s0m", br / "studies/G04_S3_integration/g04_s3_observer.py")
    par = obs_s3.load_parents(verify_sha=True)
    ev5.build_and_assert_quadruple_b3_cfgs(obs_s3, par)

    t_cal = time.perf_counter()
    cals_g3 = par["g03_s2"].build_calibrations(par)
    cal48_g4 = obs_s3.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=par))
    cal441_g4 = obs_s3.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=par))
    cal_pack = {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
    print(f"[G06-S0] Zero-shot calibrations built in {time.perf_counter() - t_cal:.2f}s", flush=True)

    # Build catalog: strictly `42` `G01-G05 dev` TB + `65` `G05 TA dev`
    all_items, meta_store, _ = ev5._build_catalog_g05(br, root, hlp, ev4, include_shield=True, include_sweep=False)
    aud = load_json_strict(br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json")
    cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in aud["tracks"]}

    keep_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G05_TA"}
    jobs: List[Dict[str, Any]] = []
    tb_count = 0; ta_count = 0; tot_primary_gt = 0
    tb_rms_vals: List[float] = []
    for it in all_items:
        suite = str(it["suite"])
        if suite not in keep_suites:
            continue
        raw_key = str(it["key"])
        eid = str(it["eid"])
        m = meta_store[raw_key]
        am = m.get("am", {}) if isinstance(m.get("am"), dict) else {}
        notes, n_sub_sh, n_sup_sh = build_normalized_gt(suite, eid, m["gt"], am, cls_map)
        mix_id = sanitize_mix_id(suite, eid)
        if suite.endswith("_TB"):
            tb_count += 1
            tot_primary_gt += len(notes)
            wr, _ = sf.read(it["audio_abs"], dtype="float64", always_2d=True)
            tb_rms_vals.append(math.sqrt(max(float(np.mean((wr * float(it["scale"])) ** 2)), 1e-30)))
        else:
            ta_count += 1
        pans = [round(float(t.get("pan", 0.0)), 4) for t in am.get("tracks", [])] if am.get("tracks") else None
        jobs.append({
            "suite": suite, "raw_key": raw_key, "eid": eid, "mix_id": mix_id,
            "sr": int(it["sr"]), "scale": float(it["scale"]), "audio_abs": it["audio_abs"],
            "notes": notes, "n_sub_shadow": n_sub_sh, "n_sup_shadow": n_sup_sh,
            "n_tracks": int(am.get("n_tracks", m.get("n_tracks", len({n["track_anon"] for n in notes})))),
            "is_tight_pan": bool(am["is_tight_pan"]) if ("is_tight_pan" in am and am["is_tight_pan"] is not None) else None,
            "archetype": int(am["archetype"]) if ("archetype" in am and am["archetype"] is not None) else None,
            "pans": pans,
            "rest": list(m.get("rest", [])) if suite == "G05_TA" else [],
            "est_cost": float(it["dur_s"]) * (10.0 if suite.endswith("_TB") else 1.0),
        })

    assert tb_count == 42, f"Expected 42 TB dev mixes, got {tb_count}"
    assert tot_primary_gt == 6719, f"Expected 6,719 primary GT notes, got {tot_primary_gt}"
    assert ta_count == 65, f"Expected 65 G05 TA dev excerpts, got {ta_count}"

    # Add `12` deterministic matched-power broadband/reverb noise controls
    med_rms = float(np.median(tb_rms_vals)) if tb_rms_vals else 1000.0
    for nid, narr in make_noise_controls(med_rms, sr=44100, dur_s=4.0):
        jobs.append({
            "suite": "NOISE_CTRL", "raw_key": f"NOISE_CTRL::{nid}", "eid": nid, "mix_id": f"NOISE_CTRL::{nid}",
            "sr": 44100, "scale": 1.0, "audio_abs": None, "wav_arr": narr,
            "notes": [], "n_sub_shadow": 0, "n_sup_shadow": 0, "n_tracks": 0,
            "is_tight_pan": None, "archetype": None, "pans": None, "rest": [], "est_cost": 4.0,
        })

    # LPT ordering for zero worker tail
    jobs.sort(key=lambda j: (-j["est_cost"], j["mix_id"]))
    n_workers = max(1, min(int(args.workers), len(jobs)))
    print(f"[G06-S0] Dispatching {len(jobs)} jobs (42 TB / 6,719 GT + 65 TA + 12 noise) to {n_workers} CPU workers (LPT)...", flush=True)

    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    out_q = ctx.Queue()
    for j in jobs:
        work_q.put(j)
    for _ in range(n_workers):
        work_q.put(None)

    procs = [ctx.Process(target=_worker_fn, args=(w, str(br), cal_pack, work_q, out_q)) for w in range(n_workers)]
    results: Dict[str, Dict[str, Any]] = {}
    done_w = 0
    worker_blocked = 0
    t_wait = time.perf_counter()
    try:
        for p in procs:
            p.start()
        while done_w < n_workers:
            rem_t = args.timeout_s - (time.perf_counter() - t_wait)
            if rem_t <= 0:
                raise TimeoutError(f"G06-S0 worker timeout after {args.timeout_s}s ({len(results)}/{len(jobs)} done)")
            try:
                msg = out_q.get(timeout=min(60.0, rem_t))
            except queue.Empty:
                dead = [(i, p.exitcode) for i, p in enumerate(procs) if (not p.is_alive()) and p.exitcode not in (0, None)]
                if dead:
                    raise RuntimeError(f"G06-S0 worker(s) died unexpectedly: {dead} ({len(results)}/{len(jobs)} done)")
                if all(not p.is_alive() for p in procs) and out_q.empty():
                    break
                continue
            if msg[0] == "ITEM":
                _, _, rkey, payload = msg
                results[rkey] = payload
                if len(results) == 1 or len(results) % 10 == 0 or len(results) == len(jobs):
                    print(f"[G06-S0] collected {len(results)}/{len(jobs)} items (done_w={done_w}/{n_workers}, elapsed={time.perf_counter()-t_wait:.1f}s)", flush=True)
            elif msg[0] == "DONE":
                _, _, wb = msg
                worker_blocked += int(wb)
                done_w += 1
            elif msg[0] == "ERR":
                _, wid, tb_s = msg
                raise RuntimeError(f"Worker {wid} failed:\n{tb_s}")
        for p in procs:
            p.join(timeout=30.0)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)

    assert len(results) == len(jobs), f"Missing results: {len(results)} != {len(jobs)}"

    # ---- Aggregate ----
    tb_mixes = sorted([r["mix_rec"] for rk, r in results.items() if r["mix_rec"]["suite"].endswith("_TB")], key=lambda x: x["mix_id"])
    ta_mixes = sorted([r["mix_rec"] for rk, r in results.items() if r["mix_rec"]["suite"] == "G05_TA"], key=lambda x: x["mix_id"])
    assert len(tb_mixes) == 42 and len(ta_mixes) == 65
    all_notes: List[Dict[str, Any]] = []
    for rk in sorted(results.keys()):
        all_notes.extend(results[rk]["note_rows"])
    all_notes.sort(key=lambda r: (r["mix_id"], r["onset_s"], r["pitch_midi"], r["track_id"]))
    assert len(all_notes) == 6719

    # Verify live `B3` exact `0`-diff parity vs frozen `g05_dev_baseline_events.json` (`77` items) & `g04_s3b` (`8` TB)
    parity_g5_diffs = 0; parity_g5_checked = 0
    p0b_ev_p = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_events.json"
    if p0b_ev_p.is_file():
        p0b_ev = load_json_strict(p0b_ev_p)
        for rk, r in results.items():
            if rk in p0b_ev and "arm5_g04_s3b_b2_b1_d15" in p0b_ev[rk]:
                parity_g5_checked += 1
                ref_e = p0b_ev[rk]["arm5_g04_s3b_b2_b1_d15"]
                got_e = r["ev_b3"]
                if ref_e != got_e:
                    parity_g5_diffs += 1
    parity_g4_diffs = 0; parity_g4_checked = 0
    g4_ev_p = br / "studies/G04_S3_integration/dev_run_s3b/g04_s3b_phase_b_events.json"
    if g4_ev_p.is_file():
        g4_ev = load_json_strict(g4_ev_p)
        for rk, r in results.items():
            if rk in g4_ev and "s3b_b2_b1__c12" in g4_ev[rk]:
                parity_g4_checked += 1
                ref_e = g4_ev[rk]["s3b_b2_b1__c12"]
                got_e = r["ev_b3"]
                if ref_e != got_e:
                    parity_g4_diffs += 1

    # Stage 0b aggregation
    s0b_pos = []; s0b_neg = []; s0b_oct = []
    r0_01 = None; r0_02 = None
    for rk in sorted(results.keys()):
        r = results[rk]
        s0b_pos.extend(r["s0b_pos"])
        s0b_neg.extend(r["s0b_neg"])
        s0b_oct.extend(r["s0b_oct"])
        if r["s0b_r0"] is not None:
            if "R0_01_" in rk:
                r0_01 = r["s0b_r0"]
            elif "R0_02_" in rk:
                r0_02 = r["s0b_r0"]
    s0b_agg = aggregate_stage0b(s0b_pos, s0b_neg, s0b_oct)

    # Exact `R0_01` (0.5x) vs `R0_02` (2.0x) Stage 0b check
    r0_0b_max_diff: Dict[str, Optional[float]] = {}
    if r0_01 is not None and r0_02 is not None:
        for f in STAGE0B_FAMS:
            ds = []
            for a, b in zip(r0_01[f], r0_02[f]):
                if a is not None and b is not None:
                    ds.append(abs(float(a) - float(b)))
            r0_0b_max_diff[f] = float(max(ds)) if ds else None

    # Stage 0 & 1 pooled summary
    in_rng_notes = [n for n in all_notes if not n["is_sub_a0"] and n["pitch_midi"] <= 108]
    rung_counts = dict(sorted(collections.Counter(n["rung_lost"] for n in all_notes).items()))
    clause_counts = dict(sorted(collections.Counter(n["exact_clause"] for n in all_notes).items()))
    snr_buckets = dict(sorted(collections.Counter(str(n["snr_sp_bucket"]) for n in in_rng_notes).items()))
    dp_buckets = dict(sorted(collections.Counter(str(n["dp_h1_bucket"]) for n in in_rng_notes).items()))
    s3_part_counts = dict(sorted(collections.Counter(n["s3_miss_part"] for n in all_notes if n["s3_miss_part"] is not None).items()))
    tot_fn50 = sum(s3_part_counts.values())

    # Prediction-specific exact metrics (for all 15 scientific + 2 custody!)
    f3_missed = [n for n in in_rng_notes if not n["in_f3_skirt"]]
    n_f3m = len(f3_missed)
    f_masked_all_dir = sum(1 for n in f3_missed if n["snr_sp_db"] is not None and n["snr_sp_db"] < 0.0) / max(n_f3m, 1)
    f_dp_buried_f3m = sum(1 for n in f3_missed if n["dp_h1_db"] is not None and n["dp_h1_db"] < -20.0) / max(n_f3m, 1)
    f_snr_lt_m20_f3m = sum(1 for n in f3_missed if n["snr_sp_db"] is not None and n["snr_sp_db"] < -20.0) / max(n_f3m, 1)

    s0_unm = [n for n in in_rng_notes if n["snr_sp_db"] is not None and n["snr_sp_db"] >= 0.0]
    s0_unm_sub = [n for n in s0_unm if n["pitch_midi"] <= 59]
    s0_unm_mid = [n for n in s0_unm if n["pitch_midi"] >= 60]
    f_s1_sublow = sum(1 for n in s0_unm_sub if not n["ok_tonal"]) / max(len(s0_unm_sub), 1)
    f_s1_midshort = sum(1 for n in s0_unm_mid if not n["ok_tonal"]) / max(len(s0_unm_mid), 1)

    n_step0_drop_ok = sum(1 for n in in_rng_notes if not n["ok_tonal"])
    n_step0_drop_h1p = sum(1 for n in in_rng_notes if not (n["ok_tonal"] and n["tbcr_db"] is not None and n["tbcr_db"] >= 6.0))
    n_prerank_drop = sum(1 for n in in_rng_notes if n["ok_tonal"] and (not n["in_prerank14"]))
    n_step0_pass = sum(1 for n in in_rng_notes if n["ok_tonal"])

    s0_ge_m12 = [n for n in in_rng_notes if n["snr_sp_db"] is not None and n["snr_sp_db"] >= -12.0]
    f_s0_ge_m12_drop_ok = sum(1 for n in s0_ge_m12 if not n["ok_tonal"]) / max(len(s0_ge_m12), 1)
    tbcr_fail = [n for n in in_rng_notes if n["tbcr_db"] is not None and n["tbcr_db"] < 7.5]
    f_snr_ge_75_given_tbcr_fail = sum(1 for n in tbcr_fail if n["snr_sp_db"] is not None and n["snr_sp_db"] >= 7.5) / max(len(tbcr_fail), 1)

    # `A-G06S0-P2`: `sub U low` (`MIDI 21-59`) `SNR_sp >= -12 dB` with finite `ioi_ms`
    sub_m12_fast = [n for n in s0_ge_m12 if n["pitch_midi"] <= 59 and n["ioi_ms"] is not None and n["ioi_ms"] <= 250.0]
    sub_m12_slow = [n for n in s0_ge_m12 if n["pitch_midi"] <= 59 and n["ioi_ms"] is not None and n["ioi_ms"] > 500.0]
    fail_fast = sum(1 for n in sub_m12_fast if not n["ok_tonal"]) / max(len(sub_m12_fast), 1)
    fail_slow = sum(1 for n in sub_m12_slow if not n["ok_tonal"]) / max(len(sub_m12_slow), 1)

    # Stage 2 pooled summary
    def _pool_s2(key: str) -> Dict[str, Any]:
        tp = sum(m["stage2"][key]["tp"] for m in tb_mixes)
        fp = sum(m["stage2"][key]["fp"] for m in tb_mixes)
        fn = sum(m["stage2"][key]["fn"] for m in tb_mixes)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        macro_f1 = float(np.mean([m["stage2"][key]["f1"] for m in tb_mixes]))
        macro_r = float(np.mean([m["stage2"][key]["rec"] for m in tb_mixes]))
        return {"tp": tp, "fp": fp, "fn": fn, "micro_p": _sf(p), "micro_r": _sf(r), "micro_f1": _sf(f1), "macro_f1": _sf(macro_f1), "macro_r": _sf(macro_r)}

    s2_pooled = {k: _pool_s2(k) for k in ("s1_f3_skirt", "s1_f3_mp16", "s1_f3_ok_tonal_bypass", "s0_f3_skirt")}
    # Threshold sweep pooled
    thrs = next(r["stage2_raw"]["thrs"] for r in results.values() if r["stage2_raw"] is not None)
    sw_s0_tot = np.zeros((len(thrs), 3), dtype=np.int64)
    sw_s1_tot = np.zeros((len(thrs), 3), dtype=np.int64)
    for r in results.values():
        if r["stage2_raw"] is not None:
            sw_s0_tot += np.asarray(r["stage2_raw"]["sw_s0"], dtype=np.int64)
            sw_s1_tot += np.asarray(r["stage2_raw"]["sw_s1"], dtype=np.int64)
    sweep_table = []
    for ti, th in enumerate(thrs):
        def _row(arr):
            tp, fp, fn = int(arr[0]), int(arr[1]), int(arr[2])
            p = tp / max(tp + fp, 1); r_ = tp / max(tp + fn, 1); f1 = 2 * p * r_ / max(p + r_, 1e-12)
            return {"tp": tp, "fp": fp, "fn": fn, "f1": _sf(f1), "r": _sf(r_), "p": _sf(p)}
        sweep_table.append({"thr_db": th, "s0_snr_sp": _row(sw_s0_tot[ti]), "s1_tbcr": _row(sw_s1_tot[ti])})
    best_s0_sw = max(sweep_table, key=lambda x: x["s0_snr_sp"]["f1"])
    best_s1_sw = max(sweep_table, key=lambda x: x["s1_tbcr"]["f1"])
    kt_s0_r = sum(m["stage2"]["kt_s0_tp"] for m in tb_mixes) / max(sum(m["stage2"]["kt_tot"] for m in tb_mixes), 1)
    kt_s1_r = sum(m["stage2"]["kt_s1_tp"] for m in tb_mixes) / max(sum(m["stage2"]["kt_tot"] for m in tb_mixes), 1)

    # Confusion & chance-corrected octave across 42 mixes
    conf_tot = {k: sum(m["stage2"]["chance_oct"]["confusion"][k] for m in tb_mixes) for k in ("exact_snd", "pm12", "pm24", "pm7_pm19", "other_pc", "fn")}
    oct_macro = {
        k: _sf(float(np.mean([m["stage2"]["chance_oct"][k] for m in tb_mixes])))
        for k in ("snd_f1", "oct_f1", "oct_f1_shuffle", "shuffle_f1_contrib", "snd_r", "oct_r", "oct_r_shuffle", "excess_share_unif", "excess_share_dist")
    }

    # Stage 3 macro-42 & G05-12 & duration-stratified recall
    def _mean_s3(ms: Sequence[Dict[str, Any]], k: str) -> float:
        return float(np.mean([m["stage3"][k] for m in ms]))

    g5_tb = [m for m in tb_mixes if m["suite"] == "G05_TB"]
    g25_tb = [m for m in tb_mixes if m["suite"] != "G01_TB"]
    m50_42 = _mean_s3(tb_mixes, "m50_snd")
    m100_42 = _mean_s3(tb_mixes, "m100_snd")
    m150_42 = _mean_s3(tb_mixes, "m150_snd")
    m200_42 = _mean_s3(tb_mixes, "m200_snd")
    m250_42 = _mean_s3(tb_mixes, "m250_snd")
    fr100_42 = _mean_s3(tb_mixes, "fr100_snd")
    m50_sh_42 = _mean_s3(tb_mixes, "m50_shift")
    m50_clk_42 = _mean_s3(tb_mixes, "m50_snd_clock")
    lag_share_42 = (m250_42 - m50_42) / max(fr100_42 - m50_42, 1e-6)
    s_lag_50_250 = s3_part_counts.get("d_lag_50_250", 0) / max(tot_fn50, 1)

    dur_strata: Dict[str, Any] = {}
    for dbk in ("le_100", "100_250", "250_600", "gt_600"):
        sub = [n for n in in_rng_notes if n["dur_bucket"] == dbk]
        dur_strata[dbk] = {"n": len(sub), "tp50": sum(1 for n in sub if n["in_m50"]), "rec50": _sf(sum(1 for n in sub if n["in_m50"]) / max(len(sub), 1))}
    sub_gt250 = [n for n in in_rng_notes if n["dur_ms"] > 250.0]
    dur_strata["gt_250_union"] = {"n": len(sub_gt250), "tp50": sum(1 for n in sub_gt250 if n["in_m50"]), "rec50": _sf(sum(1 for n in sub_gt250 if n["in_m50"]) / max(len(sub_gt250), 1))}

    # Stage 4 aggregation
    def _agg_s4(ms: Sequence[Dict[str, Any]], mode: str) -> Dict[str, Any]:
        if not ms:
            return {"n": 0}
        rs = [m["stage4"][mode] for m in ms]
        deg_vals = [r["deg_ari_excl"] for r in rs if r["deg_ari_excl"] is not None]
        iso_vals = [r["iso_zero_rate"] for r in rs if r["iso_zero_rate"] is not None]
        return {
            "n": len(rs),
            "exact_k_n": sum(int(r["exact_k"]) for r in rs),
            "exact_k_rate": _sf(sum(int(r["exact_k"]) for r in rs) / len(rs)),
            "k_ge_4_rate": _sf(sum(1 for r in rs if r["k_hat"] >= 4) / len(rs)),
            "k_eq_1_rate": _sf(sum(1 for r in rs if r["k_hat"] == 1) / len(rs)),
            "under_split_rate": _sf(sum(1 for r in rs if r["k_hat"] < r["k_gt"]) / len(rs)),
            "mean_k_gt": _sf(float(np.mean([r["k_gt"] for r in rs]))),
            "mean_k_s1": _sf(float(np.mean([r["k_s1_nodes"] for r in rs]))),
            "mean_k_bic": _sf(float(np.mean([r["k_bic"] for r in rs]))),
            "mean_k_s4": _sf(float(np.mean([r["k_s4"] for r in rs]))),
            "mean_k_s5": _sf(float(np.mean([r["k_s5"] for r in rs]))),
            "mean_k_hat": _sf(float(np.mean([r["k_hat"] for r in rs]))),
            "mean_kbic_minus_khat": _sf(float(np.mean([r["k_bic"] - r["k_hat"] for r in rs]))),
            "n_post_bic_reduced": sum(1 for r in rs if r["k_hat"] < r["k_bic"]),
            "n_oracle_k_collapse": sum(1 for r in rs if r["oracle_k_collapse"]),
            "ari_mean": _sf(float(np.mean([r["ari"] for r in rs if r["ari"] is not None]))),
            "deg_ari_excl_mean": _sf(float(np.mean(deg_vals))) if deg_vals else None,
            "deg_ari_excl_n": len(deg_vals),
            "track_f1_mean": _sf(float(np.mean([r["track_f1"] for r in rs if r["track_f1"] is not None]))),
            "iso_zero_rate_mean": _sf(float(np.mean(iso_vals))) if iso_vals else None,
            "mean_d_eff": _sf(float(np.mean([r["d_eff"] for r in rs if r["d_eff"] is not None]))),
            "mean_b_mono": _sf(float(np.mean([r["b_mono"] for r in rs if r["b_mono"] is not None]))),
        }

    tb_4trk = [m for m in tb_mixes if m["n_tracks"] == 4]
    tb_kge3 = [m for m in tb_mixes if m["n_tracks"] >= 3]
    tb_tight = [m for m in tb_mixes if m["is_tight_pan"] is True]  # `E84-G4`: strictly `is_tight_pan == True` (`5` mixes!)
    g2_pans = {m["mix_id"]: m["pans"] for m in tb_mixes if m["suite"] == "G02_TB"}
    s4_agg = {
        "all_42": {md: _agg_s4(tb_mixes, md) for md in ("4a_gt", "4b_gt_fk", "4c_b3", "4d_b3_fk")},
        "g05_12": {md: _agg_s4(g5_tb, md) for md in ("4a_gt", "4b_gt_fk", "4c_b3", "4d_b3_fk")},
        "n_trk_2": {md: _agg_s4([m for m in tb_mixes if m["n_tracks"] == 2], md) for md in ("4a_gt", "4c_b3")},
        "n_trk_3": {md: _agg_s4([m for m in tb_mixes if m["n_tracks"] == 3], md) for md in ("4a_gt", "4c_b3")},
        "n_trk_4": {md: _agg_s4(tb_4trk, md) for md in ("4a_gt", "4b_gt_fk", "4c_b3", "4d_b3_fk")},
        "n_trk_ge3": {md: _agg_s4(tb_kge3, md) for md in ("4a_gt", "4b_gt_fk", "4c_b3", "4d_b3_fk")},
        "tight_pan_true": {"mix_ids": [m["mix_id"] for m in tb_tight], "stats": {md: _agg_s4(tb_tight, md) for md in ("4a_gt", "4b_gt_fk", "4c_b3", "4d_b3_fk")}},
        "g02_pan_metadata": g2_pans,
    }
    ta_s4_map = {m["mix_id"]: m["stage4"].get("4a_gt") for m in ta_mixes if "4a_gt" in m["stage4"]}
    m3_05_4a = ta_s4_map.get("G05_TA::M3_05_ctrl_linked_stack_1trk")
    m8_09_4a = ta_s4_map.get("G05_TA::M8_09_ctrl_2trk_simul_oct_double")

    # Reversal rules `(R1-R4)` (including `E84-G8` `(R1)` tightening)
    r1_ok_byp_rec = s2_pooled["s1_f3_ok_tonal_bypass"]["micro_r"]
    r1_s0_unm_share = len(s0_unm) / max(len(in_rng_notes), 1)
    r1_fires = bool(lag_share_42 > 0.60 and r1_ok_byp_rec >= 0.70)
    r1_diag_old_or = bool(lag_share_42 > 0.60 and (r1_ok_byp_rec >= 0.70 or r1_s0_unm_share >= 0.70))
    r2_snr_fires = bool(f_masked_all_dir > 0.60)
    r2_dp_fires = bool(f_dp_buried_f3m > 0.60)
    r3_4trk_ek = s4_agg["n_trk_4"]["4a_gt"]["exact_k_rate"]
    r3_tp_ari = s4_agg["tight_pan_true"]["stats"]["4a_gt"]["ari_mean"]
    r3_tp_ek = s4_agg["tight_pan_true"]["stats"]["4a_gt"]["exact_k_rate"]
    r3_tp_k1 = s4_agg["tight_pan_true"]["stats"]["4a_gt"]["k_eq_1_rate"]
    r3_defer = bool(r3_4trk_ek >= 0.75 and r3_tp_ari >= 0.50)
    r3_advance = bool(r3_tp_ek <= 0.25 or r3_tp_k1 >= 0.50)

    # `(R4)` from Stage 0b (`fpr_01` primary, logging `fpr_05` companion + AUROC `>= 0.58` / `+0.08` above `0.50`)
    r4_clear_fams_seq_01 = [f for f in STAGE0B_FAMS if (s0b_agg["matched_fp"]["fpr_01"]["sequential_marginal_rec"][f] or 0.0) >= 0.020]
    r4_clear_fams_loo_01 = [f for f in STAGE0B_FAMS if (s0b_agg["matched_fp"]["fpr_01"]["loo_unique"][f]["unique_rec"] or 0.0) >= 0.020]
    r4_clear_fams_seq_05 = [f for f in STAGE0B_FAMS if (s0b_agg["matched_fp"]["fpr_05"]["sequential_marginal_rec"][f] or 0.0) >= 0.020]
    r4_clear_fams_auroc = []
    for f in STAGE0B_FAMS:
        au = s0b_agg["octave_doubled_0_p12_auroc"]["by_metric"][f]["auroc"]
        if f == "F_bicoh_hpl":
            au2 = s0b_agg["octave_doubled_0_p12_auroc"]["by_metric"]["F_1mb2"]["auroc"]
            if au2 is not None and (au is None or abs(au2 - 0.5) > abs(au - 0.5)):
                au = au2
        if au is not None and abs(au - 0.5) >= 0.08:
            r4_clear_fams_auroc.append(f)
    r4_union_01 = sorted(set(r4_clear_fams_seq_01) | set(r4_clear_fams_auroc))

    reversal_rules = {
        "R1_primary_E84_G8": {"fires": r1_fires, "lag_share_42": _sf(lag_share_42), "fn_lag_over_fn50": _sf(s_lag_50_250), "s1_f3_ok_byp_micro_r": r1_ok_byp_rec, "diag_s0_snr_ge0_share": _sf(r1_s0_unm_share), "diag_old_or_would_fire": r1_diag_old_or},
        "R2": {"fires_any": bool(r2_snr_fires or r2_dp_fires), "fires_snr": r2_snr_fires, "fires_dp": r2_dp_fires, "f_masked_all_dir": _sf(f_masked_all_dir), "f_dp_buried_f3m": _sf(f_dp_buried_f3m)},
        "R3_small_n_heuristic": {"defer_after_s1_s2": r3_defer, "advance_parallel_if_s1_stalls": r3_advance, "n_4trk": len(tb_4trk), "4trk_exact_k": r3_4trk_ek, "n_tight_pan_true": len(tb_tight), "tight_pan_ari": r3_tp_ari, "tight_pan_exact_k": r3_tp_ek, "tight_pan_k_eq_1": r3_tp_k1},
        "R4_stage0b": {"fpr_01_seq_clear": r4_clear_fams_seq_01, "fpr_01_loo_clear": r4_clear_fams_loo_01, "fpr_05_seq_clear": r4_clear_fams_seq_05, "auroc_ge_058_or_le_042_heuristic": r4_clear_fams_auroc, "union_fpr01_or_auroc": r4_union_01, "n_union": len(r4_union_01)},
    }

    # Exact raw numbers for all `17/17` locked predictions (`15` scientific + `2` binary custody)
    preds_raw = {
        "scientific_15": {
            "P_G06S0_P1": {"f_masked_all_dir": _sf(f_masked_all_dir), "f_s1_sublow": _sf(f_s1_sublow), "f_s1_midshort": _sf(f_s1_midshort), "diff_sub_minus_mid": _sf(f_s1_sublow - f_s1_midshort), "n_f3m": n_f3m, "n_unm_sub": len(s0_unm_sub), "n_unm_mid": len(s0_unm_mid)},
            "P_G06S0_P2": {"m50_shift_minus_m50_42": _sf(m50_sh_42 - m50_42), "s_lag_50_250": _sf(s_lag_50_250), "r_short_le100": dur_strata["le_100"]["rec50"], "r_long_gt250": dur_strata["gt_250_union"]["rec50"], "r_long_minus_short": _sf(dur_strata["gt_250_union"]["rec50"] - dur_strata["le_100"]["rec50"]), "n_short": dur_strata["le_100"]["n"], "n_long": dur_strata["gt_250_union"]["n"]},
            "P_G06S0_P3": {"s4a_4trk_k_ge4_rate": s4_agg["n_trk_4"]["4a_gt"]["k_ge_4_rate"], "s4a_4trk_exact_k": s4_agg["n_trk_4"]["4a_gt"]["exact_k_rate"], "s4a_all42_exact_k": s4_agg["all_42"]["4a_gt"]["exact_k_rate"], "s4a_all42_mean_kbic_minus_khat": s4_agg["all_42"]["4a_gt"]["mean_kbic_minus_khat"], "m3_05_k_hat": m3_05_4a["k_hat"] if m3_05_4a else None, "m8_09_k_hat": m8_09_4a["k_hat"] if m8_09_4a else None, "m8_09_upper_iso_zero_rate": m8_09_4a.get("m8_09_upper_iso_zero_rate") if m8_09_4a else None},
            "M_G06S0_P1": {"f_s0_ge_m12_drop_ok": _sf(f_s0_ge_m12_drop_ok), "f_prerank_drop_given_ok": _sf(n_prerank_drop / max(n_step0_pass, 1)), "f_snr_ge_75_given_tbcr_fail": _sf(f_snr_ge_75_given_tbcr_fail), "n_s0_ge_m12": len(s0_ge_m12), "n_step0_pass": n_step0_pass, "n_tbcr_fail": len(tbcr_fail)},
            "M_G06S0_P2": {"m250_minus_m50_42": _sf(m250_42 - m50_42), "lag_share_42": _sf(lag_share_42), "fr100_minus_m50_42": _sf(fr100_42 - m50_42), "m50_snd_clock_minus_m50_42": _sf(m50_clk_42 - m50_42), "m50_snd_clock_minus_m50_g25": _sf(_mean_s3(g25_tb, "m50_snd_clock") - _mean_s3(g25_tb, "m50_snd")), "shuffle_f1_contrib": oct_macro["shuffle_f1_contrib"], "oct_f1_minus_snd_f1": _sf(oct_macro["oct_f1"] - oct_macro["snd_f1"])},
            "M_G06S0_P3": {"s4c_mean_khat": s4_agg["all_42"]["4c_b3"]["mean_k_hat"], "s4c_mean_kbic": s4_agg["all_42"]["4c_b3"]["mean_k_bic"], "s4c_n_post_bic_reduced": s4_agg["all_42"]["4c_b3"]["n_post_bic_reduced"], "ari_4a_minus_4c": _sf(s4_agg["all_42"]["4a_gt"]["ari_mean"] - s4_agg["all_42"]["4c_b3"]["ari_mean"]), "s4c_4trk_exact_k": s4_agg["n_trk_4"]["4c_b3"]["exact_k_rate"], "s4b_collapses": s4_agg["all_42"]["4b_gt_fk"]["n_oracle_k_collapse"], "s4d_collapses": s4_agg["all_42"]["4d_b3_fk"]["n_oracle_k_collapse"], "ari_4d_minus_4c": _sf(s4_agg["all_42"]["4d_b3_fk"]["ari_mean"] - s4_agg["all_42"]["4c_b3"]["ari_mean"])},
            "Mu_G06S0_P1": {"m50_shift_minus_m50_42": _sf(m50_sh_42 - m50_42), "r_le100": dur_strata["le_100"]["rec50"], "r_gt600": dur_strata["gt_600"]["rec50"], "diff_gt600_minus_le100": _sf(dur_strata["gt_600"]["rec50"] - dur_strata["le_100"]["rec50"]), "n_le100": dur_strata["le_100"]["n"], "n_gt600": dur_strata["gt_600"]["n"]},
            "Mu_G06S0_P2": {"excess_share_unif": oct_macro["excess_share_unif"], "excess_share_dist": oct_macro["excess_share_dist"], "count_pm12": conf_tot["pm12"], "count_pm24": conf_tot["pm24"], "ratio_pm12_pm24": _sf(conf_tot["pm12"] / max(conf_tot["pm24"], 1)) if conf_tot["pm24"] > 0 else None},
            "Mu_G06S0_P3": {"m8_09_k_hat": m8_09_4a["k_hat"] if m8_09_4a else None, "m3_05_k_hat": m3_05_4a["k_hat"] if m3_05_4a else None, "exact_k_4a_n": s4_agg["all_42"]["4a_gt"]["exact_k_n"], "exact_k_4c_n": s4_agg["all_42"]["4c_b3"]["exact_k_n"], "exact_k_diff": s4_agg["all_42"]["4a_gt"]["exact_k_n"] - s4_agg["all_42"]["4c_b3"]["exact_k_n"], "kge3_n": s4_agg["n_trk_ge3"]["4a_gt"]["n"], "kge3_4a_exact_k": s4_agg["n_trk_ge3"]["4a_gt"]["exact_k_rate"]},
            "A_G06S0_P1": {"s0_ge_m12_share": _sf(len(s0_ge_m12) / max(len(in_rng_notes), 1)), "f_s0_ge_m12_drop_ok": _sf(f_s0_ge_m12_drop_ok), "n_in_rng": len(in_rng_notes), "n_s0_ge_m12": len(s0_ge_m12)},
            "A_G06S0_P2": {"fail_fast_le250": _sf(fail_fast), "fail_slow_gt500": _sf(fail_slow), "diff_fast_minus_slow": _sf(fail_fast - fail_slow), "n_fast": len(sub_m12_fast), "n_slow": len(sub_m12_slow)},
            "A_G06S0_P3": {"kge3_n": s4_agg["n_trk_ge3"]["4a_gt"]["n"], "kge3_4a_under_split_rate": s4_agg["n_trk_ge3"]["4a_gt"]["under_split_rate"], "deg_ari_4b_minus_4a": _sf((s4_agg["all_42"]["4b_gt_fk"]["deg_ari_excl_mean"] or 0.0) - (s4_agg["all_42"]["4a_gt"]["deg_ari_excl_mean"] or 0.0))},
            "D_G06S0_P1": {"f_step0_drop_ok": _sf(n_step0_drop_ok / max(len(in_rng_notes), 1)), "f_step0_drop_ok_and_tb6": _sf(n_step0_drop_h1p / max(len(in_rng_notes), 1)), "f_prerank_drop": _sf(n_prerank_drop / max(len(in_rng_notes), 1)), "ratio_step0_to_prerank": _sf(n_step0_drop_ok / max(n_prerank_drop, 1)), "s0_snr_ge0_share": _sf(r1_s0_unm_share), "step0_pass_share": _sf(n_step0_pass / max(len(in_rng_notes), 1)), "diff_s0_minus_step0": _sf(r1_s0_unm_share - n_step0_pass / max(len(in_rng_notes), 1)), "dp_lt_m20_share_all": _sf(sum(1 for n in in_rng_notes if n["dp_h1_db"] is not None and n["dp_h1_db"] < -20.0) / max(len(in_rng_notes), 1)), "snr_lt_m20_share_all": _sf(sum(1 for n in in_rng_notes if n["snr_sp_db"] is not None and n["snr_sp_db"] < -20.0) / max(len(in_rng_notes), 1)), "snr_lt_m20_share_f3m": _sf(f_snr_lt_m20_f3m)},
            "D_G06S0_P2": {"lag_share_42": _sf(lag_share_42), "r_le100": dur_strata["le_100"]["rec50"], "r_250_600": dur_strata["250_600"]["rec50"], "diff_250_600_minus_le100": _sf(dur_strata["250_600"]["rec50"] - dur_strata["le_100"]["rec50"]), "g05_m50_shift": _sf(_mean_s3(g5_tb, "m50_shift")), "g05_m50_snd": _sf(_mean_s3(g5_tb, "m50_snd")), "g05_m250_snd": _sf(_mean_s3(g5_tb, "m250_snd")), "g05_shift_minus_m50": _sf(_mean_s3(g5_tb, "m50_shift") - _mean_s3(g5_tb, "m50_snd")), "g05_m250_minus_shift": _sf(_mean_s3(g5_tb, "m250_snd") - _mean_s3(g5_tb, "m50_shift"))},
            "D_G06S0_P3": {"ari_4a_minus_4c": _sf(s4_agg["all_42"]["4a_gt"]["ari_mean"] - s4_agg["all_42"]["4c_b3"]["ari_mean"]), "deg_ari_4a_minus_4c": _sf((s4_agg["all_42"]["4a_gt"]["deg_ari_excl_mean"] or 0.0) - (s4_agg["all_42"]["4c_b3"]["deg_ari_excl_mean"] or 0.0)), "s4a_all42_exact_k": s4_agg["all_42"]["4a_gt"]["exact_k_rate"], "g05_4a_mean_khat": s4_agg["g05_12"]["4a_gt"]["mean_k_hat"], "ari_4b_minus_4a": _sf(s4_agg["all_42"]["4b_gt_fk"]["ari_mean"] - s4_agg["all_42"]["4a_gt"]["ari_mean"]), "s0b_n_clear_r4_union": len(r4_union_01), "s0b_n_clear_r4_seq01": len(r4_clear_fams_seq_01), "s0b_max_seq_marginal_01": _sf(max((v if v is not None else 0.0) for v in s0b_agg["matched_fp"]["fpr_01"]["sequential_marginal_rec"].values()))},
        },
        "custody_2": {
            "C_G06S0_P1": {"main_blocked": int(_AUDIT_STATE["blocked"]), "worker_blocked": int(worker_blocked), "pre_eq_post_sha": None, "note": "Independent custodian verification required for private subdir mtime_ns & 5/5 blind_eval_g05_v5 JSONs."},
            "C_G06S0_P2": {"n_tb_mixes": len(tb_mixes), "n_ta_excerpts": len(ta_mixes), "n_notes": len(all_notes), "c_free_post_gb": None, "self_leak_hits": None, "n_pycache": None},
        },
    }

    # Write outputs (excluding summary until POST SHA)
    p_notes = out_dir / "g06_s0_notes.jsonl"
    p_mixes = out_dir / "g06_s0_mixes.json"
    p_b3 = out_dir / "g06_s0_b3_events.json"
    p_preds = out_dir / "g06_s0_predictions_raw.json"
    p_sum = out_dir / "g06_s0_summary.json"

    _assert_no_nonfinite(all_notes); _assert_no_nonfinite(tb_mixes); _assert_no_nonfinite(ta_mixes)
    sha_notes = write_jsonl_lf(p_notes, all_notes)
    sha_mixes = write_json_lf(p_mixes, {"tb_42": tb_mixes, "ta_65": ta_mixes})
    b3_san = {r["mix_rec"]["mix_id"]: r["ev_b3"] for r in results.values() if r["mix_rec"]["suite"] != "NOISE_CTRL"}
    sha_b3 = write_json_lf(p_b3, b3_san, indent=None)

    # POST SHA check
    sha_post = {k: sha256_file(p) for k, p in tracked.items()}
    sha_mismatches = [k for k in sha_pre if sha_pre[k] != sha_post[k]]
    assert not sha_mismatches, f"POST SHA mismatch: {sha_mismatches}"
    c_free_post = round(shutil.disk_usage(out_dir.anchor or "C:\\").free / 1e9, 3)
    assert c_free_post >= 10.0

    # Quick self-leak & hygiene scan on emitted files (`@custodian` still runs full 3,381-token scan!)
    # (check `p_preds` after writing too)
    leak_hits: List[str] = []
    at_hits = 0
    for ep in (p_notes, p_mixes, p_b3):
        raw_b = ep.read_bytes()
        assert b"\r" not in raw_b and raw_b.endswith(b"\n"), f"CRLF in {ep.name}"
        at_hits += raw_b.count(64)
        low_t = raw_b.decode("utf-8").lower()
        for tok in _VENDOR_SCAN_TOKENS:
            if tok in low_t:
                leak_hits.append(f"{ep.name}:{tok}")
    n_pyc = sum(1 for _ in study_dir.rglob("__pycache__"))

    preds_raw["custody_2"]["C_G06S0_P1"]["pre_eq_post_sha"] = True
    preds_raw["custody_2"]["C_G06S0_P1"]["n_tracked_shas"] = len(sha_pre)
    preds_raw["custody_2"]["C_G06S0_P2"]["c_free_post_gb"] = c_free_post
    preds_raw["custody_2"]["C_G06S0_P2"]["self_leak_hits"] = len(leak_hits)
    preds_raw["custody_2"]["C_G06S0_P2"]["at_hits"] = at_hits
    preds_raw["custody_2"]["C_G06S0_P2"]["n_pycache"] = n_pyc
    _assert_no_nonfinite(preds_raw)
    sha_preds = write_json_lf(p_preds, preds_raw)
    pb_raw = p_preds.read_bytes()
    assert b"\r" not in pb_raw and pb_raw.endswith(b"\n")
    at_hits += pb_raw.count(64)
    low_pb = pb_raw.decode("utf-8").lower()
    for tok in _VENDOR_SCAN_TOKENS:
        if tok in low_pb:
            leak_hits.append(f"{p_preds.name}:{tok}")

    summary = {
        "schema": SCHEMA_VERSION,
        "utc_finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "n_workers": n_workers,
        "eta_pa_csw": ETA_PA_CSW,
        "c_free_pre_gb": c_free_pre,
        "c_free_post_gb": c_free_post,
        "audit": {"main_blocked": int(_AUDIT_STATE["blocked"]), "worker_blocked": int(worker_blocked), "blocked_events": list(_AUDIT_STATE["blocked_events"])},
        "pre_eq_post_sha": True,
        "n_tracked_shas": len(sha_pre),
        "tracked_shas": sha_pre,
        "self_leak_hits": leak_hits,
        "at_hits": at_hits,
        "n_pycache": n_pyc,
        "b3_parity": {"g05_checked": parity_g5_checked, "g05_diffs": parity_g5_diffs, "g04_checked": parity_g4_checked, "g04_diffs": parity_g4_diffs},
        "dataset": {
            "n_tb_mixes": 42, "n_ta_excerpts": 65, "n_noise_controls": 12,
            "n_primary_gt_notes": len(all_notes), "n_in_range_21_108": len(in_rng_notes),
            "n_sub_a0_primary": sum(m["n_sub_a0_primary"] for m in tb_mixes),
            "n_super_c8_primary": sum(m["n_super_c8_primary"] for m in tb_mixes),
            "n_sub_a0_shadow": sum(m["n_sub_a0_shadow"] for m in tb_mixes),
            "n_super_c8_shadow": sum(m["n_super_c8_shadow"] for m in tb_mixes),
            "median_tb_rms": _sf(med_rms, 4),
            "sounding_class_counts": dict(sorted(collections.Counter(n["sounding_class"] for n in all_notes).items())),
        },
        "stage0_stage1": {
            "rung_lost_counts": rung_counts,
            "exact_clause_counts": clause_counts,
            "snr_sp_buckets": snr_buckets,
            "dp_h1_buckets": dp_buckets,
            "n_f3_missed": n_f3m,
            "f_masked_all_dir": _sf(f_masked_all_dir),
            "f_dp_buried_f3m": _sf(f_dp_buried_f3m),
            "ptot_2x_ratio_median": _sf(float(np.median([m["ptot_2x_ratio"] for m in tb_mixes if m["ptot_2x_ratio"] is not None])), 6),
        },
        "stage2": {
            "pooled_2x2": s2_pooled,
            "best_s0_snr_sweep": best_s0_sw,
            "best_s1_tbcr_sweep": best_s1_sw,
            "sweep_table": sweep_table,
            "kt_oracle_s0_rec": _sf(kt_s0_r),
            "kt_oracle_s1_rec": _sf(kt_s1_r),
            "confusion_tot": conf_tot,
            "chance_oct_macro42": oct_macro,
        },
        "stage3": {
            "macro42": {
                "m50_snd": _sf(m50_42), "m100_snd": _sf(m100_42), "m150_snd": _sf(m150_42),
                "m200_snd": _sf(m200_42), "m250_snd": _sf(m250_42), "fr100_snd": _sf(fr100_42),
                "m50_shift": _sf(m50_sh_42), "m50_snd_clock": _sf(m50_clk_42),
                "lag_share_42": _sf(lag_share_42),
            },
            "g05_12": {
                "m50_snd": _sf(_mean_s3(g5_tb, "m50_snd")), "m50_shift": _sf(_mean_s3(g5_tb, "m50_shift")),
                "m50_snd_clock": _sf(_mean_s3(g5_tb, "m50_snd_clock")), "m250_snd": _sf(_mean_s3(g5_tb, "m250_snd")),
                "fr100_snd": _sf(_mean_s3(g5_tb, "fr100_snd")),
            },
            "miss_partition_fn50": s3_part_counts,
            "tot_fn50": tot_fn50,
            "duration_strata": dur_strata,
        },
        "stage4": s4_agg,
        "stage4_ta_controls": {"M3_05": m3_05_4a, "M8_09": m8_09_4a},
        "stage0b": s0b_agg,
        "stage0b_r0_scale_diff": r0_0b_max_diff,
        "reversal_rules": reversal_rules,
        "output_shas": {"notes_jsonl": sha_notes, "mixes_json": sha_mixes, "b3_events_json": sha_b3, "predictions_raw_json": sha_preds},
    }
    _assert_no_nonfinite(summary)
    sha_sum = write_json_lf(p_sum, summary)
    print(f"[G06-S0] DONE in {summary['wall_s']}s | summary={sha_sum[:12]} | b3_parity g5={parity_g5_diffs}/{parity_g5_checked} g4={parity_g4_diffs}/{parity_g4_checked} | leaks={len(leak_hits)} | @={at_hits} | pyc={n_pyc}", flush=True)
    if leak_hits or at_hits or parity_g5_diffs or parity_g4_diffs or _AUDIT_STATE["blocked"] or worker_blocked:
        print(f"[G06-S0] WARNING/FAIL: leaks={leak_hits} at={at_hits} parity=({parity_g5_diffs},{parity_g4_diffs}) blocked=({_AUDIT_STATE['blocked']},{worker_blocked})", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
