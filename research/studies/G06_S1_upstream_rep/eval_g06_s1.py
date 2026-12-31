#!/usr/bin/env python3
"""`G06-S1` Upstream Complex-Stereo Front-End & Joint Solver Runner (`R71-Branch-G`, `dev` ONLY).

Implements `studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md v1.1` (`2b63fdec...`) and Entry 086
`D-E086-3(a-g)` (`DIRECTOR_LOG.md:L6799`, `E86-G1..G5`, `#812 [M-R2-N1..N12]`, `#819 [C-N1..C-N2]`):
- Strictly `dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero-bank (`Internal A-I` + parametric
  resynthesis), `0` `blind_v6` queries (`opened == 0` int, `permanently_retired is False`, `retries == 0`),
  `0` retired blind reads (`G01-G05`), `0` `expansion_bank*` / `general_separator_bank` reads.
- Full `21`-event `FS_AUDIT_EVENTS` (`glob.glob/2`, `glob.iglob`, `os.fwalk`, etc.) + explicit
  CPython 3.11 `os.stat` / `os.lstat` wrapping; checks `bad in s or bad in sn` (`[M-R2-N12]`);
  rejects `..` traversal prior to read-only receipt suffix allowlist; `allow_public_receipts=True`
  in `main()` and `False` in every worker; records `main_blocked` and `worker_blocked` (`C-G06S1-P1`).
- `_check_seal_receipt` verifies BOTH `"file_sha256"` and `"file_hashes"` (`is not None`, `E86-G1`).
- `67` hardcoded `64`-hex `EXPECTED_SHAS` (`53` from `eval_g06_dev.py` + `eval_g06_dev.py` +
  `8` Phase 0b public JSONs + `G06_PHASE0B_REPORT.md` + `G06_S1_PROTOCOL.md` + `G01` dev manifest +
  `g06_s1_frontend.py` + `g06_s1_solvers.py`), verified `PRE == POST` alongside self SHA-256 (`E86-G2`).
- Asserts `N_prior == 42, N_g6 == 18, N_all == 60` (`E86-G3`), `77` `G06 TA dev` (`31` controls),
  `72` `G06 dev` reverb sweep, and `18` canonical `G01_SC` sync controls (`227` total dev items).
- Transient `coordination/board.json` CPU lock via `ExitStack` with `except (OSError, bmod.Busy):`
  and `cur == json.loads(board_orig)` verbatim restore guard (`[M-R2-N1..N3]`).
- Atomic opaque `progress.json` (`E84-G9`, shuffled `last_completed_idx`, unlinked in `finally`).
- `S1a` mode (`14` arms): `S1-0` (exact `G06-S0` parity check), `S1-0-cal`, `S1-A`, `S1-B`, `S1-C`,
  `S1-D`, `S1-D19`, `S1-R4-{B,I,C,F,E,FE}`, `S1-R4-G` (asserting `measured_only == S1-A` `0` diff).
- `S1b` mode hook (`--mode s1b --s1b-core <arm> --s1b-mods B,I,C,FE`) for future single capped cycle.
- Emits Holm-adjusted `p_1`, standalone `G06 dev (18)` `95%` bootstrap CI & `total_tp_delta` (`E86-G4`),
  within-mix `2*f0` `F_1mb2` / `F_1mb2_deb` vs `G_recurrence` on exact same pairs (`n_seg >= 4, >= 8`,
  mix- & track-clustered bootstrap CIs, plus polyphony/SNR-matched slice), cross-suite `G01-G06`
  duration & onset-active signed collision strata (incl. `+7`), `tight_pan` vs `wide_pan` note-level
  recalls, `M9_11` `MIDI 16..20`, `0.5x/2.0x` + `L <-> R` invariance, and Principle 8 `4` operating
  points + Brier / `M=10` equal-mass ECE + GT-free cut-out audit.
- Pure import (`AST top_expr == []`), LF `cr=0, tlf=True`, `0` literal at-signs, `allow_pickle=False`,
  `allow_nan=False`, `0` `__pycache__`. `--selftest` touches zero real audio and zero `board.json`.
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

SCHEMA_VERSION = "g06_s1_results_v1.0"
FS_WAV = 8388608.0
BOOT_SEED = 20260611
BOOT_B = 10000
BOOT_CLUSTER_B = 2000
MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88

# Exact `G06-S0` `S1-0` (`F3_SKIRT`) parity anchor (`g06_s0_summary.json` `stage2.pooled_2x2.s1_f3_skirt`)
S0_PARITY_ANCHOR: Dict[str, Any] = {
    "tp": 12265, "fp": 10386, "fn": 18977,
    "macro_f1": 0.4620, "micro_f1": 0.4552, "micro_r": 0.3926, "micro_p": 0.5415,
}
# Deterministic `L <-> R` swap invariance audit keys (non-empty `G06 TA dev`)
SWAP_AUDIT_KEYS: Tuple[str, ...] = (
    "G06_TA::M1_08_ctrl_2trk_mod_bed_only",
    "G06_TA::M6_07_ctrl_bright_single_no_oct",
    "G06_TA::M8_09_ctrl_2trk_simul_oct_double",
    "G06_TA::M9_01_ctrl_clean_4trk_wide",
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
ALL_OVT_CTRL_6: Tuple[str, ...] = OCT_CTRL_3 + BLOOM_CTRL_3
SILENCE_CTRL_2_PREF: Tuple[str, ...] = ("R0_03", "R0_04")
COL_BINS: Tuple[str, ...] = (
    "none", "0", "-12", "-19", "-24", "-7", "+7", "+12", "+19", "+24",
    "upper_shadow", "lower_only",
)
DUR_BINS: Tuple[str, ...] = ("le_100", "100_250", "250_600", "gt_600")

_PRIV_TOK = "custodian_" + "private"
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

# Full `21`-event audit list (`run_g06_s0_funnel.py:L71-76`, `D-E086-3(a)` / `#819 [C-N2]`)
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

# `67` hardcoded `64`-hex SHA-256 anchors (`53` from `eval_g06_dev.py` + `14` Phase 0b / S1 pins, `E86-G2`)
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
}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# ---------------------------------------------------------------------------
# Audit Guard, Seal Check, Hashing & Hygiene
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
    """Verify `G06` public seal receipt (`E82-G1` + `E86-G1`: check BOTH `file_sha256` and `file_hashes`)."""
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
            assert isinstance(fh, (dict, list)), f"{label}: {key} must be dict or list (E86-G1)"
            assert len(fh) > 0, f"{label}: {key} is empty!"
    assert found_any, f"{label}: missing both file_sha256 and file_hashes!"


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


def write_json_lf(p: Path, obj: Any) -> str:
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


def _write_progress_atomic(
    prog_p: Path, phase: str, done_count: int, n_items: int,
    active_workers: int, t_start: float, last_completed_idx: Optional[int],
) -> None:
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


def _sf(x: Any, nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


def _all_tracked_paths(br: Path, ev6: Any, self_p: Path) -> Tuple[Dict[str, Path], Dict[str, str]]:
    ev6_p = br / "benchmarks/G06/eval_g06_dev.py"
    tp = dict(ev6._tracked_paths(br, ev6_p))
    exp = dict(ev6.EXPECTED_SHAS)
    tp.update({
        "eval_g06_s1": self_p,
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
    })
    exp.update(EXTRA_EXPECTED_SHAS)
    assert len(exp) == 67, f"Expected 67 hardcoded EXPECTED_SHAS, got {len(exp)}"
    for k, h in exp.items():
        assert len(h) == 64 and re.fullmatch(r"[0-9a-f]{64}", h), f"Bad hex64 for {k}: {h}"
    return tp, exp


# ---------------------------------------------------------------------------
# Statistics Helpers (Unrounded Paired-t, Holm-Bonferroni, Bootstrap, AUROC)
# ---------------------------------------------------------------------------
def _holm_adjust(pvals: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm-Bonferroni step-down adjusted p-values (exact, monotone)."""
    valid = [(k, float(v)) for k, v in pvals.items() if v is not None and math.isfinite(float(v))]
    valid.sort(key=lambda x: (x[1], x[0]))
    m = len(valid)
    out: Dict[str, Optional[float]] = {k: None for k in pvals}
    running_max = 0.0
    for i, (k, pv) in enumerate(valid):
        adj = min(1.0, pv * float(m - i))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 6)
    return out


def _paired_summary(diffs: np.ndarray, seed: int = BOOT_SEED, n_boot: int = BOOT_B) -> Dict[str, Any]:
    """Paired stats on unrounded per-mix differences (`diffs = cand - ref`)."""
    n = int(len(diffs))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "d_z": None, "p1_t": None, "_p1_t_raw": None, "p2_wilc": None, "wtl": [0, 0, 0], "boot_ci95": [None, None], "loo_min": None, "loo_max": None, "trim10": None}
    mu = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    dz = (mu / sd) if sd > 1e-15 else 0.0
    if n > 1 and sd > 1e-15:
        t_stat = mu / (sd / math.sqrt(float(n)))
        p1_t = float(stats.t.sf(t_stat, df=n - 1))
    elif n > 0 and mu > 0.0:
        p1_t = 0.0
    else:
        p1_t = 1.0
    d_r = np.round(diffs, 12)
    nz = d_r[d_r != 0.0]
    if len(nz) >= 1:
        try:
            mode = "exact" if len(nz) <= 25 else "auto"
            p2_w = float(stats.wilcoxon(nz, alternative="two-sided", method=mode).pvalue)
        except Exception:
            p2_w = None
    else:
        p2_w = 1.0
    w = int(np.sum(d_r > 0.0))
    t_cnt = int(np.sum(d_r == 0.0))
    l = int(np.sum(d_r < 0.0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(diffs[idx], axis=1)
    ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
    if n >= 2:
        tot = float(np.sum(diffs))
        loos = (tot - diffs) / float(n - 1)
        loo_min, loo_max = float(np.min(loos)), float(np.max(loos))
    else:
        loo_min = loo_max = mu
    k_trim = int(math.floor(0.10 * n))
    ds = np.sort(diffs)
    trim10 = float(np.mean(ds[k_trim : n - k_trim])) if n > 2 * k_trim else mu
    return {
        "n": n, "mean": _sf(mu, 4), "mean_6dp": _sf(mu, 6), "sd": _sf(sd, 4), "d_z": _sf(dz, 4),
        "p1_t": _sf(p1_t, 6), "_p1_t_raw": float(p1_t), "p2_wilc": _sf(p2_w, 6), "wtl": [w, t_cnt, l],
        "boot_ci95": [_sf(float(ci_lo), 4), _sf(float(ci_hi), 4)],
        "loo_min": _sf(loo_min, 4), "loo_max": _sf(loo_max, 4), "trim10": _sf(trim10, 4),
    }


def _auroc_mann_whitney(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos = float(np.sum(ranks[: len(pos)]))
    np_ = float(len(pos))
    nn_ = float(len(neg))
    u = r_pos - 0.5 * np_ * (np_ + 1.0)
    return float(u / (np_ * nn_))


def _clustered_auroc_ci(
    scores: np.ndarray, labels: np.ndarray, clusters: Sequence[str],
    seed: int = BOOT_SEED + 7, n_boot: int = BOOT_CLUSTER_B,
) -> Tuple[Optional[float], Optional[float], int]:
    uniq = sorted(set(clusters))
    nc = len(uniq)
    if nc < 2:
        return None, None, nc
    c_map: Dict[str, List[int]] = {c: [] for c in uniq}
    for i, c in enumerate(clusters):
        c_map[c].append(i)
    c_idx = [np.asarray(c_map[c], dtype=np.int64) for c in uniq]
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, nc, size=nc)
        sel = np.concatenate([c_idx[p] for p in pick])
        a = _auroc_mann_whitney(scores[sel], labels[sel])
        if a is not None:
            vals.append(a)
    if len(vals) < 20:
        return None, None, nc
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return _sf(float(lo), 4), _sf(float(hi), 4), nc


def _dur_bin(dur_ms: float) -> str:
    if dur_ms <= 100.0:
        return "le_100"
    if dur_ms <= 250.0:
        return "100_250"
    if dur_ms <= 600.0:
        return "250_600"
    return "gt_600"


def _annotate_notes_col_dur(notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute onset-active (`mon <= gon + 0.015 and moff > gon + 0.010`) signed interval collisions (`+7` incl.)."""
    n_tot = len(notes)
    ons = [float(n["onset_s"]) for n in notes]
    offs = [float(n["offset_s"]) for n in notes]
    ps = [int(n["pitch_snd"]) for n in notes]
    out: List[Dict[str, Any]] = []
    tracked = {0, -12, -19, -24, -7, 7, 12, 19, 24}
    for i in range(n_tot):
        gon, goff, kp = ons[i], offs[i], ps[i]
        dur_ms = max(0.0, (goff - gon) * 1000.0)
        diffs: Set[int] = set()
        poly_on = 0
        for j in range(n_tot):
            if ons[j] <= gon + 0.015 and offs[j] > gon + 0.010:
                poly_on += 1
                if j != i:
                    d = ps[j] - kp
                    if d in tracked:
                        diffs.add(d)
        tags: List[str] = []
        for d in sorted(diffs):
            tags.append(f"+{d}" if d > 0 else str(d))
        has_up = bool(diffs & {-12, -19, -24})
        has_lo = bool(diffs & {12, 19, 24})
        if has_up:
            tags.append("upper_shadow")
        elif has_lo:
            tags.append("lower_only")
        if not diffs:
            tags.append("none")
        rec = dict(notes[i])
        rec["dur_ms"] = dur_ms
        rec["dur_bin"] = _dur_bin(dur_ms)
        rec["col_tags"] = tags
        rec["poly_on"] = poly_on
        rec["has_p12_sim"] = (12 in diffs)
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Catalog & Normalized GT Builder (`60` TB + `77` TA + `72` SW + `18` G01_SC)
# ---------------------------------------------------------------------------
def _build_norm_gt_s1(
    suite: str, eid: str, gt_raw: Sequence[Dict[str, Any]],
    am: Dict[str, Any], cls_map: Dict[Tuple[str, int], str], s0_mod: Any,
) -> Tuple[List[Dict[str, Any]], int, int, Set[int]]:
    """Reuse `run_g06_s0_funnel.build_normalized_gt` for `G01..G05` (exact parity) & extend to `G06`."""
    if suite in ("G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB"):
        notes, n_sub, n_sup = s0_mod.build_normalized_gt(suite, eid, gt_raw, am, cls_map)
        # Guard `av >= 0.0` (`[M-R2-N11]`)
        for n in notes:
            if n.get("attack_lag_ms") is not None and float(n["attack_lag_ms"]) < 0.0:
                n["attack_lag_ms"] = None
    elif suite == "G06_TB":
        notes, n_sub, n_sup = s0_mod.build_normalized_gt("G05_TB", eid, gt_raw, am, cls_map)
        for n in notes:
            if n.get("attack_lag_ms") is not None and float(n["attack_lag_ms"]) < 0.0:
                n["attack_lag_ms"] = None
    else:
        raw_tids = sorted({str(n.get("track_id", "0")) for n in gt_raw})
        tid_anon = {rt: f"t{i}" for i, rt in enumerate(raw_tids)}
        notes = []
        n_sub = n_sup = 0
        for ni, n in enumerate(gt_raw):
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            notes.append({
                "note_idx": ni,
                "pitch_written": kp,
                "pitch_snd": ks,
                "sounding_class": sc,
                "onset_s": float(n["onset_s"]),
                "offset_s": float(n["offset_s"]),
                "track_anon": tid_anon[str(n.get("track_id", "0"))],
                "attack_lag_ms": None,
            })
            if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                n_sub += 1
            elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                n_sub += 1
    # Collect true sub-A0 shadow pitches (per note) for primary `[21, 108]` FP exclusion
    sub_sh_pitches: Set[int] = set()
    for n in notes:
        n.pop("track_raw_str", None)
        kp = int(n.get("pitch_written", n["pitch_snd"]))
        ks = int(n["pitch_snd"])
        sc = str(n["sounding_class"])
        if 12 <= ks < 21:
            sub_sh_pitches.add(ks)
        if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
            sub_sh_pitches.add(kp - 12)
        elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
            sub_sh_pitches.add(kp - 24)
    return _annotate_notes_col_dur(notes), int(n_sub), int(n_sup), sub_sh_pitches


def _build_catalog_s1(
    br: Path, root: Path, ev6: Any, s0_mod: Any, mods: Dict[str, Any], cls_map: Dict[Tuple[str, int], str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Path]]:
    all_items, meta_store, mpaths = ev6._build_catalog_g06(
        br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"],
        include_shield=True, include_sweep=True,
    )
    keep_suites = {"G01_TB", "G02_TB", "G03_TB", "G04_TB", "G05_TB", "G06_TB", "G06_TA", "G06_SW"}
    jobs: List[Dict[str, Any]] = []
    meta_out: Dict[str, Any] = {}
    seen_mids: Set[str] = set()
    n_prior = n_g6 = n_ta = n_sw = 0
    prior_gt_cnt = 0

    for it in all_items:
        suite = str(it["suite"])
        if suite not in keep_suites:
            continue
        raw_key = str(it["key"])
        eid = str(it["eid"])
        m = meta_store[raw_key]
        am = m.get("am", {}) if isinstance(m.get("am"), dict) else {}
        rec = m.get("rec", {}) if isinstance(m.get("rec"), dict) else {}
        mix_id = str(s0_mod.sanitize_mix_id(suite, eid))
        assert mix_id not in seen_mids, f"Sanitized mix_id collision: {mix_id}"
        seen_mids.add(mix_id)
        notes, n_sub, n_sup, _ = _build_norm_gt_s1(suite, eid, m["gt"], am, cls_map, s0_mod)
        is_tb = suite.endswith("_TB")
        if is_tb:
            if suite == "G06_TB":
                n_g6 += 1
            else:
                n_prior += 1
                prior_gt_cnt += len(notes)
        elif suite == "G06_TA":
            n_ta += 1
        elif suite == "G06_SW":
            n_sw += 1

        # Clusters matching G06-S0 exactly (ev4._clusters_from_notes on gt_snd_evs)
        gt_snd_evs = [
            {"pitch_midi": int(n["pitch_snd"]), "onset_s": float(n["onset_s"]), "offset_s": float(n["offset_s"])}
            for n in notes
        ]
        dur_s = float(it["dur_s"])
        gap_s = 0.015 if is_tb else 0.008
        if gt_snd_evs:
            clusters = [float(x) for x in mods["ev_g04"]._clusters_from_notes(gt_snd_evs, gap_s)]
        else:
            clusters = [float(x) for x in np.linspace(0.4, max(0.4, dur_s - 0.5), 6)] if dur_s > 0.6 else []
        rest_wins = [[float(r[0]), float(r[1])] for r in m.get("rest", [])]
        n_tracks = int(am.get("n_tracks", m.get("n_tracks", len({n["track_anon"] for n in notes}))))
        is_tp_raw = am.get("is_tight_pan")
        is_tight_pan: Optional[bool] = None if is_tp_raw is None else bool(is_tp_raw)
        jobs.append({
            "mix_id": mix_id, "suite": suite,
            "sr": int(it["sr"]), "dur_s": dur_s, "scale": float(it["scale"]),
            "audio_abs": str(it["audio_abs"]),
            "is_tb": is_tb, "is_g01_sync": False,
            "clusters": clusters, "rest_windows": rest_wins,
            "notes": notes,
            "est_cost": dur_s * (12.0 if is_tb else 1.5),
            "do_swap_check": bool(mix_id in SWAP_AUDIT_KEYS),
        })
        meta_out[mix_id] = {
            "suite": suite, "eid": eid, "dur_s": dur_s, "sr": int(it["sr"]),
            "n_tracks": n_tracks, "is_tight_pan": is_tight_pan,
            "n_sub_shadow": n_sub, "n_sup_shadow": n_sup,
            "clusters": clusters, "rest_windows": rest_wins,
            "notes": notes,
            "tier": str(rec.get("tier", "")),
            "is_control": bool(rec.get("is_control", False)),
            "wet_db": rec.get("wet_db"),
            "template": rec.get("template"),
        }

    # Add `18` canonical `G01_SC` sync controls (`eval_g04_s2.py:L1083-1084`)
    g1_dir = br / "benchmarks/G01/dev"
    g1_mp = g1_dir / "manifest.json"
    mpaths["g01_dev_manifest"] = g1_mp
    m1 = json.loads(g1_mp.read_text(encoding="utf-8"))
    assert m1.get("split") == "dev"
    n_g1_sc = 0
    for rec in m1["records"]:
        if (
            int(rec["num_frames"]) == 84000
            and str(rec["tier"]) in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
            and len({round(float(n["onset_s"]), 3) for n in rec["notes"]}) == 1
            and bool(rec["is_control"])
        ):
            eid = str(rec["excerpt_id"])
            mix_id = f"G01_SC::{eid}"
            assert mix_id not in seen_mids, f"Sanitized mix_id collision: {mix_id}"
            seen_mids.add(mix_id)
            notes, _, _, _ = _build_norm_gt_s1("G01_SC", eid, rec["notes"], {}, cls_map, s0_mod)
            jobs.append({
                "mix_id": mix_id, "suite": "G01_SC",
                "sr": int(rec["sample_rate"]), "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((g1_dir / rec["audio_path"]).resolve()),
                "is_tb": False, "is_g01_sync": True,
                "clusters": [0.0], "rest_windows": [],
                "notes": notes,
                "est_cost": 1.0,
                "do_swap_check": False,
            })
            meta_out[mix_id] = {
                "suite": "G01_SC", "eid": eid, "dur_s": float(rec["duration_s"]),
                "sr": int(rec["sample_rate"]), "n_tracks": 1, "is_tight_pan": False,
                "clusters": [0.0], "rest_windows": [], "notes": notes,
                "tier": str(rec["tier"]), "is_control": True,
            }
            n_g1_sc += 1

    # Hard `E86-G3` & `C-G06S1-P2` assertions
    assert n_prior == 42, f"Expected 42 prior TB mixes, got {n_prior}"
    assert n_g6 == 18, f"Expected 18 G06 TB dev mixes (E86-G3), got {n_g6}"
    assert n_prior + n_g6 == 60, f"Expected 60 total TB dev mixes, got {n_prior + n_g6}"
    assert prior_gt_cnt == 6719, f"Expected 6,719 prior primary GT notes, got {prior_gt_cnt}"
    assert n_ta == 77, f"Expected 77 G06 TA dev excerpts, got {n_ta}"
    assert n_sw == 72, f"Expected 72 G06 sweep excerpts, got {n_sw}"
    assert n_g1_sc == 18, f"Expected 18 G01_SC sync controls, got {n_g1_sc}"
    assert len(jobs) == 227, f"Expected 227 scheduled dev items, got {len(jobs)}"

    # Shuffled opaque indices (`E84-G9`)
    rng = random.Random(20260623)
    idxs = list(range(len(jobs)))
    rng.shuffle(idxs)
    for j, oi in zip(jobs, idxs):
        j["opaque_idx"] = oi
    return jobs, meta_out, mpaths


# ---------------------------------------------------------------------------
# Worker Process (`allow_public_receipts=False`, strict `21`-event audit guard)
# ---------------------------------------------------------------------------
def _load_audio(ap: Path, sr: int, scale: float) -> np.ndarray:
    if ap.suffix.lower() == ".npy":
        w_raw = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
        wav = (np.stack([w_raw, w_raw], axis=1) if w_raw.ndim == 1 else w_raw[:, :2]) * scale
    else:
        with ap.open("rb") as fh:
            w_raw, sr_in = sf.read(fh, dtype="float64", always_2d=True)
        assert int(sr_in) == sr, f"SR mismatch on {ap.name}: {sr_in} != {sr}"
        wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale
    return wav


def _eval_wav_all_arms(
    wav: np.ndarray, sr: int, dur_s: float, clusters: Sequence[float],
    rest_windows: Sequence[Sequence[float]], is_g01_sync: bool, is_tb: bool,
    run_s1_0: bool, banks: Dict[str, Any], cal_g4: Dict[str, Any],
    cfgs: Tuple[Any, Any], par: Dict[str, Any], ev4: Any, fe: Any, sv: Any,
    wcache: Any, want_g_rec: bool, mode: str, s1b_core: str, s1b_mods: Sequence[str],
) -> Dict[str, Any]:
    n_cl = len(clusters)
    arm_names = list(sv.ALL_S1A_ARMS)
    if mode == "s1b":
        arm_names.append("S1b-graft")
    sc_mats: Dict[str, np.ndarray] = {a: np.full((n_cl, N_KEYS_97), -1.0, dtype=np.float64) for a in arm_names}
    p_ref = fe.signal_power_ref(wav)
    b10 = banks["b10"]
    b4 = banks["b4"]
    bcal = banks["bcal"]
    b1_bank = banks["b1"]
    geom = banks["geom"]
    geom4 = banks["geom4"]
    erb = banks["erb"]
    g04_s3 = par["g04_s3"]
    s2_skirt_cfg, f3_cfg_8 = cfgs

    # Build S1-0 oracle frames (exact `G06-S0` parity for TB/TA, `eval_g04_s2` sync centers for G01_SC)
    if run_s1_0 and n_cl > 0:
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
    else:
        frs_s1 = []

    rec_cache = fe.build_clip_recurrence_97(wav, sr) if (want_g_rec and p_ref > 0.0) else None
    g_inf_by_cl: List[List[Dict[str, Any]]] = [[] for _ in range(n_cl)]
    unison_by_cl: List[Dict[str, Any]] = []
    abstained_cnt = {"F": 0, "E": 0, "FE": 0}
    abstained_by_cl: Dict[str, List[List[int]]] = {t: [[] for _ in range(n_cl)] for t in ("F", "E", "FE")}
    snr_h1_by_cl = np.full((n_cl, N_KEYS_97), -100.0, dtype=np.float64)
    r_oe_stats = {"n_obs": 0, "n_unobs": 0, "min_valid_m": 4}
    g_meas_max_diff = 0.0

    for ci, tc in enumerate(clusters):
        t_nxt = float(clusters[ci + 1]) if (ci + 1 < n_cl) else dur_s
        if is_g01_sync:
            c_pts = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
        else:
            c_pts = fe.cluster_probe_centers(float(tc), t_nxt, dur_s, sr, n_frames=5)
        is_short = (not is_g01_sync) and ((t_nxt - float(tc)) < 0.090)

        if run_s1_0:
            sc_mats["S1-0"][ci] = sv.solve_s1_0(frs_s1[ci], cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
        fs_cal = bcal.extract_cluster(wav, c_pts, p_ref)
        sc_mats["S1-0-cal"][ci] = sv.solve_s1_0(fs_cal, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)

        ex10 = b10.extract_cluster_scm(wav, c_pts, p_ref)
        ex4 = b4.extract_cluster_scm(wav, c_pts, p_ref) if is_short else None
        snr_h1_by_cl[ci] = ex10["snr_sp_db"][:, 0]

        ra = sv.solve_s1_a(ex10, ex4, geom, fe, is_short=is_short, geom4=geom4)
        rb = sv.solve_s1_b(wav, sr, float(tc), t_nxt, dur_s, ex10)
        rc = sv.solve_s1_c(ex10, geom, fe)
        rd = sv.solve_s1_d(ex10, fe, enable_p19=False)
        rd19 = sv.solve_s1_d(ex10, fe, enable_p19=True)
        ex_base_a = ex4 if (is_short and ex4 is not None) else ex10
        rr4 = sv.solve_r4_suite(ra, wav, sr, float(tc), t_nxt, dur_s, c_pts, ex10, erb, rec_cache, wcache, fe, ex_base=ex_base_a)

        sc_mats["S1-A"][ci] = ra["scores"]
        sc_mats["S1-B"][ci] = rb["scores"]
        sc_mats["S1-C"][ci] = rc["scores"]
        sc_mats["S1-D"][ci] = rd["scores"]
        sc_mats["S1-D19"][ci] = rd19["scores"]
        for rname in ("S1-R4-B", "S1-R4-I", "S1-R4-C", "S1-R4-F", "S1-R4-E", "S1-R4-FE"):
            sc_mats[rname][ci] = rr4[rname]
        sc_mats["S1-R4-G"][ci] = rr4["S1-R4-G_meas"]
        g_meas_max_diff = max(g_meas_max_diff, float(np.max(np.abs(rr4["S1-R4-G_meas"] - ra["scores"]))))
        g_inf_by_cl[ci] = rr4["S1-R4-G_inferred"]
        for tag in ("F", "E", "FE"):
            ks_abs = sorted({int(d["pitch_midi"]) for d in rr4["abstained"][tag]})
            abstained_cnt[tag] += len(ks_abs)
            abstained_by_cl[tag][ci] = ks_abs
        if rc.get("unison_diag"):
            unison_by_cl.append({"ci": ci, "diag": rc["unison_diag"]})

        # Track dynamic r_oe Nyquist compliance on selected S1-A notes
        for k_sel in ra["selected"]:
            ki = k_sel - MIDI_LO_97
            _, vm, unobs = fe.compute_r_oe_from_powers(ex10["P_tot"][ki], ex10["valid"][ki], float(ex10["f0_97"][ki]), float(ex10["f_nyq"]), p_ref)
            if unobs:
                r_oe_stats["n_unobs"] += 1
            else:
                r_oe_stats["n_obs"] += 1
                r_oe_stats["min_valid_m"] = min(r_oe_stats["min_valid_m"], int(vm))

        if mode == "s1b":
            core_map = {"S1-A": ra, "S1-B": rb, "S1-C": rc, "S1-D": rd, "S1-D19": rd19}
            if s1b_core == "S1-A":
                rr4_s1b = rr4
            else:
                c_base = sv.build_r4_base_for_core(core_map[s1b_core], ex10, geom, fe)
                rr4_s1b = sv.solve_r4_suite(c_base, wav, sr, float(tc), t_nxt, dur_s, c_pts, ex10, erb, None, wcache, fe)
            sc_mats["S1b-graft"][ci] = sv.solve_s1b_graft(core_map[s1b_core], rr4_s1b, s1b_mods)

    # Rest-window frames (`R0_03/04`, `G06_TA`, `G06_SW`, `97`-key sub-A0 tracked!)
    # Strictly blind: identical solver calls (no `is_rest_like` flag!) + universal `SILENT_RT_THR = 1e-6` gate
    r_probes = fe.rest_probe_centers(rest_windows, dur_s, sr) if rest_windows else []
    n_rest = len(r_probes)
    rest_fp_by_arm: Dict[str, int] = {a: 0 for a in arm_names}
    sub_rest_fp_by_arm: Dict[str, int] = {a: 0 for a in arm_names}
    g_rest_inf_rows: List[Dict[str, Any]] = []
    silent_thr = 1e-6
    n_b_s3 = int(len(par["b1"].S3_CENTERS))
    s_ref_v6 = (
        max(float(np.percentile([float(np.mean(fr["v6"][:, :n_b_s3])) for fr in frs_s1], 90.0)), 1e-300)
        if frs_s1 else 1e-300
    )
    for t0r, t1r, c_pts in r_probes:
        w0 = max(0, int(t0r * sr))
        w1 = min(len(wav), int(t1r * sr))
        wb = (w0, w1)
        if run_s1_0:
            ex_r1 = b1_bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
            v6_r = np.mean(ex_r1["V_mr"], axis=0)
            if p_ref > 0.0 and float(np.mean(v6_r[:, :n_b_s3])) > silent_thr * s_ref_v6:
                fr_r = {
                    "v6": v6_r, "p_raw_db": np.median(ex_r1["P_raw_db"], axis=0),
                    "tbcr_db": np.median(ex_r1["TBCR_db"], axis=0), "f_peak_h1": ex_r1["f_peak_h1"],
                    "h1_is_peak": ex_r1["h1_is_peak"], "mod_band_db": ex_r1["mod_band_db"],
                    "n_frames": max(1, int(len(c_pts))), "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
                }
                sr0 = sv.solve_s1_0(fr_r, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
                if np.any(sr0 > 0.0):
                    rest_fp_by_arm["S1-0"] += 1
        if w1 <= w0:
            continue
        # Match S1-0 `win_bounds=(w0, w1)` strictly for all 13 other arms while retaining full-clip `p_ref` & `rec_cache`
        wav_r = wav[w0:w1]
        dur_r = float(w1 - w0) / float(sr)
        c_pts_r = np.clip(c_pts - w0, 0, w1 - w0 - 1)
        tc_r = float(c_pts_r[0]) / float(sr)
        tc_glob = float(c_pts[0]) / float(sr)
        ex10_r = b10.extract_cluster_scm(wav_r, c_pts_r, p_ref)
        fmax_r = float(np.max(ex10_r["P_tot"][ex10_r["valid"]])) if (p_ref > 0.0 and np.any(ex10_r["valid"])) else 0.0
        if p_ref <= 0.0 or fmax_r <= silent_thr * p_ref:
            continue
        fs_rc = bcal.extract_cluster(wav_r, c_pts_r, p_ref)
        src = sv.solve_s1_0(fs_rc, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
        if np.any(src > 0.0):
            rest_fp_by_arm["S1-0-cal"] += 1

        ra_r = sv.solve_s1_a(ex10_r, None, geom, fe)
        rb_r = sv.solve_s1_b(wav_r, sr, tc_r, dur_r, dur_r, ex10_r)
        rc_r = sv.solve_s1_c(ex10_r, geom, fe)
        rd_r = sv.solve_s1_d(ex10_r, fe, enable_p19=False)
        rd19_r = sv.solve_s1_d(ex10_r, fe, enable_p19=True)
        rr4_r = sv.solve_r4_suite(ra_r, wav_r, sr, tc_r, dur_r, dur_r, c_pts_r, ex10_r, erb, rec_cache, wcache, fe, rec_tc=tc_glob)
        r_map = {
            "S1-A": ra_r["scores"], "S1-B": rb_r["scores"], "S1-C": rc_r["scores"],
            "S1-D": rd_r["scores"], "S1-D19": rd19_r["scores"],
            "S1-R4-B": rr4_r["S1-R4-B"], "S1-R4-I": rr4_r["S1-R4-I"], "S1-R4-C": rr4_r["S1-R4-C"],
            "S1-R4-F": rr4_r["S1-R4-F"], "S1-R4-E": rr4_r["S1-R4-E"], "S1-R4-FE": rr4_r["S1-R4-FE"],
            "S1-R4-G": rr4_r["S1-R4-G_meas"],
        }
        if mode == "s1b":
            core_map = {"S1-A": ra_r, "S1-B": rb_r, "S1-C": rc_r, "S1-D": rd_r, "S1-D19": rd19_r}
            if s1b_core == "S1-A":
                rr4_r_s1b = rr4_r
            else:
                cb_r = sv.build_r4_base_for_core(core_map[s1b_core], ex10_r, geom, fe)
                rr4_r_s1b = sv.solve_r4_suite(cb_r, wav_r, sr, tc_r, dur_r, dur_r, c_pts_r, ex10_r, erb, None, wcache, fe)
            r_map["S1b-graft"] = sv.solve_s1b_graft(core_map[s1b_core], rr4_r_s1b, s1b_mods)
        for a, scv in r_map.items():
            if np.any(scv > 0.0):
                rest_fp_by_arm[a] += 1
            if np.any(scv[:9] > 0.0):
                sub_rest_fp_by_arm[a] += 1
        for cand in rr4_r["S1-R4-G_inferred"]:
            g_rest_inf_rows.append({**cand, "is_tp": False})

    return {
        "scores": sc_mats,
        "g_inf_by_cl": g_inf_by_cl,
        "g_meas_max_diff": g_meas_max_diff,
        "unison_by_cl": unison_by_cl,
        "abstained_cnt": abstained_cnt,
        "abstained_by_cl": abstained_by_cl,
        "snr_h1_by_cl": snr_h1_by_cl,
        "rec_cache": rec_cache,
        "r_oe_stats": r_oe_stats,
        "rest_tot": n_rest,
        "rest_fp": rest_fp_by_arm,
        "sub_rest_fp": sub_rest_fp_by_arm,
        "g_rest_inf_rows": g_rest_inf_rows,
        "g_rest_inf_cnt": len(g_rest_inf_rows),
    }


def _worker_fn(
    wid: int, br_str: str, cal_pack: Dict[str, Any], mode: str,
    s1b_core: str, s1b_mods: Tuple[str, ...], work_q: Any, out_q: Any,
) -> None:
    t_init = time.perf_counter()
    try:
        assert __debug__, "Worker must NOT run with -O!"
        install_audit_guard(f"G06_S1_W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        fe = load_mod("g06_s1_frontend_w", br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_w", br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        ev6 = load_mod("eval_g06_dev_w", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev4 = load_mod("eval_g04_dev_w", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
        obs_g5s3 = load_mod("g05_s3_w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_full = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        par = {k: par_full[k] for k in par_full if k not in ("g04_s3", "g05_s1", "g05_s2")}
        par["g04_s3"] = par_full["g04_s3"]
        b1_m = par["b1"]
        g03_s2 = par["g03_s2"]
        g03_s1 = par["g03_s1"]
        _, _, s2_skirt_cfg, _ = ev6.build_and_assert_b3_cfgs(par["g04_s3"], {k: par[k] for k in par if k != "g04_s3"})
        f3_cfg_8 = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        cfgs = (s2_skirt_cfg, f3_cfg_8)

        banks_by_sr: Dict[int, Dict[str, Any]] = {}
        for sr in (44100, 48000):
            b1_b = par["s3a"].MultiResParsevalBankS3(sr=sr)
            b10 = fe.PACSWBank(sr=sr, n_cyc=10.0)
            b4 = fe.PACSWBank(sr=sr, n_cyc=4.0)
            bcal = fe.PACSWF3CalBank(sr=sr, centers_hz=b1_m.S3_CENTERS, key_h_band=b1_b.key_h_band, n_cyc=10.0)
            geom = sv.CombGeometry(sr=sr, bank10=b10)
            geom4 = sv.CombGeometry(sr=sr, bank10=b4)
            erb = fe.ErbSmrBank(sr=sr)
            banks_by_sr[sr] = {"b1": b1_b, "b10": b10, "b4": b4, "bcal": bcal, "geom": geom, "geom4": geom4, "erb": erb}
        wcache = fe.WinCache()
        init_s = round(time.perf_counter() - t_init, 2)
        out_q.put(("INIT", wid, init_s))
        t_work = time.perf_counter()

        while True:
            job = work_q.get()
            if job is None:
                break
            mix_id = str(job["mix_id"])
            suite = str(job["suite"])
            sr = int(job["sr"])
            dur_s = float(job["dur_s"])
            is_tb = bool(job["is_tb"])
            is_g01_sync = bool(job["is_g01_sync"])
            clusters = list(job["clusters"])
            rest_windows = list(job["rest_windows"])
            notes = list(job["notes"])
            wav = _load_audio(Path(job["audio_abs"]), sr, float(job["scale"]))
            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
            banks = banks_by_sr[sr]
            ev_res = _eval_wav_all_arms(
                wav, sr, dur_s, clusters, rest_windows, is_g01_sync, is_tb,
                True, banks, cal_g4, cfgs, par, ev4, fe, sv, wcache,
                want_g_rec=True, mode=mode, s1b_core=s1b_core, s1b_mods=s1b_mods,
            )

            # Optional `L <-> R` swap invariance check on 4 deterministic keys (incl. S1-R4-G_inferred & rest frames)
            swap_diffs: Dict[str, float] = {}
            if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                ev_sw = _eval_wav_all_arms(
                    wav[:, ::-1].copy(), sr, dur_s, clusters, rest_windows, False, False,
                    False, banks, cal_g4, cfgs, par, ev4, fe, sv, wcache,
                    want_g_rec=True, mode=mode, s1b_core=s1b_core, s1b_mods=s1b_mods,
                )
                for a in ev_sw["scores"]:
                    if a == "S1-0":
                        continue
                    d_cl = float(np.max(np.abs(ev_res["scores"][a] - ev_sw["scores"][a]))) if len(clusters) > 0 else 0.0
                    d_rf = 1.0 if int(ev_res["rest_fp"][a]) != int(ev_sw["rest_fp"][a]) else 0.0
                    swap_diffs[a] = max(d_cl, d_rf)
                m_orig = {(ci, int(c["pitch_midi"])): float(c["raw_score"]) for ci, cs_l in enumerate(ev_res["g_inf_by_cl"]) for c in cs_l}
                m_swap = {(ci, int(c["pitch_midi"])): float(c["raw_score"]) for ci, cs_l in enumerate(ev_sw["g_inf_by_cl"]) for c in cs_l}
                if set(m_orig.keys()) != set(m_swap.keys()):
                    swap_diffs["S1-R4-G_inferred"] = 1e9
                else:
                    swap_diffs["S1-R4-G_inferred"] = max((abs(m_orig[k] - m_swap[k]) for k in m_orig), default=0.0)

            # Compact payload: store binary predicted pitch lists per cluster (or full scores for R0_01/02 invariance)
            keep_full = mix_id in ("G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate")
            pred_by_arm: Dict[str, List[List[int]]] = {}
            for a, mat in ev_res["scores"].items():
                pred_by_arm[a] = [[MIDI_LO_97 + i for i in range(N_KEYS_97) if mat[ci, i] > 0.0] for ci in range(len(clusters))]
            full_sc_out: Optional[Dict[str, Any]] = None
            if keep_full:
                full_sc_out = {a: ev_res["scores"][a].tolist() for a in ev_res["scores"]}
                full_sc_out["S1-R4-G_inferred"] = {
                    f"{ci}:{int(c['pitch_midi'])}": float(c["raw_score"])
                    for ci, cs_l in enumerate(ev_res["g_inf_by_cl"]) for c in cs_l
                }

            # Strictly within-mix `2*f0` `F_1mb2` / `F_1mb2_deb` vs `G_recurrence` validation on TB mixes (`§3(b)`)
            wm_pairs: List[Dict[str, Any]] = []
            if is_tb and notes and not skip_flags["zero_energy"]:
                f_nyq = 0.5 * float(sr)
                rec_c = ev_res["rec_cache"]
                snr_h1 = ev_res["snr_h1_by_cl"]
                cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
                # Index ALL sounding pitch intervals (primary + doubled secondary shadows `0_p12`/`0_m12`/`0_m24`)
                snd_by_pitch: Dict[int, List[Tuple[int, str, float, float]]] = collections.defaultdict(list)
                for ni, nn in enumerate(notes):
                    kpn = int(nn.get("pitch_written", nn["pitch_snd"]))
                    ksn = int(nn["pitch_snd"])
                    scn = str(nn["sounding_class"])
                    trkn = str(nn["track_anon"])
                    on_n, off_n = float(nn["onset_s"]), float(nn["offset_s"])
                    snd_by_pitch[ksn].append((ni, trkn, on_n, off_n))
                    if scn == "octave_doubled_0_p12" and kpn + 12 <= MIDI_HI_97:
                        snd_by_pitch[kpn + 12].append((ni, trkn, on_n, off_n))
                    elif scn == "octave_doubled_0_m12" and kpn - 12 >= MIDI_LO_97:
                        snd_by_pitch[kpn - 12].append((ni, trkn, on_n, off_n))
                    elif scn == "octave_doubled_0_m24" and kpn - 24 >= MIDI_LO_97:
                        snd_by_pitch[kpn - 24].append((ni, trkn, on_n, off_n))
                for ni, n in enumerate(notes):
                    k_s = int(n["pitch_snd"])
                    if not (MIDI_LO_88 <= k_s <= MIDI_HI_97 - 12):
                        continue
                    fk = fe.midi_to_hz(k_s)
                    if 2.0 * fk >= f_nyq - 1.0:
                        continue
                    gon = float(n["onset_s"])
                    goff = float(n["offset_s"])
                    span = min(1.00, max(0.0, goff - gon))
                    if span <= 0.0:
                        continue
                    sc = str(n["sounding_class"])
                    trk_i = str(n["track_anon"])
                    p12_list = snd_by_pitch.get(k_s + 12, [])
                    has_p12_onset_any = any(j != ni and oj <= gon + 0.015 and fj > gon + 0.010 for j, _, oj, fj in p12_list)
                    has_p12_onset_xtrk = any(j != ni and tj != trk_i and oj <= gon + 0.015 and fj > gon + 0.010 for j, tj, oj, fj in p12_list)
                    has_p12_overlap_span = any(j != ni and oj < gon + span and fj > gon for j, _, oj, fj in p12_list)
                    if sc == "octave_doubled_0_p12" or has_p12_onset_any:
                        lbl = 1
                        is_xtrk_or_dbl = bool(sc == "octave_doubled_0_p12" or has_p12_onset_xtrk)
                    elif sc == "faithful_0" and not has_p12_overlap_span:
                        lbl = 0
                        is_xtrk_or_dbl = True
                    else:
                        continue
                    fd = fe.compute_f_bicoh_hpl(wav, sr, fk, [gon], dur_s, wcache, max_span_s=span, harm_ratio=2, strict_bounds=True)
                    if int(fd.get("F_nseg", 0)) < 4 or fd.get("F_1mb2") is None:
                        continue
                    g_val = 0.0
                    if rec_c is not None:
                        gs, _ = fe.query_recurrence_97(rec_c, gon, min_dt_s=0.50, min_cos=0.35, top_k=3)
                        g_val = float(gs[(k_s + 12) - MIDI_LO_97])
                    ci_near = int(np.argmin(np.abs(cl_arr - gon))) if len(cl_arr) > 0 else 0
                    snr_k = float(snr_h1[ci_near, k_s - MIDI_LO_97]) if len(cl_arr) > 0 else 0.0
                    wm_pairs.append({
                        "label": lbl,
                        "is_xtrk_or_dbl": is_xtrk_or_dbl,
                        "track_key": f"{mix_id}::{n['track_anon']}",
                        "poly_on": int(n["poly_on"]),
                        "snr_db": round(snr_k, 2),
                        "F_nseg": int(fd["F_nseg"]),
                        "F_1mb2": float(fd["F_1mb2"]),
                        "F_1mb2_deb": float(fd["F_1mb2_deb"]),
                        "F_1mhpl": (1.0 - float(fd["F_hpl_pool"])) if fd.get("F_hpl_pool") is not None else None,
                        "G_rec_p12": g_val,
                    })

            # Label S1-R4-G inferred candidates & abstained oracle counts strictly post-inference (never leaked to solver!)
            g_inf_rows: List[Dict[str, Any]] = []
            abstained_tp = {"F": 0, "E": 0, "FE": 0}
            for ci, tc in enumerate(clusters):
                tcf = float(tc)
                act_notes = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
                act_s = {int(n["pitch_snd"]) for n in act_notes if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
                sh_sub: Set[int] = set()
                for n in act_notes:
                    kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                    if 12 <= ks < 21:
                        sh_sub.add(ks)
                    if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                        sh_sub.add(kp - 12)
                    elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                        sh_sub.add(kp - 24)
                for tag in ("F", "E", "FE"):
                    abstained_tp[tag] += sum(1 for km in ev_res["abstained_by_cl"][tag][ci] if km in act_s)
                for cand in ev_res["g_inf_by_cl"][ci]:
                    km = int(cand["pitch_midi"])
                    row = dict(cand)
                    row["mix_id"] = mix_id
                    row["ci"] = ci
                    row["is_tp"] = bool(km in act_s)
                    row["is_sub_a0_shadow"] = bool(km < MIDI_LO_88 and km in sh_sub)
                    g_inf_rows.append(row)

            rec_out: Dict[str, Any] = {
                "mix_id": mix_id, "suite": suite, "opaque_idx": int(job["opaque_idx"]),
                "skip_flags": skip_flags,
                "pred": pred_by_arm,
                "full_scores": full_sc_out,
                "g_meas_max_diff": ev_res["g_meas_max_diff"],
                "g_inf_rows": g_inf_rows,
                "g_rest_inf_rows": [{**r, "mix_id": mix_id} for r in ev_res["g_rest_inf_rows"]],
                "g_rest_inf_cnt": ev_res["g_rest_inf_cnt"],
                "abstained_cnt": ev_res["abstained_cnt"],
                "abstained_tp": abstained_tp,
                "unison_by_cl": ev_res["unison_by_cl"] if mix_id == "G06_TA::M9_08_unison_crossing_2trk" else [],
                "r_oe_stats": ev_res["r_oe_stats"],
                "rest_tot": ev_res["rest_tot"],
                "rest_fp": ev_res["rest_fp"],
                "sub_rest_fp": ev_res["sub_rest_fp"],
                "swap_diffs": swap_diffs,
                "wm_pairs": wm_pairs,
            }
            out_q.put(("ITEM", wid, mix_id, rec_out))
        out_q.put(("DONE", wid, round(time.perf_counter() - t_work, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


def _collect_stream(
    procs: Sequence[mp.Process], out_q: Any, timeout_s: float,
    n_items: int, prog_p: Path, t_start: float,
) -> Tuple[Dict[str, Dict[str, Any]], List[float], Dict[int, float], int]:
    res: Dict[str, Dict[str, Any]] = {}
    inits: List[float] = []
    wt: Dict[int, float] = {}
    done_w = 0
    w_blocked = 0
    t_wait = time.perf_counter()
    last_hb = 0.0
    try:
        while done_w < len(procs):
            if time.perf_counter() - t_wait > timeout_s:
                raise TimeoutError(f"Workers exceeded {timeout_s}s timeout ({len(res)}/{n_items})")
            try:
                msg = out_q.get(timeout=2.0)
            except queue.Empty:
                dead = [p for p in procs if (p.exitcode is not None and p.exitcode != 0)]
                if dead:
                    raise RuntimeError(f"Worker crashed with exitcode={dead[0].exitcode}")
                continue
            kind = msg[0]
            if kind == "INIT":
                inits.append(float(msg[2]))
            elif kind == "ITEM":
                _, _, mid, rec = msg
                res[mid] = rec
                now_i = time.perf_counter()
                if now_i - last_hb >= 2.0 or len(res) >= n_items:
                    _write_progress_atomic(prog_p, "eval", len(res), n_items, len(procs) - done_w, t_start, rec["opaque_idx"])
                    last_hb = now_i
            elif kind == "DONE":
                done_w += 1
                wt[int(msg[1])] = float(msg[2])
                w_blocked += int(msg[3])
            elif kind == "ERR":
                w_blocked += int(msg[3])
                raise RuntimeError(f"Worker {msg[1]} error:\n{msg[2]}")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5.0)
    return res, inits, wt, w_blocked


# ---------------------------------------------------------------------------
# Scoring, Within-Mix `2*f0` Validation & Promotion Gate Summary
# ---------------------------------------------------------------------------
def _score_tb_arm(
    arm: str, raw_res: Dict[str, Dict[str, Any]], meta: Dict[str, Any], tb_mids: Sequence[str],
) -> Dict[str, Any]:
    per_mix: Dict[str, Dict[str, Any]] = {}
    dur_tot = {b: [0, 0] for b in DUR_BINS}
    col_tot = {b: [0, 0] for b in COL_BINS}
    suite_dur: Dict[str, Dict[str, List[int]]] = {}
    reg_tot = {"sub_low": [0, 0], "mid_high": [0, 0]}
    pan_tot = {"tight_pan": [0, 0], "wide_pan": [0, 0], "unknown_pan": [0, 0]}
    within_mix_diffs: List[float] = []
    pm12_fp = p12_fp = 0
    sub_sh_hits = sub_unm_fp = 0
    tot_tp = tot_fp = tot_fn = 0

    for mid in tb_mids:
        mm = meta[mid]
        suite = mm["suite"]
        notes = mm["notes"]
        clusters = mm["clusters"]
        preds = raw_res[mid]["pred"][arm]
        # True sub-A0 shadow pitch set at each cluster for primary [21, 108] FP exclusion
        tp = fp = fn = 0
        cl_pred_sets: List[Set[int]] = []
        for ci, tc in enumerate(clusters):
            tcf = float(tc)
            act_notes = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
            gs = {int(n["pitch_snd"]) for n in act_notes if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            sh_sub: Set[int] = set()
            for n in act_notes:
                kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                if 12 <= ks < 21:
                    sh_sub.add(ks)
                if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                    sh_sub.add(kp - 12)
                elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                    sh_sub.add(kp - 24)
            ps_raw = set(int(x) for x in preds[ci])
            ps_pri: Set[int] = set()
            for p in ps_raw:
                if p < MIDI_LO_88:
                    if p in sh_sub:
                        sub_sh_hits += 1
                    else:
                        sub_unm_fp += 1
                        ps_pri.add(p)
                else:
                    ps_pri.add(p)
            cl_pred_sets.append(ps_pri)
            fps = ps_pri - gs
            tp += len(ps_pri & gs)
            fp += len(fps)
            fn += len(gs - ps_pri)
            for p in fps:
                if (p - 12) in gs or (p + 12) in gs:
                    pm12_fp += 1
                if (p - 12) in gs:
                    p12_fp += 1

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_mix[mid] = {
            "suite": suite, "n_tracks": int(mm["n_tracks"]), "is_tight_pan": mm["is_tight_pan"],
            "tp": tp, "fp": fp, "fn": fn, "f1_raw": f1, "r_raw": rec,
            "f1": round(f1, 4), "p": round(prec, 4), "r": round(rec, 4),
        }

        # Note-level frame recall across duration, collision, register & pan strata (at each note's onset cluster)
        sd_map = suite_dur.setdefault(suite, {b: [0, 0] for b in DUR_BINS})
        m_le = [0, 0]
        m_gt = [0, 0]
        cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
        itp_v = mm["is_tight_pan"]
        pk_pan = "tight_pan" if itp_v is True else ("wide_pan" if itp_v is False else "unknown_pan")
        for n in notes:
            ks = int(n["pitch_snd"])
            if not (MIDI_LO_88 <= ks <= MIDI_HI_97):
                continue
            gon = float(n["onset_s"])
            if len(cl_arr) == 0:
                continue
            ci_n = int(np.argmin(np.abs(cl_arr - gon)))
            hit = 1 if ks in cl_pred_sets[ci_n] else 0
            db = str(n["dur_bin"])
            dur_tot[db][0] += hit; dur_tot[db][1] += 1
            sd_map[db][0] += hit; sd_map[db][1] += 1
            if db == "le_100":
                m_le[0] += hit; m_le[1] += 1
            elif db == "gt_600":
                m_gt[0] += hit; m_gt[1] += 1
            for tag in n["col_tags"]:
                col_tot[tag][0] += hit; col_tot[tag][1] += 1
            rk = "sub_low" if ks <= 59 else "mid_high"
            reg_tot[rk][0] += hit; reg_tot[rk][1] += 1
            pan_tot[pk_pan][0] += hit; pan_tot[pk_pan][1] += 1
        if m_le[1] >= 5 and m_gt[1] >= 5:
            within_mix_diffs.append((m_gt[0] / m_gt[1]) - (m_le[0] / m_le[1]))

    def _agg_subset(mids: Sequence[str]) -> Dict[str, Any]:
        if not mids:
            return {"n": 0}
        f1s = [per_mix[m]["f1_raw"] for m in mids]
        rs = [per_mix[m]["r_raw"] for m in mids]
        tp_s = sum(per_mix[m]["tp"] for m in mids)
        fp_s = sum(per_mix[m]["fp"] for m in mids)
        fn_s = sum(per_mix[m]["fn"] for m in mids)
        mp = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        mr = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        mf1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
        mf_raw = float(np.mean(f1s))
        return {
            "n": len(mids),
            "_macro_f1_raw": mf_raw,
            "macro_f1": round(mf_raw, 4),
            "macro_f1_6dp": round(mf_raw, 6),
            "macro_r": round(float(np.mean(rs)), 4),
            "micro_f1": round(mf1, 4), "micro_p": round(mp, 4), "micro_r": round(mr, 4),
            "tp": int(tp_s), "fp": int(fp_s), "fn": int(fn_s), "n_pred": int(tp_s + fp_s),
        }

    def _clean_agg(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    def _fmt_cnt(d: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
        return {k: {"tp": int(v[0]), "n": int(v[1]), "rec": round(v[0] / max(v[1], 1), 4)} for k, v in d.items()}

    prior_m = [m for m in tb_mids if not m.startswith("G06_TB::")]
    g06_m = [m for m in tb_mids if m.startswith("G06_TB::")]
    by_suite_raw = {s: _agg_subset([m for m in tb_mids if per_mix[m]["suite"] == s]) for s in sorted({per_mix[m]["suite"] for m in tb_mids})}
    by_ntrk = {f"{nt}trk": _clean_agg(_agg_subset([m for m in tb_mids if per_mix[m]["n_tracks"] == nt])) for nt in (2, 3, 4)}
    macro6 = round(float(np.mean([by_suite_raw[s]["_macro_f1_raw"] for s in by_suite_raw])), 4) if len(by_suite_raw) == 6 else None
    by_suite = {s: _clean_agg(v) for s, v in by_suite_raw.items()}
    wp_inc = [pan_tot["wide_pan"][0] + pan_tot["unknown_pan"][0], pan_tot["wide_pan"][1] + pan_tot["unknown_pan"][1]]

    return {
        "all_60": _clean_agg(_agg_subset(tb_mids)),
        "prior_42": _clean_agg(_agg_subset(prior_m)),
        "g06_18": _clean_agg(_agg_subset(g06_m)),
        "macro6": macro6,
        "by_suite": by_suite,
        "by_ntrk": by_ntrk,
        "dur": _fmt_cnt(dur_tot),
        "dur_by_suite": {s: _fmt_cnt(v) for s, v in sorted(suite_dur.items())},
        "within_mix_gt600_minus_le100": {
            "m_mixes": len(within_mix_diffs),
            "mean": round(float(np.mean(within_mix_diffs)), 4) if within_mix_diffs else None,
        },
        "collision": _fmt_cnt(col_tot),
        "register": _fmt_cnt(reg_tot),
        "pan_note_level": {
            **_fmt_cnt(pan_tot),
            "wide_pan_incl_unknown": {"tp": int(wp_inc[0]), "n": int(wp_inc[1]), "rec": round(wp_inc[0] / max(wp_inc[1], 1), 4)},
            "n_tight_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is True),
            "n_wide_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is False),
            "n_unknown_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is None),
        },
        "pm12_fp": int(pm12_fp),
        "p12_fp": int(p12_fp),
        "n_sub_a0_shadow_hits": int(sub_sh_hits),
        "n_sub_a0_unmatched_fp": int(sub_unm_fp),
        "per_mix": {m: {k: v for k, v in d.items() if k not in ("f1_raw", "r_raw")} for m, d in sorted(per_mix.items())},
        "_f1_raw_map": {m: per_mix[m]["f1_raw"] for m in tb_mids},
    }


def _score_within_mix_f1mb2(raw_res: Dict[str, Dict[str, Any]], tb_mids: Sequence[str]) -> Dict[str, Any]:
    """Strictly within-mix `2*f0` `F_1mb2` / `F_1mb2_deb` vs `G_recurrence` (`§3(b)`).

    Enforces per-mix `n1 >= 1 and n0 >= 1` independently on `F_nseg >= 4`, `F_nseg >= 8`,
    and per feature `key_f` after dropping `None` rows.
    """
    all_rows: List[Tuple[str, Dict[str, Any]]] = [
        (mid, r) for mid in tb_mids for r in raw_res[mid].get("wm_pairs", [])
    ]

    def _filter_within_mix(sub: Sequence[Tuple[str, Dict[str, Any]]], key_f: Optional[str] = None) -> List[Tuple[str, Dict[str, Any]]]:
        by_m: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for m, r in sub:
            if key_f is None or r.get(key_f) is not None:
                by_m[m].append(r)
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for m in sorted(by_m):
            ps = by_m[m]
            if any(r["label"] == 1 for r in ps) and any(r["label"] == 0 for r in ps):
                for r in ps:
                    kept.append((m, r))
        return kept

    def _eval_slice(sub_raw: Sequence[Tuple[str, Dict[str, Any]]], seed_off: int) -> Dict[str, Any]:
        sub = _filter_within_mix(sub_raw)
        ys = np.array([int(r["label"]) for _, r in sub], dtype=np.int64)
        n_pos = int(np.sum(ys == 1))
        n_neg = int(np.sum(ys == 0))
        mids_l = [m for m, _ in sub]
        trks_l = [str(r["track_key"]) for _, r in sub]
        gradable = bool(n_pos >= 50 and n_neg >= 200)
        out: Dict[str, Any] = {
            "n_pos": n_pos, "n_neg": n_neg, "n_total": len(sub),
            "n_mixes": len(set(mids_l)), "n_tracks": len(set(trks_l)), "gradable": gradable,
        }
        if n_pos == 0 or n_neg == 0:
            return out
        for key_f in ("F_1mb2", "F_1mb2_deb", "F_1mhpl", "G_rec_p12"):
            sub_k = _filter_within_mix(sub, key_f=key_f)
            if not sub_k:
                out[key_f] = None
                continue
            sc = np.array([float(r[key_f]) for _, r in sub_k], dtype=np.float64)
            yy = np.array([int(r["label"]) for _, r in sub_k], dtype=np.int64)
            mk = [m for m, _ in sub_k]
            tk = [str(r["track_key"]) for _, r in sub_k]
            auc = _auroc_mann_whitney(sc, yy)
            mlo, mhi, nm = _clustered_auroc_ci(sc, yy, mk, seed=BOOT_SEED + seed_off)
            tlo, thi, nt = _clustered_auroc_ci(sc, yy, tk, seed=BOOT_SEED + seed_off + 99)
            # Strictly stratified unweighted mean per-mix AUROC companion
            per_m_aucs: List[float] = []
            by_mk: Dict[str, List[int]] = collections.defaultdict(list)
            for idx_i, mv in enumerate(mk):
                by_mk[mv].append(idx_i)
            for mv in sorted(by_mk):
                ii = np.asarray(by_mk[mv], dtype=np.int64)
                am = _auroc_mann_whitney(sc[ii], yy[ii])
                if am is not None:
                    per_m_aucs.append(am)
            out[key_f] = {
                "auroc": _sf(auc, 4),
                "within_mix_mean_auroc": _sf(float(np.mean(per_m_aucs)), 4) if per_m_aucs else None,
                "mix_ci95": [mlo, mhi], "n_mix": nm,
                "track_ci95": [tlo, thi], "n_track": nt,
                "n_pos": int(np.sum(yy == 1)), "n_neg": int(np.sum(yy == 0)),
            }
        return out

    def _match_poly_snr(sub: Sequence[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
        """Within-mix 1:1/up-to-4 matching on `(mix_id, poly_on <= 1, snr_db within 6.0 dB)`."""
        by_mix: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for m, r in sub:
            by_mix[m].append(r)
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for m in sorted(by_mix):
            pos = [r for r in by_mix[m] if r["label"] == 1]
            neg = [r for r in by_mix[m] if r["label"] == 0]
            if not pos or not neg:
                continue
            used_neg: Set[int] = set()
            for pr in pos:
                cands = [
                    (abs(pr["poly_on"] - nr["poly_on"]) * 10.0 + abs(pr["snr_db"] - nr["snr_db"]), ni)
                    for ni, nr in enumerate(neg)
                    if ni not in used_neg and abs(pr["poly_on"] - nr["poly_on"]) <= 1 and abs(pr["snr_db"] - nr["snr_db"]) <= 6.0
                ]
                cands.sort()
                if not cands:
                    continue
                kept.append((m, pr))
                for _, ni in cands[:4]:
                    used_neg.add(ni)
                    kept.append((m, neg[ni]))
        return kept

    r4 = [(m, r) for m, r in all_rows if int(r["F_nseg"]) >= 4]
    r8 = [(m, r) for m, r in all_rows if int(r["F_nseg"]) >= 8]
    r4_x = [(m, r) for m, r in r4 if r.get("is_xtrk_or_dbl", True)]
    r8_x = [(m, r) for m, r in r8 if r.get("is_xtrk_or_dbl", True)]
    return {
        "n_same_track_p12_pos_nseg4": int(sum(1 for _, r in r4 if r["label"] == 1 and not r.get("is_xtrk_or_dbl", True))),
        "nseg_ge_4_pooled": _eval_slice(r4, 1),
        "nseg_ge_8_pooled": _eval_slice(r8, 2),
        "nseg_ge_4_matched": _eval_slice(_match_poly_snr(_filter_within_mix(r4)), 3),
        "nseg_ge_8_matched": _eval_slice(_match_poly_snr(_filter_within_mix(r8)), 4),
        "nseg_ge_4_pooled_xtrk_dbl": _eval_slice(r4_x, 5),
        "nseg_ge_8_pooled_xtrk_dbl": _eval_slice(r8_x, 6),
    }


def _score_ta_controls_arm(
    arm: str, raw_res: Dict[str, Dict[str, Any]], meta: Dict[str, Any],
) -> Dict[str, Any]:
    rest_r0_34 = [0, 0, 0]  # fp, tot, sub_fp
    rest_ta_all = [0, 0, 0]
    rest_sw_all = [0, 0, 0]
    sub_unm_ta = 0
    sub_unm_sw = 0
    oct3_frames = oct3_p12_24 = oct3_pm12_24 = oct3_p12_19_24 = oct3_gt_hit = oct3_gt_tot = 0
    bloom_fp: Dict[str, int] = {}
    bloom_fp_24: Dict[str, int] = {}
    ctrl6_p12_19_24 = 0
    m911_info: Dict[str, Any] = {}
    g01_sc_fp = 0
    g01_sc_a5_fp = 0
    g01_sc_bad: List[str] = []

    for mid, rec in raw_res.items():
        mm = meta[mid]
        suite = mm["suite"]
        eid = mm["eid"]
        if suite == "G06_SW":
            rest_sw_all[0] += int(rec["rest_fp"][arm])
            rest_sw_all[1] += int(rec["rest_tot"])
            rest_sw_all[2] += int(rec["sub_rest_fp"][arm])
            for ps in rec["pred"][arm]:
                sub_unm_sw += sum(1 for p in ps if p < MIDI_LO_88)
            continue
        if suite == "G01_SC":
            gt_p = {int(n["pitch_snd"]) for n in mm["notes"]}
            ps = set(rec["pred"][arm][0]) if rec["pred"][arm] else set()
            if ps - gt_p:
                g01_sc_fp += 1
                g01_sc_bad.append(eid)
                if mm["tier"] == "A5":
                    g01_sc_a5_fp += 1
            continue
        if suite != "G06_TA":
            continue

        rest_ta_all[0] += int(rec["rest_fp"][arm])
        rest_ta_all[1] += int(rec["rest_tot"])
        rest_ta_all[2] += int(rec["sub_rest_fp"][arm])
        if eid.startswith(SILENCE_CTRL_2_PREF):
            rest_r0_34[0] += int(rec["rest_fp"][arm])
            rest_r0_34[1] += int(rec["rest_tot"])
            rest_r0_34[2] += int(rec["sub_rest_fp"][arm])

        notes = mm["notes"]
        clusters = mm["clusters"]
        preds = rec["pred"][arm]
        is_m911 = (eid == "M9_11_sub_a0_bass")
        if is_m911:
            sub_tp = sub_tot = sub_ghost = 0
            in_tp = in_tot = 0
            cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
            for ci, tc in enumerate(clusters):
                act = [n for n in notes if float(n["onset_s"]) <= float(tc) + 0.015 and float(n["offset_s"]) > float(tc) + 0.030]
                gt_all_sub = {int(n["pitch_snd"]) for n in act if 12 <= int(n["pitch_snd"]) < 21}
                ps = set(preds[ci])
                sub_ghost += sum(1 for p in ps if p < 21 and p not in gt_all_sub)
            for n in notes:
                ks = int(n["pitch_snd"])
                ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"])))) if len(cl_arr) > 0 else 0
                hit = 1 if (len(preds) > ci_n and ks in preds[ci_n]) else 0
                if 16 <= ks <= 20:
                    sub_tp += hit; sub_tot += 1
                elif ks >= 21:
                    in_tp += hit; in_tot += 1
            sub_unm_ta += sub_ghost
            m911_info = {
                "sub_a0_16_20_tp": sub_tp, "sub_a0_16_20_n": sub_tot,
                "sub_a0_16_20_rec": round(sub_tp / max(sub_tot, 1), 4),
                "in_range_tp": in_tp, "in_range_n": in_tot,
                "n_sub_a0_unmatched_fp": sub_ghost,
            }
        else:
            for ps in preds:
                sub_unm_ta += sum(1 for p in ps if p < MIDI_LO_88)

        if eid in ALL_OVT_CTRL_6:
            gt_p_all = {int(n["pitch_snd"]) for n in notes}
            ev_p12_19_24 = 0
            ev_p12_24 = 0
            ev_pm12_24 = 0
            ev_oct_fr = 0
            for ci, tc in enumerate(clusters):
                act_p = {int(n["pitch_snd"]) for n in notes if float(n["onset_s"]) <= float(tc) + 0.015 and float(n["offset_s"]) > float(tc) + 0.030}
                if not act_p:
                    act_p = gt_p_all
                ps = set(preds[ci])
                fps = ps - act_p
                has_oct = any((p % 12) in {g % 12 for g in act_p} for p in fps)
                if has_oct:
                    ev_oct_fr += 1
                ev_p12_24 += sum(1 for p in fps if any((p - g) in (12, 24) for g in act_p))
                ev_pm12_24 += sum(1 for p in fps if any(abs(p - g) in (12, 24) for g in act_p))
                ev_p12_19_24 += sum(1 for p in fps if any((p - g) in (12, 19, 24) for g in act_p))
            ctrl6_p12_19_24 += ev_p12_19_24
            if eid in OCT_CTRL_3:
                oct3_frames += ev_oct_fr
                oct3_p12_24 += ev_p12_24
                oct3_pm12_24 += ev_pm12_24
                oct3_p12_19_24 += ev_p12_19_24
                cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
                for n in notes:
                    oct3_gt_tot += 1
                    ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"])))) if len(cl_arr) > 0 else 0
                    tc_n = float(clusters[ci_n]) if len(clusters) > ci_n else float(n["onset_s"])
                    act_n = {int(nn["pitch_snd"]) for nn in notes if float(nn["onset_s"]) <= tc_n + 0.015 and float(nn["offset_s"]) > tc_n + 0.030}
                    if not act_n:
                        act_n = gt_p_all
                    ps_fp = (set(preds[ci_n]) if len(preds) > ci_n else set()) - act_n
                    g = int(n["pitch_snd"])
                    if any((g + off) in ps_fp for off in (12, 19, 24)):
                        oct3_gt_hit += 1
            if eid in BLOOM_CTRL_3:
                bloom_fp[eid] = int(ev_p12_19_24)
                bloom_fp_24[eid] = int(ev_p12_24)

    m8_06 = bloom_fp.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct")
    m9_10 = bloom_fp.get("M9_10_ctrl_wet_fm_bloom_no_oct")
    m9_12 = bloom_fp.get("M9_12_ctrl_m8_06_shift_p1")
    bloom_pair = [x for x in (m8_06, m9_12) if x is not None]
    assert len(bloom_pair) == 2, f"Expected bloom_pair len 2, got {bloom_fp}"

    return {
        "r0_03_04_rest_fp": rest_r0_34[0], "r0_03_04_rest_tot": rest_r0_34[1], "r0_03_04_sub_a0_rest_fp": rest_r0_34[2],
        "ta_rest_fp": rest_ta_all[0], "ta_rest_tot": rest_ta_all[1], "ta_sub_a0_rest_fp": rest_ta_all[2],
        "ta_n_sub_a0_unmatched_fp": sub_unm_ta,
        "sw_rest_fp": rest_sw_all[0], "sw_rest_tot": rest_sw_all[1], "sw_sub_a0_rest_fp": rest_sw_all[2],
        "sw_n_sub_a0_unmatched_fp": sub_unm_sw,
        "oct_ctrl_3_frames": oct3_frames, "oct_ctrl_3_p12_24": oct3_p12_24, "oct_ctrl_3_pm12_24": oct3_pm12_24, "oct_ctrl_3_p12_19_24": oct3_p12_19_24,
        "oct_ctrl_3_gt_fp_hit": oct3_gt_hit, "oct_ctrl_3_gt_tot": oct3_gt_tot,
        "oct_ctrl_3_gt_fp_rate": round(oct3_gt_hit / max(oct3_gt_tot, 1), 4),
        "m8_06_p12_19_24": m8_06, "m9_10_p12_19_24": m9_10, "m9_12_p12_19_24": m9_12,
        "m8_06_p12_24": bloom_fp_24.get("M8_06_ctrl_dry_fm_harm_bloom_no_oct"),
        "m9_10_p12_24": bloom_fp_24.get("M9_10_ctrl_wet_fm_bloom_no_oct"),
        "m9_12_p12_24": bloom_fp_24.get("M9_12_ctrl_m8_06_shift_p1"),
        "max_m806_m912": max(bloom_pair),
        "ctrl_6_total_p12_19_24": ctrl6_p12_19_24,
        "m9_11": m911_info,
        "g01_sync_ctrl": {"fp_cnt_18": g01_sc_fp, "fp_cnt_a5_4": g01_sc_a5_fp, "n_a5": 4, "bad_ids": sorted(g01_sc_bad)},
    }


# ---------------------------------------------------------------------------
# Comprehensive `--selftest` (`E86-G5`, zero real audio, zero `board.json`)
# ---------------------------------------------------------------------------
def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest must NOT run with -O!"
    t0 = time.perf_counter()

    # 1. LF, trailing newline, 0 at-signs, pure-import AST on all 3 G06-S1 modules + 0 __pycache__
    mod_paths = [
        self_p,
        br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py",
        br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py",
    ]
    for mp_p in mod_paths:
        raw = mp_p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"LF fail: {mp_p.name}"
        assert b"\x40" not in raw, f"Literal at-sign in {mp_p.name}"
        tr = ast.parse(raw.decode("utf-8"))
        te = [n for i, n in enumerate(tr.body) if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
        assert te == [], f"Top-level expr in {mp_p.name}: {te}"
    skip_dirs = {"phase0c_baseline"}
    for d in (br / "studies/G06_S1_upstream_rep", br / "benchmarks/G06"):
        pycs: List[Path] = []
        for root_d, dirs, _ in os.walk(d):
            dirs[:] = [dn for dn in dirs if dn not in skip_dirs and not dn.startswith("run_s1")]
            if "__pycache__" in dirs:
                pycs.append(Path(root_d) / "__pycache__")
        assert not pycs, f"Found __pycache__: {pycs}"
    print("[PASS 1] LF, trailing newline, at=0, pure-import AST, 0 __pycache__")

    # 2. 67/67 hardcoded EXPECTED_SHAS + G06 seal receipts (`E86-G1`, `E86-G2`)
    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    for k, exp in exp_shas.items():
        got = sha256_file(tracked[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    # Negative seal-receipt tests (`E86-G1` + strict `retries` int==0)
    for bad_rc in (
        {"blind_v6_queries_opened": True, "permanently_retired": False, "retries": 0, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": 123},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": "bad"},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": True, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 1, "file_sha256": ["a"]},
    ):
        try:
            _check_seal_receipt(bad_rc, "neg")
            raise RuntimeError(f"Bad seal accepted: {bad_rc}")
        except AssertionError:
            pass
    print(f"[PASS 2] {len(exp_shas)}/67 EXPECTED_SHAS exact + E86-G1 seal receipt checks")

    # 3. 21-event audit hook negative tests (worker allow_public_receipts=False + main traversal/anchoring)
    assert len(FS_AUDIT_EVENTS) == 21
    for ev_req in ("glob.glob/2", "glob.iglob", "os.fwalk", "os.stat", "os.lstat"):
        assert ev_req in FS_AUDIT_EVENTS
    st_w = {"blocked": 0, "blocked_events": []}
    hk_w = _make_audit_hook("T_W", False, st_w)
    for ev, arg in (
        ("open", ("/x/blind_v6/a.wav", "rb")),
        ("os.listdir", ("/x/" + _PRIV_TOK,)),
        ("glob.glob/2", ("/x/expansion_bank_v2/*.wav",)),
        ("glob.glob/2", ("*.wav", False, "/x/blind_v6")),
        ("glob.iglob", ("/x/tier_b_blind_v5/*",)),
        ("os.fwalk", ("/x/AB-Lab",)),
        ("os.stat", ("/x/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",)),
        ("open", ("/x/benchmarks/g06/../blind_v6/tier_a_g06_blind_seal_receipt.json", "rb")),
    ):
        try:
            hk_w(ev, arg)
            raise RuntimeError(f"Hook failed to block {ev} {arg}")
        except PermissionError:
            pass
    st_m = {"blocked": 0, "blocked_events": []}
    hk_m = _make_audit_hook("T_M", True, st_m, branch_prefix="c:/dot")
    hk_m("open", ("c:/dot/benchmarks/G06/tier_a_g06_blind_seal_receipt.json", "rb"))
    for bad_m_path in (
        "c:/dot/benchmarks/G06/sub/../tier_a_g06_blind_seal_receipt.json",
        "c:/dot/blind_v5/benchmarks/G06/tier_a_g06_blind_seal_receipt.json",
    ):
        try:
            hk_m("open", (bad_m_path, "rb"))
            raise RuntimeError(f"Path not blocked: {bad_m_path}")
        except PermissionError:
            pass
    print("[PASS 3] 21-event audit hook, args[2], anchoring & traversal guards verified")

    # 4. Frontend & solver physics + E86-G5 exact 0.5x/2.0x c^0 + L <-> R across all 12 new arms + S1-R4-G_inferred
    fe = load_mod("g06_s1_frontend_st", tracked["g06_s1_frontend"], EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
    sv = load_mod("g06_s1_solvers_st", tracked["g06_s1_solvers"], EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
    for sr in (44100, 48000):
        eb = fe.ErbSmrBank(sr)
        assert all(len(x) >= 1 for x in eb.bins) and eb.S_mat[12, 11] > eb.S_mat[10, 11]
    hp, hv = np.ones(9), np.ones(9, dtype=bool)
    assert fe.compute_r_oe_from_powers(hp, hv, fe.midi_to_hz(98), 22050.0, 1.0)[1] == 4
    assert fe.compute_r_oe_from_powers(hp, hv, fe.midi_to_hz(99), 22050.0, 1.0)[1] == 3
    assert fe.compute_r_oe_from_powers(hp, hv, fe.midi_to_hz(100), 24000.0, 1.0)[1] == 4
    assert fe.compute_r_oe_from_powers(hp, hv, fe.midi_to_hz(101), 24000.0, 1.0)[1] == 3
    assert fe.compute_r_oe_from_powers(hp, hv, fe.midi_to_hz(108), 22050.0, 1.0)[1] == 2
    assert fe.compute_r_oe_from_powers(hp, hv, 9000.0, 22050.0, 1.0) == (None, 0, True)
    # Geometric mean check on pure geometric decay [3^0, 3^-1, ..., 3^-8] -> r_oe == 0.0 (`G06_CONTRACT.md:L129`)
    hp_geo = np.array([3.0 ** (-i) for i in range(9)], dtype=np.float64)
    roe_geo, _, _ = fe.compute_r_oe_from_powers(hp_geo, hv, 220.0, 22050.0, 1.0)
    assert roe_geo is not None and abs(roe_geo) < 1e-6, f"r_oe geometric decay fail: {roe_geo}"
    # Quiet -28 dB tone in zero noise must not be capped at +2 dB (`[A-B2]`)
    c_q = 10.0 ** (-2.8)
    sn_q = float(fe.snr_sp_2x2_batch(
        np.asarray([0.5 * c_q]), np.asarray([0.5 * c_q]), np.asarray([0.5 * c_q + 0j]),
        np.asarray([0.0]), np.asarray([0.0]), np.asarray([0.0j]), p_ref=1.0,
    )[0])
    assert sn_q >= 29.0, f"-28 dB SNR_sp capped: {sn_q}"

    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)

    def _mk(k: int, nh: int = 8, roll: float = 1.1, ph: float = 0.0) -> np.ndarray:
        f = fe.midi_to_hz(k)
        return sum((1.0 / (h ** roll)) * np.sin(2.0 * math.pi * h * f * t + ph * h) for h in range(1, nh + 1) if h * f < 0.5 * sr - 10.0)

    b10 = fe.PACSWBank(sr, 10.0)
    b4 = fe.PACSWBank(sr, 4.0)
    geom = sv.CombGeometry(sr, b10)
    geom4 = sv.CombGeometry(sr, b4)
    erb = fe.ErbSmrBank(sr)
    wc = fe.WinCache()
    cs = fe.cluster_probe_centers(0.1, 1.8, 2.0, sr, 5)

    def _run12(w: np.ndarray, is_short: bool = False) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
        pr = fe.signal_power_ref(w)
        e10 = b10.extract_cluster_scm(w, cs, pr)
        e4 = b4.extract_cluster_scm(w, cs, pr) if is_short else None
        ra = sv.solve_s1_a(e10, e4, geom, fe, is_short=is_short, geom4=geom4)
        rb = sv.solve_s1_b(w, sr, 0.1, 1.8, 2.0, e10)
        rc = sv.solve_s1_c(e10, geom, fe)
        rd = sv.solve_s1_d(e10, fe, enable_p19=False)
        rd19 = sv.solve_s1_d(e10, fe, enable_p19=True)
        recc = fe.build_clip_recurrence_97(w, sr)
        rr4 = sv.solve_r4_suite(ra, w, sr, 0.1, 1.8, 2.0, cs, e10, erb, recc, wc, fe, ex_base=e4 if is_short else e10)
        out = {"S1-A": ra["scores"], "S1-B": rb["scores"], "S1-C": rc["scores"], "S1-D": rd["scores"], "S1-D19": rd19["scores"]}
        for k in ("S1-R4-B", "S1-R4-I", "S1-R4-C", "S1-R4-F", "S1-R4-E", "S1-R4-FE"):
            out[k] = rr4[k]
        out["S1-R4-G"] = rr4["S1-R4-G_meas"]
        return out, rr4["S1-R4-G_inferred"]

    def _ginf_diff(a_l: List[Dict[str, Any]], b_l: List[Dict[str, Any]]) -> float:
        ma = {int(d["pitch_midi"]): float(d["raw_score"]) for d in a_l}
        mb = {int(d["pitch_midi"]): float(d["raw_score"]) for d in b_l}
        if set(ma) != set(mb):
            return 1e9
        return max((abs(ma[k] - mb[k]) for k in ma), default=0.0)

    s48 = _mk(48, 8, 1.1)
    s60 = _mk(60, 8, 1.1, 0.7)
    s60_d = np.roll(s60, 7)
    w_oct = np.column_stack([0.9 * s48 + 0.15 * s60, 0.2 * s48 + 0.9 * s60_d]) * 1e5
    r0, g0 = _run12(w_oct)
    rh, gh = _run12(0.5 * w_oct)
    r2, g2 = _run12(2.0 * w_oct)
    rsw, gsw = _run12(w_oct[:, ::-1].copy())
    for a in r0:
        assert np.all(np.isfinite(r0[a])), f"Non-finite in {a}"
        dc0 = max(float(np.max(np.abs(r0[a] - rh[a]))), float(np.max(np.abs(r0[a] - r2[a]))))
        dlr = float(np.max(np.abs(r0[a] - rsw[a])))
        assert dc0 <= 1e-12, f"{a} c^0 fail: {dc0}"
        assert dlr <= 1e-12, f"{a} L<->R fail: {dlr}"
    assert max(_ginf_diff(g0, gh), _ginf_diff(g0, g2)) <= 1e-12, "S1-R4-G_inferred c^0 fail!"
    assert _ginf_diff(g0, gsw) <= 1e-12, "S1-R4-G_inferred L<->R fail!"
    assert np.array_equal(r0["S1-A"], r0["S1-R4-G"]), "S1-R4-G measured_only != S1-A!"
    # Independently verify S1-C algebraic L <-> R symmetry WITHOUT canonicalization (<= 1e-10)
    e10_o = b10.extract_cluster_scm(w_oct, cs, fe.signal_power_ref(w_oct))
    e10_sw = b10.extract_cluster_scm(w_oct[:, ::-1].copy(), cs, fe.signal_power_ref(w_oct))
    rc_raw_o = sv.solve_s1_c(e10_o, geom, fe, canonicalize_lr=False)["scores"]
    rc_raw_sw = sv.solve_s1_c(e10_sw, geom, fe, canonicalize_lr=False)["scores"]
    assert float(np.max(np.abs(rc_raw_o - rc_raw_sw))) <= 1e-10, "S1-C uncanonicalized L<->R drift!"
    # Also verify non-power-of-2 c^0 scaling (0.37x) on all 5 core arms + is_short=True geom4 path
    r37, _ = _run12(0.37 * w_oct)
    for a in ("S1-A", "S1-B", "S1-C", "S1-D", "S1-D19"):
        assert float(np.max(np.abs(r0[a] - r37[a]))) <= 1e-10, f"{a} 0.37x c^0 drift!"
    rsh, _ = _run12(w_oct, is_short=True)
    assert np.all(np.isfinite(rsh["S1-A"])) and np.array_equal(rsh["S1-A"], rsh["S1-R4-G"])
    assert {12 + i for i in range(97) if r0["S1-A"][i] > 0} == {48, 60}, f"S1-A oct: {[12+i for i in range(97) if r0['S1-A'][i]>0]}"
    assert {12 + i for i in range(97) if r0["S1-C"][i] > 0} == {48, 60}, f"S1-C oct: {[12+i for i in range(97) if r0['S1-C'][i]>0]}"
    print("[PASS 4] E86-G5: 0.5x/2.0x/0.37x c^0, L<->R (incl. G_inf), S1-R4-G 0-diff, ERB, r_oe GM, geom4")

    # 5. Solo bright note (0 oct FP), sub-A0 MIDI 19, -28 dB quiet bass, silence, white noise & short-segment DSP guards
    w_solo = np.column_stack([0.8 * _mk(52, 9, 0.9), 0.5 * _mk(52, 9, 0.9)]) * 1e5
    rs, _ = _run12(w_solo)
    for a in rs:
        assert {12 + i for i in range(97) if rs[a][i] > 0} == {52}, f"{a} solo FP: {[12+i for i in range(97) if rs[a][i]>0]}"
    w_sub = np.column_stack([_mk(19, 9, 1.0), _mk(19, 9, 1.0)]) * 1e5
    rsub, _ = _run12(w_sub)
    for a in ("S1-A", "S1-B", "S1-C", "S1-D"):
        assert 19 in {12 + i for i in range(97) if rsub[a][i] > 0}, f"{a} missed sub-A0 MIDI 19!"
    # -28 dB quiet bass (MIDI 38, D2) under 3-note chord (C4/E4/G4 = 60/64/67)
    g_q = 10.0 ** (-28.0 / 20.0)
    s_ch = _mk(60, 6, 1.1) + _mk(64, 6, 1.1) + _mk(67, 6, 1.1)
    s_qb = g_q * _mk(38, 6, 1.0)
    w_qb = np.column_stack([s_ch + s_qb, s_ch + s_qb]) * 1e4
    rqb, _ = _run12(w_qb)
    assert 38 in {12 + i for i in range(97) if rqb["S1-A"][i] > 0}, f"S1-A missed -28 dB bass: {[12+i for i in range(97) if rqb['S1-A'][i]>0]}"
    assert 38 in {12 + i for i in range(97) if rqb["S1-C"][i] > 0}, f"S1-C missed -28 dB bass: {[12+i for i in range(97) if rqb['S1-C'][i]>0]}"
    # B_frft_ridge fires on clean 220/440 Hz tone & +10 st/s chirp; C_gd_scat returns 0.0 on 0.04 s white noise
    w_220 = np.column_stack([np.sin(2.0 * math.pi * 220.0 * t), np.sin(2.0 * math.pi * 220.0 * t)])
    assert fe.compute_b_frft_ridge(w_220, sr, 220.0, 0.2, wc)["ridge_db"] >= 18.0
    al_ch = 10.0 * 440.0 * fe.LN2_OVER_12
    tc_rel = t - 0.2
    w_ch = np.column_stack([np.sin(2.0 * math.pi * (440.0 * tc_rel + 0.5 * al_ch * tc_rel * tc_rel))] * 2)
    b_ch = fe.compute_b_frft_ridge(w_ch, sr, 440.0, 0.2, wc, center_offset_s=0.0)
    assert b_ch["ridge_db"] >= 18.0, f"B_frft chirp fail: {b_ch}"
    w_nz40 = np.random.default_rng(42).standard_normal((int(0.04 * sr), 2))
    c_nz40 = fe.compute_c_gd_scat(w_nz40, sr, 440.0, 0.0, 0.04, wc)
    assert c_nz40["n_frames_valid"] < 16 and c_nz40["gd_coh"] == 0.0, f"Short-noise C_gd_scat fail: {c_nz40}"
    # E_mod_plv_pair +19 twelfth disjointness (independent 5 Hz vs 11 Hz AM -> no 1.0 self-correlation)
    f_lo_e = 220.0
    f_hi_e = 220.0 * (2.0 ** (19.0 / 12.0))
    am_lo = (1.0 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t)) * (np.sin(2.0 * math.pi * f_lo_e * t) + 0.6 * np.sin(2.0 * math.pi * 2.0 * f_lo_e * t))
    am_hi = (1.0 + 0.5 * np.sin(2.0 * math.pi * 11.0 * t)) * (np.sin(2.0 * math.pi * f_hi_e * t) + 0.6 * np.sin(2.0 * math.pi * 2.0 * f_hi_e * t))
    w_e19 = np.column_stack([am_lo + am_hi, am_lo + am_hi])
    ep19 = fe.compute_e_mod_plv_pair(w_e19, sr, f_lo_e, f_hi_e, 0.1, 2.0, wc)
    assert ep19["plv_cross"] is not None and ep19["plv_cross"] < 0.70, f"+19 E_mod_plv self-corr: {ep19}"
    # PACSWBank n_cyc=4 2-bin band is_pk check (`[A-B5]`)
    e4_s = b4.extract_cluster_scm(w_solo, cs, fe.signal_power_ref(w_solo))
    assert bool(e4_s["is_pk"][52 - 12, 0]) is True
    w_sil = np.zeros_like(w_solo)
    rsil, isil = _run12(w_sil)
    assert all(int(np.sum(v > 0)) == 0 for v in rsil.values()) and len(isil) == 0
    w_nz = np.random.default_rng(7).standard_normal(w_solo.shape) * 1e4
    rnz, _ = _run12(w_nz)
    assert all(int(np.sum(v > 0)) == 0 for v in rnz.values()), f"White noise FP: { {a: int(np.sum(v>0)) for a, v in rnz.items() if np.any(v>0)} }"
    # M=3 rest-frame white noise 0 FP (10 seeds) + solo C3 (48) h=1..9 & bright 1/h h=1..16 (MIDI 48 & 60)
    cs3 = fe.cluster_probe_centers(0.1, 1.8, 2.0, sr, 3)
    for sd_i in range(10):
        wn3 = np.random.default_rng(200 + sd_i).standard_normal(w_solo.shape) * 1e4
        pr3 = fe.signal_power_ref(wn3)
        e3 = b10.extract_cluster_scm(wn3, cs3, pr3)
        ra3 = sv.solve_s1_a(e3, None, geom, fe)
        rr3 = sv.solve_r4_suite(ra3, wn3, sr, 0.1, 1.8, 2.0, cs3, e3, erb, None, wc, fe)
        assert len(ra3["selected"]) == 0 and int(np.sum(rr3["S1-R4-I"] > 0)) == 0, f"M=3 WN FP seed={sd_i}"
    for m_br, nh_br in ((48, 9), (48, 16), (60, 16)):
        w_br = np.column_stack([0.8 * _mk(m_br, nh_br, 1.0), 0.5 * _mk(m_br, nh_br, 1.0)]) * 1e4
        r_br, _ = _run12(w_br)
        for a in r_br:
            assert {12 + i for i in range(97) if r_br[a][i] > 0} == {m_br}, f"{a} solo {m_br} h={nh_br}: {[12+i for i in range(97) if r_br[a][i]>0]}"
    print("[PASS 5] Solo [52/48/60] h=9/16 12/12 exact, sub-A0 MIDI 19, -28 dB bass, B/C/E/is_pk guards, silence & M=3/5 noise 0 FP")

    # 6. F_hpl non-interleaved (h=2 & h=3, strict_bounds) + Principle 8 (incl. tau=1.01 fallback) + Holm + within-mix r8
    fb = fe.compute_f_bicoh_hpl(w_solo, sr, fe.midi_to_hz(52), [0.1], 2.0, wc, strict_bounds=True)
    assert fb["F_nseg"] >= 4 and fb["F_b2_pool"] is not None and fb["F_b2_pool"] > 0.99
    fb3 = fe.compute_f_bicoh_hpl(w_solo, sr, fe.midi_to_hz(52), [0.1], 2.0, wc, harm_ratio=3, strict_bounds=True)
    assert fb3["F_nseg"] >= 4 and fb3["F_b2_pool"] is not None and fb3["F_b2_pool"] > 0.99
    fb_sh = fe.compute_f_bicoh_hpl(w_solo, sr, fe.midi_to_hz(52), [0.1], 2.0, wc, max_span_s=0.05, strict_bounds=True)
    assert fb_sh["F_nseg"] == 1 and fb_sh["F_1mb2"] is None, f"strict_bounds 50ms: {fb_sh}"
    fb_sh0 = fe.compute_f_bicoh_hpl(w_solo, sr, fe.midi_to_hz(52), [0.1], 2.0, wc, max_span_s=0.03, strict_bounds=True)
    assert fb_sh0["F_nseg"] == 0, f"strict_bounds 30ms overrun: {fb_sh0}"
    # strict_bounds left-edge guard: 50 Hz note [0.5, 1.2] preceded by phase-shifted 100 Hz [0.0, 0.5]
    w_pre = np.zeros_like(w_solo)
    w_pre[t < 0.5] = np.sin(2.0 * math.pi * 100.0 * t[t < 0.5] + 2.5)[:, None]
    w_pre[(t >= 0.5) & (t < 1.2)] = (np.sin(2.0 * math.pi * 50.0 * t[(t >= 0.5) & (t < 1.2)]) + 0.5 * np.sin(2.0 * math.pi * 100.0 * t[(t >= 0.5) & (t < 1.2)]))[:, None]
    fb_pre = fe.compute_f_bicoh_hpl(w_pre, sr, 50.0, [0.5], 2.0, wc, max_span_s=0.7, strict_bounds=True)
    assert fb_pre["F_nseg"] >= 4 and fb_pre["F_b2_pool"] is not None and fb_pre["F_b2_pool"] > 0.99, f"Left-edge leak: {fb_pre}"
    hadj = _holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert hadj["d"] == 0.02 and hadj["a"] == 0.03 and hadj["c"] == 0.06 and hadj["b"] == 0.06
    p8 = sv.calibrate_prior42_and_cutout(
        [{"mix_id": "G03_TB::m1", "raw_score": 2.0, "is_tp": True, "improves_res_M": True, "res_frac_k": 0.3},
         {"mix_id": "G03_TB::m1", "raw_score": -1.0, "is_tp": False, "improves_res_M": True, "res_frac_k": 0.3}] * 5,
        [{"mix_id": "G06_TB::g1", "raw_score": 2.0, "is_tp": True, "improves_res_M": True, "res_frac_k": 0.3}],
        [], 10, [], {"G03_TB::m1": (10, 0, 5), "G06_TB::g1": (10, 0, 1)},
    )
    assert p8["silence_fp_at_tau"] == 0 and _check_nonfinite(p8) == 0 and "fn" in p8["prior_42"]["inferred_only_tau"]
    # Infeasible grid fallback -> tau_dev == 1.01 (strips all inferred notes, 0 silence FP)
    p8_inf = sv.calibrate_prior42_and_cutout(
        [{"mix_id": "G03_TB::m1", "raw_score": 1.0, "is_tp": True, "improves_res_M": True, "res_frac_k": 0.3},
         {"mix_id": "G03_TB::m1", "raw_score": -1.0, "is_tp": False, "improves_res_M": True, "res_frac_k": 0.3}] * 5,
        [], [], 10,
        [{"mix_id": "G06_TA::R0_03", "raw_score": 50.0, "is_tp": False, "improves_res_M": True, "res_frac_k": 0.5}],
        {"G03_TB::m1": (10, 0, 5)},
    )
    assert p8_inf["tau_dev"] == 1.01 and p8_inf["silence_fp_at_tau"] == 0, f"Infeasible tau fail: {p8_inf}"
    # Within-mix r8 re-filter: one-sided mix at F_nseg >= 8 must be excluded from nseg_ge_8_pooled
    wm_dummy = {
        "m1": {"wm_pairs": [
            {"label": 1, "is_xtrk_or_dbl": True, "track_key": "m1::t0", "poly_on": 2, "snr_db": 10.0, "F_nseg": 10, "F_1mb2": 0.8, "F_1mb2_deb": 0.8, "F_1mhpl": 0.7, "G_rec_p12": 0.5},
            {"label": 0, "is_xtrk_or_dbl": True, "track_key": "m1::t0", "poly_on": 2, "snr_db": 10.0, "F_nseg": 5, "F_1mb2": 0.2, "F_1mb2_deb": 0.2, "F_1mhpl": 0.1, "G_rec_p12": 0.1},
        ]},
    }
    wm_chk = _score_within_mix_f1mb2(wm_dummy, ["m1"])
    assert wm_chk["nseg_ge_4_pooled"]["n_total"] == 2 and wm_chk["nseg_ge_8_pooled"]["n_total"] == 0
    print("[PASS 6] F_hpl/F_1mb2 (h=2/3, strict_bounds), Holm, P8 (tau=1.01 fallback), within-mix r8")

    # 7. Duration & onset-active collision strata (`+7` included)
    dummy_notes = [
        {"pitch_written": 48, "pitch_snd": 48, "onset_s": 0.0, "offset_s": 1.0, "sounding_class": "faithful_0", "track_anon": "t0"},
        {"pitch_written": 55, "pitch_snd": 55, "onset_s": 0.0, "offset_s": 0.08, "sounding_class": "faithful_0", "track_anon": "t1"},
    ]
    ann = _annotate_notes_col_dur(dummy_notes)
    assert "+7" in ann[0]["col_tags"] and "-7" in ann[1]["col_tags"]
    assert ann[0]["dur_bin"] == "gt_600" and ann[1]["dur_bin"] == "le_100"
    print("[PASS 7] Onset-active signed collision (+7/-7) & duration bins verified")

    # 8. Catalog count & S1-0-cal adapter shape check (metadata only, zero audio/board.json touch!)
    obs_g5s3 = load_mod("g05_s3_st", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
    par_full = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
    b1_m = par_full["b1"]
    b1_b = par_full["s3a"].MultiResParsevalBankS3(sr=44100)
    bcal = fe.PACSWF3CalBank(sr=44100, centers_hz=b1_m.S3_CENTERS, key_h_band=b1_b.key_h_band, n_cyc=10.0)
    fsc = bcal.extract_cluster(w_solo, cs, fe.signal_power_ref(w_solo))
    fsc_h = bcal.extract_cluster(0.5 * w_solo, cs, fe.signal_power_ref(0.5 * w_solo))
    fsc_2 = bcal.extract_cluster(2.0 * w_solo, cs, fe.signal_power_ref(2.0 * w_solo))
    fsc_sw = bcal.extract_cluster(w_solo[:, ::-1].copy(), cs, fe.signal_power_ref(w_solo))
    assert float(np.max(np.abs(fsc["tbcr_db"] - fsc_h["tbcr_db"]))) <= 1e-12
    assert float(np.max(np.abs(fsc["tbcr_db"] - fsc_2["tbcr_db"]))) <= 1e-12
    assert float(np.max(np.abs(fsc["tbcr_db"] - fsc_sw["tbcr_db"]))) <= 1e-12
    assert bool(fsc["h1_is_peak"][52 - 21]) is True
    assert bool(fsc["h1_is_peak"][53 - 21]) is False
    # Verify public-manifest-only catalog counts (42 prior + 18 G06 = 60 TB, 77 TA, 72 SW, 18 G01_SC = 227)
    s0_m = load_mod("s0_st", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
    mods_st = {
        "ev_g05": load_mod("ev5_st", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
        "ev_g04": load_mod("ev4_st", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
        "helpers": load_mod("g01_st", tracked["g01_adapter"], exp_shas["g01_adapter"]),
    }
    audit_st = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_st = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit_st["tracks"]}
    jobs_st, _, _ = _build_catalog_s1(br, br.parents[1], ev6, s0_m, mods_st, cls_st)
    assert len(jobs_st) == 227
    print("[PASS 8] PACSWF3CalBank c^0 exact, real h1_is_peak, & 227-item catalog verified (0 real audio, 0 board.json)")

    print(f"ALL 8/8 SELFTEST CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


# ---------------------------------------------------------------------------
# Main Execution (`S1a` / `S1b`)
# ---------------------------------------------------------------------------
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06-S1 upstream complex-stereo front-end & solver runner (dev ONLY).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=("s1a", "s1b"), default="s1a")
    ap.add_argument("--s1b-core", type=str, default="S1-C", choices=("S1-A", "S1-B", "S1-C", "S1-D", "S1-D19"))
    ap.add_argument("--s1b-mods", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G06_S1_upstream_rep/run_s1a")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worker-timeout-s", type=float, default=7200.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = args.out_dir.resolve()
    s1_dir_res = (br / "studies/G06_S1_upstream_rep").resolve()
    if s1_dir_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {s1_dir_res}")
    if "blind" in str(out_res).lower() or _PRIV_TOK in str(out_res).lower():
        raise ValueError("--out-dir cannot target a blind or private path!")

    s1b_mods = tuple(x.strip() for x in args.s1b_mods.split(",") if x.strip())
    for m in s1b_mods:
        if m not in ("B", "I", "C", "F", "E", "FE"):
            raise ValueError(f"Unknown --s1b-mods token: {m}")

    install_audit_guard("G06_S1_MAIN", allow_public_receipts=True, branch_prefix=str(br.resolve()))
    t_all = time.perf_counter()

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in exp_shas.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    board_p = root / "coordination/board.json"
    board_orig: Optional[bytes] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    out_res.mkdir(parents=True, exist_ok=True)
    prog_p = out_res / "progress.json"
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_s1m", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {
                    "agent": "gemini",
                    "task": f"eval_g06_{args.mode}",
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bd["active"]["cpu"] = dict(board_own_entry)

        sv = load_mod("g06_s1_solvers_m", tracked["g06_s1_solvers"], EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        s0_mod = load_mod("run_g06_s0_funnel_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        obs_g5s3 = load_mod("g05_s3_m", tracked["G05_S3"], exp_shas["G05_S3"])
        par = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
        ev6.build_and_assert_b3_cfgs(par["g04_s3"], s3_par)

        t_cal = time.perf_counter()
        cals_g3 = par["g03_s2"].build_calibrations(s3_par)
        cal48_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
        cal441_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par))
        cal_pack = {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
        print(f"[eval_g06_s1] Calibrations built in {time.perf_counter() - t_cal:.2f}s (0 real audio)", flush=True)

        mods = {
            "ev_g05": load_mod("ev_g05_s1m", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_g04": load_mod("ev_g04_s1m", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "helpers": load_mod("g01_ad_s1m", tracked["g01_adapter"], exp_shas["g01_adapter"]),
        }
        audit = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        jobs, meta, mpaths = _build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        seen_res_paths = {p.resolve() for p in tracked.values()}
        for k, mp_p in mpaths.items():
            rp = mp_p.resolve()
            if k not in tracked and rp not in seen_res_paths:
                tracked[k] = mp_p
                sha_pre[k] = sha256_file(mp_p)
                seen_res_paths.add(rp)

        jobs_sched = sorted(jobs, key=lambda d: (-float(d["est_cost"]), d["mix_id"]))
        nw = max(1, min(int(args.workers), len(jobs_sched)))
        print(f"[eval_g06_s1] mode={args.mode} items={len(jobs)} workers={nw} C_free={c_free_pre}GB", flush=True)

        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        for j in jobs_sched:
            wq.put(j)
        for _ in range(nw):
            wq.put(None)
        procs = [
            ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, args.mode, args.s1b_core, s1b_mods, wq, oq))
            for wid in range(nw)
        ]
        _write_progress_atomic(prog_p, "init", 0, len(jobs), nw, t_all, None)
        for p in procs:
            p.start()
        raw_res, inits, wt, w_blocked = _collect_stream(procs, oq, args.worker_timeout_s, len(jobs), prog_p, t_all)
        assert len(raw_res) == len(jobs) == 227, f"Incomplete coverage: {len(raw_res)}/227"
        print(f"[eval_g06_s1] workers done in {time.perf_counter() - t_all:.2f}s (init max={max(inits):.1f}s, w min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

        arm_names = list(sv.ALL_S1A_ARMS) + (["S1b-graft"] if args.mode == "s1b" else [])
        tb_mids = sorted(m for m, d in meta.items() if d["suite"].endswith("_TB"))
        prior_mids = [m for m in tb_mids if not m.startswith("G06_TB::")]
        g06_mids = [m for m in tb_mids if m.startswith("G06_TB::")]
        assert len(tb_mids) == 60 and len(prior_mids) == 42 and len(g06_mids) == 18

        # Score all arms
        tb_scores = {a: _score_tb_arm(a, raw_res, meta, tb_mids) for a in arm_names}
        ta_scores = {a: _score_ta_controls_arm(a, raw_res, meta) for a in arm_names}

        # Verify S1-R4-G measured_only == S1-A `0` diff across ALL 227 items
        max_g_diff = max(float(r["g_meas_max_diff"]) for r in raw_res.values())
        assert max_g_diff == 0.0, f"S1-R4-G measured_only diverged from S1-A: {max_g_diff}"

        # S1-0 parity check vs frozen G06-S0 anchor (`12,265 / 10,386 / 18,977`, `0.4620 / 0.4552`)
        s0_got = tb_scores["S1-0"]["prior_42"]
        s0_parity = {
            "anchor": S0_PARITY_ANCHOR,
            "got": {k: s0_got[k] for k in ("tp", "fp", "fn", "macro_f1", "micro_f1", "micro_r", "micro_p")},
            "exact_counts": (s0_got["tp"] == S0_PARITY_ANCHOR["tp"] and s0_got["fp"] == S0_PARITY_ANCHOR["fp"] and s0_got["fn"] == S0_PARITY_ANCHOR["fn"]),
            "exact_4dp": (s0_got["macro_f1"] == S0_PARITY_ANCHOR["macro_f1"] and s0_got["micro_f1"] == S0_PARITY_ANCHOR["micro_f1"]),
        }

        def _strip_priv(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        # Paired stats vs S1-0 (with Holm-adjusted p1 across the 12 non-baseline S1a measured_only arms, unrounded p1)
        paired_vs_s10: Dict[str, Any] = {}
        raw_p1_all: Dict[str, Optional[float]] = {}
        base_map = tb_scores["S1-0"]["_f1_raw_map"]
        base_tp_all = tb_scores["S1-0"]["all_60"]["tp"]
        base_tp_g06 = tb_scores["S1-0"]["g06_18"]["tp"]
        base_tp_pri = tb_scores["S1-0"]["prior_42"]["tp"]
        base_pred_all = tb_scores["S1-0"]["all_60"]["n_pred"]
        base_fn_all = tb_scores["S1-0"]["all_60"]["fn"]
        base_fp_all = tb_scores["S1-0"]["all_60"]["fp"]
        base_mr_raw = base_tp_all / (base_tp_all + base_fn_all) if (base_tp_all + base_fn_all) > 0 else 0.0
        base_mp_raw = base_tp_all / (base_tp_all + base_fp_all) if (base_tp_all + base_fp_all) > 0 else 0.0
        for a in arm_names:
            if a in ("S1-0", "S1-R4-G"):
                continue
            amap = tb_scores[a]["_f1_raw_map"]
            d_all = np.array([amap[m] - base_map[m] for m in tb_mids], dtype=np.float64)
            d_pri = np.array([amap[m] - base_map[m] for m in prior_mids], dtype=np.float64)
            d_g06 = np.array([amap[m] - base_map[m] for m in g06_mids], dtype=np.float64)
            st_all = _paired_summary(d_all, seed=BOOT_SEED + 1)
            st_pri = _paired_summary(d_pri, seed=BOOT_SEED + 2)
            st_g06 = _paired_summary(d_g06, seed=BOOT_SEED + 3)
            if a != "S1b-graft":
                raw_p1_all[a] = st_all["_p1_t_raw"]
            atp = tb_scores[a]["all_60"]["tp"]
            afp = tb_scores[a]["all_60"]["fp"]
            afn = tb_scores[a]["all_60"]["fn"]
            amr_raw = atp / (atp + afn) if (atp + afn) > 0 else 0.0
            amp_raw = atp / (atp + afp) if (atp + afp) > 0 else 0.0
            paired_vs_s10[a] = {
                "all_60": {
                    **_strip_priv(st_all),
                    "total_tp_delta": int(atp - base_tp_all),
                    "total_pred_delta": int(tb_scores[a]["all_60"]["n_pred"] - base_pred_all),
                    "delta_micro_r": round(amr_raw - base_mr_raw, 4),
                    "delta_micro_p": round(amp_raw - base_mp_raw, 4),
                },
                "prior_42": {**_strip_priv(st_pri), "total_tp_delta": int(tb_scores[a]["prior_42"]["tp"] - base_tp_pri)},
                "g06_18": {**_strip_priv(st_g06), "total_tp_delta": int(tb_scores[a]["g06_18"]["tp"] - base_tp_g06)},
            }
        holm_p1 = _holm_adjust(raw_p1_all)
        holm_family_m = len(raw_p1_all)
        for a in paired_vs_s10:
            paired_vs_s10[a]["all_60"]["p1_t_holm"] = holm_p1.get(a)
            paired_vs_s10[a]["all_60"]["holm_family_m"] = holm_family_m if a in holm_p1 else None

        # Key head-to-head paired contrasts: S1-R4-* vs S1-A, S1-C vs S1-A, S1-D19 vs S1-D (+ S1b-graft vs core)
        contrasts: Dict[str, Any] = {}
        contrast_pairs = [(r, "S1-A") for r in sv.LOCAL_R4_ARMS] + [("S1-C", "S1-A"), ("S1-D19", "S1-D")]
        if args.mode == "s1b":
            contrast_pairs.append(("S1b-graft", args.s1b_core))
        for ca, rb in contrast_pairs:
            d_all = np.array([tb_scores[ca]["_f1_raw_map"][m] - tb_scores[rb]["_f1_raw_map"][m] for m in tb_mids], dtype=np.float64)
            contrasts[f"{ca}_minus_{rb}"] = {
                **_strip_priv(_paired_summary(d_all, seed=BOOT_SEED + 10)),
                "total_tp_delta": int(tb_scores[ca]["all_60"]["tp"] - tb_scores[rb]["all_60"]["tp"]),
            }

        # Prior_42 & g06_18 upper_shadow / none recall (for D-G06S1-P1(c))
        prior_col_rec: Dict[str, Dict[str, Any]] = {}
        g06_col_rec: Dict[str, Dict[str, Any]] = {}
        for a in ("S1-0",) + sv.CORE_S1A_ARMS:
            sub_p = _score_tb_arm(a, raw_res, meta, prior_mids)
            prior_col_rec[a] = {
                "upper_shadow": sub_p["collision"]["upper_shadow"],
                "none": sub_p["collision"]["none"],
                "lower_only": sub_p["collision"]["lower_only"],
            }
            sub_g = _score_tb_arm(a, raw_res, meta, g06_mids)
            g06_col_rec[a] = {
                "upper_shadow": sub_g["collision"]["upper_shadow"],
                "none": sub_g["collision"]["none"],
                "lower_only": sub_g["collision"]["lower_only"],
            }

        # R0_01/02 `0.5x/2.0x` gain invariance + L <-> R swap invariance (incl. S1-R4-G_inferred)
        r0_inv: Dict[str, Any] = {}
        k01, k02 = "G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate"
        if k01 in raw_res and k02 in raw_res and raw_res[k01]["full_scores"] and raw_res[k02]["full_scores"]:
            for a in arm_names:
                s1 = np.asarray(raw_res[k01]["full_scores"][a], dtype=np.float64)
                s2 = np.asarray(raw_res[k02]["full_scores"][a], dtype=np.float64)
                pdiff = sum(1 for x, y in zip(raw_res[k01]["pred"][a], raw_res[k02]["pred"][a]) if set(x) != set(y))
                r0_inv[a] = {"max_abs_delta": float(np.max(np.abs(s1 - s2))) if s1.size else 0.0, "n_frame_set_diffs": int(pdiff)}
            gm1 = raw_res[k01]["full_scores"].get("S1-R4-G_inferred", {})
            gm2 = raw_res[k02]["full_scores"].get("S1-R4-G_inferred", {})
            if set(gm1) != set(gm2):
                r0_inv["S1-R4-G_inferred"] = {"max_abs_delta": 1e9, "n_key_diffs": len(set(gm1) ^ set(gm2))}
            else:
                r0_inv["S1-R4-G_inferred"] = {"max_abs_delta": max((abs(float(gm1[k]) - float(gm2[k])) for k in gm1), default=0.0), "n_key_diffs": 0}
        swap_inv: Dict[str, float] = {a: 0.0 for a in arm_names if a != "S1-0"}
        swap_inv["S1-R4-G_inferred"] = 0.0
        for k in SWAP_AUDIT_KEYS:
            if k in raw_res:
                for a, dv in raw_res[k].get("swap_diffs", {}).items():
                    swap_inv[a] = max(swap_inv.get(a, 0.0), float(dv))

        # Within-mix `2*f0` `F_1mb2` / `F_1mb2_deb` vs `G_recurrence`
        wm_f = _score_within_mix_f1mb2(raw_res, tb_mids)

        # Principle 8 `S1-R4-G` prior_42-locked calibration & GT-free cut-out (exclude only true sub-A0 shadows!)
        prior_inf_all = [r for m in prior_mids for r in raw_res[m]["g_inf_rows"]]
        g06_inf_all = [r for m in g06_mids for r in raw_res[m]["g_inf_rows"]]
        prior_inf = [r for r in prior_inf_all if not bool(r.get("is_sub_a0_shadow", False))]
        g06_inf = [r for r in g06_inf_all if not bool(r.get("is_sub_a0_shadow", False))]
        n_sub_a0_sh_excl = int(sum(1 for r in prior_inf_all + g06_inf_all if bool(r.get("is_sub_a0_shadow", False))))
        n_sub_a0_unm_inf = int(sum(1 for r in prior_inf + g06_inf if int(r["pitch_midi"]) < MIDI_LO_88))
        ctrl_inf: List[Dict[str, Any]] = []
        ctrl_frames = 0
        for eid in ALL_OVT_CTRL_6:
            mk = f"G06_TA::{eid}"
            if mk in raw_res:
                ctrl_inf.extend(r for r in raw_res[mk]["g_inf_rows"] if not bool(r.get("is_sub_a0_shadow", False)))
                ctrl_frames += len(meta[mk]["clusters"])
        sil_inf: List[Dict[str, Any]] = []
        for mk, rr in raw_res.items():
            if mk.startswith("G06_TA::") and meta[mk]["eid"].startswith(SILENCE_CTRL_2_PREF):
                sil_inf.extend(rr.get("g_rest_inf_rows", []))
                if len(meta[mk]["notes"]) == 0:
                    sil_inf.extend(rr.get("g_inf_rows", []))
        m3_m9_inf_counts: Dict[str, int] = {}
        for mk, rr in sorted(raw_res.items()):
            if mk.startswith("G06_TA::") and meta[mk]["eid"].startswith(("M3_05", "M9_05", "M9_06")):
                m3_m9_inf_counts[meta[mk]["eid"]] = len(rr.get("g_inf_rows", []))
        meas_counts = {
            m: (tb_scores["S1-A"]["per_mix"][m]["tp"], tb_scores["S1-A"]["per_mix"][m]["fp"], tb_scores["S1-A"]["per_mix"][m]["fn"])
            for m in tb_mids
        }
        p8_out = sv.calibrate_prior42_and_cutout(prior_inf, g06_inf, ctrl_inf, ctrl_frames, sil_inf, meas_counts)
        p8_out["g_rest_inf_cnt_total"] = int(sum(int(r["g_rest_inf_cnt"]) for r in raw_res.values()))
        p8_out["n_sub_a0_shadow_excluded"] = n_sub_a0_sh_excl
        p8_out["n_sub_a0_unmatched_fp"] = n_sub_a0_unm_inf
        p8_out["m3_05_m9_05_06_inf_counts"] = m3_m9_inf_counts
        p8_out["measured_only_max_diff_vs_s1a"] = max_g_diff

        # Promotion gate objective check (`§6`)
        s10_bloom = ta_scores["S1-0"]["max_m806_m912"]
        s10_m910 = ta_scores["S1-0"]["m9_10_p12_19_24"]
        gate_check: Dict[str, Any] = {}
        for a in paired_vs_s10:
            tc = ta_scores[a]
            ps = paired_vs_s10[a]
            g1 = bool(ps["all_60"]["mean"] is not None and ps["all_60"]["mean"] >= 0.0250 and ps["all_60"]["p1_t"] is not None and ps["all_60"]["p1_t"] < 0.05)
            g1_030 = bool(ps["all_60"]["mean"] is not None and ps["all_60"]["mean"] >= 0.0300 and ps["all_60"]["p1_t"] is not None and ps["all_60"]["p1_t"] < 0.05)
            g2 = bool(ps["g06_18"]["mean"] is not None and ps["g06_18"]["mean"] > 0.0)
            g3 = bool(ps["all_60"]["total_tp_delta"] > 0 and ps["all_60"]["delta_micro_r"] > 0.0)
            g4 = bool(tc["r0_03_04_rest_fp"] == 0 and tc["oct_ctrl_3_frames"] == 0 and tc["g01_sync_ctrl"]["fp_cnt_18"] <= 1)
            g5_bloom = bool(tc["max_m806_m912"] <= s10_bloom and tc["m9_10_p12_19_24"] <= s10_m910)
            g5_r0 = bool(a in r0_inv and float(r0_inv[a]["max_abs_delta"]) <= 1e-12)
            g5_sw = bool(a == "S1-0" or float(swap_inv.get(a, 1.0)) <= 1e-12)
            g5 = bool(g5_bloom and g5_r0 and g5_sw)
            gate_check[a] = {
                "g1_all60": g1, "g1_strict_030": g1_030, "g2_g06_gt0": g2, "g3_tp_gt0": g3,
                "g4_safety": g4, "g5_bloom": g5_bloom, "g5_r0_inv": g5_r0, "g5_swap_inv": g5_sw,
                "g5_all": g5, "all_pass": bool(g1 and g2 and g3 and g4 and g5),
            }

        # POST SHA-256 verification
        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert _AUDIT_STATE["blocked"] == 0 and w_blocked == 0, f"Blocked audit events: main={_AUDIT_STATE['blocked']} w={w_blocked}"
        assert not (br / "studies/G06_S1_upstream_rep/__pycache__").exists(), "__pycache__ created during run!"

        # Strip internal `_f1_raw_map` & aggregate diagnostics (incl. abstained oracle rate, M9_05..09, SW by wet_db)
        arms_clean = {a: {k: v for k, v in tb_scores[a].items() if k != "_f1_raw_map"} for a in arm_names}
        abstained_tot: Dict[str, Any] = {}
        for tag in ("F", "E", "FE"):
            na = int(sum(int(r["abstained_cnt"][tag]) for r in raw_res.values()))
            ta = int(sum(int(r["abstained_tp"][tag]) for r in raw_res.values()))
            ntb = int(sum(int(raw_res[m]["abstained_cnt"][tag]) for m in tb_mids))
            ttb = int(sum(int(raw_res[m]["abstained_tp"][tag]) for m in tb_mids))
            abstained_tot[tag] = {
                "all_n": na, "all_tp": ta, "all_oracle_rate": round(ta / max(na, 1), 4) if na > 0 else None,
                "tb_n": ntb, "tb_tp": ttb, "tb_oracle_rate": round(ttb / max(ntb, 1), 4) if ntb > 0 else None,
            }
        sw_by_wet: Dict[str, Dict[str, List[int]]] = {}
        for mk, rr in sorted(raw_res.items()):
            if meta[mk]["suite"] == "G06_SW":
                wlbl = str(meta[mk].get("wet_db", "unknown"))
                wm = sw_by_wet.setdefault(wlbl, {a: [0, 0] for a in arm_names})
                for a in arm_names:
                    wm[a][0] += int(rr["rest_fp"][a])
                    wm[a][1] += int(rr["rest_tot"])
        roe_agg = {
            "n_obs": int(sum(int(r["r_oe_stats"]["n_obs"]) for r in raw_res.values())),
            "n_unobs": int(sum(int(r["r_oe_stats"]["n_unobs"]) for r in raw_res.values())),
            "min_valid_m": min((int(r["r_oe_stats"]["min_valid_m"]) for r in raw_res.values() if r["r_oe_stats"]["n_obs"] > 0), default=0),
        }
        skip_tot = {sk: int(sum(int(bool(r["skip_flags"][sk])) for r in raw_res.values())) for sk in ("empty_wav", "wav_too_short", "zero_energy")}

        payload: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "mode": args.mode,
            "s1b_cfg": {"core": args.s1b_core, "mods": list(s1b_mods)} if args.mode == "s1b" else None,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2),
            "workers": nw,
            "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
            "n_items_scheduled": len(jobs),
            "n_items_completed": len(raw_res),
            "n_tb_prior": 42, "n_tb_g06": 18, "n_tb_all": 60,
            "n_ta_g06": 77, "n_sw_g06": 72, "n_g01_sc": 18,
            "skip_counts": skip_tot,
            "main_blocked": int(_AUDIT_STATE["blocked"]),
            "worker_blocked": int(w_blocked),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "sha_pre_eq_post": True,
            "n_shas_verified": len(sha_post),
            "shas_verified": sha_post,
            "s1_0_parity_vs_g06_s0": s0_parity,
            "arms_run": arm_names,
            "holm_family_m": holm_family_m,
            "sole_official_champion": "arm5_g04_s3b_b2_b1_d15",
            "r0_scale_invariance": r0_inv,
            "lr_swap_invariance": swap_inv,
            "r_oe_nyquist_stats": roe_agg,
            "abstained_totals": abstained_tot,
            "g06_sw_rest_fp_by_wet_db": sw_by_wet,
            "m9_08_unison_diag": raw_res.get("G06_TA::M9_08_unison_crossing_2trk", {}).get("unison_by_cl", []),
            "tb_by_arm": arms_clean,
            "ta_controls_by_arm": ta_scores,
            "paired_vs_s1_0": paired_vs_s10,
            "paired_contrasts": contrasts,
            "prior_42_col_recall_core": prior_col_rec,
            "g06_18_col_recall_core": g06_col_rec,
            "within_mix_2f0_f1mb2": wm_f,
            "principle8_s1_r4_g": p8_out,
            "promotion_gate_check": gate_check,
        }
        assert _check_nonfinite(payload) == 0, "Non-finite value in payload!"
        payload["nonfinite_count"] = 0

        res_p = out_res / f"g06_{args.mode}_results.json"
        res_sha = write_json_lf(res_p, payload)
        # Compact prediction dump for independent audit/re-scoring (strictly sanitized IDs)
        pred_dump = {m: raw_res[m]["pred"] for m in sorted(raw_res)}
        pred_p = out_res / f"g06_{args.mode}_predictions.json"
        pred_sha = write_json_lf(pred_p, pred_dump)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        print(f"[SAVED] {pred_p} ({pred_p.stat().st_size} B, sha={pred_sha})", flush=True)
        print(f"[SUMMARY] S1-0 parity exact_counts={s0_parity['exact_counts']} exact_4dp={s0_parity['exact_4dp']} (got={s0_parity['got']})", flush=True)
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
                busy_exc = getattr(bmod, "Busy", RuntimeError)
                try:
                    with bmod.lock("board", 8):
                        cur = json.loads(board_p.read_text(encoding="utf-8"))
                        if cur.get("active", {}).get("cpu") == board_own_entry:
                            cur["active"].pop("cpu", None)
                            if board_orig is not None and cur == json.loads(board_orig.decode("utf-8")):
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_s1_", suffix=".tmp")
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
                                        os.unlink(tmp_name)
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
