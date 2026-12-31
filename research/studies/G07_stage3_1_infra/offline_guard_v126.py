#!/usr/bin/env python3
"""Hardened Reusable `D-E125-4` / `D-E126-7` Offline Audit-Guard Module (`Stage 3.1+`).

Installed at module top strictly BEFORE study imports (`F8` / `D-E126-7`):
- Sets `sys.dont_write_bytecode = True`.
- Normalizes paths via `os.path.realpath()` before matching forbidden tokens.
- Blocks ALL `G01..G06` dev/blind/study receipts, private dirs, external benchmark banks,
  `AB-Lab/`, and `immutable_export/`.
- Hooks both read (`open`, `os.listdir`, `os.scandir`) and mutating/exec events
  (`os.remove`, `os.unlink`, `os.rename`, `os.replace`, `subprocess.Popen`).
- Provides pre- and post-run cryptographic `verify_frozen_b4()` self-certification.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_BRANCH_DIR = _STUDIES.parent
_ROOT_DIR = _BRANCH_DIR.parent.parent

_FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "sl" + "akh",
    ".s" + "fz",
    "sound" + "fonts",
    "general_sep" + "arator_bank",
    "expan" + "sion_bank",
    "custodian_" + "private",
    "blind_" + "eval_g0",
    "blind_" + "eval_g07",
    "g07_" + "blind",
    "tier_a_" + "blind",
    "tier_b_" + "blind",
    "blind_" + "test",
    "blind_" + "v",
    "tier_a_" + "dev",
    "tier_b_" + "dev",
    "bench" + "marks/g0",
    "bench" + "marks\\g0",
    "bench" + "marks",
    "g06_" + "f010",
    "g05_s3_" + "clustering_rep",
    "f009_" + "report",
    "run_h1_" + "v74",
    "ab-" + "lab",
    "immutable_" + "export",
)

EXPECTED_FROZEN_B4_PINS: Dict[str, Tuple[Path, str]] = {
    "h1_v7_model.py": (_STUDIES / "G06_H1_v7_real_stems_universal" / "h1_v7_model.py", "41ab21a3"),
    "h1_v74_decoder.py": (_STUDIES / "G06_H1_v74_pareto_reconcile" / "h1_v74_decoder.py", "a7dfc73d"),
    "h1_v74_d256_best.pt": (_STUDIES / "G06_H1_v74_pareto_reconcile" / "h1_v74_d256_best.pt", "eb40b75e"),
}

_GUARD_INSTALLED = False
_ALLOW_SUBPROCESS = False
_ACTIVE_FORBIDDEN: List[str] = [t.replace("\\", "/") for t in _FORBIDDEN_TOKENS]


def _norm_path_str(p: Any) -> str:
    raw = str(p)
    try:
        resolved = os.path.realpath(raw)
    except Exception:
        resolved = raw
    return (raw + "|" + resolved).lower().replace("\\", "/")


def install_guard_v126(
    *,
    allow_subprocess: bool = False,
    extra_forbidden_tokens: Sequence[str] = (),
) -> None:
    """Install hardened `D-E126-7` audit hook at module top before study imports."""
    global _GUARD_INSTALLED, _ALLOW_SUBPROCESS
    sys.dont_write_bytecode = True
    for tok in extra_forbidden_tokens:
        nt = str(tok).lower().replace("\\", "/")
        if nt and nt not in _ACTIVE_FORBIDDEN:
            _ACTIVE_FORBIDDEN.append(nt)
    if _GUARD_INSTALLED:
        if not allow_subprocess:
            _ALLOW_SUBPROCESS = False
        return
    _ALLOW_SUBPROCESS = bool(allow_subprocess)

    def _hook(event: str, args: Any) -> None:
        if event in ("subprocess.Popen", "os.system"):
            if not _ALLOW_SUBPROCESS:
                raise PermissionError(f"[GUARD-V126] blocked {event}: {args}")
            return
        if event in ("open", "os.listdir", "os.scandir", "os.remove", "os.unlink", "os.rename", "os.replace"):
            check_args = args[:2] if event in ("os.rename", "os.replace") else args[:1]
            for a in check_args:
                if isinstance(a, (str, os.PathLike)):
                    s = _norm_path_str(a)
                    for tok in _ACTIVE_FORBIDDEN:
                        if tok in s:
                            raise PermissionError(f"[GUARD-V126] blocked {event} on forbidden target: {a}")

    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_b4() -> Dict[str, str]:
    """Verify byte-frozen official champion B4 pins (run both pre- and post-execution)."""
    out: Dict[str, str] = {}
    for name, (path, pref) in EXPECTED_FROZEN_B4_PINS.items():
        dig = sha256_file(path)
        assert dig.startswith(pref), f"[GUARD-V126] Frozen B4 pin mismatch on {name}: got {dig[:8]} expected {pref}"
        out[name] = dig
    return out
