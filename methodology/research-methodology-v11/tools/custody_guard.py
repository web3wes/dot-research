#!/usr/bin/env python3
"""Research Methodology v11 — Runtime Blind-Custody Guard, SHA Locker & Leak Scanner.

Zero external dependencies (Python 3.9+ stdlib only).
Provides:
  1. `install_audit_hook(...)`: installs a live `sys.addaudithook` blocking access
     to forbidden directories, files, or tokens across filesystem & process APIs.
  2. `sha256_file(...)` & `verify_sha_map(...)`: exact byte-level SHA-256 verification.
  3. `scan_text_for_leaks(...)`: zero-leak scanner for public reports/code/JSON.
  4. `write_pre_grade_seal(...)` & `write_retirement_receipt(...)`: cryptographic
     pre-grade seal and permanent one-shot (0 -> 1) blind split retirement receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

FS_AUDIT_EVENTS = frozenset(
    {
        "open",
        "os.listdir",
        "os.scandir",
        "os.stat",
        "os.lstat",
        "os.access",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.replace",
        "os.mkdir",
        "os.makedirs",
        "os.rmdir",
        "os.chdir",
        "os.chmod",
        "os.truncate",
        "os.utime",
        "os.symlink",
        "os.link",
        "pathlib.Path.glob",
        "glob.glob",
        "shutil.copyfile",
        "shutil.rmtree",
        "shutil.move",
    }
)


def sha256_file(path: Path) -> str:
    """Compute lowercase 64-hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha_map(expected: Dict[str, Tuple[Path, str]]) -> Dict[str, Any]:
    """Verify every `(label -> (path, expected_sha256))` entry against disk."""
    mismatches: Dict[str, Dict[str, str]] = {}
    verified: Dict[str, str] = {}
    for label, (p, exp) in expected.items():
        path = Path(p)
        if not path.is_file():
            mismatches[label] = {"path": str(path), "expected": exp, "actual": "<MISSING>"}
            continue
        act = sha256_file(path)
        verified[label] = act
        if act.lower() != exp.lower():
            mismatches[label] = {"path": str(path), "expected": exp, "actual": act}
    return {
        "all_exact": len(mismatches) == 0,
        "n_checked": len(expected),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "verified": verified,
    }


def _norm_path_str(val: Any) -> Optional[str]:
    if isinstance(val, (str, bytes, os.PathLike)):
        try:
            s = os.fsdecode(val)
        except Exception:
            return None
        return s.replace("\\", "/").lower()
    return None


class AuditHookState:
    """Mutable state exposed for unit/selftest verification of blocked attempts."""

    def __init__(self) -> None:
        self.blocked_count: int = 0
        self.blocked_events: List[Dict[str, str]] = []
        self.active: bool = True


def install_audit_hook(
    forbidden_substrings: Sequence[str],
    allowed_suffixes: Sequence[str] = (),
    block_subprocesses: bool = False,
) -> AuditHookState:
    """Install a runtime `sys.addaudithook` blocking forbidden paths and tokens.

    Args:
        forbidden_substrings: Case-insensitive path substrings that must raise
            `PermissionError` whenever touched by filesystem audit events.
        allowed_suffixes: Optional exact path suffixes explicitly permitted
            (for example, a public blind seal receipt JSON).
        block_subprocesses: If True, also blocks `subprocess.Popen` and `os.system`.
    """
    forb = tuple(s.replace("\\", "/").lower() for s in forbidden_substrings if s)
    allow = tuple(s.replace("\\", "/").lower() for s in allowed_suffixes if s)
    state = AuditHookState()

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if not state.active:
            return
        if block_subprocesses and event in ("subprocess.Popen", "os.system"):
            state.blocked_count += 1
            state.blocked_events.append({"event": event, "target": str(args[:1])})
            raise PermissionError(f"[custody_guard] Blocked process launch event: {event}")
        if event not in FS_AUDIT_EVENTS:
            return
        for arg in args[:2]:
            norm = _norm_path_str(arg)
            if not norm:
                continue
            if any(norm.endswith(suf) for suf in allow):
                continue
            for tok in forb:
                if tok in norm:
                    state.blocked_count += 1
                    state.blocked_events.append({"event": event, "target": norm, "token": tok})
                    raise PermissionError(
                        f"[custody_guard] Blocked forbidden path access ({event}): matched {tok!r}"
                    )

    sys.addaudithook(_hook)
    return state


def scan_text_for_leaks(
    text: str,
    forbidden_tokens: Sequence[str],
    secret_patterns: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Scan a string for forbidden custody tokens or credential patterns."""
    hits: List[Dict[str, Any]] = []
    lower = text.lower()
    for tok in forbidden_tokens:
        tl = tok.lower()
        if tl and tl in lower:
            idx = lower.find(tl)
            line_no = text.count("\n", 0, idx) + 1
            hits.append({"kind": "forbidden_token", "token": tok, "line": line_no})
    default_secrets = (
        r"gho_[A-Za-z0-9_]{10,}",
        r"ghp_[A-Za-z0-9_]{10,}",
        r"github_pat_[A-Za-z0-9_]{10,}",
        r"sk-[A-Za-z0-9]{20,}",
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY",
    )
    for pat in (secret_patterns if secret_patterns is not None else default_secrets):
        for m in re.finditer(pat, text):
            line_no = text.count("\n", 0, m.start()) + 1
            hits.append({"kind": "secret_pattern", "match_prefix": m.group(0)[:10], "line": line_no})
    return hits


def write_pre_grade_seal(
    out_path: Path,
    split_id: str,
    runner_path: Path,
    predictions_path: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write cryptographic pre-grade seal strictly BEFORE opening blind targets."""
    payload: Dict[str, Any] = {
        "schema": "research_methodology_v11_pre_grade_seal",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_id": split_id,
        "targets_opened": False,
        "runner_path": str(runner_path),
        "runner_sha256": sha256_file(runner_path),
        "predictions_path": str(predictions_path),
        "predictions_bytes": Path(predictions_path).stat().st_size,
        "predictions_sha256": sha256_file(predictions_path),
    }
    if extra:
        payload["extra"] = extra
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return payload


def write_retirement_receipt(
    out_path: Path,
    split_id: str,
    pre_grade_seal_path: Path,
    results_path: Path,
    recount_mismatches: int = 0,
    retries: int = 0,
) -> Dict[str, Any]:
    """Write permanent one-shot (0 -> 1) blind split retirement receipt."""
    if recount_mismatches != 0:
        raise ValueError(f"Cannot retire cleanly with recount_mismatches={recount_mismatches}")
    if retries != 0:
        raise ValueError(f"One-shot blind retirement requires retries==0, got {retries}")
    payload: Dict[str, Any] = {
        "schema": "research_methodology_v11_retirement_receipt",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_id": split_id,
        "status": "PERMANENTLY_RETIRED",
        "opened": 1,
        "permanently_retired": True,
        "retries": 0,
        "recount_mismatches": 0,
        "pre_grade_seal_sha256": sha256_file(pre_grade_seal_path),
        "results_sha256": sha256_file(results_path),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return payload


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Research Methodology v11 Custody Guard CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_hash = sub.add_parser("hash", help="Print SHA-256, bytes, and line count for files")
    p_hash.add_argument("files", nargs="+")

    p_scan = sub.add_parser("scan", help="Scan files for forbidden tokens or secrets")
    p_scan.add_argument("--forbid", action="append", default=[], help="Forbidden substring (repeatable)")
    p_scan.add_argument("files", nargs="+")

    args = ap.parse_args(argv)
    if args.cmd == "hash":
        for f in args.files:
            p = Path(f)
            raw = p.read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            cr = raw.count(b"\r")
            lines = raw.count(b"\n")
            print(f"{h}  bytes={len(raw)} lines={lines} cr={cr}  {p}")
        return 0
    if args.cmd == "scan":
        total_hits = 0
        for f in args.files:
            p = Path(f)
            hits = scan_text_for_leaks(p.read_text(encoding="utf-8", errors="replace"), args.forbid)
            if hits:
                total_hits += len(hits)
                print(f"[LEAK] {p}: {json.dumps(hits)}")
            else:
                print(f"[CLEAN] {p}")
        return 0 if total_hits == 0 else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
