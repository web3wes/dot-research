#!/usr/bin/env python3
"""Research Methodology v11 — E6 Two-Phase Boundary, Seal & Prediction Ledger Checker.

Zero external dependencies (Python 3.9+ stdlib only).
Checks:
  1. Exactly one `<!-- E6_PHASE2_BOUNDARY -->` marker in protocols & reports.
  2. Neutral Phase 1 text strictly above the boundary (flags verdicts, approval counts,
     unanimous claims, or prediction grades leaking above the boundary).
  3. Cryptographic Phase 1 SHA-256 seal helper for `DIRECTOR_LOG.md`.
  4. Strict separation of `scientific` vs `custody` prediction subsets in JSON ledgers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

E6_BOUNDARY = "<!-- E6_PHASE2_BOUNDARY -->"

PRE_BOUNDARY_FORBIDDEN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("approval_verdict", r"\b(?:UNANIMOUS|APPROVE|APPROVED|CUSTODY\s+CLEAR)\b"),
    ("panel_count", r"\b[3-9]\s*/\s*[3-9]\s+(?:specialists?|panel|auditors?|approve|blockers?)\b"),
    ("zero_blockers", r"\b0\s+blockers\b"),
    ("prediction_grade", r"\b(?:HIT\s*[·/]\s*PARTIAL|FALSIFIED)\b"),
    ("board_seq_ref", r"(?<![A-Za-z0-9_])#[0-9]{3,}\b"),
)


def check_e6_document(text: str, check_neutral_pre_boundary: bool = True) -> Dict[str, Any]:
    """Validate `E6` boundary uniqueness and pre-boundary neutrality."""
    lines = text.splitlines()
    boundary_lines = [idx + 1 for idx, ln in enumerate(lines) if E6_BOUNDARY in ln]
    errors: List[str] = []
    if len(boundary_lines) != 1:
        errors.append(
            f"Expected exactly 1 `{E6_BOUNDARY}` marker, found {len(boundary_lines)} at lines {boundary_lines}"
        )
    pre_hits: List[Dict[str, Any]] = []
    if len(boundary_lines) == 1 and check_neutral_pre_boundary:
        b_idx = boundary_lines[0] - 1
        pre_lines = lines[:b_idx]
        for ln_no, ln in enumerate(pre_lines, start=1):
            # Ignore explanatory template guidance lines explicitly naming what is forbidden.
            if "Zero team verdicts" in ln or "Strictly Above" in ln:
                continue
            for label, pat in PRE_BOUNDARY_FORBIDDEN_PATTERNS:
                m = re.search(pat, ln, flags=re.IGNORECASE)
                if m:
                    pre_hits.append(
                        {"kind": label, "line": ln_no, "match": m.group(0), "snippet": ln.strip()[:120]}
                    )
        if pre_hits:
            errors.append(f"Found {len(pre_hits)} pre-boundary neutrality violation(s)")

    return {
        "ok": len(errors) == 0,
        "boundary_lines": boundary_lines,
        "pre_boundary_violations": pre_hits,
        "errors": errors,
    }


def seal_file_phase1(path: Path) -> Dict[str, Any]:
    """Compute exact bytes, line count, LF check, and SHA-256 seal of a log file."""
    p = Path(path)
    raw = p.read_bytes()
    return {
        "path": str(p),
        "bytes": len(raw),
        "lines": raw.count(b"\n"),
        "cr_count": raw.count(b"\r"),
        "trailing_lf": raw.endswith(b"\n"),
        "phase1_sha256": hashlib.sha256(raw).hexdigest(),
    }


def validate_predictions_ledger(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate strict separation of `scientific` vs `custody` predictions and summarize tallies."""
    errors: List[str] = []
    if data.get("report_subsets_strictly_separate") is not True:
        errors.append("`report_subsets_strictly_separate` must be explicitly `true`")

    sci = data.get("scientific")
    cust = data.get("custody")
    if not isinstance(sci, list) or len(sci) == 0:
        errors.append("`scientific` must be a non-empty list")
        sci = []
    if not isinstance(cust, list) or len(cust) == 0:
        errors.append("`custody` must be a non-empty list")
        cust = []

    seen_ids = set()
    valid_grades = {None, "HIT", "PARTIAL", "FALSIFIED"}

    def _tally(items: List[Dict[str, Any]], subset: str) -> Dict[str, int]:
        counts = {"HIT": 0, "PARTIAL": 0, "FALSIFIED": 0, "PENDING": 0}
        for it in items:
            pid = it.get("id")
            if not pid or not isinstance(pid, str):
                errors.append(f"{subset} prediction missing string `id`")
                continue
            if pid in seen_ids:
                errors.append(f"Duplicate prediction id across subsets: {pid}")
            seen_ids.add(pid)
            for req in ("author", "metric_path", "hit_rule", "falsified_rule"):
                if not it.get(req):
                    errors.append(f"{pid}: missing required field `{req}`")
            grade = it.get("grade")
            if grade not in valid_grades:
                errors.append(f"{pid}: invalid grade {grade!r}")
            elif subset == "custody" and grade == "PARTIAL":
                errors.append(f"{pid}: binary custody check cannot receive grade `PARTIAL`")
            elif grade is None:
                counts["PENDING"] += 1
            else:
                counts[grade] += 1
        return counts

    sci_counts = _tally(sci, "scientific")
    cust_counts = _tally(cust, "custody")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "scientific_total": len(sci),
        "scientific_counts": sci_counts,
        "custody_total": len(cust),
        "custody_counts": cust_counts,
    }


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Research Methodology v11 E6 & Prediction Ledger Checker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("check-doc", help="Check E6 boundary and pre-boundary neutrality")
    p_doc.add_argument("file")
    p_doc.add_argument("--allow-pre-hits", action="store_true")

    p_seal = sub.add_parser("seal", help="Compute exact Phase 1 SHA-256 seal for DIRECTOR_LOG.md")
    p_seal.add_argument("file")

    p_pred = sub.add_parser("check-predictions", help="Validate scientific vs custody prediction JSON")
    p_pred.add_argument("file")

    args = ap.parse_args(argv)
    if args.cmd == "check-doc":
        res = check_e6_document(
            Path(args.file).read_text(encoding="utf-8"),
            check_neutral_pre_boundary=not args.allow_pre_hits,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 2
    if args.cmd == "seal":
        res = seal_file_phase1(Path(args.file))
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "check-predictions":
        data = json.loads(Path(args.file).read_text(encoding="utf-8"))
        res = validate_predictions_ledger(data)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 2
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
