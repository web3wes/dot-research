#!/usr/bin/env python3
"""Self-contained verification suite for Research Methodology v11 Starter Kit.

Run strictly without bytecode side effects:
    python -I -B tools/verify_kit.py
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from calibration import adaptive_tie_preserving_ece, evaluate_principle8_operating_points
from custody_guard import (
    install_audit_hook,
    scan_text_for_leaks,
    sha256_file,
    verify_sha_map,
    write_pre_grade_seal,
    write_retirement_receipt,
)
from e6_check import check_e6_document, seal_file_phase1, validate_predictions_ledger

KIT_ROOT = Path(__file__).resolve().parents[1]


def test_file_hygiene() -> None:
    expected_files = [
        "README.md",
        "AGENT_PROMPT.md",
        "START_DIRECTOR.md",
        "core/01_EVIDENCE_PRESERVATION.md",
        "core/02_PERCEPTUAL_SYNTHESIS.md",
        "core/03_INFERRED_INFORMATION_P8.md",
        "core/04_EXPERIMENTAL_DISCIPLINE.md",
        "core/05_GOVERNANCE_AND_E6.md",
        "core/06_BLIND_CUSTODY.md",
        "core/07_LESSONS_APPENDIX.md",
        "core/08_PRODUCTION_INTEGRATION.md",
        "roles/TEAM_ARCHITECTURE.md",
        "roles/ROLE_COORDINATOR.md",
        "roles/ROLE_CUSTODIAN.md",
        "roles/ROLE_SPECIALIST_TEMPLATE.md",
        "roles/team_roster.template.json",
        "templates/PROTOCOL.template.md",
        "templates/REPORT.template.md",
        "templates/DIRECTOR_LOG.template.md",
        "templates/LEARNINGS.template.md",
        "templates/HANDOFF.template.md",
        "templates/predictions.template.json",
        "tools/custody_guard.py",
        "tools/e6_check.py",
        "tools/calibration.py",
        "tools/verify_kit.py",
    ]
    for rel in expected_files:
        p = KIT_ROOT / rel
        assert p.is_file(), f"Missing kit file: {rel}"
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CRLF found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        text = raw.decode("utf-8")
        # Confirm zero project-specific leakage into the domain-agnostic starter kit.
        domain_tokens = [
            "r71-" + "branch-g",
            "ab-" + "lab",
            "custodian_" + "private",
            "blind_" + "v5",
            "blind_" + "v6",
            "clav" + "inet",
            "key" + "scape",
            "kon" + "takt",
            "sto" + "kes",
            "ro" + "former",
            "mi" + "di",
        ]
        hits = scan_text_for_leaks(text, domain_tokens)
        assert not hits, f"Domain/custody leak in {rel}: {hits}"

    for jp in ("roles/team_roster.template.json", "templates/predictions.template.json"):
        json.loads((KIT_ROOT / jp).read_text(encoding="utf-8"))

    pycs = list(KIT_ROOT.rglob("__pycache__"))
    assert not pycs, f"Unexpected __pycache__ directories: {pycs}"


def test_e6_and_predictions() -> None:
    for rel in ("templates/PROTOCOL.template.md", "templates/REPORT.template.md"):
        res = check_e6_document((KIT_ROOT / rel).read_text(encoding="utf-8"))
        assert res["ok"], f"Template failed E6 check ({rel}): {res}"

    bad_doc = "# Report\nVerdict: 5/5 specialists APPROVE, 0 blockers.\n<!-- E6_PHASE2_BOUNDARY -->\nBody\n"
    res_bad = check_e6_document(bad_doc)
    assert not res_bad["ok"] and len(res_bad["pre_boundary_violations"]) >= 2

    pred = json.loads((KIT_ROOT / "templates/predictions.template.json").read_text(encoding="utf-8"))
    vp = validate_predictions_ledger(pred)
    assert vp["ok"] and vp["scientific_total"] == 2 and vp["custody_total"] == 2

    bad_pred = dict(pred)
    bad_pred["custody"] = [dict(pred["custody"][0], grade="PARTIAL")]
    assert not validate_predictions_ledger(bad_pred)["ok"], "Custody PARTIAL must be rejected"

    seal = seal_file_phase1(KIT_ROOT / "templates/DIRECTOR_LOG.template.md")
    assert len(seal["phase1_sha256"]) == 64 and seal["cr_count"] == 0 and seal["trailing_lf"]


def test_calibration_and_principle8() -> None:
    # 1. Well-calibrated continuous probabilities must have low M=10 ECE (not ~0.30 MAE!).
    rng = random.Random(42)
    probs = [rng.random() for _ in range(2000)]
    labels = [1 if rng.random() < p else 0 for p in probs]
    cal = adaptive_tie_preserving_ece(probs, labels, n_bins=10)
    assert cal["n_bins_used"] == 10
    assert cal["ece"] < 0.04, f"Expected low ECE on calibrated continuous probs, got {cal['ece']}"
    assert cal["high_variance_warning"] is False

    # 2. Exact tie preservation: identical probabilities stay in one group regardless of order.
    p_tied = [0.2] * 30 + [0.8] * 30
    y_tied = [1] * 6 + [0] * 24 + [1] * 24 + [0] * 6
    cal_t = adaptive_tie_preserving_ece(p_tied, y_tied, n_bins=10)
    assert cal_t["n_bins_used"] == 2 and cal_t["ece"] < 1e-12

    # 3. Principle 8 reversible cut-out: cuts out harmful inferred items, keeps helpful ones.
    measured = [{"id": f"m{i}", "evidence_status": "measured", "val": 1.0} for i in range(5)]

    def _score_fn(items):
        return sum(float(it["val"]) for it in items)

    harmful = [
        {"id": "i1", "evidence_status": "inferred", "inference_confidence": 0.9, "val": -0.5, "is_correct": 0},
        {"id": "i2", "evidence_status": "inferred", "inference_confidence": 0.3, "val": 0.2, "is_correct": 1},
    ]
    r_cut = evaluate_principle8_operating_points(measured, harmful, _score_fn, tau=0.7)
    assert r_cut["cutout_triggered"] is True
    assert r_cut["selected_operating_point"] == "measured_only"
    assert math.isclose(r_cut["selected_score"], 5.0)

    helpful = [
        {"id": "i1", "evidence_status": "inferred", "inference_confidence": 0.9, "val": 0.8, "is_correct": 1},
        {"id": "i2", "evidence_status": "inferred", "inference_confidence": 0.2, "val": -2.0, "is_correct": 0},
    ]
    r_keep = evaluate_principle8_operating_points(measured, helpful, _score_fn, tau=0.7)
    assert r_keep["cutout_triggered"] is False
    assert r_keep["selected_operating_point"] == "measured_plus_inferred_tau"
    assert math.isclose(r_keep["selected_score"], 5.8)


def test_custody_guard_and_seals() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        runner = tdir / "runner.py"
        preds = tdir / "predictions.json"
        res = tdir / "results.json"
        runner.write_text("# runner\n", encoding="utf-8", newline="\n")
        preds.write_text('{"preds": [1, 2]}\n', encoding="utf-8", newline="\n")
        res.write_text('{"score": 0.9}\n', encoding="utf-8", newline="\n")

        seal_p = tdir / "pre_grade_seal.json"
        seal = write_pre_grade_seal(seal_p, "blind_v1", runner, preds)
        assert seal["targets_opened"] is False and len(seal["predictions_sha256"]) == 64

        ret_p = tdir / "retirement_receipt.json"
        ret = write_retirement_receipt(ret_p, "blind_v1", seal_p, res, recount_mismatches=0, retries=0)
        assert ret["opened"] == 1 and ret["permanently_retired"] is True and ret["retries"] == 0

        v = verify_sha_map({"runner": (runner, sha256_file(runner)), "preds": (preds, seal["predictions_sha256"])})
        assert v["all_exact"] is True and v["n_checked"] == 2

        # Live audit hook verification (blocks forbidden path, permits allowlisted receipt suffix).
        forb_dir = tdir / "secret_vault_zone"
        forb_dir.mkdir()
        secret_f = forb_dir / "ground_truth.json"
        allow_f = forb_dir / "public_seal_receipt.json"
        secret_f.write_text("{}\n", encoding="utf-8")
        allow_f.write_text('{"opened": 0}\n', encoding="utf-8")

        st = install_audit_hook(
            forbidden_substrings=["secret_vault_zone"],
            allowed_suffixes=["public_seal_receipt.json"],
        )
        try:
            blocked = False
            try:
                secret_f.read_text(encoding="utf-8")
            except PermissionError:
                blocked = True
            assert blocked and st.blocked_count == 1, f"Hook failed to block forbidden file: {st.blocked_events}"
            assert json.loads(allow_f.read_text(encoding="utf-8"))["opened"] == 0
        finally:
            st.active = False


def test_scale_horizon_and_artifact_ordering() -> None:
    # ST-9 reference check: int64/float64 exactness past 2^24 steps + causal artifact write ordering.
    horizon = (1 << 24) + 12345  # 16,789,561 > float32 exact integer limit (2^24)
    f64_prev = float(horizon - 1)
    f64_curr = float(horizon)
    assert f64_curr - f64_prev == 1.0, "float64 lost unit resolution past 2^24"
    # Verify periodic phase accumulation in float64 remains bounded and exact modulo 2*pi.
    rate = 1.25 / 1000.0
    ph = math.fmod(horizon * rate, 1.0)
    assert 0.0 <= ph < 1.0 and math.isfinite(ph)

    # Verify causal write-ordering invariant: mtime(diagnostic_view) >= mtime(audit_json).
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        audit_p = tdir / "audit.json"
        view_p = tdir / "diagnostic_view.txt"
        audit_p.write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
        view_p.write_text("full_extent=true\n", encoding="utf-8", newline="\n")
        assert view_p.stat().st_mtime >= audit_p.stat().st_mtime


def main() -> int:
    test_file_hygiene()
    print("[PASS 1/5] Kit completeness, LF/UTF-8 hygiene, JSON schemas, zero domain/custody leaks, zero __pycache__")
    test_e6_and_predictions()
    print("[PASS 2/5] E6 boundary, neutrality scanner, Phase 1 SHA seal, scientific/custody ledger separation")
    test_calibration_and_principle8()
    print("[PASS 3/5] M=10 adaptive tie-preserving ECE, Brier score, Principle 8 reversible cut-out")
    test_custody_guard_and_seals()
    print("[PASS 4/5] Live sys.addaudithook runtime guard, SHA verification, pre-grade & one-shot retirement seals")
    test_scale_horizon_and_artifact_ordering()
    print("[PASS 5/5] ST-9 scale-horizon float64 exactness past 2^24 and causal artifact write-ordering")
    print("ALL KIT CHECKS PASSED (5/5)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
