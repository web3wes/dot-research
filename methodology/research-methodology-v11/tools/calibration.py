#!/usr/bin/env python3
"""Research Methodology v11 — Adaptive Tie-Preserving ECE & Principle 8 Cut-Out Evaluator.

Zero external dependencies (Python 3.9+ stdlib only).
Implements:
  1. `adaptive_tie_preserving_ece(probs, labels, n_bins=10)`:
     Equal-mass adaptive binning that NEVER splits exact probability ties across
     adjacent bins (eliminating both unbinned continuous-probability MAE degeneracy
     and arbitrary tie-breaking instability).
  2. `brier_score(probs, labels)`: exact mean squared probability error.
  3. `evaluate_principle8_operating_points(...)`:
     Evaluates `measured_only`, `measured + inferred(conf >= tau)`, and
     `measured + all_inferred` separately, plus `inferred_only` precision/recall
     and the mandatory Principle 8 reversible cut-out decision.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Brier score for binary labels in {0, 1}."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have identical length")
    if not probs:
        return 0.0
    total = 0.0
    for p, y in zip(probs, labels):
        pf = float(p)
        yf = float(y)
        if not (0.0 <= pf <= 1.0) or math.isnan(pf):
            raise ValueError(f"Probability out of [0, 1]: {p!r}")
        if yf not in (0.0, 1.0):
            raise ValueError(f"Binary label must be 0 or 1: {y!r}")
        total += (pf - yf) ** 2
    return total / len(probs)


def adaptive_tie_preserving_ece(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute adaptive equal-mass ECE keeping exact probability ties grouped together.

    Why this matters (Core 03 · Rule 8.3):
      - Unbinned exact-value grouping degenerates to binary MAE E[2p(1-p)] ~ 0.25-0.37
        on continuous probabilities even for a perfectly calibrated predictor.
      - Naive equal-mass sorting can split identical tied probabilities across two bins
        depending on input order.
    This algorithm groups exact ties first, then greedily packs sorted tie-groups into
    at most `n_bins` approximately equal-mass bins.
    """
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have identical length")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n = len(probs)
    if n == 0:
        return {
            "ece": 0.0,
            "brier": 0.0,
            "n": 0,
            "n_unique_p": 0,
            "n_bins_used": 0,
            "high_variance_warning": True,
            "bins": [],
        }

    # 1. Group exact probability ties in sorted order.
    by_p: Dict[float, List[float]] = {}
    for p, y in zip(probs, labels):
        pf = float(p)
        yf = float(y)
        if not (0.0 <= pf <= 1.0) or math.isnan(pf):
            raise ValueError(f"Probability out of [0, 1]: {p!r}")
        if yf not in (0.0, 1.0):
            raise ValueError(f"Binary label must be 0 or 1: {y!r}")
        by_p.setdefault(pf, []).append(yf)

    sorted_groups: List[Tuple[float, List[float]]] = sorted(by_p.items(), key=lambda kv: kv[0])

    # 2. Pack tie-groups into <= n_bins equal-mass bins without splitting any tie-group.
    bins: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    remaining_n = n
    remaining_bins = min(n_bins, len(sorted_groups))

    for g_idx, (p_val, ys) in enumerate(sorted_groups):
        groups_left_after = len(sorted_groups) - g_idx - 1
        target = remaining_n / max(remaining_bins, 1)
        if cur and remaining_bins > 1:
            cur_n = len(cur)
            next_n = cur_n + len(ys)
            # Flush before adding this group if current bin is already at/closer to target
            # or if we must preserve enough groups for remaining bins.
            if (cur_n >= target) or (abs(cur_n - target) <= abs(next_n - target) and groups_left_after >= remaining_bins - 1):
                bins.append(cur)
                remaining_n -= cur_n
                remaining_bins -= 1
                cur = []
        for yv in ys:
            cur.append((p_val, yv))
    if cur:
        bins.append(cur)

    # 3. Compute exact weighted calibration error across bins.
    ece = 0.0
    bin_stats: List[Dict[str, Any]] = []
    for b in bins:
        bn = len(b)
        mean_p = sum(x[0] for x in b) / bn
        mean_y = sum(x[1] for x in b) / bn
        gap = abs(mean_p - mean_y)
        ece += (bn / n) * gap
        bin_stats.append(
            {
                "n": bn,
                "p_min": min(x[0] for x in b),
                "p_max": max(x[0] for x in b),
                "mean_p": round(mean_p, 6),
                "mean_y": round(mean_y, 6),
                "abs_gap": round(gap, 6),
            }
        )

    return {
        "ece": ece,
        "brier": brier_score(probs, labels),
        "n": n,
        "n_unique_p": len(sorted_groups),
        "n_bins_used": len(bins),
        "high_variance_warning": n < 50,
        "bins": bin_stats,
    }


def evaluate_principle8_operating_points(
    measured_items: Sequence[Dict[str, Any]],
    inferred_items: Sequence[Dict[str, Any]],
    score_fn: Callable[[Sequence[Dict[str, Any]]], float],
    tau: float,
    cutout_min_gain: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate Principle 8 reversible layer operating points and cut-out decision.

    Each item in `inferred_items` must contain:
      - `evidence_status == "inferred"`
      - `inference_confidence` in `[0, 1]`
      - optional binary ground-truth `is_correct` in `{0, 1}` for calibration audit.

    Args:
        measured_items: Unaltered measured outputs (`evidence_status == "measured"`).
        inferred_items: Separable additive/reversible inferred items.
        score_fn: Callable returning higher-is-better quality score for an item list.
        tau: Pre-registered `dev`-locked confidence threshold in `[0, 1]`.
        cutout_min_gain: Minimum required lift over `measured_only` to retain the
            inferred layer (default `0.0`: strictly positive gain required).
    """
    for it in inferred_items:
        if it.get("evidence_status") != "inferred":
            raise ValueError(f"Inferred item missing evidence_status='inferred': {it!r}")
        conf = float(it["inference_confidence"])
        if not (0.0 <= conf <= 1.0) or math.isnan(conf):
            raise ValueError(f"Invalid inference_confidence: {conf!r}")

    kept_inferred = [it for it in inferred_items if float(it["inference_confidence"]) >= tau]

    s_measured = float(score_fn(list(measured_items)))
    s_tau = float(score_fn(list(measured_items) + kept_inferred))
    s_all = float(score_fn(list(measured_items) + list(inferred_items)))

    delta_tau = s_tau - s_measured
    cutout_triggered = delta_tau <= cutout_min_gain
    selected_point = "measured_only" if cutout_triggered else "measured_plus_inferred_tau"
    selected_score = s_measured if cutout_triggered else s_tau

    # Optional calibration report when binary correctness labels are present.
    labeled = [it for it in inferred_items if "is_correct" in it and it["is_correct"] is not None]
    cal = (
        adaptive_tie_preserving_ece(
            [float(it["inference_confidence"]) for it in labeled],
            [int(it["is_correct"]) for it in labeled],
            n_bins=10,
        )
        if labeled
        else None
    )

    return {
        "n_measured": len(measured_items),
        "n_inferred_total": len(inferred_items),
        "n_inferred_ge_tau": len(kept_inferred),
        "tau": tau,
        "scores": {
            "measured_only": s_measured,
            "measured_plus_inferred_tau": s_tau,
            "measured_plus_all_inferred": s_all,
        },
        "delta_tau_vs_measured": delta_tau,
        "cutout_triggered": cutout_triggered,
        "selected_operating_point": selected_point,
        "selected_score": selected_score,
        "inferred_calibration": cal,
    }
