#!/usr/bin/env python3
"""Canonical Counterfactual Ownership Probe & Differentiable Ownership Loss (`ownership_probe.py`).

Implements two complementary counterfactual ownership primitives cleanly inside
`soul-midi-pipeline/general_separator`:
  1. `compute_counterfactual_response` & `run_blind_ownership_audit`:
     Measures whether removing/attenuating a source (or estimated slot) ONLY
     changes that slot's output without spilling into competing tracks or REST.
     Provides both supervised ground-truth evaluation (paired tests / Track 1
     ground-truth benchmark) and reference-free blind self-edit probing on real songs.
  2. `counterfactual_edit_loss` & `make_event_attenuation_edit`:
     Differentiable PyTorch counterfactual ownership loss (`Δ_est` vs `expected_Δ`)
     operating on single-note / inter-onset event edits OR full-source removals
     for Track 2 Bridge-Flow training.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

MODEL_FS = 44100


def _energy_f64(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(arr * arr))


def _db10(x: float) -> float:
    return float(10.0 * math.log10(max(1e-15, float(x))))


def compute_counterfactual_response(
    original: Dict[str, np.ndarray],
    changed: Dict[str, np.ndarray],
    owner: str,
    removed: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Measure normalized own-slot error + cross-slot spill when `removed` is subtracted from the mix."""
    denom = _energy_f64(removed)
    if denom < 1e-12:
        return None
    diff: Dict[str, np.ndarray] = {}
    for k in original:
        a = np.asarray(original[k], dtype=np.float64)
        b = np.asarray(changed[k], dtype=np.float64)
        n = min(len(a), len(b), len(removed))
        diff[k] = a[:n] - b[:n]
    rem = np.asarray(removed, dtype=np.float64)[: len(next(iter(diff.values())))]
    spill = {k: round(_energy_f64(v) / denom, 5) for k, v in diff.items() if k != owner}
    own_err = _energy_f64(diff[owner] - rem) / denom
    total_diff = sum(diff.values())
    sum_err_db = _db10(_energy_f64(total_diff - rem) / denom)
    largest_comp = max(spill, key=spill.get) if spill else None
    return {
        "own_error": round(float(own_err), 5),
        "spill": spill,
        "spill_total": round(float(sum(spill.values())), 5),
        "largest_competitor": largest_comp,
        "ownership_loss": round(float(own_err + sum(spill.values())), 5),
        "sum_error_db": round(float(sum_err_db), 2),
    }


def run_blind_ownership_audit(
    model: Any,
    audio_st: np.ndarray,
    queries_st: Dict[str, np.ndarray],
    baseline_res: Dict[str, np.ndarray],
    *,
    attenuate: float = 0.5,
    window_s: float = 8.0,
    max_windows_per_slot: int = 4,
    sr: int = MODEL_FS,
    full_song: bool = False,
) -> Dict[str, Any]:
    """Reference-free blind self-edit stability probe across high-collision windows (or full song).

    Attenuates `attenuate * baseline[slot]` from the mixture while holding all queries fixed,
    re-runs joint separation, and measures how much energy erroneously moves in competing slots.
    Note: self-consistency only (a stable but fused estimate can still score low); always pair
    with dual-layer acoustic physics and ground-truth benchmarks.
    """
    n_total = len(audio_st)
    win_n = min(n_total, max(sr * 2, int(round(window_s * sr))))
    slot_names = [k for k in queries_st.keys() if k in baseline_res]
    sources_report: Dict[str, Any] = {}

    for k in slot_names:
        est_k = np.asarray(baseline_res[k], dtype=np.float32)
        if _energy_f64(est_k) < 1e-10:
            sources_report[k] = {"status": "silent_no_evidence"}
            continue

        if full_song or n_total <= win_n * max_windows_per_slot:
            removed = attenuate * est_k
            revised = model.separate_joint_numpy(audio_st - removed, queries_st)
            res_k = compute_counterfactual_response(baseline_res, revised, k, removed)
            if res_k is None:
                sources_report[k] = {"status": "silent_no_evidence"}
                continue
            # Also compute 5s worst window
            w5 = 5 * sr
            worst_t0, worst_score = 0.0, -1.0
            for st in range(0, n_total, w5):
                sl = slice(st, min(n_total, st + w5))
                e_seg = _energy_f64(removed[sl])
                if e_seg < 1e-12:
                    continue
                r_seg = compute_counterfactual_response(
                    {m: v[sl] for m, v in baseline_res.items()},
                    {m: v[sl] for m, v in revised.items()},
                    k,
                    removed[sl],
                )
                if r_seg and e_seg * r_seg["ownership_loss"] > worst_score:
                    worst_score = e_seg * r_seg["ownership_loss"]
                    worst_t0 = round(st / sr, 1)
            res_k["worst_start_s"] = worst_t0
            res_k["mode"] = "full_song"
            sources_report[k] = res_k
            continue

        # Fast mode: pick top `max_windows_per_slot` windows where slot k is genuinely active
        # (>=5% of its own peak window energy!) so near-silent windows never blow up 1/||removed||!
        step = win_n
        raw_wins: List[Tuple[float, int, int]] = []
        for st in range(0, max(1, n_total - win_n + 1), step):
            en = min(n_total, st + win_n)
            ek = _energy_f64(est_k[st:en])
            if ek >= 1e-8:
                raw_wins.append((ek, st, en))
        max_ek = max((w[0] for w in raw_wins), default=0.0)
        ek_floor = max(1e-7, 0.05 * max_ek)
        scored_wins: List[Tuple[float, int, int]] = []
        for ek, st, en in raw_wins:
            if ek < ek_floor:
                continue
            comp_e = sum(
                _energy_f64(baseline_res[m][st:en])
                for m in slot_names
                if m != k and m in baseline_res
            )
            # Prioritize windows where both slot k and competitors are simultaneously active
            overlap_score = math.sqrt(ek * max(comp_e, ek * 0.05))
            scored_wins.append((overlap_score, st, en))
        scored_wins.sort(key=lambda x: -x[0])
        chosen = scored_wins[: max(1, int(max_windows_per_slot))]

        win_reports: List[Dict[str, Any]] = []
        weighted_loss = 0.0
        weighted_own = 0.0
        weighted_spill = 0.0
        total_w = 0.0
        comp_spill_acc: Dict[str, float] = {}
        worst_t0, worst_val = 0.0, -1.0

        for _, st, en in chosen:
            seg_mix = audio_st[st:en]
            seg_base = {m: v[st:en] for m, v in baseline_res.items()}
            seg_rem = attenuate * est_k[st:en]
            seg_rev = model.separate_joint_numpy(seg_mix - seg_rem, queries_st)
            r_seg = compute_counterfactual_response(seg_base, seg_rev, k, seg_rem)
            if r_seg is None:
                continue
            ew = _energy_f64(seg_rem)
            weighted_loss += ew * r_seg["ownership_loss"]
            weighted_own += ew * r_seg["own_error"]
            weighted_spill += ew * r_seg["spill_total"]
            total_w += ew
            for ck, cv in r_seg["spill"].items():
                comp_spill_acc[ck] = comp_spill_acc.get(ck, 0.0) + ew * cv
            if ew * r_seg["ownership_loss"] > worst_val:
                worst_val = ew * r_seg["ownership_loss"]
                worst_t0 = round(st / sr, 1)
            win_reports.append({
                "start_s": round(st / sr, 1),
                "end_s": round(en / sr, 1),
                "ownership_loss": r_seg["ownership_loss"],
                "own_error": r_seg["own_error"],
                "spill_total": r_seg["spill_total"],
                "largest_competitor": r_seg["largest_competitor"],
            })

        if total_w <= 1e-12:
            sources_report[k] = {"status": "silent_no_evidence"}
            continue
        spill_avg = {ck: round(cv / total_w, 5) for ck, cv in comp_spill_acc.items()}
        largest_comp = max(spill_avg, key=spill_avg.get) if spill_avg else None
        sources_report[k] = {
            "mode": f"top_{len(win_reports)}_collision_windows_{window_s:.0f}s",
            "ownership_loss": round(weighted_loss / total_w, 5),
            "own_error": round(weighted_own / total_w, 5),
            "spill_total": round(weighted_spill / total_w, 5),
            "spill": spill_avg,
            "largest_competitor": largest_comp,
            "worst_start_s": worst_t0,
            "windows": win_reports,
        }

    review_order = sorted(
        (k for k, v in sources_report.items() if "ownership_loss" in v),
        key=lambda k: -float(sources_report[k]["ownership_loss"]),
    )
    mean_loss = (
        round(
            float(np.mean([sources_report[k]["ownership_loss"] for k in review_order])),
            5,
        )
        if review_order
        else None
    )
    return {
        "mode": "blind_self_edit_attenuation",
        "attenuate": float(attenuate),
        "purity_note": "self-consistency probe only; pair with dual_layer_purity_5s and ground-truth benchmarks",
        "mean_ownership_loss": mean_loss,
        "review_order": review_order,
        "sources": sources_report,
    }


def make_event_attenuation_edit(
    target_wav: torch.Tensor,
    onsets_s: Optional[Sequence[float]] = None,
    *,
    sr: int = MODEL_FS,
    attenuate_scale: float = 1.0,
    min_span_s: float = 0.18,
    max_span_s: float = 0.85,
) -> Tuple[torch.Tensor, bool]:
    """Build a smooth-ramped single-event or phrase-window counterfactual removal from `target_wav`.

    Args:
        target_wav: `[2, T]` stereo tensor for one active source inside a training crop.
        onsets_s: optional note onset times in seconds relative to crop start; if unavailable
            or empty, chooses the highest-energy transient window automatically.
    Returns:
        `(removed_wav, ok)` where `removed_wav` has shape `[2, T]`.
    """
    T = int(target_wav.shape[-1])
    total_pow = float(target_wav.float().square().sum().item())
    if total_pow < 1e-8 or T < int(0.2 * sr):
        return torch.zeros_like(target_wav), False

    lo, hi = 0, T
    used_onset = False
    if onsets_s:
        clean_onsets = sorted(set(float(t) for t in onsets_s if 0.0 <= float(t) < (T / sr) - 0.08))
        cand_spans: List[Tuple[float, int, int]] = []
        for idx, t0 in enumerate(clean_onsets):
            t1 = clean_onsets[idx + 1] if (idx + 1) < len(clean_onsets) else min(T / sr, t0 + 0.5)
            t1 = max(t0 + min_span_s, min(t1, t0 + max_span_s))
            s0 = max(0, int(round(t0 * sr)))
            s1 = min(T, int(round(t1 * sr)))
            if s1 - s0 >= int(0.08 * sr):
                p = float(target_wav[:, s0:s1].float().square().sum().item())
                if p > 1e-7:
                    cand_spans.append((p, s0, s1))
        if cand_spans:
            # Sample among energetic note spans so every batch hits varied events
            cand_spans.sort(key=lambda x: -x[0])
            top_k = cand_spans[: min(6, len(cand_spans))]
            pick = int(torch.randint(0, len(top_k), (1,)).item())
            _, lo, hi = top_k[pick]
            used_onset = True

    if not used_onset:
        # Energy-active random sub-window fallback (0.35s..0.90s)
        span_n = min(T, int(round(float(torch.empty(1).uniform_(0.35, 0.90).item()) * sr)))
        hop = max(1, span_n // 3)
        best_p, best_s = 0.0, 0
        cands: List[Tuple[float, int]] = []
        for st in range(0, max(1, T - span_n + 1), hop):
            p = float(target_wav[:, st : st + span_n].float().square().sum().item())
            if p > 1e-7:
                cands.append((p, st))
            if p > best_p:
                best_p, best_s = p, st
        if cands:
            cands.sort(key=lambda x: -x[0])
            top_c = cands[: min(4, len(cands))]
            _, lo = top_c[int(torch.randint(0, len(top_c), (1,)).item())]
            hi = min(T, lo + span_n)
        else:
            lo, hi = best_s, min(T, best_s + span_n)

    mask = target_wav.new_zeros(T)
    mask[lo:hi] = float(attenuate_scale)
    fade_n = min(int(round(0.006 * sr)), max(2, (hi - lo) // 4))
    if fade_n >= 2 and (hi - lo) > 2 * fade_n:
        ramp = torch.linspace(0.0, 1.0, fade_n, device=target_wav.device, dtype=target_wav.dtype)
        mask[lo : lo + fade_n] = ramp * float(attenuate_scale)
        mask[hi - fade_n : hi] = ramp.flip(0) * float(attenuate_scale)

    removed = target_wav * mask.unsqueeze(0)
    if float(removed.float().square().sum().item()) <= 1e-9:
        return torch.zeros_like(target_wav), False
    return removed, True


def counterfactual_edit_loss(
    est_full: torch.Tensor,
    est_edited: torch.Tensor,
    removed: torch.Tensor,
    owner_idx: torch.Tensor,
    *,
    spill_weight: float = 1.25,
    max_clamp: float = 4.0,
) -> torch.Tensor:
    """Differentiable counterfactual ownership loss across all slots (including REST).

    Args:
        est_full:   `[B, K_all, 2, T]` estimated stems on original mixture `X`.
        est_edited: `[B, K_all, 2, T]` estimated stems on counterfactual mixture `X - removed`.
        removed:    `[B, 2, T]` exact audio removed from slot `owner_idx[b]`.
        owner_idx:  `[B]` long tensor indexing the owning slot in `[0, K_all)`.
    Returns:
        Scalar tensor measuring normalized `(own_error + spill_weight * cross_slot_spill)`.
    """
    B, K_all, _, _ = est_full.shape
    delta = est_full.float() - est_edited.float()  # [B, K_all, 2, T]
    rem_f = removed.float()
    power = rem_f.square().sum(dim=(1, 2)).clamp_min(1e-7)  # [B]

    expected = torch.zeros_like(delta)
    batch_ar = torch.arange(B, device=delta.device)
    expected[batch_ar, owner_idx] = rem_f

    diff_sq = (delta - expected).square().sum(dim=(2, 3))  # [B, K_all]
    own_mask = torch.zeros((B, K_all), device=delta.device, dtype=delta.dtype)
    own_mask[batch_ar, owner_idx] = 1.0
    spill_mask = 1.0 - own_mask

    own_err = (diff_sq * own_mask).sum(dim=1) / power
    spill_err = (diff_sq * spill_mask).sum(dim=1) / power
    per_ex = (own_err + float(spill_weight) * spill_err).clamp_max(float(max_clamp))
    return per_ex.mean()


if __name__ == "__main__":
    # Fast self-test proving exact counterfactual metrics + finite PyTorch gradients
    rng = np.random.default_rng(7)
    T = 44100
    s0 = rng.standard_normal((T, 2)).astype(np.float32) * 0.1
    s1 = rng.standard_normal((T, 2)).astype(np.float32) * 0.1
    perfect = compute_counterfactual_response(
        {"a": s0, "b": s1}, {"a": s0 * 0.5, "b": s1}, "a", s0 * 0.5
    )
    leaky = compute_counterfactual_response(
        {"a": s0, "b": s1}, {"a": s0 * 0.7, "b": s1 - s0 * 0.2}, "a", s0 * 0.5
    )
    assert perfect is not None and perfect["ownership_loss"] < 1e-6
    assert leaky is not None and leaky["ownership_loss"] > 0.25 and leaky["largest_competitor"] == "b"

    x_full = torch.randn(2, 4, 2, 16000, requires_grad=True)
    x_edit = x_full.detach().clone().requires_grad_(True)
    rem = torch.randn(2, 2, 16000) * 0.1
    loss = counterfactual_edit_loss(x_full, x_edit, rem, torch.tensor([0, 1]))
    loss.backward()
    assert torch.isfinite(loss) and x_full.grad is not None and float(x_full.grad.norm()) > 0
    print(
        f"[OwnershipProbe Self-Test PASS] perfect_loss={perfect['ownership_loss']} "
        f"leaky_loss={leaky['ownership_loss']} grad_norm={float(x_full.grad.norm()):.4f}"
    )
