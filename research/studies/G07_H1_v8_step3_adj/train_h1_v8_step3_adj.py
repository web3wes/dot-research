#!/usr/bin/env python3
"""`Stage 3.2B-adj` Single-Shot Bounded Frozen-Core Trainer (`studies/G07_H1_v8_step3_adj/`).

Strictly compliant with Director Entry 129 (`D-E129-1..D-E129-8`):
- Installs hardened `[C-S32B-N1]` dynamic custody guard (`install_stage3_2b_adj_train_guard()`) at module top
  strictly BEFORE downstream imports.
- Verifies frozen `B4` triplet (`41ab21a3 / a7dfc73d / eb40b75e`) AND frozen `Stage 3.2A` core anchor
  (`h1_v8b_adj_best.pt`, `88ed40ae...`) pre- and post-training.
- Supports `--preflight-only` to persist `STAGE3_2B_ADJ_RUN_CONFIG.json` AND `grad_norm_receipt_pre_step1.json`
  (`10`-step pre-flight verifying balanced per-head gradient norms & `0` dead parameters) strictly BEFORE step 1.
- Applies independent per-head `clip_grad_norm_(max_norm=2.0)` across `5` disjoint parameter groups
  (`timbre`, `adv`, `ins`, `bus`, `vel`), eliminating `v1.0`'s `0.0432x` FX/GRL gradient starvation.
- Selects `h1_v8_step3_adj_best.pt` strictly via within-train patch/piece-disjoint `VS8B` (`0` eval-bank peeking).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ["STAGE3_2B_ADJ_TRAIN_GUARD"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
for _d in (_THIS_DIR, _S31_DIR, _S32B_V10_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126
import step3_adj_data_lab as s3d

# Hard-install Stage 3.2B-adj training custody guard strictly BEFORE remaining imports (`D-E129-3`)!
s3d.install_stage3_2b_adj_train_guard()

import numpy as np
import torch
import torch.nn.functional as F

from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    EXPECTED_STAGE3_2A_CORE_SHA_PREFIX,
    INSERT_FX_CLASSES,
    SR_DEFAULT,
    sha256_file_step3,
)
from h1_v8_step3_adj_heads import (
    StereoHarmNetV8Step3Adj,
    run_step3_adj_model_selftest,
)


def _supcon_loss(embs: torch.Tensor, labels: Sequence[str], tau: float = 0.10) -> torch.Tensor:
    n = int(embs.shape[0])
    if n < 2:
        return torch.zeros((), device=embs.device)
    sim = torch.matmul(embs, embs.t()) / float(tau)
    eye = torch.eye(n, device=embs.device, dtype=torch.bool)
    sim_masked = sim.masked_fill(eye, -1e9)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    losses: List[torch.Tensor] = []
    for i in range(n):
        pos_idx = [j for j in range(n) if j != i and labels[j] == labels[i]]
        if pos_idx:
            losses.append(-torch.mean(log_prob[i, pos_idx]))
    if not losses:
        return torch.zeros((), device=embs.device)
    return torch.mean(torch.stack(losses))


def _pearson_r_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p_c = pred - torch.mean(pred)
    t_c = target - torch.mean(target)
    num = torch.sum(p_c * t_c)
    den = torch.sqrt(torch.sum(p_c * p_c) * torch.sum(t_c * t_c) + 1e-8)
    return num / (den + 1e-8)


def _iter_bundles_batched(
    model: StereoHarmNetV8Step3Adj,
    items: Sequence[Any],
    device: torch.device,
    max_batch: int = 4,
):
    by_len: Dict[int, List[int]] = {}
    for idx, it in enumerate(items):
        by_len.setdefault(int(it["wav"].shape[0]), []).append(idx)
    for _, idxs in by_len.items():
        for start in range(0, len(idxs), max_batch):
            chunk = idxs[start : start + max_batch]
            if len(chunk) == 1:
                i0 = chunk[0]
                wt = torch.from_numpy(items[i0]["wav"]).to(device, non_blocking=True)
                b = model.extract_frozen_core_frame_bundle(wt)
                yield items[i0], b
                del wt, b
            else:
                wb = np.stack([items[i]["wav"] for i in chunk], axis=0)
                wt = torch.from_numpy(wb).to(device, non_blocking=True)
                bb = model.extract_frozen_core_frame_bundle(wt)
                for k, i0 in enumerate(chunk):
                    yield items[i0], {key: val[k] for key, val in bb.items()}
                del wt, bb


def _sample_step_items_det(
    lab: s3d.Stage32BAdjTrainingDataLab,
    step_seed: int,
    groups_per_step: int,
) -> List[Dict[str, Any]]:
    rng_s = np.random.default_rng(step_seed)
    items: List[Dict[str, Any]] = []
    for _ in range(groups_per_step):
        items.extend(lab.sample_training_batch_items(rng_s, n_views_per_step=4, is_vs8b=False))
    return items


def _compute_step_losses(
    model: StereoHarmNetV8Step3Adj,
    step_items: Sequence[Dict[str, Any]],
    device: torch.device,
    grl_lambda: float,
    rng_drop: np.random.Generator,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute all `Stage 3.2B-adj` multi-head losses cleanly (shared by pre-flight receipt & main training!)."""
    all_timbre_embs: List[torch.Tensor] = []
    all_timbre_uids: List[str] = []
    all_timbre_fxkeys: List[Tuple[int, int]] = []
    all_ins_embs: List[torch.Tensor] = []
    all_ins_labels: List[str] = []
    all_ins_mix_ids: List[int] = []
    all_ins_cls_ids: List[int] = []
    all_bus_embs: List[torch.Tensor] = []
    all_bus_labels: List[str] = []

    l_fx_ins_ce_by_c: Dict[int, List[torch.Tensor]] = {}
    l_fx_ins_reg_terms: List[torch.Tensor] = []
    l_fx_bus_ce_by_c: Dict[int, List[torch.Tensor]] = {}
    l_fx_bus_reg_terms: List[torch.Tensor] = []
    l_grl_terms: List[torch.Tensor] = []
    l_vel_terms: List[torch.Tensor] = []
    l_breg_terms: List[torch.Tensor] = []
    l_flat_prior_terms: List[torch.Tensor] = []
    l_clip_dyn_terms: List[torch.Tensor] = []
    l_ins_ortho_terms: List[torch.Tensor] = []
    l_bus_cons_terms: List[torch.Tensor] = []

    mix_counter = 0
    for it, bundle in _iter_bundles_batched(model, step_items, device, max_batch=4):
        mix_counter += 1
        trk_notes_list = [tr["notes"] for tr in it["tracks"]]
        # `25%` clip-global bus scalar dropout during training -> forces genuine track-local bus inference (`C3`)!
        drop_bus_glob = bool(float(rng_drop.random()) < 0.25)
        out = model.forward_step3_on_tracks(
            bundle, trk_notes_list, grl_lambda=grl_lambda, ablate_bus_global=drop_bus_glob,
        )
        if len(out["e_timbre_dry"]) != len(it["tracks"]):
            continue

        bm = it["bus_meta"]
        bus_idx_i = int(bm["bus_idx"])
        bus_idx_t = torch.tensor(bus_idx_i, device=device, dtype=torch.long)
        bus_rt60_t = torch.tensor(float(bm["bus_rt60_s"]) / 2.5, device=device, dtype=torch.float32)
        bus_comp_t = torch.tensor(float(bm["bus_comp_active"]), device=device, dtype=torch.float32)
        bus_wet_t = torch.tensor(float(bm["bus_wet_active"]), device=device, dtype=torch.float32)
        is_clean_null = (it["view_kind"] == "clean_bright_null")
        null_w = 1.35 if is_clean_null else 1.0
        fx_sup = bool(it.get("fx_supervise", True))

        dry_bus_embs_in_mix: List[torch.Tensor] = []
        dry_ins_in_mix: List[Tuple[int, torch.Tensor]] = []

        for ti, tr in enumerate(it["tracks"]):
            et = out["e_timbre_dry"][ti]
            ei = out["e_fx_insert"][ti]
            eb = out["e_fx_bus"][ti]
            uid = str(tr["uid"])
            ins_idx = int(tr["insert_idx"])
            fx_key = (ins_idx, bus_idx_i)

            if uid != "maestro_piano_real":
                all_timbre_embs.append(et)
                all_timbre_uids.append(uid)
                all_timbre_fxkeys.append(fx_key)

            if bool(tr["intrinsic_dry"]) and fx_sup:
                ins_idx_t = torch.tensor(ins_idx, device=device, dtype=torch.long)
                drv_t = torch.tensor(float(tr["drive_db"]) / 24.0, device=device, dtype=torch.float32)
                mod_t = torch.tensor(float(tr["mod_depth"]), device=device, dtype=torch.float32)

                l_i_ce = 1.85 * null_w * F.cross_entropy(out["insert_fam_logits"][ti].unsqueeze(0), ins_idx_t.unsqueeze(0))
                l_fx_ins_ce_by_c.setdefault(ins_idx, []).append(l_i_ce)
                l_fx_ins_reg_terms.append(
                    1.60 * F.smooth_l1_loss(out["insert_drive_norm"][ti].squeeze(-1), drv_t)
                    + 0.70 * F.smooth_l1_loss(out["insert_mod_pred"][ti].squeeze(-1), mod_t)
                )
                all_ins_embs.append(ei)
                all_ins_labels.append(f"ins_{ins_idx}")
                all_ins_mix_ids.append(mix_counter)
                all_ins_cls_ids.append(ins_idx)
                dry_ins_in_mix.append((ins_idx, ei))

                if not (bool(it["is_k1_solo"]) and ins_idx == 4 and bus_idx_i == 0):
                    l_b_ce = 1.85 * null_w * F.cross_entropy(out["bus_fam_logits"][ti].unsqueeze(0), bus_idx_t.unsqueeze(0))
                    l_fx_bus_ce_by_c.setdefault(bus_idx_i, []).append(l_b_ce)
                    l_fx_bus_reg_terms.append(
                        1.70 * F.smooth_l1_loss(out["bus_rt60_norm"][ti].squeeze(-1), bus_rt60_t)
                        + 1.35 * F.binary_cross_entropy_with_logits(out["bus_comp_logit"][ti].squeeze(-1), bus_comp_t)
                        + 1.15 * null_w * F.binary_cross_entropy_with_logits(out["bus_wet_logit"][ti].squeeze(-1), bus_wet_t)
                    )
                    all_bus_embs.append(eb)
                    all_bus_labels.append(f"bus_{bus_idx_i}")
                    dry_bus_embs_in_mix.append(eb)

                # Un-starved GRL FX-invariance adversary from `e_timbre_dry_64`
                adv = out["adv_out"][ti]
                if adv:
                    l_g = (
                        F.cross_entropy(adv["insert_logits"].unsqueeze(0), ins_idx_t.unsqueeze(0))
                        + F.cross_entropy(adv["bus_logits"].unsqueeze(0), bus_idx_t.unsqueeze(0))
                        + 1.50 * F.smooth_l1_loss(adv["rt60_norm"], bus_rt60_t)
                        + 1.50 * F.smooth_l1_loss(adv["drive_norm"], drv_t)
                    )
                    l_grl_terms.append(l_g)

            # Dual-Factor Abstention (`C6`):
            # Factor 1 (`timbre_flat_prior`): `1.0` = inherently flat patch, `0.0` = responsive (dynamic OR const_vel96!)
            gt_flat = torch.tensor(0.0 if bool(tr["vel_identifiable"]) else 1.0, device=device)
            w_flat = 2.2 if (not bool(tr["vel_identifiable"])) else (2.0 if bool(tr["is_constant_vel"]) else 1.0)
            l_flat_prior_terms.append(w_flat * F.binary_cross_entropy_with_logits(out["vel_flat_prior_logits"][ti].squeeze(-1), gt_flat))

            # Factor 2 (`clip_dyn_excitation`): `1.0` = clip exhibits real dynamic spread, `0.0` = flat or constant_vel
            gt_dyn = torch.tensor(1.0 if bool(tr.get("has_clip_dyn_var", False)) else 0.0, device=device)
            l_clip_dyn_terms.append(F.binary_cross_entropy_with_logits(out["vel_clip_dyn_logits"][ti].squeeze(-1), gt_dyn))

            # Within-track velocity & explicit `b_reg(pitch, e_t)` register-debiasing loss!
            if bool(tr["vel_identifiable"]) and len(tr["notes"]) >= 4:
                v_pr = out["vel_rel_preds"][ti]
                v_abs_pr = out["vel_abs_preds"][ti]
                s0_deb_c = out["vel_s0_h4_deb_c"][ti]
                v_gt = torch.tensor([float(n["vel"]) for n in tr["notes"]], device=device, dtype=torch.float32)
                v_gt_c = v_gt - torch.mean(v_gt)
                if bool(tr.get("is_equal_vel_ctrl", False)) or bool(tr["is_constant_vel"]) or float(torch.std(v_gt).item()) < 3.0:
                    l_vel_terms.append(1.80 * F.smooth_l1_loss(v_pr, torch.zeros_like(v_pr), beta=1.2) / 3.5)
                    # Supervise `b_reg(pitch, e_t)` directly when equal velocity spans multiple pitches!
                    p_arr = np.array([int(n["pitch_midi"]) for n in tr["notes"]], dtype=np.float64)
                    if float(np.std(p_arr)) >= 4.0 and s0_deb_c.numel() == len(tr["notes"]):
                        l_breg_terms.append(0.35 * F.smooth_l1_loss(s0_deb_c, torch.zeros_like(s0_deb_c), beta=1.0) / 3.0)
                else:
                    r_val = _pearson_r_torch(v_pr, v_gt_c)
                    std_pen = torch.abs(torch.std(v_pr, unbiased=False) - torch.std(v_gt_c, unbiased=False)) / 10.0
                    l_v = (
                        F.smooth_l1_loss(v_pr, v_gt_c, beta=2.0) / 3.5
                        + 0.70 * (1.0 - r_val)
                        + 0.30 * std_pen
                        + 0.15 * (F.smooth_l1_loss(v_abs_pr, v_gt, beta=3.0) / 12.0)
                    )
                    l_vel_terms.append(l_v)

        # Shared-bus cross-track cosine consistency
        if len(dry_bus_embs_in_mix) >= 2:
            for i in range(len(dry_bus_embs_in_mix)):
                for j in range(i + 1, len(dry_bus_embs_in_mix)):
                    l_bus_cons_terms.append(1.0 - torch.dot(dry_bus_embs_in_mix[i], dry_bus_embs_in_mix[j]))

        # Same-mix heterogeneous-insert separation push (`cos <= -0.15`!)
        if len(dry_ins_in_mix) >= 2:
            for i in range(len(dry_ins_in_mix)):
                for j in range(i + 1, len(dry_ins_in_mix)):
                    if dry_ins_in_mix[i][0] != dry_ins_in_mix[j][0]:
                        l_ins_ortho_terms.append(torch.relu(torch.dot(dry_ins_in_mix[i][1], dry_ins_in_mix[j][1]) + 0.15))

    # Cross-mix same-insert pull (directly optimizes `ins_axis = cos(same_ins_diff_mix) - cos(diff_ins_same_mix)`!)
    if len(all_ins_embs) >= 2:
        for i in range(len(all_ins_embs)):
            for j in range(i + 1, len(all_ins_embs)):
                if all_ins_cls_ids[i] == all_ins_cls_ids[j] and all_ins_mix_ids[i] != all_ins_mix_ids[j]:
                    l_ins_ortho_terms.append(0.45 * torch.relu(0.75 - torch.dot(all_ins_embs[i], all_ins_embs[j])))

    # Timbre SupCon + direct wet/dry alignment + anti-collapse push
    loss_timbre = torch.zeros((), device=device)
    loss_fx_margin = torch.zeros((), device=device)
    if len(all_timbre_embs) >= 2:
        E_t = torch.stack(all_timbre_embs, dim=0)
        loss_timbre = _supcon_loss(E_t, all_timbre_uids, tau=0.10)
        sim_t = torch.matmul(E_t, E_t.t())
        pos_m: List[torch.Tensor] = []
        neg_m: List[torch.Tensor] = []
        for i in range(len(all_timbre_uids)):
            for j in range(i + 1, len(all_timbre_uids)):
                if all_timbre_uids[i] == all_timbre_uids[j] and all_timbre_fxkeys[i] != all_timbre_fxkeys[j]:
                    pos_m.append(sim_t[i, j])
                elif all_timbre_uids[i] != all_timbre_uids[j] and all_timbre_fxkeys[i] == all_timbre_fxkeys[j]:
                    neg_m.append(sim_t[i, j])
        if pos_m:
            pos_t = torch.stack(pos_m)
            loss_fx_margin = loss_fx_margin + torch.mean(torch.relu(0.84 - pos_t)) + 0.35 * torch.mean(1.0 - pos_t)
        if neg_m:
            loss_fx_margin = loss_fx_margin + torch.mean(torch.relu(torch.stack(neg_m) - 0.18))

    loss_ins_sc = _supcon_loss(torch.stack(all_ins_embs, dim=0), all_ins_labels, tau=0.14) if len(all_ins_embs) >= 2 else torch.zeros((), device=device)
    loss_bus_sc = _supcon_loss(torch.stack(all_bus_embs, dim=0), all_bus_labels, tau=0.16) if len(all_bus_embs) >= 2 else torch.zeros((), device=device)

    loss_ins_ce = (
        torch.mean(torch.stack([torch.mean(torch.stack(v)) for v in l_fx_ins_ce_by_c.values()]))
        if l_fx_ins_ce_by_c else torch.zeros((), device=device)
    )
    loss_bus_ce = (
        torch.mean(torch.stack([torch.mean(torch.stack(v)) for v in l_fx_bus_ce_by_c.values()]))
        if l_fx_bus_ce_by_c else torch.zeros((), device=device)
    )
    loss_ins_reg = torch.mean(torch.stack(l_fx_ins_reg_terms)) if l_fx_ins_reg_terms else torch.zeros((), device=device)
    loss_bus_reg = torch.mean(torch.stack(l_fx_bus_reg_terms)) if l_fx_bus_reg_terms else torch.zeros((), device=device)

    loss_ins = loss_ins_ce + loss_ins_reg + 0.90 * loss_ins_sc
    loss_bus = loss_bus_ce + loss_bus_reg + 0.90 * loss_bus_sc
    loss_grl = torch.mean(torch.stack(l_grl_terms)) if l_grl_terms else torch.zeros((), device=device)
    loss_vel = torch.mean(torch.stack(l_vel_terms)) if l_vel_terms else torch.zeros((), device=device)
    loss_breg = torch.mean(torch.stack(l_breg_terms)) if l_breg_terms else torch.zeros((), device=device)
    loss_flat = torch.mean(torch.stack(l_flat_prior_terms)) if l_flat_prior_terms else torch.zeros((), device=device)
    loss_cdyn = torch.mean(torch.stack(l_clip_dyn_terms)) if l_clip_dyn_terms else torch.zeros((), device=device)
    loss_bcons = torch.mean(torch.stack(l_bus_cons_terms)) if l_bus_cons_terms else torch.zeros((), device=device)
    loss_iortho = torch.mean(torch.stack(l_ins_ortho_terms)) if l_ins_ortho_terms else torch.zeros((), device=device)

    total = (
        1.60 * loss_timbre
        + 0.95 * loss_fx_margin
        + 1.10 * loss_grl
        + 1.05 * loss_ins
        + 1.05 * loss_bus
        + 0.45 * loss_bcons
        + 1.15 * loss_iortho
        + 1.35 * loss_vel
        + 0.80 * loss_breg
        + 0.90 * loss_flat
        + 0.45 * loss_cdyn
    )
    scalars = {
        "loss": round(float(total.item()), 4),
        "l_timbre": round(float(loss_timbre.item()), 4),
        "l_margin": round(float(loss_fx_margin.item()), 4),
        "l_grl": round(float(loss_grl.item()), 4),
        "l_ins": round(float(loss_ins.item()), 4),
        "l_iortho": round(float(loss_iortho.item()), 4),
        "l_bus": round(float(loss_bus.item()), 4),
        "l_bcons": round(float(loss_bcons.item()), 4),
        "l_vel": round(float(loss_vel.item()), 4),
        "l_breg": round(float(loss_breg.item()), 4),
        "l_flat": round(float(loss_flat.item()), 4),
        "l_cdyn": round(float(loss_cdyn.item()), 4),
    }
    return total, scalars


def _clip_per_head(pgroups: Dict[str, List[torch.nn.Parameter]], max_norm: float = 2.0) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Apply independent `clip_grad_norm_(max_norm)` per head group & return `(pre_norms, post_norms)`."""
    pre_n: Dict[str, float] = {}
    post_n: Dict[str, float] = {}
    for gname, plist in pgroups.items():
        gn_pre = float(torch.nn.utils.clip_grad_norm_(plist, max_norm=max_norm).item())
        pre_n[gname] = round(gn_pre, 4)
        post_sq = sum(float(torch.sum(p.grad * p.grad).item()) for p in plist if p.grad is not None)
        post_n[gname] = round(math.sqrt(post_sq), 4)
    return pre_n, post_n


def _build_vs8b_fixed_eval_set(lab: s3d.Stage32BAdjTrainingDataLab, seed: int = 32977) -> Dict[str, Any]:
    """Build deterministic within-train `VS8B` selector covering retrieval, separate `ins_axis`/`bus_axis`, velocity, `equal_vel`, & abstention."""
    rng = np.random.default_rng(seed)
    dry_catalog: List[Dict[str, Any]] = []
    for p in lab.vs8b_patches:
        w, notes = lab._render_patch_view(p, rng, dur_s=3.4, pan=0.0, gain_db=0.0, vel_mode="realistic", articulation="sus", register_shift="full")
        dry_catalog.append({"uid": p["uid"], "wav": w, "notes": notes, "patch": p})

    wet_queries: List[Dict[str, Any]] = []
    for idx, p in enumerate(lab.vs8b_patches[: min(24, len(lab.vs8b_patches))]):
        ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
        bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        art = "stac" if (idx % 4 == 1) else "sus"
        reg = "narrow" if (idx % 3 == 0) else ("low" if (idx % 3 == 1) else "high")
        w, notes = lab._render_patch_view(p, rng, dur_s=3.6, pan=float(rng.uniform(-0.65, 0.65)), gain_db=0.0, vel_mode="realistic", articulation=art, register_shift=reg)
        rms0 = math.sqrt(float(np.mean(w.astype(np.float64) ** 2)) + 1e-12)
        if rms0 > 1e-6:
            w = (w * (0.12 / rms0) * float(10.0 ** (float(rng.uniform(-5.0, 4.0)) / 20.0))).astype(np.float32)
        w_i, im = s3d.apply_insert_fx_adj(w, ins_c, rng, sr=SR_DEFAULT, split="train")
        w_b, bm = s3d.apply_bus_fx_adj(w_i, bus_c, rng, sr=SR_DEFAULT, split="train")
        wet_queries.append({"uid": p["uid"], "wav": w_b, "notes": notes, "patch": p, "ins_meta": im, "bus_meta": bm})

    poly_scenes: List[Dict[str, Any]] = []
    for _ in range(12):
        for it in lab.sample_training_batch_items(rng, n_views_per_step=4, is_vs8b=True):
            if it["view_kind"] in ("wet_poly_mix", "clean_bright_null", "maestro_vel"):
                poly_scenes.append(it)

    # Equal-velocity multi-register control strictly from VS8B patches
    eq_ctrls: List[Dict[str, Any]] = []
    resp_vs = [p for p in lab.vs8b_patches if p["vel_identifiable"]]
    for p in resp_vs[:10]:
        w, notes = lab._render_patch_view(p, rng, dur_s=4.0, pan=0.0, gain_db=0.0, vel_mode="equal_80", articulation="sus", register_shift="full")
        eq_ctrls.append({"uid": p["uid"], "wav": w, "notes": notes, "patch": p})

    return {
        "dry_catalog": dry_catalog,
        "wet_queries": wet_queries,
        "poly_scenes": poly_scenes[:20],
        "eq_ctrls": eq_ctrls,
    }


def _eval_vs8b(
    model: StereoHarmNetV8Step3Adj,
    vs8b_set: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    with torch.no_grad():
        return _eval_vs8b_impl(model, vs8b_set, device)


def _eval_vs8b_impl(
    model: StereoHarmNetV8Step3Adj,
    vs8b_set: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cat_embs: List[np.ndarray] = []
    cat_uids: List[str] = []
    for item, b in _iter_bundles_batched(model, vs8b_set["dry_catalog"], device, max_batch=4):
        o = model.forward_step3_on_tracks(b, [item["notes"]])
        if o["e_timbre_dry"]:
            cat_embs.append(o["e_timbre_dry"][0].cpu().numpy())
            cat_uids.append(item["uid"])
    C_mat = np.stack(cat_embs, axis=0)
    uid_to_idx = {u: i for i, u in enumerate(cat_uids)}

    rr_list: List[float] = []
    top1_hits = 0
    pos_cos: List[float] = []
    neg_same_fx_embs: Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]] = {}
    ins_ok = ins_tot = bus_ok = bus_tot = 0
    vel_rs: List[float] = []
    vel_maes: List[float] = []
    flat_tp = flat_fp = flat_fn = flat_tn = 0

    for q, b in _iter_bundles_batched(model, vs8b_set["wet_queries"], device, max_batch=4):
        o = model.forward_step3_on_tracks(b, [q["notes"]])
        if not o["e_timbre_dry"]:
            continue
        et = o["e_timbre_dry"][0].cpu().numpy()
        sims = np.matmul(C_mat, et)
        order = np.argsort(-sims)
        gt_i = uid_to_idx[q["uid"]]
        rank = int(np.where(order == gt_i)[0][0]) + 1
        rr_list.append(1.0 / float(rank))
        top1_hits += int(rank == 1)
        pos_cos.append(float(sims[gt_i]))
        fx_key = (int(q["ins_meta"]["insert_idx"]), int(q["bus_meta"]["bus_idx"]))
        neg_same_fx_embs.setdefault(fx_key, []).append((q["uid"], et))

        if q["patch"]["intrinsic_dry"]:
            pi = int(torch.argmax(o["insert_fam_logits"][0]).item())
            pb = int(torch.argmax(o["bus_fam_logits"][0]).item())
            ins_ok += int(pi == int(q["ins_meta"]["insert_idx"]))
            ins_tot += 1
            bus_ok += int(pb == int(q["bus_meta"]["bus_idx"]))
            bus_tot += 1

        p_flat = float(torch.sigmoid(o["vel_flat_prior_logits"][0]).item()) >= 0.5
        gt_flat = not bool(q["patch"]["vel_identifiable"])
        if p_flat and gt_flat:
            flat_tp += 1
        elif p_flat and not gt_flat:
            flat_fp += 1
        elif (not p_flat) and gt_flat:
            flat_fn += 1
        else:
            flat_tn += 1

        if (not gt_flat) and len(q["notes"]) >= 4:
            v_gt = np.array([n["vel"] for n in q["notes"]], dtype=np.float64)
            if float(np.std(v_gt)) >= 5.0:
                v_pr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                vc = v_gt - np.mean(v_gt)
                if np.std(v_pr) > 1e-6:
                    r = float(np.corrcoef(v_pr, vc)[0, 1])
                    if math.isfinite(r):
                        vel_rs.append(r)
                vel_maes.append(float(np.mean(np.abs(v_pr - vc))))

    neg_cos: List[float] = []
    for _, lst in neg_same_fx_embs.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i][0] != lst[j][0]:
                    neg_cos.append(float(np.dot(lst[i][1], lst[j][1])))

    # Polyphonic separate `bus_axis` & `ins_axis` + MAESTRO velocity
    bus_same_cos: List[float] = []
    bus_recs: List[Tuple[int, np.ndarray]] = []
    ins_diff_same_mix: List[float] = []
    ins_recs: List[Tuple[int, int, np.ndarray]] = []
    for sc_idx, (sc, b) in enumerate(_iter_bundles_batched(model, vs8b_set["poly_scenes"], device, max_batch=4)):
        o = model.forward_step3_on_tracks(b, [t["notes"] for t in sc["tracks"]])
        if len(o["e_fx_bus"]) >= 2:
            for i in range(len(o["e_fx_bus"])):
                if sc["tracks"][i]["intrinsic_dry"]:
                    bus_recs.append((int(sc["bus_meta"]["bus_idx"]), o["e_fx_bus"][i].cpu().numpy()))
                    ins_recs.append((sc_idx, int(sc["tracks"][i]["insert_idx"]), o["e_fx_insert"][i].cpu().numpy()))
                for j in range(i + 1, len(o["e_fx_bus"])):
                    bus_same_cos.append(float(torch.dot(o["e_fx_bus"][i], o["e_fx_bus"][j]).item()))
                    if sc["tracks"][i]["intrinsic_dry"] and sc["tracks"][j]["intrinsic_dry"]:
                        if int(sc["tracks"][i]["insert_idx"]) != int(sc["tracks"][j]["insert_idx"]):
                            ins_diff_same_mix.append(float(torch.dot(o["e_fx_insert"][i], o["e_fx_insert"][j]).item()))
        for ti, tr in enumerate(sc["tracks"]):
            if tr["vel_identifiable"] and len(tr["notes"]) >= 4 and ti < len(o["vel_rel_preds"]):
                v_gt = np.array([n["vel"] for n in tr["notes"]], dtype=np.float64)
                if float(np.std(v_gt)) >= 5.0:
                    v_pr = o["vel_rel_preds"][ti].cpu().numpy().astype(np.float64)
                    vc = v_gt - np.mean(v_gt)
                    if np.std(v_pr) > 1e-6:
                        r = float(np.corrcoef(v_pr, vc)[0, 1])
                        if math.isfinite(r):
                            vel_rs.append(r)
                    vel_maes.append(float(np.mean(np.abs(v_pr - vc))))

    bus_diff_cos = [
        float(np.dot(bus_recs[i][1], bus_recs[j][1]))
        for i in range(len(bus_recs)) for j in range(i + 1, len(bus_recs))
        if bus_recs[i][0] != bus_recs[j][0]
    ]
    ins_same_diff_mix = [
        float(np.dot(ins_recs[i][2], ins_recs[j][2]))
        for i in range(len(ins_recs)) for j in range(i + 1, len(ins_recs))
        if ins_recs[i][1] == ins_recs[j][1] and ins_recs[i][0] != ins_recs[j][0]
    ]

    eq_biases: List[float] = []
    for eq, b in _iter_bundles_batched(model, vs8b_set["eq_ctrls"], device, max_batch=4):
        o = model.forward_step3_on_tracks(b, [eq["notes"]])
        if o["vel_rel_preds"]:
            eq_biases.append(float(np.mean(np.abs(o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)))))

    mrr = float(np.mean(rr_list)) if rr_list else 0.0
    top1 = float(top1_hits) / max(1, len(rr_list))
    fx_margin = (float(np.mean(pos_cos)) if pos_cos else 0.0) - (float(np.mean(neg_cos)) if neg_cos else 0.0)
    ins_acc = float(ins_ok) / max(1, ins_tot)
    bus_acc = float(bus_ok) / max(1, bus_tot)
    bus_cos = float(np.mean(bus_same_cos)) if bus_same_cos else 0.0
    bus_axis = bus_cos - (float(np.mean(bus_diff_cos)) if bus_diff_cos else 0.0)
    ins_axis = (float(np.mean(ins_same_diff_mix)) if ins_same_diff_mix else 0.0) - (float(np.mean(ins_diff_same_mix)) if ins_diff_same_mix else 0.0)
    vel_r = float(np.mean(vel_rs)) if vel_rs else 0.0
    vel_mae = float(np.mean(vel_maes)) if vel_maes else 20.0
    eq_bias = float(np.mean(eq_biases)) if eq_biases else 15.0
    eq_score = float(np.clip(1.0 - eq_bias / 15.0, 0.0, 1.0))
    flat_acc = float(flat_tp + flat_tn) / max(1, flat_tp + flat_tn + flat_fp + flat_fn)

    comp = (
        0.24 * mrr
        + 0.14 * float(np.clip(fx_margin, 0.0, 1.0))
        + 0.12 * (0.5 * ins_acc + 0.5 * bus_acc)
        + 0.14 * float(np.clip(ins_axis, -0.5, 1.0))
        + 0.08 * float(np.clip(bus_axis, -0.5, 1.0))
        + 0.14 * float(np.clip(vel_r, 0.0, 1.0))
        + 0.08 * eq_score
        + 0.06 * flat_acc
    )
    return {
        "vs8b_comp": round(comp, 5),
        "vs8b_top1": round(top1, 4),
        "vs8b_mrr": round(mrr, 4),
        "vs8b_fx_margin": round(fx_margin, 4),
        "vs8b_ins_acc": round(ins_acc, 4),
        "vs8b_bus_acc": round(bus_acc, 4),
        "vs8b_bus_cos": round(bus_cos, 4),
        "vs8b_bus_axis": round(bus_axis, 4),
        "vs8b_ins_axis": round(ins_axis, 4),
        "vs8b_vel_r": round(vel_r, 4),
        "vs8b_vel_mae": round(vel_mae, 3),
        "vs8b_eq_vel_bias": round(eq_bias, 3),
        "vs8b_flat_acc": round(flat_acc, 4),
    }


def run_preflight_grad_norm_and_config(
    steps: int = 1600,
    lr: float = 3.5e-4,
    seed: int = 32901,
    groups_per_step: int = 2,
    eval_every: int = 200,
) -> Dict[str, Any]:
    """Persist `STAGE3_2B_ADJ_RUN_CONFIG.json` AND `10`-step `grad_norm_receipt_pre_step1.json` strictly BEFORE step 1 (`D-E129-2`)."""
    t0 = time.time()
    b4_pre = og126.verify_frozen_b4()
    core_sha = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert core_sha.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX)
    v10_ckpt_p = _S32B_V10_DIR / "h1_v8_step3_full_best.pt"
    v10_sha = sha256_file_step3(v10_ckpt_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed + 555)
    np.random.seed(seed + 555)

    # 1. Exact symmetry / frozen-core / K=1 / ablate_bus_global selftest
    selftest = run_step3_adj_model_selftest(device=device)

    # 2. `10`-step pre-flight grad-norm receipt (`D-E129-2` `C1`)
    model = StereoHarmNetV8Step3Adj(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=True).to(device)
    pcounts = model.count_params()
    pgroups = model.param_groups_for_per_head_clip()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    lab = s3d.Stage32BAdjTrainingDataLab(use_vst3=True, seed=seed)
    lab_receipt = lab.summary_receipt()

    step_rows: List[Dict[str, Any]] = []
    ever_got_grad = {id(p): False for p in trainable_params}
    rng_drop = np.random.default_rng(seed + 909)
    for st in range(1, 11):
        model.train()
        assert not model.core.training
        items = _sample_step_items_det(lab, seed + 50000 + st, groups_per_step)
        opt.zero_grad(set_to_none=True)
        # Use non-zero `grl_lambda = 0.25` in pre-flight so `adv` & GRL gradients are actively exercised!
        loss, scalars = _compute_step_losses(model, items, device, grl_lambda=0.25, rng_drop=rng_drop)
        loss.backward()
        for p in trainable_params:
            if p.grad is not None and float(torch.max(torch.abs(p.grad)).item()) > 0.0:
                ever_got_grad[id(p)] = True
        pre_n, post_n = _clip_per_head(pgroups, max_norm=2.0)
        opt.step()
        step_rows.append({"step": st, "loss": scalars["loss"], "pre_clip_norms": pre_n, "post_clip_norms": post_n})
        print(f"[PREFLIGHT] step={st:2d}/10 loss={scalars['loss']:.3f} pre_gn={pre_n} post_gn={post_n}", flush=True)

    zero_grad_names = [
        name for name, p in model.named_parameters() if p.requires_grad and not ever_got_grad.get(id(p), False)
    ]
    mean_pre = {g: round(float(np.mean([r["pre_clip_norms"][g] for r in step_rows])), 4) for g in pgroups}
    max_pre = {g: round(float(np.max([r["pre_clip_norms"][g] for r in step_rows])), 4) for g in pgroups}
    mean_post = {g: round(float(np.mean([r["post_clip_norms"][g] for r in step_rows])), 4) for g in pgroups}

    grad_receipt = {
        "schema": "stage3_2b_adj_grad_norm_receipt_pre_step1_v1",
        "n_preflight_steps": 10,
        "per_head_clip_max_norm": 2.0,
        "core_trainable_params": pcounts["core_trainable_params"],
        "step3_trainable_params": pcounts["step3_trainable_params"],
        "n_zero_grad_params_after_10_steps": len(zero_grad_names),
        "zero_grad_param_names": zero_grad_names,
        "mean_pre_clip_norms": mean_pre,
        "max_pre_clip_norms": max_pre,
        "mean_post_clip_norms": mean_post,
        "step_rows": step_rows,
        "selftest_invariants": selftest,
        "wall_s": round(time.time() - t0, 2),
    }
    assert len(zero_grad_names) == 0, f"Dead / zero-grad params detected in pre-flight: {zero_grad_names}"
    grad_p = _THIS_DIR / "grad_norm_receipt_pre_step1.json"
    grad_p.write_text(json.dumps(grad_receipt, indent=2) + "\n", encoding="utf-8")

    # 3. Persist locked `STAGE3_2B_ADJ_RUN_CONFIG.json` pre-step-1 (`D-E129-2`)
    cfg = {
        "schema": "stage3_2b_adj_run_config_v1",
        "director_authority": "Entry 129 (D-E129-1..D-E129-8, Option 2 CONDITIONAL GO)",
        "exposure_label": "Offline-Val Exposure #2 (G07-Blind strictly untouched, 0 queries/renders)",
        "single_shot_budget": {
            "max_runs": 1,
            "retries_allowed": 0,
            "steps": int(steps),
            "lr": float(lr),
            "seed": int(seed),
            "groups_per_step": int(groups_per_step),
            "eval_every": int(eval_every),
            "max_cuda_wall_hr": 1.5,
            "checkpoint_selector": "VS8B within-train patch/piece-disjoint only (zero eval peeking)",
        },
        "verified_frozen_anchors": {
            "b4_verified": b4_pre,
            "stage3_2a_core_path": str(EXPECTED_STAGE3_2A_CORE_PATH.name),
            "stage3_2a_core_sha256": core_sha,
            "stage3_2b_v10_full_ckpt": str(v10_ckpt_p.name),
            "stage3_2b_v10_full_sha256": v10_sha,
            "custodian_train_manifest_sha256": lab_receipt["vst3_train_manifest_sha256"],
            "custodian_seal_sha256": lab_receipt["vst3_private_seal_sha256"],
        },
        "source_code_sha256_pre_step1": {
            "h1_v8_step3_adj_heads.py": sha256_file_step3(_THIS_DIR / "h1_v8_step3_adj_heads.py"),
            "step3_adj_data_lab.py": sha256_file_step3(_THIS_DIR / "step3_adj_data_lab.py"),
            "train_h1_v8_step3_adj.py": sha256_file_step3(_THIS_DIR / "train_h1_v8_step3_adj.py"),
        },
        "five_deterministic_fixes_only": [
            "Fix 1 (D-E129-2/4c): Independent per-head clip_grad_norm_(2.0) across 5 disjoint groups (timbre/adv/ins/bus/vel) + bounded 48*tanh(x*0.25) vel_rel_out + un-starved GRL ramp (0->0.85).",
            "Fix 2 (D-E129-4a): Attack-only (0..80 ms) 4-18 kHz Stokes routing into e_timbre_dry_64 (60..600 ms body + tail strictly into e_fx_bus_16) + 9-D hf_gate_mlp (pan crowding, attack hf_ic, harm-res SNR).",
            "Fix 3 (D-E129-4b/C3): Remove all mix-wide 4-18 kHz from e_fx_insert_16; strictly pitch-localized ins_54 (odd/even THD, chorus sidebands, 16-D echo taps, local tail) + track-contrast [ins_loc, ins_loc - mean_tracks, is_multi_flag] preserving K=1 path; 25% clip-global bus dropout + inter-track ducking cues.",
            "Fix 4 (D-E129-4c/4d): Exact 0.0-symmetric pitch+timbre loudness baseline b_reg(pitch, e_t) + explicit 4-octave MIDI 36..84 equal-vel training controls + dual-factor abstention (timbre_flat_prior, clip_dyn_excitation).",
            "Fix 5 (D-E129-3/5): Hardened [C-S32B-N1] dynamic workspace catalog/host guard + zero View-1 cc1/rep fallback + mixed odd/even training overdrive + un-normalized fixed-threshold bus compressor + true-stereo constant-power pan + active-range SF2 probing.",
        ],
        "preflight_grad_norm_receipt_sha256": sha256_file_step3(grad_p),
        "data_lab_receipt": lab_receipt,
    }
    cfg_p = _THIS_DIR / "STAGE3_2B_ADJ_RUN_CONFIG.json"
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[PREFLIGHT] Saved {grad_p.name} & {cfg_p.name} (0 dead params, exact 0.0 invariants PASS!)", flush=True)
    return {"grad_receipt": grad_receipt, "run_config": cfg}


def train_stage3_2b_adj(
    steps: int = 1600,
    lr: float = 3.5e-4,
    seed: int = 32901,
    eval_every: int = 200,
    groups_per_step: int = 2,
) -> Dict[str, Any]:
    t0_wall = time.time()
    cfg_p = _THIS_DIR / "STAGE3_2B_ADJ_RUN_CONFIG.json"
    grad_p = _THIS_DIR / "grad_norm_receipt_pre_step1.json"
    assert cfg_p.is_file() and grad_p.is_file(), "D-E129-2 violation: run --preflight-only strictly before step 1!"

    b4_pre = og126.verify_frozen_b4()
    core_sha_pre = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert core_sha_pre.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = StereoHarmNetV8Step3Adj(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=True).to(device)
    pcounts = model.count_params()
    pgroups = model.param_groups_for_per_head_clip()
    assert pcounts["core_trainable_params"] == 0

    lab = s3d.Stage32BAdjTrainingDataLab(use_vst3=True, seed=seed)
    lab_receipt = lab.summary_receipt()
    vs8b_set = _build_vs8b_fixed_eval_set(lab, seed=seed + 777)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    best_score = -1e9
    best_step = 0
    best_ckpt_path = _THIS_DIR / "h1_v8_step3_adj_best.pt"
    last_ckpt_path = _THIS_DIR / "h1_v8_step3_adj_last.pt"
    log_rows: List[Dict[str, Any]] = []
    vs8b_history: List[Dict[str, Any]] = []

    vs0 = _eval_vs8b(model, vs8b_set, device)
    vs8b_history.append({"step": 0, **vs0})
    print(
        f"[adj] step=0 VS8B={vs0['vs8b_comp']:.4f} mrr={vs0['vs8b_mrr']:.3f} mrg={vs0['vs8b_fx_margin']:.3f} "
        f"ins_ax={vs0['vs8b_ins_axis']:+.3f} bus_ax={vs0['vs8b_bus_axis']:+.3f} vel_r={vs0['vs8b_vel_r']:.3f} eq={vs0['vs8b_eq_vel_bias']:.1f}",
        flush=True,
    )

    rng_drop = np.random.default_rng(seed + 31415)
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        next_fut = prefetch_pool.submit(_sample_step_items_det, lab, seed + 10000 + 1, groups_per_step)
        for step in range(1, steps + 1):
            model.train()
            assert not model.core.training, "FATAL: frozen core entered train()!"

            # Smooth un-starved cosine ramp `grl_lambda: 0.0 -> 0.85` over first 30% of steps
            u_grl = min(1.0, float(step) / max(1.0, 0.30 * float(steps)))
            grl_lambda = 0.85 * 0.5 * (1.0 - math.cos(math.pi * u_grl))

            step_items = next_fut.result()
            if step < steps:
                next_fut = prefetch_pool.submit(_sample_step_items_det, lab, seed + 10000 + step + 1, groups_per_step)

            opt.zero_grad(set_to_none=True)
            loss, scalars = _compute_step_losses(model, step_items, device, grl_lambda=grl_lambda, rng_drop=rng_drop)
            loss.backward()
            pre_n, post_n = _clip_per_head(pgroups, max_norm=2.0)
            opt.step()
            sched.step()

            if step % 50 == 0 or step == 1:
                row = {
                    "step": step,
                    **scalars,
                    "grl_lambda": round(grl_lambda, 4),
                    "pre_clip_norms": pre_n,
                    "post_clip_norms": post_n,
                    "wall_s": round(time.time() - t0_wall, 1),
                }
                log_rows.append(row)
                print(
                    f"[adj] step={step:4d}/{steps} loss={row['loss']:.3f} "
                    f"(tim={row['l_timbre']:.2f} mrg={row['l_margin']:.2f} grl={row['l_grl']:.2f} "
                    f"ins={row['l_ins']:.2f} io={row['l_iortho']:.2f} bus={row['l_bus']:.2f} "
                    f"vel={row['l_vel']:.2f} breg={row['l_breg']:.2f} flt={row['l_flat']:.2f}) "
                    f"gn={pre_n} t={row['wall_s']:.0f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps:
                vs = _eval_vs8b(model, vs8b_set, device)
                vs8b_history.append({"step": step, **vs})
                print(
                    f"[adj] >>> VS8B_step_{step}: comp={vs['vs8b_comp']:.4f} "
                    f"top1={vs['vs8b_top1']:.3f} mrr={vs['vs8b_mrr']:.3f} mrg={vs['vs8b_fx_margin']:.3f} "
                    f"ins={vs['vs8b_ins_acc']:.3f} ins_ax={vs['vs8b_ins_axis']:+.3f} "
                    f"bus={vs['vs8b_bus_acc']:.3f} bus_ax={vs['vs8b_bus_axis']:+.3f} "
                    f"vel_r={vs['vs8b_vel_r']:.3f} eq={vs['vs8b_eq_vel_bias']:.1f} flt={vs['vs8b_flat_acc']:.3f}",
                    flush=True,
                )
                step3_sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("core.")}
                ckpt_obj = {
                    "schema": "h1_v8_step3_adj_v1",
                    "tag": "full_adj",
                    "step": step,
                    "use_vst3": True,
                    "use_hf_branch": True,
                    "core_ckpt_sha256": core_sha_pre,
                    "vs8b_metrics": vs,
                    "step3_state": step3_sd,
                }
                if vs["vs8b_comp"] > best_score:
                    best_score = float(vs["vs8b_comp"])
                    best_step = step
                    torch.save(ckpt_obj, str(best_ckpt_path))
                if step == steps:
                    torch.save(ckpt_obj, str(last_ckpt_path))

    # Post-run cryptographic & exact `0.0` symmetry verification (`D-E129-1`, `D-E129-4`)
    b4_post = og126.verify_frozen_b4()
    core_sha_post = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert b4_pre == b4_post and core_sha_pre == core_sha_post

    best_loaded = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(best_loaded["step3_state"], strict=False)
    model.eval()
    t_v = np.arange(int(2.0 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
    wav_v = np.stack([
        0.22 * np.sin(2.0 * math.pi * 220.0 * t_v) + 0.10 * np.sin(2.0 * math.pi * 6200.0 * t_v),
        0.14 * np.sin(2.0 * math.pi * 330.0 * t_v + 0.5) + 0.07 * np.sin(2.0 * math.pi * 9100.0 * t_v),
    ], axis=-1).astype(np.float32)
    wt_v = torch.from_numpy(wav_v).to(device)
    trks_v = [
        [{"pitch_midi": 57, "onset_s": 0.10, "offset_s": 0.75}, {"pitch_midi": 64, "onset_s": 0.85, "offset_s": 1.50}],
        [{"pitch_midi": 48, "onset_s": 0.25, "offset_s": 0.95}, {"pitch_midi": 55, "onset_s": 1.05, "offset_s": 1.75}],
    ]
    with torch.no_grad():
        b0 = model.extract_frozen_core_frame_bundle(wt_v)
        bh = model.extract_frozen_core_frame_bundle(wt_v * 0.5)
        bs = model.extract_frozen_core_frame_bundle(torch.flip(wt_v, dims=[-1]))
        o0 = model.forward_step3_on_tracks(b0, trks_v)
        oh = model.forward_step3_on_tracks(bh, trks_v)
        osw = model.forward_step3_on_tracks(bs, trks_v)
        kchk = ("e_timbre_dry", "e_fx_insert", "e_fx_bus", "vel_rel_preds", "vel_flat_prior_logits", "vel_clip_dyn_logits")
        post_c0_max = max(max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(o0[k], oh[k])) for k in kchk)
        post_lr_max = max(max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(o0[k], osw[k])) for k in kchk)
    assert post_c0_max == 0.0 and post_lr_max == 0.0, f"Post-train symmetry FAILED: c0={post_c0_max}, lr={post_lr_max}"

    wall_s = round(time.time() - t0_wall, 2)
    summary = {
        "schema": "stage3_2b_adj_train_log_v1",
        "tag": "full_adj",
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "groups_per_step": groups_per_step,
        "best_step": best_step,
        "best_vs8b_comp": round(best_score, 5),
        "best_ckpt_sha256": sha256_file_step3(best_ckpt_path),
        "last_ckpt_sha256": sha256_file_step3(last_ckpt_path),
        "core_ckpt_sha256_pre_eq_post": True,
        "core_ckpt_sha256": core_sha_pre,
        "frozen_b4_pre_eq_post": True,
        "params": pcounts,
        "post_train_c0_max_diff": post_c0_max,
        "post_train_lr_swap_max_diff": post_lr_max,
        "data_lab_receipt": lab_receipt,
        "wall_s": wall_s,
        "log_rows": log_rows,
        "vs8b_history": vs8b_history,
    }
    log_path = _THIS_DIR / "train_h1_v8_step3_adj_log.json"
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[adj] DONE wall={wall_s:.1f}s best_step={best_step} best_vs8b={best_score:.4f} ckpt={summary['best_ckpt_sha256'][:12]}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.2B-adj Single-Shot Frozen-Core Step 3 Trainer")
    ap.add_argument("--preflight-only", action="store_true", default=False)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--seed", type=int, default=32901)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--groups-per-step", type=int, default=2)
    args = ap.parse_args()
    if args.preflight_only:
        run_preflight_grad_norm_and_config(
            steps=args.steps, lr=args.lr, seed=args.seed, groups_per_step=args.groups_per_step, eval_every=args.eval_every,
        )
    else:
        train_stage3_2b_adj(
            steps=args.steps, lr=args.lr, seed=args.seed, eval_every=args.eval_every, groups_per_step=args.groups_per_step,
        )


if __name__ == "__main__":
    main()
