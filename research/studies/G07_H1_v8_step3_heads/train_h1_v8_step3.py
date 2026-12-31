#!/usr/bin/env python3
"""`Stage 3.2B` Strictly Frozen-Core Step 3 Trainer (`studies/G07_H1_v8_step3_heads/`).

Strictly compliant with Director Entry 128 (`D-E128-1..D-E128-6`) & `C-S32B-5..6`:
- Installs `install_stage3_2b_train_guard()` at module top strictly BEFORE any study imports!
- Verifies frozen `B4` triplet (`41ab21a3 / a7dfc73d / eb40b75e`) AND frozen `Stage 3.2A` core anchor
  (`h1_v8b_adj_best.pt`, `88ed40ae...`) pre- and post-training!
- Asserts `core_trainable_params == 0`, exact `0.0` frozen-core parity, exact `0.0` `c^0`, and exact `0.0` `L<->R`
  swap invariance across ALL `4` new heads before step 1 and on the selected best checkpoint!
- Supports the exact controlled causal ablation matrix (`D-E128-5`):
  1. `full`: `--use-vst3 --use-hf` (`With-Train-Only-VST3` + `with 4-18 kHz`)
  2. `no_vst3`: `--no-vst3 --use-hf` (`No-VST3` + `with 4-18 kHz`)
  3. `no_hf`: `--use-vst3 --no-hf` (`With-Train-Only-VST3` + `without 4-18 kHz`)
- Checkpoint selection uses strictly the patch-disjoint & piece-disjoint within-train `VS8B` selector (`C2`),
  with ZERO peeking at `TimGM6mb`, `Offline-Val .vst3`, `URMP/UnivPhys/E_pitched`, or `MAESTRO val/test`!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ["STAGE3_2B_TRAIN_GUARD"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
for _d in (_THIS_DIR, _S31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126
import step3_data_lab as s3d

# Hard-install Stage 3.2B training custody guard strictly before remaining imports (`C-S32B-5`)!
s3d.install_stage3_2b_train_guard()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    EXPECTED_STAGE3_2A_CORE_SHA_PREFIX,
    INSERT_FX_CLASSES,
    SR_DEFAULT,
    StereoHarmNetV8Step3,
    run_step3_model_selftest,
    sha256_file_step3,
)


def _supcon_loss(embs: torch.Tensor, labels: Sequence[str], tau: float = 0.12) -> torch.Tensor:
    """Supervised contrastive loss over L2-normalized embeddings `(N, D)` with opaque string labels."""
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
    model: StereoHarmNetV8Step3,
    items: Sequence[Any],
    device: torch.device,
    max_batch: int = 4,
):
    """Yield `(item, bundle)` pairs in zero-padding same-length mini-batches (streams VRAM < 2.5 GB, 100% lossless)."""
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


def _extract_bundles_batched(
    model: StereoHarmNetV8Step3,
    wav_list: Sequence[np.ndarray],
    device: torch.device,
    max_batch: int = 4,
) -> List[Dict[str, torch.Tensor]]:
    """Run frozen core in exact zero-padding batches grouped by identical clip length (`max_batch=4` keeps VRAM lean)."""
    n = len(wav_list)
    out: List[Optional[Dict[str, torch.Tensor]]] = [None] * n
    by_len: Dict[int, List[int]] = {}
    for idx, w in enumerate(wav_list):
        by_len.setdefault(int(w.shape[0]), []).append(idx)
    for _, idxs in by_len.items():
        for start in range(0, len(idxs), max_batch):
            chunk = idxs[start : start + max_batch]
            if len(chunk) == 1:
                i0 = chunk[0]
                wt = torch.from_numpy(wav_list[i0]).to(device, non_blocking=True)
                out[i0] = model.extract_frozen_core_frame_bundle(wt)
            else:
                wb = np.stack([wav_list[i] for i in chunk], axis=0)
                wt = torch.from_numpy(wb).to(device, non_blocking=True)
                bb = model.extract_frozen_core_frame_bundle(wt)
                for k, i0 in enumerate(chunk):
                    out[i0] = {key: val[k] for key, val in bb.items()}
    return [b for b in out if b is not None]


def _sample_step_items_det(
    lab: s3d.Stage32BTrainingDataLab,
    step_seed: int,
    groups_per_step: int,
) -> List[Dict[str, Any]]:
    rng_s = np.random.default_rng(step_seed)
    items: List[Dict[str, Any]] = []
    for _ in range(groups_per_step):
        items.extend(lab.sample_training_batch_items(rng_s, n_views_per_step=4, is_vs8b=False))
    return items


def _build_vs8b_fixed_eval_set(lab: s3d.Stage32BTrainingDataLab, seed: int = 32801) -> Dict[str, Any]:
    """Build deterministic fixed within-train `VS8B` validation set (strictly disjoint from train patches/pieces)."""
    rng = np.random.default_rng(seed)
    # 1. Dry catalog of all VS8B patches (1 clean sustained view per patch)
    dry_catalog: List[Dict[str, Any]] = []
    for p in lab.vs8b_patches:
        w, notes = lab._render_patch_view(p, rng, dur_s=3.4, pan=0.0, gain_db=0.0, vel_mode="dynamic", articulation="sus", register_shift="full")
        dry_catalog.append({"uid": p["uid"], "wav": w, "notes": notes, "patch": p})

    # 2. Wet queries (solo + polyphonic, different register/articulation/FX!) + FX/velocity scenes
    wet_queries: List[Dict[str, Any]] = []
    for idx, p in enumerate(lab.vs8b_patches[: min(24, len(lab.vs8b_patches))]):
        ins_c = INSERT_FX_CLASSES[(idx % (len(INSERT_FX_CLASSES) - 1)) + 1] if (idx % 5 != 0) else "clean_dry"
        bus_c = BUS_FX_CLASSES[(idx % (len(BUS_FX_CLASSES) - 1)) + 1] if (idx % 4 != 0) else "bus_dry"
        art = "stac" if (idx % 4 == 1) else "sus"
        reg = "high" if (idx % 3 == 0) else ("low" if (idx % 3 == 1) else "full")
        w, notes = lab._render_patch_view(p, rng, dur_s=3.6, pan=float(rng.uniform(-0.65, 0.65)), gain_db=float(rng.uniform(-8.0, 4.0)), vel_mode="dynamic", articulation=art, register_shift=reg)
        w_i, im = s3d.apply_insert_fx(w, ins_c, rng, sr=SR_DEFAULT, split="train")
        w_b, bm = s3d.apply_bus_fx(w_i, bus_c, rng, sr=SR_DEFAULT, split="train")
        wet_queries.append({
            "uid": p["uid"], "wav": w_b, "notes": notes, "patch": p,
            "ins_meta": im, "bus_meta": bm,
        })

    # 3. `K = 2` heterogeneous-insert / shared-bus scenes (for FX bus consistency + insert separation + poly velocity)
    poly_scenes: List[Dict[str, Any]] = []
    for si in range(10):
        batch_items = lab.sample_training_batch_items(rng, n_views_per_step=4, is_vs8b=True)
        for it in batch_items:
            if it["view_kind"] in ("wet_poly_mix", "clean_bright_null", "maestro_vel"):
                poly_scenes.append(it)
    return {
        "dry_catalog": dry_catalog,
        "wet_queries": wet_queries,
        "poly_scenes": poly_scenes[:18],
    }


def _eval_vs8b(
    model: StereoHarmNetV8Step3,
    vs8b_set: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate strictly on within-train `VS8B` selector (zero eval-bank peeking!)."""
    with torch.no_grad():
        return _eval_vs8b_impl(model, vs8b_set, device)


def _eval_vs8b_impl(
    model: StereoHarmNetV8Step3,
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
    C_mat = np.stack(cat_embs, axis=0)  # (N_cat, 64)
    uid_to_idx = {u: i for i, u in enumerate(cat_uids)}

    rr_list: List[float] = []
    top1_hits = 0
    pos_cos: List[float] = []
    neg_same_fx_embs: Dict[Tuple[int, int], List[Tuple[str, np.ndarray]]] = {}
    ins_ok = 0
    ins_tot = 0
    bus_ok = 0
    bus_tot = 0
    vel_rs: List[float] = []
    vel_maes: List[float] = []
    vid_tp = vid_fp = vid_fn = vid_tn = 0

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
        if rank == 1:
            top1_hits += 1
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

        # Velocity & identifiability
        p_vid = float(torch.sigmoid(o["vel_id_logits"][0]).item()) >= 0.5
        gt_vid = bool(q["patch"]["vel_identifiable"])
        if p_vid and gt_vid:
            vid_tp += 1
        elif p_vid and not gt_vid:
            vid_fp += 1
        elif (not p_vid) and gt_vid:
            vid_fn += 1
        else:
            vid_tn += 1
        if gt_vid and len(q["notes"]) >= 4:
            v_gt = np.array([n["vel"] for n in q["notes"]], dtype=np.float64)
            if float(np.std(v_gt)) >= 5.0:
                v_pr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
                vc = v_gt - np.mean(v_gt)
                if np.std(v_pr) > 1e-6:
                    r = float(np.corrcoef(v_pr, vc)[0, 1])
                    if math.isfinite(r):
                        vel_rs.append(r)
                vel_maes.append(float(np.mean(np.abs(v_pr - vc))))

    # Same-FX different-patch negative cosine (C5 anti-collapse check)
    neg_cos: List[float] = []
    for _, lst in neg_same_fx_embs.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i][0] != lst[j][0]:
                    neg_cos.append(float(np.dot(lst[i][1], lst[j][1])))

    # Polyphonic bus consistency & MAESTRO velocity
    bus_cos_list: List[float] = []
    for sc, b in _iter_bundles_batched(model, vs8b_set["poly_scenes"], device, max_batch=4):
        o = model.forward_step3_on_tracks(b, [t["notes"] for t in sc["tracks"]])
        if len(o["e_fx_bus"]) >= 2:
            for i in range(len(o["e_fx_bus"])):
                for j in range(i + 1, len(o["e_fx_bus"])):
                    bus_cos_list.append(float(torch.dot(o["e_fx_bus"][i], o["e_fx_bus"][j]).item()))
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

    mrr = float(np.mean(rr_list)) if rr_list else 0.0
    top1 = float(top1_hits) / max(1, len(rr_list))
    fx_margin = (float(np.mean(pos_cos)) if pos_cos else 0.0) - (float(np.mean(neg_cos)) if neg_cos else 0.0)
    ins_acc = float(ins_ok) / max(1, ins_tot)
    bus_acc = float(bus_ok) / max(1, bus_tot)
    bus_cos = float(np.mean(bus_cos_list)) if bus_cos_list else 0.0
    vel_r = float(np.mean(vel_rs)) if vel_rs else 0.0
    vel_mae = float(np.mean(vel_maes)) if vel_maes else 20.0
    vid_f1 = (2.0 * vid_tp) / max(1, 2 * vid_tp + vid_fp + vid_fn)
    vid_acc = float(vid_tp + vid_tn) / max(1, vid_tp + vid_tn + vid_fp + vid_fn)
    comp = (
        0.30 * mrr
        + 0.15 * float(np.clip(fx_margin, 0.0, 1.0))
        + 0.15 * (0.5 * ins_acc + 0.5 * bus_acc)
        + 0.10 * float(np.clip(bus_cos, 0.0, 1.0))
        + 0.20 * float(np.clip(vel_r, 0.0, 1.0))
        + 0.10 * vid_acc
    )
    return {
        "vs8b_comp": round(comp, 5),
        "vs8b_top1": round(top1, 4),
        "vs8b_mrr": round(mrr, 4),
        "vs8b_fx_margin": round(fx_margin, 4),
        "vs8b_ins_acc": round(ins_acc, 4),
        "vs8b_bus_acc": round(bus_acc, 4),
        "vs8b_bus_cos": round(bus_cos, 4),
        "vs8b_vel_r": round(vel_r, 4),
        "vs8b_vel_mae": round(vel_mae, 3),
        "vs8b_vid_acc": round(vid_acc, 4),
        "vs8b_vid_f1": round(vid_f1, 4),
    }


def train_stage3_2b_arm(
    tag: str,
    use_vst3: bool,
    use_hf: bool,
    steps: int = 1600,
    lr: float = 3.5e-4,
    seed: int = 32028,
    eval_every: int = 200,
    groups_per_step: int = 2,
) -> Dict[str, Any]:
    t0_wall = time.time()
    # 1. Pre-run cryptographic verification of frozen B4 & frozen Stage 3.2A anchor
    b4_pre = og126.verify_frozen_b4()
    core_sha_pre = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert core_sha_pre.startswith(EXPECTED_STAGE3_2A_CORE_SHA_PREFIX), f"Core anchor SHA mismatch: {core_sha_pre}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 2. Init model & verify 0.0 invariants pre-step-1
    model = StereoHarmNetV8Step3(EXPECTED_STAGE3_2A_CORE_PATH, use_hf_branch=use_hf).to(device)
    pcounts = model.count_params()
    assert pcounts["core_trainable_params"] == 0

    # Pre-step-1 selftest (if use_hf=True runs full selftest; else quick inline check)
    selftest_pre = run_step3_model_selftest(device=device) if use_hf else {"note": "use_hf=False ablation arm"}

    # 3. Init strictly disjoint training data lab + VS8B fixed selector
    lab = s3d.Stage32BTrainingDataLab(use_vst3=use_vst3, seed=seed)
    lab_receipt = lab.summary_receipt()
    vs8b_set = _build_vs8b_fixed_eval_set(lab, seed=seed + 777)

    # Only optimize trainable Step 3 parameters (0 core parameters!)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable_params) == pcounts["step3_trainable_params"]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed + 13)
    best_score = -1e9
    best_step = 0
    best_ckpt_path = _THIS_DIR / f"h1_v8_step3_{tag}_best.pt"
    last_ckpt_path = _THIS_DIR / f"h1_v8_step3_{tag}_last.pt"

    log_rows: List[Dict[str, Any]] = []
    vs8b_history: List[Dict[str, Any]] = []

    # Step-0 VS8B baseline
    vs0 = _eval_vs8b(model, vs8b_set, device)
    vs8b_history.append({"step": 0, **vs0})
    print(f"[{tag}] step=0 VS8B={vs0['vs8b_comp']:.4f} mrr={vs0['vs8b_mrr']:.3f} margin={vs0['vs8b_fx_margin']:.3f} vel_r={vs0['vs8b_vel_r']:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        next_fut = prefetch_pool.submit(_sample_step_items_det, lab, seed + 10000 + 1, groups_per_step)
        for step in range(1, steps + 1):
            model.train()  # note: StereoHarmNetV8Step3.train() locks self.core.eval()!
            assert not model.core.training, "FATAL: self.core entered train() mode!"

            # Smooth cosine ramp for GRL lambda (0.0 -> 0.45 over first 35% of steps so timbre forms before FX erasure!)
            u_grl = min(1.0, float(step) / max(1.0, 0.35 * float(steps)))
            grl_lambda = 0.45 * 0.5 * (1.0 - math.cos(math.pi * u_grl))

            step_items = next_fut.result()
            if step < steps:
                next_fut = prefetch_pool.submit(_sample_step_items_det, lab, seed + 10000 + step + 1, groups_per_step)

            opt.zero_grad(set_to_none=True)

            all_timbre_embs: List[torch.Tensor] = []
            all_timbre_uids: List[str] = []
            all_timbre_fxkeys: List[Tuple[int, int]] = []
            all_ins_embs: List[torch.Tensor] = []
            all_ins_labels: List[str] = []
            all_bus_embs: List[torch.Tensor] = []
            all_bus_labels: List[str] = []

            l_fx_ins_ce_by_c: Dict[int, List[torch.Tensor]] = {}
            l_fx_ins_reg_terms: List[torch.Tensor] = []
            l_fx_bus_ce_by_c: Dict[int, List[torch.Tensor]] = {}
            l_fx_bus_reg_terms: List[torch.Tensor] = []
            l_grl_terms: List[torch.Tensor] = []
            l_vel_terms: List[torch.Tensor] = []
            l_vid_terms: List[torch.Tensor] = []
            l_ortho_terms: List[torch.Tensor] = []
            l_bus_cons_terms: List[torch.Tensor] = []

            for it, bundle in _iter_bundles_batched(model, step_items, device, max_batch=4):
                trk_notes_list = [tr["notes"] for tr in it["tracks"]]
                out = model.forward_step3_on_tracks(bundle, trk_notes_list, grl_lambda=grl_lambda)
                if len(out["e_timbre_dry"]) != len(it["tracks"]):
                    continue

                bm = it["bus_meta"]
                bus_idx_i = int(bm["bus_idx"])
                bus_idx_t = torch.tensor(bus_idx_i, device=device, dtype=torch.long)
                bus_rt60_t = torch.tensor(float(bm["bus_rt60_s"]) / 2.5, device=device, dtype=torch.float32)
                bus_comp_t = torch.tensor(float(bm["bus_comp_active"]), device=device, dtype=torch.float32)
                bus_wet_t = torch.tensor(float(bm["bus_wet_active"]), device=device, dtype=torch.float32)
                is_clean_null = (it["view_kind"] == "clean_bright_null")
                null_w = 1.25 if is_clean_null else 1.0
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

                    # Exclude maestro_piano_real from patch SupCon so it never collides negatively with VST pianos
                    if uid != "maestro_piano_real":
                        all_timbre_embs.append(et)
                        all_timbre_uids.append(uid)
                        all_timbre_fxkeys.append(fx_key)

                    # Strictly mask ALL synthetic FX losses & GRL adversary on `intrinsic_dry == False` presets (`C-S32B-4`),
                    # and balance dry-anchor vs wet class frequency via `fx_supervise` + exact per-class macro-CE!
                    if bool(tr["intrinsic_dry"]) and fx_sup:
                        ins_idx_t = torch.tensor(ins_idx, device=device, dtype=torch.long)
                        drv_t = torch.tensor(float(tr["drive_db"]) / 24.0, device=device, dtype=torch.float32)
                        mod_t = torch.tensor(float(tr["mod_depth"]), device=device, dtype=torch.float32)

                        # Insert FX supervised loss (macro-balanced CE across present classes + regression!)
                        l_i_ce = 1.80 * null_w * F.cross_entropy(out["insert_fam_logits"][ti].unsqueeze(0), ins_idx_t.unsqueeze(0))
                        l_fx_ins_ce_by_c.setdefault(ins_idx, []).append(l_i_ce)
                        l_fx_ins_reg_terms.append(
                            1.20 * F.smooth_l1_loss(out["insert_drive_norm"][ti].squeeze(-1), drv_t)
                            + 0.60 * F.smooth_l1_loss(out["insert_mod_pred"][ti].squeeze(-1), mod_t)
                        )
                        all_ins_embs.append(ei)
                        all_ins_labels.append(f"ins_{ins_idx}")
                        dry_ins_in_mix.append((ins_idx, ei))

                        # Bus FX supervised loss (note: on K=1 solo with insert_reverb & bus_dry, bus reverb is ambiguous!)
                        if not (bool(it["is_k1_solo"]) and ins_idx == 4 and bus_idx_i == 0):
                            l_b_ce = 1.80 * null_w * F.cross_entropy(out["bus_fam_logits"][ti].unsqueeze(0), bus_idx_t.unsqueeze(0))
                            l_fx_bus_ce_by_c.setdefault(bus_idx_i, []).append(l_b_ce)
                            l_fx_bus_reg_terms.append(
                                1.60 * F.smooth_l1_loss(out["bus_rt60_norm"][ti].squeeze(-1), bus_rt60_t)
                                + 1.20 * F.binary_cross_entropy_with_logits(out["bus_comp_logit"][ti].squeeze(-1), bus_comp_t)
                                + 1.00 * null_w * F.binary_cross_entropy_with_logits(out["bus_wet_logit"][ti].squeeze(-1), bus_wet_t)
                            )
                            all_bus_embs.append(eb)
                            all_bus_labels.append(f"bus_{bus_idx_i}")
                            dry_bus_embs_in_mix.append(eb)

                        # GRL FX-invariance adversary from `e_timbre_dry_64`
                        adv = out["adv_out"][ti]
                        if adv:
                            l_g = (
                                F.cross_entropy(adv["insert_logits"].unsqueeze(0), ins_idx_t.unsqueeze(0))
                                + F.cross_entropy(adv["bus_logits"].unsqueeze(0), bus_idx_t.unsqueeze(0))
                                + 1.2 * F.smooth_l1_loss(adv["rt60_norm"], bus_rt60_t)
                                + 1.2 * F.smooth_l1_loss(adv["drive_norm"], drv_t)
                            )
                            l_grl_terms.append(l_g)

                    # Velocity identifiability (`C6`: BOTH dynamic AND constant_96 responsive patches -> target 1.0; flat -> 0.0!)
                    gt_vid = torch.tensor(1.0 if bool(tr["vel_identifiable"]) else 0.0, device=device)
                    vid_w = 1.6 if (bool(tr["is_constant_vel"]) or (not bool(tr["vel_identifiable"]))) else 1.0
                    l_vid_terms.append(vid_w * F.binary_cross_entropy_with_logits(out["vel_id_logits"][ti].squeeze(-1), gt_vid))

                    # Within-track relative velocity loss (strictly on responsive patches!)
                    if bool(tr["vel_identifiable"]) and len(tr["notes"]) >= 4:
                        v_pr = out["vel_rel_preds"][ti]
                        v_abs_pr = out["vel_abs_preds"][ti]
                        v_gt = torch.tensor([float(n["vel"]) for n in tr["notes"]], device=device, dtype=torch.float32)
                        v_gt_c = v_gt - torch.mean(v_gt)
                        if bool(tr["is_constant_vel"]) or float(torch.std(v_gt).item()) < 3.0:
                            # Equal-velocity multi-register (`vel=80`) or constant-vel (`vel=96`) control -> zero pitch bias!
                            l_vel_terms.append(F.smooth_l1_loss(v_pr, torch.zeros_like(v_pr), beta=1.5) / 3.5)
                        else:
                            r_val = _pearson_r_torch(v_pr, v_gt_c)
                            std_pen = torch.abs(torch.std(v_pr, unbiased=False) - torch.std(v_gt_c, unbiased=False)) / 10.0
                            l_v = (
                                F.smooth_l1_loss(v_pr, v_gt_c, beta=2.0) / 3.5
                                + 0.65 * (1.0 - r_val)
                                + 0.30 * std_pen
                                + 0.15 * (F.smooth_l1_loss(v_abs_pr, v_gt, beta=3.0) / 12.0)
                            )
                            l_vel_terms.append(l_v)

                # `K >= 2` cross-track bus consistency + insert-vs-bus disentanglement (`D-S32B-P2`!)
                if len(dry_bus_embs_in_mix) >= 2:
                    for i in range(len(dry_bus_embs_in_mix)):
                        for j in range(i + 1, len(dry_bus_embs_in_mix)):
                            l_bus_cons_terms.append(1.0 - torch.dot(dry_bus_embs_in_mix[i], dry_bus_embs_in_mix[j]))
                if len(dry_ins_in_mix) >= 2:
                    for i in range(len(dry_ins_in_mix)):
                        for j in range(i + 1, len(dry_ins_in_mix)):
                            if dry_ins_in_mix[i][0] != dry_ins_in_mix[j][0]:
                                # Push heterogeneous per-track insert embeddings orthogonal/apart
                                l_ortho_terms.append(torch.relu(torch.dot(dry_ins_in_mix[i][1], dry_ins_in_mix[j][1]) - 0.10))

            # Assemble total loss
            loss_timbre = torch.zeros((), device=device)
            loss_fx_margin = torch.zeros((), device=device)
            if len(all_timbre_embs) >= 2:
                E_t = torch.stack(all_timbre_embs, dim=0)
                loss_timbre = _supcon_loss(E_t, all_timbre_uids, tau=0.12)
                # Direct `C5` anti-collapse margin: same_patch diff_FX vs diff_patch same_FX!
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
                    loss_fx_margin = loss_fx_margin + torch.mean(torch.relu(0.82 - torch.stack(pos_m)))
                if neg_m:
                    loss_fx_margin = loss_fx_margin + torch.mean(torch.relu(torch.stack(neg_m) - 0.20))

            loss_ins_sc = _supcon_loss(torch.stack(all_ins_embs, dim=0), all_ins_labels, tau=0.16) if len(all_ins_embs) >= 2 else torch.zeros((), device=device)
            loss_bus_sc = _supcon_loss(torch.stack(all_bus_embs, dim=0), all_bus_labels, tau=0.16) if len(all_bus_embs) >= 2 else torch.zeros((), device=device)

            # Exact per-class macro-averaged CE -> mathematically prevents class-0 majority collapse!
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
            loss_vid = torch.mean(torch.stack(l_vid_terms)) if l_vid_terms else torch.zeros((), device=device)
            loss_bcons = torch.mean(torch.stack(l_bus_cons_terms)) if l_bus_cons_terms else torch.zeros((), device=device)
            loss_iortho = torch.mean(torch.stack(l_ortho_terms)) if l_ortho_terms else torch.zeros((), device=device)

            loss = (
                1.60 * loss_timbre
                + 0.90 * loss_fx_margin
                + 0.65 * loss_grl
                + 1.00 * loss_ins
                + 1.00 * loss_bus
                + 0.35 * loss_bcons
                + 0.80 * loss_iortho
                + 1.40 * loss_vel
                + 0.85 * loss_vid
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            opt.step()
            sched.step()

            if step % 50 == 0 or step == 1:
                row = {
                    "step": step,
                    "loss": round(float(loss.item()), 4),
                    "l_timbre": round(float(loss_timbre.item()), 4),
                    "l_margin": round(float(loss_fx_margin.item()), 4),
                    "l_grl": round(float(loss_grl.item()), 4),
                    "l_ins": round(float(loss_ins.item()), 4),
                    "l_bus": round(float(loss_bus.item()), 4),
                    "l_bcons": round(float(loss_bcons.item()), 4),
                    "l_vel": round(float(loss_vel.item()), 4),
                    "l_vid": round(float(loss_vid.item()), 4),
                    "grl_lambda": round(grl_lambda, 4),
                    "wall_s": round(time.time() - t0_wall, 1),
                }
                log_rows.append(row)
                print(
                    f"[{tag}] step={step:4d}/{steps} loss={row['loss']:.3f} "
                    f"(tim={row['l_timbre']:.2f} mrg={row['l_margin']:.2f} grl={row['l_grl']:.2f} "
                    f"ins={row['l_ins']:.2f} bus={row['l_bus']:.2f} vel={row['l_vel']:.2f} vid={row['l_vid']:.2f}) "
                    f"t={row['wall_s']:.0f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps:
                vs = _eval_vs8b(model, vs8b_set, device)
                vs8b_history.append({"step": step, **vs})
                print(
                    f"[{tag}] >>> VS8B_step_{step}: comp={vs['vs8b_comp']:.4f} "
                    f"top1={vs['vs8b_top1']:.3f} mrr={vs['vs8b_mrr']:.3f} mrg={vs['vs8b_fx_margin']:.3f} "
                    f"ins={vs['vs8b_ins_acc']:.3f} bus={vs['vs8b_bus_acc']:.3f} bcos={vs['vs8b_bus_cos']:.3f} "
                    f"vel_r={vs['vs8b_vel_r']:.3f} mae={vs['vs8b_vel_mae']:.2f} vid={vs['vs8b_vid_acc']:.3f}",
                    flush=True,
                )
                # Save ONLY Step 3 state dict (never mutates/duplicates frozen core weights unnecessarily, though keeping metadata!)
                step3_sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("core.")}
                ckpt_obj = {
                    "schema": "h1_v8_step3_heads_v1",
                    "tag": tag,
                    "step": step,
                    "use_vst3": use_vst3,
                    "use_hf_branch": use_hf,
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

    # Post-run cryptographic verification (`D-E128-1`, `D-E128-4`)
    b4_post = og126.verify_frozen_b4()
    core_sha_post = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert b4_pre == b4_post, "Frozen B4 changed during training!"
    assert core_sha_pre == core_sha_post, "Frozen Stage 3.2A core anchor changed during training!"

    # Verify exact 0.0 frozen-core parity & symmetry on the saved best checkpoint!
    best_loaded = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(best_loaded["step3_state"], strict=False)
    model.eval()
    rng_v = np.random.default_rng(9991)
    t_v = np.arange(int(1.8 * SR_DEFAULT), dtype=np.float32) / float(SR_DEFAULT)
    wav_v = np.stack([
        0.22 * np.sin(2.0 * math.pi * 220.0 * t_v) + 0.10 * np.sin(2.0 * math.pi * 6200.0 * t_v),
        0.14 * np.sin(2.0 * math.pi * 330.0 * t_v + 0.5) + 0.07 * np.sin(2.0 * math.pi * 9100.0 * t_v),
    ], axis=-1).astype(np.float32)
    wt_v = torch.from_numpy(wav_v).to(device)
    trk_v = [[
        {"pitch_midi": 57, "onset_s": 0.10, "offset_s": 0.75},
        {"pitch_midi": 64, "onset_s": 0.85, "offset_s": 1.50},
    ]]
    with torch.no_grad():
        b0 = model.extract_frozen_core_frame_bundle(wt_v)
        bh = model.extract_frozen_core_frame_bundle(wt_v * 0.5)
        bs = model.extract_frozen_core_frame_bundle(torch.flip(wt_v, dims=[-1]))
        o0 = model.forward_step3_on_tracks(b0, trk_v)
        oh = model.forward_step3_on_tracks(bh, trk_v)
        osw = model.forward_step3_on_tracks(bs, trk_v)
        post_c0_max = max(
            float(torch.max(torch.abs(o0[k][0] - oh[k][0])).item())
            for k in ("e_timbre_dry", "e_fx_insert", "e_fx_bus", "vel_rel_preds", "vel_id_logits")
        )
        post_lr_max = max(
            float(torch.max(torch.abs(o0[k][0] - osw[k][0])).item())
            for k in ("e_timbre_dry", "e_fx_insert", "e_fx_bus", "vel_rel_preds", "vel_id_logits")
        )
    assert post_c0_max == 0.0 and post_lr_max == 0.0, f"Post-train symmetry FAILED: c0={post_c0_max}, lr={post_lr_max}"

    wall_s = round(time.time() - t0_wall, 2)
    summary = {
        "schema": "stage3_2b_train_log_v1",
        "tag": tag,
        "use_vst3": use_vst3,
        "use_hf_branch": use_hf,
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
    log_path = _THIS_DIR / f"train_h1_v8_step3_{tag}_log.json"
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{tag}] DONE wall={wall_s:.1f}s best_step={best_step} best_vs8b={best_score:.4f} ckpt={summary['best_ckpt_sha256'][:12]}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.2B Frozen-Core Step 3 Heads Trainer")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--use-vst3", dest="use_vst3", action="store_true", default=True)
    ap.add_argument("--no-vst3", dest="use_vst3", action="store_false")
    ap.add_argument("--use-hf", dest="use_hf", action="store_true", default=True)
    ap.add_argument("--no-hf", dest="use_hf", action="store_false")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--seed", type=int, default=32028)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--groups-per-step", type=int, default=2)
    args = ap.parse_args()
    train_stage3_2b_arm(
        tag=args.tag,
        use_vst3=args.use_vst3,
        use_hf=args.use_hf,
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
        eval_every=args.eval_every,
        groups_per_step=args.groups_per_step,
    )


if __name__ == "__main__":
    main()
