#!/usr/bin/env python3
"""Zero-Leakage Controlled Tier 2 B4 Architecture A/B Trainer (`b4_tier2_ewald` & `b4_tier2_zeeman`).

Strict 1-factor-at-a-time controlled experiment atop `b4_sepfree_6b_best.pt`:
  - IDENTICAL zero-leakage staged dataset (`data/b4_sepfree_6b_staged/`, 41 train songs, `val_train_overlap == []`).
  - IDENTICAL `sys.addaudithook` zero-leakage guard + unmodified `offline_guard_v126(allow_subprocess=False)`.
  - IDENTICAL `VS4A` + `Arm3Hard` + `DevComm` selector & loss (`m2_contrast_weight=0.55`, `b4_l2_anchor=4e-4` on trunk).
  - Arm 1 (`--arm ewald_nope`): Warm-starts `StereoHarmNetV7Tier2(use_ewald_nope=True, use_zeeman_loop=False)`
    from `models/b4_sepfree_6b_best.pt` (`Epoch 0` bit-exact parity `0.00e+00`) -> `models/b4_tier2_ewald_best.pt`.
  - Arm 2 (`--arm ewald_zeeman`): Warm-starts `StereoHarmNetV7Tier2(use_ewald_nope=True, use_zeeman_loop=True)`
    from `models/b4_tier2_ewald_best.pt` (or `--warm-start`) (`Epoch 0` bit-exact parity `0.00e+00`)
    -> `models/b4_tier2_zeeman_best.pt`.
  - Verifies `57/57` frozen `R71-Branch-G` pins `PRE == POST = True`, `0` `__pycache__` under `studies/`,
    `0.00e+00` IEEE-754 `2x` gain & `L <-> R` swap symmetries, `NF == 0`, and `peak_vram <= 4.5 GB`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

import train_b4_sepfree_6b as base_tr


def train_tier2_arm(
    *,
    arm: str,
    warm_start_path: Optional[Path] = None,
    steps: int = 450,
    eval_every: int = 150,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr_trunk: float = 4.0e-5,
    lr_tier2: float = 4.0e-4,
    lr_min_ratio: float = 0.15,
    warmup: int = 45,
    b4_l2_anchor: float = 4.0e-4,
    m2_contrast_weight: float = 0.55,
    seed: int = 620101,
) -> Dict[str, Any]:
    base_tr.install_stage6b_b4_zero_leakage_guard()
    base_tr._add_r71_study_paths()

    import stage4a_pins_and_guard as s4g
    guard_info = s4g.install_stage4a_guard(mode="train")

    import numpy as np
    import torch
    import torch.nn.functional as F
    import hybrid_b4_step3_bridge as hb4
    import sf2_real_lab_v4 as sfl
    import stage4a_pathc_data_lab as s4d
    import v8_data_lab as v8d
    from h1_v7_model import _shift_pitch_tensor
    from train_b4da_pathc import _build_targets_stage4a, _compute_loss_stage4a
    from b4_tier2_model import StereoHarmNetV7Tier2

    t0 = time.perf_counter()
    assert base_tr.STAGED_MANIFEST_PATH.is_file(), f"Missing staged manifest: {base_tr.STAGED_MANIFEST_PATH}"
    staged_man = json.loads(base_tr.STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert staged_man.get("val_train_overlap") == [], f"FATAL LEAKAGE: {staged_man.get('val_train_overlap')}"
    assert int(staged_man.get("n_train_songs", 0)) == 41

    pins_pre = hb4.verify_frozen_r71_pins()
    assert pins_pre["ok"] and pins_pre["n_verified"] == 57, f"Frozen pins failed: {pins_pre}"
    assert s4g.count_pycache_under_studies() == 0, "__pycache__ found under studies/!"

    arm_l = str(arm).strip().lower()
    if arm_l == "ewald_nope":
        use_ewald, use_zeeman = True, False
        model_variant = "b4_tier2_ewald"
        default_ws = ASS_ROOT / "models" / "b4_sepfree_6b_best.pt"
        out_best = ASS_ROOT / "models" / "b4_tier2_ewald_best.pt"
        out_last = ASS_ROOT / "models" / "b4_tier2_ewald_last.pt"
        out_man = ASS_ROOT / "models" / "b4_tier2_ewald_manifest.json"
    elif arm_l == "ewald_zeeman":
        use_ewald, use_zeeman = True, True
        model_variant = "b4_tier2_zeeman"
        ew_best = ASS_ROOT / "models" / "b4_tier2_ewald_best.pt"
        default_ws = ew_best if ew_best.is_file() else (ASS_ROOT / "models" / "b4_sepfree_6b_best.pt")
        out_best = ASS_ROOT / "models" / "b4_tier2_zeeman_best.pt"
        out_last = ASS_ROOT / "models" / "b4_tier2_zeeman_last.pt"
        out_man = ASS_ROOT / "models" / "b4_tier2_zeeman_manifest.json"
    else:
        raise ValueError(f"Unsupported arm={arm!r}; expected 'ewald_nope' or 'ewald_zeeman'")

    ws_p = Path(warm_start_path) if warm_start_path is not None else default_ws
    assert ws_p.is_file(), f"Missing warm-start checkpoint: {ws_p}"
    ws_sha = base_tr._sha256_file(ws_p)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required for Tier 2 B4 training!"

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = StereoHarmNetV7Tier2(
        d_model=256,
        n_heads=8,
        n_emb_sym=16,
        n_emb_anti=12,
        use_ewald_nope=use_ewald,
        use_zeeman_loop=use_zeeman,
    ).to(dev)
    ck_ws = torch.load(str(ws_p), map_location=dev, weights_only=False)
    sd_ws = ck_ws["model_state"] if isinstance(ck_ws, dict) and "model_state" in ck_ws else ck_ws
    miss_k, unexp_k = model.load_state_dict(sd_ws, strict=False)
    assert len(unexp_k) == 0, f"Unexpected keys during warm-start: {unexp_k}"
    t2_names = model.tier2_parameter_names()
    non_t2_miss = [k for k in miss_k if not k.startswith(("ewald_p1.", "ewald_p2.", "zeeman_p2."))]
    assert len(non_t2_miss) == 0, f"Unexpected missing trunk keys: {non_t2_miss}"
    del ck_ws, sd_ws

    model.eval()
    sym_pre = s4g.verify_model_symmetries(model, dev)
    assert sym_pre["all_invariants_exact_zero"], f"Pre-train symmetry fail: {sym_pre}"

    train_bank = sfl.load_train_sf2_bank(DOT_ROOT)
    rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
    disj_real = rc_train.disjointness_receipt()
    assert disj_real["train_disjoint_from_real_human_eval"] and disj_real["musicnet_in_train"] == 0

    all_staged = list(staged_man["clips"])
    inner_train_clips = [c for c in all_staged if c["inner_split"] == "train"]
    inner_dev_clips = [c for c in all_staged if c["inner_split"] == "dev"]

    vs4a_items = s4d.build_within_train_vs4a_selector(train_bank, rc_train, sr=base_tr.SR_DEFAULT)
    arm3_hard_items: List[Dict[str, Any]] = []
    for r_i, r_name in enumerate(("wide_dark_chorus_autopan_pad", "sepfree_k2_k3_unsplit", "sepfree_notch_bleed", "deep_dark_sub_bass")):
        for k_i in range(4):
            w_h, gt_h, m_h = base_tr._generate_exact_gt_arm3_clip(
                train_bank, rc_train, seed=48_500_000 + r_i * 100 + k_i * 7, regime=r_name, dur_s=6.0, sr=base_tr.SR_DEFAULT
            )
            arm3_hard_items.append({"group": r_name, "wav": w_h, "gt": gt_h, "meta": m_h, "sr": base_tr.SR_DEFAULT})

    n_frames = int(round(6.0 / base_tr.HOP_S)) + 1
    rng_dev = np.random.default_rng(614399)
    dev_comm_items: List[Dict[str, Any]] = []
    for di in range(16):
        cm_mode = "commercial_k2_k3_mix" if (di % 2 == 0) else "commercial_single_consistency"
        dev_comm_items.append(base_tr._build_commercial_mix_sample(inner_dev_clips, rng_dev, mode=cm_mode, n_frames=n_frames, sr=base_tr.SR_DEFAULT))

    n_tot_p = sum(p.numel() for p in model.parameters())
    n_t2_p = sum(p.numel() for n, p in model.named_parameters() if n in t2_names)
    print(
        f"[Tier2-{arm_l}] Init OK | ws={ws_p.name} ({ws_sha[:12]}) | params={n_tot_p:,} (+{n_t2_p:,} Tier2) | "
        f"pins=57/57 | VS4A={len(vs4a_items)} Hard={len(arm3_hard_items)} DevComm={len(dev_comm_items)}",
        flush=True,
    )

    ev0 = base_tr._evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)
    print(
        f"[STEP    0] comb={ev0['combined_score']:.5f} vs4a={ev0['vs4a_score']:.5f} "
        f"(cln={ev0['vs4a_clean_m50']:.4f} prd={ev0['vs4a_prod_m50']:.4f} prt={ev0['vs4a_prot_m50']:.4f} "
        f"null={ev0['vs4a_null_fp']} sc={ev0['vs4a_sc_retrig_fp']} oct={ev0['vs4a_oct_null_fp']}) | "
        f"hard(m50={ev0['hard_mean_m50']:.4f} fr={ev0['hard_mean_fr']:.4f} m2FP={ev0['m2_ghost_fp']} apFP={ev0['autopan_retrig_fp']}) | "
        f"devComm={ev0['dev_comm_fr_f1']:.4f}",
        flush=True,
    )

    # Anchor ONLY pretrained trunk params to warm-start (free Tier 2 params to learn!)
    ref_trunk_params: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    trunk_params: List[torch.nn.Parameter] = []
    tier2_params: List[torch.nn.Parameter] = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n in t2_names:
            tier2_params.append(p)
        else:
            trunk_params.append(p)
            if b4_l2_anchor > 0.0 and p.is_floating_point():
                ref_trunk_params.append((p, p.detach().clone()))

    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": lr_trunk, "weight_decay": 1e-4},
            {"params": tier2_params, "lr": lr_tier2, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.999),
    )

    def _lr_scale(st: int) -> float:
        if st <= warmup:
            return float(st) / float(max(1, warmup))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _save_ckpt(path: Path, st: int, score: float, ev_dict: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "tier2_b4_ckpt_v1.0",
                "model_variant": model_variant,
                "arm": arm_l,
                "tier2_cfg": dict(model.tier2_cfg),
                "step": int(st),
                "combined_score": float(score),
                "warm_start_path": str(ws_p.name),
                "warm_start_sha256": ws_sha,
                "d_model": 256,
                "n_heads": 8,
                "n_emb_sym": 16,
                "n_emb_anti": 12,
                "selector_metrics": ev_dict,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            str(path),
        )

    best_score = float(ev0["combined_score"])
    best_step = 0
    best_ev = dict(ev0)
    _save_ckpt(out_best, 0, best_score, ev0)

    s4a_cfg = json.loads((base_tr._S4A_DIR / "STAGE4A_RUN_CONFIG.json").read_text(encoding="utf-8"))
    lcfg = dict(s4a_cfg["training"]["loss_terms"])
    lcfg["octave_contrast_weight"] = 0.70
    rng_tr = np.random.default_rng(seed + 77)
    s4a_idx = 0
    hard_idx = 0

    def _sample_one() -> Dict[str, Any]:
        nonlocal s4a_idx, hard_idx
        u = float(rng_tr.random())
        if u < 0.30:
            s_seed = 42_600_000 + s4a_idx * 43 + 19
            s4a_idx += 1
            wav, gt, meta = s4d.generate_stage4a_train_clip(train_bank, rc_train, seed=s_seed, dur_s=6.0, sr=base_tr.SR_DEFAULT)
            targs = _build_targets_stage4a(gt, meta, n_frames, hop_s=base_tr.HOP_S, precision_arm=False)
            targs["wav"] = wav
            return targs
        elif u < 0.60:
            r_u = (u - 0.30) / 0.30
            if r_u < 0.46:
                reg = "wide_dark_chorus_autopan_pad"
            elif r_u < 0.63:
                reg = "sepfree_k2_k3_unsplit"
            elif r_u < 0.80:
                reg = "sepfree_notch_bleed"
            else:
                reg = "deep_dark_sub_bass"
            h_seed = 46_000_000 + hard_idx * 37 + 13
            hard_idx += 1
            wav, gt, meta = base_tr._generate_exact_gt_arm3_clip(train_bank, rc_train, seed=h_seed, regime=reg, dur_s=6.0, sr=base_tr.SR_DEFAULT)
            targs = _build_targets_stage4a(gt, meta, n_frames, hop_s=base_tr.HOP_S, precision_arm=False)
            targs["wav"] = wav
            return targs
        elif u < 0.85:
            return base_tr._build_commercial_mix_sample(inner_train_clips, rng_tr, mode="commercial_k2_k3_mix", n_frames=n_frames, sr=base_tr.SR_DEFAULT)
        else:
            return base_tr._build_commercial_mix_sample(inner_train_clips, rng_tr, mode="commercial_single_consistency", n_frames=n_frames, sr=base_tr.SR_DEFAULT)

    def _collate(samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return {
            k: torch.from_numpy(np.stack([s[k] for s in samples], axis=0))
            for k in ("wav", "y_on", "y_off", "y_fr", "w_on_pos", "w_off_pos", "w_fr_pos", "w_on_neg", "w_off_neg", "w_fr_neg", "note_mat", "n_notes", "dg_id")
        }

    eval_history: List[Dict[str, Any]] = [{"step": 0, **ev0}]
    loss_acc: Dict[str, List[float]] = {}
    nf_steps = 0

    torch.cuda.reset_peak_memory_stats(dev)
    model.train()
    for st in range(1, steps + 1):
        sc = _lr_scale(st)
        opt.param_groups[0]["lr"] = lr_trunk * sc
        opt.param_groups[1]["lr"] = lr_tier2 * sc
        opt.zero_grad(set_to_none=True)

        step_nf = False
        for _ in range(grad_accum):
            b = _collate([_sample_one() for _ in range(batch_size)])
            wav_b = b["wav"].to(dev, non_blocking=True)
            y_on_b = b["y_on"].to(dev, non_blocking=True)
            y_off_b = b["y_off"].to(dev, non_blocking=True)
            y_fr_b = b["y_fr"].to(dev, non_blocking=True)
            wop_b = b["w_on_pos"].to(dev, non_blocking=True)
            wofp_b = b["w_off_pos"].to(dev, non_blocking=True)
            wfp_b = b["w_fr_pos"].to(dev, non_blocking=True)
            won_b = b["w_on_neg"].to(dev, non_blocking=True)
            wof_b = b["w_off_neg"].to(dev, non_blocking=True)
            wfr_b = b["w_fr_neg"].to(dev, non_blocking=True)
            nm_b = b["note_mat"].to(dev, non_blocking=True)
            nn_b = b["n_notes"].to(dev, non_blocking=True)
            dg_b = b["dg_id"].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wav_b)
                T = min(int(out["onset_logit"].shape[1]), int(y_on_b.shape[1]))
                m_ex = dg_b < 8
                m_cm = dg_b >= 8
                all_ex = bool(m_ex.all().item())
                all_cm = bool(m_cm.all().item())
                B_tot = float(max(1, int(dg_b.shape[0])))
                loss_parts: List[torch.Tensor] = []
                stats: Dict[str, float] = {}

                if all_ex or bool(m_ex.any().item()):
                    if all_ex:
                        out_ex = out
                        yo_x, yof_x, yf_x = y_on_b, y_off_b, y_fr_b
                        wop_x, wofp_x, wfp_x = wop_b, wofp_b, wfp_b
                        won_x, wof_x, wfr_x = won_b, wof_b, wfr_b
                        nm_x, nn_x, dg_x = nm_b, nn_b, dg_b
                        frac_ex = 1.0
                    else:
                        out_ex = {k: v[m_ex] for k, v in out.items()}
                        yo_x, yof_x, yf_x = y_on_b[m_ex], y_off_b[m_ex], y_fr_b[m_ex]
                        wop_x, wofp_x, wfp_x = wop_b[m_ex], wofp_b[m_ex], wfp_b[m_ex]
                        won_x, wof_x, wfr_x = won_b[m_ex], wof_b[m_ex], wfr_b[m_ex]
                        nm_x, nn_x, dg_x = nm_b[m_ex], nn_b[m_ex], dg_b[m_ex]
                        frac_ex = float(m_ex.sum().item()) / B_tot
                    l_ex, st_ex, _ = _compute_loss_stage4a(
                        out_ex, yo_x, yof_x, yf_x,
                        wop_x, wofp_x, wfp_x, won_x, wof_x, wfr_x,
                        nm_x, nn_x, dg_x, lcfg,
                    )
                    p_on_ex = torch.sigmoid(out_ex["onset_logit"][:, :T])
                    p_fr_ex = torch.sigmoid(out_ex["frame_logit"][:, :T])
                    yf_ex = yf_x[:, :T]
                    yo_ex = yo_x[:, :T]
                    m2_terms: List[torch.Tensor] = []
                    for d_m2 in (-1, +1):
                        src_yf = _shift_pitch_tensor(yf_ex, -d_m2)
                        m2_ghost_m = (src_yf > 0.50) & (yf_ex < 0.20) & (yo_ex < 0.08)
                        if m2_ghost_m.any():
                            pm2 = F.relu(p_on_ex - 0.14).pow(2) + 0.85 * F.relu(p_fr_ex - 0.18).pow(2)
                            m2_terms.append((pm2 * m2_ghost_m.to(pm2.dtype)).sum() / (m2_ghost_m.to(pm2.dtype).sum() + 1.0))
                    # REDUCTION_OK: axis=2_directions_m2_loss | risk=asymmetric_direction | preserved=symmetric_pm1_ghost_loss_and_prot_jazz_m2_tracked
                    l_m2 = torch.stack(m2_terms).mean() if m2_terms else torch.zeros((), device=dev, dtype=l_ex.dtype)
                    loss_parts.append((l_ex + float(m2_contrast_weight) * l_m2) * frac_ex)
                    stats.update(st_ex)
                    stats["m2"] = float(l_m2.item())

                if all_cm or bool(m_cm.any().item()):
                    if all_cm:
                        yo_c, yof_c, yf_c = y_on_b[:, :T], y_off_b[:, :T], y_fr_b[:, :T]
                        on2_c, off2_c, fr2_c = out["onset_logit"][:, :T], out["offset_logit"][:, :T], out["frame_logit"][:, :T]
                        on1_c, off1_c, fr1_c = out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T]
                        frac_cm = 1.0
                    else:
                        yo_c, yof_c, yf_c = y_on_b[m_cm, :T], y_off_b[m_cm, :T], y_fr_b[m_cm, :T]
                        on2_c, off2_c, fr2_c = out["onset_logit"][m_cm, :T], out["offset_logit"][m_cm, :T], out["frame_logit"][m_cm, :T]
                        on1_c, off1_c, fr1_c = out["p1_onset_logit"][m_cm, :T], out["p1_offset_logit"][m_cm, :T], out["p1_frame_logit"][m_cm, :T]
                        frac_cm = float(m_cm.sum().item()) / B_tot
                    w_on_c = 1.0 + 18.0 * yo_c
                    w_off_c = 1.0 + 14.0 * yof_c
                    w_fr_c = 1.0 + 5.0 * yf_c

                    def _soft_distill_3(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lo = (F.binary_cross_entropy_with_logits(on_l, yo_c, reduction="none") * w_on_c).mean()
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lof = (F.binary_cross_entropy_with_logits(off_l, yof_c, reduction="none") * w_off_c).mean()
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lf = (F.binary_cross_entropy_with_logits(fr_l, yf_c, reduction="none") * w_fr_c).mean()
                        return lo, lof, lf

                    lo2, lof2, lf2 = _soft_distill_3(on2_c, off2_c, fr2_c)
                    lo1, lof1, lf1 = _soft_distill_3(on1_c, off1_c, fr1_c)
                    l_cm = 0.75 * (2.0 * lo2 + 1.85 * lof2 + 1.0 * lf2 + 0.35 * (2.0 * lo1 + 1.85 * lof1 + 1.0 * lf1))
                    loss_parts.append(l_cm * frac_cm)
                    stats["cm_tot"] = float(l_cm.item())

                loss = sum(loss_parts) if len(loss_parts) > 1 else loss_parts[0]

            if not torch.isfinite(loss):
                step_nf = True
                nf_steps += 1
                break
            (loss / float(grad_accum)).backward()
            del out, loss, loss_parts, wav_b, y_on_b, y_off_b, y_fr_b
            for k, v in stats.items():
                loss_acc.setdefault(k, []).append(v)

        if step_nf:
            opt.zero_grad(set_to_none=True)
            print(f"[WARN STEP {st}] Non-finite loss skipped!", flush=True)
            continue

        if b4_l2_anchor > 0.0 and ref_trunk_params:
            with torch.no_grad():
                for p, p0 in ref_trunk_params:
                    if p.grad is not None:
                        p.grad.add_(p.detach() - p0, alpha=2.0 * b4_l2_anchor)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        if st % 50 == 0 or st == steps:
            # REDUCTION_OK: axis=50_step_log_window | risk=single_step_spike | preserved=nonfinite_hard_checked_every_step_and_per_term_logged
            lm = {k: round(float(np.mean(v)), 4) for k, v in loss_acc.items()}
            el = round(time.perf_counter() - t0, 1)
            vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
            t2_norm = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in tier2_params))
            print(
                f"[STEP {st:4d}/{steps}] lr={lr_trunk*sc:.1e}/{lr_tier2*sc:.1e} t={el:6.1f}s "
                f"vram={vram_mb:.0f}MB t2_norm={t2_norm:.3f} loss={lm}",
                flush=True,
            )
            loss_acc.clear()

        if st % eval_every == 0 or st == steps:
            ev_c = base_tr._evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)
            eval_history.append({"step": st, **ev_c})
            if ev_c["combined_score"] > best_score:
                best_score = float(ev_c["combined_score"])
                best_step = int(st)
                best_ev = dict(ev_c)
                _save_ckpt(out_best, st, best_score, ev_c)
            print(
                f"  >>> [SEL step={st:4d}] comb={ev_c['combined_score']:.5f} (best={best_score:.5f}@{best_step}) | "
                f"vs4a={ev_c['vs4a_score']:.5f} (cln={ev_c['vs4a_clean_m50']:.4f} prd={ev_c['vs4a_prod_m50']:.4f} "
                f"prt={ev_c['vs4a_prot_m50']:.4f} null={ev_c['vs4a_null_fp']} sc={ev_c['vs4a_sc_retrig_fp']}) | "
                f"hard(m50={ev_c['hard_mean_m50']:.4f} fr={ev_c['hard_mean_fr']:.4f} m2FP={ev_c['m2_ghost_fp']} apFP={ev_c['autopan_retrig_fp']}) | "
                f"devComm={ev_c['dev_comm_fr_f1']:.4f}",
                flush=True,
            )
            model.train()

    _save_ckpt(out_last, steps, eval_history[-1]["combined_score"], eval_history[-1])

    ck_b = torch.load(str(out_best), map_location=dev, weights_only=False)
    model.load_state_dict(ck_b["model_state"], strict=True)
    model.eval()
    sym_post = s4g.verify_model_symmetries(model, dev)
    assert sym_post["all_invariants_exact_zero"], f"Post-train symmetry fail: {sym_post}"

    peak_train_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert nf_steps == 0, f"Non-finite steps: {nf_steps}"

    del opt, ref_trunk_params
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        _w_inf = torch.randn((1, 6 * base_tr.SR_DEFAULT, 2), device=dev, dtype=torch.float32) * 0.1
        _ = model(_w_inf)
        del _w_inf
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert peak_vram_mb <= 4500.0, f"Inference VRAM {peak_vram_mb:.1f} MB > 4.5 GB!"
    assert peak_train_vram_mb <= 4500.0, f"Train VRAM {peak_train_vram_mb:.1f} MB > 4.5 GB!"

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_post == pins_pre and pins_post["ok"] and pins_post["n_verified"] == 57
    assert base_tr._sha256_file(ws_p) == ws_sha, "Warm-start checkpoint mutated!"
    assert s4g.count_pycache_under_studies() == 0

    best_sha = base_tr._sha256_file(out_best)
    manifest = {
        "schema": "tier2_b4_manifest_v1.0",
        "model_variant": model_variant,
        "arm": arm_l,
        "tier2_cfg": dict(model.tier2_cfg),
        "checkpoint_path": str(out_best.resolve()),
        "checkpoint_sha256": best_sha,
        "warm_start_path": str(ws_p.resolve()),
        "warm_start_sha256": ws_sha,
        "val_train_overlap": staged_man["val_train_overlap"],
        "frozen_pins_verified": int(pins_post["n_verified"]),
        "frozen_pins_pre_eq_post": True,
        "symmetries_pre": sym_pre,
        "symmetries_post": sym_post,
        "training_config": {
            "steps": int(steps),
            "eval_every": int(eval_every),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr_trunk": float(lr_trunk),
            "lr_tier2": float(lr_tier2),
            "warmup": int(warmup),
            "b4_l2_anchor": float(b4_l2_anchor),
            "m2_contrast_weight": float(m2_contrast_weight),
            "seed": int(seed),
            "best_step": int(best_step),
        },
        "step0_selector": ev0,
        "best_selector": best_ev,
        "eval_history": eval_history,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_train_vram_mb": round(peak_train_vram_mb, 2),
        "nonfinite_steps": int(nf_steps),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    assert s4g.count_nonfinite(manifest) == 0
    out_man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Tier2-{arm_l}] COMPLETE -> {out_best.name} (sha={best_sha[:16]}) | best_step={best_step} | "
        f"comb {ev0['combined_score']:.5f} -> {best_ev['combined_score']:.5f} | "
        f"vs4a {ev0['vs4a_score']:.5f} -> {best_ev['vs4a_score']:.5f} | "
        f"hard_fr {ev0['hard_mean_fr']:.4f} -> {best_ev['hard_mean_fr']:.4f} | "
        f"devComm {ev0['dev_comm_fr_f1']:.4f} -> {best_ev['dev_comm_fr_f1']:.4f} | "
        f"InfVRAM={peak_vram_mb:.0f}MB TrVRAM={peak_train_vram_mb:.0f}MB pins=57/57 wall={manifest['wall_s']}s",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Leakage Controlled Tier 2 B4 A/B Trainer")
    ap.add_argument("--arm", required=True, choices=("ewald_nope", "ewald_zeeman"))
    ap.add_argument("--warm-start", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-trunk", type=float, default=4.0e-5)
    ap.add_argument("--lr-tier2", type=float, default=4.0e-4)
    ap.add_argument("--warmup", type=int, default=45)
    ap.add_argument("--b4-l2-anchor", type=float, default=4.0e-4)
    ap.add_argument("--m2-contrast-weight", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=620101)
    args = ap.parse_args()
    train_tier2_arm(
        arm=args.arm,
        warm_start_path=args.warm_start,
        steps=int(args.steps),
        eval_every=int(args.eval_every),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        lr_trunk=float(args.lr_trunk),
        lr_tier2=float(args.lr_tier2),
        warmup=int(args.warmup),
        b4_l2_anchor=float(args.b4_l2_anchor),
        m2_contrast_weight=float(args.m2_contrast_weight),
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
