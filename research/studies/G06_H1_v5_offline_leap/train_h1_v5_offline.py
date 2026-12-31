#!/usr/bin/env python3
"""Unified Offline Stage 2 GPU Trainer for `H1 v5` Controlled `1`-Factor Head-to-Head (`--arch v31` vs `--arch res2pass`).

Strictly compliant with Director Entry 111 (`D-E111-G1`, `D-E111-3`) & Custodian `#1059`:
- ZERO `G06 dev` reads, ZERO `blind_v*` reads, ZERO `TimGM6mb` reads, ZERO `UNSEEN_VAL_SYNTH` usage!
- OS-level `sys.addaudithook` installed in BOTH main process and every DataLoader worker blocking all
  benchmark audio, private banks, private custody partitions, `TimGM6mb`, `.sfz`, `AB-Lab`, `immutable_export`.
- Identical `v5_data_lab.py` 3-pillar disjoint training stream (`GeneralUser-GS` + `TRAIN_SYNTH_PROFILES`
  + explicit `RT60 = 1.0-2.2 s / -13..-4 dB` diffuse reverb-tail rest supervision + `15%` frozen `synth_lab_v2`),
  identical seed, batch size, steps, and loss guards across BOTH architectures:
  - `--arch v31`: Byte-frozen `2.38M` `StereoHarmNetV31` (`v5-data-only` `1`-factor control).
  - `--arch res2pass`: `StereoHarmNetV5Res2Pass` (`~4.4M` 2-pass differentiable harmonic-residual + multi-horizon slow-swell).
- Checkpoint selection runs strictly on within-train-domain `VS5_01..VS5_24` (combining `M50`, `Off50`, `ARI`,
  `ExactK`, and a hard rest-FP penalty). Atomic verbatim `coordination/board.json` GPU lock & restore in `finally`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "G06_H1_v4_real_sf2"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V4_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import v5_data_lab as v5d
from h1_v31_model import StereoHarmNetV31, transcribe_waveform_v31
from h1_v5_res2pass_model import StereoHarmNetV5Res2Pass
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, SR_DEFAULT
from train_h1_v31 import _ari_from_pairs, _build_targets_v31, _compute_loss_v31, _frame_f1_100ms, _greedy_match_f1

EXPECTED_FROZEN_SHAS: Dict[str, Tuple[Path, str]] = {
    "stereo_frontend_v31.py": (_V31_DIR / "stereo_frontend_v31.py", "f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25"),
    "h1_v31_model.py": (_V31_DIR / "h1_v31_model.py", "aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d"),
    "train_h1_v31.py": (_V31_DIR / "train_h1_v31.py", "16a51c12df9c05c369fcad3b4ab167ff36fb53a78fe63ad23e75a70d6822ef46"),
    "synth_lab.py": (_V2_DIR / "synth_lab.py", sfl.SYNTH_V2_SHA),
    "sf2_real_lab_v4.py": (_V4_DIR / "sf2_real_lab_v4.py", "e48e86c4f9607a0731fbf71c1b6299cc52ca677b4de478d5df16ad722747c234"),
    "GeneralUser-GS.sf2": (_ROOT_DIR / sfl.TRAIN_SF2_REL, sfl.TRAIN_SF2_SHA),
}

_AUDIT_INSTALLED = False
_BLOCK_TOKENS = (
    "timgm6mb",
    ".sfz",
    "soundfonts",
    "general_separator_bank",
    "expansion_bank",
    "custodian_" + "private",
    "blind_v",
    "tier_a_dev",
    "tier_b_dev",
    "benchmarks/g0",
    "benchmarks\\g0",
    "ab-lab",
    "immutable_export",
)


def install_train_v5_audit_guard(tag: str) -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[{tag}] Offline Stage 2 guard blocked forbidden access: {args[0]}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_targets_v5(
    gt_notes: Sequence[Dict[str, Any]],
    rest_windows_s: Sequence[Sequence[float]],
    n_frames: int,
    hop_s: float = HOP_S,
) -> Dict[str, np.ndarray]:
    """Exact `v3.1` targets + explicit post-release reverb-tail `w_fr_neg` & rest-window suppression."""
    t = _build_targets_v31(gt_notes, n_frames, hop_s=hop_s)
    y_fr = t["y_fr"]
    y_on = t["y_on"]
    w_fr_neg = t["w_fr_neg"]
    w_on_neg = t["w_on_neg"]

    # Explicit post-release frame suppression (`30..1200 ms` after every note offset where `y_fr == 0`)
    for ev in gt_notes:
        k = int(ev["pitch_midi"]) - MIDI_LO
        if not (0 <= k < N_KEYS):
            continue
        f_off = max(1, min(n_frames, int(round(float(ev["offset_s"]) / hop_s))))
        f0 = min(n_frames, f_off + 3)
        f1 = min(n_frames, f_off + 120)
        if f1 > f0:
            w_fr_neg[f0:f1, k] = np.maximum(w_fr_neg[f0:f1, k], 4.0)

    # Strong all-key suppression inside explicit diffuse reverb-tail rest windows (`swFP -> 0`)
    for r0, r1 in rest_windows_s:
        f0 = max(0, min(n_frames, int(math.floor(float(r0) / hop_s))))
        f1 = max(f0, min(n_frames, int(math.ceil(float(r1) / hop_s))))
        if f1 > f0:
            w_fr_neg[f0:f1, :] = np.maximum(w_fr_neg[f0:f1, :], 5.0)
            w_on_neg[f0:f1, :] = np.maximum(w_on_neg[f0:f1, :], 5.0)

    t["w_fr_neg"] = np.where(y_fr > 0.5, 1.0, w_fr_neg)
    t["w_on_neg"] = np.where(y_on > 0.05, 1.0, w_on_neg)
    return t


class DisjointV5Dataset(IterableDataset):
    """Streaming 3-pillar disjoint training dataset (strictly `GeneralUser-GS` + `TRAIN_SYNTH` + `synth_v2`)."""

    def __init__(self, base_seed: int = 52_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        install_train_v5_audit_guard("TRAIN-H1V5-WORKER")
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        idx = wid
        while True:
            seed = self.base_seed + idx * 29 + 13
            idx += nw
            # Every 12th sample is a dedicated G06_SW-style RT60=1.2..2.2s reverb-tail rest clip padded to 6.0s!
            if (idx % 12) == 0:
                rng_r = np.random.default_rng(seed)
                rt60 = float(rng_r.uniform(1.1, 2.2))
                wdb = float(rng_r.choice([-12.0, -8.0, -5.0, -3.5]))
                if (idx % 24) == 0:
                    w_c, gt, meta = v5d.generate_reverb_rest_control_clip(
                        bank, None, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr
                    )
                else:
                    prof = v5d.TRAIN_SYNTH_PROFILES[int(rng_r.integers(0, len(v5d.TRAIN_SYNTH_PROFILES)))]
                    w_c, gt, meta = v5d.generate_reverb_rest_control_clip(
                        None, prof, seed=seed, rt60_s=rt60, wet_db=wdb, dur_s=self.dur_s, sr=self.sr
                    )
                wav = w_c
                # Extend rest window to full clip end (`1.85..5.95 s`)
                meta["rest_windows_s"] = [[1.85, round(self.dur_s - 0.05, 3)]]
            else:
                wav, gt, meta = v5d.generate_v5_mix(
                    bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed, dur_s=self.dur_s, sr=self.sr
                )
            targs = _build_targets_v5(gt, meta.get("rest_windows_s", []), self.n_frames, hop_s=HOP_S)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
            )


def _compute_loss_v5(
    out: Dict[str, torch.Tensor],
    y_on: torch.Tensor, y_off: torch.Tensor, y_fr: torch.Tensor,
    w_on_neg: torch.Tensor, w_off_neg: torch.Tensor, w_fr_neg: torch.Tensor,
    note_mat: torch.Tensor, note_pan: torch.Tensor, n_notes: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact `v3.1` loss + Pass-1 auxiliary & forward-harmonic reconstruction loss when `p1_*` keys exist."""
    tot, info = _compute_loss_v31(out, y_on, y_off, y_fr, w_on_neg, w_off_neg, w_fr_neg, note_mat, note_pan, n_notes)
    if "p1_onset_logit" in out:
        T = min(int(out["p1_onset_logit"].shape[1]), int(y_on.shape[1]))
        yo = y_on[:, :T]; yof = y_off[:, :T]; yf = y_fr[:, :T]
        won = w_on_neg[:, :T]; wof = w_off_neg[:, :T]; wfr = w_fr_neg[:, :T]
        l_on1 = (F.binary_cross_entropy_with_logits(out["p1_onset_logit"][:, :T], yo, reduction="none") * torch.where(yo > 0.05, torch.full_like(yo, 22.0), won)).mean()
        l_off1 = (F.binary_cross_entropy_with_logits(out["p1_offset_logit"][:, :T], yof, reduction="none") * torch.where(yof > 0.05, torch.full_like(yof, 20.0), wof)).mean()
        l_fr1 = (F.binary_cross_entropy_with_logits(out["p1_frame_logit"][:, :T], yf, reduction="none") * torch.where(yf > 0.5, torch.full_like(yf, 4.0), wfr)).mean()
        l_p1 = 2.0 * l_on1 + 1.5 * l_off1 + 1.0 * l_fr1
        l_rec = F.smooth_l1_loss(out["s_hat_p1"][:, :T], out["log_s0_med"][:, :T], beta=0.05)
        tot = tot + 0.40 * l_p1 + 0.15 * l_rec
        info["p1"] = float(l_p1.item())
        info["rec"] = float(l_rec.item())
        info["tot"] = float(tot.item())
    return tot, info


def evaluate_vs5_suite(model: torch.nn.Module, items: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    """Evaluate within-train-domain `VS5_01..VS5_24` selection suite (including `rest_fp` on `VS5_17..24`)."""
    model.eval()
    m50s, offs, frs, aris = [], [], [], []
    ex_k = k_cnt = 0
    rest_fp_tot = 0
    for it in items:
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev_m = transcribe_waveform_v31(model, wav, device=device, sr=sr, use_merge=True)
        if it["group"] == "rest_ctrl":
            rest_fp_tot += v5d.count_rest_fp_97(ev_m, it["meta"].get("rest_windows_s", []), dur_s)
            continue
        f50, _, p50 = _greedy_match_f1(gt, ev_m, 0.050, False)
        foff, _, _ = _greedy_match_f1(gt, ev_m, 0.050, True)
        ffr = _frame_f1_100ms(gt, ev_m, dur_s)
        m50s.append(f50); offs.append(foff); frs.append(ffr)
        k_gt = len({int(g["track_id"]) for g in gt})
        k_hat = len({int(e["track_id"]) for e in ev_m}) if ev_m else 0
        if k_gt >= 1:
            k_cnt += 1
            if k_hat == k_gt:
                ex_k += 1
        if k_gt >= 2:
            a = _ari_from_pairs(gt, ev_m, p50)
            if a is not None:
                aris.append(a)
    m50 = float(np.mean(m50s)) if m50s else 0.0
    off50 = float(np.mean(offs)) if offs else 0.0
    fr100 = float(np.mean(frs)) if frs else 0.0
    ari = float(np.mean(aris)) if aris else 0.0
    exk_r = float(ex_k) / max(1, k_cnt)
    # Composite heavily penalizes any reverb-tail rest FP (`swFP -> 0`)!
    comp = 0.45 * m50 + 0.20 * off50 + 0.25 * ari + 0.10 * exk_r - 0.015 * float(rest_fp_tot)
    return {
        "m50": round(m50, 4),
        "off50": round(off50, 4),
        "fr100": round(fr100, 4),
        "ari": round(ari, 4),
        "exact_k": f"{ex_k}/{k_cnt}",
        "rest_fp": int(rest_fp_tot),
        "composite": round(comp, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, required=True, choices=["v31", "res2pass"])
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--base-seed", type=int, default=52_000_000)
    ap.add_argument("--out-ckpt", type=str, required=True)
    ap.add_argument("--log-file", type=str, required=True)
    args = ap.parse_args()

    install_train_v5_audit_guard(f"TRAIN-V5-{args.arch.upper()}")
    for name, (fp, exp_sha) in EXPECTED_FROZEN_SHAS.items():
        got = _sha256_file(fp)
        assert got == exp_sha, f"Frozen SHA mismatch on {name}: got={got} exp={exp_sha}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(55001)
    np.random.seed(55001)

    board_p = _ROOT_DIR / "coordination" / "board.json"
    board_orig: Optional[bytes] = None
    board_before: Optional[Dict[str, Any]] = None
    board_own: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()

    try:
        if board_p.is_file():
            sp = importlib.util.spec_from_file_location("coord_board_v5", str(_ROOT_DIR / "coordination" / "board.py"))
            assert sp is not None and sp.loader is not None
            bmod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(bmod)
            with bmod.transaction() as bd:
                if "gpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json gpu slot occupied: {bd['active']['gpu']}")
                board_orig = board_p.read_bytes()
                board_before = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("gpu"))
                board_own = {"agent": "gemini", "task": f"train_h1_v5_{args.arch}", "pid": os.getpid()}
                bd["active"]["gpu"] = dict(board_own)

        t_start = time.time()
        train_bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        vs5_suite = v5d.build_vs5_selection_suite(train_bank, sr=SR_DEFAULT)

        arch_cfg = {"d_model": 192, "n_heads": 6, "n_emb_sym": 10, "n_emb_anti": 8, "sr": SR_DEFAULT}
        if args.arch == "v31":
            model: torch.nn.Module = StereoHarmNetV31(**arch_cfg).to(device)
        else:
            model = StereoHarmNetV5Res2Pass(**arch_cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[train_h1_v5] arch={args.arch} params={n_params:,} steps={args.steps} "
            f"eff_batch={args.batch_size * args.grad_accum} lr={args.lr} VS5={len(vs5_suite)} "
            f"device={torch.cuda.get_device_name(0)}",
            flush=True,
        )

        ds = DisjointV5Dataset(base_seed=args.base_seed, dur_s=6.0, sr=SR_DEFAULT)
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=True, persistent_workers=(args.workers > 0),
        )
        it_loader = iter(loader)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warmup = min(150, max(1, args.steps // 14))

        def _lr_mult(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
        scaler = torch.amp.GradScaler("cuda")

        best_comp = -1e9
        best_step = 0
        best_metrics: Dict[str, Any] = {}
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        out_ckpt = Path(args.out_ckpt)
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists():
            log_path.unlink()

        run_acc: Dict[str, float] = {}
        run_n = 0

        for step in range(1, args.steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                wav, y_on, y_off, y_fr, w_on, w_off, w_fr, nm, npan, nn_t = next(it_loader)
                wav = wav.to(device, non_blocking=True)
                y_on = y_on.to(device, non_blocking=True)
                y_off = y_off.to(device, non_blocking=True)
                y_fr = y_fr.to(device, non_blocking=True)
                w_on = w_on.to(device, non_blocking=True)
                w_off = w_off.to(device, non_blocking=True)
                w_fr = w_fr.to(device, non_blocking=True)
                nm = nm.to(device, non_blocking=True)
                npan = npan.to(device, non_blocking=True)
                nn_t = nn_t.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(wav)
                    loss, linfo = _compute_loss_v5(out, y_on, y_off, y_fr, w_on, w_off, w_fr, nm, npan, nn_t)
                    loss_scaled = loss / float(args.grad_accum)
                scaler.scale(loss_scaled).backward()
                for k, v in linfo.items():
                    run_acc[k] = run_acc.get(k, 0.0) + v
                run_n += 1

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            if step % 100 == 0 or step == 1:
                avg = {k: round(v / max(1, run_n), 4) for k, v in run_acc.items()}
                vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                print(
                    f"[step {step:4d}/{args.steps}] lr={sched.get_last_lr()[0]:.2e} "
                    f"loss={avg} vram={vram_gb:.2f}GB t={time.time() - t_start:.1f}s",
                    flush=True,
                )
                run_acc = {}
                run_n = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_vs5_suite(model, vs5_suite, device=device)
                is_best = ev["composite"] > best_comp
                rec = {"step": step, "elapsed_s": round(time.time() - t_start, 1), "vs5": ev, "is_best": is_best}
                with log_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"  [EVAL step {step:4d}] VS5: M50={ev['m50']:.4f} Off50={ev['off50']:.4f} "
                    f"ARI={ev['ari']:.4f} ExK={ev['exact_k']} restFP={ev['rest_fp']} "
                    f"comp={ev['composite']:.4f} {'<-- BEST' if is_best else ''}",
                    flush=True,
                )
                if is_best:
                    best_comp = ev["composite"]
                    best_step = step
                    best_metrics = ev
                    torch.save(
                        {
                            "arch_name": args.arch,
                            "arch": arch_cfg,
                            "step": step,
                            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "vs5_metrics": ev,
                            "n_params": n_params,
                            "base_seed": args.base_seed,
                        },
                        str(out_ckpt),
                    )

        print(
            f"[train_h1_v5 DONE] arch={args.arch} best_step={best_step} best_comp={best_comp:.4f} "
            f"metrics={best_metrics} ckpt_sha={_sha256_file(out_ckpt)[:16]} wall={time.time() - t_start:.1f}s",
            flush=True,
        )
    finally:
        try:
            if bmod is not None and board_orig is not None and board_before is not None and board_own is not None:
                with bmod.transaction() as bd:
                    if bd.get("active", {}).get("gpu") == board_own:
                        del bd["active"]["gpu"]
                    if bd == board_before:
                        tmp = board_p.with_suffix(".json.tmp")
                        tmp.write_bytes(board_orig)
                        os.replace(tmp, board_p)
        finally:
            board_stack.close()


if __name__ == "__main__":
    main()
