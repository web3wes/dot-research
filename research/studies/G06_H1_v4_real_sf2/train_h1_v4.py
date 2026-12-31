#!/usr/bin/env python3
"""Path B Disjoint Real-Instrument GPU Trainer for `H1-StereoHarmNet v4.0` (Strict `1`-Factor Test).

Custodian `#1059` `DISJOINT CLEAR` Compliance:
- Reuses byte-frozen `stereo_frontend_v31.py` (`f6dbcbd9...`, exact `v2` `-40 dB`, `336` bins, IEEE-754 `0.0`),
  byte-frozen `h1_v31_model.py` (`aebfc4a1...`, `2.38M` Axial + crisp `v2` measured-only decoder + `E105-R1/R2`),
  and exact `v2` `4` anti-FP/offset/embedding loss guards (`_build_targets_v31` & `_compute_loss_v31`).
- ONLY ONE FACTOR CHANGED: Training generator mixes `80%` disjoint multi-sampled real instruments from
  `GeneralUser-GS.sf2` (`9575028c...`, melodic bank 0) + `pedalboard` studio FX + `20%` byte-frozen
  pure-math `synth_lab.py` (`091bfcc0...`, `v2`).
- Installs strict OS `sys.addaudithook` in BOTH main process and every DataLoader worker blocking:
  `TimGM6mb` (validation-only!), `.sfz`, `soundfonts`, `general_separator_bank`, `expansion_bank`,
  `custodian_private`, `blind_v`, `tier_a_dev`, `tier_b_dev`, `benchmarks/g0`, `ab-lab`, `immutable_export`.
- Selects strictly on within-bank `VS01..VS24` (`GeneralUser-GS.sf2`); `TimGM6mb.sf2` (`R01..R24`) is NEVER touched!
- Atomic verbatim `coordination/board.json` GPU lock & restore in `finally`.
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
from typing import Any, Dict, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
_V2_DIR = _THIS_DIR.parent / "G06_H1_joint_scene"
_ROOT_DIR = _THIS_DIR.parents[3]
for _d in (str(_THIS_DIR), str(_V31_DIR), str(_V2_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

import sf2_real_lab_v4 as sfl
import synth_lab as synth_v2
from h1_v31_model import StereoHarmNetV31
from stereo_frontend_v31 import HOP_S, SR_DEFAULT
from train_h1_v31 import _build_targets_v31, _compute_loss_v31, evaluate_suite_v31

EXPECTED_FROZEN_SHAS: Dict[str, Tuple[Path, str]] = {
    "stereo_frontend_v31.py": (_V31_DIR / "stereo_frontend_v31.py", "f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25"),
    "h1_v31_model.py": (_V31_DIR / "h1_v31_model.py", "aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d"),
    "train_h1_v31.py": (_V31_DIR / "train_h1_v31.py", "16a51c12df9c05c369fcad3b4ab167ff36fb53a78fe63ad23e75a70d6822ef46"),
    "synth_lab.py": (_V2_DIR / "synth_lab.py", sfl.SYNTH_V2_SHA),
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


def install_train_v4_audit_guard(tag: str) -> None:
    """Enforce `#1059` Path B custody boundary at OS `open` / `os.scandir` level."""
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, args: Any) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat"):
            if args and isinstance(args[0], (str, os.PathLike)):
                s = str(args[0]).lower()
                for tok in _BLOCK_TOKENS:
                    if tok in s:
                        raise PermissionError(f"[{tag}] Path B audit guard blocked forbidden access: {args[0]}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class DisjointRealSF2DatasetV4(IterableDataset):
    """Streaming `80%` `GeneralUser-GS.sf2` + `20%` `synth_lab_v2` dataset (disjoint seeds `>= 42_000_000`)."""

    def __init__(self, base_seed: int = 42_000_000, dur_s: float = 6.0, sr: int = SR_DEFAULT, sf2_frac: float = 0.80) -> None:
        super().__init__()
        self.base_seed = int(base_seed)
        self.dur_s = float(dur_s)
        self.sr = int(sr)
        self.sf2_frac = float(sf2_frac)
        self.n_frames = int(round(dur_s / HOP_S)) + 1

    def __iter__(self):
        install_train_v4_audit_guard("TRAIN-H1V4-WORKER")
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        idx = wid
        while True:
            seed = self.base_seed + idx * 23 + 11
            idx += nw
            # Deterministic 80% GeneralUser-GS.sf2 real multi-samples + 20% frozen synth_lab_v2
            if ((seed // 23) % 5) != 0:
                wav, gt, _ = sfl.generate_real_sf2_mix_v4(bank, seed=seed, dur_s=self.dur_s, sr=self.sr)
            else:
                wav_v2, gt_v2, _ = synth_v2.generate_random_training_mix(seed=seed, dur_s=self.dur_s, sr=self.sr)
                wav = wav_v2.astype(np.float32)
                gt = gt_v2
            targs = _build_targets_v31(gt, self.n_frames, hop_s=HOP_S)
            yield (
                wav, targs["y_on"], targs["y_off"], targs["y_fr"],
                targs["w_on_neg"], targs["w_off_neg"], targs["w_fr_neg"],
                targs["note_mat"], targs["note_pan"], targs["n_notes"],
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--base-seed", type=int, default=42_000_000)
    ap.add_argument("--out-ckpt", type=str, default=str(_THIS_DIR / "h1_v4_best.pt"))
    ap.add_argument("--log-file", type=str, default=str(_THIS_DIR / "train_h1_v4_log.jsonl"))
    args = ap.parse_args()

    install_train_v4_audit_guard("TRAIN-H1V4-MAIN")
    for name, (fp, exp_sha) in EXPECTED_FROZEN_SHAS.items():
        got = _sha256_file(fp)
        assert got == exp_sha, f"Frozen SHA mismatch on {name}: got={got} exp={exp_sha}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    board_p = _ROOT_DIR / "coordination" / "board.json"
    board_orig: Optional[bytes] = None
    board_before: Optional[Dict[str, Any]] = None
    board_own: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()

    try:
        if board_p.is_file():
            sp = importlib.util.spec_from_file_location("coord_board_v4", str(_ROOT_DIR / "coordination" / "board.py"))
            assert sp is not None and sp.loader is not None
            bmod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(bmod)
            with bmod.transaction() as bd:
                if "gpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json gpu slot occupied: {bd['active']['gpu']}")
                board_orig = board_p.read_bytes()
                board_before = copy.deepcopy(bd)
                board_stack.enter_context(bmod.lock("gpu"))
                board_own = {"agent": "gemini", "task": "train_h1_v4", "pid": os.getpid()}
                bd["active"]["gpu"] = dict(board_own)

        print("[train_h1_v4] Building within-bank Selection Suite VS01..VS24 (GeneralUser-GS.sf2; TimGM6mb strictly blocked!)...", flush=True)
        train_bank = sfl.load_train_sf2_bank(_ROOT_DIR)
        sel_suite = sfl.build_real_sf2_suite(train_bank, 41001, "VS")
        print(f"  GeneralUser-GS clean={len(train_bank.all_clean_progs)}, VS01..VS24 total_gt={sum(len(c['gt']) for c in sel_suite)}", flush=True)

        model = StereoHarmNetV31().to(device)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[train_h1_v4] StereoHarmNetV31 (v4.0 weights) params={n_par:,} ({n_par/1e6:.2f}M), steps={args.steps}, eff_batch={args.batch_size*args.grad_accum}x6.0s", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        warmup = 150

        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        ds = DisjointRealSF2DatasetV4(base_seed=args.base_seed, dur_s=6.0, sr=SR_DEFAULT)
        loader = DataLoader(
            ds, batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=True, prefetch_factor=2 if args.workers > 0 else None,
            persistent_workers=(args.workers > 0),
        )
        it_dl = iter(loader)
        t_start = time.perf_counter()
        log_p = Path(args.log_file)
        out_p = Path(args.out_ckpt)
        last_p = out_p.with_name(out_p.stem + "_last.pt")
        best_comp = -1.0
        running = {"tot": 0.0, "on": 0.0, "off": 0.0, "fr": 0.0, "emb": 0.0}
        n_acc = 0

        for step in range(1, args.steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            step_m = {k: 0.0 for k in running}
            for _ in range(args.grad_accum):
                batch = [t.to(device, non_blocking=True) for t in next(it_dl)]
                wav_b, yon_b, yoff_b, yfr_b, won_b, woff_b, wfr_b, nmat_b, npan_b, nn_b = batch
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    xs, xa, _ = model.frontend.extract(wav_b)
                    out = model.forward_features(xs, xa)
                    loss, md = _compute_loss_v31(out, yon_b, yoff_b, yfr_b, won_b, woff_b, wfr_b, nmat_b, npan_b, nn_b)
                    (loss / float(args.grad_accum)).backward()
                for k in step_m:
                    step_m[k] += md[k] / float(args.grad_accum)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            for k in running:
                running[k] += step_m[k]
            n_acc += 1

            if step % 50 == 0 or step in (1, 5):
                el = time.perf_counter() - t_start
                s_per = el / float(step)
                avg = {k: round(running[k] / max(n_acc, 1), 4) for k in running}
                vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                print(
                    f"[step {step:4d}/{args.steps}] lr={sched.get_last_lr()[0]:.2e} "
                    f"tot={avg['tot']:.4f} (on={avg['on']:.4f} off={avg['off']:.4f} fr={avg['fr']:.4f} emb={avg['emb']:.4f}) "
                    f"| vram={vram_gb:.2f}GB {s_per:.2f}s/st ETA={(args.steps - step)*s_per/60.0:.1f}m",
                    flush=True,
                )
                running = {k: 0.0 for k in running}
                n_acc = 0

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_suite_v31(model, sel_suite, device=device)
                assert ev["r1_ov_sh_np"] == [0, 0, 0], f"E105-R1 violation: {ev['r1_ov_sh_np']}"
                is_best = ev["composite"] > best_comp
                payload = {
                    "model_state": model.state_dict(),
                    "step": step,
                    "best_comp": max(best_comp, ev["composite"]),
                    "sel_eval": ev,
                    "train_sf2_sha256": sfl.TRAIN_SF2_SHA,
                    "synth_v2_sha256": sfl.SYNTH_V2_SHA,
                    "arch": {
                        "d_model": model.d_model, "n_heads": model.n_heads,
                        "n_emb_sym": model.n_emb_sym, "n_emb_anti": model.n_emb_anti,
                    },
                }
                if is_best:
                    best_comp = ev["composite"]
                    torch.save(payload, out_p)
                torch.save(payload, last_p)
                rec = {
                    "step": step,
                    "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    "is_best": is_best,
                    **{k: v for k, v in ev.items() if k != "per_clip"},
                }
                with log_p.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"  >>> VS01..VS24 EVAL step {step}: M50={ev['m50']:.4f} (P={ev['prec50']:.3f} R={ev['rec50']:.3f}) "
                    f"Off50={ev['off50']:.4f} Fr100={ev['fr100']:.4f} | ARI mrg={ev['ari_merged']:.4f} (raw={ev['ari_raw']:.4f}) "
                    f"ExK={ev['exact_k_merged']} (raw={ev['exact_k_raw']}) ovspl={ev['oversplit_merged']} | lag={ev['med_signed_lag_ms']:+.1f}ms "
                    f"R1={ev['r1_ov_sh_np']} | comp={ev['composite']:.4f} {'[NEW BEST!]' if is_best else ''}",
                    flush=True,
                )
        print(f"[train_h1_v4] DONE in {(time.perf_counter() - t_start)/60.0:.2f} min! best_comp={best_comp:.4f} -> {out_p}", flush=True)
    finally:
        if bmod is not None and board_orig is not None:
            try:
                with bmod.transaction() as bd:
                    if bd.get("active", {}).get("gpu") == board_own:
                        bd["active"].pop("gpu", None)
                if bd == board_before:
                    board_p.write_bytes(board_orig)
            finally:
                board_stack.close()


if __name__ == "__main__":
    main()
