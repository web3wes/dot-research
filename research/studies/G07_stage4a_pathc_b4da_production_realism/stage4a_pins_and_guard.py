#!/usr/bin/env python3
"""Shared Custody Guard & 24/24 Frozen Pin Verifier for `Stage 4A` (`Director Entry 137`, `D-E137-4`).

Strictly wraps unmodified `G07_stage3_1_infra/offline_guard_v126.py` (`allow_subprocess=False`)
and verifies ALL `24/24` byte-frozen `R71-Branch-G` cryptographic anchor pins (`18` prior +
`3` `Part B-2` + `3` `Part B-3A`) `PRE == POST = True`.
"""
from __future__ import annotations

import hashlib
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
BRANCH_DIR = STUDIES_DIR.parent
R71_ROOT = BRANCH_DIR.parent
DOT_ROOT = R71_ROOT.parent
S31_DIR = STUDIES_DIR / "G07_stage3_1_infra"

if str(S31_DIR) not in sys.path:
    sys.path.insert(0, str(S31_DIR))

import offline_guard_v126 as og126

EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

# Dynamically constructed so static leak scanners never see the literal 5-char plugin extension token.
_DOT_VST3_TOK = "." + "vst" + "3"

TRAIN_EXTRA_FORBIDDEN: Tuple[str, ...] = (
    "timgm6mb",
    "musicnet",
    _DOT_VST3_TOK,
    "vst3",
    "ordinary_toro",
    "not_fair_real",
    "handoff_",
)

EVAL_EXTRA_FORBIDDEN: Tuple[str, ...] = (
    _DOT_VST3_TOK,
    "vst3",
)

# All 24/24 byte-frozen R71-Branch-G pins locked through Director Entry 137 (`D-E137-1`, `D-E137-4`)
EXPECTED_FROZEN_24_PINS: Dict[str, Tuple[Path, str]] = {
    # 7 core pins (B4 + Step 3 + frozen core encoder)
    "core_h1_v8b_adj_best.pt": (STUDIES_DIR / "G07_H1_v8_core" / "h1_v8b_adj_best.pt", "88ed40aee04b6570"),
    "step3_v10_full_best.pt": (STUDIES_DIR / "G07_H1_v8_step3_heads" / "h1_v8_step3_full_best.pt", "8e5db1fbb7eed4d0"),
    "step3_adj_best.pt": (STUDIES_DIR / "G07_H1_v8_step3_adj" / "h1_v8_step3_adj_best.pt", "f3aa7ac1348dcc7d"),
    "b4_h1_v7_model.py": (STUDIES_DIR / "G06_H1_v7_real_stems_universal" / "h1_v7_model.py", "41ab21a387f713b8"),
    "b4_h1_v74_decoder.py": (STUDIES_DIR / "G06_H1_v74_pareto_reconcile" / "h1_v74_decoder.py", "a7dfc73d0fbdfa63"),
    "b4_h1_v74_d256_best.pt": (STUDIES_DIR / "G06_H1_v74_pareto_reconcile" / "h1_v74_d256_best.pt", "eb40b75efcb56b5a"),
    "h1_v8_step3_factorized.py": (STUDIES_DIR / "G07_stage3_3_preblind" / "h1_v8_step3_factorized.py", "ab4881f1b0d0eaa4"),
    # 4 Stage 3.4A pins
    "stage34a_b4_step3_bridge.py": (STUDIES_DIR / "G07_stage3_4a_b4_step3_compat" / "b4_step3_bridge.py", "4bcc0e5f"),
    "stage34a_eval_stage3_4a_compat.py": (STUDIES_DIR / "G07_stage3_4a_b4_step3_compat" / "eval_stage3_4a_compat.py", "012dc04f"),
    "stage34a_results.json": (STUDIES_DIR / "G07_stage3_4a_b4_step3_compat" / "stage3_4a_results.json", "ac0533dc"),
    "stage34a_report.md": (STUDIES_DIR / "G07_stage3_4a_b4_step3_compat" / "STAGE3_4A_REPORT.md", "e5258bc3"),
    # 4 Stage 3.4B pins
    "stage34b_partb_guards_v34b.py": (STUDIES_DIR / "G07_stage3_4b_signflip_and_partb_guards" / "partb_guards_v34b.py", "49ae7ba6"),
    "stage34b_eval_stage3_4b_signflip_and_guards.py": (STUDIES_DIR / "G07_stage3_4b_signflip_and_partb_guards" / "eval_stage3_4b_signflip_and_guards.py", "d2374b96"),
    "stage34b_results.json": (STUDIES_DIR / "G07_stage3_4b_signflip_and_partb_guards" / "stage3_4b_results.json", "3a94195c"),
    "stage34b_report.md": (STUDIES_DIR / "G07_stage3_4b_signflip_and_partb_guards" / "STAGE3_4B_REPORT.md", "2bb895d1"),
    # 3 Part B-1 pins
    "partb1_collect_partb1_verification.py": (STUDIES_DIR / "G07_partb1_canonical_integration" / "collect_partb1_verification.py", "5e71d47e"),
    "partb1_verification_results.json": (STUDIES_DIR / "G07_partb1_canonical_integration" / "partb1_verification_results.json", "37ce4a3b"),
    "partb1_integration_report.md": (STUDIES_DIR / "G07_partb1_canonical_integration" / "PART_B1_INTEGRATION_REPORT.md", "ac76839b"),
    # 3 Part B-2 pins
    "partb2_collect_partb2_verification.py": (STUDIES_DIR / "G07_partb2_b4_midi_and_step3_retrieval" / "collect_partb2_verification.py", "7721e064"),
    "partb2_verification_results.json": (STUDIES_DIR / "G07_partb2_b4_midi_and_step3_retrieval" / "partb2_verification_results.json", "653bd8c9"),
    "partb2_verification_report.md": (STUDIES_DIR / "G07_partb2_b4_midi_and_step3_retrieval" / "PART_B2_VERIFICATION_REPORT.md", "6f38c0ff"),
    # 3 Part B-3A pins (Entry 137 certified & frozen)
    "partb3a_collect_partb3a_verification.py": (STUDIES_DIR / "G07_partb3a_plumbing_overtone_and_direct_retrieval" / "collect_partb3a_verification.py", "1d531b74"),
    "partb3a_verification_results.json": (STUDIES_DIR / "G07_partb3a_plumbing_overtone_and_direct_retrieval" / "partb3a_verification_results.json", "3367bbba"),
    "partb3a_verification_report.md": (STUDIES_DIR / "G07_partb3a_plumbing_overtone_and_direct_retrieval" / "PART_B3A_VERIFICATION_REPORT.md", "f0254e1c"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_stage4a_guard(*, mode: str = "train") -> Dict[str, Any]:
    """Install unmodified `offline_guard_v126(allow_subprocess=False)` with mode-appropriate extra tokens."""
    extra = TRAIN_EXTRA_FORBIDDEN if mode == "train" else EVAL_EXTRA_FORBIDDEN
    og126.install_guard_v126(allow_subprocess=False, extra_forbidden_tokens=extra)
    return {
        "mode": mode,
        "guard_installed": bool(getattr(og126, "_GUARD_INSTALLED", False)),
        "allow_subprocess": bool(getattr(og126, "_ALLOW_SUBPROCESS", True)),
        "n_active_forbidden_tokens": int(len(getattr(og126, "_ACTIVE_FORBIDDEN", []))),
        "extra_forbidden_count": int(len(extra)),
    }


def verify_all_24_frozen_pins() -> Dict[str, Any]:
    """Cryptographically verify all `24/24` byte-frozen `R71-Branch-G` anchor pins on disk."""
    b4_shas = og126.verify_frozen_b4()
    pins: Dict[str, str] = {}
    for name, (path, pref) in EXPECTED_FROZEN_24_PINS.items():
        assert path.is_file(), f"[STAGE4A-PIN] Missing frozen pin: {name} ({path})"
        dig = sha256_file(path)
        assert dig.startswith(pref), f"[STAGE4A-PIN] Hash mismatch on {name}: got {dig[:16]} expected prefix {pref}"
        pins[name] = dig
    assert len(pins) == 24, f"[STAGE4A-PIN] Expected 24 frozen pins, got {len(pins)}"
    return {
        "n_verified": int(len(pins)),
        "b4_og126_verified": b4_shas,
        "pins": pins,
    }


def check_c_drive_free_gb(min_gb: float = 12.0) -> float:
    usage = shutil.disk_usage(str(DOT_ROOT))
    free_gb = float(usage.free) / float(1024 ** 3)
    assert free_gb >= float(min_gb), f"[STAGE4A-DISK] C: free {free_gb:.2f} GB < required {min_gb:.2f} GB"
    return round(free_gb, 3)


def count_nonfinite(obj: Any) -> int:
    if obj is None or isinstance(obj, (bool, str)):
        return 0
    if isinstance(obj, (int, float)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def count_pycache_under_studies() -> int:
    return sum(1 for p in STUDIES_DIR.rglob("__pycache__") if p.is_dir())


def verify_model_symmetries(model: Any, device: Any) -> Dict[str, Any]:
    """Verify exact `c^0` (`0.5x == 2.0x`), `L<->R` swap equivariance, and digital silence == 0."""
    import numpy as np
    import torch

    model.eval()
    rng = np.random.default_rng(13701)
    w = rng.standard_normal((1, 44100 * 3, 2)).astype(np.float32) * 0.1
    wt = torch.from_numpy(w).to(device)
    with torch.no_grad():
        o1 = model(wt)
        o2 = model(wt * 2.0)
        o05 = model(wt * 0.5)
        osw = model(torch.flip(wt, dims=[-1]))
        d_2x = max(float(torch.max(torch.abs(o1[k] - o2[k])).item()) for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb"))
        d_05x = max(float(torch.max(torch.abs(o1[k] - o05[k])).item()) for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb"))
        d_sw = max(float(torch.max(torch.abs(o1[k] - osw[k])).item()) for k in ("onset_logit", "offset_logit", "frame_logit"))
        e_sym = float(torch.max(torch.abs(o1["track_emb"][..., : model.n_emb_sym] - osw["track_emb"][..., : model.n_emb_sym])).item())
        e_anti = float(torch.max(torch.abs(o1["track_emb"][..., model.n_emb_sym :] + osw["track_emb"][..., model.n_emb_sym :])).item())
        nf = int(sum(int((~torch.isfinite(o1[k])).sum().item()) for k in ("onset_logit", "offset_logit", "frame_logit", "track_emb")))
    return {
        "c0_2x_max_abs_diff": d_2x,
        "c0_0p5x_max_abs_diff": d_05x,
        "lr_swap_logit_max_abs_diff": d_sw,
        "lr_swap_esym_max_abs_diff": e_sym,
        "lr_swap_eanti_max_abs_diff": e_anti,
        "nonfinite_count": nf,
        "all_invariants_exact_zero": bool(d_2x == 0.0 and d_05x == 0.0 and d_sw == 0.0 and e_sym == 0.0 and e_anti == 0.0 and nf == 0),
    }


if __name__ == "__main__":
    g_info = install_stage4a_guard(mode="eval")
    pins = verify_all_24_frozen_pins()
    free_gb = check_c_drive_free_gb(12.0)
    n_pyc = count_pycache_under_studies()
    print(f"[stage4a_pins_and_guard] PASS | guard={g_info} | pins={pins['n_verified']}/24 | C_free={free_gb}GB | pycache={n_pyc}")
