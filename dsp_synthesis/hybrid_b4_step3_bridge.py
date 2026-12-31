#!/usr/bin/env python3
"""Production Hybrid Bridge (`Part B-1`, Director Entry 134 `SCOPED PATH 1`):
Official Champion `B4` (`H1_V74_MERGED`) + Blind-Certified `H1_V8_STEP3_FACTORIZED`
+ Certified `Stage 3.4B v1.2` Physical-Consistency Drive Guard & `K >= 2` Bus-Comp Sidecar.

Authoritative Production Boundary (`Director Entry 134`, `D-E134-1..D-E134-6`, `PART_B_INTERFACE_CONTRACT v1.2`):
1. **Sole Official Transcription Champion (`MIDI 21..108`):** Byte-frozen `B4` (`h1_v7_model.py 41ab21a3...`,
   `h1_v74_decoder.py a7dfc73d...`, `h1_v74_d256_best.pt eb40b75e...`). `core_h1_v8b_adj` is NEVER used as
   a transcriber or clusterer (`core_h1_v8b_adj_used_for_transcription = False`).
2. **`< MIDI 29` Sub-F1 Bass Delegation:** `B4` recall degrades below `MIDI 29` (`43.65 Hz`); bass stems and
   sub-F1 energy are explicitly delegated to canonical `16384`-pt Layer-4 bass prior / `pluck_lock_and_prune_bass`.
3. **Process-Isolated Custody-Sandboxed `K = 1` Step 3 Readout (`hybrid_b4_step3_worker.py`):**
   Byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) + frozen core (`88ed40ae...`, read-only encoder ONLY)
   + frozen `v1.0` (`8e5db1fb...`) + frozen `adj` (`f3aa7ac1...`) execute inside a dedicated persistent child
   worker process where **100% unmodified `offline_guard_v126(allow_subprocess=False)`** stays actively enforced
   without polluting the parent DAW host (`render_handoff.py`) `sys.audit` table (so `.sfz` drums,
   `ProcessPoolExecutor` visual workers, `auto_master.py`, and `ffmpeg` run cleanly). Preserves exact IEEE-754
   `0.0` parity on clips `<= 12.0 s`, `6.0 s` OA chunking on `12..60 s`, and `48.0 s` GPU-flushed macro-windows
   on `> 60.0 s` stems (`peak CUDA VRAM <= 4.5 GB`).
4. **Physical-Consistency Matched-Note Drive Guard (`arm_c1_3`, `partb_guards_v34b.py 49ae7ba6...`):**
   Exact `c^0`, `L<->R` swap, and stereo-pan invariance (`|pan| <= 0.78`, `0.15 * r_loc` `-16.5 dB` bleed gate),
   unconditional `H1` fundamental alignment abstention, and transpose-aware matched-note dry comparison.
5. **Tri-Signal DAW Velocity Abstention (`decide_velocity_abstention`, `catalog_vel_range_physical = True`):**
   Combines empirical dry-VST loudness dynamic range (`>= 2.5 dB`), `v1.0` `vel_flat_prior`, `adj` `vel_clip_dyn`,
   and `bus_comp` compression caution.
6. **Narrowly Scoped Bus-Comp Sidecar (`Entry 134` Waiver):**
   - Primary bus-compression caution is scoped strictly to **`K >= 2` full-mix / summed-bus audio**
     (`evaluate_mix_bus_comp_sidecar_v34b`), cross-checked directly against Master QA `PLR/PSR`.
   - Solo-stem `vel_rel_preds`-matched `atk OR clip` fusion is logged strictly as diagnostic telemetry
     (`evaluate_solo_bus_comp_telemetry_v34b`) with the reverb-tail caveat preserved.
"""
from __future__ import annotations

import atexit
import base64
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# CRITICAL CUSTODY INVARIANT: never write `__pycache__` into `R71-Branch-G/branch/studies/`!
sys.dont_write_bytecode = True

import numpy as np

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
R71_STUDIES_DIR = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
_S32A_DIR = R71_STUDIES_DIR / "G07_H1_v8_core"
_S32B_V10_DIR = R71_STUDIES_DIR / "G07_H1_v8_step3_heads"
_S32B_ADJ_DIR = R71_STUDIES_DIR / "G07_H1_v8_step3_adj"
_S33_PRE_DIR = R71_STUDIES_DIR / "G07_stage3_3_preblind"
_S34A_DIR = R71_STUDIES_DIR / "G07_stage3_4a_b4_step3_compat"
_S34B_DIR = R71_STUDIES_DIR / "G07_stage3_4b_signflip_and_partb_guards"
_PB1_DIR = R71_STUDIES_DIR / "G07_partb1_canonical_integration"
_PB2_DIR = R71_STUDIES_DIR / "G07_partb2_b4_midi_and_step3_retrieval"
_PB3A_DIR = R71_STUDIES_DIR / "G07_partb3a_plumbing_overtone_and_direct_retrieval"
_S4A_DIR = R71_STUDIES_DIR / "G07_stage4a_pathc_b4da_production_realism"
_S4B1_DIR = R71_STUDIES_DIR / "G07_stage4b1_b4da_cutover_and_stereo_val"
_S4B2_DIR = R71_STUDIES_DIR / "G07_stage4b2_truemix_residual_and_catalog"
_S4B3B_DIR = R71_STUDIES_DIR / "G07_stage4b3b_stereo_fx_twins_and_heldout"
_S5_DIR = R71_STUDIES_DIR / "G07_stage5_harmonic_clustering_drums_and_step3"
_S6A_DIR = R71_STUDIES_DIR / "G07_stage6a_drum_qa_articulation_and_clean_corpus_prep"
_V74_DIR = R71_STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V7_DIR = R71_STUDIES_DIR / "G06_H1_v7_real_stems_universal"

VALID_B4_MODEL_VARIANTS: Tuple[str, ...] = ("b4_frozen", "b4_da_v3", "b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman")
SEPFREE_B4_MODEL_VARIANTS: Tuple[str, ...] = ("b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman")
VALID_B4_DECODE_MODES: Tuple[str, ...] = ("v6_default", "v6_guarded_soft", "v6_survival_bond")
VALID_STEP3_MODEL_VARIANTS: Tuple[str, ...] = ("h1_v8_step3_factorized", "h1_v8_step3_6b")

SR_DEFAULT = 44100
_JSON_PREFIX = "__HB4_JSON__:"

# All 11/11 Entry-134 + 4/4 Stage 3.4B v1.2 + 3/3 Entry-135 Part B-1 byte-frozen R71-Branch-G cryptographic anchor pins (18/18)
EXPECTED_FROZEN_CORE_PINS: Dict[str, Tuple[Path, str]] = {
    "core_h1_v8b_adj_best.pt": (_S32A_DIR / "h1_v8b_adj_best.pt", "88ed40aee04b6570"),
    "step3_v10_full_best.pt": (_S32B_V10_DIR / "h1_v8_step3_full_best.pt", "8e5db1fbb7eed4d0"),
    "step3_adj_best.pt": (_S32B_ADJ_DIR / "h1_v8_step3_adj_best.pt", "f3aa7ac1348dcc7d"),
    "b4_h1_v7_model.py": (_V7_DIR / "h1_v7_model.py", "41ab21a387f713b8"),
    "b4_h1_v74_decoder.py": (_V74_DIR / "h1_v74_decoder.py", "a7dfc73d0fbdfa63"),
    "b4_h1_v74_d256_best.pt": (_V74_DIR / "h1_v74_d256_best.pt", "eb40b75efcb56b5a"),
    "h1_v8_step3_factorized.py": (_S33_PRE_DIR / "h1_v8_step3_factorized.py", "ab4881f1b0d0eaa4"),
}

EXPECTED_FROZEN_STAGE34A_PINS: Dict[str, Tuple[Path, str]] = {
    "stage34a_b4_step3_bridge.py": (_S34A_DIR / "b4_step3_bridge.py", "4bcc0e5f"),
    "stage34a_eval_stage3_4a_compat.py": (_S34A_DIR / "eval_stage3_4a_compat.py", "012dc04f"),
    "stage34a_results.json": (_S34A_DIR / "stage3_4a_results.json", "ac0533dc"),
    "stage34a_report.md": (_S34A_DIR / "STAGE3_4A_REPORT.md", "e5258bc3"),
}

EXPECTED_FROZEN_STAGE34B_PINS: Dict[str, Tuple[Path, str]] = {
    "stage34b_partb_guards_v34b.py": (_S34B_DIR / "partb_guards_v34b.py", "49ae7ba6"),
    "stage34b_eval_stage3_4b_signflip_and_guards.py": (_S34B_DIR / "eval_stage3_4b_signflip_and_guards.py", "d2374b96"),
    "stage34b_results.json": (_S34B_DIR / "stage3_4b_results.json", "3a94195c"),
    "stage34b_report.md": (_S34B_DIR / "STAGE3_4B_REPORT.md", "2bb895d1"),
}

EXPECTED_FROZEN_PARTB1_PINS: Dict[str, Tuple[Path, str]] = {
    "partb1_collect_partb1_verification.py": (_PB1_DIR / "collect_partb1_verification.py", "5e71d47e"),
    "partb1_verification_results.json": (_PB1_DIR / "partb1_verification_results.json", "37ce4a3b"),
    "partb1_integration_report.md": (_PB1_DIR / "PART_B1_INTEGRATION_REPORT.md", "ac76839b"),
}

EXPECTED_FROZEN_PARTB2_PINS: Dict[str, Tuple[Path, str]] = {
    "partb2_collect_partb2_verification.py": (_PB2_DIR / "collect_partb2_verification.py", "7721e064"),
    "partb2_verification_results.json": (_PB2_DIR / "partb2_verification_results.json", "653bd8c9"),
    "partb2_verification_report.md": (_PB2_DIR / "PART_B2_VERIFICATION_REPORT.md", "6f38c0ff"),
}

EXPECTED_FROZEN_PARTB3A_PINS: Dict[str, Tuple[Path, str]] = {
    "partb3a_collect_partb3a_verification.py": (_PB3A_DIR / "collect_partb3a_verification.py", "1d531b74a2dbbb34"),
    "partb3a_verification_results.json": (_PB3A_DIR / "partb3a_verification_results.json", "3367bbbaf66e3582"),
    "partb3a_verification_report.md": (_PB3A_DIR / "PART_B3A_VERIFICATION_REPORT.md", "f0254e1c2d78aea0"),
}

EXPECTED_FROZEN_STAGE4A_PINS: Dict[str, Tuple[Path, str]] = {
    "stage4a_b4_da_pathc_v3_best.pt": (_S4A_DIR / "b4_da_pathc_v3_best.pt", "1c523eb2ad6534ee"),
    "stage4a_build_stage4a_report.py": (_S4A_DIR / "build_stage4a_report.py", "20fc119e3d3a367f"),
    "stage4a_eval_stage4a_gate.py": (_S4A_DIR / "eval_stage4a_gate.py", "a8d8257e9c6e0a3b"),
    "stage4a_guard_receipt_pre_step1.json": (_S4A_DIR / "guard_receipt_pre_step1.json", "14b937a0c27f17ff"),
    "stage4a_guard_receipt_pre_step1_v1.json": (_S4A_DIR / "guard_receipt_pre_step1_v1.json", "2d4a85d802c1183a"),
    "stage4a_guard_receipt_pre_step1_v2.json": (_S4A_DIR / "guard_receipt_pre_step1_v2.json", "40772c6c17c32fd6"),
    "stage4a_gate_results.json": (_S4A_DIR / "stage4a_gate_results.json", "3690b7ee1c042ebc"),
    "stage4a_gate_results_v1.json": (_S4A_DIR / "stage4a_gate_results_v1.json", "692163049d8ee926"),
    "stage4a_gate_results_v2.json": (_S4A_DIR / "stage4a_gate_results_v2.json", "6394782a35e55cb2"),
    "stage4a_pathc_data_lab.py": (_S4A_DIR / "stage4a_pathc_data_lab.py", "0e670a418298aa59"),
    "stage4a_report.md": (_S4A_DIR / "STAGE4A_PATHC_REPORT.md", "bfa1b0d9ff3a0f8a"),
    "stage4a_pins_and_guard.py": (_S4A_DIR / "stage4a_pins_and_guard.py", "702b0d7f00f34088"),
    "stage4a_run_config.json": (_S4A_DIR / "STAGE4A_RUN_CONFIG.json", "95389ec559cea4d1"),
    "stage4a_train_v1_log.json": (_S4A_DIR / "train_b4_da_pathc_v1_log.json", "fc90977de62ac737"),
    "stage4a_train_v2_log.json": (_S4A_DIR / "train_b4_da_pathc_v2_log.json", "0bee1d0f820b26bb"),
    "stage4a_train_v3_log.json": (_S4A_DIR / "train_b4_da_pathc_v3_log.json", "fda6489d8c848a5d"),
    "stage4a_train_b4da_pathc.py": (_S4A_DIR / "train_b4da_pathc.py", "b5142ddddf0ea046"),
    "stage4a_train_val_disjoint_receipt.json": (_S4A_DIR / "train_val_disjoint_receipt.json", "871cedaed91a19c5"),
}

EXPECTED_FROZEN_STAGE4B1_PINS: Dict[str, Tuple[Path, str]] = {
    "stage4b1_collect_verification.py": (_S4B1_DIR / "collect_stage4b1_verification.py", "68d7cac66cf77f40"),
    "stage4b1_verification_results.json": (_S4B1_DIR / "stage4b1_verification_results.json", "22d8eada5bda3420"),
    "stage4b1_verification_report.md": (_S4B1_DIR / "STAGE4B1_VERIFICATION_REPORT.md", "69f91c9383755a23"),
}

EXPECTED_FROZEN_STAGE4B2_PINS: Dict[str, Tuple[Path, str]] = {
    "stage4b2_collect_verification.py": (_S4B2_DIR / "collect_stage4b2_verification.py", "76745334e74de909"),
    "stage4b2_verification_results.json": (_S4B2_DIR / "stage4b2_verification_results.json", "7f151cac62197daa"),
    "stage4b2_verification_report.md": (_S4B2_DIR / "STAGE4B2_VERIFICATION_REPORT.md", "b377746cbea0f69d"),
}

EXPECTED_FROZEN_STAGE4B3B_PINS: Dict[str, Tuple[Path, str]] = {
    "stage4b3b_collect_verification.py": (_S4B3B_DIR / "collect_stage4b3b_verification.py", "4be3fdfaacffc81a"),
    "stage4b3b_verification_results.json": (_S4B3B_DIR / "stage4b3b_verification_results.json", "c93fe5f35c435750"),
    "stage4b3b_verification_report.md": (_S4B3B_DIR / "STAGE4B3B_VERIFICATION_REPORT.md", "0ea27a7c959b09f4"),
}

EXPECTED_FROZEN_STAGE5_PINS: Dict[str, Tuple[Path, str]] = {
    "stage5_collect_verification.py": (_S5_DIR / "collect_stage5_verification.py", "2d3d2e30e2557e25"),
    "stage5_verification_results.json": (_S5_DIR / "stage5_verification_results.json", "03a16ec68eef57e1"),
    "stage5_verification_report.md": (_S5_DIR / "STAGE5_VERIFICATION_REPORT.md", "74543fa1fad3c3ac"),
}

EXPECTED_FROZEN_STAGE6A_PINS: Dict[str, Tuple[Path, str]] = {
    "stage6a_collect_verification.py": (_S6A_DIR / "collect_stage6a_verification.py", "a35ba3d27ef47f6e"),
    "stage6a_verification_results.json": (_S6A_DIR / "stage6a_verification_results.json", "6608583231376cb4"),
    "stage6a_verification_report.md": (_S6A_DIR / "STAGE6A_VERIFICATION_REPORT.md", "3427bf3865166742"),
}

INSERT_FX_LABELS: Tuple[str, ...] = ("clean_dry", "overdrive_sat", "chorus_mod", "delay_echo", "reverb_ins")
BUS_FX_LABELS: Tuple[str, ...] = ("bus_dry", "bus_reverb", "bus_comp", "bus_reverb_comp")

PART_B1_PRODUCTION_CONTRACT: Dict[str, Any] = {
    "contract_version": "part_b1_canonical_v1.0",
    "base_interface_contract": "hybrid_b4_step3_partb_v1.2",
    "authority": "Director Entry 134 / 135 / 136 (D-E136-1..D-E136-7)",
    "transcription_champion": "B4_H1_V74_MERGED",
    "transcription_midi_range": [21, 108],
    "core_h1_v8b_adj_used_for_transcription": False,
    "core_h1_v8b_adj_used_for_clustering": False,
    "sub_f1_lt29_delegation_handler": "canonical_16384pt_layer4_bass_prior_and_pluck_lock_and_prune_bass",
    "step3_readout_module": "H1_V8_STEP3_FACTORIZED",
    "step3_k_scope": "K=1_isolated_stem_read_only",
    "neural_worker_isolation": "dedicated_child_subprocess_with_unmodified_offline_guard_v126",
    "exact_short_clip_parity_s": 12.0,
    "long_song_oa_chunk_s": 6.0,
    "long_song_macro_window_s": 36.0,
    "effective_long_song_macro_window_s": 36.0,
    "peak_cuda_vram_budget_gb": 4.5,
    "drive_guard_module": "partb_guards_v34b.evaluate_drive_matched_note_delta_v34b",
    "drive_guard_arm": "arm_c1_3_physical_consistency_h1_aligned_0p15_bleed_gate",
    "velocity_policy_module": "b4_step3_bridge.decide_velocity_abstention",
    "bus_comp_primary_scope": "K>=2_full_mix_or_summed_bus_only",
    "solo_bus_comp_scope": "diagnostic_telemetry_only_with_reverb_tail_caveat_entry134_waiver",
    "strictly_additive_backward_compatible": True,
    "zero_bypass_flags_mandate": True,
}

_WORKER_LOCK = threading.Lock()
_WORKER_CLIENT: Optional["_HybridWorkerClient"] = None
_G34B_MOD_CACHE: Any = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _import_partb_guards_v34b() -> Any:
    """Import pure-NumPy byte-frozen `partb_guards_v34b` read-only (ZERO `offline_guard_v126` / `sys.audit` hooks)."""
    global _G34B_MOD_CACHE
    sys.dont_write_bytecode = True
    if _G34B_MOD_CACHE is not None:
        return _G34B_MOD_CACHE
    if not _S34B_DIR.is_dir():
        raise FileNotFoundError(f"Required frozen Stage 3.4B directory missing: {_S34B_DIR}")
    if str(_S34B_DIR) not in sys.path:
        sys.path.insert(0, str(_S34B_DIR))
    import partb_guards_v34b as _g34b_mod  # noqa: PLC0415
    _G34B_MOD_CACHE = _g34b_mod
    return _G34B_MOD_CACHE


def verify_frozen_r71_pins(
    *,
    include_stage34b: bool = True,
    include_partb1: bool = True,
    include_partb2: bool = True,
    include_partb3a: bool = True,
    include_stage4a: bool = True,
    include_stage4b1: bool = True,
    include_stage4b2: bool = True,
    include_stage4b3b: bool = True,
    include_stage5: bool = True,
    include_stage6a: bool = True,
) -> Dict[str, Any]:
    """Pure parent-process SHA-256 verification of frozen R71 anchors (`57/57` default across Entry 134..143)."""
    pins: Dict[str, Dict[str, Any]] = {}
    for group_name, mapping in (
        ("Core/B4/Wrapper", EXPECTED_FROZEN_CORE_PINS),
        ("Stage 3.4A", EXPECTED_FROZEN_STAGE34A_PINS),
    ):
        for name, (path, pref) in mapping.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing frozen {group_name} anchor: {path}")
            dig = _sha256_file(path)
            if not dig.startswith(pref):
                raise RuntimeError(f"Frozen {group_name} pin mismatch on {name}: got {dig[:16]} expected {pref}")
            pins[name] = {"bytes": int(path.stat().st_size), "sha256": dig, "ok": True}
    n_entry134 = len(pins)
    for flag, label, mapping in (
        (include_stage34b, "Stage 3.4B", EXPECTED_FROZEN_STAGE34B_PINS),
        (include_partb1, "Part B-1", EXPECTED_FROZEN_PARTB1_PINS),
        (include_partb2, "Part B-2", EXPECTED_FROZEN_PARTB2_PINS),
        (include_partb3a, "Part B-3A", EXPECTED_FROZEN_PARTB3A_PINS),
        (include_stage4a, "Stage 4A", EXPECTED_FROZEN_STAGE4A_PINS),
        (include_stage4b1, "Stage 4B-1", EXPECTED_FROZEN_STAGE4B1_PINS),
        (include_stage4b2, "Stage 4B-2", EXPECTED_FROZEN_STAGE4B2_PINS),
        (include_stage4b3b, "Stage 4B-3b", EXPECTED_FROZEN_STAGE4B3B_PINS),
        (include_stage5, "Stage 5", EXPECTED_FROZEN_STAGE5_PINS),
        (include_stage6a, "Stage 6A", EXPECTED_FROZEN_STAGE6A_PINS),
    ):
        if flag:
            for name, (path, pref) in mapping.items():
                if not path.is_file():
                    raise FileNotFoundError(f"Missing frozen {label} anchor: {path}")
                dig = _sha256_file(path)
                if not dig.startswith(pref):
                    raise RuntimeError(f"Frozen {label} pin mismatch on {name}: got {dig[:16]} expected {pref}")
                pins[name] = {"bytes": int(path.stat().st_size), "sha256": dig, "ok": True}
    return {
        "ok": True,
        "n_entry134_anchors": int(n_entry134),
        "n_verified": int(len(pins)),
        "pins": pins,
    }


def count_nonfinite(obj: Any) -> int:
    """Recursively count any NaN / +/-Inf values in nested dicts/lists/arrays/scalars."""
    if obj is None or isinstance(obj, (bool, str)):
        return 0
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, np.ndarray):
        return int(np.size(obj) - int(np.sum(np.isfinite(obj))))
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def _ensure_stereo_f32(wav: np.ndarray) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr]).astype(np.float32)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1).astype(np.float32)
    elif arr.ndim == 2 and arr.shape[1] > 2:
        arr = arr[:, :2].astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _decode_b64_f32_list(b64_s: str) -> List[float]:
    return [float(v) for v in np.frombuffer(base64.b64decode(b64_s), dtype=np.float32).tolist()]


class _HybridWorkerClient:
    """Persistent process-isolated JSON-RPC client for `hybrid_b4_step3_worker.py`."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self.device: str = "unknown"
        self.offline_guard_v126_installed: bool = False
        self.offline_guard_v126_allow_subprocess: bool = True

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        worker_py = ASS_ROOT / "hybrid_b4_step3_worker.py"
        if not worker_py.is_file():
            raise FileNotFoundError(f"Missing hybrid worker script: {worker_py}")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-B", str(worker_py)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=str(DOT_ROOT),
        )
        ready = self._read_response_locked()
        if not ready.get("ok") or not ready.get("ready"):
            err = ready.get("error") or "Worker failed startup handshake"
            self.close_locked()
            raise RuntimeError(f"Hybrid worker startup failed: {err}")
        self.device = str(ready.get("device", "unknown"))
        self.offline_guard_v126_installed = bool(ready.get("offline_guard_v126_installed", False))
        self.offline_guard_v126_allow_subprocess = bool(ready.get("offline_guard_v126_allow_subprocess", True))
        # Fail-closed custody handshake (`[C-PB1-N2]`, Entry 135 `D-E135-3`): refuse to run neural inference
        # if unmodified `offline_guard_v126(allow_subprocess=False)` is not actively installed in the worker!
        if (not self.offline_guard_v126_installed) or self.offline_guard_v126_allow_subprocess:
            self.close_locked()
            raise RuntimeError(
                "Custody fail-closed: worker offline_guard_v126(allow_subprocess=False) is not active "
                f"(installed={self.offline_guard_v126_installed}, allow_subprocess={self.offline_guard_v126_allow_subprocess})"
            )

    def _read_response_locked(self) -> Dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err_tail = ""
                try:
                    if self._proc.stderr is not None:
                        err_tail = self._proc.stderr.read()[-1200:]
                except Exception:
                    pass
                rc = self._proc.poll()
                raise RuntimeError(f"Hybrid worker exited unexpectedly (rc={rc}): {err_tail}")
            if line.startswith(_JSON_PREFIX):
                return json.loads(line[len(_JSON_PREFIX):])

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with _WORKER_LOCK:
            self._start_locked()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
            resp = self._read_response_locked()
            if not resp.get("ok"):
                raise RuntimeError(f"Hybrid worker error ({payload.get('cmd')}): {resp.get('error')}")
            return resp

    def close_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=8.0)
        except Exception:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        finally:
            self._proc = None


def _get_worker_client(*, verify_sha: bool = True) -> _HybridWorkerClient:
    global _WORKER_CLIENT
    if verify_sha:
        verify_frozen_r71_pins(include_stage34b=True)
    with _WORKER_LOCK:
        if _WORKER_CLIENT is None:
            _WORKER_CLIENT = _HybridWorkerClient()
        return _WORKER_CLIENT


def release_hybrid_bridge() -> None:
    """Cleanly shut down the process-isolated neural worker and free 100% of its CUDA VRAM."""
    global _WORKER_CLIENT
    with _WORKER_LOCK:
        if _WORKER_CLIENT is not None:
            _WORKER_CLIENT.close_locked()
            _WORKER_CLIENT = None
    gc.collect()


atexit.register(release_hybrid_bridge)


def _save_temp_wav_npy(wav_stereo: np.ndarray) -> str:
    fd, path_s = tempfile.mkstemp(prefix="hb4_s3_", suffix=".npy")
    os.close(fd)
    np.save(path_s, _ensure_stereo_f32(wav_stereo))
    return path_s


def decide_velocity_abstention(
    p_flat_prior_v10: float,
    p_clip_dyn_adj: float,
    catalog_vel_range_db: Optional[float],
    bus_comp_prob: float,
    catalog_vel_range_physical: bool = False,
) -> Dict[str, Any]:
    """Run byte-frozen `b4_step3_bridge.decide_velocity_abstention` inside the isolated worker."""
    cli = _get_worker_client(verify_sha=False)
    resp = cli.call({
        "cmd": "decide_vel",
        "kwargs": {
            "p_flat_prior_v10": float(p_flat_prior_v10),
            "p_clip_dyn_adj": float(p_clip_dyn_adj),
            "catalog_vel_range_db": float(catalog_vel_range_db) if catalog_vel_range_db is not None else None,
            "bus_comp_prob": float(bus_comp_prob),
            "catalog_vel_range_physical": bool(catalog_vel_range_physical),
        },
    })
    return dict(resp["result"])


def _normalize_b4_model_variant(b4_model_variant: str = "b4_frozen") -> str:
    v = str(b4_model_variant or "b4_frozen").strip().lower()
    if v not in VALID_B4_MODEL_VARIANTS:
        raise ValueError(f"Unsupported b4_model_variant={b4_model_variant!r}; expected one of {VALID_B4_MODEL_VARIANTS}")
    return v


def _normalize_b4_decode_mode(b4_decode_mode: str = "v6_default") -> str:
    d = str(b4_decode_mode or "v6_default").strip().lower()
    if d not in VALID_B4_DECODE_MODES:
        raise ValueError(f"Unsupported b4_decode_mode={b4_decode_mode!r}; expected one of {VALID_B4_DECODE_MODES}")
    return d


def probe_b4_raw_probs_sweep(
    wav_stereo: np.ndarray,
    *,
    sr: int = SR_DEFAULT,
    thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    probe_bins: Sequence[Dict[str, Any]] = (),
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    include_nosnr_probe: bool = True,
    b4_model_variant: str = "b4_frozen",
) -> Dict[str, Any]:
    """Read-only raw `B4` / `B4-DA v3` probability threshold sweep & missed-window logit probe."""
    variant = _normalize_b4_model_variant(b4_model_variant)
    if variant in ("b4_da_v3", *SEPFREE_B4_MODEL_VARIANTS):
        verify_frozen_r71_pins(include_stage34b=True, include_partb1=True, include_partb2=True, include_partb3a=True, include_stage4a=True)
    tmp_p = _save_temp_wav_npy(wav_stereo)
    try:
        cli = _get_worker_client(verify_sha=True)
        return cli.call({
            "cmd": "probe_b4_raw_probs",
            "wav_npy": tmp_p,
            "sr": int(sr),
            "thresholds": [float(t) for t in thresholds],
            "probe_bins": [dict(b) for b in probe_bins],
            "macro_window_s": float(macro_window_s),
            "overlap_s": float(overlap_s),
            "include_nosnr_probe": bool(include_nosnr_probe),
            "b4_model_variant": variant,
        })
    finally:
        try:
            os.remove(tmp_p)
        except OSError:
            pass


def verify_short_clip_parity(
    wav_stereo: np.ndarray,
    notes_k1: Sequence[Dict[str, Any]],
    *,
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Verify exact IEEE-754 `0.0` short-clip parity (`<= 12 s`) + unmodified `offline_guard_v126` isolation."""
    clean_notes, _ = normalize_midi_notes_for_step3(notes_k1)
    tmp_p = _save_temp_wav_npy(wav_stereo)
    try:
        cli = _get_worker_client(verify_sha=True)
        return cli.call({
            "cmd": "verify_short_clip_parity",
            "wav_npy": tmp_p,
            "notes_k1": clean_notes,
            "sr": int(sr),
        })
    finally:
        try:
            os.remove(tmp_p)
        except OSError:
            pass


def normalize_midi_notes_for_step3(
    notes: Optional[Sequence[Dict[str, Any]]],
    *,
    transpose_st: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Convert DAW/pipeline MIDI note dicts (`pitch/start/end` or `pitch_midi/onset_s/offset_s`)
    into `B4`/`Step3` schema (`pitch_midi, onset_s, offset_s, velocity`) with transpose support
    and explicit `< MIDI 29` / `< MIDI 21` counts.
    """
    out: List[Dict[str, Any]] = []
    counts = {"n_total_in": 0, "n_valid_21_108": 0, "n_lt_29": 0, "n_lt_21": 0, "n_gt_108": 0}
    if not notes:
        return out, counts
    t_st = int(transpose_st or 0)
    for nt in notes:
        if not isinstance(nt, dict):
            continue
        counts["n_total_in"] += 1
        pm_raw = nt.get("pitch_midi", nt.get("pitch"))
        if pm_raw is None:
            continue
        pm = int(round(float(pm_raw))) + t_st
        on_s = float(nt.get("onset_s", nt.get("start", 0.0)))
        off_s = float(nt.get("offset_s", nt.get("end", on_s + 0.12)))
        if off_s <= on_s + 1e-3:
            off_s = on_s + 0.05
        vel = int(round(float(nt.get("velocity", nt.get("vel", 96)))))
        if pm < 29:
            counts["n_lt_29"] += 1
        if pm < 21:
            counts["n_lt_21"] += 1
            continue
        if pm > 108:
            counts["n_gt_108"] += 1
            continue
        counts["n_valid_21_108"] += 1
        out.append({
            "pitch_midi": pm,
            "onset_s": on_s,
            "offset_s": off_s,
            "velocity": max(1, min(127, vel)),
            "track_id": 1,
        })
    out.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"])))
    return out, counts


def measure_sub_f1_lt29_energy_share(wav_stereo: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Measure exact `16384`-pt stereo-power `0.5*(P_L + P_R)` share below `MIDI 29` (`F1 = 43.65 Hz`, `20..43.65 Hz`).

    Hardened per `[A-PB1-N4]/[M-PB1-N5]` (`Entry 135` `D-E135-3`): averages per-channel Welch power spectra
    `0.5*(P_L + P_R)` rather than mono sum `0.5*(L+R)` so anti-phase stereo sub-bass never cancels (`c^0` & `L<->R` exact).
    """
    x = _ensure_stereo_f32(wav_stereo)
    xl = x[:, 0].astype(np.float64)
    xr = x[:, 1].astype(np.float64)
    rms_st = math.sqrt(0.5 * (float(np.mean(xl * xl)) + float(np.mean(xr * xr))))
    if len(xl) < 4096 or rms_st <= 1e-18:
        return 0.0
    from scipy.signal import welch  # noqa: PLC0415
    nperseg = min(16384, len(xl))
    f, p_l = welch(xl, fs=int(sr), nperseg=nperseg, noverlap=nperseg // 2)
    _, p_r = welch(xr, fs=int(sr), nperseg=nperseg, noverlap=nperseg // 2)
    P = 0.5 * (p_l + p_r)
    m_tot = (f >= 20.0) & (f <= 18000.0)
    m_sub = (f >= 20.0) & (f < 43.65)
    e_tot = float(np.sum(P[m_tot]))
    if e_tot <= 1e-30:
        return 0.0
    return float(np.clip(float(np.sum(P[m_sub])) / e_tot, 0.0, 1.0))


def measure_dry_bounce_vel_range_db(
    dry_stereo: Optional[np.ndarray],
    midi_notes: Optional[Sequence[Dict[str, Any]]],
    sr: int = SR_DEFAULT,
    *,
    catalog_single_note_vel_range_db: Optional[float] = None,
) -> Tuple[Optional[float], bool]:
    """Empirically estimate dry VST loudness dynamic range (dB) between high- and low-velocity notes.

    Hardened per `[M-PB1-N5]/[Mu-PB1-N2]` (`Entry 135` `D-E135-3`):
    - Prefers pre-indexed single-note physical catalog `vel_range_db` when explicitly supplied.
    - Uses clip-RMS-relative `1e-4 * clip_rms` floor (exact `c^0` invariance down to `1e-6x`!).
    - Prefers non-overlapping / isolated notes on polyphonic stems (avoiding chord-stack compression)
      when `>= 12` isolated notes span `>= 25` MIDI velocity units, falling back cleanly to all notes.
    """
    if catalog_single_note_vel_range_db is not None and math.isfinite(float(catalog_single_note_vel_range_db)):
        return round(max(0.0, float(catalog_single_note_vel_range_db)), 3), True
    if dry_stereo is None or not midi_notes:
        return None, False
    x = _ensure_stereo_f32(dry_stereo)
    n = len(x)
    if n < 256:
        return None, False
    x64 = x.astype(np.float64)
    clip_rms = math.sqrt(0.5 * (float(np.mean(x64[:, 0] ** 2)) + float(np.mean(x64[:, 1] ** 2))))
    if clip_rms <= 1e-18:
        return None, False
    rel_floor = 1e-4 * clip_rms

    norm_list: List[Tuple[float, float, int]] = []
    for nt in midi_notes:
        vel = int(round(float(nt.get("velocity", nt.get("vel", 96)))))
        on_s = float(nt.get("onset_s", nt.get("start", 0.0)))
        off_s = float(nt.get("offset_s", nt.get("end", on_s + 0.15)))
        norm_list.append((on_s, max(on_s + 0.05, off_s), vel))
    norm_list.sort(key=lambda z: z[0])

    all_pairs: List[Tuple[int, float]] = []
    iso_pairs: List[Tuple[int, float]] = []
    for idx, (on_s, off_s, vel) in enumerate(norm_list):
        win_end = min(off_s, on_s + 0.18)
        i0 = max(0, int(round(on_s * sr)))
        i1 = min(n, int(round(win_end * sr)))
        if i1 - i0 < 256:
            continue
        seg = x64[i0:i1]
        rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0] ** 2)) + float(np.mean(seg[:, 1] ** 2))))
        if rms <= rel_floor:
            continue
        db_rel = 20.0 * math.log10(rms / clip_rms)
        all_pairs.append((vel, db_rel))
        # Check whether any other note overlaps `[on_s, win_end]`
        overlapped = False
        for j in range(max(0, idx - 12), min(len(norm_list), idx + 13)):
            if j == idx:
                continue
            o2, e2, _ = norm_list[j]
            if o2 < win_end and e2 > on_s:
                overlapped = True
                break
        if not overlapped:
            iso_pairs.append((vel, db_rel))

    def _compute_rng(pairs_in: List[Tuple[int, float]]) -> Tuple[Optional[float], bool]:
        if len(pairs_in) < 12:
            return None, False
        vels = np.array([p[0] for p in pairs_in], dtype=np.float64)
        dbs = np.array([p[1] for p in pairs_in], dtype=np.float64)
        if float(np.percentile(vels, 90) - np.percentile(vels, 10)) < 25.0:
            return None, False
        lo_thr = float(np.percentile(vels, 25))
        hi_thr = float(np.percentile(vels, 75))
        lo_m = vels <= lo_thr
        hi_m = vels >= hi_thr
        if int(np.sum(lo_m)) < 3 or int(np.sum(hi_m)) < 3:
            return None, False
        rng_db = float(max(0.0, float(np.median(dbs[hi_m])) - float(np.median(dbs[lo_m]))))
        return round(rng_db, 3), True

    rng_iso, ok_iso = _compute_rng(iso_pairs)
    if ok_iso:
        return rng_iso, True
    return _compute_rng(all_pairs)


def stitch_overlapped_b4_events(
    window_event_lists: Sequence[Sequence[Dict[str, Any]]],
    window_bounds: Sequence[Tuple[float, float]],
    *,
    overlap_s: float = 3.0,
    onset_dedup_tol_s: float = 0.08,
    seam_join_tol_s: float = 0.08,
) -> List[Dict[str, Any]]:
    """Pure parent-side mirror of `hybrid_b4_step3_worker.stitch_overlapped_b4_events` (`[P-PB1-N2]`)."""
    if not window_event_lists:
        return []
    merged: List[Dict[str, Any]] = [dict(ev) for ev in window_event_lists[0]]
    for w_idx in range(1, len(window_event_lists)):
        cur_lo, _cur_hi = window_bounds[w_idx]
        _prev_lo, prev_hi = window_bounds[w_idx - 1]
        seam_lo = float(cur_lo)
        seam_hi = float(max(seam_lo, prev_hi))
        has_overlap = (seam_hi - seam_lo) > 1e-3

        by_pitch: Dict[int, List[int]] = {}
        for idx, ev in enumerate(merged):
            if float(ev["offset_s"]) >= seam_lo - seam_join_tol_s:
                by_pitch.setdefault(int(ev["pitch_midi"]), []).append(idx)

        for raw_ev in window_event_lists[w_idx]:
            ev = dict(raw_ev)
            pm = int(ev["pitch_midi"])
            on_b = float(ev["onset_s"])
            off_b = float(ev["offset_s"])
            matched_idx: Optional[int] = None
            if has_overlap and on_b <= seam_hi + seam_join_tol_s:
                for idx in reversed(by_pitch.get(pm) or []):
                    a = merged[idx]
                    on_a = float(a["onset_s"])
                    off_a = float(a["offset_s"])
                    if abs(on_a - on_b) <= onset_dedup_tol_s:
                        matched_idx = idx
                        break
                    if off_a >= seam_lo - seam_join_tol_s and on_b <= off_a + seam_join_tol_s and on_b >= on_a - onset_dedup_tol_s:
                        matched_idx = idx
                        break
            if matched_idx is not None:
                a = merged[matched_idx]
                a["onset_s"] = round(min(float(a["onset_s"]), on_b), 5)
                a["offset_s"] = round(max(float(a["offset_s"]), off_b), 5)
            else:
                new_idx = len(merged)
                merged.append(ev)
                if off_b >= seam_lo - seam_join_tol_s:
                    by_pitch.setdefault(pm, []).append(new_idx)
    merged.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"])))
    return merged


def transcribe_isolated_stem_b4(
    wav_stereo: np.ndarray,
    *,
    sr: int = SR_DEFAULT,
    is_bass: bool = False,
    midi_notes_hint: Optional[Sequence[Dict[str, Any]]] = None,
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
    _shared_npy_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run byte-frozen `B4` (`eb40b75e...`) or certified Stage 4A `B4-DA v3` (`1c523eb2...`) inside the isolated worker."""
    variant = _normalize_b4_model_variant(b4_model_variant)
    d_mode = _normalize_b4_decode_mode(b4_decode_mode)
    # Stage 4B-2 Arm 1 (`D-E139-2`): `v6_guarded_soft` soft-onset re-triggering (`t_lim = peaks[pi+1]`) is for
    # polyphonic keys/pads/strings; on monophonic bass (`is_bass=True`), scope cleanly to `v6_default` so
    # sustained bass notes are never shortened!
    if bool(is_bass) and d_mode in ("v6_guarded_soft", "v6_survival_bond"):
        d_mode = "v6_default"
    champion_tag = (
        variant.upper()
        if variant in SEPFREE_B4_MODEL_VARIANTS
        else ("B4_DA_PATHC_V3" if variant == "b4_da_v3" else "B4_H1_V74_MERGED")
    )
    x = _ensure_stereo_f32(wav_stereo)
    n = int(x.shape[0])
    sub_f1_share = measure_sub_f1_lt29_energy_share(x, sr=sr)
    _, hint_counts = normalize_midi_notes_for_step3(midi_notes_hint)
    sub_f1_delegated = bool(is_bass or (sub_f1_share >= 0.05) or (hint_counts["n_lt_29"] > 0))

    rms_all = math.sqrt(0.5 * (float(np.mean(x[:, 0].astype(np.float64) ** 2)) + float(np.mean(x[:, 1].astype(np.float64) ** 2))))
    if n < 128 or rms_all <= 1e-8:
        return {
            "status": "silent_or_short",
            "champion": champion_tag,
            "b4_model_variant": variant,
            "b4_ckpt_sha256": None,
            "b4_decode_mode": d_mode,
            "core_h1_v8b_adj_used_for_transcription": False,
            "midi_range": [21, 108],
            "sub_f1_lt29_energy_share": round(sub_f1_share, 5),
            "sub_f1_lt29_b4_note_count": 0,
            "sub_f1_lt29_delegated": sub_f1_delegated,
            "sub_f1_lt29_handler": PART_B1_PRODUCTION_CONTRACT["sub_f1_lt29_delegation_handler"] if sub_f1_delegated else None,
            "events_k1": [],
            "n_events": 0,
            "b4_wall_s": 0.0,
            "peak_vram_mb": 0.0,
            "macro_window_s": float(macro_window_s),
            "overlap_s": 0.0,
            "n_macro_windows": 0,
        }

    if variant in ("b4_da_v3", *SEPFREE_B4_MODEL_VARIANTS):
        verify_frozen_r71_pins()
    own_tmp = (_shared_npy_path is None)
    npy_p = _shared_npy_path if _shared_npy_path is not None else _save_temp_wav_npy(x)
    try:
        cli = _get_worker_client(verify_sha=True)
        resp = cli.call({
            "cmd": "transcribe_b4",
            "wav_npy": npy_p,
            "sr": int(sr),
            "macro_window_s": float(macro_window_s),
            "overlap_s": float(overlap_s),
            "b4_model_variant": variant,
            "b4_decode_mode": d_mode,
        })
    finally:
        if own_tmp:
            try:
                os.remove(npy_p)
            except OSError:
                pass

    events_k1 = resp.get("events_k1") or []
    n_lt29_b4 = sum(1 for e in events_k1 if int(e["pitch_midi"]) < 29)
    return {
        "status": "ok",
        "champion": champion_tag,
        "b4_model_variant": str(resp.get("b4_model_variant", variant)),
        "b4_ckpt_sha256": resp.get("b4_ckpt_sha256"),
        "b4_decode_mode": str(resp.get("b4_decode_mode", d_mode)),
        "core_h1_v8b_adj_used_for_transcription": False,
        "midi_range": [21, 108],
        "sub_f1_lt29_energy_share": round(sub_f1_share, 5),
        "sub_f1_lt29_b4_note_count": int(n_lt29_b4),
        "sub_f1_lt29_delegated": bool(sub_f1_delegated or n_lt29_b4 > 0),
        "sub_f1_lt29_handler": PART_B1_PRODUCTION_CONTRACT["sub_f1_lt29_delegation_handler"] if (sub_f1_delegated or n_lt29_b4 > 0) else None,
        "events_k1": events_k1,
        "n_events": int(len(events_k1)),
        "b4_wall_s": round(float(resp.get("b4_wall_s", 0.0)), 3),
        "peak_vram_mb": round(float(resp.get("peak_vram_mb", 0.0)), 2),
        "macro_window_s": float(resp.get("macro_window_s", macro_window_s)),
        "overlap_s": float(resp.get("overlap_s", 0.0)),
        "n_macro_windows": int(resp.get("n_macro_windows", 1)),
    }


def extract_step3_k1_readout(
    wav_stereo: np.ndarray,
    notes_k1: Sequence[Dict[str, Any]],
    *,
    sr: int = SR_DEFAULT,
    macro_window_s: float = 36.0,
    step3_model_variant: str = "h1_v8_step3_factorized",
    _shared_npy_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run `H1_V8_STEP3_FACTORIZED` (frozen) or versioned `H1_V8_STEP3_6B` read-only `K = 1` readout inside the isolated worker."""
    s3_var = str(step3_model_variant or "h1_v8_step3_factorized").strip().lower()
    if s3_var not in VALID_STEP3_MODEL_VARIANTS:
        raise ValueError(f"Unsupported step3_model_variant={step3_model_variant!r}; expected {VALID_STEP3_MODEL_VARIANTS}")
    x = _ensure_stereo_f32(wav_stereo)
    n = int(x.shape[0])
    clean_notes, _ = normalize_midi_notes_for_step3(notes_k1)
    if n < 128 or not clean_notes:
        return {
            "status": "no_active_tracks" if n >= 128 else "silent_or_short",
            "step3_model_variant": s3_var,
            "n_segments": 0,
            "segment_readouts": [],
            "summary": None,
            "vel_rel_preds_full": [],
            "step3_wall_s": 0.0,
            "peak_vram_mb": 0.0,
            "nonfinite_count": 0,
        }

    own_tmp = (_shared_npy_path is None)
    npy_p = _shared_npy_path if _shared_npy_path is not None else _save_temp_wav_npy(x)
    try:
        cli = _get_worker_client(verify_sha=True)
        resp = cli.call({
            "cmd": "extract_step3",
            "wav_npy": npy_p,
            "notes_k1": clean_notes,
            "sr": int(sr),
            "macro_window_s": float(macro_window_s),
            "step3_model_variant": s3_var,
        })
    finally:
        if own_tmp:
            try:
                os.remove(npy_p)
            except OSError:
                pass

    raw_sum = resp.get("summary")
    summary: Optional[Dict[str, Any]] = None
    if isinstance(raw_sum, dict):
        seg_r = resp.get("segment_readouts") or []
        vel_full = resp.get("vel_rel_preds_full") or []
        summary = {
            "e_timbre_dry_64": _decode_b64_f32_list(raw_sum["e_timbre_dry_64_b64"]),
            "e_fx_insert_16": _decode_b64_f32_list(raw_sum["e_fx_insert_16_b64"]),
            "e_fx_bus_16": _decode_b64_f32_list(raw_sum["e_fx_bus_16_b64"]),
            "insert_fam_probs": raw_sum["insert_fam_probs"],
            "insert_fam_top": raw_sum["insert_fam_top"],
            "insert_drive_db_raw": raw_sum["insert_drive_db_raw"],
            "bus_fam_probs": raw_sum["bus_fam_probs"],
            "bus_fam_top": raw_sum["bus_fam_top"],
            "bus_rt60_s": raw_sum["bus_rt60_s"],
            "bus_rt60_range_s": [
                round(min(float(s["bus_rt60_s"]) for s in seg_r), 4),
                round(max(float(s["bus_rt60_s"]) for s in seg_r), 4),
            ] if seg_r else [raw_sum["bus_rt60_s"], raw_sum["bus_rt60_s"]],
            "bus_wet_prob": raw_sum["bus_wet_prob"],
            "bus_comp_prob": raw_sum["bus_comp_prob"],
            "p_flat_prior_v10": raw_sum["p_flat_prior_v10"],
            "p_clip_dyn_adj": raw_sum["p_clip_dyn_adj"],
            "vel_rel_n_notes": int(len(vel_full)),
            "vel_rel_std": round(float(np.std(vel_full)), 4) if len(vel_full) >= 2 else 0.0,
            "vel_rel_p90_minus_p10": round(float(np.percentile(vel_full, 90) - np.percentile(vel_full, 10)), 4) if len(vel_full) >= 4 else 0.0,
        }
    nf_tot = int(resp.get("nonfinite_count", 0)) + count_nonfinite(summary) + count_nonfinite(resp.get("segment_readouts"))
    return {
        "status": str(resp.get("status", "ok")),
        "step3_model_variant": str(resp.get("step3_model_variant", s3_var)),
        "step3_ckpt_sha256": resp.get("step3_ckpt_sha256"),
        "n_segments": int(resp.get("n_segments", 0)),
        "segment_readouts": resp.get("segment_readouts") or [],
        "summary": summary,
        "vel_rel_preds_full": resp.get("vel_rel_preds_full") or [],
        "vel_rel_by_note_idx": resp.get("vel_rel_by_note_idx") or [],
        "step3_wall_s": round(float(resp.get("step3_wall_s", 0.0)), 3),
        "peak_vram_mb": round(float(resp.get("peak_vram_mb", 0.0)), 2),
        "nonfinite_count": int(nf_tot),
    }


def evaluate_drive_guard_v34b(
    ref_wet_stereo: np.ndarray,
    dry_ref_stereo: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = SR_DEFAULT,
    transpose_st: int = 0,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run byte-frozen `Stage 3.4B v1.2` `arm_c1_3` physical-consistency matched-note drive guard."""
    g34b_mod = _import_partb_guards_v34b()
    norm_notes, note_counts = normalize_midi_notes_for_step3(notes, transpose_st=transpose_st)
    res = g34b_mod.evaluate_drive_matched_note_delta_v34b(
        _ensure_stereo_f32(ref_wet_stereo),
        _ensure_stereo_f32(dry_ref_stereo),
        norm_notes,
        sr=int(sr),
        **kwargs,
    )
    res["transpose_st_applied"] = int(transpose_st)
    res["note_counts"] = note_counts
    return res


def evaluate_solo_bus_comp_telemetry_v34b(
    ref_wet_stereo: np.ndarray,
    *,
    dry_ref_stereo: Optional[np.ndarray] = None,
    notes: Optional[Sequence[Dict[str, Any]]] = None,
    bus_comp_prob_neural: Optional[float] = None,
    drive_guard_abstained: bool = False,
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Solo-stem (`K = 1`) DAW-dry-matched bus-comp diagnostic telemetry ONLY (`Entry 134` waiver + `[P-PB1-N1]`)."""
    g34b_mod = _import_partb_guards_v34b()
    norm_notes, _ = normalize_midi_notes_for_step3(notes) if notes else ([], {})
    sc = g34b_mod.detect_bus_comp_acoustic_sidecar(
        _ensure_stereo_f32(ref_wet_stereo),
        dry_ref_wav=_ensure_stereo_f32(dry_ref_stereo) if dry_ref_stereo is not None else None,
        notes=norm_notes if norm_notes else None,
        bus_comp_prob_neural=bus_comp_prob_neural,
        sr=int(sr),
    )
    atk_f = sc.get("counterfactual_note_atk_flag")
    clip_f = sc.get("counterfactual_clip_comp_flag")
    raw_atk_or_clip = bool((atk_f is True) or (clip_f is True)) if (atk_f is not None or clip_f is not None) else None
    # `[P-PB1-N1]` (`Entry 135` `D-E135-3`): gate counterfactual solo bus-comp telemetry on `not abstain_pitch_mismatch`
    # so misaligned B4-vs-dry note grids cannot inject bogus attack-overshoot triggers.
    atk_or_clip = None if bool(drive_guard_abstained) else raw_atk_or_clip
    return {
        "scope": "K=1_solo_stem_diagnostic_telemetry_only",
        "primary_mix_bus_caution_suppressed_by_entry134": True,
        "abstained_due_to_pitch_mismatch": bool(drive_guard_abstained),
        "reverb_tail_caveat": "Solo-stem DAW-dry-matched clip-delta can be perturbed by long hall reverb tails (Entry 134 waiver); treat strictly as diagnostic telemetry.",
        "atk_or_clip_fusion_flag": atk_or_clip,
        "raw_atk_or_clip_fusion_flag": raw_atk_or_clip,
        "counterfactual_note_atk_flag": atk_f,
        "counterfactual_clip_comp_flag": clip_f,
        "delta_atk_overshoot_db": sc.get("delta_atk_overshoot_db"),
        "delta_plr_minus_psr_db": sc.get("delta_plr_minus_psr_db"),
        "delta_p98_p50_db": sc.get("delta_p98_p50_db"),
        "standalone_score": sc.get("standalone_score"),
        "standalone_comp_flag": sc.get("standalone_comp_flag"),
        "hybrid_ref_free_comp_flag": sc.get("hybrid_ref_free_comp_flag"),
        "features_query": sc.get("features_query"),
    }


def _evaluate_active_chorus_16s_bus_comp(
    g34b_mod: Any,
    orig_mix_stereo: np.ndarray,
    rendered_mix_stereo: Optional[np.ndarray],
    *,
    sr: int = SR_DEFAULT,
    win_s: float = 16.0,
    hop_s: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """Active/chorus `16 s` windowed `K >= 2` bus-comp sidecar (`[A-PB1-N3]`, Entry 135 `D-E135-3`).

    Prevents quiet verses/intros (high whole-song `LRA` / `p98_p50`) from diluting chorus bus-compression detection,
    and also evaluates `orig_mix` vs. `rendered_mix` counterfactual delta on the peak-active `16 s` window.
    """
    x_o = _ensure_stereo_f32(orig_mix_stereo)
    n = len(x_o)
    win_n = int(round(float(win_s) * sr))
    hop_n = max(1, int(round(float(hop_s) * sr)))
    if n < max(int(4.0 * sr), win_n):
        return None
    best_rms = -1.0
    best_i0 = 0
    for i0 in range(0, n - win_n + 1, hop_n):
        seg = x_o[i0:i0 + win_n].astype(np.float64)
        rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0] ** 2)) + float(np.mean(seg[:, 1] ** 2))))
        if rms > best_rms:
            best_rms = rms
            best_i0 = i0
    if best_rms <= 1e-8:
        return None
    i1 = best_i0 + win_n
    seg_o = x_o[best_i0:i1]
    seg_r = _ensure_stereo_f32(rendered_mix_stereo)[best_i0:i1] if (rendered_mix_stereo is not None and len(rendered_mix_stereo) >= i1) else None
    sc_o = g34b_mod.detect_bus_comp_acoustic_sidecar(seg_o, dry_ref_wav=seg_r, notes=None, bus_comp_prob_neural=None, sr=int(sr))
    sc_r = g34b_mod.detect_bus_comp_acoustic_sidecar(seg_r, dry_ref_wav=None, notes=None, bus_comp_prob_neural=None, sr=int(sr)) if seg_r is not None else None
    fq_o = sc_o.get("features_query") or {}
    fq_r = (sc_r.get("features_query") or {}) if sc_r is not None else {}
    return {
        "window_s": [round(float(best_i0) / float(sr), 2), round(float(i1) / float(sr), 2)],
        "orig_rms_dbfs": round(20.0 * math.log10(best_rms + 1e-18), 3),
        "orig_standalone_score": sc_o.get("standalone_score"),
        "orig_standalone_comp_flag": sc_o.get("standalone_comp_flag"),
        "orig_recommended_bus_comp_caution": bool(sc_o.get("recommended_bus_comp_caution", False)),
        "orig_vs_rendered_counterfactual_clip_flag": sc_o.get("counterfactual_clip_comp_flag"),
        "orig_features": fq_o,
        "rendered_standalone_score": sc_r.get("standalone_score") if sc_r is not None else None,
        "rendered_features": fq_r if sc_r is not None else None,
        "delta_plr_db": round(float(fq_r.get("plr_db", 0.0)) - float(fq_o.get("plr_db", 0.0)), 4) if sc_r is not None else None,
        "delta_psr_db": round(float(fq_r.get("psr_db", 0.0)) - float(fq_o.get("psr_db", 0.0)), 4) if sc_r is not None else None,
    }


def evaluate_mix_bus_comp_sidecar_v34b(
    orig_mix_stereo: np.ndarray,
    *,
    rendered_mix_stereo: Optional[np.ndarray] = None,
    dry_sum_stereo: Optional[np.ndarray] = None,
    master_qa_data: Optional[Dict[str, Any]] = None,
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Primary `K >= 2` full-mix / summed-bus deterministic Crest/PSR/PLR bus-compression sidecar (`Entry 134`)."""
    g34b_mod = _import_partb_guards_v34b()
    orig_sc = g34b_mod.detect_bus_comp_acoustic_sidecar(
        _ensure_stereo_f32(orig_mix_stereo),
        dry_ref_wav=_ensure_stereo_f32(dry_sum_stereo) if dry_sum_stereo is not None else None,
        notes=None,
        bus_comp_prob_neural=None,
        sr=int(sr),
    )
    rend_sc = (
        g34b_mod.detect_bus_comp_acoustic_sidecar(
            _ensure_stereo_f32(rendered_mix_stereo),
            dry_ref_wav=_ensure_stereo_f32(dry_sum_stereo) if dry_sum_stereo is not None else None,
            notes=None,
            bus_comp_prob_neural=None,
            sr=int(sr),
        )
        if rendered_mix_stereo is not None
        else None
    )

    qa_dyn: Dict[str, Any] = {}
    if isinstance(master_qa_data, dict):
        ex_aud = master_qa_data.get("exhaustive_audit") or {}
        cat4 = ex_aud.get("cat4_dynamics") or {}
        after_s = master_qa_data.get("after") or master_qa_data.get("master_stats") or master_qa_data.get("stats") or {}
        before_s = master_qa_data.get("before") or {}
        ref_s = master_qa_data.get("reference_stats") or master_qa_data.get("ref_stats") or {}
        for k_in in (
            "plr_db", "psr_db", "psr_chorus_db", "lra_lu", "integrated_lufs",
            "short_term_max_lufs", "momentary_max_lufs", "true_peak_dbtp",
            "crest_active_db", "crest_db", "bass_to_mid_pumping_r",
        ):
            if k_in in cat4:
                qa_dyn[f"master_{k_in}"] = cat4[k_in]
            elif k_in in after_s:
                qa_dyn[f"master_{k_in}"] = after_s[k_in]
            if k_in in before_s:
                qa_dyn[f"premaster_{k_in}"] = before_s[k_in]
            if k_in in ref_s:
                qa_dyn[f"ref_{k_in}"] = ref_s[k_in]
        if "master_psr_db" not in qa_dyn and "master_psr_chorus_db" in qa_dyn:
            qa_dyn["master_psr_db"] = qa_dyn["master_psr_chorus_db"]
        elif (
            "master_psr_db" not in qa_dyn
            and "master_true_peak_dbtp" in qa_dyn
            and "master_short_term_max_lufs" in qa_dyn
        ):
            qa_dyn["master_psr_db"] = round(
                float(qa_dyn["master_true_peak_dbtp"]) - float(qa_dyn["master_short_term_max_lufs"]), 3
            )
        if "overall" in ex_aud:
            qa_dyn["exhaustive_audit_overall"] = ex_aud.get("overall")
            qa_dyn["exhaustive_audit_passed_hard"] = ex_aud.get("passed_hard")
        ex_gates = ex_aud.get("gates") or (master_qa_data.get("qa") or {}).get("gates") or []
        for g in ex_gates:
            gname = str(g.get("gate", "")).lower()
            if any(tok in gname for tok in ("plr", "psr", "lra", "crest", "pumping", "lufs", "true peak")):
                qa_dyn.setdefault("qa_gates", []).append({
                    "gate": g.get("gate"),
                    "status": g.get("status", "PASS" if g.get("pass") else "FAIL"),
                    "measured": g.get("measured"),
                    "threshold": g.get("threshold"),
                })

    fq_o = orig_sc.get("features_query") or {}
    fq_r = (rend_sc.get("features_query") or {}) if rend_sc else {}
    delta_rend_vs_orig = (
        {
            "delta_plr_db": round(float(fq_r.get("plr_db", 0.0)) - float(fq_o.get("plr_db", 0.0)), 4),
            "delta_psr_db": round(float(fq_r.get("psr_db", 0.0)) - float(fq_o.get("psr_db", 0.0)), 4),
            "delta_plr_minus_psr_db": round(float(fq_r.get("plr_minus_psr_db", 0.0)) - float(fq_o.get("plr_minus_psr_db", 0.0)), 4),
            "delta_p98_p50_db": round(float(fq_r.get("p98_p50_db", 0.0)) - float(fq_o.get("p98_p50_db", 0.0)), 4),
            "delta_standalone_score": round(float(rend_sc.get("standalone_score", 0.0)) - float(orig_sc.get("standalone_score", 0.0)), 4),
        }
        if rend_sc is not None
        else None
    )

    active_chorus_16s = _evaluate_active_chorus_16s_bus_comp(
        g34b_mod, orig_mix_stereo, rendered_mix_stereo, sr=int(sr), win_s=16.0, hop_s=8.0,
    )
    out_mbc = {
        "scope": "K>=2_full_mix_or_summed_bus_primary",
        "orig_mix": orig_sc,
        "rendered_mix": rend_sc,
        "delta_rendered_vs_orig": delta_rend_vs_orig,
        "active_chorus_16s": active_chorus_16s,
        "recommended_bus_comp_caution": bool(orig_sc.get("recommended_bus_comp_caution", False)),
        "master_qa_dynamics_alignment": qa_dyn,
    }
    out_mbc["nonfinite_count"] = int(count_nonfinite(out_mbc))
    return out_mbc


def varispeed_center_audio_to_a440(
    wav_stereo: np.ndarray,
    tun_ct: float,
    sr: int = SR_DEFAULT,
    *,
    engage_threshold_ct: float = 8.0,
) -> Tuple[np.ndarray, float]:
    """Layer-3 universal varispeed A4-centering before `B4` / `Step 3` (`A=440.00 Hz` alignment, zero phase-vocoder smearing).

    If `|tun_ct| >= engage_threshold_ct` (e.g., `+41.6 ct` sharp tape-varispeed song), applies linear-phase
    polyphase rational resampling by exact ratio `r_exact = up / down ≈ 2^(tun_ct / 1200)` so every frequency
    shifts by `1 / r_exact` cleanly to `0.00 ct` (`A=440.00 Hz`). Callers recover exact original timestamps via
    `t_orig = t_centered / r_exact`. Returns `(wav_stereo, 1.0)` untouched when `|tun_ct| < engage_threshold_ct`.
    """
    x = _ensure_stereo_f32(wav_stereo)
    if (not math.isfinite(float(tun_ct))) or abs(float(tun_ct)) < float(engage_threshold_ct) or len(x) < 256:
        return x, 1.0
    from fractions import Fraction  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    r_target = float(2.0 ** (float(tun_ct) / 1200.0))
    frac = Fraction(r_target).limit_denominator(250)
    up, down = int(frac.numerator), int(frac.denominator)
    if up <= 0 or down <= 0 or up == down:
        return x, 1.0
    r_exact = float(up) / float(down)
    y_l = resample_poly(x[:, 0].astype(np.float64), up, down)
    y_r = resample_poly(x[:, 1].astype(np.float64), up, down)
    n_out = min(len(y_l), len(y_r))
    out = np.ascontiguousarray(np.column_stack([y_l[:n_out], y_r[:n_out]]), dtype=np.float32)
    return out, r_exact


def audit_midi_audio_coverage(
    ref_wet_stereo: np.ndarray,
    midi_notes: Optional[Sequence[Dict[str, Any]]],
    *,
    sr: int = SR_DEFAULT,
    win_s: float = 4.0,
    active_rms_db: float = -55.0,
) -> Dict[str, Any]:
    """Detect active audio windows (`ref RMS > active_rms_db`) where transcribed MIDI has zero sounding notes."""
    x = _ensure_stereo_f32(ref_wet_stereo)
    n = int(x.shape[0])
    win_n = max(512, int(round(float(win_s) * sr)))
    norm_spans: List[Tuple[float, float]] = []
    for nt in (midi_notes or []):
        on_s = float(nt.get("start", nt.get("onset_s", 0.0)))
        off_s = float(nt.get("end", nt.get("offset_s", on_s + 0.05)))
        if off_s > on_s:
            norm_spans.append((on_s, off_s))
    n_active = 0
    dropout_wins: List[Dict[str, Any]] = []
    for i0 in range(0, n, win_n):
        i1 = min(n, i0 + win_n)
        if i1 - i0 < max(256, win_n // 4):
            continue
        seg = x[i0:i1].astype(np.float64)
        rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0] ** 2)) + float(np.mean(seg[:, 1] ** 2))))
        rms_db = 20.0 * math.log10(rms + 1e-18)
        if rms_db <= float(active_rms_db):
            continue
        n_active += 1
        t0_w, t1_w = float(i0) / float(sr), float(i1) / float(sr)
        has_note = any((off_s > t0_w and on_s < t1_w) for on_s, off_s in norm_spans)
        if not has_note:
            dropout_wins.append({
                "window": f"{t0_w:.0f}-{t1_w:.0f}s",
                "ref_rms_db": round(rms_db, 1),
            })
    return {
        "win_s": float(win_s),
        "active_rms_db": float(active_rms_db),
        "n_active_windows": int(n_active),
        "n_dropout_windows": int(len(dropout_wins)),
        "dropout_frac": round(float(len(dropout_wins)) / float(max(1, n_active)), 4),
        "dropout_windows": dropout_wins[:12],
    }


def classify_dry_h1_root_cause(
    dry_h1_report: Optional[Dict[str, Any]],
    *,
    glob_tune_ct: float = 0.0,
    med16_tune_ct: float = 0.0,
    coverage_audit: Optional[Dict[str, Any]] = None,
    midi_notes: Optional[Sequence[Dict[str, Any]]] = None,
    is_bass: bool = False,
) -> Dict[str, Any]:
    """Deterministic 4-way physical fault attribution for `SIM-DryH1` failures.

    Distinguishes:
      1. `TUNING_OFFSET`: `|glob_tune_ct| > 8 ct` or `|med16_tune_ct| > 8 ct` (varispeed / missing pitch-bend lock).
      2. `COVERAGE_DROPOUT`: active audio windows have `0` sounding MIDI notes.
      3. `WRONG_PITCH`: `wrong_tone_events > 0` or `cross_oct_m2_events > 0` without a pure sub-F1 patch explanation.
      4. `DRY_PATCH_TIMBRE_MISMATCH`: MIDI pitches exist in failing windows (e.g. `< MIDI 29` sub drone or warm patch),
         tuning is locked (`<= 8 ct`), and failing windows lack harmonics rather than MIDI notes.
    """
    rep = dry_h1_report if isinstance(dry_h1_report, dict) else {}
    passed = bool(rep.get("passed", True))
    n_fail = int(rep.get("n_failing_windows", 0) or 0)
    miss = int(rep.get("missing_tone_events", 0) or 0)
    wrong = int(rep.get("wrong_tone_events", 0) or 0)
    m2x = int(rep.get("cross_oct_m2_events", 0) or 0)
    causes: List[str] = []
    details: List[str] = []

    if abs(float(glob_tune_ct)) > 8.0 or abs(float(med16_tune_ct)) > 8.0:
        causes.append("TUNING_OFFSET")
        details.append(f"1_DryVST tune glob={float(glob_tune_ct):+.1f}ct med16={float(med16_tune_ct):+.1f}ct (>8ct)")

    cov_drops = int((coverage_audit or {}).get("n_dropout_windows", 0) or 0)
    f_wins = list(rep.get("failing_windows") or [])
    n_empty_fwin = 0
    n_lt29_fwin = 0
    if midi_notes is not None and f_wins:
        for fw in f_wins:
            ws = str(fw.get("window", ""))
            try:
                ta, tb = [float(z.replace("s", "")) for z in ws.split("-")]
            except Exception:
                continue
            ov_ns = [
                nt for nt in midi_notes
                if float(nt.get("end", nt.get("offset_s", 0.0))) > ta
                and float(nt.get("start", nt.get("onset_s", 0.0))) < tb
            ]
            if not ov_ns:
                n_empty_fwin += 1
            elif all(int(nt.get("pitch", nt.get("pitch_midi", 60))) < 29 for nt in ov_ns):
                n_lt29_fwin += 1

    if cov_drops > 0 or n_empty_fwin > 0:
        causes.append("COVERAGE_DROPOUT")
        details.append(f"zero_note_active_4s={cov_drops}, empty_dryh1_wins={n_empty_fwin}/{len(f_wins)}")

    if not passed:
        if is_bass and n_lt29_fwin >= max(1, int(0.5 * len(f_wins))) and "TUNING_OFFSET" not in causes:
            causes.append("DRY_PATCH_TIMBRE_MISMATCH")
            details.append(f"sub_F1(<MIDI29)_notes_present_in_{n_lt29_fwin}/{len(f_wins)}_failing_wins")
        else:
            if wrong > 0 or m2x > 0:
                causes.append("WRONG_PITCH")
                details.append(f"wrong={wrong}, m2x={m2x}")
            if miss > 0 and "COVERAGE_DROPOUT" not in causes and "TUNING_OFFSET" not in causes:
                causes.append("DRY_PATCH_TIMBRE_MISMATCH" if wrong == 0 else "MISSING_VOICES")
                details.append(f"miss={miss}, n_fail={n_fail}")

    primary = "PASS" if (passed and not causes) else (causes[0] if causes else "PASS")
    return {
        "passed": passed,
        "primary_cause": primary,
        "causes": causes,
        "details": details,
        "n_fail": n_fail,
        "miss": miss,
        "wrong": wrong,
        "m2x": m2x,
        "n_empty_fail_windows": n_empty_fwin,
        "n_lt29_fail_windows": n_lt29_fwin,
    }


def parse_sim_log_metrics(log_path: Path) -> Dict[str, Any]:
    """Parse canonical `--simulate-stem` stdout log (UTF-8 or PowerShell UTF-16) into structured metrics."""
    import re  # noqa: PLC0415

    raw = Path(log_path).read_bytes()
    txt = raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
    out: Dict[str, Any] = {"log_path": str(log_path), "complete": ("SIMULATION COMPLETE" in txt)}
    m_dry = re.search(
        r"\[SIM-DryH1\]\s+1_DryVST\(dry_mode\)\s+\|\s+(PASS|FAIL)\s+\|\s+minCos=([0-9.\-]+)\s+P05=([0-9.\-]+)\s+miss=(\d+)\s+wrong=(\d+)\s+m2x=(\d+)\s+n_fail=(\d+)",
        txt,
    )
    if m_dry:
        out["dry_h1"] = {
            "passed": m_dry.group(1) == "PASS",
            "min_cos": float(m_dry.group(2)),
            "p05_cos": float(m_dry.group(3)),
            "miss": int(m_dry.group(4)),
            "wrong": int(m_dry.group(5)),
            "m2x": int(m_dry.group(6)),
            "n_fail": int(m_dry.group(7)),
        }
    m_g27 = re.search(
        r"\[SIM-G2/G7/G12\]\s+5_FinalStem\s+\|\s+G2_Env=(PASS|FAIL)\(med=([0-9.\-]+),min=([0-9.\-]+),fail=(\d+)/(\d+)\)\s+\|\s+G7_Prec=(PASS|FAIL)\(med=([0-9.\-]+),min=([0-9.\-]+),fail=(\d+)/(\d+)\)\s+\|\s+G12_CQT=(PASS|FAIL)\(medM=([0-9.\-]+)%,medW=([0-9.\-]+)%,maxM=([0-9.\-]+)%,maxW=([0-9.\-]+)%,fail=(\d+)/(\d+)\)",
        txt,
    )
    if m_g27:
        out["g2_env_med"] = float(m_g27.group(2))
        out["g2_env_fail"] = int(m_g27.group(4))
        out["g7_prec_med"] = float(m_g27.group(7))
        out["g7_prec_fail"] = int(m_g27.group(9))
        out["g12_med_miss_pct"] = float(m_g27.group(12))
        out["g12_med_wrong_pct"] = float(m_g27.group(13))
        out["g12_fail"] = int(m_g27.group(16))
        out["g12_total"] = int(m_g27.group(17))
    m_t1 = re.search(r"\[SIM-G14-Tune\]\s+1_DryVST\s+\|[^|]+\|\s+glob=([+\-0-9.]+)ct\(r=([0-9.]+)\)\s+med16=([+\-0-9.]+)ct\s+worst16=([0-9.]+)ct", txt)
    if m_t1:
        out["dry_tune_glob_ct"] = float(m_t1.group(1))
        out["dry_tune_med16_ct"] = float(m_t1.group(3))
        out["dry_tune_worst16_ct"] = float(m_t1.group(4))
    m_d2 = re.search(r"\[SIM-D2\]\s+1_DryVST\s+\|\s+(PASS|FAIL)", txt)
    if m_d2:
        out["dry_d2_passed"] = (m_d2.group(1) == "PASS")
    m_c11 = re.search(r"\[SIM-Cat11 FX\]\s+(PASS|FAIL)\s+\|[^\n]*rolling_fails=(\[[^\]]*\])", txt)
    if m_c11:
        out["cat11_passed"] = (m_c11.group(1) == "PASS")
        out["cat11_has_rolling_fails"] = (m_c11.group(2).strip() != "[]")
    m_dg = re.search(
        r"\[SIM-Hybrid-DriveGuard\]\s+B4=([a-zA-Z0-9_]+)\(dOdd=([+\-0-9.]+),dMid=([+\-0-9.]+),aln=([0-9.]+)[^\n]*\|\s+MIDI=([a-zA-Z0-9_]+)",
        txt,
    )
    if m_dg:
        out["dg_b4_status"] = m_dg.group(1)
        out["dg_b4_dodd"] = float(m_dg.group(2))
        out["dg_b4_aln"] = float(m_dg.group(4))
        out["dg_midi_status"] = m_dg.group(5)
    m_od = re.search(r"'overdrive_fuzz':\s*\{'mix':\s*([0-9.]+)", txt)
    if m_od:
        out["fx_od_mix"] = float(m_od.group(1))
    return out


def evaluate_sim_regression_verdict(
    baseline: Optional[Dict[str, Any]],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    """Automated 7-axis differential regression gate (`IMPROVED | NEUTRAL | REGRESSION_BLOCK`)."""
    blocks: List[str] = []
    gains: List[str] = []
    b = baseline if isinstance(baseline, dict) else {}

    # Axis 1: Tuning guard (`|glob| <= 8 ct` and `|med16| <= 8 ct`)
    c_glob = float(candidate.get("dry_tune_glob_ct", 0.0) or 0.0)
    c_med = float(candidate.get("dry_tune_med16_ct", 0.0) or 0.0)
    if abs(c_glob) > 8.0 or abs(c_med) > 8.0:
        blocks.append(f"TUNING_REGRESSION(glob={c_glob:+.1f}ct,med16={c_med:+.1f}ct)")

    # Axis 2: DryH1 non-regression
    c_dh = candidate.get("dry_h1") or {}
    b_dh = b.get("dry_h1") or {}
    if b_dh and c_dh:
        if b_dh.get("passed") and not c_dh.get("passed"):
            blocks.append(f"DRY_H1_PASS_TO_FAIL(n_fail {b_dh.get('n_fail')}->{c_dh.get('n_fail')})")
        elif int(c_dh.get("wrong", 0)) > int(b_dh.get("wrong", 0)) + 2:
            blocks.append(f"DRY_H1_WRONG_SPIKE({b_dh.get('wrong')}->{c_dh.get('wrong')})")
        elif int(c_dh.get("n_fail", 0)) > int(b_dh.get("n_fail", 0)) + 4:
            blocks.append(f"DRY_H1_NFAIL_JUMP({b_dh.get('n_fail')}->{c_dh.get('n_fail')})")
        if int(c_dh.get("n_fail", 0)) < int(b_dh.get("n_fail", 0)):
            gains.append(f"DryH1_nfail({b_dh.get('n_fail')}->{c_dh.get('n_fail')})")

    # Axis 3: G2 / G7 / G12 non-regression
    if "g2_env_fail" in b and "g2_env_fail" in candidate:
        if int(candidate["g2_env_fail"]) > int(b["g2_env_fail"]) + 1:
            blocks.append(f"G2_ENV_REGRESSION(fail {b['g2_env_fail']}->{candidate['g2_env_fail']})")
    if "g7_prec_fail" in b and "g7_prec_fail" in candidate:
        if int(candidate["g7_prec_fail"]) > int(b["g7_prec_fail"]) + 1:
            blocks.append(f"G7_PREC_REGRESSION(fail {b['g7_prec_fail']}->{candidate['g7_prec_fail']})")
        elif int(candidate["g7_prec_fail"]) < int(b["g7_prec_fail"]):
            gains.append(f"G7_fail({b['g7_prec_fail']}->{candidate['g7_prec_fail']})")
    if "g12_fail" in b and "g12_fail" in candidate:
        if int(candidate["g12_fail"]) > int(b["g12_fail"]) + 1 or (
            float(candidate.get("g12_med_miss_pct", 0.0)) > float(b.get("g12_med_miss_pct", 0.0)) + 6.0
        ):
            blocks.append(
                f"G12_CQT_REGRESSION(fail {b['g12_fail']}->{candidate['g12_fail']}, "
                f"medM {b.get('g12_med_miss_pct', 0.0):.1f}%->{candidate.get('g12_med_miss_pct', 0.0):.1f}%)"
            )
        elif int(candidate["g12_fail"]) < int(b["g12_fail"]) or (
            float(candidate.get("g12_med_miss_pct", 0.0)) <= float(b.get("g12_med_miss_pct", 0.0)) - 2.0
        ):
            gains.append(
                f"G12(fail {b['g12_fail']}->{candidate['g12_fail']}, "
                f"medM {b.get('g12_med_miss_pct', 0.0):.1f}%->{candidate.get('g12_med_miss_pct', 0.0):.1f}%)"
            )

    # Axis 4 & 5: D2 & Cat11 rolling silent dropouts
    if b.get("dry_d2_passed") is True and candidate.get("dry_d2_passed") is False:
        blocks.append("DRY_D2_PASS_TO_FAIL")
    if b.get("cat11_passed") is True and candidate.get("cat11_passed") is False and candidate.get("cat11_has_rolling_fails"):
        blocks.append("CAT11_ROLLING_DROPOUT_REGRESSION")

    # Axis 6: DriveGuard alignment & false OD injection guard
    if float(b.get("fx_od_mix", 0.0) or 0.0) <= 1e-4 and float(candidate.get("fx_od_mix", 0.0) or 0.0) > 0.02:
        blocks.append(f"DRIVEGUARD_FALSE_OD_INJECTED(mix 0.0->{candidate.get('fx_od_mix'):.3f})")
    if (
        b.get("dg_b4_status") == "clean_dry"
        and b.get("dg_midi_status", "clean_dry") == "clean_dry"
        and candidate.get("dg_b4_status") == "overdrive_detected"
    ):
        blocks.append(f"DRIVEGUARD_CLEAN_TO_OD(dOdd {b.get('dg_b4_dodd')}->{candidate.get('dg_b4_dodd')})")
    if "dg_b4_aln" in b and "dg_b4_aln" in candidate and float(candidate["dg_b4_aln"]) > float(b["dg_b4_aln"]) + 0.02:
        gains.append(f"DG_aln({b['dg_b4_aln']:.3f}->{candidate['dg_b4_aln']:.3f})")

    # Axis 7: Non-finite & VRAM budget
    if int(candidate.get("nonfinite_count", 0) or 0) > 0:
        blocks.append(f"NONFINITE({candidate.get('nonfinite_count')})")
    if float(candidate.get("peak_vram_gb", 0.0) or 0.0) > 4.5:
        blocks.append(f"VRAM_EXCEEDED({candidate.get('peak_vram_gb'):.2f}GB>4.5GB)")

    verdict = "REGRESSION_BLOCK" if blocks else ("IMPROVED" if gains else "NEUTRAL")
    return {
        "verdict": verdict,
        "passed": len(blocks) == 0,
        "blocks": blocks,
        "gains": gains,
    }


def analyze_isolated_stem(
    ref_wet_stereo: np.ndarray,
    *,
    dry_ref_stereo: Optional[np.ndarray] = None,
    midi_notes: Optional[Sequence[Dict[str, Any]]] = None,
    sr: int = SR_DEFAULT,
    stem_key: str = "",
    is_bass: bool = False,
    transpose_st: int = 0,
    patch_transpose_st: Optional[int] = None,
    musical_transpose_st: int = 0,
    pre_tune_cents: float = 0.0,
    catalog_vel_range_db: Optional[float] = None,
    catalog_vel_range_physical: bool = False,
    run_b4_transcribe: bool = True,
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
) -> Dict[str, Any]:
    """End-to-end `Part B-1/B-2/Stage 4B-1` `K = 1` isolated-stem analysis for `render_handoff.py` & `--simulate-stem`."""
    variant = _normalize_b4_model_variant(b4_model_variant)
    d_mode = _normalize_b4_decode_mode(b4_decode_mode)
    if bool(is_bass) and d_mode in ("v6_guarded_soft", "v6_survival_bond"):
        d_mode = "v6_default"
    ref_w = _ensure_stereo_f32(ref_wet_stereo)
    dry_w = _ensure_stereo_f32(dry_ref_stereo) if dry_ref_stereo is not None else None
    n = int(ref_w.shape[0])
    dur_s = float(n) / float(sr)
    # Layer-3 Varispeed A4-Centering: center non-440 audio (`|pre_tune_cents| >= 8 ct`) cleanly to `A=440.00 Hz`
    # before `B4` / `Step 3` / matched-note harmonic alignment (zero effect when `|pre_tune_cents| < 8 ct`).
    ref_eval, r_tune = varispeed_center_audio_to_a440(ref_w, pre_tune_cents, sr=sr)
    dry_eval, _ = varispeed_center_audio_to_a440(dry_w, pre_tune_cents, sr=sr) if dry_w is not None else (None, 1.0)
    # `[P-PB1-N3]/[A-PB1-N2]/[M-PB1-N5]` (`Entry 135` `D-E135-3`): explicitly separate patch-compensation
    # `patch_transpose_st` (e.g. +12 on octave-down Trilian bass patches, where MIDI pitch IS sounding pitch)
    # from true `musical_transpose_st` (shifted consistently in both `daw_midi_counts` and `dg_midi`).
    eff_patch_tr = int(transpose_st if patch_transpose_st is None else patch_transpose_st)
    eff_music_tr = int(musical_transpose_st or 0)

    t0_all = time.perf_counter()
    shared_npy = _save_temp_wav_npy(ref_eval) if len(ref_eval) >= 128 else None
    try:
        # 1. Official Champion `B4` / `B4-DA v3` (`MIDI 21..108`) transcription + `< MIDI 29` bass delegation
        if run_b4_transcribe:
            b4_res = transcribe_isolated_stem_b4(
                ref_eval, sr=sr, is_bass=is_bass, midi_notes_hint=midi_notes,
                macro_window_s=macro_window_s, overlap_s=overlap_s,
                b4_model_variant=variant, b4_decode_mode=d_mode, _shared_npy_path=shared_npy,
            )
        else:
            sub_share = measure_sub_f1_lt29_energy_share(ref_eval, sr=sr)
            norm_hint, hint_c = normalize_midi_notes_for_step3(midi_notes, transpose_st=eff_music_tr)
            if r_tune != 1.0:
                norm_hint = [
                    dict(nt, onset_s=round(float(nt["onset_s"]) * r_tune, 5), offset_s=round(float(nt["offset_s"]) * r_tune, 5))
                    for nt in norm_hint
                ]
            sub_del = bool(is_bass or sub_share >= 0.05 or hint_c["n_lt_29"] > 0)
            b4_res = {
                "status": "midi_supplied",
                "champion": "B4_H1_V74_MERGED",
                "core_h1_v8b_adj_used_for_transcription": False,
                "midi_range": [21, 108],
                "sub_f1_lt29_energy_share": round(sub_share, 5),
                "sub_f1_lt29_b4_note_count": int(hint_c["n_lt_29"]),
                "sub_f1_lt29_delegated": sub_del,
                "sub_f1_lt29_handler": PART_B1_PRODUCTION_CONTRACT["sub_f1_lt29_delegation_handler"] if sub_del else None,
                "events_k1": norm_hint,
                "n_events": int(len(norm_hint)),
                "b4_wall_s": 0.0,
                "peak_vram_mb": 0.0,
                "macro_window_s": float(macro_window_s),
                "overlap_s": 0.0,
                "n_macro_windows": 0,
            }

        notes_b4_k1 = b4_res.get("events_k1") or []
        notes_midi_sounding_orig, midi_counts = normalize_midi_notes_for_step3(midi_notes, transpose_st=eff_music_tr)
        notes_midi_sounding = (
            [
                dict(nt, onset_s=round(float(nt["onset_s"]) * r_tune, 5), offset_s=round(float(nt["offset_s"]) * r_tune, 5))
                for nt in notes_midi_sounding_orig
            ]
            if r_tune != 1.0
            else notes_midi_sounding_orig
        )
        midi_counts["patch_transpose_st"] = int(eff_patch_tr)
        midi_counts["musical_transpose_st"] = int(eff_music_tr)

        notes_for_step3 = notes_b4_k1 if notes_b4_k1 else notes_midi_sounding
        step3_note_source = "b4_decoded_k1" if notes_b4_k1 else ("midi_fallback" if notes_midi_sounding else "none")

        # 2. Byte-frozen `H1_V8_STEP3_FACTORIZED` `K = 1` readout
        s3_res = extract_step3_k1_readout(
            ref_eval, notes_for_step3, sr=sr, macro_window_s=macro_window_s, _shared_npy_path=shared_npy,
        )
        s3_sum = s3_res.get("summary")
    finally:
        if shared_npy is not None:
            try:
                os.remove(shared_npy)
            except OSError:
                pass

    # 3. `arm_c1_3` physical-consistency matched-note drive guard (BOTH B4 notes AND DAW MIDI notes!)
    dg_b4: Optional[Dict[str, Any]] = None
    dg_midi: Optional[Dict[str, Any]] = None
    dg_active: Optional[Dict[str, Any]] = None
    if dry_eval is not None:
        if notes_b4_k1:
            dg_b4 = evaluate_drive_guard_v34b(ref_eval, dry_eval, notes_b4_k1, sr=sr, transpose_st=0)
        if notes_midi_sounding:
            dg_midi = evaluate_drive_guard_v34b(ref_eval, dry_eval, notes_midi_sounding, sr=sr, transpose_st=0)
            dg_midi["musical_transpose_st"] = int(eff_music_tr)
            dg_midi["patch_transpose_st"] = int(eff_patch_tr)
        if dg_b4 is not None:
            src_tag = "b4_decoded_notes_abstained" if bool(dg_b4.get("abstain_pitch_mismatch", False)) else "b4_decoded_notes"
            dg_active = dict(dg_b4, source=src_tag)
        elif dg_midi is not None:
            src_tag = "daw_midi_notes_abstained" if bool(dg_midi.get("abstain_pitch_mismatch", False)) else "daw_midi_notes_no_b4"
            dg_active = dict(dg_midi, source=src_tag)

    # 4. Tri-signal DAW velocity abstention (`catalog_vel_range_physical = True` when measured on dry bounce or catalog)
    eff_vel_rng = catalog_vel_range_db
    eff_vel_phys = bool(catalog_vel_range_physical)
    if eff_vel_rng is None and dry_eval is not None and (notes_midi_sounding or notes_b4_k1):
        eff_vel_rng, eff_vel_phys = measure_dry_bounce_vel_range_db(
            dry_eval,
            notes_midi_sounding if notes_midi_sounding else notes_b4_k1,
            sr=sr,
        )

    vel_policy: Optional[Dict[str, Any]] = None
    if s3_sum is not None:
        vel_policy = decide_velocity_abstention(
            p_flat_prior_v10=float(s3_sum["p_flat_prior_v10"]),
            p_clip_dyn_adj=float(s3_sum["p_clip_dyn_adj"]),
            catalog_vel_range_db=eff_vel_rng,
            bus_comp_prob=float(s3_sum["bus_comp_prob"]),
            catalog_vel_range_physical=eff_vel_phys,
        )

    # 5. Solo-stem bus-comp diagnostic telemetry ONLY (`Entry 134` waiver + `[P-PB1-N1]` pitch-mismatch gate)
    solo_bc = evaluate_solo_bus_comp_telemetry_v34b(
        ref_eval,
        dry_ref_stereo=dry_eval,
        notes=notes_for_step3,
        bus_comp_prob_neural=(float(s3_sum["bus_comp_prob"]) if s3_sum is not None else None),
        drive_guard_abstained=bool((dg_active or {}).get("abstain_pitch_mismatch", False)),
        sr=sr,
    )

    total_wall_s = time.perf_counter() - t0_all
    b4_wall_s = float(b4_res.get("b4_wall_s", 0.0))
    s3_wall_s = float(s3_res.get("step3_wall_s", 0.0))
    peak_vram_mb = max(float(b4_res.get("peak_vram_mb", 0.0)), float(s3_res.get("peak_vram_mb", 0.0)))
    step3_over_b4 = (s3_wall_s / b4_wall_s) if b4_wall_s > 1e-4 else None
    hybrid_over_b4 = ((b4_wall_s + s3_wall_s) / b4_wall_s) if b4_wall_s > 1e-4 else None

    report: Dict[str, Any] = {
        "stem_key": str(stem_key),
        "duration_s": round(dur_s, 2),
        "is_bass": bool(is_bass),
        "contract_version": PART_B1_PRODUCTION_CONTRACT["contract_version"],
        "b4_transcription": {
            "status": b4_res["status"],
            "champion": b4_res["champion"],
            "core_h1_v8b_adj_used_for_transcription": False,
            "midi_range": b4_res["midi_range"],
            "n_events": int(b4_res["n_events"]),
            "sub_f1_lt29_energy_share": b4_res["sub_f1_lt29_energy_share"],
            "sub_f1_lt29_b4_note_count": b4_res.get("sub_f1_lt29_b4_note_count", 0),
            "sub_f1_lt29_delegated": bool(b4_res["sub_f1_lt29_delegated"]),
            "sub_f1_lt29_handler": b4_res.get("sub_f1_lt29_handler"),
            "b4_wall_s": round(b4_wall_s, 3),
        },
        "daw_midi_counts": midi_counts,
        "step3_note_source": step3_note_source,
        "step3_status": s3_res["status"],
        "step3_n_segments": int(s3_res["n_segments"]),
        "step3_summary": s3_sum,
        "step3_segment_readouts": s3_res["segment_readouts"],
        "drive_guard_b4_notes": dg_b4,
        "drive_guard_midi_notes": dg_midi,
        "drive_guard_active": dg_active,
        "velocity_policy": vel_policy,
        "solo_bus_comp_telemetry": solo_bc,
        "timing_and_vram": {
            "b4_wall_s": round(b4_wall_s, 3),
            "step3_wall_s": round(s3_wall_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "step3_over_b4_ratio": round(step3_over_b4, 4) if step3_over_b4 is not None else None,
            "hybrid_over_b4_ratio": round(hybrid_over_b4, 4) if hybrid_over_b4 is not None else None,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "peak_vram_gb": round(peak_vram_mb / 1024.0, 4),
        },
    }
    report["nonfinite_count"] = int(s3_res.get("nonfinite_count", 0)) + int(count_nonfinite(report))
    return report


def format_hybrid_stem_brief(report: Optional[Dict[str, Any]]) -> str:
    """Compact one-line human-readable telemetry string for pipeline stdout logs."""
    if not isinstance(report, dict):
        return "hybrid_step3=none"
    b4 = report.get("b4_transcription") or {}
    s3 = report.get("step3_summary") or {}
    dg = report.get("drive_guard_active") or {}
    vp = report.get("velocity_policy") or {}
    tv = report.get("timing_and_vram") or {}
    dg_st = dg.get("status", "no_dry_ref")
    d_odd = dg.get("delta_tilt_odd_db")
    aln = dg.get("aligned_note_frac")
    dg_s = f"{dg_st}(dOdd={d_odd:+.2f}dB,aln={aln:.2f})" if (d_odd is not None and aln is not None) else str(dg_st)
    rt60 = s3.get("bus_rt60_s")
    rt_s = f"{float(rt60):.2f}s" if rt60 is not None else "n/a"
    v_pol = vp.get("policy", "n/a")
    sub_tag = " <29->L4Bass" if b4.get("sub_f1_lt29_delegated") else ""
    ratio = tv.get("hybrid_over_b4_ratio")
    rat_s = f"{float(ratio):.2f}x" if ratio is not None else "n/a"
    return (
        f"B4={b4.get('n_events', 0)}n{sub_tag} | S3={s3.get('insert_fam_top', 'n/a')}/{s3.get('bus_fam_top', 'n/a')} "
        f"RT60={rt_s} | DriveGuard={dg_s} | Vel={v_pol} "
        f"| VRAM={tv.get('peak_vram_gb', 0.0):.2f}GB Wall={tv.get('total_wall_s', 0.0):.1f}s({rat_s}) NF={report.get('nonfinite_count', 0)}"
    )


def reconcile_sibling_notes_with_sepfree_parent(
    sibling_notes: List[Dict[str, Any]],
    parent_events: Sequence[Dict[str, Any]],
    ref_sibling_stereo: np.ndarray,
    other_sibling_refs: Sequence[np.ndarray],
    *,
    sr: int = SR_DEFAULT,
    pre_tune_cents: float = 0.0,
    default_vel: int = 92,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Stage 6B Arm 3 (`D-S6B-P3`): Separator-Free Unsplit-Parent Cross-Verification for Stage-2 Sibling Stems.

    Uses `b4_sepfree_6b` perception on the exact unsplit Stage-2 parent sum (`sum(siblings)`, residual `<= 1e-6`,
    zero separator spectral holes) to:
    1. Prune separator-hallucinated `+-1 st` minor-2nd ghosts and short mask-flutter spikes absent in the unsplit parent.
    2. Recover sustained chord tones (`>= 0.18 s`) notched out of a sibling by Stage-2 masking when stereo-power
       (`|L|^2 + |R|^2`, immune to wide anti-phase pads) confirms this sibling owns the note.
    """
    import audio_midi_pro as _amp  # noqa: PLC0415

    if not parent_events or ref_sibling_stereo is None or len(ref_sibling_stereo) < 512:
        return list(sibling_notes), {
            "n_parent_events": int(len(parent_events or ())),
            "n_pruned_m2_ghost": 0,
            "n_pruned_flutter": 0,
            "n_recovered_notch": 0,
        }

    tun_st = float(pre_tune_cents) / 100.0
    par_by_pitch: Dict[int, List[Tuple[float, float]]] = {}
    par_all: List[Tuple[float, float, int]] = []
    for pe in parent_events:
        pm = int(pe.get("pitch_midi", pe.get("pitch", -1)))
        t0 = float(pe.get("onset_s", pe.get("start", 0.0)))
        t1 = float(pe.get("offset_s", pe.get("end", 0.0)))
        if 29 <= pm <= 104 and t1 > t0 + 0.04:
            par_by_pitch.setdefault(pm, []).append((t0, t1))
            par_all.append((t0, t1, pm))

    def _has_overlap(spans: Sequence[Tuple[float, float]], t0: float, t1: float, pad_s: float = 0.10, min_ov: float = 0.04) -> bool:
        for a, b in spans:
            if min(t1 + pad_s, b) - max(t0 - pad_s, a) >= min_ov:
                return True
        return False

    def _seg_stereo_rms_db(arr: np.ndarray, t0: float, t1: float) -> float:
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(arr), int(round(min(t1, t0 + 0.35) * sr)))
        if s1 - s0 < 256:
            s1 = min(len(arr), s0 + 256)
        if s1 - s0 < 128:
            return -120.0
        seg = arr[s0:s1]
        if seg.ndim == 2 and seg.shape[1] >= 2:
            # REDUCTION_OK: axis=stereo_power_window_rms | risk=mono_cancellation | preserved=channel_energy_summed_before_sqrt_not_LplusR
            e_l = float(np.sum(seg[:, 0].astype(np.float64) ** 2)) / float(seg.shape[0])
            e_r = float(np.sum(seg[:, 1].astype(np.float64) ** 2)) / float(seg.shape[0])
            rms = math.sqrt(0.5 * (e_l + e_r) + 1e-24)
        else:
            v = seg.reshape(-1).astype(np.float64)
            rms = math.sqrt(float(np.sum(v * v)) / float(max(1, v.size)) + 1e-24)
        return float(20.0 * math.log10(rms + 1e-12))

    kept: List[Dict[str, Any]] = []
    n_pruned_m2 = 0
    n_pruned_flut = 0
    for nt in sibling_notes:
        pm = int(nt["pitch"])
        t0 = float(nt["start"])
        t1 = float(nt["end"])
        dur = t1 - t0
        in_parent = _has_overlap(par_by_pitch.get(pm, ()), t0, t1, pad_s=0.12, min_ov=0.04)
        if in_parent:
            kept.append(nt)
            continue
        seg_db = _seg_stereo_rms_db(ref_sibling_stereo, t0, t1)
        # Check if an adjacent `+-1 st` note IS active in the unsplit parent -> separator-induced m2 ghost!
        adj_par = _has_overlap(par_by_pitch.get(pm - 1, ()), t0, t1, pad_s=0.06, min_ov=0.05) or _has_overlap(
            par_by_pitch.get(pm + 1, ()), t0, t1, pad_s=0.06, min_ov=0.05
        )
        if adj_par:
            # 100% gain-invariant stereo-power check: protect balanced true jazz m2 at ANY stem loudness!
            h1_self, _ = _amp._nb_f0_h2_signal_db(ref_sibling_stereo, int(sr), pm, t0, t1, tun_st)
            h1_adj_lo, _ = _amp._nb_f0_h2_signal_db(ref_sibling_stereo, int(sr), pm - 1, t0, t1, tun_st) if pm > 21 else (-120.0, -120.0)
            h1_adj_hi, _ = _amp._nb_f0_h2_signal_db(ref_sibling_stereo, int(sr), pm + 1, t0, t1, tun_st) if pm < 108 else (-120.0, -120.0)
            h1_adj = max(h1_adj_lo, h1_adj_hi)
            if (h1_adj - h1_self) >= 3.5 or (h1_self - seg_db) < -26.0:
                n_pruned_m2 += 1
                continue
        # Short mask-flutter spike absent in unsplit parent AND buried >26 dB below this sibling's own stereo RMS
        if dur < 0.22:
            h1_self, h2_self = _amp._nb_f0_h2_signal_db(ref_sibling_stereo, int(sr), pm, t0, t1, tun_st)
            if (h1_self - seg_db) < -26.0 and (h2_self - seg_db) < -26.0:
                n_pruned_flut += 1
                continue
        kept.append(nt)

    # Recover sustained chord tones present in the unsplit parent that were notched out of this sibling
    kept_by_pitch: Dict[int, List[Tuple[float, float]]] = {}
    for nt in kept:
        kept_by_pitch.setdefault(int(nt["pitch"]), []).append((float(nt["start"]), float(nt["end"])))

    n_rec = 0
    for t0, t1, pm in par_all:
        if (t1 - t0) < 0.18 or pm < 29 or pm > 96:
            continue
        if _has_overlap(kept_by_pitch.get(pm, ()), t0, t1, pad_s=0.10, min_ov=0.08):
            continue
        # Never introduce an unverified `+-1 st` clash against an already-kept sibling note!
        if _has_overlap(kept_by_pitch.get(pm - 1, ()), t0, t1, pad_s=0.04, min_ov=0.05) or _has_overlap(
            kept_by_pitch.get(pm + 1, ()), t0, t1, pad_s=0.04, min_ov=0.05
        ):
            continue
        seg_db = _seg_stereo_rms_db(ref_sibling_stereo, t0, t1)
        if seg_db < -78.0:
            continue
        h1_self, h2_self = _amp._nb_f0_h2_signal_db(ref_sibling_stereo, int(sr), pm, t0, t1, tun_st)
        if (h1_self - seg_db) < -24.0 and (h2_self - seg_db) < -22.0:
            continue
        # Confirm this sibling owns the primary stereo power share of this parent note vs other siblings
        other_best = -120.0
        for o_ref in other_sibling_refs:
            if o_ref is not None and len(o_ref) >= 512:
                h1_o, _ = _amp._nb_f0_h2_signal_db(o_ref, int(sr), pm, t0, t1, tun_st)
                if h1_o > other_best:
                    other_best = h1_o
        if h1_self >= other_best - 1.5 and (h1_self - seg_db) >= -24.0:
            kept.append({"pitch": pm, "start": t0, "end": t1, "vel": int(max(40, min(120, default_vel)))})
            kept_by_pitch.setdefault(pm, []).append((t0, t1))
            n_rec += 1

    kept.sort(key=lambda z: (float(z["start"]), int(z["pitch"])))
    return kept, {
        "n_parent_events": int(len(par_all)),
        "n_pruned_m2_ghost": int(n_pruned_m2),
        "n_pruned_flutter": int(n_pruned_flut),
        "n_recovered_notch": int(n_rec),
    }


def verify_legacy_lt29_bass_notes(
    lt29_notes: Sequence[Dict[str, Any]],
    b4_notes: Sequence[Dict[str, Any]],
    ref_wet_stereo: np.ndarray,
    *,
    sr: int = SR_DEFAULT,
    pre_tune_cents: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Pure-acoustic, scale-invariant (`c^0`) verifier for delegated legacy `< MIDI 29` sub-F1 bass notes.

    Prevents legacy Basic-Pitch octave-below hallucinations (e.g. `G#0 / MIDI 20` over real `G#1 / MIDI 32`
    on `not_fair_real`) from poisoning `B4`'s bass transcription while 100% preserving genuine ultra-low
    `< MIDI 29` sub-bass fundamentals (e.g. `Eb0 / F0 / G0` down to `22 Hz`):
      - Measures high-resolution (`>= 0.45 s` window) stereo-power narrowband `H1(p)`, `H1(p+12)`, `H3(p)`
        with `+-24 ct` scan and non-harmonic `0.707*f0 / 1.414*f0` trough SNR.
      - Keeps `p` when `p` has genuine fundamental support (`h1_p >= h1_up - 12 dB & snr_p >= 6 dB`) OR
        odd-harmonic HPF proof (`h1_p >= h1_up - 18 dB & snr_p >= 4 dB & h3_p >= h1_up - 8 dB`).
      - When `p` is empty while `p+12` is strong: drops duplicate sub-octave ghost if `b4_notes` already
        covers `p+12` (`overlap >= 50 ms`), or promotes `p -> p+12` to recover the real fundamental!
      - Drops silent-rest ghosts (`h1_p <= -74 dB` and `h1_up <= -74 dB`).
    """
    stats = {
        "kept_lt29": 0,
        "promoted_lt29_oct": 0,
        "dropped_lt29_sub": 0,
        "dropped_lt29_silent": 0,
    }
    if not lt29_notes:
        return [], stats
    import audio_midi_pro as _amp  # noqa: PLC0415

    arr = _ensure_stereo_f32(ref_wet_stereo)
    n_tot = len(arr)
    if n_tot < 512:
        kept_fb = [dict(n) for n in lt29_notes]
        stats["kept_lt29"] = len(kept_fb)
        return kept_fb, stats

    tun_st = (float(pre_tune_cents) / 100.0) if (math.isfinite(float(pre_tune_cents)) and abs(float(pre_tune_cents)) >= 4.0) else 0.0
    a4_hz = 440.0 * (2.0 ** (tun_st / 12.0))
    sr_i = int(sr)
    min_len = int(round(0.45 * sr_i))
    max_len = int(round(1.20 * sr_i))
    all_ctx_notes = list(lt29_notes) + list(b4_notes)

    out: List[Dict[str, Any]] = []
    for _idx_n, n in enumerate(lt29_notes):
        p = int(n["pitch"])
        t0 = max(0.0, float(n["start"]))
        t1 = max(t0 + 0.05, float(n["end"]))
        dur_n = t1 - t0
        s0 = max(0, int(round(t0 * sr_i)))
        s1 = min(n_tot, int(round(min(t1, t0 + 1.20) * sr_i)))
        if (s1 - s0) < min_len:
            pad = (min_len - (s1 - s0)) // 2
            s0 = max(0, s0 - pad)
            s1 = min(n_tot, s0 + min_len)
            s0 = max(0, s1 - min_len)
        if (s1 - s0) > max_len:
            s1 = s0 + max_len
        if (s1 - s0) < 256:
            out.append(dict(n))
            stats["kept_lt29"] += 1
            continue

        seg = arr[s0:s1]
        n_seg = len(seg)
        win = np.hanning(n_seg)
        t_ax = np.arange(n_seg, dtype=np.float64) / float(sr_i)
        f_p = a4_hz * (2.0 ** ((float(p) - 69.0) / 12.0))
        ct_grid = (-24.0, -12.0, 0.0, 12.0, 24.0)
        h1_p = max(_amp._nb_tone_power_db(seg, t_ax, win, f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_grid)
        h1_up = max(_amp._nb_tone_power_db(seg, t_ax, win, 2.0 * f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_grid)
        h3_p = max(_amp._nb_tone_power_db(seg, t_ax, win, 3.0 * f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_grid)
        fl_lo = _amp._nb_tone_power_db(seg, t_ax, win, max(12.0, f_p * 0.7071), True)
        fl_hi = _amp._nb_tone_power_db(seg, t_ax, win, f_p * 1.4142, True)
        snr_p = float(h1_p - min(fl_lo, fl_hi))
        fl_up_hi = _amp._nb_tone_power_db(seg, t_ax, win, 2.0 * f_p * 1.4142, True)
        snr_up = float(h1_up - min(fl_hi, fl_up_hi))

        real_sub = (
            (h1_p > -74.0)
            and (
                (h1_p >= h1_up - 12.0 and snr_p >= 6.0)
                or (h1_p >= h1_up - 18.0 and snr_p >= 4.0 and h3_p >= h1_up - 8.0)
            )
        )
        if real_sub and dur_n < 0.12:
            # Rayleigh-resolved adjacent-semitone glitch guard (`Contract 100`, Bug A):
            # A <120 ms (<~4-5 cycle) delegated sub-bass blip sitting within <=60 ms of an adjacent
            # semitone `p+-1` can pass the 0.45 s sub-Rayleigh check via skirt leakage from `p+-1`
            # (e.g. `fkj 05_bass` 70 ms `E1` glitch inside a pure `D#1` sustain). Drop ONLY when BOTH:
            #   (1) over a Rayleigh-resolved Hann window (`max(0.85 s, 1.8 / df_semi)`), `p+-1` beats `p` by >= 3.0 dB, AND
            #   (2) inside the blip's own `[t0, t1]` interval, `p` does NOT beat `p+-1` at `H1` (> +0.5 dB)
            #       or at `H2` (>= +2.0 dB), preserving 100% of genuine brief chromatic passing notes!
            adj_ps = {
                int(m["pitch"])
                for _jm, m in enumerate(all_ctx_notes)
                if (_jm != _idx_n)
                and abs(int(m["pitch"]) - p) == 1
                and float(m["end"]) >= t0 - 0.06
                and float(m["start"]) <= t1 + 0.06
            }
            if adj_ps:
                df_semi = max(0.5, f_p * ((2.0 ** (1.0 / 12.0)) - 1.0))
                ray_s = min(1.50, max(0.85, 1.8 / df_semi))
                ray_len = min(n_tot, int(round(ray_s * sr_i)))
                mid_i = int(round(0.5 * (t0 + t1) * sr_i))
                r0 = max(0, mid_i - ray_len // 2)
                r1 = min(n_tot, r0 + ray_len)
                r0 = max(0, r1 - ray_len)
                o0 = max(0, int(round(t0 * sr_i)))
                o1 = min(n_tot, int(round(t1 * sr_i)))
                if (r1 - r0) >= min_len and (o1 - o0) >= 256:
                    seg_r = arr[r0:r1]
                    win_r = np.hanning(len(seg_r))
                    t_r = np.arange(len(seg_r), dtype=np.float64) / float(sr_i)
                    seg_o = arr[o0:o1]
                    win_o = np.hanning(len(seg_o))
                    t_o = np.arange(len(seg_o), dtype=np.float64) / float(sr_i)
                    ct_adj = (-15.0, 0.0, 15.0)
                    h1_p_r = max(_amp._nb_tone_power_db(seg_r, t_r, win_r, f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                    h1_p_o = max(_amp._nb_tone_power_db(seg_o, t_o, win_o, f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                    h2_p_o = max(_amp._nb_tone_power_db(seg_o, t_o, win_o, 2.0 * f_p * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                    is_adj_glitch = False
                    for ap in sorted(adj_ps):
                        f_ap = a4_hz * (2.0 ** ((float(ap) - 69.0) / 12.0))
                        h1_ap_r = max(_amp._nb_tone_power_db(seg_r, t_r, win_r, f_ap * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                        h1_ap_o = max(_amp._nb_tone_power_db(seg_o, t_o, win_o, f_ap * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                        h2_ap_o = max(_amp._nb_tone_power_db(seg_o, t_o, win_o, 2.0 * f_ap * (2.0 ** (dc / 1200.0)), True) for dc in ct_adj)
                        if (h1_ap_r >= h1_p_r + 3.0) and (h1_ap_o >= h1_p_o - 0.5) and (h2_p_o < h2_ap_o + 2.0):
                            is_adj_glitch = True
                            break
                    if is_adj_glitch:
                        stats["dropped_lt29_adj_glitch"] = int(stats.get("dropped_lt29_adj_glitch", 0)) + 1
                        continue

        if real_sub:
            out.append(dict(n))
            stats["kept_lt29"] += 1
        elif h1_up > -72.0 and snr_up >= 6.0:
            p_up = p + 12
            has_b4_up = any(
                int(bn["pitch"]) == p_up and (min(t1, float(bn["end"])) - max(t0, float(bn["start"]))) >= 0.05
                for bn in b4_notes
            )
            if has_b4_up:
                stats["dropped_lt29_sub"] += 1
            else:
                out.append({**n, "pitch": p_up})
                stats["promoted_lt29_oct"] += 1
        else:
            stats["dropped_lt29_silent"] += 1

    return out, stats


def transcribe_melodic_stem_to_b4_midi(
    ref_wet_stereo: np.ndarray,
    out_midi_path: Path,
    *,
    sr: int = SR_DEFAULT,
    stem_key: str = "",
    is_bass: bool = False,
    legacy_midi_path: Optional[Path] = None,
    ref_mix_mono: Optional[np.ndarray] = None,
    pre_tune_cents: float = 0.0,
    pb_range_sections: Optional[Sequence[Tuple[float, float, float]]] = None,
    section_tuning_cents: Optional[Sequence[Tuple[float, float, float]]] = None,
    catalog_vel_range_db: Optional[float] = None,
    catalog_vel_range_physical: bool = False,
    apply_hygiene: bool = True,
    base_vel: float = 88.0,
    abstain_vel: int = 96,
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
    sepfree_parent_events: Optional[Sequence[Dict[str, Any]]] = None,
    sepfree_other_sibling_refs: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Arm 1 (`Part B-2A-1`, Director Entry 135 `D-E135-2`): Canonical Melodic MIDI Cutover (`B4` + `Step 3` velocity).

    Non-destructively writes a byte-frozen `B4` (`H1_V74_MERGED`, `MIDI 21..108`) MIDI file with:
    - universal Layer-3 varispeed `A=440.00 Hz` pre-centering (`|pre_tune_cents| >= 8 ct`) + exact `1 / r`
      timestamp recovery + automatic `sync_midi_tuning_lock` pitch-bend lock on non-440 songs,
    - `3.0 s` overlapped `48.0 s` macro-window boundary note stitching (`[P-PB1-N2]`),
    - canonical `< MIDI 29` sub-F1 bass delegation (`16384`-pt Layer-4 / `pluck_lock_and_prune_bass`),
    - `H1_V8_STEP3_FACTORIZED` per-note `vel_rel_preds` gated by `decide_velocity_abstention`,
    - optional pure-acoustic intra-stem minor-2nd tail-leak hygiene (never drops simultaneous chord tones,
      never falls back to BasicPitch `MIDI 29..108` notes).
    """
    import audio_midi_pro as _amp  # noqa: PLC0415

    ref_w = _ensure_stereo_f32(ref_wet_stereo)
    dur_orig_s = float(len(ref_w)) / float(sr)
    t0 = time.perf_counter()

    # Load legacy MIDI metadata ONLY (tempo/tpb/channel/program + `< MIDI 29` delegated sub-F1 bass notes!)
    tpb, tempo, ch, prog = 480, 500000, 0, None
    legacy_lt29_notes: List[Dict[str, Any]] = []
    legacy_pbs: List[Tuple[float, int]] = []
    legacy_ccs: List[Tuple[float, int, int]] = []
    if legacy_midi_path is not None and Path(legacy_midi_path).is_file():
        try:
            leg_ns, leg_pbs, leg_ccs, tpb, tempo = _amp._load_midi_full_events(Path(legacy_midi_path))
            ch, prog = _amp._detect_midi_channel_and_program(Path(legacy_midi_path))
            legacy_pbs = list(leg_pbs)
            legacy_ccs = list(leg_ccs)
            for ln in leg_ns:
                if int(ln.get("pitch", 60)) < 29:
                    legacy_lt29_notes.append({
                        "pitch": int(ln["pitch"]),
                        "start": float(ln["start"]),
                        "end": float(ln["end"]),
                        "vel": int(max(1, min(127, round(float(ln.get("vel", abstain_vel)))))),
                    })
        except Exception:
            pass

    # Universal Layer-3 Varispeed A4-Centering: shift non-440 audio cleanly to `A=440.00 Hz` for B4 & Step 3!
    ref_for_b4, r_tune = varispeed_center_audio_to_a440(ref_w, pre_tune_cents, sr=sr)
    lt29_hint = (
        [
            dict(n, start=float(n["start"]) * r_tune, end=float(n["end"]) * r_tune)
            for n in legacy_lt29_notes
        ]
        if (r_tune != 1.0 and legacy_lt29_notes)
        else legacy_lt29_notes
    )

    variant = _normalize_b4_model_variant(b4_model_variant)
    d_mode = _normalize_b4_decode_mode(b4_decode_mode)
    if bool(is_bass) and d_mode in ("v6_guarded_soft", "v6_survival_bond"):
        d_mode = "v6_default"
    shared_npy = _save_temp_wav_npy(ref_for_b4) if len(ref_for_b4) >= 128 else None
    try:
        b4_res = transcribe_isolated_stem_b4(
            ref_for_b4,
            sr=sr,
            is_bass=is_bass,
            midi_notes_hint=lt29_hint if lt29_hint else None,
            macro_window_s=macro_window_s,
            overlap_s=overlap_s,
            b4_model_variant=variant,
            b4_decode_mode=d_mode,
            _shared_npy_path=shared_npy,
        )
        events_k1_stretched = list(b4_res.get("events_k1") or [])
        s3_res = extract_step3_k1_readout(
            ref_for_b4,
            events_k1_stretched,
            sr=sr,
            macro_window_s=macro_window_s,
            _shared_npy_path=shared_npy,
        )
    finally:
        if shared_npy is not None:
            try:
                os.remove(shared_npy)
            except OSError:
                pass

    # Exact `1 / r_tune` inverse timestamp recovery back to original song clock (`0.00 ms` drift!)
    if r_tune != 1.0:
        events_k1 = [
            dict(
                ev,
                onset_s=round(float(ev["onset_s"]) / r_tune, 5),
                offset_s=round(float(ev["offset_s"]) / r_tune, 5),
            )
            for ev in events_k1_stretched
        ]
    else:
        events_k1 = events_k1_stretched

    s3_sum = s3_res.get("summary")
    vel_rel_idx = list(s3_res.get("vel_rel_by_note_idx") or [])
    if len(vel_rel_idx) != len(events_k1):
        vel_rel_idx = [0.0] * len(events_k1)

    vel_policy: Optional[Dict[str, Any]] = None
    use_dyn_vel = False
    if s3_sum is not None:
        vel_policy = decide_velocity_abstention(
            p_flat_prior_v10=float(s3_sum["p_flat_prior_v10"]),
            p_clip_dyn_adj=float(s3_sum["p_clip_dyn_adj"]),
            catalog_vel_range_db=catalog_vel_range_db,
            bus_comp_prob=float(s3_sum["bus_comp_prob"]),
            catalog_vel_range_physical=bool(catalog_vel_range_physical),
        )
        use_dyn_vel = (str(vel_policy.get("policy", "")) == "apply_relative_velocity_dynamic")

    # Assemble DAW MIDI notes from stitched B4 (`MIDI 21..108`, or `29..108` when `< MIDI 29` bass is delegated)
    sub_del = bool(b4_res.get("sub_f1_lt29_delegated", False))
    b4_notes_daw: List[Dict[str, Any]] = []
    n_dropped_short = 0
    for idx, ev in enumerate(events_k1):
        pm = int(ev["pitch_midi"])
        if sub_del and pm < 29:
            continue
        on_s = max(0.0, float(ev["onset_s"]))
        off_s = float(ev["offset_s"])
        if (off_s - on_s) < 0.035:
            if apply_hygiene:
                n_dropped_short += 1
                continue
            off_s = on_s + 0.05
        if use_dyn_vel:
            v_i = int(round(float(np.clip(float(base_vel) + float(vel_rel_idx[idx]), 36.0, 122.0))))
        else:
            v_i = int(max(1, min(127, abstain_vel)))
        b4_notes_daw.append({"pitch": pm, "start": on_s, "end": off_s, "vel": v_i})

    # Optional pure-acoustic hygiene (never uses legacy BasicPitch notes for MIDI 29..108!)
    n_tail_trimmed = 0
    bass_pluck_stats: Dict[str, Any] = {}
    acoustic_prune_stats: Dict[str, Any] = {}
    sepfree_parent_stats: Dict[str, Any] = {}
    if variant in SEPFREE_B4_MODEL_VARIANTS and (not is_bass) and sepfree_parent_events:
        b4_notes_daw, sepfree_parent_stats = reconcile_sibling_notes_with_sepfree_parent(
            b4_notes_daw,
            sepfree_parent_events,
            ref_w,
            sepfree_other_sibling_refs or (),
            sr=int(sr),
            pre_tune_cents=(float(pre_tune_cents) if (r_tune != 1.0) else 0.0),
            default_vel=int(abstain_vel),
        )
    if apply_hygiene and b4_notes_daw:
        # 1. Pure-acoustic A4-centered silent-rest, simultaneous-chord & Gate-H1 chroma ghost pruner
        #    (preserves Step 3 velocities on every surviving note; zero BasicPitch fallback!).
        b4_notes_daw, acoustic_prune_stats = _amp.prune_acoustic_midi_ghosts(
            b4_notes_daw,
            ref_w,
            sr=int(sr),
            ref_mix_audio=ref_mix_mono,
            is_bass=bool(is_bass),
            pre_tune_cents=(float(pre_tune_cents) if (r_tune != 1.0) else 0.0),
            section_tuning_cents=list(section_tuning_cents) if section_tuning_cents else None,
        )
        if is_bass:
            try:
                mono_w = (0.5 * (ref_w[:, 0].astype(np.float64) + ref_w[:, 1].astype(np.float64)))
                b4_notes_daw, bass_pluck_stats = _amp.pluck_lock_and_prune_bass(b4_notes_daw, mono_w, int(sr))
            except Exception as _bp_exc:
                bass_pluck_stats = {"warn": str(_bp_exc)}
        else:
            # 2. Gate-14-aligned acoustic-verified intra-stem minor-2nd decaying tail-leak trim:
            #    Matches `audio_diagnostics_pro.py` Gate 14 (`is_tail14` & stereo-power cluster balance) 1:1:
            #    - Always trims long-stagger tail overhangs (`st_b - st_a > 180 ms` and `ov < 55%` of shorter note),
            #      which Gate 14 unconditionally counts as `m2_unverified`.
            #    - On rolled/sustained semitone overlaps (`<= 180 ms` or `ov >= 55%`), protects genuine neo-soul
            #      maj7/min9 clusters (`E4+F4`, `A4+Bb4`) ONLY when stereo-power `_nb_f0_h2_signal_db` confirms
            #      both pitches are balanced & non-decayed; trims decaying/unbalanced tail leaks cleanly!
            b4_notes_daw.sort(key=lambda z: (float(z["start"]), int(z["pitch"])))
            _tun_st_b4 = (float(pre_tune_cents) / 100.0) if (r_tune != 1.0) else 0.0
            _sec_tun_b4 = (
                [(float(s0), float(s1), float(ct)) for s0, s1, ct in section_tuning_cents]
                if section_tuning_cents
                else []
            )

            def _tun_st_at_b4(t_q: float) -> float:
                for _s0_b, _s1_b, _ct_b in _sec_tun_b4:
                    if _s0_b <= t_q <= _s1_b:
                        return float(np.clip(_ct_b / 100.0, -1.0, 1.0))
                return _tun_st_b4

            for i_a, na in enumerate(b4_notes_daw):
                st_a, en_a, p_a = float(na["start"]), float(na["end"]), int(na["pitch"])
                dur_a = en_a - st_a
                if dur_a < 0.08:
                    continue
                new_en = en_a
                for j_b in range(i_a + 1, len(b4_notes_daw)):
                    nb = b4_notes_daw[j_b]
                    st_b, en_b = float(nb["start"]), float(nb["end"])
                    if st_b >= new_en - 0.044:
                        break
                    if st_b < st_a + 0.055:
                        continue
                    if abs(int(nb["pitch"]) - p_a) == 1:
                        ov_t1 = min(new_en, en_b)
                        ov_ab = ov_t1 - st_b
                        if ov_ab < 0.045:
                            continue
                        dur_min_ab = max(0.05, min(dur_a, en_b - st_b))
                        is_tail_ab = ((st_b - st_a) > 0.180) and (ov_ab < 0.55 * dur_min_ab)
                        if is_tail_ab:
                            _do_trim = True
                        elif ref_w is not None and len(ref_w) >= 512:
                            _av_a4 = 1 if int(nb["pitch"]) > p_a else -1
                            _t_st_a = _tun_st_at_b4(st_b)
                            _h1_ons, _ = _amp._nb_f0_h2_signal_db(
                                ref_w, int(sr), p_a, st_a, min(en_a, st_a + 0.14), _tun_st_at_b4(st_a),
                                scan_cents=24.0, avoid_dir=_av_a4,
                            )
                            _h1_ov, _h2_ov = _amp._nb_f0_h2_signal_db(
                                ref_w, int(sr), p_a, st_b, ov_t1, _t_st_a,
                                scan_cents=24.0, avoid_dir=_av_a4,
                            )
                            _h1_b_ov, _h2_b_ov = _amp._nb_f0_h2_signal_db(
                                ref_w, int(sr), int(nb["pitch"]), st_b, ov_t1, _t_st_a,
                                scan_cents=24.0, avoid_dir=-_av_a4,
                            )
                            _is_balanced_cluster = (
                                (_h1_ons - _h1_ov) < 2.2
                                and abs(_h1_ov - _h1_b_ov) <= 6.5
                                and abs(_h2_ov - _h2_b_ov) <= 7.5
                                and min(_h1_ov, _h1_b_ov) > -60.0
                            )
                            _do_trim = not _is_balanced_cluster
                        else:
                            _do_trim = True
                        if not _do_trim:
                            continue
                        cand_en = max(st_a + 0.050, st_b - 0.015)
                        if cand_en < new_en:
                            new_en = cand_en
                            break
                if new_en < en_a - 1e-4:
                    na["end"] = new_en
                    n_tail_trimmed += 1

    # Merge acoustically verified `< MIDI 29` Layer-4 sub-F1 bass notes strictly when `sub_del` is active
    final_notes = list(b4_notes_daw)
    n_lt29_preserved = 0
    lt29_verify_stats: Dict[str, int] = {"kept_lt29": 0, "promoted_lt29_oct": 0, "dropped_lt29_sub": 0, "dropped_lt29_silent": 0}
    if sub_del and legacy_lt29_notes:
        if apply_hygiene:
            verified_lt29, lt29_verify_stats = verify_legacy_lt29_bass_notes(
                legacy_lt29_notes,
                b4_notes_daw,
                ref_w,
                sr=int(sr),
                pre_tune_cents=(float(pre_tune_cents) if (r_tune != 1.0) else 0.0),
            )
            final_notes.extend(verified_lt29)
            n_lt29_preserved = len(verified_lt29)
        else:
            final_notes.extend(legacy_lt29_notes)
            n_lt29_preserved = len(legacy_lt29_notes)
    final_notes.sort(key=lambda z: (float(z["start"]), int(z["pitch"])))

    # Write non-destructively to `out_midi_path` (preserve tempo/tpb/channel/program; apply clean pitch-bend lock!)
    out_p = Path(out_midi_path)
    varispeed_engaged = (r_tune != 1.0)
    cm_pitch_bends: List[Tuple[float, int]] = []
    cm_pb_stats: Dict[str, Any] = {"engaged": False, "n_bends": 0}
    if (not is_bass) and apply_hygiene and len(final_notes) >= 2:
        try:
            a4_eff_pb = float(440.0 * (2.0 ** (float(pre_tune_cents) / 1200.0))) if varispeed_engaged else 440.0
            cm_pitch_bends, cm_pb_stats = _amp.extract_common_mode_pitch_bends(
                final_notes,
                ref_w,
                sr=int(sr),
                a4_ref_hz=a4_eff_pb,
                pb_range_sections=list(pb_range_sections) if pb_range_sections else None,
            )
        except Exception as _pb_exc:
            cm_pb_stats = {"engaged": False, "n_bends": 0, "error": f"{type(_pb_exc).__name__}: {_pb_exc}"}
            print(f"  [B4-PitchBend] WARN extract_common_mode_pitch_bends failed: {cm_pb_stats['error']}", flush=True)
    eff_pitch_bends = (
        legacy_pbs
        if (is_bass and (not varispeed_engaged))
        else (cm_pitch_bends if cm_pitch_bends else None)
    )
    _amp.write_midi_notes(
        out_p,
        final_notes,
        pitch_bends=eff_pitch_bends,
        ccs=None,
        tpb=tpb,
        tempo=tempo,
        channel=ch,
        backup_orig=False,
        program=prog,
    )
    tuning_lock_applied = False
    if (varispeed_engaged or bool(section_tuning_cents)) and out_p.is_file():
        _amp.sync_midi_tuning_lock(
            out_p,
            float(pre_tune_cents) if varispeed_engaged else 0.0,
            pb_range_sections=list(pb_range_sections) if pb_range_sections else None,
            section_tuning_cents=list(section_tuning_cents) if section_tuning_cents else None,
            dur_s=dur_orig_s,
            backup_orig=False,
        )
        tuning_lock_applied = True

    cov_audit = audit_midi_audio_coverage(ref_w, final_notes, sr=sr, win_s=4.0, active_rms_db=-55.0)
    vels_out = [int(n["vel"]) for n in final_notes]
    wall_s = time.perf_counter() - t0
    peak_vram_mb = max(float(b4_res.get("peak_vram_mb", 0.0)), float(s3_res.get("peak_vram_mb", 0.0)))
    rep: Dict[str, Any] = {
        "stem_key": str(stem_key),
        "midi_source": (
            f"{variant}_tier2"
            if variant in ("b4_tier2_ewald", "b4_tier2_zeeman")
            else (
                "b4_sepfree_6b_stage6b_arm3"
                if variant == "b4_sepfree_6b"
                else ("b4_da_pathc_v3_stage4b1" if variant == "b4_da_v3" else "b4_h1_v74_merged_partb2_arm1")
            )
        ),
        "b4_model_variant": str(b4_res.get("b4_model_variant", variant)),
        "b4_ckpt_sha256": b4_res.get("b4_ckpt_sha256"),
        "b4_decode_mode": str(b4_res.get("b4_decode_mode", d_mode)),
        "out_midi_path": str(out_p),
        "is_bass": bool(is_bass),
        "apply_hygiene": bool(apply_hygiene),
        "pre_tune_cents_applied": round(float(pre_tune_cents) if varispeed_engaged else 0.0, 2),
        "varispeed_ratio": round(float(r_tune), 6),
        "tuning_lock_applied": bool(tuning_lock_applied),
        "coverage_audit": cov_audit,
        "macro_window_s": float(b4_res.get("macro_window_s", macro_window_s)),
        "overlap_s": float(b4_res.get("overlap_s", overlap_s)),
        "n_macro_windows": int(b4_res.get("n_macro_windows", 1)),
        "b4_n_events_raw": int(len(events_k1)),
        "n_notes_out": int(len(final_notes)),
        "sub_f1_lt29_delegated": bool(sub_del),
        "n_lt29_preserved": int(n_lt29_preserved),
        "n_dropped_short": int(n_dropped_short),
        "n_tail_trimmed": int(n_tail_trimmed),
        "acoustic_prune_stats": acoustic_prune_stats,
        "sepfree_parent_stats": sepfree_parent_stats,
        "pitch_bend_stats": cm_pb_stats,
        "bass_pluck_stats": bass_pluck_stats,
        "velocity_policy": vel_policy,
        "velocity_dynamic_applied": bool(use_dyn_vel),
        "vel_min": int(min(vels_out)) if vels_out else 0,
        "vel_max": int(max(vels_out)) if vels_out else 0,
        "vel_std": round(float(np.std(vels_out)), 3) if len(vels_out) >= 2 else 0.0,
        "step3_summary": s3_sum,
        "wall_s": round(wall_s, 3),
        "peak_vram_gb": round(peak_vram_mb / 1024.0, 4),
    }
    rep["nonfinite_count"] = int(s3_res.get("nonfinite_count", 0)) + int(count_nonfinite(rep))
    return rep


def extract_window_timbre_embeddings_r71(
    wav_stereo: np.ndarray,
    window_bounds: Sequence[Tuple[float, float]],
    *,
    sr: int = SR_DEFAULT,
    b4_model_variant: str = "b4_da_v3",
    b4_decode_mode: str = "v6_guarded_soft",
    step3_model_variant: str = "h1_v8_step3_factorized",
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    precomputed_notes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Read-only `44.1 kHz` stereo per-window `e_timbre_dry_64` readout (`h1_v8_step3_factorized` or `h1_v8_step3_6b`).

    Runs strictly inside the isolated custody worker under unmodified `offline_guard_v126(allow_subprocess=False)`
    and verifies frozen `R71-Branch-G` pins before returning L2-normalized `(N_wins, 64)` embeddings.
    """
    variant = _normalize_b4_model_variant(b4_model_variant)
    d_mode = _normalize_b4_decode_mode(b4_decode_mode)
    s3_var = str(step3_model_variant or "h1_v8_step3_factorized").strip().lower()
    if s3_var not in VALID_STEP3_MODEL_VARIANTS:
        raise ValueError(f"Unsupported step3_model_variant={step3_model_variant!r}; expected {VALID_STEP3_MODEL_VARIANTS}")
    x = _ensure_stereo_f32(wav_stereo)
    n_wins = len(window_bounds)
    if n_wins == 0 or len(x) < 256:
        return {
            "status": "empty",
            "step3_model_variant": s3_var,
            "embs": np.zeros((0, 64), dtype=np.float32),
            "valid_mask": np.zeros(0, dtype=bool),
            "n_b4_events": 0,
            "n_b4_backed": 0,
            "n_peak_fallback": 0,
            "wall_s": 0.0,
            "peak_vram_mb": 0.0,
            "nonfinite_count": 0,
        }
    tmp_p = _save_temp_wav_npy(x)
    try:
        cli = _get_worker_client(verify_sha=True)
        resp = cli.call({
            "cmd": "extract_step3_window_timbre",
            "wav_npy": tmp_p,
            "window_bounds": [[float(a), float(b)] for a, b in window_bounds],
            "sr": int(sr),
            "b4_model_variant": variant,
            "b4_decode_mode": d_mode,
            "step3_model_variant": s3_var,
            "macro_window_s": float(macro_window_s),
            "overlap_s": float(overlap_s),
            "precomputed_notes": list(precomputed_notes) if precomputed_notes is not None else None,
        })
    finally:
        try:
            os.remove(tmp_p)
        except OSError:
            pass
    raw_arr = np.frombuffer(base64.b64decode(resp["embs_64_b64"]), dtype=np.float32).reshape(n_wins, 64).copy()
    valid_m = np.asarray(resp.get("valid_mask") or [False] * n_wins, dtype=bool)
    nf_tot = int(resp.get("nonfinite_count", 0)) + int(np.sum(~np.isfinite(raw_arr)))
    return {
        "status": str(resp.get("status", "ok")),
        "b4_model_variant": str(resp.get("b4_model_variant", variant)),
        "step3_model_variant": str(resp.get("step3_model_variant", s3_var)),
        "step3_ckpt_sha256": resp.get("step3_ckpt_sha256"),
        "embs": raw_arr,
        "valid_mask": valid_m,
        "n_b4_events": int(resp.get("n_b4_events", 0)),
        "n_b4_backed": int(resp.get("n_b4_backed", 0)),
        "n_peak_fallback": int(resp.get("n_peak_fallback", 0)),
        "wall_s": round(float(resp.get("wall_s", 0.0)), 4),
        "peak_vram_mb": round(float(resp.get("peak_vram_mb", 0.0)), 2),
        "nonfinite_count": int(nf_tot),
    }
