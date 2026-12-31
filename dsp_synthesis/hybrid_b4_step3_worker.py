#!/usr/bin/env python3
"""Process-Isolated Custody-Sandboxed Neural Inference Worker (`Part B-1`, Director Entry 134).

Architectural Purpose:
- Byte-frozen `R71-Branch-G` study modules (`h1_v8_model.py`, `b4_step3_bridge.py`) install
  `offline_guard_v126(allow_subprocess=False)` at module import time (which blocks `subprocess.Popen`,
  `.sfz`, `soundfonts`, `AB-Lab`, `immutable_export`, and retired blinds `G01..G07` via `sys.audit`).
- Running the frozen `B4` + `H1_V8_STEP3_FACTORIZED` neural inference inside this dedicated persistent
  child worker process keeps **100% unmodified `offline_guard_v126(allow_subprocess=False)`** actively
  enforced around every neural model call while ensuring the parent DAW production host (`render_handoff.py`)
  can cleanly load studio `.sfz` drum kits, spawn `ProcessPoolExecutor` visual workers, and execute
  `auto_master.py` / `ffmpeg` without `sys.audit` cross-process collision.
- Also guarantees deterministic 100% CUDA VRAM release on `shutdown` right before mastering.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# CRITICAL CUSTODY INVARIANT: never write `__pycache__` into `R71-Branch-G/branch/studies/`!
sys.dont_write_bytecode = True

import numpy as np

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
R71_STUDIES_DIR = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
_S34A_DIR = R71_STUDIES_DIR / "G07_stage3_4a_b4_step3_compat"
_S31_DIR = R71_STUDIES_DIR / "G07_stage3_1_infra"
_S4A_DIR = R71_STUDIES_DIR / "G07_stage4a_pathc_b4da_production_realism"

B4_FROZEN_CKPT_SHA_PREFIX = "eb40b75efcb56b5a"
B4_DA_V3_CKPT_PATH = _S4A_DIR / "b4_da_pathc_v3_best.pt"
B4_DA_V3_CKPT_SHA_PREFIX = "1c523eb2ad6534ee"
B4_SEPFREE_6B_CKPT_PATH = ASS_ROOT / "models" / "b4_sepfree_6b_best.pt"
B4_TIER2_EWALD_CKPT_PATH = ASS_ROOT / "models" / "b4_tier2_ewald_best.pt"
B4_TIER2_ZEEMAN_CKPT_PATH = ASS_ROOT / "models" / "b4_tier2_zeeman_best.pt"
VALID_B4_MODEL_VARIANTS = ("b4_frozen", "b4_da_v3", "b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman")
VALID_B4_DECODE_MODES = ("v6_default", "v6_guarded_soft", "v6_survival_bond")

STEP3_V10_FROZEN_CKPT_PATH = R71_STUDIES_DIR / "G07_H1_v8_step3_heads" / "h1_v8_step3_full_best.pt"
STEP3_V10_FROZEN_CKPT_SHA_PREFIX = "8e5db1fbb7eed4d0"
STEP3_6B_CKPT_PATH = ASS_ROOT / "models" / "h1_v8_step3_6b_best.pt"
VALID_STEP3_MODEL_VARIANTS = ("h1_v8_step3_factorized", "h1_v8_step3_6b")

# Certified Stage 4B-1b Guarded `p_fr`-Coupled Soft-Attack & Swell Parameters (`G3_soft032_swell034`):
# Verified `0` phantom FPs across disjoint Stage4A-Val `Ctrl_ReverbRest_06`, `Ctrl_SidechainRetrig_06`,
# and `Ctrl_NoisePerc_04`, `+0.0020` on `Clean_TimGM6mb_R24`, and `+6.71 pp` CQT recall / `-0.47 pp` wrong-F0
# on `ordinary_toro / 08_other_synth_pad`.
GUARDED_SOFT_DECODE_CFG: Dict[str, Any] = {
    "soft_on_thr": 0.32,
    "soft_fr_peak": 0.40,
    "soft_fr_hold": 0.26,
    "soft_min_frames": 10,
    "soft_rise_margin": 0.14,
    "soft_pre_max": 0.22,
    "soft_snr_min_db": 5.5,
    "sw_fr_start": 0.34,
    "sw_fr_hold": 0.26,
    "sw_fr_peak": 0.44,
    "sw_min_frames": 18,
    "sw_rise_margin": 0.18,
    "sw_pre_max": 0.16,
    "sw_snr_min_db": 6.0,
    "fr_hold_soft": 0.24,
}

JSON_PREFIX = "__HB4_JSON__:"
SR_DEFAULT = 44100
INSERT_FX_LABELS = ("clean_dry", "overdrive_sat", "chorus_mod", "delay_echo", "reverb_ins")
BUS_FX_LABELS = ("bus_dry", "bus_reverb", "bus_comp", "bus_reverb_comp")

for _d in (_S34A_DIR, _S31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# Import unmodified frozen `b4_step3_bridge` (which installs unmodified `offline_guard_v126(allow_subprocess=False)`!)
import b4_step3_bridge as b4_mod  # noqa: E402
import offline_guard_v126 as og126  # noqa: E402
import torch  # noqa: E402


def _b64_f32(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return base64.b64encode(a.tobytes()).decode("ascii")


def _emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(JSON_PREFIX + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class _B4CheckpointSwapper:
    """Zero-extra-VRAM CPU state-dict swapper between byte-frozen `B4` (`eb40b75e...`)
    and certified Stage 4A `B4-DA v3` (`1c523eb2...`) inside the isolated custody worker.

    NEVER touches byte-frozen `R71-Branch-G` scripts; loads strictly verified checkpoints under
    active unmodified `offline_guard_v126(allow_subprocess=False)`.
    """

    def __init__(self, bridge: Any) -> None:
        self.bridge = bridge
        self.active_variant: str = "b4_frozen"
        b4_frozen_p = R71_STUDIES_DIR / "G06_H1_v74_pareto_reconcile" / "h1_v74_d256_best.pt"
        b4_frozen_sha = _sha256_file(b4_frozen_p)
        if not b4_frozen_sha.startswith(B4_FROZEN_CKPT_SHA_PREFIX):
            raise RuntimeError(f"B4 frozen checkpoint SHA mismatch: {b4_frozen_sha[:16]}")
        self._shas: Dict[str, str] = {"b4_frozen": b4_frozen_sha}
        self._cpu_states: Dict[str, Dict[str, torch.Tensor]] = {
            "b4_frozen": {k: v.detach().cpu().clone() for k, v in bridge.b4_model.state_dict().items()}
        }
        self._base_b4_model = bridge.b4_model
        self._tier2_models: Dict[str, Any] = {}
        self._loaded_mtimes: Dict[str, float] = {}
        self._loaded_sepfree_mtime: Optional[float] = None

    def select(self, variant: str = "b4_frozen") -> Tuple[str, str]:
        v = str(variant or "b4_frozen").strip().lower()
        if v not in VALID_B4_MODEL_VARIANTS:
            raise ValueError(f"Unsupported b4_model_variant={variant!r}; expected one of {VALID_B4_MODEL_VARIANTS}")
        if v in ("b4_tier2_ewald", "b4_tier2_zeeman"):
            ckpt_p = B4_TIER2_EWALD_CKPT_PATH if v == "b4_tier2_ewald" else B4_TIER2_ZEEMAN_CKPT_PATH
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Missing Tier 2 B4 checkpoint: {ckpt_p}")
            cur_mt = float(ckpt_p.stat().st_mtime)
            if v != self.active_variant or self._loaded_mtimes.get(v) != cur_mt:
                if str(ASS_ROOT) not in sys.path:
                    sys.path.insert(0, str(ASS_ROOT))
                from b4_tier2_model import load_b4_tier2_from_checkpoint
                dev = next(self._base_b4_model.parameters()).device
                # Park base/other model weights on CPU so switching adds ZERO extra GPU VRAM!
                if self.bridge.b4_model is not None:
                    self.bridge.b4_model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                sha = _sha256_file(ckpt_p)
                t2_m = load_b4_tier2_from_checkpoint(ckpt_p, dev)
                self._tier2_models[v] = t2_m
                self._shas[v] = sha
                self._loaded_mtimes[v] = cur_mt
                self.bridge.b4_model = t2_m
                self.active_variant = v
            return self.active_variant, self._shas[self.active_variant]
        # Ensure base `StereoHarmNetV7Universal` is active on target device when switching back from Tier 2
        if self.bridge.b4_model is not self._base_b4_model:
            dev = next(self.bridge.b4_model.parameters()).device
            self.bridge.b4_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._base_b4_model.to(dev)
            self.bridge.b4_model = self._base_b4_model
            self.active_variant = ""
        if v == "b4_sepfree_6b":
            if not B4_SEPFREE_6B_CKPT_PATH.is_file():
                raise FileNotFoundError(f"Missing Stage 6B Arm 3 checkpoint: {B4_SEPFREE_6B_CKPT_PATH}")
            cur_mt = float(B4_SEPFREE_6B_CKPT_PATH.stat().st_mtime)
            if v not in self._cpu_states or self._loaded_sepfree_mtime != cur_mt:
                sha = _sha256_file(B4_SEPFREE_6B_CKPT_PATH)
                ckpt = torch.load(str(B4_SEPFREE_6B_CKPT_PATH), map_location="cpu", weights_only=False)
                sd = ckpt.get("model_state") if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                self._cpu_states[v] = {k: t.detach().cpu().clone() for k, t in sd.items()}
                self._shas[v] = sha
                self._loaded_sepfree_mtime = cur_mt
                del ckpt, sd
                self.active_variant = ""
        elif v not in self._cpu_states:
            if v == "b4_da_v3":
                if not B4_DA_V3_CKPT_PATH.is_file():
                    raise FileNotFoundError(f"Missing certified Stage 4A checkpoint: {B4_DA_V3_CKPT_PATH}")
                sha = _sha256_file(B4_DA_V3_CKPT_PATH)
                if not sha.startswith(B4_DA_V3_CKPT_SHA_PREFIX):
                    raise RuntimeError(
                        f"B4-DA v3 checkpoint SHA mismatch: got {sha[:16]} expected {B4_DA_V3_CKPT_SHA_PREFIX}"
                    )
                ckpt = torch.load(str(B4_DA_V3_CKPT_PATH), map_location="cpu", weights_only=False)
                sd = ckpt.get("model_state") if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                self._cpu_states[v] = {k: t.detach().cpu().clone() for k, t in sd.items()}
                self._shas[v] = sha
                del ckpt, sd
        if v != self.active_variant:
            self.bridge.b4_model.load_state_dict(self._cpu_states[v], strict=True)
            self.bridge.b4_model.eval()
            self.active_variant = v
        return self.active_variant, self._shas[self.active_variant]


class _Step3TimbreSwapper:
    """Zero-extra-VRAM CPU state-dict swapper between byte-frozen `H1_V8_STEP3_FACTORIZED` (`8e5db1fb...`)
    and authorized Stage 6B `H1_V8_STEP3_6B` (`models/h1_v8_step3_6b_best.pt`) inside the isolated custody worker.

    Swaps ONLY non-core `v10_model` timbre head weights (`bridge.fac.core` `88ed40ae...` and `bridge.fac.adj_model`
    `f3aa7ac1...` remain 100% frozen & untouched; ZERO byte mutation to any frozen `R71-Branch-G` pin!).
    """

    def __init__(self, bridge: Any) -> None:
        self.bridge = bridge
        self.active_variant: str = "h1_v8_step3_factorized"
        v10_sha = _sha256_file(STEP3_V10_FROZEN_CKPT_PATH)
        if not v10_sha.startswith(STEP3_V10_FROZEN_CKPT_SHA_PREFIX):
            raise RuntimeError(f"Step3 frozen v1.0 checkpoint SHA mismatch: {v10_sha[:16]}")
        self._shas: Dict[str, str] = {"h1_v8_step3_factorized": v10_sha}
        self._cpu_states: Dict[str, Dict[str, torch.Tensor]] = {
            "h1_v8_step3_factorized": {
                k: v.detach().cpu().clone()
                for k, v in bridge.fac.v10_model.state_dict().items()
                if not k.startswith("core.")
            }
        }
        self._loaded_ckpt_mtime: Optional[float] = None

    def select(self, variant: str = "h1_v8_step3_factorized") -> Tuple[str, str]:
        v = str(variant or "h1_v8_step3_factorized").strip().lower()
        if v not in VALID_STEP3_MODEL_VARIANTS:
            raise ValueError(f"Unsupported step3_model_variant={variant!r}; expected one of {VALID_STEP3_MODEL_VARIANTS}")
        if v == "h1_v8_step3_6b":
            if not STEP3_6B_CKPT_PATH.is_file():
                raise FileNotFoundError(f"Missing Stage 6B Step3 checkpoint: {STEP3_6B_CKPT_PATH}")
            cur_mt = float(STEP3_6B_CKPT_PATH.stat().st_mtime)
            if v not in self._cpu_states or self._loaded_ckpt_mtime != cur_mt:
                sha = _sha256_file(STEP3_6B_CKPT_PATH)
                ckpt = torch.load(str(STEP3_6B_CKPT_PATH), map_location="cpu", weights_only=False)
                sd_raw = ckpt.get("step3_state") if isinstance(ckpt, dict) and "step3_state" in ckpt else ckpt
                self._cpu_states[v] = {
                    k: t.detach().cpu().clone()
                    for k, t in sd_raw.items()
                    if not k.startswith("core.")
                }
                self._shas[v] = sha
                self._loaded_ckpt_mtime = cur_mt
                del ckpt, sd_raw
                # Force reload onto GPU when checkpoint updated on disk
                self.active_variant = ""
        if v != self.active_variant:
            miss, unexp = self.bridge.fac.v10_model.load_state_dict(self._cpu_states[v], strict=False)
            s3_miss = [k for k in miss if not k.startswith("core.")]
            if s3_miss or unexp:
                raise RuntimeError(f"Step3 {v} state load mismatch: miss={s3_miss}, unexp={unexp}")
            self.bridge.fac.v10_model.eval()
            self.active_variant = v
        return self.active_variant, self._shas[self.active_variant]


def _extract_single_s3_segment_dict(
    s3_out: Dict[str, Any],
    *,
    t0_s: float,
    t1_s: float,
    n_notes: int,
) -> Dict[str, Any]:
    e_timbre = s3_out["e_timbre_dry"][0].detach().cpu().numpy().astype(np.float32)
    e_ins = s3_out["e_fx_insert"][0].detach().cpu().numpy().astype(np.float32)
    e_bus = s3_out["e_fx_bus"][0].detach().cpu().numpy().astype(np.float32)

    ins_logits = s3_out["insert_fam_logits"][0].detach().cpu().to(torch.float32)
    ins_probs_t = torch.softmax(ins_logits, dim=-1).numpy()
    ins_probs = {INSERT_FX_LABELS[i]: round(float(ins_probs_t[i]), 5) for i in range(len(INSERT_FX_LABELS))}

    bus_logits = s3_out["bus_fam_logits"][0].detach().cpu().to(torch.float32)
    bus_probs_t = torch.softmax(bus_logits, dim=-1).numpy()
    bus_probs = {BUS_FX_LABELS[i]: round(float(bus_probs_t[i]), 5) for i in range(len(BUS_FX_LABELS))}

    drive_raw_norm = float(np.clip(float(s3_out["insert_drive_norm"][0].detach().cpu().item()), 0.0, 1.0))
    bus_rt60_norm = float(np.clip(float(s3_out["bus_rt60_norm"][0].detach().cpu().item()), 0.0, 1.0))
    bus_wet_prob = float(torch.sigmoid(s3_out["bus_wet_logit"][0]).detach().cpu().item())
    bus_comp_prob = float(torch.sigmoid(s3_out["bus_comp_logit"][0]).detach().cpu().item())

    p_flat_v10 = float(torch.sigmoid(s3_out["vel_flat_prior_logits"][0]).detach().cpu().item())
    p_clip_dyn = float(torch.sigmoid(s3_out["vel_clip_dyn_logits"][0]).detach().cpu().item())

    vel_rel = (
        s3_out["vel_rel_preds"][0].detach().cpu().numpy().astype(np.float32).tolist()
        if (s3_out.get("vel_rel_preds") and len(s3_out["vel_rel_preds"]) > 0)
        else []
    )
    vel_abs = (
        s3_out["vel_abs_preds"][0].detach().cpu().numpy().astype(np.float32).tolist()
        if (s3_out.get("vel_abs_preds") and len(s3_out["vel_abs_preds"]) > 0)
        else []
    )
    return {
        "t0_s": round(float(t0_s), 2),
        "t1_s": round(float(t1_s), 2),
        "n_notes": int(n_notes),
        "e_timbre_dry_64": e_timbre,
        "e_fx_insert_16": e_ins,
        "e_fx_bus_16": e_bus,
        "insert_fam_logits": [round(float(v), 5) for v in ins_logits.numpy().tolist()],
        "insert_fam_probs": ins_probs,
        "insert_drive_norm": round(drive_raw_norm, 5),
        "insert_drive_db_raw": round(24.0 * drive_raw_norm, 3),
        "bus_fam_probs": bus_probs,
        "bus_rt60_s": round(2.5 * bus_rt60_norm, 4),
        "bus_wet_prob": round(bus_wet_prob, 5),
        "bus_comp_prob": round(bus_comp_prob, 5),
        "p_flat_prior_v10": round(p_flat_v10, 5),
        "p_clip_dyn_adj": round(p_clip_dyn, 5),
        "vel_rel_preds": [round(float(v), 4) for v in vel_rel],
        "vel_abs_preds": [round(float(v), 4) for v in vel_abs],
    }


def stitch_overlapped_b4_events(
    window_event_lists: Sequence[Sequence[Dict[str, Any]]],
    window_bounds: Sequence[Tuple[float, float]],
    *,
    overlap_s: float = 3.0,
    onset_dedup_tol_s: float = 0.08,
    seam_join_tol_s: float = 0.08,
) -> List[Dict[str, Any]]:
    """Deterministically stitch `B4` note events across overlapped `48.0 s` macro-windows (`[P-PB1-N2]`).

    Preserves sustained chords straddling macro-window boundaries without truncation or double-triggering,
    and deduplicates short notes detected inside the `overlap_s` (`2–4 s`) seam zone.
    """
    if not window_event_lists:
        return []
    merged: List[Dict[str, Any]] = [dict(ev) for ev in window_event_lists[0]]
    for w_idx in range(1, len(window_event_lists)):
        cur_lo, _cur_hi = window_bounds[w_idx]
        prev_lo, prev_hi = window_bounds[w_idx - 1]
        seam_lo = float(cur_lo)
        seam_hi = float(max(seam_lo, prev_hi))
        has_overlap = (seam_hi - seam_lo) > 1e-3

        # Index existing events in `merged` near the seam by pitch for O(1) lookup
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
                cands = by_pitch.get(pm) or []
                for idx in reversed(cands):
                    a = merged[idx]
                    on_a = float(a["onset_s"])
                    off_a = float(a["offset_s"])
                    # Case 1: Duplicate detection of the same note inside the overlap zone
                    if abs(on_a - on_b) <= onset_dedup_tol_s:
                        matched_idx = idx
                        break
                    # Case 2: Sustained chord/note split across the macro-window cut
                    # (`a` reaches into/past `seam_lo` and `b` starts near/before `a`'s end inside the seam)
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


def _decode_v6_guarded_soft_k1(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Stage 4B-1b guarded `p_fr`-coupled soft-attack & swell emergence decoder (`K=1`, `D-S4B1-P2`).

    Preserves the exact unmodified `DECODE_PARAMS_V6` core peaks (`on_thr=0.55`, `slow_fr_start=0.52`,
    `slow_fr_peak=0.70`) and adds strictly pre-silence-gated, rising-body-verified soft-attack (`0.32 <= p_on < 0.55`)
    and slow-swell (`p_fr >= 0.34`, `>= 180 ms`, `pre_p90 <= 0.30`, `body_snr >= 6.0 dB`) recovery so reverb rests
    and sidechain pump rebounds trigger `0` phantom FPs.
    """
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset  # type: ignore
    from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db  # type: ignore

    cfg = dict(GUARDED_SOFT_DECODE_CFG)
    if cfg_override:
        cfg.update(cfg_override)
    on_thr = float(DECODE_PARAMS_V6["on_thr"])
    fr_thr = float(DECODE_PARAMS_V6["fr_thr"])
    off_thr = float(DECODE_PARAMS_V6["off_thr"])
    min_dur_s = float(DECODE_PARAMS_V6["min_dur_s"])
    snr_gate_db = float(DECODE_PARAMS_V6["snr_gate_db"])
    slow_fr_start = float(DECODE_PARAMS_V6["slow_fr_start"])
    slow_fr_peak = float(DECODE_PARAMS_V6["slow_fr_peak"])
    slow_min_frames = int(DECODE_PARAMS_V6["slow_min_frames"])
    slow_rise_margin = float(DECODE_PARAMS_V6["slow_rise_margin"])

    soft_on_thr = float(cfg["soft_on_thr"])
    soft_fr_peak = float(cfg["soft_fr_peak"])
    soft_fr_hold = float(cfg["soft_fr_hold"])
    soft_min_frames = int(cfg["soft_min_frames"])
    soft_rise_margin = float(cfg["soft_rise_margin"])
    soft_pre_max = float(cfg["soft_pre_max"])
    soft_snr_min_db = float(cfg["soft_snr_min_db"])
    sw_fr_start = float(cfg["sw_fr_start"])
    sw_fr_hold = float(cfg["sw_fr_hold"])
    sw_fr_peak = float(cfg["sw_fr_peak"])
    sw_min_frames = int(cfg["sw_min_frames"])
    sw_rise_margin = float(cfg["sw_rise_margin"])
    sw_pre_max = float(cfg["sw_pre_max"])
    sw_snr_min_db = float(cfg["sw_snr_min_db"])
    fr_hold_soft = float(cfg["fr_hold_soft"])

    T = int(p_on.shape[0])
    n_keys = int(p_on.shape[1])
    raw_events: List[Dict[str, Any]] = []
    dummy_embs: List[np.ndarray] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        # 1. Exact unmodified V6 percussive onset peaks
        peaks: List[int] = []
        peak_kind: Dict[int, str] = {}
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        # 2. Exact unmodified V6 slow-body emergence
        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.44:
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    if not any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks):
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1

        # 3A. Guarded p_fr-coupled soft-attack onset recovery (`soft_on_thr <= p_on < on_thr`)
        for t in range(T):
            v = float(on_k[t])
            if v < soft_on_thr or v >= on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if not (v >= v_l and v > v_r):
                continue
            if any(abs(t - pk) <= 14 for pk in peaks):
                continue
            pre_w = fr_k[max(0, t - 14) : max(0, t - 1)]
            pre_m = float(np.mean(pre_w)) if len(pre_w) else 0.0
            if pre_m >= soft_pre_max:
                continue
            body_sl = fr_k[t : min(T, t + 26)]
            if len(body_sl) < soft_min_frames or float(np.max(body_sl)) < soft_fr_peak:
                continue
            n_hold = int(np.sum(body_sl >= soft_fr_hold))
            body_m = float(np.mean(fr_k[t : min(T, t + 16)]))
            if n_hold >= soft_min_frames and (body_m - pre_m) >= soft_rise_margin:
                peaks.append(t)
                peak_kind[t] = "soft_on"

        # 3B. Guarded p_fr-only slow-swell emergence (strict 280 ms pre-silence + 180 ms body + SNR guard)
        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= sw_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < sw_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= sw_fr_hold:
                    t_end += 1
                if (t_end - t_scan) >= sw_min_frames and float(np.max(fr_k[t_scan:t_end])) >= sw_fr_peak:
                    if not any(t_scan - 26 <= pk <= min(t_end, t_scan + 20) for pk in peaks):
                        pre_short = fr_k[max(0, t_scan - 12) : t_scan]
                        pre_long = fr_k[max(0, t_scan - 28) : t_scan]
                        pre_m = float(np.mean(pre_short)) if len(pre_short) else 0.0
                        pre_p90 = float(np.percentile(pre_long, 90)) if len(pre_long) else 0.0
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 18)]))
                        if pre_m <= sw_pre_max and pre_p90 <= (sw_pre_max + 0.14) and (body_m - pre_m) >= sw_rise_margin:
                            w0 = max(0, t_scan - 20)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.22:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                            peak_kind[pk_pick] = "soft_swell"
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1

        peaks.sort()
        for pi, t_on in enumerate(peaks):
            pk_k = peak_kind.get(t_on, "v6")
            is_soft = (pk_k != "v6")
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T
            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            eff_fr_thr = fr_hold_soft if is_soft else fr_thr
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < eff_fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            snr_req = max(snr_gate_db, soft_snr_min_db if pk_k == "soft_on" else (sw_snr_min_db if pk_k == "soft_swell" else snr_gate_db))
            if snr_req > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_req:
                    continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            dummy_embs.append(z_emb)

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, dummy_embs, min_dur_s=min_dur_s)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _decode_v6_survival_bond_k1(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    cfg_override: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """G08 Living Survival-Threshold Sustained-Bond Decoder (`K=1`, strictly additive atop `v6_guarded_soft`).

    Fixes the slow-swell ramp-window bug in `v6_guarded_soft` (where ramps >150 ms fail `pre_m <= 0.16`
    and `rise >= 0.18` measured inside the ramp itself) via three coupled physical laws:
      1. Uncovered-island uniqueness (sidechain-pump proof: never fires overlapping an existing note on `ki`).
      2. True valley-to-plateau rise (`<= 800 ms` lookback) + non-decaying acoustic `s0_med` slope (`>= -4.5 dB`)
         and tonal `SNR >= 6.5 dB` (reverb-tail and noise-percussion proof: 0/6 RestFP, 0/6 RetrigFP, 0/4 NoiseFP).
      3. Harmonic-echo cross-key exclusion (`-12, -19, -24, +12`): suppresses soft octave/12th echoes of an
         already-active stronger parent note while allowing independent sustained chord tones and high-confidence
         (`pk_fr >= 0.78`) doubled octaves.
    """
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset  # type: ignore
    from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db  # type: ignore

    base_ev = _decode_v6_guarded_soft_k1(p_on, p_off, p_fr, s0_med, s0_long, dur_clip, cfg_override=cfg_override)
    T, n_keys = int(p_fr.shape[0]), int(p_fr.shape[1])

    bond_hold = 0.30
    bond_peak = 0.46
    bond_p75 = 0.38
    bond_min_frames = 24
    bond_valley_rise = 0.22
    bond_valley_lookback = 80
    bond_snr_min_db = 6.5
    bond_max_decay_db = -4.5
    bond_active_margin_db = 2.0

    cov_by_ki: Dict[int, List[Tuple[int, int]]] = {}
    for ev in base_ev:
        ki = int(ev["pitch_midi"]) - MIDI_LO
        t0 = max(0, int(round(float(ev["onset_s"]) / HOP_S)))
        t1 = min(T, int(round(float(ev["offset_s"]) / HOP_S)))
        cov_by_ki.setdefault(ki, []).append((t0, t1))

    added_ev: List[Dict[str, Any]] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        fr_k = p_fr[:, ki]
        on_k = p_on[:, ki]
        s0_k = s0_med[:, ki]
        covs = cov_by_ki.get(ki, [])

        t = 0
        while t < T:
            if float(fr_k[t]) < bond_hold:
                t += 1
                continue
            t_lo = t
            while t < T and float(fr_k[t]) >= bond_hold:
                t += 1
            t_hi = t
            span = t_hi - t_lo
            if span < bond_min_frames:
                continue

            overlaps_existing = False
            just_after_ended = False
            prev_end_t = -999
            for c0, c1 in covs:
                if min(t_hi, c1) > max(t_lo, c0) - 8:
                    overlaps_existing = True
                    break
                if c1 <= t_lo and (t_lo - c1) <= 45:
                    just_after_ended = True
                    prev_end_t = max(prev_end_t, c1)
            if overlaps_existing:
                continue

            sl_fr = fr_k[t_lo:t_hi]
            pk_fr = float(np.max(sl_fr))
            p75_fr = float(np.percentile(sl_fr, 75))
            if pk_fr < bond_peak or p75_fr < bond_p75:
                continue

            lb_start = max(0, t_lo - bond_valley_lookback)
            if just_after_ended:
                lb_start = max(lb_start, prev_end_t)
            if t_lo > lb_start:
                pre_sl = fr_k[lb_start:t_lo]
                valley_fr = float(np.min(pre_sl))
                valley_idx = lb_start + int(np.argmin(pre_sl))
                if (pk_fr - valley_fr) < bond_valley_rise:
                    continue
                if just_after_ended:
                    e_val = 10.0 * math.log10(max(float(s0_k[valley_idx]), 1e-12))
                    e_plat = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                    if (e_plat - e_val) < 1.5:
                        continue
            elif t_lo == 0:
                if pk_fr < max(bond_peak, 0.55):
                    continue
            else:
                continue

            snr_db = float(compute_body_measured_snr_db(s0_med, s0_long, ki, t_lo, t_hi))
            if snr_db < bond_snr_min_db:
                continue

            half = max(3, span // 2)
            e_early = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo : t_lo + half], 75)), 1e-12))
            e_late = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo + half : t_hi], 75)), 1e-12))
            if (e_late - e_early) < bond_max_decay_db:
                continue

            if t_lo > lb_start:
                e_pre_min = 10.0 * math.log10(max(float(np.percentile(s0_k[lb_start:t_lo], 25)), 1e-12))
                e_body_p75 = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                if (e_body_p75 - e_pre_min) < bond_active_margin_db:
                    continue

            is_harm_echo = False
            s0_self_p75 = float(np.percentile(s0_k[t_lo:t_hi], 75))
            pk_on_self = float(np.max(on_k[max(0, t_lo - 10) : min(T, t_lo + 12)]))
            if pk_fr < 0.78:
                for d_rel in (-12, -19, -24, +12):
                    p_ki = ki + d_rel
                    if not (0 <= p_ki < n_keys):
                        continue
                    p_covs = cov_by_ki.get(p_ki)
                    if not p_covs:
                        continue
                    for c0, c1 in p_covs:
                        ov = min(t_hi, c1) - max(t_lo, c0)
                        if ov >= max(12, int(0.45 * span)):
                            s0_par_p75 = float(np.percentile(s0_med[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                            fr_par_p75 = float(np.percentile(p_fr[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                            if d_rel < 0 and fr_par_p75 >= p75_fr - 0.05 and s0_par_p75 >= s0_self_p75 * 0.25 and pk_on_self < 0.42:
                                is_harm_echo = True
                                break
                            if d_rel > 0 and s0_par_p75 >= s0_self_p75 * 2.5 and pk_on_self < 0.42:
                                is_harm_echo = True
                                break
                    if is_harm_echo:
                        break
            if is_harm_echo:
                continue

            w0 = max(lb_start, t_lo - 18)
            w1 = min(t_hi, t_lo + 10)
            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
            if float(on_k[pk_sub]) >= 0.16:
                t_on = pk_sub
            else:
                bt = t_lo
                while bt > w0 and float(fr_k[bt - 1]) >= 0.22:
                    bt -= 1
                t_on = bt

            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            off_s = min(dur_clip, float(t_hi) * HOP_S)
            if (off_s - on_s) < float(DECODE_PARAMS_V6["min_dur_s"]):
                continue

            added_ev.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(pk_fr), 4),
                "track_id": 1,
            })
            covs.append((t_on, t_hi))

    if not added_ev:
        return base_ev
    all_ev = list(base_ev) + added_ev
    clean_ev, _ = _enforce_structural_invariants_r1(
        all_ev, [z_emb] * len(all_ev), min_dur_s=float(DECODE_PARAMS_V6["min_dur_s"])
    )
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _handle_transcribe_b4(
    bridge: Any,
    wav_npy: str,
    sr: int,
    macro_window_s: float,
    overlap_s: float = 3.0,
    *,
    b4_swapper: Optional[_B4CheckpointSwapper] = None,
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
) -> Dict[str, Any]:
    d_mode = str(b4_decode_mode or "v6_default").strip().lower()
    if d_mode not in VALID_B4_DECODE_MODES:
        raise ValueError(f"Unsupported b4_decode_mode={b4_decode_mode!r}; expected one of {VALID_B4_DECODE_MODES}")
    active_variant, active_sha = (
        b4_swapper.select(b4_model_variant)
        if b4_swapper is not None
        else ("b4_frozen", B4_FROZEN_CKPT_SHA_PREFIX)
    )
    x = np.load(wav_npy, allow_pickle=False).astype(np.float32)
    n = int(x.shape[0])
    dur_s = float(n) / float(sr)
    use_cuda = (bridge.device.type == "cuda")
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(bridge.device)
    t0 = time.perf_counter()

    def _run_seg_events(seg_arr: np.ndarray) -> List[Dict[str, Any]]:
        raw_s = _run_b4_raw_prob_pass(bridge, seg_arr, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        if raw_s is None:
            return []
        if d_mode == "v6_default":
            # Exact bit-for-bit K=1 note decoder matching decode_v6_probs + repool_and_cluster_direct_v74
            # (skips discarded O(N^3) multi-track cluster_embeddings_v31 whose track_id is overwritten to 1).
            evs = _decode_v6_notes_k1_exact(
                raw_s["p_on"], raw_s["p_off"], raw_s["p_fr"],
                raw_s["s0_med"], raw_s["s0_long"], float(raw_s["dur_s"]),
            )
        elif d_mode == "v6_survival_bond":
            evs = _decode_v6_survival_bond_k1(
                raw_s["p_on"], raw_s["p_off"], raw_s["p_fr"],
                raw_s["s0_med"], raw_s["s0_long"], float(raw_s["dur_s"]),
            )
        else:
            evs = _decode_v6_guarded_soft_k1(
                raw_s["p_on"], raw_s["p_off"], raw_s["p_fr"],
                raw_s["s0_med"], raw_s["s0_long"], float(raw_s["dur_s"]),
            )
        del raw_s
        return evs

    events_k1: List[Dict[str, Any]] = []
    n_macro_windows = 1
    eff_macro_s = float(macro_window_s)
    eff_overlap_s = float(max(0.0, min(float(overlap_s), 0.25 * float(macro_window_s))))
    if dur_s <= 60.0:
        for ev in _run_seg_events(x):
            events_k1.append({
                "pitch_midi": int(ev["pitch_midi"]),
                "onset_s": float(ev["onset_s"]),
                "offset_s": float(ev["offset_s"]),
                "track_id": 1,
            })
        events_k1.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"])))
    else:
        eff_macro_s = min(float(macro_window_s), 36.0)
        eff_overlap_s = float(max(0.0, min(float(overlap_s), 0.25 * eff_macro_s)))
        win_n = max(int(round(12.0 * sr)), int(round(eff_macro_s * sr)))
        ov_n = int(round(eff_overlap_s * sr))
        step_n = max(int(round(12.0 * sr)), win_n - ov_n)
        win_lists: List[List[Dict[str, Any]]] = []
        win_bounds: List[Tuple[float, float]] = []
        pos = 0
        while pos < n:
            end = min(n, pos + win_n)
            if (n - end) < int(round(4.0 * sr)) and end < n:
                end = n
            seg = x[pos:end]
            t_off = float(pos) / float(sr)
            t_end = float(end) / float(sr)
            seg_rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0].astype(np.float64) ** 2)) + float(np.mean(seg[:, 1].astype(np.float64) ** 2))))
            w_evs: List[Dict[str, Any]] = []
            if len(seg) >= 512 and seg_rms > 1e-7:
                for ev in _run_seg_events(seg):
                    w_evs.append({
                        "pitch_midi": int(ev["pitch_midi"]),
                        "onset_s": float(ev["onset_s"]) + t_off,
                        "offset_s": float(ev["offset_s"]) + t_off,
                        "track_id": 1,
                    })
                if use_cuda:
                    torch.cuda.empty_cache()
            win_lists.append(w_evs)
            win_bounds.append((t_off, t_end))
            if end >= n:
                break
            pos += step_n
        n_macro_windows = len(win_lists)
        events_k1 = stitch_overlapped_b4_events(win_lists, win_bounds, overlap_s=eff_overlap_s)

    wall_s = time.perf_counter() - t0
    peak_mb = (float(torch.cuda.max_memory_allocated(bridge.device)) / (1024.0 ** 2)) if use_cuda else 0.0
    if use_cuda:
        torch.cuda.empty_cache()
    return {
        "ok": True,
        "b4_model_variant": active_variant,
        "b4_ckpt_sha256": active_sha,
        "b4_decode_mode": d_mode,
        "events_k1": events_k1,
        "b4_wall_s": round(wall_s, 4),
        "peak_vram_mb": round(peak_mb, 2),
        "macro_window_s": float(eff_macro_s if dur_s > 60.0 else macro_window_s),
        "requested_macro_window_s": float(macro_window_s),
        "overlap_s": float(eff_overlap_s if dur_s > 60.0 else 0.0),
        "n_macro_windows": int(n_macro_windows),
    }


def _handle_extract_step3(
    bridge: Any,
    wav_npy: str,
    clean_notes: Sequence[Dict[str, Any]],
    sr: int,
    macro_window_s: float,
    *,
    step3_swapper: Optional[_Step3TimbreSwapper] = None,
    step3_model_variant: str = "h1_v8_step3_factorized",
) -> Dict[str, Any]:
    active_s3_variant = "h1_v8_step3_factorized"
    active_s3_sha = ""
    if step3_swapper is not None:
        active_s3_variant, active_s3_sha = step3_swapper.select(step3_model_variant)
    x = np.load(wav_npy, allow_pickle=False).astype(np.float32)
    n = int(x.shape[0])
    dur_s = float(n) / float(sr)
    use_cuda = (bridge.device.type == "cuda")
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(bridge.device)
    t0 = time.perf_counter()

    seg_raws: List[Dict[str, Any]] = []
    vel_rel_by_note_idx: List[float] = [0.0] * len(clean_notes)
    nf_total = 0

    if dur_s <= 60.0:
        res_h = bridge.analyze_waveform_hybrid(
            x,
            tracks_notes=[list(clean_notes)],
            sr=sr,
            chunk_s=12.0,
            long_chunk_s=6.0,
        )
        nf_total += int(res_h.get("nonfinite_count", 0))
        if res_h.get("status") == "ok" and res_h.get("step3") is not None:
            sd = _extract_single_s3_segment_dict(res_h["step3"], t0_s=0.0, t1_s=dur_s, n_notes=len(clean_notes))
            seg_raws.append(sd)
            for _ii, _vr in enumerate(sd["vel_rel_preds"]):
                if _ii < len(vel_rel_by_note_idx):
                    vel_rel_by_note_idx[_ii] = float(_vr)
        del res_h
        if use_cuda:
            torch.cuda.empty_cache()
    else:
        eff_s3_macro_s = min(float(macro_window_s), 36.0)
        win_n = max(int(round(12.0 * sr)), int(round(eff_s3_macro_s * sr)))
        pos = 0
        while pos < n:
            end = min(n, pos + win_n)
            if (n - end) < int(round(4.0 * sr)) and end < n:
                end = n
            t_a = float(pos) / float(sr)
            t_b = float(end) / float(sr)
            seg_notes = []
            seg_orig_idxs: List[int] = []
            for _ni, nt in enumerate(clean_notes):
                on_s = float(nt["onset_s"])
                off_s = float(nt["offset_s"])
                if on_s >= t_a and (on_s < t_b or (end >= n and on_s <= t_b + 1e-3)):
                    seg_notes.append({
                        "pitch_midi": int(nt["pitch_midi"]),
                        "onset_s": max(0.0, on_s - t_a),
                        "offset_s": min(t_b - t_a, max(on_s - t_a + 0.05, off_s - t_a)),
                        "track_id": 1,
                    })
                    seg_orig_idxs.append(_ni)
            if seg_notes:
                seg = x[pos:end]
                seg_rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0].astype(np.float64) ** 2)) + float(np.mean(seg[:, 1].astype(np.float64) ** 2))))
                if seg_rms > 1e-7:
                    res_s = bridge.analyze_waveform_hybrid(
                        seg,
                        tracks_notes=[seg_notes],
                        sr=sr,
                        chunk_s=12.0,
                        long_chunk_s=6.0,
                    )
                    nf_total += int(res_s.get("nonfinite_count", 0))
                    if res_s.get("status") == "ok" and res_s.get("step3") is not None:
                        sd = _extract_single_s3_segment_dict(res_s["step3"], t0_s=t_a, t1_s=t_b, n_notes=len(seg_notes))
                        seg_raws.append(sd)
                        for _si, _vr in enumerate(sd["vel_rel_preds"]):
                            if _si < len(seg_orig_idxs):
                                vel_rel_by_note_idx[seg_orig_idxs[_si]] = float(_vr)
                    del res_s
                    if use_cuda:
                        torch.cuda.empty_cache()
            pos = end

    wall_s = time.perf_counter() - t0
    peak_mb = (float(torch.cuda.max_memory_allocated(bridge.device)) / (1024.0 ** 2)) if use_cuda else 0.0
    if use_cuda:
        torch.cuda.empty_cache()

    if not seg_raws:
        return {
            "ok": True,
            "status": "no_active_segments",
            "n_segments": 0,
            "segment_readouts": [],
            "summary": None,
            "vel_rel_preds_full": [],
            "step3_wall_s": round(wall_s, 4),
            "peak_vram_mb": round(peak_mb, 2),
            "nonfinite_count": int(nf_total),
        }

    weights = np.array([max(1, int(s["n_notes"])) for s in seg_raws], dtype=np.float64)
    w_norm = weights / float(np.sum(weights))

    def _l2_weighted_arr(key: str) -> np.ndarray:
        if len(seg_raws) == 1:
            return np.asarray(seg_raws[0][key], dtype=np.float32)
        mat = np.stack([np.asarray(s[key], dtype=np.float64) for s in seg_raws], axis=0)
        v = np.sum(mat * w_norm[:, None], axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            v = v / nrm
        return v.astype(np.float32)

    e_timbre_arr = _l2_weighted_arr("e_timbre_dry_64")
    e_ins_arr = _l2_weighted_arr("e_fx_insert_16")
    e_bus_arr = _l2_weighted_arr("e_fx_bus_16")

    ins_probs_avg = {
        k: round(float(sum(w_norm[i] * float(seg_raws[i]["insert_fam_probs"][k]) for i in range(len(seg_raws)))), 5)
        for k in INSERT_FX_LABELS
    }
    bus_probs_avg = {
        k: round(float(sum(w_norm[i] * float(seg_raws[i]["bus_fam_probs"][k]) for i in range(len(seg_raws)))), 5)
        for k in BUS_FX_LABELS
    }
    bus_rt60_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["bus_rt60_s"]) for i in range(len(seg_raws)))), 4)
    bus_wet_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["bus_wet_prob"]) for i in range(len(seg_raws)))), 5)
    bus_comp_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["bus_comp_prob"]) for i in range(len(seg_raws)))), 5)
    drive_norm_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["insert_drive_norm"]) for i in range(len(seg_raws)))), 5)
    p_flat_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["p_flat_prior_v10"]) for i in range(len(seg_raws)))), 5)
    p_clip_avg = round(float(sum(w_norm[i] * float(seg_raws[i]["p_clip_dyn_adj"]) for i in range(len(seg_raws)))), 5)

    vel_rel_full: List[float] = []
    seg_compact: List[Dict[str, Any]] = []
    for s in seg_raws:
        vel_rel_full.extend(s["vel_rel_preds"])
        seg_compact.append({
            "t0_s": s["t0_s"],
            "t1_s": s["t1_s"],
            "n_notes": s["n_notes"],
            "insert_fam_top": max(s["insert_fam_probs"], key=s["insert_fam_probs"].get),
            "insert_fam_probs": s["insert_fam_probs"],
            "insert_drive_db_raw": s["insert_drive_db_raw"],
            "bus_fam_top": max(s["bus_fam_probs"], key=s["bus_fam_probs"].get),
            "bus_fam_probs": s["bus_fam_probs"],
            "bus_rt60_s": s["bus_rt60_s"],
            "bus_wet_prob": s["bus_wet_prob"],
            "bus_comp_prob": s["bus_comp_prob"],
            "p_flat_prior_v10": s["p_flat_prior_v10"],
            "p_clip_dyn_adj": s["p_clip_dyn_adj"],
        })

    summary = {
        "n_notes_total": int(sum(int(s["n_notes"]) for s in seg_raws)),
        "e_timbre_dry_64_b64": _b64_f32(e_timbre_arr),
        "e_fx_insert_16_b64": _b64_f32(e_ins_arr),
        "e_fx_bus_16_b64": _b64_f32(e_bus_arr),
        "insert_fam_top": max(ins_probs_avg, key=ins_probs_avg.get),
        "insert_fam_probs": ins_probs_avg,
        "insert_drive_norm": drive_norm_avg,
        "insert_drive_db_raw": round(24.0 * drive_norm_avg, 3),
        "bus_fam_top": max(bus_probs_avg, key=bus_probs_avg.get),
        "bus_fam_probs": bus_probs_avg,
        "bus_rt60_s": bus_rt60_avg,
        "bus_wet_prob": bus_wet_avg,
        "bus_comp_prob": bus_comp_avg,
        "p_flat_prior_v10": p_flat_avg,
        "p_clip_dyn_adj": p_clip_avg,
        "vel_rel_mean": round(float(np.mean(vel_rel_full)), 4) if vel_rel_full else None,
        "vel_rel_std": round(float(np.std(vel_rel_full)), 4) if vel_rel_full else None,
    }
    return {
        "ok": True,
        "status": "ok",
        "step3_model_variant": active_s3_variant,
        "step3_ckpt_sha256": active_s3_sha,
        "n_segments": int(len(seg_raws)),
        "segment_readouts": seg_compact,
        "summary": summary,
        "vel_rel_preds_full": vel_rel_full,
        "vel_rel_by_note_idx": [round(float(v), 4) for v in vel_rel_by_note_idx],
        "step3_wall_s": round(wall_s, 4),
        "peak_vram_mb": round(peak_mb, 2),
        "nonfinite_count": int(nf_total),
    }


def _run_b4_raw_prob_pass(
    bridge: Any,
    wav_stereo: np.ndarray,
    sr: int,
    chunk_s: float = 12.0,
    long_chunk_s: float = 6.0,
    long_overlap_s: float = 1.2,
) -> Optional[Dict[str, Any]]:
    """Run byte-frozen `B4` forward pass ONCE and return raw `p_on/p_off/p_fr/emb_t/s0_med/s0_long`."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return None
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return None
    w_norm = (w / rms).astype(np.float32)

    bridge.b4_model.eval()
    sr_use = int(sr)
    if sr_use == int(bridge.b4_model.sr):
        fe = bridge.b4_model.frontend
    else:
        cache = getattr(bridge.b4_model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(bridge.b4_model, "_sr_fe_cache", cache)
        fe_key = (sr_use, str(bridge.device))
        if fe_key not in cache:
            cache[fe_key] = b4_mod.StereoSCMFrontendV31(sr=sr_use, hop_s=b4_mod.HOP_S).to(bridge.device).eval()
        fe = cache[fe_key]

    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0).to(bridge.device)
        xs, xa, s0a = fe.extract(wt)
        T = int(xs.shape[2])
        short_f = int(round(float(chunk_s) / b4_mod.HOP_S))
        if T <= short_f:
            out = bridge.b4_model.forward_features(xs, xa)
            p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
            emb_t = out["track_emb"][0].cpu().numpy()
            del out
        else:
            cf = int(round(float(long_chunk_s) / b4_mod.HOP_S))
            of = int(round(float(long_overlap_s) / b4_mod.HOP_S))
            step_f = max(120, cf - 2 * of)
            p_on = np.zeros((T, b4_mod.N_KEYS_B4), dtype=np.float32)
            p_off = np.zeros((T, b4_mod.N_KEYS_B4), dtype=np.float32)
            p_fr = np.zeros((T, b4_mod.N_KEYS_B4), dtype=np.float32)
            emb_t = np.zeros((T, b4_mod.N_KEYS_B4, bridge.b4_model.n_emb_sym + bridge.b4_model.n_emb_anti), dtype=np.float32)
            wt_arr = np.zeros((T, 1), dtype=np.float32)
            s_i = 0
            while s_i < T:
                e_i = min(T, s_i + cf)
                oc = bridge.b4_model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                L_c = e_i - s_i
                wc = np.ones((L_c, 1), dtype=np.float32)
                if s_i > 0:
                    r = min(of, L_c // 2)
                    wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                if e_i < T:
                    r = min(of, L_c // 2)
                    wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].cpu().numpy()
                wt_arr[s_i:e_i] += wc
                del oc
                if e_i >= T:
                    break
                s_i += step_f
            p_on /= np.maximum(wt_arr, 1e-6)
            p_off /= np.maximum(wt_arr, 1e-6)
            p_fr /= np.maximum(wt_arr, 1e-6)
            emb_t /= np.maximum(wt_arr[:, :, None], 1e-6)
            emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
        s0_med = s0a[0, 1].cpu().numpy()
        s0_long = s0a[0, 2].cpu().numpy()
        del wt, xs, xa, s0a

    nf = int(
        np.sum(~np.isfinite(p_on))
        + np.sum(~np.isfinite(p_off))
        + np.sum(~np.isfinite(p_fr))
    )
    return {
        "p_on": p_on,
        "p_off": p_off,
        "p_fr": p_fr,
        "emb_t": emb_t,
        "s0_med": s0_med,
        "s0_long": s0_long,
        "dur_s": float(w.shape[0]) / float(sr_use),
        "nonfinite_count": nf,
    }


def _decode_v6_notes_k1_exact(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
    params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Exact isolated-stem (`K=1`) note decoder matching byte-frozen `decode_v6_probs` lines 335-485.

    Skips `O(N^3)` multi-track `cluster_embeddings_v31` (which is a no-op when all notes map to `track_id=1`,
    and would otherwise take hours when `thr=0.05` produces thousands of low-confidence candidates).
    """
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset  # type: ignore
    from h1_v6_model import DECODE_PARAMS_V6, HOP_S, MIDI_LO, compute_body_measured_snr_db  # type: ignore

    cfg = dict(DECODE_PARAMS_V6)
    if params:
        cfg.update(params)
    on_thr = float(cfg["on_thr"])
    fr_thr = float(cfg["fr_thr"])
    off_thr = float(cfg["off_thr"])
    min_dur_s = float(cfg["min_dur_s"])
    snr_gate_db = float(cfg["snr_gate_db"])
    slow_fr_start = float(cfg["slow_fr_start"])
    slow_fr_peak = float(cfg["slow_fr_peak"])
    slow_min_frames = int(cfg["slow_min_frames"])
    slow_rise_margin = float(cfg["slow_rise_margin"])

    T = int(p_on.shape[0])
    n_keys = int(p_on.shape[1])
    raw_events: List[Dict[str, Any]] = []
    dummy_embs: List[np.ndarray] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        t_scan = 0
        slow_hold_thr = 0.44 if params is None else min(0.44, max(0.05, fr_thr))
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= slow_hold_thr:
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    has_pk = any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks)
                    if not has_pk:
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= min(0.16, on_thr):
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= min(0.25, fr_thr):
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25) else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T

            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            if snr_gate_db > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            dummy_embs.append(z_emb)

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, dummy_embs, min_dur_s=min_dur_s)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _handle_probe_b4_raw_probs(
    bridge: Any,
    wav_npy: str,
    sr: int,
    thresholds: Sequence[float],
    probe_bins: Sequence[Dict[str, Any]],
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    include_nosnr_probe: bool = True,
    *,
    b4_swapper: Optional[_B4CheckpointSwapper] = None,
    b4_model_variant: str = "b4_frozen",
) -> Dict[str, Any]:
    """Read-only `Part B-3A` Block 2A raw `B4` probability threshold sweep & missed-window logit probe."""
    from h1_v6_model import compute_body_measured_snr_db  # type: ignore

    active_variant, active_sha = (
        b4_swapper.select(b4_model_variant)
        if b4_swapper is not None
        else ("b4_frozen", B4_FROZEN_CKPT_SHA_PREFIX)
    )
    x = np.load(wav_npy, allow_pickle=False).astype(np.float32)
    n = int(x.shape[0])
    dur_s = float(n) / float(sr)
    use_cuda = (bridge.device.type == "cuda")
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(bridge.device)
    t0 = time.perf_counter()

    # Build sweep configs: canonical default + requested threshold grid + optional no-SNR-gate control
    sweep_specs: List[Tuple[str, Optional[Dict[str, Any]]]] = [("default_0.55_0.38", None)]
    for thr in thresholds:
        tf = float(thr)
        sweep_specs.append((
            f"thr_{tf:.2f}",
            {
                "on_thr": tf,
                "fr_thr": min(tf, 0.38),
                "slow_fr_start": min(tf, 0.52),
                "slow_fr_peak": min(max(tf * 1.25, tf), 0.70),
            },
        ))
    if include_nosnr_probe:
        sweep_specs.append((
            "thr_0.10_nosnr",
            {
                "on_thr": 0.10,
                "fr_thr": 0.10,
                "slow_fr_start": 0.10,
                "slow_fr_peak": 0.125,
                "snr_gate_db": -999.0,
            },
        ))

    eff_macro_s = min(float(macro_window_s), 36.0) if dur_s > 60.0 else float(macro_window_s)
    eff_overlap_s = float(max(0.0, min(float(overlap_s), 0.25 * eff_macro_s))) if dur_s > 60.0 else 0.0
    win_n = n if dur_s <= 60.0 else max(int(round(12.0 * sr)), int(round(eff_macro_s * sr)))
    ov_n = int(round(eff_overlap_s * sr))
    step_n = max(int(round(12.0 * sr)), win_n - ov_n)

    win_bounds: List[Tuple[float, float]] = []
    win_events_by_key: Dict[str, List[List[Dict[str, Any]]]] = {k: [] for k, _ in sweep_specs}
    probe_results: List[Optional[Dict[str, Any]]] = [None] * len(probe_bins)
    all_on_max: List[float] = []
    all_fr_max: List[float] = []
    nf_total = 0

    pos = 0
    while pos < n:
        end = min(n, pos + win_n)
        if dur_s > 60.0 and (n - end) < int(round(4.0 * sr)) and end < n:
            end = n
        seg = x[pos:end]
        t_off = float(pos) / float(sr)
        t_end = float(end) / float(sr)
        win_bounds.append((t_off, t_end))

        raw = _run_b4_raw_prob_pass(bridge, seg, sr=sr, chunk_s=12.0, long_chunk_s=6.0)
        if raw is None:
            for k, _ in sweep_specs:
                win_events_by_key[k].append([])
        else:
            nf_total += int(raw["nonfinite_count"])
            p_on = raw["p_on"]
            p_off = raw["p_off"]
            p_fr = raw["p_fr"]
            emb_t = raw["emb_t"]
            s0_med = raw["s0_med"]
            s0_long = raw["s0_long"]
            seg_dur = float(raw["dur_s"])
            T_w = int(p_on.shape[0])
            all_on_max.append(float(np.max(p_on)) if p_on.size else 0.0)
            all_fr_max.append(float(np.max(p_fr)) if p_fr.size else 0.0)

            for k, params in sweep_specs:
                ev_m = _decode_v6_notes_k1_exact(
                    p_on, p_off, p_fr, s0_med, s0_long, seg_dur, params=params,
                )
                w_evs = [
                    {
                        "pitch_midi": int(ev["pitch_midi"]),
                        "onset_s": round(float(ev["onset_s"]) + t_off, 5),
                        "offset_s": round(float(ev["offset_s"]) + t_off, 5),
                        "track_id": 1,
                    }
                    for ev in (ev_m or [])
                ]
                win_events_by_key[k].append(w_evs)

            # Collect exact raw probability statistics for caller-requested `(t0_s, t1_s, pitch_midi)` probes
            for qi, qb in enumerate(probe_bins):
                qt0 = float(qb["t0_s"])
                qt1 = float(qb["t1_s"])
                pm = int(qb["pitch_midi"])
                ki = pm - 21
                if ki < 0 or ki >= int(p_on.shape[1]):
                    continue
                ov0 = max(qt0, t_off)
                ov1 = min(qt1, t_end)
                if ov1 <= ov0 + 0.02:
                    continue
                # Prefer the macro-window whose interior covers the largest share of this probe bin
                f0 = max(0, min(T_w - 1, int(round((ov0 - t_off) / b4_mod.HOP_S))))
                f1 = max(f0 + 1, min(T_w, int(round((ov1 - t_off) / b4_mod.HOP_S))))
                on_sl = p_on[f0:f1, ki]
                fr_sl = p_fr[f0:f1, ki]
                snr_db = float(compute_body_measured_snr_db(s0_med, s0_long, ki, f0, max(f0 + 2, f1)))
                cand = {
                    "t0_s": round(qt0, 3),
                    "t1_s": round(qt1, 3),
                    "pitch_midi": pm,
                    "cover_s": round(ov1 - ov0, 4),
                    "max_p_on": round(float(np.max(on_sl)), 5),
                    "p90_p_on": round(float(np.percentile(on_sl, 90)), 5),
                    "max_p_fr": round(float(np.max(fr_sl)), 5),
                    "p90_p_fr": round(float(np.percentile(fr_sl, 90)), 5),
                    "mean_p_fr": round(float(np.mean(fr_sl)), 5),
                    "body_snr_db": round(snr_db, 3),
                }
                prev = probe_results[qi]
                if prev is None or cand["cover_s"] > prev["cover_s"]:
                    probe_results[qi] = cand

            del raw, p_on, p_off, p_fr, emb_t, s0_med, s0_long
            if use_cuda:
                torch.cuda.empty_cache()

        if end >= n:
            break
        pos += step_n

    events_by_key: Dict[str, List[Dict[str, Any]]] = {}
    for k, wlists in win_events_by_key.items():
        if len(wlists) == 1:
            evs = list(wlists[0])
            evs.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"])))
            events_by_key[k] = evs
        else:
            events_by_key[k] = stitch_overlapped_b4_events(wlists, win_bounds, overlap_s=eff_overlap_s)

    wall_s = time.perf_counter() - t0
    peak_mb = (float(torch.cuda.max_memory_allocated(bridge.device)) / (1024.0 ** 2)) if use_cuda else 0.0
    if use_cuda:
        torch.cuda.empty_cache()
    return {
        "ok": True,
        "b4_model_variant": active_variant,
        "b4_ckpt_sha256": active_sha,
        "events_by_thr": events_by_key,
        "probe_bin_stats": [r for r in probe_results if r is not None],
        "max_p_on_global": round(max(all_on_max) if all_on_max else 0.0, 5),
        "max_p_fr_global": round(max(all_fr_max) if all_fr_max else 0.0, 5),
        "nonfinite_count": int(nf_total),
        "wall_s": round(wall_s, 4),
        "peak_vram_mb": round(peak_mb, 2),
        "n_macro_windows": int(len(win_bounds)),
    }


def _handle_verify_short_clip_parity(
    bridge: Any,
    wav_npy: str,
    clean_notes: Sequence[Dict[str, Any]],
    sr: int,
) -> Dict[str, Any]:
    x = np.load(wav_npy, allow_pickle=False).astype(np.float32)
    direct = bridge.analyze_waveform_hybrid(x, tracks_notes=[list(clean_notes)], sr=sr, chunk_s=12.0, long_chunk_s=6.0)
    wrap = _handle_extract_step3(bridge, wav_npy, clean_notes, sr=sr, macro_window_s=48.0)

    def _dec(b64_s: str) -> np.ndarray:
        return np.frombuffer(base64.b64decode(b64_s), dtype=np.float32)

    s3_d = direct["step3"]
    s3_w = wrap["summary"]
    d_timbre = float(np.max(np.abs(s3_d["e_timbre_dry"][0].detach().cpu().numpy().astype(np.float32) - _dec(s3_w["e_timbre_dry_64_b64"]))))
    d_ins = float(np.max(np.abs(s3_d["e_fx_insert"][0].detach().cpu().numpy().astype(np.float32) - _dec(s3_w["e_fx_insert_16_b64"]))))
    d_bus = float(np.max(np.abs(s3_d["e_fx_bus"][0].detach().cpu().numpy().astype(np.float32) - _dec(s3_w["e_fx_bus_16_b64"]))))
    del direct
    if bridge.device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "ok": True,
        "max_abs_diff_timbre": d_timbre,
        "max_abs_diff_insert": d_ins,
        "max_abs_diff_bus": d_bus,
        "max_abs_diff_all": max(d_timbre, d_ins, d_bus),
        "offline_guard_v126_installed": bool(getattr(og126, "_GUARD_INSTALLED", False)),
        "offline_guard_v126_allow_subprocess": bool(getattr(og126, "_ALLOW_SUBPROCESS", True)),
    }


def _estimate_dominant_pitch_midi_stereo(seg_st: np.ndarray, sr: int) -> int:
    """Deterministic stereo-power FFT dominant pitch anchor (MIDI 21..108) for active windows with 0 B4 notes."""
    n = int(seg_st.shape[0])
    if n < 256:
        return 60
    n_use = min(n, 16384)
    i0 = max(0, (n - n_use) // 2)
    sl = seg_st[i0 : i0 + n_use].astype(np.float64)
    win = np.hanning(n_use)
    nfft = 1 << int(math.ceil(math.log2(max(1024, n_use))))
    pl = np.abs(np.fft.rfft(sl[:, 0] * win, n=nfft)) ** 2
    pr = np.abs(np.fft.rfft(sl[:, 1] * win, n=nfft)) ** 2
    p_st = 0.5 * (pl + pr)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    band = (freqs >= 30.0) & (freqs <= 3520.0)
    if not bool(np.any(band)):
        return 60
    idx_b = np.where(band)[0]
    pk_hz = float(freqs[idx_b[int(np.argmax(p_st[idx_b]))]])
    if pk_hz <= 20.0:
        return 60
    pm = int(round(69.0 + 12.0 * math.log2(pk_hz / 440.0)))
    return max(21, min(108, pm))


def _handle_extract_step3_window_timbre(
    bridge: Any,
    wav_npy: str,
    window_bounds: Sequence[Sequence[float]],
    sr: int,
    *,
    b4_swapper: Optional[_B4CheckpointSwapper] = None,
    step3_swapper: Optional[_Step3TimbreSwapper] = None,
    b4_model_variant: str = "b4_da_v3",
    b4_decode_mode: str = "v6_guarded_soft",
    step3_model_variant: str = "h1_v8_step3_factorized",
    macro_window_s: float = 36.0,
    overlap_s: float = 3.0,
    precomputed_notes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Read-only `44.1 kHz` stereo per-window `e_timbre_dry_64` readout (`h1_v8_step3_factorized` or `h1_v8_step3_6b`).

    Runs frozen `B4-DA v3` ONCE on the stem (unless `precomputed_notes` supplied), then extracts one shared
    frozen core frame bundle per `36 s` padded macro-window (`<= 4.0 GB` VRAM) and reads
    independent per-window `64-d` dry-timbre embeddings via `v10_model.forward_step3_on_tracks`.
    """
    active_s3_variant = "h1_v8_step3_factorized"
    active_s3_sha = ""
    if step3_swapper is not None:
        active_s3_variant, active_s3_sha = step3_swapper.select(step3_model_variant)
    x = np.load(wav_npy, allow_pickle=False).astype(np.float32)
    n = int(x.shape[0])
    dur_s = float(n) / float(sr)
    n_wins = int(len(window_bounds))
    use_cuda = (bridge.device.type == "cuda")
    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(bridge.device)
    t0 = time.perf_counter()

    if n_wins == 0 or n < 256:
        return {
            "ok": True,
            "status": "empty",
            "n_windows": 0,
            "embs_64_b64": _b64_f32(np.zeros((0, 64), dtype=np.float32)),
            "valid_mask": [],
            "n_b4_events": 0,
            "n_b4_backed": 0,
            "n_peak_fallback": 0,
            "wall_s": 0.0,
            "peak_vram_mb": 0.0,
            "nonfinite_count": 0,
        }

    # 1. Obtain B4-DA v3 note events ONCE on the full stem (strictly read-only under og126)
    if precomputed_notes is not None:
        events_k1 = [dict(e) for e in precomputed_notes]
        active_variant = str(b4_model_variant)
        b4_peak_mb = 0.0
    else:
        b4_res = _handle_transcribe_b4(
            bridge,
            wav_npy,
            sr=sr,
            macro_window_s=macro_window_s,
            overlap_s=overlap_s,
            b4_swapper=b4_swapper,
            b4_model_variant=b4_model_variant,
            b4_decode_mode=b4_decode_mode,
        )
        events_k1 = b4_res.get("events_k1") or []
        active_variant = str(b4_res.get("b4_model_variant", b4_model_variant))
        b4_peak_mb = float(b4_res.get("peak_vram_mb", 0.0))

    # 2. Partition windows into padded macro-windows (core span 32 s + +-2.5 s pad <= 37 s)
    bounds_clean: List[Tuple[float, float]] = [
        (max(0.0, float(wb[0])), min(dur_s, max(float(wb[0]) + 0.1, float(wb[1]))))
        for wb in window_bounds
    ]
    core_s = min(32.0, max(12.0, float(macro_window_s) - 4.0))
    pad_s = 2.5
    macro_spans: List[Tuple[float, float, float, float]] = []  # (core_lo, core_hi, seg_lo, seg_hi)
    if dur_s <= float(macro_window_s) + 1.0:
        macro_spans.append((0.0, dur_s + 1e-3, 0.0, dur_s))
    else:
        c0 = 0.0
        while c0 < dur_s - 1e-6:
            c1 = min(dur_s, c0 + core_s)
            if (dur_s - c1) < 4.0:
                c1 = dur_s
            s0 = max(0.0, c0 - pad_s)
            s1 = min(dur_s, c1 + pad_s)
            macro_spans.append((c0, c1 + (1e-3 if c1 >= dur_s else 0.0), s0, s1))
            if c1 >= dur_s:
                break
            c0 = c1

    # Assign each window to the macro-window containing its center
    macro_to_widxs: List[List[int]] = [[] for _ in macro_spans]
    for wi, (w0, w1) in enumerate(bounds_clean):
        wc = 0.5 * (w0 + w1)
        assigned = False
        for mi, (c0, c1, _, _) in enumerate(macro_spans):
            if c0 <= wc < c1:
                macro_to_widxs[mi].append(wi)
                assigned = True
                break
        if not assigned:
            macro_to_widxs[-1].append(wi)

    embs_out = np.zeros((n_wins, 64), dtype=np.float32)
    valid_mask = [False] * n_wins
    n_b4_backed = 0
    n_peak_fallback = 0
    nf_total = 0

    for mi, (_c0, _c1, s0_t, s1_t) in enumerate(macro_spans):
        widxs = macro_to_widxs[mi]
        if not widxs:
            continue
        p0 = max(0, int(round(s0_t * sr)))
        p1 = min(n, int(round(s1_t * sr)))
        if p1 - p0 < 256:
            continue
        seg = x[p0:p1]
        # REDUCTION_OK: axis=samples+channels | risk=per-macro-window silence gate only | preserved=full native stereo seg passed unchanged to frozen Step 3 encoder
        seg_rms = math.sqrt(0.5 * (float(np.mean(seg[:, 0].astype(np.float64) ** 2)) + float(np.mean(seg[:, 1].astype(np.float64) ** 2))))
        if seg_rms <= 1e-7:
            continue
        seg_dur = float(p1 - p0) / float(sr)
        t_off = float(p0) / float(sr)

        # Build independent note lists for each window in this macro-window
        win_tracks: List[List[Dict[str, Any]]] = []
        win_order: List[int] = []
        for wi in widxs:
            w0, w1 = bounds_clean[wi]
            loc0 = max(0.0, w0 - t_off)
            loc1 = min(seg_dur, max(loc0 + 0.08, w1 - t_off))
            w_notes: List[Dict[str, Any]] = []
            for nt in events_k1:
                on_s = float(nt["onset_s"])
                off_s = float(nt["offset_s"])
                if off_s > w0 and on_s < w1:
                    n0 = max(loc0, on_s - t_off)
                    n1 = min(loc1, max(n0 + 0.05, off_s - t_off))
                    if n1 > n0 + 0.02:
                        w_notes.append({
                            "pitch_midi": int(nt["pitch_midi"]),
                            "onset_s": float(n0),
                            "offset_s": float(n1),
                            "track_id": 1,
                        })
            if w_notes:
                n_b4_backed += 1
            else:
                # Active window with 0 B4 notes (e.g. < MIDI 29 sub-bass or backing vocal breath):
                # deterministic stereo-power FFT peak pitch anchor clamped to MIDI 21..108
                ls0 = max(0, int(round(loc0 * sr)))
                ls1 = min(len(seg), max(ls0 + 256, int(round(loc1 * sr))))
                pm_fb = _estimate_dominant_pitch_midi_stereo(seg[ls0:ls1], sr)
                w_notes = [{
                    "pitch_midi": int(pm_fb),
                    "onset_s": float(loc0),
                    "offset_s": float(loc1),
                    "track_id": 1,
                }]
                n_peak_fallback += 1
            win_tracks.append(w_notes)
            win_order.append(wi)

        # Single frozen core bundle pass for the entire 36 s macro-window (strictly under torch.no_grad(),
        # chunk_s=6.0 ensures 8..12 s clips also take the <= 3.5 GB CPU-staged 6 s OA path!)
        with torch.no_grad():
            bundle = bridge.extract_step3_bundle(seg, chunk_s=6.0, long_chunk_s=6.0)
            for b0 in range(0, len(win_tracks), 24):
                sub_trks = win_tracks[b0 : b0 + 24]
                sub_widxs = win_order[b0 : b0 + 24]
                out_v10 = bridge.fac.v10_model.forward_step3_on_tracks(bundle, sub_trks, grl_lambda=0.0)
                et_list = out_v10.get("e_timbre_dry") or []
                for wi_sub, et in zip(sub_widxs, et_list):
                    v = et.detach().cpu().numpy().astype(np.float32)
                    if not bool(np.all(np.isfinite(v))):
                        nf_total += int(np.sum(~np.isfinite(v)))
                        continue
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        embs_out[wi_sub] = (v / nrm).astype(np.float32)
                        valid_mask[wi_sub] = True
                del out_v10
            del bundle
        if use_cuda:
            torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    peak_mb = max(b4_peak_mb, (float(torch.cuda.max_memory_allocated(bridge.device)) / (1024.0 ** 2)) if use_cuda else 0.0)
    if use_cuda:
        torch.cuda.empty_cache()
    return {
        "ok": True,
        "status": "ok",
        "b4_model_variant": active_variant,
        "step3_model_variant": active_s3_variant,
        "step3_ckpt_sha256": active_s3_sha,
        "n_windows": n_wins,
        "embs_64_b64": _b64_f32(embs_out),
        "valid_mask": valid_mask,
        "n_b4_events": int(len(events_k1)),
        "n_b4_backed": int(n_b4_backed),
        "n_peak_fallback": int(n_peak_fallback),
        "wall_s": round(wall_s, 4),
        "peak_vram_mb": round(peak_mb, 2),
        "nonfinite_count": int(nf_total),
    }


def main() -> int:
    # Verify frozen pins & load warm singleton bridge ONCE under active unmodified `offline_guard_v126`!
    bridge = b4_mod.HybridB4Step3Bridge(verify_sha=True)
    b4_swapper = _B4CheckpointSwapper(bridge)
    step3_swapper = _Step3TimbreSwapper(bridge)
    _emit({
        "ok": True,
        "ready": True,
        "device": str(bridge.device),
        "active_b4_variant": b4_swapper.active_variant,
        "supported_b4_variants": list(VALID_B4_MODEL_VARIANTS),
        "active_step3_variant": step3_swapper.active_variant,
        "supported_step3_variants": list(VALID_STEP3_MODEL_VARIANTS),
        "offline_guard_v126_installed": bool(getattr(og126, "_GUARD_INSTALLED", False)),
        "offline_guard_v126_allow_subprocess": bool(getattr(og126, "_ALLOW_SUBPROCESS", True)),
    })

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = str(req.get("cmd", ""))
            if cmd == "shutdown":
                _emit({"ok": True, "shutdown": True})
                break
            if cmd == "ping":
                _emit({
                    "ok": True,
                    "device": str(bridge.device),
                    "active_b4_variant": b4_swapper.active_variant,
                    "supported_b4_variants": list(VALID_B4_MODEL_VARIANTS),
                    "active_step3_variant": step3_swapper.active_variant,
                    "supported_step3_variants": list(VALID_STEP3_MODEL_VARIANTS),
                    "offline_guard_v126_installed": bool(getattr(og126, "_GUARD_INSTALLED", False)),
                    "offline_guard_v126_allow_subprocess": bool(getattr(og126, "_ALLOW_SUBPROCESS", True)),
                })
            elif cmd == "transcribe_b4":
                _emit(_handle_transcribe_b4(
                    bridge,
                    str(req["wav_npy"]),
                    int(req.get("sr", SR_DEFAULT)),
                    float(req.get("macro_window_s", 48.0)),
                    float(req.get("overlap_s", 3.0)),
                    b4_swapper=b4_swapper,
                    b4_model_variant=str(req.get("b4_model_variant", "b4_frozen")),
                    b4_decode_mode=str(req.get("b4_decode_mode", "v6_default")),
                ))
            elif cmd == "extract_step3":
                _emit(_handle_extract_step3(
                    bridge,
                    str(req["wav_npy"]),
                    req.get("notes_k1") or [],
                    int(req.get("sr", SR_DEFAULT)),
                    float(req.get("macro_window_s", 48.0)),
                    step3_swapper=step3_swapper,
                    step3_model_variant=str(req.get("step3_model_variant", "h1_v8_step3_factorized")),
                ))
            elif cmd == "decide_vel":
                kw = dict(req.get("kwargs") or {})
                _emit({"ok": True, "result": b4_mod.decide_velocity_abstention(**kw)})
            elif cmd == "probe_b4_raw_probs":
                _emit(_handle_probe_b4_raw_probs(
                    bridge,
                    str(req["wav_npy"]),
                    int(req.get("sr", SR_DEFAULT)),
                    req.get("thresholds") or [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
                    req.get("probe_bins") or [],
                    float(req.get("macro_window_s", 36.0)),
                    float(req.get("overlap_s", 3.0)),
                    bool(req.get("include_nosnr_probe", True)),
                    b4_swapper=b4_swapper,
                    b4_model_variant=str(req.get("b4_model_variant", "b4_frozen")),
                ))
            elif cmd == "extract_step3_window_timbre":
                _emit(_handle_extract_step3_window_timbre(
                    bridge,
                    str(req["wav_npy"]),
                    req.get("window_bounds") or [],
                    int(req.get("sr", SR_DEFAULT)),
                    b4_swapper=b4_swapper,
                    step3_swapper=step3_swapper,
                    b4_model_variant=str(req.get("b4_model_variant", "b4_da_v3")),
                    b4_decode_mode=str(req.get("b4_decode_mode", "v6_guarded_soft")),
                    step3_model_variant=str(req.get("step3_model_variant", "h1_v8_step3_factorized")),
                    macro_window_s=float(req.get("macro_window_s", 36.0)),
                    overlap_s=float(req.get("overlap_s", 3.0)),
                    precomputed_notes=req.get("precomputed_notes"),
                ))
            elif cmd == "verify_short_clip_parity":
                step3_swapper.select("h1_v8_step3_factorized")
                _emit(_handle_verify_short_clip_parity(
                    bridge,
                    str(req["wav_npy"]),
                    req.get("notes_k1") or [],
                    int(req.get("sr", SR_DEFAULT)),
                ))
            else:
                _emit({"ok": False, "error": f"Unknown command: {cmd}"})
        except Exception as exc:
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    del bridge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
