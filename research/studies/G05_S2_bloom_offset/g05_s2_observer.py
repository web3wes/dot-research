#!/usr/bin/env python3
"""`G05-S2` Surgical Bloom Hygiene, `Off50` Release-Knee & `D1`/`D2` Decoupling (`R71-Branch-G`, CPU-Only).

Implements byte-frozen `G05_S2_PROTOCOL.md` (`v1.1`, SHA-256 `31dfd53d...`) and
Director Entry 077 (`#653`, unanimous `6/6` `PASS / CONDITIONAL GO`, pins `D-E077-1..D-E077-6`):
- All `11/11` frozen observer modules (`B1..G05_S1`) verified zero-byte-edit via SHA-256 (`D-E076-1`).
- Starting `dev` chassis: `G05_S1_WINNER_CFG` (`s1b_a1b_a2a_a3`); NOT branch champion (`B3` `18acc5df...`
  remains sole official branch champion pending one-shot `F-009` `G05 blind_v5` per `D-E076-2`/`D-E077-6`).
- Mandatory sextuple caller guard (`WINNER_S3B_CFG` + `G04_S1_CORE_12` + `G04_S2_SKIRT` + `G04S3Config`
  + `G05_S1_WINNER_CFG` + explicit `G05S2Config`), directly asserting every locked field across all `6`
  slots (including `s3b_cfg`/`s2_cfg` extra defaults and `hybrid_top_k=12`) because
  `g05_s1_observer.py:L277-298` skips exact checks when `require_b3_exact=False`.
- Restricts `G04S3Config` toggling strictly to `use_b2_am_cd`, `use_d1_res_fullmix`, and
  `use_d2_s8_flank_rescue`. Enforces `use_d1_decouple=True => use_d1_res_fullmix=True`.
- Fresh `s3a_cache={}` per `(song, arm)` and `proxy_cache=None` default on all public entrypoints.
- Compiled once from inspected frozen `g05_s1._COMPILED_TRACK_SRC` and `g05_s1._COMPILED_WALLACH_SRC`
  via verified single-match `_replace_once` patches.
- Unconditional `A1b` post-close monotonicity guard `prev["t_off_s"] = max(float(prev["t_off_s"]), float(t_s))`
  across all arms (`D-E077-3` / `S2-G2`, leaving `R1b(ii)` `g04_s1:L316` frozen).
- Isolated `G05-S2` mechanisms (strictly degree-`0` gain-invariant, `L <-> R` equivariant):
  - `S2-A1a` (`G04S3Config.use_b2_am_cd`): existing frozen `B2` common-fate guard (`0` new lines).
  - `S2-A1b` (`G05S2Config.use_a1b_anov_am_cd`): gated `B1` `async_nov` `am_cd` guard before `s_new_7b`
    using unconditional `P_fast` (`t_post_end`/`t_pre_lo`), `0` new constants (`1.58`, `0.25`).
  - `S2-A2` (`G05S2Config.use_a2_hinge_off`: `"none" | "strict" | "mod"`): `Hinge-Off` continuous 1-knot
    piecewise-linear post-peak release-knee regression on unclipped KL-MM `log H_k(t)`, running
    post-`A3` and pre-`assign_tracks_s3b` (monotone shrink `on_s + 0.040 <= new_off < off_s`).
  - `S2-A3` (`G05S2Config.use_d1_decouple`, with `use_d1_res_fullmix` / `use_d2_s8_flank_rescue`):
    decouples `_d1_trig` from `prev_S_solved`, excludes `anov_am_cd_rej` and `wallach_rej_7b` from
    `_rr_base` and `D2` (`g04_s3:L1170`, `D-E077-3`), and restricts all `4` `Step 8` `S_solved`
    guard/ref sites (`g04_s1:L2478`, `L2539-2544`, `L2546`, `g04_s3:L1165`) to `ks in active`.
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()` (`AST top_expr == []`).
  `allow_pickle=False`. Zero raw contiguous private-directory literals. Zero real audio enrolled.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib.util
import inspect
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

PIN_IDS: Tuple[str, ...] = (
    "D-E076-1", "D-E076-2", "D-E076-3", "D-E076-4", "D-E076-5", "D-E076-6",
    "D-E077-1", "D-E077-2", "D-E077-3", "D-E077-4", "D-E077-5", "D-E077-6",
    "D-E078-1", "D-E078-2", "D-E078-3", "D-E078-4", "D-E078-5", "D-E078-6",
)

PROTOCOL_V11_REL = "studies/G05_S2_bloom_offset/G05_S2_PROTOCOL.md"
PROTOCOL_V11_SHA = "31dfd53d24e6aa0c9cfda2528fb9255adcc0163f770da6e0f6bdfd43483e2176"
ADDENDUM_V10_REL = "studies/G05_S2_bloom_offset/G05_S2B_ADDENDUM.md"
ADDENDUM_V10_SHA = "19d0ac2a52be675dfbffadb73cc20440ecbd3a54aa46db137051679e0c27f1dc"

FROZEN_11_PATHS: Dict[str, Tuple[str, str]] = {
    "B1": ("studies/G01_S3_unified_tracker/g01_s3_observer.py", "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"),
    "S1b": ("studies/G02_S1_residual_tracker/g02_s1_observer.py", "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"),
    "S2b": ("studies/G02_S2_track_clustering/g02_s2_clusterer.py", "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2"),
    "S3a": ("studies/G02_S3_dense_representation/g02_s3_observer.py", "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"),
    "S3b": ("studies/G02_S3_dense_representation/g02_s3b_observer.py", "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16"),
    "G03_S1": ("studies/G03_F3_representation/g03_s1_observer.py", "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7"),
    "G03_S2": ("studies/G03_F3_representation/g03_s2_observer.py", "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154"),
    "G04_S1": ("studies/G04_S1_tracker_chassis/g04_s1_observer.py", "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7"),
    "G04_S2": ("studies/G04_S2_representation/g04_s2_observer.py", "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca"),
    "G04_S3": ("studies/G04_S3_integration/g04_s3_observer.py", "18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683"),
    "G05_S1": ("studies/G05_S1_envelope_tracker/g05_s1_observer.py", "76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745"),
}

# Pinned Hinge-Off presets (non-nested: `mod` relaxes 5 params while tightening min_slope_diff & max_s2).
HINGE_PRESETS: Dict[str, Dict[str, float]] = {
    "strict": {
        "min_drop_db": 6.0,
        "min_slope_diff": 0.25,
        "max_s2": -0.30,
        "min_s1": -0.25,
        "min_r2": 0.75,
        "min_sse_red": 0.50,
        "max_bt_s": 0.70,
        "min_pts": 8.0,
        "min_post_pk": 6.0,
        "min_dur_s": 0.040,
    },
    "mod": {
        "min_drop_db": 5.0,
        "min_slope_diff": 0.30,
        "max_s2": -0.35,
        "min_s1": -0.60,
        "min_r2": 0.65,
        "min_sse_red": 0.35,
        "max_bt_s": 0.90,
        "min_pts": 8.0,
        "min_post_pk": 6.0,
        "min_dur_s": 0.040,
    },
}

FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "custodian_" + "private",
    "external_eval",
    "build_external_eval",
    "general_separator_bank",
    "expansion_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
    "vault_recovery",
    "rclone.conf",
    "seal_receipt",
    "retirement_receipt",
    "recount_receipt",
    "private_seal",
    "seal_private",
    "pre_grade_seal",
    "exclude_hashes",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_",
    "g01/blind_eval",
    "blind_eval_s3b",
    "blind_eval_g02_v2",
    "blind_eval_g03_v3",
    "blind_eval_g04_v4",
    "blind_eval_g05_v5",
    "tier_a_blind",
    "tier_b_blind",
    "blind_v2",
    "blind_v3",
    "blind_v4",
    "blind_v5",
)

_PARENTS_CACHE: Optional[Dict[str, Any]] = None
_COMPILED_WALLACH_S2: Optional[Any] = None
_COMPILED_WALLACH_S2_SRC: str = ""
_COMPILED_TRACK_S2: Optional[Any] = None
_COMPILED_TRACK_S2_SRC: str = ""
_GUARD_INSTALLED = False


@dataclass(frozen=True)
class G05S2Config:
    """Isolated `G05-S2` flags (all defaults OFF == exact `s1b_a1b_a2a_a3` parity when `s3_cfg == B3`)."""

    use_a1b_anov_am_cd: bool = False
    use_a2_hinge_off: str = "none"
    use_d1_decouple: bool = False
    hinge_stage: str = "pre_d15"

    def __post_init__(self) -> None:
        if not isinstance(self.use_a1b_anov_am_cd, bool):
            raise TypeError(f"G05S2Config.use_a1b_anov_am_cd must be bool, got {type(self.use_a1b_anov_am_cd).__name__}")
        if not isinstance(self.use_d1_decouple, bool):
            raise TypeError(f"G05S2Config.use_d1_decouple must be bool, got {type(self.use_d1_decouple).__name__}")
        if not isinstance(self.use_a2_hinge_off, str) or self.use_a2_hinge_off not in ("none", "strict", "mod"):
            raise ValueError(f"G05S2Config.use_a2_hinge_off must be 'none'|'strict'|'mod', got {self.use_a2_hinge_off!r}")
        if not isinstance(self.hinge_stage, str) or self.hinge_stage not in ("pre_d15", "post_d15"):
            raise ValueError(f"G05S2Config.hinge_stage must be 'pre_d15'|'post_d15', got {self.hinge_stage!r}")
        if self.use_a2_hinge_off == "none" and self.hinge_stage == "post_d15":
            raise ValueError("G05S2Config: hinge_stage='post_d15' is invalid when use_a2_hinge_off='none'.")

    def any_enabled(self) -> bool:
        return bool(self.use_a1b_anov_am_cd or (self.use_a2_hinge_off != "none") or self.use_d1_decouple)

    def causality_tag(self, s1_cfg: Optional[Any] = None, s3_cfg: Optional[Any] = None) -> str:
        base = s1_cfg.causality_tag(s3_cfg) if (s1_cfg is not None and hasattr(s1_cfg, "causality_tag")) else "frame-local-f3kron+env-bt"
        if self.use_a2_hinge_off != "none":
            if self.hinge_stage == "post_d15":
                return f"{base}+hinge-off-post-d15"
            return f"{base}+hinge-off"
        return base


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"G05-S2 patch {label!r}: expected exactly 1 match, found {cnt}.")
    return src.replace(old, new, 1)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _make_audit_hook(tag: str = "G05_S2") -> Any:
    fs_evs = (
        "open", "os.listdir", "os.scandir", "os.stat",
        "os.remove", "os.unlink", "os.rename", "os.replace",
        "os.link", "os.symlink", "os.mkdir", "os.rmdir",
        "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
    )
    forb = FORBIDDEN_TOKENS

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in fs_evs:
            for a in args[:2]:
                if isinstance(a, (str, bytes, os.PathLike)):
                    s = os.fsdecode(a).replace("\\", "/").lower()
                    for tok in forb:
                        if tok in s:
                            raise PermissionError(f"[{tag}] Blocked forbidden path access ({event}): token={tok!r}")

    return _hook


def install_blind_guard(tag: str = "G05_S2") -> None:
    """Install read/write path audit guard (call ONLY from `main()` / `run_selftest()`)."""
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return
    sys.addaudithook(_make_audit_hook(tag))
    _GUARD_INSTALLED = True


def load_parents(verify_sha: bool = True, branch_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load all `11/11` frozen zero-byte-edit observer modules with SHA-256 verification."""
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None and not verify_sha:
        return _PARENTS_CACHE
    br = branch_dir if branch_dir is not None else Path(__file__).resolve().parents[2]
    if verify_sha:
        for k, (rel, exp) in FROZEN_11_PATHS.items():
            got = sha256_file(br / rel)
            if got != exp:
                raise RuntimeError(f"Frozen observer SHA mismatch for {k} ({rel}): {got} != {exp}")
    if _PARENTS_CACHE is not None:
        return _PARENTS_CACHE
    g05_s1 = _load_mod("g05_s1_observer_frz_g5s2", br / FROZEN_11_PATHS["G05_S1"][0])
    par = dict(g05_s1.load_parents(verify_sha=verify_sha, branch_dir=br))
    par["g05_s1"] = g05_s1
    _PARENTS_CACHE = par
    return par


def make_g05_s1_winner_cfg(par: Dict[str, Any]) -> Any:
    """Construct canonical frozen `G05-S1` `dev` chassis `s1b_a1b_a2a_a3` (NOT branch champion)."""
    return par["g05_s1"].G05S1Config(
        use_a1a_innov=False,
        use_a1b_tail_veto=True,
        use_a2a_h1_bt=True,
        use_a2b_fe10_flp=False,
        use_a3_vib_bridge=True,
    )


def make_s2_base_cfgs(par: Dict[str, Any]) -> Tuple[Any, Any, Any, Any, Any]:
    """Construct canonical `5`-tuple base configs (`B3` quad + `G05_S1_WINNER_CFG`)."""
    s3b_win, g4_core, s2_skirt, s3_b3 = par["g05_s1"].make_b3_base_cfgs(par)
    s1_win = make_g05_s1_winner_cfg(par)
    return s3b_win, g4_core, s2_skirt, s3_b3, s1_win


def proxy_cache_sig(s3_cfg: Any) -> Tuple[str, bool, bool, int, int]:
    """Solver-relevant signature for per-song `T1.5` `pcache_by_sig` keying (`g04_s3:L789-796`)."""
    return (
        str(s3_cfg.extra_mode),
        bool(s3_cfg.causal_dict),
        bool(s3_cfg.forward_async_nov),
        int(s3_cfg.hybrid_top_k),
        int(s3_cfg.max_poly),
    )


def _exact_val_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_exact_val_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_exact_val_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _assert_exact_dataclass(got: Any, ref: Any, slot_name: str, expected_cls: type) -> None:
    if not isinstance(got, expected_cls):
        raise ValueError(f"Sextuple caller guard: {slot_name} must be {expected_cls.__name__}, got {type(got).__name__}.")
    dg = dataclasses.asdict(got)
    dr = dataclasses.asdict(ref)
    if not _exact_val_eq(dg, dr):
        diffs = {
            k: ((type(dg.get(k)).__name__, dg.get(k)), (type(dr.get(k)).__name__, dr.get(k)))
            for k in sorted(set(dg) | set(dr))
            if (k not in dg) or (k not in dr) or (not _exact_val_eq(dg[k], dr[k]))
        }
        raise ValueError(f"Sextuple caller guard: {slot_name} differs from canonical locked config: {diffs}")


def validate_sextuple_caller_guard(
    s3b_cfg: Any,
    g4_cfg: Any,
    s2_cfg: Any,
    s3_cfg: Any,
    s1_cfg: Any,
    s2_g05_cfg: Any,
    par: Dict[str, Any],
) -> None:
    """Mandatory `G05-S2` sextuple caller guard (`D-E076-4`).

    Directly asserts every locked field across all `6` slots (including `s3b_cfg`/`s2_cfg` extra-field
    defaults and `hybrid_top_k=12`) because `g05_s1.validate_quintuple_caller_guard` skips `L277-298`
    when `require_b3_exact=False`.
    """
    if any(x is None for x in (s3b_cfg, g4_cfg, s2_cfg, s3_cfg, s1_cfg, s2_g05_cfg)):
        raise ValueError("Sextuple caller guard: explicit non-None configs required for all 6 slots.")
    if not isinstance(s2_g05_cfg, G05S2Config):
        raise ValueError(f"Sextuple caller guard: s2_g05_cfg must be G05S2Config, got {type(s2_g05_cfg).__name__}.")
    g05_s1 = par["g05_s1"]
    g04_s3 = par["g04_s3"]
    g05_s1.validate_quintuple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, s3_cfg, s1_cfg, par, require_b3_exact=False)

    ref_s3b, ref_g4, ref_s2, ref_s3, ref_s1 = make_s2_base_cfgs(par)
    _assert_exact_dataclass(s3b_cfg, ref_s3b, "s3b_cfg", type(ref_s3b))
    _assert_exact_dataclass(g4_cfg, ref_g4, "g4_cfg", type(ref_g4))
    _assert_exact_dataclass(s2_cfg, ref_s2, "s2_cfg", type(ref_s2))
    _assert_exact_dataclass(s1_cfg, ref_s1, "s1_cfg", g05_s1.G05S1Config)

    if not isinstance(s3_cfg, g04_s3.G04S3Config):
        raise ValueError(f"Sextuple caller guard: s3_cfg must be G04S3Config, got {type(s3_cfg).__name__}.")
    dg3 = dataclasses.asdict(s3_cfg)
    dr3 = dataclasses.asdict(ref_s3)
    allowed_toggle = {"use_b2_am_cd", "use_d1_res_fullmix", "use_d2_s8_flank_rescue"}
    for k, rv in dr3.items():
        gv = dg3.get(k)
        if k in allowed_toggle:
            if not isinstance(gv, bool):
                raise TypeError(f"Sextuple caller guard: s3_cfg.{k} must be bool, got {type(gv).__name__}.")
        elif (type(gv) is not type(rv)) or (not _exact_val_eq(gv, rv)):
            raise ValueError(
                f"Sextuple caller guard: locked s3_cfg.{k}={gv!r} ({type(gv).__name__}) != {rv!r} ({type(rv).__name__})."
            )
    if set(dg3.keys()) != set(dr3.keys()):
        raise ValueError(f"Sextuple caller guard: unexpected s3_cfg keys {set(dg3) ^ set(dr3)}.")
    if not isinstance(s2_g05_cfg.hinge_stage, str) or s2_g05_cfg.hinge_stage not in ("pre_d15", "post_d15"):
        raise ValueError(f"Sextuple caller guard: s2_g05_cfg.hinge_stage must be 'pre_d15'|'post_d15', got {s2_g05_cfg.hinge_stage!r}.")
    if s2_g05_cfg.use_a2_hinge_off == "none" and s2_g05_cfg.hinge_stage == "post_d15":
        raise ValueError("Sextuple caller guard: hinge_stage='post_d15' is invalid when use_a2_hinge_off='none'.")
    if s2_g05_cfg.use_d1_decouple and (not bool(s3_cfg.use_d1_res_fullmix)):
        raise ValueError("Sextuple caller guard: use_d1_decouple=True requires s3_cfg.use_d1_res_fullmix=True.")
    if bool(s3_cfg.use_b2_am_cd) and (not bool(s3_cfg.use_b2_s7b_admit)):
        raise ValueError("Sextuple caller guard: use_b2_am_cd=True requires use_b2_s7b_admit=True.")


# =============================================================================
# 1. PURE `G05-S2` PHYSICS HELPERS (`S2-A2` `Hinge-Off`, `S2-A1b` parent check)
# =============================================================================
def fit_hinge_release_knot(
    tf_arr: np.ndarray,
    raw_h: np.ndarray,
    fl2: float,
    mode: str,
) -> Tuple[Optional[int], str, Dict[str, float]]:
    """Continuous 1-knot piecewise-linear post-peak release-knee fit on `log H_k(t)`.

    Returns `(tk_frame_or_None, status, info)` where `status` is one of:
    `"fire"`, `"skip_len"`, `"skip_drop"`, `"skip_slope"`, `"skip_fit"`.
    Strictly degree-`0` in waveform gain `g` (since `raw_h` and `fl2` both scale as `g^2`)
    and `L <-> R`-invariant (since KL-MM `H_k(t)` sums symmetric stereo power).
    """
    if mode not in HINGE_PRESETS:
        raise ValueError(f"Unknown Hinge-Off mode: {mode!r}")
    pr = HINGE_PRESETS[mode]
    n = int(tf_arr.size)
    if n < int(pr["min_pts"]) or int(raw_h.size) != n or fl2 <= 0.0:
        return None, "skip_len", {}

    x = tf_arr.astype(np.float64, copy=False) - float(tf_arr[0])
    hv = np.maximum(raw_h.astype(np.float64, copy=False), 0.0) + float(fl2)
    h_max = max(float(np.max(hv)), float(fl2))
    y = 10.0 * np.log10(hv / h_max)
    if (not bool(np.all(np.isfinite(y)))) or float(np.ptp(y)) <= 1e-9:
        return None, "skip_drop", {}

    ipk = int(np.argmax(y))
    m = n - ipk
    if m < int(pr["min_post_pk"]):
        return None, "skip_len", {}

    xp = x[ipk:]
    yp = y[ipk:]
    drop_db = float(yp[0] - yp[-1])
    if drop_db < pr["min_drop_db"]:
        return None, "skip_drop", {"drop_db": drop_db}

    y_mean = float(np.mean(yp))
    sst = float(np.sum((yp - y_mean) ** 2))
    if sst <= 1e-9:
        return None, "skip_fit", {"drop_db": drop_db}

    # Single-line OLS baseline `yp ~ c0 + c1 * xp`
    x_mean = float(np.mean(xp))
    xc = xp - x_mean
    sxx = float(np.sum(xc * xc))
    if sxx <= 1e-12:
        return None, "skip_fit", {"drop_db": drop_db}
    c1 = float(np.sum(xc * (yp - y_mean))) / sxx
    c0 = y_mean - c1 * x_mean
    sse_lin = float(np.sum((yp - (c0 + c1 * xp)) ** 2))
    if sse_lin <= 1e-9:
        return None, "skip_fit", {"drop_db": drop_db}

    ones = np.ones(m, dtype=np.float64)
    best_j: Optional[int] = None
    best_sse = float("inf")
    best_beta: Optional[np.ndarray] = None
    for j in range(1, m - 2):
        xk = float(xp[j])
        dx = xp - xk
        a_mat = np.column_stack((ones, np.minimum(dx, 0.0), np.maximum(dx, 0.0)))
        beta, _, rank, _ = np.linalg.lstsq(a_mat, yp, rcond=None)
        if int(rank) != 3 or (not bool(np.all(np.isfinite(beta)))):
            continue
        resid = yp - (a_mat @ beta)
        sse = float(np.sum(resid * resid))
        if sse < best_sse - 1e-12:
            best_sse = sse
            best_j = j
            best_beta = beta

    if best_j is None or best_beta is None:
        return None, "skip_fit", {"drop_db": drop_db}

    s1 = float(best_beta[1])
    s2 = float(best_beta[2])
    if not ((s1 >= pr["min_s1"]) and (s2 <= pr["max_s2"]) and ((s1 - s2) >= pr["min_slope_diff"])):
        return None, "skip_slope", {"drop_db": drop_db, "s1": s1, "s2": s2, "j": float(best_j)}

    r2 = 1.0 - (best_sse / sst)
    sse_red = 1.0 - (best_sse / sse_lin)
    if not ((r2 >= pr["min_r2"]) and (sse_red >= pr["min_sse_red"])):
        return None, "skip_fit", {"drop_db": drop_db, "s1": s1, "s2": s2, "r2": r2, "sse_red": sse_red}

    tk_f = int(tf_arr[ipk + best_j])
    return tk_f, "fire", {"drop_db": drop_db, "s1": s1, "s2": s2, "r2": r2, "sse_red": sse_red, "j": float(best_j)}


def refine_offsets_hinge_g05s2(
    finished_events: List[Dict[str, Any]],
    h_segs: Dict[int, List[Tuple[float, float, List[Tuple[int, float]]]]],
    times: np.ndarray,
    fl2: float,
    mode: str,
) -> Dict[str, Any]:
    """Post-`A3`, pre-`assign_tracks_s3b` in-place `offset_s` refinement via `Hinge-Off`.

    Strictly pulls `offset_s` earlier within `[max(on_s + 0.040, off_s - max_bt_s), off_s]`.
    Never alters `onset_s`, `pitch_midi`, event count, or `_pol6`/`_aspec`.
    """
    if mode not in HINGE_PRESETS:
        raise ValueError(f"Unknown Hinge-Off mode: {mode!r}")
    pr = HINGE_PRESETS[mode]
    min_dur_s = float(pr["min_dur_s"])
    max_bt_s = float(pr["max_bt_s"])
    n_times = int(times.size)

    stats: Dict[str, Any] = {
        "n_a2_hinge_eval": 0,
        "n_a2_hinge_fire": 0,
        "n_a2_hinge_skip_len": 0,
        "n_a2_hinge_skip_drop": 0,
        "n_a2_hinge_skip_slope": 0,
        "n_a2_hinge_skip_fit": 0,
        "n_a2_hinge_segs_matched": 0,
        "a2_hinge_shift_ms": [],
    }

    for ev in finished_events:
        stats["n_a2_hinge_eval"] += 1
        k = int(ev["pitch_midi"])
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        if off_s <= on_s + min_dur_s + 1e-9:
            stats["n_a2_hinge_skip_len"] += 1
            continue

        pts_map: Dict[int, float] = {}
        n_seg = 0
        for seg_on, seg_off, seg_pts in h_segs.get(k, ()):
            if (float(seg_on) >= on_s - 1e-9) and (float(seg_off) <= off_s + 1e-9):
                n_seg += 1
                for tf_i, hv_i in seg_pts:
                    tfi = int(tf_i)
                    if 0 <= tfi < n_times and float(times[tfi]) <= off_s + 1e-9:
                        pts_map[tfi] = float(hv_i)
        stats["n_a2_hinge_segs_matched"] += n_seg
        if len(pts_map) < int(pr["min_pts"]):
            stats["n_a2_hinge_skip_len"] += 1
            continue

        tfs = sorted(pts_map.keys())
        tf_arr = np.asarray(tfs, dtype=np.int64)
        h_arr = np.asarray([pts_map[tfi] for tfi in tfs], dtype=np.float64)
        tk_f, status, _ = fit_hinge_release_knot(tf_arr, h_arr, fl2, mode)
        if status != "fire" or tk_f is None:
            stats[f"n_a2_hinge_{status}"] += 1
            continue

        tk_s = float(times[tk_f])
        new_off = max(on_s + min_dur_s, min(off_s, max(off_s - max_bt_s, tk_s)))
        if new_off < off_s - 1e-9:
            ev["offset_s"] = float(new_off)
            stats["n_a2_hinge_fire"] += 1
            stats["a2_hinge_shift_ms"].append(float((off_s - new_off) * 1000.0))
        else:
            stats["n_a2_hinge_skip_fit"] += 1

    return stats


def apply_post_d15_hinge_g05s2(
    events: Sequence[Dict[str, Any]],
    diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Apply transient `post_d15` `Hinge-Off` offset map in exact input order (`G05_S2B_ADDENDUM §2.1`, `D-E078-2`).

    Commutes with arbitrary `D15` canonical sorting and track-label permutations via multiset FIFO
    key `(pitch_midi, onset_s, pre_offset_s)`. Consumes `diag['tracker']['_post_d15_hinge_map']`
    exactly once and fails closed on missing flag, already-consumed diag, missing key, or leftovers.
    Clean no-op returning shallow copies when `hinge_stage == 'pre_d15'`.
    """
    tr = diag.get("tracker")
    if not isinstance(tr, dict):
        raise ValueError("apply_post_d15_hinge_g05s2: diag['tracker'] missing or not a dict.")
    s2_cfg_d = diag.get("s2_g05_cfg", {})
    stage = s2_cfg_d.get("hinge_stage", "pre_d15") if isinstance(s2_cfg_d, dict) else "pre_d15"
    has_pending = "_post_d15_pending" in tr
    has_map = "_post_d15_hinge_map" in tr

    if stage == "post_d15":
        if not has_pending:
            raise ValueError(
                "apply_post_d15_hinge_g05s2: missing '_post_d15_pending' flag in diag['tracker'] for hinge_stage='post_d15'."
            )
        pending_val = tr["_post_d15_pending"]
        if pending_val is False:
            if has_map:
                raise ValueError(
                    "apply_post_d15_hinge_g05s2: inconsistent state ('_post_d15_pending' is False while '_post_d15_hinge_map' is present)."
                )
            raise ValueError("apply_post_d15_hinge_g05s2: called twice on already-consumed diag!")
        if pending_val is not True:
            raise ValueError(
                f"apply_post_d15_hinge_g05s2: invalid '_post_d15_pending' value {pending_val!r} (expected bool True)."
            )
        if (not has_map) or (not isinstance(tr["_post_d15_hinge_map"], dict)):
            raise ValueError(
                "apply_post_d15_hinge_g05s2: '_post_d15_pending' is True but '_post_d15_hinge_map' is missing or not a dict."
            )
    else:
        if has_map:
            raise ValueError("apply_post_d15_hinge_g05s2: unexpected '_post_d15_hinge_map' present for non-'post_d15' diag.")
        if tr.get("_post_d15_pending", False):
            raise ValueError("apply_post_d15_hinge_g05s2: unexpected '_post_d15_pending=True' for non-'post_d15' diag.")
        return [dict(e) for e in events]

    p_map: Dict[Tuple[int, float, float], List[float]] = tr.pop("_post_d15_hinge_map")
    tr["_post_d15_pending"] = False
    out: List[Dict[str, Any]] = []
    for e in events:
        k = int(e["pitch_midi"])
        on_s = float(e["onset_s"])
        off_s = float(e["offset_s"])
        key = (k, on_s, off_s)
        q = p_map.get(key)
        if not q:
            raise ValueError(f"apply_post_d15_hinge_g05s2: missing or exhausted hinge key {key!r}.")
        new_off = float(q.pop(0))
        if not q:
            del p_map[key]
        if (not math.isfinite(new_off)) or (new_off > off_s + 1e-12):
            raise ValueError(
                f"apply_post_d15_hinge_g05s2: new_off={new_off!r} exceeds off_s={off_s!r} (or non-finite) for key {key!r}."
            )
        if new_off < off_s - 1e-12:
            lo_40 = round(on_s + 0.040, 4) if (on_s == round(on_s, 4) and off_s == round(off_s, 4)) else (on_s + 0.040)
            if new_off < lo_40 - 1e-9:
                raise ValueError(
                    f"apply_post_d15_hinge_g05s2: new_off={new_off!r} below min duration "
                    f"lo_40={lo_40!r} for key {key!r}."
                )
            new_off = max(lo_40, min(new_off, off_s))
        else:
            new_off = off_s
        ne = dict(e)
        ne["offset_s"] = float(new_off)
        out.append(ne)
    if p_map:
        raise ValueError(f"apply_post_d15_hinge_g05s2: {len(p_map)} unconsumed hinge key(s) remaining: {sorted(p_map)[:5]!r}.")
    return out


def eval_a1b_anov_am_cd_reject(
    kc: int,
    active_pre_admit: Set[int],
    is_harm_subset_fn: Any,
    h1_band: Mapping[int, int],
    p_fast: np.ndarray,
    cd_norm: np.ndarray,
    t: int,
    t_post_end: int,
    t_pre_lo: int,
    floor_hom: float,
) -> bool:
    """`S2-A1b` gated `B1` `async_nov` common-fate guard (`0` new constants: `1.58`, `0.25`).

    Returns `True` iff `kc` should be rejected as a phase-locked harmonic bloom of a rising
    active lower note at `+12/+19/+24` semitones. Reads `P_fast` directly with unconditional
    `t_post_end`/`t_pre_lo` (safe on non-`is_disc` frames where `p1_post_arr` is `0.0`).
    """
    if not active_pre_admit:
        return False
    if not bool(is_harm_subset_fn(kc, list(active_pre_admit))):
        return False
    par_rise = False
    for kp in active_pre_admit:
        if (kc - kp) not in (12, 19, 24):
            continue
        b1p = int(h1_band[kp])
        if b1p < 0:
            continue
        pp_post = float(np.mean(p_fast[t + 1 : t_post_end, b1p])) if (t + 1 < t_post_end) else float(p_fast[t, b1p])
        pp_pre = float(np.mean(p_fast[t_pre_lo:t, b1p])) if (t > t_pre_lo) else 0.0
        if pp_post >= 1.58 * max(pp_pre, floor_hom):
            par_rise = True
            break
    if not par_rise:
        return False
    b1c = int(h1_band[kc])
    if b1c < 0:
        return False
    n_t = int(cd_norm.shape[0])
    cd_h1_c = float(np.max(cd_norm[t : min(n_t, t + 2), b1c]))
    return bool(cd_h1_c < 0.25)


# =============================================================================
# 2. SINGLE-MATCH PATCHED COMPILERS (`wallach_s2`, `track_notes_s2`)
# =============================================================================
def _get_wallach_echo_veto_g05s2(par: Dict[str, Any]) -> Any:
    """Compile `_wallach_echo_veto_g05s2` once from frozen `g05_s1._COMPILED_WALLACH_SRC`.

    Applies `D-E077-3` unconditional monotonicity fix `prev["t_off_s"] = max(float(prev["t_off_s"]), float(t_s))`
    solely in the `A1b` post-close branch (`g05_s1:L689`), leaving `R1b(ii)` (`g04_s1:L316`) untouched.
    """
    global _COMPILED_WALLACH_S2, _COMPILED_WALLACH_S2_SRC
    if _COMPILED_WALLACH_S2 is not None:
        return _COMPILED_WALLACH_S2
    g04_s1 = par["g04_s1"]
    g05_s1 = par["g05_s1"]
    g05_s1._get_wallach_echo_veto_g05s1(g04_s1)
    src = str(g05_s1._COMPILED_WALLACH_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled wallach_echo_veto_g05s1 source.")

    src = _replace_once(
        src,
        "            prev[\"_a1b_chain_cnt\"] = int(prev[\"_a1b_chain_cnt\"]) + 1\n"
        "            prev[\"t_off_s\"] = t_s\n",
        "            prev[\"_a1b_chain_cnt\"] = int(prev[\"_a1b_chain_cnt\"]) + 1\n"
        "            prev[\"t_off_s\"] = max(float(prev[\"t_off_s\"]), float(t_s))\n",
        "w2_a1b_toff_max",
    )

    ns = dict(g04_s1.__dict__)
    exec(compile(src, "<wallach_echo_veto_g05s2>", "exec"), ns)
    _COMPILED_WALLACH_S2_SRC = src
    _COMPILED_WALLACH_S2 = ns["_wallach_echo_veto_g04s1"]
    return _COMPILED_WALLACH_S2


def _get_track_notes_g05s2(par: Dict[str, Any]) -> Any:
    """Compile `track_notes_g05s2` once on top of frozen `g05_s1._COMPILED_TRACK_SRC`."""
    global _COMPILED_TRACK_S2, _COMPILED_TRACK_S2_SRC
    if _COMPILED_TRACK_S2 is not None:
        return _COMPILED_TRACK_S2
    g04_s1 = par["g04_s1"]
    g04_s3 = par["g04_s3"]
    g05_s1 = par["g05_s1"]
    s3b_mod = par["s3b"]
    g05_s1._get_track_notes_g05s1(par)
    src = str(g05_s1._COMPILED_TRACK_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled track_notes_g05s1 source.")

    wallach_fn = _get_wallach_echo_veto_g05s2(par)
    anchor_fn = g05_s1._get_anchor_onset_10ms_g05s1(s3b_mod)

    # 1. Signature: add explicit s2_g05_cfg
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s1_cfg: Optional[Any] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s1_cfg: Optional[Any] = None,\n"
        "    s2_g05_cfg: Optional[Any] = None,\n) -> Any:\n",
        "t2_sig",
    )

    # 2. Local flags, `_h_segs` buffer, and `G05-S2` diagnostic counters
    src = _replace_once(
        src,
        "    diag['a3_merge_gap_ms'] = []\n",
        "    diag['a3_merge_gap_ms'] = []\n"
        "    _s2_anov_am_cd = bool(getattr(s2_g05_cfg, 'use_a1b_anov_am_cd', False))\n"
        "    _s2_a2_mode = str(getattr(s2_g05_cfg, 'use_a2_hinge_off', 'none'))\n"
        "    _s2_hinge_stage = str(getattr(s2_g05_cfg, 'hinge_stage', 'pre_d15'))\n"
        "    _s2_d1_dec = bool(getattr(s2_g05_cfg, 'use_d1_decouple', False))\n"
        "    if _s2_a2_mode == 'none' and _s2_hinge_stage == 'post_d15':\n"
        "        raise ValueError(\"hinge_stage='post_d15' is invalid when use_a2_hinge_off='none'.\")\n"
        "    if _s2_a2_mode != 'none' and _s2_hinge_stage == 'post_d15':\n"
        "        if return_frame_grid_100ms:\n"
        "            raise ValueError(\"return_grid=True is unsupported for hinge_stage='post_d15'; compute grid after apply_post_d15_hinge_g05s2.\")\n"
        "        diag['_post_d15_hinge_map'] = {}\n"
        "        diag['_post_d15_pending'] = True\n"
        "    _h_segs: Dict[int, List[Tuple[float, float, List[Tuple[int, float]]]]] = {}\n"
        "    diag['n_a1b_anov_am_cd_rej'] = 0\n"
        "    diag['n_a2_hinge_eval'] = 0\n"
        "    diag['n_a2_hinge_fire'] = 0\n"
        "    diag['n_a2_hinge_skip_len'] = 0\n"
        "    diag['n_a2_hinge_skip_drop'] = 0\n"
        "    diag['n_a2_hinge_skip_slope'] = 0\n"
        "    diag['n_a2_hinge_skip_fit'] = 0\n"
        "    diag['n_a2_hinge_segs_matched'] = 0\n"
        "    diag['a2_hinge_shift_ms'] = []\n"
        "    diag['n_d1_decouple_prev_s'] = 0\n"
        "    diag['n_d1_decouple_rem_res'] = 0\n"
        "    diag['n_d2_skip_s7b_rej'] = 0\n",
        "t2_diag",
    )

    # 3. `S2-A2` unclipped `h_raw` capture (admit, Step 5B restrike, Step 4 update, _close_note)
    src = _replace_once(
        src,
        "            \"p_fast_hist_db\": [(t, 0.0)],\n"
        "            \"h_hist_db\": [(t, 0.0)],\n",
        "            \"p_fast_hist_db\": [(t, 0.0)],\n"
        "            \"h_hist_db\": [(t, 0.0)],\n"
        "            \"h_raw\": [(int(t), float(max(h_est, fl2)))] if (_s2_a2_mode != 'none') else [],\n",
        "t2_admit_hraw",
    )
    src = _replace_once(
        src,
        "                \"p_fast_hist_db\": [(t, 0.0)],\n"
        "                \"h_hist_db\": [(t, 0.0)],\n",
        "                \"p_fast_hist_db\": [(t, 0.0)],\n"
        "                \"h_hist_db\": [(t, 0.0)],\n"
        "                \"h_raw\": [(int(t), float(max(h_sep, fl2)))] if (_s2_a2_mode != 'none') else [],\n",
        "t2_s5b_hraw",
    )
    src = _replace_once(
        src,
        "                st[\"h_hist_db\"].append((t, h_rel_db))\n",
        "                st[\"h_hist_db\"].append((t, h_rel_db))\n"
        "                if _s2_a2_mode != 'none':\n"
        "                    st[\"h_raw\"].append((int(t), float(h_now)))\n",
        "t2_s4_hraw",
    )
    src = _replace_once(
        src,
        "        finished_events.append({\n"
        "            \"pitch_midi\": k,\n"
        "            \"onset_s\": t_on_s,\n"
        "            \"offset_s\": off_clamped,\n"
        "            \"_pol6\": st[\"pol6\"],\n"
        "            \"_aspec\": st[\"aspec\"],\n"
        "        })\n",
        "        finished_events.append({\n"
        "            \"pitch_midi\": k,\n"
        "            \"onset_s\": t_on_s,\n"
        "            \"offset_s\": off_clamped,\n"
        "            \"_pol6\": st[\"pol6\"],\n"
        "            \"_aspec\": st[\"aspec\"],\n"
        "        })\n"
        "        if _s2_a2_mode != 'none':\n"
        "            _h_segs.setdefault(k, []).append((t_on_s, off_clamped, st.get(\"h_raw\", [])))\n",
        "t2_close_hseg",
    )

    # 4. Per-frame unconditional init of `_d1_trig`, `anov_am_cd_rej`, `wallach_rej_7b`
    src = _replace_once(
        src,
        "        just_closed: Set[int] = set()\n",
        "        just_closed: Set[int] = set()\n"
        "        _d1_trig = False\n"
        "        anov_am_cd_rej: Set[int] = set()\n"
        "        wallach_rej_7b: Set[int] = set()\n",
        "t2_loop_init",
    )

    # 5. `S2-A1b` gated `B1` `async_nov` `am_cd` guard strictly BEFORE `s_new_7b`
    src = _replace_once(
        src,
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "        if _s2_anov_am_cd and (fit_loc is not None) and (t > first_act):\n"
        "            for _kc in sorted(S_solved):\n"
        "                if (_kc not in active_pre_admit) and (_kc not in just_closed) and (_kc in async_nov) and (_kc not in b2_eligible):\n"
        "                    if _eval_a1b_anov_am_cd_reject(_kc, active_pre_admit, _is_harmonic_subset_r234, h1_band, P_fast, cd_norm, t, t_post_end, t_pre_lo, floor_hom):\n"
        "                        anov_am_cd_rej.add(_kc)\n"
        "                        diag['n_a1b_anov_am_cd_rej'] += 1\n"
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and (ko not in anov_am_cd_rej) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "t2_s7b_anov_guard",
    )
    src = _replace_once(
        src,
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible):\n"
        "                    continue\n",
        "                if ((t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible)) or (k_new in anov_am_cd_rej):\n"
        "                    continue\n",
        "t2_s7b_anov_skip",
    )

    # 6. Record `wallach_rej_7b` in Step 7b so Step 8 / D2 cannot double-increment Wallach on the same `(k, t)`
    src = _replace_once(
        src,
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag, use_a1b_tail_veto=_s1_a1b,\n"
        "                ):\n"
        "                    continue\n",
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag, use_a1b_tail_veto=_s1_a1b,\n"
        "                ):\n"
        "                    wallach_rej_7b.add(k_new)\n"
        "                    continue\n",
        "t2_s7b_wallach_rec",
    )

    # 7. `S2-A3` decouple `prev_S_solved` update & all 4 Step 8 `S_solved` sites + D2 re-entry guard (`D-E077-3`)
    src = _replace_once(
        src,
        "            prev_S_solved = set(S_solved)\n",
        "            if _s2_d1_dec and _d1_trig:\n"
        "                diag['n_d1_decouple_prev_s'] += 1\n"
        "            else:\n"
        "                prev_S_solved = set(S_solved)\n",
        "t2_d1_prev_s",
    )
    src = _replace_once(
        src,
        "        rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}\n",
        "        if _s2_d1_dec and _d1_trig:\n"
        "            _rr_base = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in anov_am_cd_rej) and (k not in wallach_rej_7b)}\n"
        "            _rr_kept = sum(1 for k in _rr_base if k in S_solved)\n"
        "            if _rr_kept:\n"
        "                diag['n_d1_decouple_rem_res'] += _rr_kept\n"
        "            rem_res = _rr_base\n"
        "        else:\n"
        "            rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}\n",
        "t2_d1_rem_res",
    )
    src = _replace_once(
        src,
        "                blocked_s = False\n"
        "                for ks in S_solved:\n",
        "                blocked_s = False\n"
        "                _s_guard_8 = [ks for ks in S_solved if (not (_s2_d1_dec and _d1_trig)) or (ks in active)]\n"
        "                for ks in _s_guard_8:\n",
        "t2_d1_s8_guard",
    )
    src = _replace_once(
        src,
        "                    if fit_loc is not None:\n"
        "                        for ks in S_solved:\n",
        "                    if fit_loc is not None:\n"
        "                        for ks in S_solved:\n"
        "                            if (_s2_d1_dec and _d1_trig) and (ks not in active):\n"
        "                                continue\n",
        "t2_d1_s8_pp",
    )
    src = _replace_once(
        src,
        "                    union_ref = set(active.keys()) | set(S_solved)\n",
        "                    union_ref = set(active.keys()) if (_s2_d1_dec and _d1_trig) else (set(active.keys()) | set(S_solved))\n",
        "t2_d1_s8_union",
    )
    src = _replace_once(
        src,
        "                        _ref_s8 = active_s8_pre | set(S_solved)\n",
        "                        _ref_s8 = active_s8_pre if (_s2_d1_dec and _d1_trig) else (active_s8_pre | set(S_solved))\n",
        "t2_d2_ref_s8",
    )
    src = _replace_once(
        src,
        "                            if (_kr8 in rem_res) or (_kr8 in active_s8_pre) or (_kr8 in just_closed) or (_kr8 >= 97):\n"
        "                                continue\n",
        "                            if (_kr8 in wallach_rej_7b) or (_kr8 in anov_am_cd_rej):\n"
        "                                diag['n_d2_skip_s7b_rej'] += 1\n"
        "                                continue\n"
        "                            if (_kr8 in rem_res) or (_kr8 in active_s8_pre) or (_kr8 in just_closed) or (_kr8 >= 97):\n"
        "                                continue\n",
        "t2_d2_skip_s7b_rej",
    )

    # 8. `S2-A2` post-`A3`, pre-`assign_tracks_s3b` `Hinge-Off` offset refinement
    src = _replace_once(
        src,
        "    tracked = assign_tracks_s3b(finished_events)\n",
        "    if (_s2_a2_mode != 'none') and finished_events:\n"
        "        if _s2_hinge_stage == 'post_d15':\n"
        "            _fe_copy = [dict(_ev) for _ev in finished_events]\n"
        "            _h_st = _refine_offsets_hinge_g05s2(_fe_copy, _h_segs, times, fl2, _s2_a2_mode)\n"
        "            for _hk, _hv in _h_st.items():\n"
        "                diag[_hk] = _hv\n"
            "            _p_map: Dict[Tuple[int, float, float], List[float]] = {}\n"
            "            for _eo, _er in zip(finished_events, _fe_copy):\n"
            "                _ro_on = round(float(_eo['onset_s']), 4)\n"
            "                _ro_off = round(float(_eo['offset_s']), 4)\n"
            "                _ro_new = round(float(_er['offset_s']), 4)\n"
            "                if _ro_new < _ro_off - 1e-12:\n"
            "                    _ro_new = max(round(_ro_on + 0.040, 4), min(_ro_new, _ro_off))\n"
            "                else:\n"
            "                    _ro_new = _ro_off\n"
            "                _pk = (int(_eo['pitch_midi']), _ro_on, _ro_off)\n"
            "                _p_map.setdefault(_pk, []).append(_ro_new)\n"
        "            diag['_post_d15_hinge_map'] = _p_map\n"
        "            diag['_post_d15_pending'] = True\n"
        "        else:\n"
        "            _h_st = _refine_offsets_hinge_g05s2(finished_events, _h_segs, times, fl2, _s2_a2_mode)\n"
        "            for _hk, _hv in _h_st.items():\n"
        "                diag[_hk] = _hv\n"
        "    tracked = assign_tracks_s3b(finished_events)\n",
        "t2_post_a3_hinge",
    )

    ns = dict(g04_s1.__dict__)
    ns["_is_flanked_12"] = g04_s3.is_flanked_12
    ns["_eval_b2_cand"] = g04_s3.eval_b2_candidate
    ns["_eval_d2_cand"] = g04_s3.eval_d2_candidate
    ns["_wallach_echo_veto_g04s1"] = wallach_fn
    ns["_anchor_onset_10ms_g05s1"] = anchor_fn
    ns["_eval_a1a_innovation"] = g05_s1.eval_a1a_innovation
    ns["_estimate_a2a_h1_onset"] = g05_s1.estimate_a2a_h1_onset
    ns["_bridge_same_pitch_gaps_g05s1"] = g05_s1.bridge_same_pitch_gaps_g05s1
    ns["_eval_a1b_anov_am_cd_reject"] = eval_a1b_anov_am_cd_reject
    ns["_refine_offsets_hinge_g05s2"] = refine_offsets_hinge_g05s2
    exec(compile(src, "<track_notes_g05s2>", "exec"), ns)
    _COMPILED_TRACK_S2_SRC = src
    _COMPILED_TRACK_S2 = ns["track_notes_g04s1"]
    return _COMPILED_TRACK_S2


# =============================================================================
# 3. PUBLIC ENTRYPOINT (`run_g05s2_track`)
# =============================================================================
def run_g05s2_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    s2_cfg: Any,
    s3b_cfg: Any,
    g4_cfg: Any,
    s3_cfg: Any,
    s1_cfg: Any,
    s2_g05_cfg: Optional[G05S2Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop `G05-S2` tracker with mandatory sextuple caller guard & fresh `s3a_cache`.

    Always defaults to `proxy_cache=None` so blind callers cannot inadvertently enable caching.
    Runs the compiled `track_notes_g05s2` even when all `S2` flags are off so `s2_0_s1_parity`
    exercises the exact compiled code path.
    """
    par = parents or load_parents(verify_sha=True)
    validate_sextuple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, s3_cfg, s1_cfg, s2_g05_cfg, par)
    assert s2_g05_cfg is not None
    if s2_g05_cfg.hinge_stage == "post_d15" and bool(return_grid):
        raise ValueError("return_grid=True is unsupported for hinge_stage='post_d15'; compute grid after apply_post_d15_hinge_g05s2.")
    g03_s2 = par["g03_s2"]
    g04_s3 = par["g04_s3"]
    g03_s2.assert_cal_compatible(cal, require_g03=True)

    fe = fe_in if fe_in is not None else par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=int(s2_cfg.max_poly))
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}
    proxy = g04_s3.S3aProxyG04S3(
        s3_par, s2_cfg=s2_cfg, f3_cfg=f3_cfg, s3_cfg=s3_cfg,
        nmf_model=None, causal_builder=None, proxy_cache=proxy_cache,
    )
    call_parents = {"b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"], "s3a": proxy, "s3b": par["s3b"]}
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}

    tr_fn = _get_track_notes_g05s2(par)
    ev_raw, grid_100, tr_diag = tr_fn(
        wav, bank, cal, cfg=s3b_cfg, return_frame_grid_100ms=bool(return_grid),
        parents=call_parents, fe_in=fe, fe10_in=fe10_in,
        s3a_cache=fresh_cache, return_diagnostics=True,
        g4_cfg=g4_cfg, s3_cfg=s3_cfg, s1_cfg=s1_cfg, s2_g05_cfg=s2_g05_cfg,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "s2_cfg": dataclasses.asdict(s2_cfg),
        "g4_cfg": dataclasses.asdict(g4_cfg),
        "s3_cfg": dataclasses.asdict(s3_cfg),
        "s1_cfg": dataclasses.asdict(s1_cfg),
        "s2_g05_cfg": dataclasses.asdict(s2_g05_cfg),
        "causality": s2_g05_cfg.causality_tag(s1_cfg, s3_cfg),
        "proxy_cache_sig": list(proxy_cache_sig(s3_cfg)),
        "pins": list(PIN_IDS),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    return events, grid_100, diag


# =============================================================================
# 4. DETERMINISTIC SELFTEST (`>= 28` TESTS, `0` REAL AUDIO, `0` BLIND ACCESS)
# =============================================================================
def _max_ev_diff(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Tuple[bool, float]:
    sa = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in a)
    sb = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in b)
    if len(sa) != len(sb):
        return False, float("inf")
    md = 0.0
    for (pa, oa, fa), (pb, ob, fb) in zip(sa, sb):
        if pa != pb:
            return False, float("inf")
        md = max(md, abs(oa - ob), abs(fa - fb))
    return True, md


def _db_curve_to_h(db: np.ndarray, scale: float = 1.0, fl2: float = 1e-12) -> np.ndarray:
    return (scale * scale) * np.maximum(np.power(10.0, db / 10.0) - fl2, 0.0)


def run_selftest() -> int:
    """Run deterministic `G05-S2` self-test suite (`45` checks, `0` real audio, `0` blind access)."""
    assert __debug__, "Selftest MUST NOT run with -O!"
    t0_all = time.perf_counter()
    results: List[Tuple[int, str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        idx = len(results) + 1
        results.append((idx, name, bool(ok), detail))
        print(f"  [{idx:02d}] {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""), flush=True)

    br = Path(__file__).resolve().parents[2]
    self_p = Path(__file__).resolve()
    raw_src = self_p.read_text(encoding="utf-8")

    # 01. AST pure import
    tree = ast.parse(raw_src)
    top_e = [
        n.lineno for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    chk("ast_top_expr_empty", top_e == [], f"top={top_e}")

    # 02. Zero raw private-dir literal & allow_pickle=False
    priv_lit = "custodian_" + "private"
    bad_pk = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg == "allow_pickle"
        and not (isinstance(n.value, ast.Constant) and n.value.value is False)
    ]
    chk("no_priv_literal_and_pickle_false", (priv_lit not in raw_src) and (bad_pk == []), f"bad_pk={bad_pk}")

    # 03. Default proxy_cache=None
    sig_run = inspect.signature(run_g05s2_track)
    chk("proxy_cache_default_none", sig_run.parameters["proxy_cache"].default is None, f"default={sig_run.parameters['proxy_cache'].default}")

    # 04. LF-only check
    chk("lf_only_cr0", b"\r" not in self_p.read_bytes(), "cr=0")

    # 05. Audit hook negative tests (incl. g01/blind_)
    hk = _make_audit_hook("TEST")
    bad_paths = [
        f"x/{priv_lit}/a.json",
        "x/g01/blind_eval/a.json",
        "x/g01/blind_xyz/a.json",
        "x/tier_a_blind_v5/m.json",
        "x/tier_b_blind_v4/m.json",
        "x/expansion_bank/foo.wav",
        "x/seal_private.json",
        "x/general_separator_bank/bar.wav",
        "x/blind_eval_g05_v5/r.json",
    ]
    hk_ok = True
    for bp in bad_paths:
        try:
            hk("open", (bp, "r"))
            hk_ok = False
        except PermissionError:
            pass
    chk("audit_hook_blocks_forbidden", hk_ok, f"blocked={len(bad_paths)}")
    install_blind_guard("G05_S2_SELFTEST")

    # 06. All 11/11 frozen observer SHAs + protocol SHA + addendum SHA
    proto_ok = sha256_file(br / PROTOCOL_V11_REL) == PROTOCOL_V11_SHA
    add_ok = sha256_file(br / ADDENDUM_V10_REL) == ADDENDUM_V10_SHA
    par = load_parents(verify_sha=True, branch_dir=br)
    chk("frozen_11_and_protocol_sha", proto_ok and add_ok and ("g05_s1" in par) and len(FROZEN_11_PATHS) == 11, f"proto={proto_ok}, add={add_ok}")

    # 07. G05S2Config validation
    cfg_ok = True
    for bad_kw in (
        {"use_a1b_anov_am_cd": 1},
        {"use_d1_decouple": "yes"},
        {"use_a2_hinge_off": "loose"},
        {"use_a2_hinge_off": True},
        {"hinge_stage": "mid"},
        {"hinge_stage": 123},
        {"use_a2_hinge_off": "none", "hinge_stage": "post_d15"},
    ):
        try:
            G05S2Config(**bad_kw)  # type: ignore[arg-type]
            cfg_ok = False
        except (TypeError, ValueError):
            pass
    chk("g05s2_config_validation", cfg_ok, "7 invalid rejected")

    # 08. Sextuple caller guard (None, wrong types, extra-field drift, hybrid_top_k, d1_decouple dep)
    s3b_w, g4_c, s2_c, s3_c, s1_w = make_s2_base_cfgs(par)
    c0 = G05S2Config()
    validate_sextuple_caller_guard(s3b_w, g4_c, s2_c, s3_c, s1_w, c0, par)
    sg_ok = True
    bad_cases = [
        (None, g4_c, s2_c, s3_c, s1_w, c0),
        (s3b_w, g4_c, s2_c, s3_c, s1_w, None),
        (dataclasses.replace(s3b_w, use_fp1_trem_oct=False), g4_c, s2_c, s3_c, s1_w, c0),
        (s3b_w, dataclasses.replace(g4_c, r3a_rise_fac=1.2), s2_c, s3_c, s1_w, c0),
        (s3b_w, dataclasses.replace(g4_c, use_r3_swell=True), s2_c, s3_c, s1_w, c0),
        (s3b_w, g4_c, dataclasses.replace(s2_c, n_iter=30), s3_c, s1_w, c0),
        (s3b_w, g4_c, s2_c, dataclasses.replace(s3_c, hybrid_top_k=8), s1_w, c0),
        (s3b_w, g4_c, s2_c, dataclasses.replace(s3_c, extra_mode="raw0"), s1_w, c0),
        (s3b_w, g4_c, s2_c, dataclasses.replace(s3_c, causal_dict=True), s1_w, c0),
        (s3b_w, g4_c, s2_c, s3_c, dataclasses.replace(s1_w, use_a1a_innov=True), c0),
        (s3b_w, g4_c, s2_c, s3_c, s1_w, G05S2Config(use_d1_decouple=True)),
        (s3b_w, g4_c, s2_c, dataclasses.replace(s3_c, use_b2_s7b_admit=False), s1_w, c0),
        (dataclasses.replace(s3b_w, use_fp1_trem_oct=1), g4_c, s2_c, s3_c, s1_w, c0),  # type: ignore[arg-type]
        (s3b_w, g4_c, s2_c, dataclasses.replace(s3_c, use_b2_s7b_admit=1), s1_w, c0),  # type: ignore[arg-type]
    ]
    c_bypass = G05S2Config()
    object.__setattr__(c_bypass, "hinge_stage", "post_d15")
    bad_cases.append((s3b_w, g4_c, s2_c, s3_c, s1_w, c_bypass))
    for bc in bad_cases:
        try:
            validate_sextuple_caller_guard(*bc, par)
            sg_ok = False
        except (ValueError, TypeError):
            pass
    # Allowed toggles pass
    s3_all_ok = dataclasses.replace(s3_c, use_b2_am_cd=True, use_d1_res_fullmix=True, use_d2_s8_flank_rescue=True)
    validate_sextuple_caller_guard(s3b_w, g4_c, s2_c, s3_all_ok, s1_w, G05S2Config(True, "strict", True), par)
    validate_sextuple_caller_guard(s3b_w, g4_c, s2_c, s3_all_ok, s1_w, G05S2Config(False, "mod", False, "post_d15"), par)
    chk("sextuple_caller_guard", sg_ok, f"rejected={len(bad_cases)}, allowed=OK")

    # 09. Wallach unconditional max(prev["t_off_s"], t_s) unit test
    w_fn = _get_wallach_echo_veto_g05s2(par)
    pol0 = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    w_h = np.ones(6, dtype=np.float64) / 6.0
    lt = {60: {"t_s": 0.50, "t_off_s": 1.04, "tot": 10.0, "hi_ratio": 0.5, "pol6": pol0.copy(), "orig_ch": 0, "orig_lr": (5.0, 5.0), "w_h6": w_h, "h1_peak": 10.0, "_note_orig_t_off_s": 1.04}}
    dg_w: Dict[str, Any] = {}
    vetoed = w_fn(
        60, 1.02, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt, 1e-12, par["b1"]._cos_dist,
        is_active_restrike=False, p_h1_post=0.50, p_h1_pre=1.00, diag_out=dg_w, use_a1b_tail_veto=True,
    )
    chk("wallach_a1b_toff_max_monotonic", bool(vetoed) and abs(lt[60]["t_off_s"] - 1.04) < 1e-12 and dg_w.get("n_a1b_tail_veto_post") == 1, f"vetoed={vetoed}, toff={lt[60]['t_off_s']}")

    # 10. Compiled source checks for all S2-A3 Step 8 guards & D2 exclusion
    tr_fn = _get_track_notes_g05s2(par)
    chk(
        "compiled_s2_patches_present",
        callable(tr_fn)
        and ("_s_guard_8 =" in _COMPILED_TRACK_S2_SRC)
        and ("if (_s2_d1_dec and _d1_trig) and (ks not in active):" in _COMPILED_TRACK_S2_SRC)
        and ("union_ref = set(active.keys()) if (_s2_d1_dec and _d1_trig)" in _COMPILED_TRACK_S2_SRC)
        and ("_ref_s8 = active_s8_pre if (_s2_d1_dec and _d1_trig)" in _COMPILED_TRACK_S2_SRC)
        and ("if (_kr8 in wallach_rej_7b) or (_kr8 in anov_am_cd_rej):" in _COMPILED_TRACK_S2_SRC)
        and ("_refine_offsets_hinge_g05s2" in _COMPILED_TRACK_S2_SRC)
        and ("_s2_hinge_stage" in _COMPILED_TRACK_S2_SRC)
        and ("diag['_post_d15_hinge_map'] = {}" in _COMPILED_TRACK_S2_SRC)
        and ("diag['_post_d15_pending'] = True" in _COMPILED_TRACK_S2_SRC),
        f"src_len={len(_COMPILED_TRACK_S2_SRC)}",
    )

    # 11-20. Hinge-Off synthetic envelope physics tests
    fl2 = 1e-12
    # 11. Flat hold + exponential release (tau_rel=0.40s -> -0.434 dB/hop) -> exact j=40
    tf = np.arange(80, dtype=np.int64)
    db_flat = np.where(tf <= 40, 0.0, -0.43429448 * (tf - 40))
    tk_s, st_s, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_flat, 1.0, fl2), fl2, "strict")
    tk_m, st_m, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_flat, 1.0, fl2), fl2, "mod")
    chk("hinge_flat_exp_exact_j40", st_s == "fire" and tk_s == 40 and st_m == "fire" and tk_m == 40, f"s={(st_s, tk_s)}, m={(st_m, tk_m)}")

    # 12. Pure single-exponential pluck -> both skip_fit
    db_pl = -1.0 * tf
    _, st_ps, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_pl, 1.0, fl2), fl2, "strict")
    _, st_pm, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_pl, 1.0, fl2), fl2, "mod")
    chk("hinge_single_exp_pluck_skips", st_ps == "skip_fit" and st_pm == "skip_fit", f"s={st_ps}, m={st_pm}")

    # 13. Decaying piano sustain (-0.35 / -1.50 dB/hop) -> strict skips, mod fires exact j=25
    tf50 = np.arange(50, dtype=np.int64)
    db_rh = np.where(tf50 <= 25, -0.35 * tf50, -0.35 * 25 - 1.50 * (tf50 - 25))
    _, st_rs, _ = fit_hinge_release_knot(tf50, _db_curve_to_h(db_rh, 1.0, fl2), fl2, "strict")
    tk_rm, st_rm, _ = fit_hinge_release_knot(tf50, _db_curve_to_h(db_rh, 1.0, fl2), fl2, "mod")
    chk("hinge_decaying_sustain_strict_vs_mod", st_rs == "skip_slope" and st_rm == "fire" and tk_rm == 25, f"s={st_rs}, m={(st_rm, tk_rm)}")

    # 14. Non-nested slow release (-0.32 dB/hop) -> strict fires, mod skips (max_s2=-0.35)
    db_sl = np.where(tf <= 30, 0.0, -0.32 * (tf - 30))
    tk_ss, st_ss, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_sl, 1.0, fl2), fl2, "strict")
    _, st_sm, _ = fit_hinge_release_knot(tf, _db_curve_to_h(db_sl, 1.0, fl2), fl2, "mod")
    chk("hinge_nonnested_slow_rel", st_ss == "fire" and tk_ss == 30 and st_sm == "skip_slope", f"s={(st_ss, tk_ss)}, m={st_sm}")

    # 15. 3-regime sustain -> fast release -> long flat reverb floor -> conservative skip_slope
    tf60 = np.arange(60, dtype=np.int64)
    db_3r = np.where(tf60 <= 15, 0.0, np.maximum(-18.0, -1.8 * (tf60 - 15)))
    _, st_3s, _ = fit_hinge_release_knot(tf60, _db_curve_to_h(db_3r, 1.0, fl2), fl2, "strict")
    _, st_3m, _ = fit_hinge_release_knot(tf60, _db_curve_to_h(db_3r, 1.0, fl2), fl2, "mod")
    chk("hinge_3regime_long_floor_skips", st_3s == "skip_slope" and st_3m == "skip_slope", f"s={st_3s}, m={st_3m}")

    # 16. Short curve n=7 & post-peak m=5 -> skip_len
    _, st_n7, _ = fit_hinge_release_knot(np.arange(7, dtype=np.int64), np.ones(7), fl2, "strict")
    db_pk = np.array([-20, -15, -10, -5, 0, -2, -4, -6, -8], dtype=np.float64)
    _, st_m5, _ = fit_hinge_release_knot(np.arange(9, dtype=np.int64), _db_curve_to_h(db_pk, 1.0, fl2), fl2, "strict")
    chk("hinge_short_len_and_postpk_skip", st_n7 == "skip_len" and st_m5 == "skip_len", f"n7={st_n7}, m5={st_m5}")

    # 17. Exact degree-0 gain invariance of Hinge-Off (0.01x vs 100.0x)
    h_lo = _db_curve_to_h(db_flat, 0.01, fl2)
    h_hi = _db_curve_to_h(db_flat, 100.0, fl2)
    tk_lo, st_lo, _ = fit_hinge_release_knot(tf, h_lo, fl2 * (0.01 ** 2), "strict")
    tk_hi, st_hi, _ = fit_hinge_release_knot(tf, h_hi, fl2 * (100.0 ** 2), "strict")
    chk("hinge_degree0_gain_inv", st_lo == st_hi == "fire" and tk_lo == tk_hi == 40, f"lo={(st_lo, tk_lo)}, hi={(st_hi, tk_hi)}")

    # 18. A2a-backtracked + A3-merged `_h_segs` alignment + max_bt_s clamp (`D-E077-3` / `S2-G6`)
    times_syn = 0.01 + 0.02 * np.arange(120, dtype=np.float64)
    # Segment 1 admitted at frame 10 (0.21s), A2a backtracked to 0.13s, closed at 0.51s (frame 25)
    # Segment 2 after 80 ms A3 gap, admitted at frame 29 (0.59s), closed at 1.61s (frame 80), knee at frame 35 (0.71s)
    # Note off_s - tk_s = 1.61 - 0.71 = 0.90s > strict max_bt_s=0.70s -> clamped to 0.91s; mod max_bt_s=0.90s -> 0.71s!
    seg1_pts = [(f, float(_db_curve_to_h(np.array([0.0]), 1.0, fl2)[0])) for f in range(10, 26)]
    seg2_pts = [(f, float(_db_curve_to_h(np.array([0.0 if f <= 35 else -0.8 * (f - 35)]), 1.0, fl2)[0])) for f in range(29, 81)]
    h_segs = {60: [(0.13, 0.51, seg1_pts), (0.59, 1.61, seg2_pts)]}
    evs_s = [{"pitch_midi": 60, "onset_s": 0.13, "offset_s": 1.61}]
    evs_m = [{"pitch_midi": 60, "onset_s": 0.13, "offset_s": 1.61}]
    hs_s = refine_offsets_hinge_g05s2(evs_s, h_segs, times_syn, fl2, "strict")
    hs_m = refine_offsets_hinge_g05s2(evs_m, h_segs, times_syn, fl2, "mod")
    ok_align = (
        hs_s["n_a2_hinge_eval"] == 1 and hs_s["n_a2_hinge_segs_matched"] == 2 and hs_s["n_a2_hinge_fire"] == 1
        and abs(evs_s[0]["offset_s"] - 0.91) < 1e-9
        and hs_m["n_a2_hinge_fire"] == 1 and abs(evs_m[0]["offset_s"] - 0.71) < 1e-9
    )
    chk("hinge_a2a_a3_merged_hsegs_and_clamp", ok_align, f"off_s={evs_s[0]['offset_s']:.3f}, off_m={evs_m[0]['offset_s']:.3f}, segs={hs_s['n_a2_hinge_segs_matched']}")

    # 19. Min duration 40 ms guard & monotone shrink (never extends)
    evs_sh = [{"pitch_midi": 60, "onset_s": 0.20, "offset_s": 0.23}]
    hs_sh = refine_offsets_hinge_g05s2(evs_sh, {60: [(0.20, 0.23, seg1_pts)]}, times_syn, fl2, "strict")
    chk("hinge_min_dur_no_extend", hs_sh["n_a2_hinge_skip_len"] == 1 and evs_sh[0]["offset_s"] == 0.23, f"off={evs_sh[0]['offset_s']}")

    # 20. S2-A1b unit tests: rising parent + low cd -> reject; steady parent -> accept; high cd -> accept; non-harmonic -> accept
    h1b = {k: k for k in range(21, 109)}
    pf = np.full((10, 120), 1.0, dtype=np.float64)
    pf[6:9, 48] = 2.0  # parent 48 rises 2.0x >= 1.58x
    pf[6:9, 51] = 1.1  # parent 51 steady 1.1x < 1.58x
    cd = np.full((10, 120), 0.10, dtype=np.float64)
    cd[5:7, 67] = 0.40  # +19 has crisp independent phase jump
    ihs = par["b1"]._is_harmonic_subset_r234
    r_rej = eval_a1b_anov_am_cd_reject(60, {48}, ihs, h1b, pf, cd, 5, 9, 2, 1e-12)
    r_std = eval_a1b_anov_am_cd_reject(63, {51}, ihs, h1b, pf, cd, 5, 9, 2, 1e-12)
    r_cd = eval_a1b_anov_am_cd_reject(67, {48}, ihs, h1b, pf, cd, 5, 9, 2, 1e-12)
    r_nh = eval_a1b_anov_am_cd_reject(55, {48}, ihs, h1b, pf, cd, 5, 9, 2, 1e-12)
    chk("s2_a1b_anov_am_cd_cases", r_rej and (not r_std) and (not r_cd) and (not r_nh), f"rej={r_rej}, std={r_std}, cd={r_cd}, nh={r_nh}")

    # 21. S2-A3 Step 8 self-block & D2 isolation logic test (verifies L2478/L2539/L2546/L1165/L1170 semantics)
    # Build minimal synthetic state mirroring Step 8 on a `_d1_trig` frame
    S_solved = [48, 60, 72]
    active = {48: "admitted_in_7b"}  # 60 rejected by L2448, 72 rejected by Wallach
    res_cand = {60, 64, 72}
    anov_rej = {67}
    wall_rej = {72}
    rr_base = {k for k in res_cand if (k not in active) and (k not in anov_rej) and (k not in wall_rej)}
    s_guard_8 = [ks for ks in S_solved if ks in active]
    pp_keys = {ks for ks in S_solved if ks in active}
    union_ref = set(active.keys())
    ref_s8 = set(active.keys())
    d2_cands = [kr for kr in (60, 64, 67, 72, 76) if (kr not in wall_rej) and (kr not in anov_rej) and (kr not in rr_base) and (kr not in active)]
    chk(
        "s2_a3_step8_d2_isolation_semantics",
        rr_base == {60, 64} and s_guard_8 == [48] and pp_keys == {48} and union_ref == {48} and ref_s8 == {48} and d2_cands == [76],
        f"rr={rr_base}, g8={s_guard_8}, d2={d2_cands}",
    )

    # Build zero-shot 48 kHz calibration once for end-to-end synthetic checks
    cl_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}
    cals_g3 = par["g03_s2"].build_calibrations(cl_par)
    bank48 = cals_g3["bank48"]
    cal48 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals_g3["cal48"], parents=cl_par))
    wav = par["g05_s1"]._make_synth_env(
        48000, 1.50,
        [
            (48, 0.10, 1.00, -0.4, 0.25, 0.008, 0.18),
            (60, 0.36, 1.25, +0.3, 0.20, 0.060, 0.22),
            (55, 0.68, 1.38, -0.1, 0.18, 0.010, 0.15),
        ],
        par["b1"],
    )
    fe = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
    fe10 = par["s3b"].extract_10ms_stereo_front_end(bank48, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)

    # 22. End-to-end exact 0.0 parity: s2_0 vs frozen g05_s1.run_g05s1_track(s1_winner)
    s1_par = {k: par[k] for k in par if k != "g05_s1"}
    ev_s1w, _, _ = par["g05_s1"].run_g05s1_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, parents=s1_par, fe_in=fe, fe10_in=fe10, return_grid=False)
    ev_s20, _, dg_s20 = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c0, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
    p_eq, p_md = _max_ev_diff(ev_s1w, ev_s20)
    chk("e2e_s20_vs_frozen_s1w_parity", p_eq and (p_md == 0.0) and (ev_s1w == ev_s20), f"n={len(ev_s1w)}/{len(ev_s20)}, md={p_md:.2e}")

    # 23. End-to-end Hinge-Off onset invariance & monotone shrink & eval count == len(ev)
    ev_hs, _, dg_hs = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, G05S2Config(use_a2_hinge_off="strict"), parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
    on_same = (len(ev_hs) == len(ev_s20)) and all(
        int(a["pitch_midi"]) == int(b["pitch_midi"])
        and float(a["onset_s"]) == float(b["onset_s"])
        and float(a["offset_s"]) <= float(b["offset_s"]) + 1e-12
        and (float(a["offset_s"]) - float(a["onset_s"])) >= 0.040 - 1e-12
        for a, b in zip(ev_hs, ev_s20)
    )
    chk(
        "e2e_hinge_onset_inv_and_eval_cnt",
        on_same and int(dg_hs["tracker"]["n_a2_hinge_eval"]) == len(ev_hs),
        f"n={len(ev_hs)}, eval={dg_hs['tracker']['n_a2_hinge_eval']}, fire={dg_hs['tracker']['n_a2_hinge_fire']}",
    )

    # 24. End-to-end scale invariance (0.25x vs 4.0x) on combined A1+A2b+A3c
    c_comb = G05S2Config(use_a1b_anov_am_cd=True, use_a2_hinge_off="mod", use_d1_decouple=True)
    ev_lo, _, _ = run_g05s2_track(wav * 0.25, bank48, cal48, s2_c, s3b_w, g4_c, s3_all_ok, s1_w, c_comb, parents=par, return_grid=False)
    ev_hi, _, _ = run_g05s2_track(wav * 4.0, bank48, cal48, s2_c, s3b_w, g4_c, s3_all_ok, s1_w, c_comb, parents=par, return_grid=False)
    sc_eq, sc_md = _max_ev_diff(ev_lo, ev_hi)
    chk("e2e_scale_inv_combined", sc_eq and (sc_md <= 1e-12), f"n={len(ev_lo)}/{len(ev_hi)}, md={sc_md:.2e}")

    # 25-31. End-to-end L<->R swap equivariance across all S2 factors + combined
    wav_sw = np.ascontiguousarray(wav[:, ::-1])
    fe_sw = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav_sw, hop_s=0.020)
    fe10_sw = par["s3b"].extract_10ms_stereo_front_end(bank48, wav_sw, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    swap_cases = [
        ("a1a", dataclasses.replace(s3_c, use_b2_am_cd=True), c0),
        ("a1b", s3_c, G05S2Config(use_a1b_anov_am_cd=True)),
        ("a2a", s3_c, G05S2Config(use_a2_hinge_off="strict")),
        ("a2b", s3_c, G05S2Config(use_a2_hinge_off="mod")),
        ("a3a", dataclasses.replace(s3_c, use_d1_res_fullmix=True), G05S2Config(use_d1_decouple=True)),
        ("a3b", dataclasses.replace(s3_c, use_d2_s8_flank_rescue=True), c0),
        ("comb", s3_all_ok, c_comb),
    ]
    pc_o: Dict[bytes, Any] = {}
    pc_s: Dict[bytes, Any] = {}
    for nm, sc3, sc2 in swap_cases:
        eo, _, _ = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, sc3, s1_w, sc2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=pc_o)
        es, _, _ = run_g05s2_track(wav_sw, bank48, cal48, s2_c, s3b_w, g4_c, sc3, s1_w, sc2, parents=par, fe_in=fe_sw, fe10_in=fe10_sw, return_grid=False, proxy_cache=pc_s)
        ok_sw, md_sw = _max_ev_diff(eo, es)
        chk(f"e2e_lr_swap_{nm}", ok_sw and (md_sw <= 1e-12), f"n={len(eo)}/{len(es)}, md={md_sw:.2e}")

    # 32. T1.5 proxy_cache ON == OFF bit-identity across differing s3_cfg arms (`D-E077-5`)
    pc_test: Dict[bytes, Any] = {}
    c_bit_ok = True
    hits_on = 0
    hits_off = 0
    for nm, sc3, sc2 in (
        ("s2_0", s3_c, c0),
        ("s2_a1a", dataclasses.replace(s3_c, use_b2_am_cd=True), c0),
        ("s2_a3a", dataclasses.replace(s3_c, use_d1_res_fullmix=True), G05S2Config(use_d1_decouple=True)),
        ("s2_a3b", dataclasses.replace(s3_c, use_d2_s8_flank_rescue=True), c0),
        ("s2_a3c", dataclasses.replace(s3_c, use_d1_res_fullmix=True, use_d2_s8_flank_rescue=True), G05S2Config(use_d1_decouple=True)),
    ):
        e_off, _, d_off = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, sc3, s1_w, sc2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=None)
        e_on, _, d_on = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, sc3, s1_w, sc2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=pc_test)
        hits_off += int(d_off["proxy"].get("n_proxy_cache_hits", 0))
        hits_on += int(d_on["proxy"].get("n_proxy_cache_hits", 0))
        if e_off != e_on:
            c_bit_ok = False
        for dk in ("n_r4_s7b_admit", "n_d1_res_fm", "n_d2_s8_rescue"):
            if int(d_off["tracker"].get(dk, 0)) != int(d_on["tracker"].get(dk, 0)):
                c_bit_ok = False
    chk("t15_proxy_cache_on_eq_off_s3cfg", c_bit_ok and hits_off == 0 and hits_on > 0, f"ok={c_bit_ok}, off={hits_off}, on={hits_on}")

    # 33. Causality tags & proxy_cache_sig
    ct0 = c0.causality_tag(s1_w, s3_c)
    cth = G05S2Config(use_a2_hinge_off="strict").causality_tag(s1_w, s3_c)
    ctp = G05S2Config(use_a2_hinge_off="mod", hinge_stage="post_d15").causality_tag(s1_w, s3_c)
    chk(
        "causality_tags",
        ct0 == "frame-local-f3kron+env-bt"
        and cth == "frame-local-f3kron+env-bt+hinge-off"
        and ctp == "frame-local-f3kron+env-bt+hinge-off-post-d15"
        and proxy_cache_sig(s3_c) == ("none", False, True, 12, 8),
        f"ct0={ct0}, cth={cth}, ctp={ctp}",
    )

    # 34. Required diagnostic keys present in tracker output (incl. R1b + all S1 + S2)
    req_dk = (
        "n_r1b_i_vetoes", "n_r1b_ii_vetoes",
        "n_a1a_innov_admit", "n_a1a_tail_blocked", "n_a1b_tail_veto_rs", "n_a1b_tail_veto_post",
        "a1b_max_chain_cnt", "a1b_max_chain_span_s", "n_a2a_bt", "n_a2a_bt_low", "n_a2a_bt_mid_short",
        "n_a2b_flp", "n_a2b_rej_rt", "n_a3_vib_merges",
        "n_r4_s7b_admit", "n_r4_s7b_am_cd_rej", "n_a1b_anov_am_cd_rej",
        "n_a2_hinge_eval", "n_a2_hinge_fire", "n_a2_hinge_skip_len", "n_a2_hinge_skip_drop",
        "n_a2_hinge_skip_slope", "n_a2_hinge_skip_fit", "n_a2_hinge_segs_matched", "a2_hinge_shift_ms",
        "n_d1_res_fm", "n_d1_decouple_prev_s", "n_d1_decouple_rem_res", "n_d2_s8_rescue", "n_d2_skip_s7b_rej",
    )
    miss_dk = [k for k in req_dk if k not in dg_s20["tracker"]]
    chk("diag_keys_present", miss_dk == [], f"missing={miss_dk}")

    # 35. Entry 077 3 Hz +-3.5 dB cosine half-cycle probe (strict skips fit, mod fires on trough)
    tf9 = np.arange(9, dtype=np.int64)
    db_cos = -3.5 * (1.0 - np.cos(2.0 * math.pi * 3.0 * (tf9 * 0.02)))
    _, st_cs, inf_cs = fit_hinge_release_knot(tf9, _db_curve_to_h(db_cos, 1.0, fl2), fl2, "strict")
    tk_cm, st_cm, inf_cm = fit_hinge_release_knot(tf9, _db_curve_to_h(db_cos, 1.0, fl2), fl2, "mod")
    chk("hinge_3hz_cosine_halfcycle_strict_vs_mod", st_cs == "skip_fit" and st_cm == "fire", f"s={(st_cs, round(inf_cs.get('sse_red', -1), 3))}, m={(st_cm, tk_cm, round(inf_cm.get('sse_red', -1), 3))}")

    def _ari_partition(la: Sequence[str], lb: Sequence[str]) -> float:
        n = len(la)
        if n <= 1:
            return 1.0
        n_pairs = n * (n - 1) // 2
        a_eq = b_eq = ab_eq = 0
        for i in range(n):
            for j in range(i + 1, n):
                ea = (la[i] == la[j])
                eb = (lb[i] == lb[j])
                a_eq += int(ea)
                b_eq += int(eb)
                ab_eq += int(ea and eb)
        exp = (a_eq * b_eq) / float(n_pairs)
        mx = 0.5 * (a_eq + b_eq)
        if mx == exp:
            return 1.0
        return (ab_eq - exp) / (mx - exp)

    # 36. post_d15 with return_grid=True raises ValueError on run_g05s2_track AND compiled tr_fn (incl. silent wav)
    c_post_s = G05S2Config(use_a2_hinge_off="strict", hinge_stage="post_d15")
    c_post_m = G05S2Config(use_a2_hinge_off="mod", hinge_stage="post_d15")
    wav_zero = np.zeros((48000, 2), dtype=np.float64)
    rg_run_ok = False
    try:
        run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_s, parents=par, fe_in=fe, fe10_in=fe10, return_grid=True)
    except ValueError:
        rg_run_ok = True
    s3_par_st = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}
    f3_cfg_st = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=int(s2_c.max_poly))
    px_st = par["g04_s3"].S3aProxyG04S3(s3_par_st, s2_cfg=s2_c, f3_cfg=f3_cfg_st, s3_cfg=s3_c, nmf_model=None, causal_builder=None, proxy_cache=None)
    cp_st = {"b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"], "s3a": px_st, "s3b": par["s3b"]}
    rg_tr_ok = False
    try:
        tr_fn(wav_zero, bank48, cal48, cfg=s3b_w, return_frame_grid_100ms=True, parents=cp_st, s3a_cache={}, return_diagnostics=True, g4_cfg=g4_c, s3_cfg=s3_c, s1_cfg=s1_w, s2_g05_cfg=c_post_m)
    except ValueError:
        rg_tr_ok = True
    chk("post_d15_rejects_return_grid", rg_run_ok and rg_tr_ok, f"run={rg_run_ok}, tr_fn_silent={rg_tr_ok}")

    # 37. apply_post_d15_hinge_g05s2 multiset FIFO, arbitrary permutation, duplicates, order/track_id preserved, pre_d15 no-op
    ev_in = [
        {"pitch_midi": 64, "onset_s": 0.30, "offset_s": 1.20, "track_id": "tB", "extra": 2},
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 1.00, "track_id": "tA", "extra": 0},
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 1.00, "track_id": "tC", "extra": 1},
    ]
    dg_fifo = {
        "s2_g05_cfg": {"hinge_stage": "post_d15"},
        "tracker": {
            "_post_d15_pending": True,
            "_post_d15_hinge_map": {(60, 0.10, 1.00): [0.72, 0.72], (64, 0.30, 1.20): [0.95]},
        },
    }
    ev_out = apply_post_d15_hinge_g05s2(ev_in, dg_fifo)
    fifo_ok = (
        [e["track_id"] for e in ev_out] == ["tB", "tA", "tC"]
        and [e["extra"] for e in ev_out] == [2, 0, 1]
        and [e["offset_s"] for e in ev_out] == [0.95, 0.72, 0.72]
        and [e["offset_s"] for e in ev_in] == [1.20, 1.00, 1.00]
        and dg_fifo["tracker"]["_post_d15_pending"] is False
        and "_post_d15_hinge_map" not in dg_fifo["tracker"]
    )
    dg_noop = {"s2_g05_cfg": {"hinge_stage": "pre_d15"}, "tracker": {}}
    ev_noop = apply_post_d15_hinge_g05s2(ev_in, dg_noop)
    noop_ok = (ev_noop == ev_in) and (ev_noop[0] is not ev_in[0])
    chk("post_d15_fifo_perm_dup_and_noop", fifo_ok and noop_ok, f"fifo={fifo_ok}, noop={noop_ok}")

    # 38. apply_post_d15_hinge_g05s2 distinct ValueErrors + 40 ms clamp + sub-40ms pass-through (`D-E078-2`)
    def _expect_ve(fn: Any, substr: str) -> bool:
        try:
            fn()
            return False
        except ValueError as exc:
            return substr in str(exc)

    err_ok = all([
        _expect_ve(lambda: apply_post_d15_hinge_g05s2(ev_in, dg_fifo), "already-consumed"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {}}), "missing '_post_d15_pending'"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": False, "_post_d15_hinge_map": {}}}), "inconsistent"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True}}), "is True but"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.5}], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True, "_post_d15_hinge_map": {}}}), "missing or exhausted"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True, "_post_d15_hinge_map": {(60, 0.1, 0.5): [0.3]}}}), "unconsumed"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([], {"s2_g05_cfg": {"hinge_stage": "pre_d15"}, "tracker": {"_post_d15_hinge_map": {}}}), "unexpected"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.5}], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True, "_post_d15_hinge_map": {(60, 0.1, 0.5): [0.6]}}}), "exceeds"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.5}], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True, "_post_d15_hinge_map": {(60, 0.1, 0.5): [0.12]}}}), "below min duration"),
        _expect_ve(lambda: apply_post_d15_hinge_g05s2([{"pitch_midi": 60, "onset_s": 0.2, "offset_s": 0.23}], {"s2_g05_cfg": {"hinge_stage": "post_d15"}, "tracker": {"_post_d15_pending": True, "_post_d15_hinge_map": {(60, 0.2, 0.23): [0.22]}}}), "below min duration"),
    ])
    dg_cl = {
        "s2_g05_cfg": {"hinge_stage": "post_d15"},
        "tracker": {
            "_post_d15_pending": True,
            "_post_d15_hinge_map": {(60, 0.10, 0.50): [0.10 + 0.040 - 5e-10], (62, 0.20, 0.23): [0.23]},
        },
    }
    ev_cl = apply_post_d15_hinge_g05s2(
        [{"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.50}, {"pitch_midi": 62, "onset_s": 0.20, "offset_s": 0.23}],
        dg_cl,
    )
    clamp_ok = (ev_cl[0]["offset_s"] == 0.14) and (ev_cl[1]["offset_s"] == 0.23)
    chk("post_d15_distinct_errors_and_clamp", err_ok and clamp_ok, f"err10={err_ok}, clamp={clamp_ok}")

    # 39. E78-G1 all-zero silent waveform (active_idx.size == 0) under post_d15
    ev_z, _, dg_z = run_g05s2_track(wav_zero, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, return_grid=False)
    z_pre = (ev_z == []) and (dg_z["tracker"].get("_post_d15_pending") is True) and (dg_z["tracker"].get("_post_d15_hinge_map") == {})
    z_applied = apply_post_d15_hinge_g05s2(ev_z, dg_z)
    z_twice = _expect_ve(lambda: apply_post_d15_hinge_g05s2([], dg_z), "already-consumed")
    chk("post_d15_silent_zero_wav_e78g1", z_pre and z_applied == [] and z_twice, f"pre={z_pre}, twice={z_twice}")

    # 40. E78-G1 active-but-0-note waveform (active_idx.size > 0, finished_events == []) under post_d15
    rng_st = np.random.default_rng(7801)
    t_sub = np.arange(48000, dtype=np.float64) / 48000.0
    env_sub = np.where((t_sub >= 0.20) & (t_sub <= 0.215), 1.0, 0.0)
    wav_sub_m = env_sub * (0.2 * np.sin(2.0 * math.pi * 16500.0 * t_sub) + 1e-4 * rng_st.standard_normal(t_sub.size))
    wav_sub = np.stack([wav_sub_m, wav_sub_m], axis=1)
    fe_sub = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav_sub, hop_s=0.020)
    n_act_sub = int(np.flatnonzero(fe_sub["frame_db"] >= -34.0).size)
    ev_sub, _, dg_sub = run_g05s2_track(wav_sub, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_s, parents=par, fe_in=fe_sub, return_grid=False)
    sub_pre = (n_act_sub > 0) and (ev_sub == []) and (dg_sub["tracker"].get("_post_d15_pending") is True) and (dg_sub["tracker"].get("_post_d15_hinge_map") == {})
    sub_applied = apply_post_d15_hinge_g05s2(ev_sub, dg_sub)
    sub_twice = _expect_ve(lambda: apply_post_d15_hinge_g05s2([], dg_sub), "already-consumed")
    chk("post_d15_active_zero_note_e78g1", sub_pre and sub_applied == [] and sub_twice, f"n_act={n_act_sub}, n_ev={len(ev_sub)}, twice={sub_twice}")

    # Build a synthetic long-release clip so Hinge-Off actually fires (`n_a2_hinge_fire > 0`)
    wav_rel = par["g05_s1"]._make_synth_env(
        48000, 1.80,
        [
            (48, 0.10, 0.90, -0.35, 0.28, 0.010, 0.55),
            (60, 0.30, 1.05, +0.35, 0.24, 0.010, 0.55),
        ],
        par["b1"],
    )
    fe_rel = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav_rel, hop_s=0.020)
    fe10_rel = par["s3b"].extract_10ms_stereo_front_end(bank48, wav_rel, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    c_pre_m = G05S2Config(use_a2_hinge_off="mod", hinge_stage="pre_d15")

    # 41. E2E post_d15 raw ev & D15 cl['D15'] bit-identical to hinge='none' (3-note & long-release clips)
    ev_none_r, _, _ = run_g05s2_track(wav_rel, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c0, parents=par, fe_in=fe_rel, fe10_in=fe10_rel, return_grid=False)
    ev_post_r, _, dg_post_r = run_g05s2_track(wav_rel, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, fe_in=fe_rel, fe10_in=fe10_rel, return_grid=False)
    ev_pre_r, _, dg_pre_r = run_g05s2_track(wav_rel, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_pre_m, parents=par, fe_in=fe_rel, fe10_in=fe10_rel, return_grid=False)
    cl_none_r, _ = par["g04_s2"].cluster_events_s2b(wav_rel, ev_none_r, bank48, cal48, cl_par, fe=fe_rel, variants=("D15",))
    cl_post_r, _ = par["g04_s2"].cluster_events_s2b(wav_rel, ev_post_r, bank48, cal48, cl_par, fe=fe_rel, variants=("D15",))
    ev_post_3, _, dg_post_3 = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_s, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
    cl_none_3, _ = par["g04_s2"].cluster_events_s2b(wav, ev_s20, bank48, cal48, cl_par, fe=fe, variants=("D15",))
    cl_post_3, _ = par["g04_s2"].cluster_events_s2b(wav, ev_post_3, bank48, cal48, cl_par, fe=fe, variants=("D15",))
    d15_id_ok = (ev_post_r == ev_none_r) and (cl_post_r["D15"] == cl_none_r["D15"]) and (ev_post_3 == ev_s20) and (cl_post_3["D15"] == cl_none_3["D15"])
    chk("e2e_post_d15_matches_none_before_apply", d15_id_ok, f"n_rel={len(ev_none_r)}, n_3={len(ev_s20)}")

    # 42. E2E post_d15 post-apply offset_s & hinge counters bit-identical to pre_d15 (with fire > 0)
    ev_post_r_fin = apply_post_d15_hinge_g05s2(cl_post_r["D15"], dg_post_r)
    ev_post_3_fin = apply_post_d15_hinge_g05s2(cl_post_3["D15"], dg_post_3)
    eq_r, md_r = _max_ev_diff(ev_post_r_fin, ev_pre_r)
    eq_3, md_3 = _max_ev_diff(ev_post_3_fin, ev_hs)
    hkeys = ("n_a2_hinge_eval", "n_a2_hinge_fire", "n_a2_hinge_skip_len", "n_a2_hinge_skip_drop", "n_a2_hinge_skip_slope", "n_a2_hinge_skip_fit")
    cnt_eq = all(int(dg_post_r["tracker"][k]) == int(dg_pre_r["tracker"][k]) for k in hkeys)
    n_fire_r = int(dg_post_r["tracker"]["n_a2_hinge_fire"]) + int(dg_post_3["tracker"]["n_a2_hinge_fire"])
    chk("e2e_post_d15_offsets_eq_pre_d15", eq_r and md_r == 0.0 and eq_3 and md_3 == 0.0 and cnt_eq and n_fire_r > 0, f"md_r={md_r:.1e}, md_3={md_3:.1e}, fire={n_fire_r}, cnt_eq={cnt_eq}")

    # 43. E2E scale invariance (0.25x vs 4.0x) under post_d15 (max_dt=0.0, tracks_exact, ARI=1.0)
    ev_plo, _, dg_plo = run_g05s2_track(wav * 0.25, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, return_grid=False)
    ev_phi, _, dg_phi = run_g05s2_track(wav * 4.0, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, return_grid=False)
    cl_plo, _ = par["g04_s2"].cluster_events_s2b(wav * 0.25, ev_plo, bank48, cal48, cl_par, variants=("D15",))
    cl_phi, _ = par["g04_s2"].cluster_events_s2b(wav * 4.0, ev_phi, bank48, cal48, cl_par, variants=("D15",))
    ep_lo = apply_post_d15_hinge_g05s2(cl_plo["D15"], dg_plo)
    ep_hi = apply_post_d15_hinge_g05s2(cl_phi["D15"], dg_phi)
    psc_eq, psc_md = _max_ev_diff(ep_lo, ep_hi)
    psc_tr = [str(e["track_id"]) for e in ep_lo] == [str(e["track_id"]) for e in ep_hi]
    psc_ari = _ari_partition([str(e["track_id"]) for e in ep_lo], [str(e["track_id"]) for e in ep_hi]) if len(ep_lo) == len(ep_hi) else 0.0
    chk("e2e_post_d15_scale_inv", psc_eq and psc_md == 0.0 and psc_tr and psc_ari == 1.0, f"n={len(ep_lo)}, md={psc_md:.1e}, tr={psc_tr}, ari={psc_ari}")

    # 44. E2E L<->R swap invariance under post_d15 (max_dt=0.0, ARI=1.0)
    ev_po, _, dg_po = run_g05s2_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
    ev_ps, _, dg_ps = run_g05s2_track(wav_sw, bank48, cal48, s2_c, s3b_w, g4_c, s3_c, s1_w, c_post_m, parents=par, fe_in=fe_sw, fe10_in=fe10_sw, return_grid=False)
    cl_po, _ = par["g04_s2"].cluster_events_s2b(wav, ev_po, bank48, cal48, cl_par, fe=fe, variants=("D15",))
    cl_ps, _ = par["g04_s2"].cluster_events_s2b(wav_sw, ev_ps, bank48, cal48, cl_par, fe=fe_sw, variants=("D15",))
    ep_o = apply_post_d15_hinge_g05s2(cl_po["D15"], dg_po)
    ep_s = apply_post_d15_hinge_g05s2(cl_ps["D15"], dg_ps)
    psw_eq, psw_md = _max_ev_diff(ep_o, ep_s)
    psw_ari = _ari_partition([str(e["track_id"]) for e in ep_o], [str(e["track_id"]) for e in ep_s]) if len(ep_o) == len(ep_s) else 0.0
    chk("e2e_post_d15_lr_swap_inv", psw_eq and psw_md == 0.0 and psw_ari == 1.0, f"n={len(ep_o)}, md={psw_md:.1e}, ari={psw_ari}")

    # 45. pre_d15 default has no pending flag/map in tracker diag (parity with S2a)
    pre_clean = (
        c0.hinge_stage == "pre_d15"
        and "_post_d15_pending" not in dg_s20["tracker"]
        and "_post_d15_hinge_map" not in dg_s20["tracker"]
        and "_post_d15_pending" not in dg_hs["tracker"]
        and "_post_d15_hinge_map" not in dg_hs["tracker"]
    )
    chk("pre_d15_default_no_transient_keys", pre_clean, f"default={c0.hinge_stage}")

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    n_tot = len(results)
    print(f"G05_S2_OBSERVER SELFTEST: {n_pass}/{n_tot} PASS in {time.perf_counter()-t0_all:.2f}s", flush=True)
    return 0 if (n_pass == n_tot and n_tot >= 44) else 1


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    ap = argparse.ArgumentParser(description="G05-S2 Surgical Bloom, Hinge-Off & D1/D2 Tracker (CPU-only).")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print("Use --selftest or import run_g05s2_track from eval_g05_s2.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
