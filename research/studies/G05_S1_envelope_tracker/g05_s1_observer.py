#!/usr/bin/env python3
"""`G05-S1` Dual-Regime Envelope Tracker (`R71-Branch-G`, CPU-Only).

Implements certified `G05_S1_PROTOCOL.md` (`v1.1`, SHA-256 `f3d525dc...`) and
Director Entry 075 (`#621`, unanimous `6/6` `GO`, pins `D-E075-1..D-E075-6`):
- All `10/10` frozen observer modules (`B1..G04_S3`) verified zero-byte-edit via SHA-256.
- Mandatory quintuple caller guard (`WINNER_S3B_CFG` + `G04_S1_CORE_12` + `G04_S2_SKIRT`
  + `G04_S3_B2_B1` + explicit `G05S1Config`), rejecting `None`, mismatched flags,
  `use_a2a_h1_bt & use_a2b_fe10_flp`, and `g4_cfg.use_r3_swell & s1_cfg.use_a3_vib_bridge`.
- Fresh `s3a_cache={}` per `(song, arm)` and `proxy_cache=None` default on all entrypoints.
- Compiled once from inspected frozen `g04_s3._get_track_notes_g04s3(g04_s1)`,
  `g04_s1._wallach_echo_veto_g04s1`, and `g02_s3b.anchor_onset_10ms` via verified
  single-match `_replace_once` patches (exact `0.0` parity when all 5 flags are `False`).
- Isolated envelope-tracker mechanisms (strictly degree-`0` gain-invariant, `L <-> R` equivariant):
  - `S1-A1a` (`use_a1a_innov`): Expected-decay `5`-hop OLS log-power innovation onset-in-tail
    trigger in `Step 5A` unguarded `else:` branch (fresh `cd_h1`, `dt_mid`, `n_a1a_tail_blocked`).
  - `S1-A1b` (`use_a1b_tail_veto`): `H1`-falling active-restrike (above `dt > 0.62`) and
    post-close (after `R1b(ii)`, `prev["t_off_s"] = t_s` only) tail-retrigger veto with
    fail-safe `p_h1_post/pre: Optional[float] = None`, wired across all `3` call sites
    (`Step 5B`, `Step 7b`, `Step 8`).
  - `S1-A2a` (`use_a2a_h1_bt`): `P_tot H1` slow-rise backtracking strictly on `anchor_onset_10ms`
    fallback (`s50_hit is False` at both `L470` and `L512`), `t > first_act`, non-`sub`,
    `sf_tot[t] < 0.30`; `t_init_f = t_ref_f` immutable.
  - `S1-A2b` (`use_a2b_fe10_flp`): `fe10` first-local-peak `rt_20_80` slow-rise fallback inside
    `anchor_onset_10ms` wrapper (`tau_50 is None`, `not is_restrike`, `short/mid`).
  - `S1-A3` (`use_a3_vib_bridge`): Trough-energy + `H1` `TBCR`-conditioned `5-140 ms`
    left-to-right chained same-pitch vibrato gap bridge immediately before `assign_tracks_s3b`.
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()` (`AST top_expr == []`).
  `allow_pickle=False`. Zero raw private directory literals. Zero real audio enrolled.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

PIN_IDS: Tuple[str, ...] = (
    "D-E075-1", "D-E075-2", "D-E075-3", "D-E075-4", "D-E075-5", "D-E075-6",
)

PROTOCOL_V11_REL = "studies/G05_S1_envelope_tracker/G05_S1_PROTOCOL.md"
PROTOCOL_V11_SHA = "f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a"

FROZEN_10_PATHS: Dict[str, Tuple[str, str]] = {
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

_A1A_XS_C = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

_PARENTS_CACHE: Optional[Dict[str, Any]] = None
_COMPILED_WALLACH: Optional[Any] = None
_COMPILED_WALLACH_SRC: str = ""
_COMPILED_ANCHOR: Optional[Any] = None
_COMPILED_ANCHOR_SRC: str = ""
_COMPILED_TRACK: Optional[Any] = None
_COMPILED_TRACK_SRC: str = ""
_GUARD_INSTALLED = False


@dataclass(frozen=True)
class G05S1Config:
    """Isolated `G05-S1` dual-regime envelope-tracker flags (all `False` == exact `B3` parity)."""

    use_a1a_innov: bool = False
    use_a1b_tail_veto: bool = False
    use_a2a_h1_bt: bool = False
    use_a2b_fe10_flp: bool = False
    use_a3_vib_bridge: bool = False

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if not isinstance(v, bool):
                raise TypeError(f"G05S1Config.{f.name} must be bool, got {type(v).__name__}")
        if self.use_a2a_h1_bt and self.use_a2b_fe10_flp:
            raise ValueError("G05S1Config: use_a2a_h1_bt and use_a2b_fe10_flp are mutually exclusive.")

    def any_enabled(self) -> bool:
        return bool(
            self.use_a1a_innov
            or self.use_a1b_tail_veto
            or self.use_a2a_h1_bt
            or self.use_a2b_fe10_flp
            or self.use_a3_vib_bridge
        )

    def causality_tag(self, s3_cfg: Optional[Any] = None) -> str:
        base = s3_cfg.causality_tag() if (s3_cfg is not None and hasattr(s3_cfg, "causality_tag")) else "frame-local-f3kron"
        if self.use_a2a_h1_bt or self.use_a2b_fe10_flp:
            return f"{base}+env-bt"
        return base


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"G05-S1 patch {label!r}: expected exactly 1 match, found {cnt}.")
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


def _make_audit_hook(tag: str = "G05_S1") -> Any:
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


def install_blind_guard(tag: str = "G05_S1") -> None:
    """Install read/write path audit guard (call ONLY from `main()` / `run_selftest()`)."""
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return
    sys.addaudithook(_make_audit_hook(tag))
    _GUARD_INSTALLED = True


def load_parents(verify_sha: bool = True, branch_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load all `10/10` frozen zero-byte-edit observer modules with SHA-256 verification."""
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None and not verify_sha:
        return _PARENTS_CACHE
    br = branch_dir if branch_dir is not None else Path(__file__).resolve().parents[2]
    if verify_sha:
        for k, (rel, exp) in FROZEN_10_PATHS.items():
            got = sha256_file(br / rel)
            if got != exp:
                raise RuntimeError(f"Frozen observer SHA mismatch for {k} ({rel}): {got} != {exp}")
    if _PARENTS_CACHE is not None:
        return _PARENTS_CACHE
    g04_s3 = _load_mod("g04_s3_observer_frz_g5s1", br / FROZEN_10_PATHS["G04_S3"][0])
    par = dict(g04_s3.load_parents(verify_sha=verify_sha, branch_dir=br))
    par["g04_s3"] = g04_s3
    _PARENTS_CACHE = par
    return par


def make_b3_base_cfgs(par: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """Construct canonical frozen champion `B3` (`arm5_g04_s3b_b2_b1_d15`) quadruple configs."""
    s3b_win = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_core = par["g04_s1"].G04S1Config(
        use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True,
        use_r2b_ii_anov=False, use_r3_swell=False,
        use_r4_async=False, use_r4_sub_only=False,
        max_poly=8, f1_variant="D15",
    )
    s2_cfg = par["g04_s2"].G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=False, max_poly=8)
    s3_cfg = par["g04_s3"].G04S3Config(
        extra_mode="none", causal_dict=False,
        forward_async_nov=True, use_b2_s7b_admit=True,
        use_b2_am_cd=False, use_d1_res_fullmix=False, use_d2_s8_flank_rescue=False,
        max_poly=8,
    )
    return s3b_win, g4_core, s2_cfg, s3_cfg


def validate_quintuple_caller_guard(
    s3b_cfg: Any,
    g4_cfg: Any,
    s2_cfg: Any,
    s3_cfg: Any,
    s1_cfg: Any,
    par: Dict[str, Any],
    require_b3_exact: bool = True,
) -> None:
    """Mandatory `G05-S1` quintuple caller guard (rejects `None`, mismatched flags, and invalid combos)."""
    if any(x is None for x in (s3b_cfg, g4_cfg, s2_cfg, s3_cfg, s1_cfg)):
        raise ValueError("Quintuple caller guard: explicit non-None configs required for all 5 slots.")
    if not isinstance(s1_cfg, G05S1Config):
        raise ValueError(f"Quintuple caller guard: s1_cfg must be G05S1Config, got {type(s1_cfg).__name__}.")
    if bool(s1_cfg.use_a2a_h1_bt) and bool(s1_cfg.use_a2b_fe10_flp):
        raise ValueError("Quintuple caller guard: use_a2a_h1_bt and use_a2b_fe10_flp are mutually exclusive.")
    if not isinstance(s3_cfg, par["g04_s3"].G04S3Config):
        raise ValueError(f"Quintuple caller guard: s3_cfg must be G04S3Config, got {type(s3_cfg).__name__}.")
    par["g04_s3"].validate_triple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, par["g04_s2"])
    if int(getattr(s3_cfg, "max_poly", -1)) != int(getattr(s3b_cfg, "max_poly", -2)):
        raise ValueError("Quintuple caller guard: s3_cfg.max_poly must match s3b_cfg.max_poly.")
    # Check before require_b3_exact so the mutual-exclusion error is always raised explicitly.
    if bool(getattr(g4_cfg, "use_r3_swell", False)) and bool(s1_cfg.use_a3_vib_bridge):
        raise ValueError("Quintuple caller guard: g4_cfg.use_r3_swell and s1_cfg.use_a3_vib_bridge cannot both be True.")
    if require_b3_exact:
        if bool(s3b_cfg.use_s3b2_lockout) or bool(s3b_cfg.use_s3a_c1) or str(s3b_cfg.f1_variant) != "D15" or int(s3b_cfg.max_poly) != 8:
            raise ValueError("Quintuple caller guard: s3b_cfg must equal canonical WINNER_S3B_CFG (max_poly=8, D15).")
        if not (bool(g4_cfg.use_r1_plate) and bool(g4_cfg.use_r1_v2) and bool(g4_cfg.use_r2a_restrike)):
            raise ValueError("Quintuple caller guard: g4_cfg must enable G04_S1_CORE_12 (r1_plate, r1_v2, r2a_restrike).")
        if any(bool(x) for x in (g4_cfg.use_r2b_ii_anov, g4_cfg.use_r3_swell, g4_cfg.use_r4_async, g4_cfg.use_r4_sub_only)):
            raise ValueError("Quintuple caller guard: g4_cfg must have all non-CORE_12 flags False.")
        if str(g4_cfg.f1_variant) != "D15" or int(g4_cfg.max_poly) != 8:
            raise ValueError("Quintuple caller guard: g4_cfg must use f1_variant='D15', max_poly=8.")
        if str(s2_cfg.family) != "f3kron" or str(s2_cfg.s2a_mode) != "skirt" or bool(s2_cfg.use_c1) or int(s2_cfg.max_poly) != 8:
            raise ValueError("Quintuple caller guard: s2_cfg must equal canonical G04_S2_SKIRT.")
        if (
            str(s3_cfg.extra_mode) != "none"
            or bool(s3_cfg.causal_dict)
            or (not bool(s3_cfg.forward_async_nov))
            or (not bool(s3_cfg.use_b2_s7b_admit))
            or bool(s3_cfg.use_b2_am_cd)
            or bool(s3_cfg.use_d1_res_fullmix)
            or bool(s3_cfg.use_d2_s8_flank_rescue)
            or int(s3_cfg.max_poly) != 8
        ):
            raise ValueError("Quintuple caller guard: s3_cfg must equal canonical G04_S3_B2_B1.")


# =============================================================================
# 1. PURE `G05-S1` PHYSICS HELPERS (`A1a`, `A2a`, `A2b`, `A3`)
# =============================================================================
def eval_a1a_innovation(
    p_fast_pre5: np.ndarray,
    t: int,
    t_post_end: int,
    p1_post: float,
    p1_pre: float,
    tb1_post: float,
    h1_post_max: float,
    v_rev_b1: float,
    cd_h1_k: float,
    dop1: float,
    frames_since_close: int,
    floor_hom: float,
) -> Tuple[bool, float, float]:
    """Evaluate `S1-A1a` expected-decay `5`-hop OLS log-power innovation (`§3` item 2).

    Returns `(cand_ok, slope_db_per_hop, innov_db)`. Strictly degree-`0` gain-invariant.
    """
    if p_fast_pre5.shape[0] != 5:
        return False, 0.0, -999.0
    ys = 10.0 * np.log10(np.asarray(p_fast_pre5, dtype=np.float64) + floor_hom)
    ym = float(np.mean(ys))
    sl = float(np.dot(_A1A_XS_C, ys - ym)) / 10.0
    if sl > -0.25:
        return False, sl, -999.0
    sl_c = max(-3.0, sl)
    dt_mid = (0.5 * (t_post_end - t) + 3.0) if (t + 1 < t_post_end) else 3.0
    y_exp = max(ym + dt_mid * sl_c, 10.0 * math.log10(2.0 * floor_hom))
    innov_db = 10.0 * math.log10(p1_post + floor_hom) - y_exp
    cand_ok = bool(
        (tb1_post >= 6.0)
        and (p1_post >= 0.002 * h1_post_max)
        and (p1_post >= 1.5 * v_rev_b1)
        and (p1_post >= 0.95 * max(p1_pre, floor_hom))
        and (innov_db >= 5.0)
        and (cd_h1_k >= 0.25)
        and (dop1 >= 0.65)
        and (frames_since_close >= 3)
    )
    return cand_ok, sl, innov_db


def estimate_a2a_h1_onset(
    p_h1_col: np.ndarray,
    times: np.ndarray,
    t: int,
    t_det: float,
    floor_hom: float,
) -> Optional[float]:
    """`S1-A2a` `P_tot H1` slow-rise backtracking strictly on `s50_hit is False` (`§3` item 4)."""
    n_t = int(p_h1_col.shape[0])
    if t <= 0 or t >= n_t:
        return None
    lo_w = max(0, t - 9)
    hi_w = min(n_t - 1, t + 13)
    db_w = 10.0 * np.log10(np.asarray(p_h1_col[lo_w : hi_w + 1], dtype=np.float64) + floor_hom)
    ti = t - lo_w
    db_t = float(db_w[ti])

    pk = db_t
    ipk = ti
    for j in range(ti + 1, int(db_w.shape[0])):
        dj = float(db_w[j])
        if dj >= pk - 0.5:
            if dj > pk:
                pk = dj
                ipk = j
        else:
            break

    mn = db_t
    it0 = ti
    for j in range(ti - 1, -1, -1):
        dj = float(db_w[j])
        if dj <= mn - 0.4:
            mn = dj
            it0 = j
        else:
            break

    if (
        (pk - db_t) < 4.0
        or (db_t - mn) < 3.0
        or (ipk - it0) < 8
        or (ti <= it0)
        or float(np.max(np.diff(db_w[it0 : ti + 1]))) >= 4.5
    ):
        return None

    thr = db_t - 4.0
    found_j: Optional[int] = None
    for j in range(ti, it0 - 1, -1):
        if float(db_w[j]) <= thr:
            found_j = j
            break
    if found_j is not None:
        cand = max(float(times[lo_w + found_j]), 0.0)
    else:
        cand = max(float(times[lo_w + it0]) + 0.020, 0.0)
    return float(min(t_det, max(t_det - 0.080, cand)))


def _interp_cross_g05(u: np.ndarray, ts: np.ndarray, j_start: int, level: float) -> Optional[Tuple[int, float]]:
    n_u = int(u.size)
    for j in range(j_start, n_u - 1):
        u0 = float(u[j])
        u1 = float(u[j + 1])
        if u0 < level <= u1:
            frac = (level - u0) / max(u1 - u0, 1e-12)
            return j, float(ts[j]) + frac * float(ts[j + 1] - ts[j])
        if u0 >= level:
            return j, float(ts[j])
    if n_u > 0 and float(u[-1]) >= level:
        return n_u - 1, float(ts[-1])
    return None


def estimate_a2b_flp_onset(
    times_10: np.ndarray,
    amp: np.ndarray,
    t_det: float,
    hard_right: float,
    fl_p: float,
    chosen_res: str,
    diag_out: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """`S1-A2b` `fe10` first-local-peak `rt_20_80` slow-rise fallback (`§3` item 5)."""
    fl_p_f = float(fl_p)
    if fl_p_f <= 0.0 or int(times_10.size) == 0 or chosen_res not in ("short", "mid"):
        return None
    fl_a = math.sqrt(fl_p_f)
    n_10 = int(times_10.size)
    i_hard_right = max(0, min(n_10 - 1, int(np.searchsorted(times_10, hard_right, side="right")) - 1))
    i_det = int(np.argmin(np.abs(times_10 - t_det)))

    a_det = float(amp[i_det])
    ipk = i_det
    a_pk = a_det
    j_hi = min(i_hard_right, i_det + 28)
    for j in range(i_det + 1, j_hi + 1):
        aj = float(amp[j])
        if aj > a_pk:
            a_pk = aj
            ipk = j
        elif aj < 0.85 * a_pk:
            break

    i_base = i_det
    a_0 = a_det
    j_lo = max(0, i_det - 18)
    for j in range(i_det - 1, j_lo - 1, -1):
        aj = float(amp[j])
        if aj < a_0:
            a_0 = aj
            i_base = j
        elif aj > 1.15 * max(a_0, fl_a):
            break

    if ipk <= i_base:
        return None
    span_a = a_pk - a_0
    if span_a <= math.sqrt(10.0 * fl_p_f):
        return None
    if a_pk < 1.50 * max(a_det, fl_a):
        return None
    if a_pk < 2.00 * max(a_0, fl_a):
        return None
    t_pk = float(times_10[ipk])
    if (t_pk - t_det) < 0.040:
        return None

    u = (np.asarray(amp[i_base : ipk + 1], dtype=np.float64) - a_0) / span_a
    ts = np.asarray(times_10[i_base : ipk + 1], dtype=np.float64)
    idx_lt20 = np.flatnonzero(u < 0.20)
    if idx_lt20.size == 0:
        return None
    j20 = int(idx_lt20[-1])
    if j20 >= int(u.size) - 1:
        return None

    c20 = _interp_cross_g05(u, ts, j20, 0.20)
    if c20 is None:
        return None
    j_after20, tau_20 = c20
    lvl = 0.20 if chosen_res == "short" else 0.25
    c_lvl = c20 if lvl == 0.20 else _interp_cross_g05(u, ts, j_after20, lvl)
    c80 = _interp_cross_g05(u, ts, j_after20, 0.80)
    if c_lvl is None or c80 is None:
        return None
    _, tau_lvl = c_lvl
    _, tau_80 = c80
    if (tau_20 is None) or (tau_80 is None) or (tau_lvl is None):
        return None

    rt_20_80 = float(tau_80) - float(tau_20)
    rt_min = 0.060 if chosen_res == "short" else 0.100
    if rt_20_80 < rt_min:
        if diag_out is not None:
            diag_out["n_a2b_rej_rt"] = int(diag_out.get("n_a2b_rej_rt", 0)) + 1
        return None

    max_pb = 0.120 if chosen_res == "short" else 0.100
    val = float(max(0.0, min(t_det, max(t_det - max_pb, float(tau_lvl)))))
    if diag_out is not None:
        diag_out["n_a2b_flp"] = int(diag_out.get("n_a2b_flp", 0)) + 1
    return val


def bridge_same_pitch_gaps_g05s1(
    finished_events: Sequence[Dict[str, Any]],
    times: np.ndarray,
    sf_tot: np.ndarray,
    P_fast: np.ndarray,
    P_tot: np.ndarray,
    P_bg: np.ndarray,
    key_h6: Dict[int, List[int]],
    h1_band: Dict[int, int],
    floor_hom: float,
    overlap_idx_fn: Any,
    norm_pol6_fn: Any,
    cos_dist_fn: Optional[Any] = None,
    min_gap_s: float = 0.005,
    max_gap_s: float = 0.140,
) -> Tuple[List[Dict[str, Any]], int, Dict[str, List[float]]]:
    """`S1-A3` trough-energy + `H1` `TBCR`-conditioned `5-140 ms` same-pitch gap bridge (`§3` item 6).

    Excludes `0.0 ms` restrike snaps (`gap < 0.005`). Strictly degree-`0`; merge decision is
    `L <-> R` invariant and merged `_pol6` is `L <-> R` equivariant.
    """
    mstats: Dict[str, List[float]] = {"pol_cd": [], "ild_diff": [], "gap_ms": []}
    if len(finished_events) < 2 or len(times) == 0:
        return [dict(e) for e in finished_events], 0, mstats
    ordered = sorted(
        (dict(e) for e in finished_events),
        key=lambda e: (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])),
    )

    def _ev_peaks(ev: Dict[str, Any], h6: List[int], b1_k: int) -> Tuple[float, float]:
        ix = overlap_idx_fn(times, float(ev["onset_s"]), float(ev["offset_s"]))
        return (
            float(np.max(np.sum(P_fast[ix][:, h6], axis=1))),
            float(np.max(P_tot[ix, b1_k])),
        )

    def _pol_ild(p6: np.ndarray) -> float:
        p = np.asarray(p6, dtype=np.float64)
        return float((p[0] - p[1]) / max(float(p[0] + p[1]), 1e-12))

    merged: List[Dict[str, Any]] = []
    merged_pk_pf: List[float] = []
    merged_pk_h1: List[float] = []
    n_merges = 0

    for nxt in ordered:
        k_n = int(nxt["pitch_midi"])
        h6 = key_h6[k_n]
        b1_k = int(h1_band[k_n])
        pk_pf_n, pk_h1_n = _ev_peaks(nxt, h6, b1_k)
        if not merged or int(merged[-1]["pitch_midi"]) != k_n:
            merged.append(nxt)
            merged_pk_pf.append(pk_pf_n)
            merged_pk_h1.append(pk_h1_n)
            continue
        cur = merged[-1]
        cur_off = float(cur["offset_s"])
        nxt_on = float(nxt["onset_s"])
        gap = nxt_on - cur_off
        if (gap < min_gap_s - 1e-12) or (gap > max_gap_s + 1e-12):
            merged.append(nxt)
            merged_pk_pf.append(pk_pf_n)
            merged_pk_h1.append(pk_h1_n)
            continue

        g_idx = overlap_idx_fn(times, cur_off, nxt_on)
        gw_idx = overlap_idx_fn(times, cur_off - 0.020, nxt_on + 0.020)
        sf_max = float(np.max(sf_tot[gw_idx]))
        pf_min = float(np.min(np.sum(P_fast[g_idx][:, h6], axis=1)))
        h1_min = float(np.min(P_tot[g_idx, b1_k]))
        tb1_min = float(np.min(10.0 * np.log10((P_tot[g_idx, b1_k] + floor_hom) / (P_bg[g_idx, b1_k] + floor_hom))))

        if (
            (sf_max < 0.40)
            and (pf_min >= 0.35 * min(merged_pk_pf[-1], pk_pf_n))
            and (h1_min >= 0.40 * min(merged_pk_h1[-1], pk_h1_n))
            and (tb1_min >= 8.0)
        ):
            if ("_pol6" in cur) and ("_pol6" in nxt):
                p_cur = np.asarray(cur["_pol6"], dtype=np.float64)
                p_nxt = np.asarray(nxt["_pol6"], dtype=np.float64)
                if cos_dist_fn is not None:
                    mstats["pol_cd"].append(float(cos_dist_fn(p_cur, p_nxt)))
                mstats["ild_diff"].append(abs(_pol_ild(p_cur) - _pol_ild(p_nxt)))
            mstats["gap_ms"].append(float(gap * 1000.0))

            d1 = max(cur_off - float(cur["onset_s"]), 1e-6)
            d2 = max(float(nxt["offset_s"]) - nxt_on, 1e-6)
            w_tot = d1 + d2
            cur["offset_s"] = max(cur_off, float(nxt["offset_s"]))
            if ("_pol6" in cur) and ("_pol6" in nxt):
                cur["_pol6"] = norm_pol6_fn(
                    (d1 * np.asarray(cur["_pol6"], dtype=np.float64) + d2 * np.asarray(nxt["_pol6"], dtype=np.float64)) / w_tot
                )
            if ("_aspec" in cur) and ("_aspec" in nxt):
                asp = (d1 * np.asarray(cur["_aspec"], dtype=np.float64) + d2 * np.asarray(nxt["_aspec"], dtype=np.float64)) / w_tot
                asum = float(np.sum(asp))
                cur["_aspec"] = (asp / asum) if asum > 1e-30 else asp
            merged_pk_pf[-1] = max(merged_pk_pf[-1], pk_pf_n)
            merged_pk_h1[-1] = max(merged_pk_h1[-1], pk_h1_n)
            n_merges += 1
        else:
            merged.append(nxt)
            merged_pk_pf.append(pk_pf_n)
            merged_pk_h1.append(pk_h1_n)

    merged.sort(key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"]), float(e["offset_s"])))
    return merged, n_merges, mstats


# =============================================================================
# 2. SINGLE-MATCH PATCHED COMPILERS (`wallach`, `anchor`, `track_notes`)
# =============================================================================
def _get_wallach_echo_veto_g05s1(g04_s1_mod: Any) -> Any:
    """Compile `_wallach_echo_veto_g05s1` once from frozen `g04_s1._wallach_echo_veto_g04s1`."""
    global _COMPILED_WALLACH, _COMPILED_WALLACH_SRC
    if _COMPILED_WALLACH is not None:
        return _COMPILED_WALLACH
    src = inspect.getsource(g04_s1_mod._wallach_echo_veto_g04s1)

    src = _replace_once(
        src,
        "    p_h1_post: float = 0.0,\n"
        "    p_h1_pre: float = 0.0,\n"
        "    diag_out: Optional[Dict[str, Any]] = None,\n"
        ") -> bool:\n",
        "    p_h1_post: Optional[float] = None,\n"
        "    p_h1_pre: Optional[float] = None,\n"
        "    diag_out: Optional[Dict[str, Any]] = None,\n"
        "    use_a1b_tail_veto: bool = False,\n"
        ") -> bool:\n",
        "w_sig",
    )
    # Active-restrike A1b branch placed right after `dt_on <= 0.05`, BEFORE `if dt > 0.62` (`[P/Mu/M/A-B1]`)!
    src = _replace_once(
        src,
        "    if dt_on <= 0.05:\n"
        "        return False\n"
        "    if is_active_restrike or (\"t_off_s\" not in prev) or (prev[\"t_off_s\"] is None):\n",
        "    if dt_on <= 0.05:\n"
        "        return False\n"
        "    if use_a1b_tail_veto and is_active_restrike and (p_h1_post is not None) and (p_h1_pre is not None):\n"
        "        _h1_pk_rs = float(prev.get(\"h1_peak\", 0.0))\n"
        "        if (_h1_pk_rs > floor_hom) and (float(p_h1_post) < 0.85 * max(float(p_h1_pre), floor_hom)) and (float(p_h1_post) <= 0.12 * _h1_pk_rs):\n"
        "            if diag_out is not None:\n"
        "                diag_out[\"n_a1b_tail_veto_rs\"] = int(diag_out.get(\"n_a1b_tail_veto_rs\", 0)) + 1\n"
        "            return True\n"
        "    if is_active_restrike or (\"t_off_s\" not in prev) or (prev[\"t_off_s\"] is None):\n",
        "w_a1b_rs",
    )
    # Fail-safe None guard on R1b(ii) so Optional[float]=None never raises TypeError.
    src = _replace_once(
        src,
        "            and (p_h1_post < 1.35 * max(p_h1_pre, floor_hom))\n"
        "            and (p_h1_post <= 0.20 * max(float(prev.get(\"h1_peak\", 0.0)), floor_hom))\n",
        "            and (p_h1_post is not None) and (p_h1_pre is not None)\n"
        "            and (float(p_h1_post) < 1.35 * max(float(p_h1_pre), floor_hom))\n"
        "            and (float(p_h1_post) <= 0.20 * max(float(prev.get(\"h1_peak\", 0.0)), floor_hom))\n",
        "w_r1bii_none",
    )
    # Post-close A1b branch right after R1b(ii), before `if dp < 0.45:` (`prev["t_off_s"] = t_s` ONLY).
    src = _replace_once(
        src,
        "            if diag_out is not None:\n"
        "                diag_out[\"n_r1b_ii_vetoes\"] = int(diag_out.get(\"n_r1b_ii_vetoes\", 0)) + 1\n"
        "            return True\n"
        "    if use_fp3 and is_active_restrike and (pre_tot is not None):\n",
        "            if diag_out is not None:\n"
        "                diag_out[\"n_r1b_ii_vetoes\"] = int(diag_out.get(\"n_r1b_ii_vetoes\", 0)) + 1\n"
        "            return True\n"
        "    if use_a1b_tail_veto and (not is_active_restrike) and (prev.get(\"t_off_s\") is not None) and (p_h1_post is not None) and (p_h1_pre is not None):\n"
        "        _h1_pk_pc = float(prev.get(\"h1_peak\", 0.0))\n"
        "        if (_h1_pk_pc > floor_hom) and (float(p_h1_post) < 0.85 * max(float(p_h1_pre), floor_hom)) and (float(p_h1_post) <= 0.12 * _h1_pk_pc):\n"
        "            if \"_a1b_orig_t_off_s\" not in prev:\n"
        "                prev[\"_a1b_orig_t_off_s\"] = float(prev.get(\"_note_orig_t_off_s\", prev[\"t_off_s\"]))\n"
        "                prev[\"_a1b_chain_cnt\"] = 0\n"
        "            prev[\"_a1b_chain_cnt\"] = int(prev[\"_a1b_chain_cnt\"]) + 1\n"
        "            prev[\"t_off_s\"] = t_s\n"
        "            if diag_out is not None:\n"
        "                diag_out[\"n_a1b_tail_veto_post\"] = int(diag_out.get(\"n_a1b_tail_veto_post\", 0)) + 1\n"
        "                _cc = int(prev[\"_a1b_chain_cnt\"])\n"
        "                _cspan = float(t_s) - float(prev[\"_a1b_orig_t_off_s\"])\n"
        "                if _cc > int(diag_out.get(\"a1b_max_chain_cnt\", 0)):\n"
        "                    diag_out[\"a1b_max_chain_cnt\"] = _cc\n"
        "                if _cspan > float(diag_out.get(\"a1b_max_chain_span_s\", 0.0)):\n"
        "                    diag_out[\"a1b_max_chain_span_s\"] = _cspan\n"
        "            return True\n"
        "    if use_fp3 and is_active_restrike and (pre_tot is not None):\n",
        "w_a1b_post",
    )

    ns = dict(g04_s1_mod.__dict__)
    exec(compile(src, "<wallach_echo_veto_g05s1>", "exec"), ns)
    _COMPILED_WALLACH_SRC = src
    _COMPILED_WALLACH = ns["_wallach_echo_veto_g04s1"]
    return _COMPILED_WALLACH


def _get_anchor_onset_10ms_g05s1(s3b_mod: Any) -> Any:
    """Compile `anchor_onset_10ms_g05s1` once from frozen `g02_s3b.anchor_onset_10ms`."""
    global _COMPILED_ANCHOR, _COMPILED_ANCHOR_SRC
    if _COMPILED_ANCHOR is not None:
        return _COMPILED_ANCHOR
    src = inspect.getsource(s3b_mod.anchor_onset_10ms)

    src = _replace_once(
        src,
        "    w0_lo: float,\n"
        "    is_restrike: bool = False,\n"
        ") -> float:\n",
        "    w0_lo: float,\n"
        "    is_restrike: bool = False,\n"
        "    return_hit: bool = False,\n"
        "    use_a2b_fe10_flp: bool = False,\n"
        "    diag_out: Optional[Dict[str, Any]] = None,\n"
        ") -> Any:\n",
        "a_sig",
    )
    src = _replace_once(
        src,
        "    if chosen_res is None or not chosen_bands:\n"
        "        return t_det\n",
        "    if chosen_res is None or not chosen_bands:\n"
        "        return (float(t_det), False) if return_hit else t_det\n",
        "a_ret_nores",
    )
    src = _replace_once(
        src,
        "        if w_lo_use >= w_hi:\n"
        "            return float(min(max(t_det, w_lo), w_hi))\n",
        "        if w_lo_use >= w_hi:\n"
        "            _fb_rs = float(min(max(t_det, w_lo), w_hi))\n"
        "            return (_fb_rs, False) if return_hit else _fb_rs\n",
        "a_ret_rs",
    )
    src = _replace_once(
        src,
        "    if tau_50 is None:\n"
        "        return float(min(max(t_det, w_lo), w_hi))\n"
        "    return float(tau_50)\n",
        "    if tau_50 is None:\n"
        "        if use_a2b_fe10_flp and (not is_restrike) and (chosen_res in (\"short\", \"mid\")) and (int(times_10.size) > 0):\n"
        "            _a2b_v = _estimate_a2b_flp_onset(times_10, amp, t_det, hard_right, fl_p, chosen_res, diag_out)\n"
        "            if _a2b_v is not None:\n"
        "                return (float(_a2b_v), False) if return_hit else float(_a2b_v)\n"
        "        _fb_t50 = float(min(max(t_det, w_lo), w_hi))\n"
        "        return (_fb_t50, False) if return_hit else _fb_t50\n"
        "    return (float(tau_50), True) if return_hit else float(tau_50)\n",
        "a_ret_t50",
    )

    ns = dict(s3b_mod.__dict__)
    ns["_estimate_a2b_flp_onset"] = estimate_a2b_flp_onset
    exec(compile(src, "<anchor_onset_10ms_g05s1>", "exec"), ns)
    _COMPILED_ANCHOR_SRC = src
    _COMPILED_ANCHOR = ns["anchor_onset_10ms"]
    return _COMPILED_ANCHOR


def _get_track_notes_g05s1(par: Dict[str, Any]) -> Any:
    """Compile `track_notes_g05s1` once on top of frozen `g04_s3._COMPILED_TRACK_SRC`."""
    global _COMPILED_TRACK, _COMPILED_TRACK_SRC
    if _COMPILED_TRACK is not None:
        return _COMPILED_TRACK
    g04_s1 = par["g04_s1"]
    g04_s3 = par["g04_s3"]
    s3b_mod = par["s3b"]
    g04_s3._get_track_notes_g04s3(g04_s1)
    src = str(g04_s3._COMPILED_TRACK_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled track_notes_g04s3 source.")

    wallach_fn = _get_wallach_echo_veto_g05s1(g04_s1)
    anchor_fn = _get_anchor_onset_10ms_g05s1(s3b_mod)

    # 1. Signature: add explicit s1_cfg
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s1_cfg: Optional[Any] = None,\n) -> Any:\n",
        "t_sig",
    )

    # 2. Resolution sets (`sub` & `low`) alongside `short` & `mid` (`g04_s1:L1050-1051`)
    src = _replace_once(
        src,
        "    res_idx_short_set = {int(x) for x in bank.res_idx[\"short\"]}\n"
        "    res_idx_mid_set = {int(x) for x in bank.res_idx[\"mid\"]}\n",
        "    res_idx_short_set = {int(x) for x in bank.res_idx[\"short\"]}\n"
        "    res_idx_mid_set = {int(x) for x in bank.res_idx[\"mid\"]}\n"
        "    res_idx_low_set = {int(x) for x in bank.res_idx[\"low\"]}\n"
        "    res_idx_sub_set = {int(x) for x in bank.res_idx[\"sub\"]}\n",
        "t_res_sets",
    )

    # 3. Diagnostic counters & local flags (`_s1_*`)
    src = _replace_once(
        src,
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n",
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n"
        "    _s1_a1a = bool(getattr(s1_cfg, 'use_a1a_innov', False))\n"
        "    _s1_a1b = bool(getattr(s1_cfg, 'use_a1b_tail_veto', False))\n"
        "    _s1_a2a = bool(getattr(s1_cfg, 'use_a2a_h1_bt', False))\n"
        "    _s1_a2b = bool(getattr(s1_cfg, 'use_a2b_fe10_flp', False))\n"
        "    _s1_a3 = bool(getattr(s1_cfg, 'use_a3_vib_bridge', False))\n"
        "    diag['n_a1a_innov_admit'] = 0\n"
        "    diag['n_a1a_tail_blocked'] = 0\n"
        "    diag['n_a1b_tail_veto_rs'] = 0\n"
        "    diag['n_a1b_tail_veto_post'] = 0\n"
        "    diag['a1b_max_chain_cnt'] = 0\n"
        "    diag['a1b_max_chain_span_s'] = 0.0\n"
        "    diag['n_a2a_bt'] = 0\n"
        "    diag['n_a2a_bt_low'] = 0\n"
        "    diag['n_a2a_bt_mid_short'] = 0\n"
        "    diag['n_a2b_flp'] = 0\n"
        "    diag['n_a2b_rej_rt'] = 0\n"
        "    diag['n_a3_vib_merges'] = 0\n"
        "    diag['a3_merge_pol_cd'] = []\n"
        "    diag['a3_merge_ild_diff'] = []\n"
        "    diag['a3_merge_gap_ms'] = []\n",
        "t_diag",
    )

    # 4. Record `_note_orig_t_off_s` on note close (only when `_s1_a1b` is True) for true chain-span tracking
    src = _replace_once(
        src,
        "        if k in last_tap:\n"
        "            last_tap[k][\"t_off_s\"] = off_clamped\n",
        "        if k in last_tap:\n"
        "            last_tap[k][\"t_off_s\"] = off_clamped\n"
        "            if _s1_a1b:\n"
        "                last_tap[k][\"_note_orig_t_off_s\"] = off_clamped\n",
        "t_close_orig",
    )

    # 5. `S1-A2a` & `S1-A2b` inside `_admit_note` `else:` (`t > 0`, `g04_s1:L1455-1469`)
    src = _replace_once(
        src,
        "                on_s = anchor_onset_10ms(\n"
        "                    k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,\n"
        "                    pol_unit=pol_unit, w_h=w_h, fe10=fe10,\n"
        "                    key_h10=key_h10, key_h6=key_h6,\n"
        "                    res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                    bmask_guard=bmask_guard, active=active, finished_events=finished_events,\n"
        "                    fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,\n"
        "                )\n"
        "                if abs(on_s - t_det) > 1e-4:\n"
        "                    diag[\"n_s50_snaps\"] += 1\n",
        "                if _s1_a2a or _s1_a2b:\n"
        "                    on_s, _s50_hit = _anchor_onset_10ms_g05s1(\n"
        "                        k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,\n"
        "                        pol_unit=pol_unit, w_h=w_h, fe10=fe10,\n"
        "                        key_h10=key_h10, key_h6=key_h6,\n"
        "                        res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                        bmask_guard=bmask_guard, active=active, finished_events=finished_events,\n"
        "                        fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,\n"
        "                        return_hit=True, use_a2b_fe10_flp=_s1_a2b, diag_out=diag,\n"
        "                    )\n"
        "                else:\n"
        "                    on_s = anchor_onset_10ms(\n"
        "                        k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,\n"
        "                        pol_unit=pol_unit, w_h=w_h, fe10=fe10,\n"
        "                        key_h10=key_h10, key_h6=key_h6,\n"
        "                        res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                        bmask_guard=bmask_guard, active=active, finished_events=finished_events,\n"
        "                        fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,\n"
        "                    )\n"
        "                    _s50_hit = True\n"
        "                if _s50_hit and abs(on_s - t_det) > 1e-4:\n"
        "                    diag[\"n_s50_snaps\"] += 1\n"
        "                if _s1_a2a and (t > first_act) and (not _s50_hit) and (b1_n not in res_idx_sub_set) and (float(sf_tot[t]) < 0.30):\n"
        "                    _a2a_on = _estimate_a2a_h1_onset(P_tot[:, b1_n], times, t, t_det, floor_hom)\n"
        "                    if _a2a_on is not None:\n"
        "                        on_s = _a2a_on\n"
        "                        diag[\"n_a2a_bt\"] += 1\n"
        "                        if b1_n in res_idx_low_set:\n"
        "                            diag[\"n_a2a_bt_low\"] += 1\n"
        "                        else:\n"
        "                            diag[\"n_a2a_bt_mid_short\"] += 1\n",
        "t_admit_a2",
    )

    # 6. `S1-A1b` call site (a): Step 5B `_run_step5b_restrike` (`g04_s1:L1720-1723`)
    src = _replace_once(
        src,
        "            if _wallach_echo_veto_g04s1(\n"
        "                k, t_s, tot_r, hi_r, vl_r, vr_r, pol_inc, None, cd_k_r, last_tap, floor_hom,\n"
        "                _cos_dist, is_active_restrike=True, pre_tot=pre_tot_r, pre_hi=pre_hi_r, use_fp3=c.use_fp3_wallach,\n"
        "            ):\n",
        "            if _s1_a1b:\n"
        "                _t_pe_5b = min(T, max(t + 2, min(t_post_r, t_next)))\n"
        "                _t_pl_5b = max(0, t - 3)\n"
        "                _ph1_post_5b = float(np.mean(P_tot[t + 1 : _t_pe_5b, b1_k])) if (t + 1 < _t_pe_5b) else float(P_tot[t, b1_k])\n"
        "                _ph1_pre_5b = float(np.mean(P_tot[_t_pl_5b:t, b1_k])) if (t > _t_pl_5b) else 0.0\n"
        "            else:\n"
        "                _ph1_post_5b = None\n"
        "                _ph1_pre_5b = None\n"
        "            if _wallach_echo_veto_g04s1(\n"
        "                k, t_s, tot_r, hi_r, vl_r, vr_r, pol_inc, None, cd_k_r, last_tap, floor_hom,\n"
        "                _cos_dist, is_active_restrike=True, pre_tot=pre_tot_r, pre_hi=pre_hi_r, use_fp3=c.use_fp3_wallach,\n"
        "                p_h1_post=_ph1_post_5b, p_h1_pre=_ph1_pre_5b, diag_out=diag, use_a1b_tail_veto=_s1_a1b,\n"
        "            ):\n",
        "t_5b_a1b",
    )

    # 7. `S1-A1a` `elif` strictly after `g04_s1:L2284` (`g4.use_r2b_ii_anov`)
    src = _replace_once(
        src,
        "                        async_nov_p1.add(k)\n"
        "                        diag[\"n_r2b_anov_adds\"] += 1\n",
        "                        async_nov_p1.add(k)\n"
        "                        diag[\"n_r2b_anov_adds\"] += 1\n"
        "                    elif _s1_a1a and (t >= 5):\n"
        "                        _cd_h1_a1a = float(np.max(cd_norm[t:t_cd_p1, b1_k]))\n"
        "                        _a1a_ok, _, _ = _eval_a1a_innovation(\n"
        "                            P_fast[t - 5 : t, b1_k], t, t_post_end,\n"
        "                            p1_post, p1_pre, tb1_post, h1_post_max,\n"
        "                            float(V_rev[b1_k]), _cd_h1_a1a, dop1,\n"
        "                            t - last_key_close_f.get(k, -999), floor_hom,\n"
        "                        )\n"
        "                        if _a1a_ok:\n"
        "                            if _is_decaying_tail_blocked(k, t, tb1_post):\n"
        "                                diag[\"n_a1a_tail_blocked\"] += 1\n"
        "                            else:\n"
        "                                async_nov_p1.add(k)\n"
        "                                diag[\"n_a1a_innov_admit\"] += 1\n",
        "t_5a_a1a",
    )

    # 8. `S1-A1b` call site (b): Step 7b (`g04_s1:L2456-2465`)
    src = _replace_once(
        src,
        "                ph1_post_n = (float(np.mean(P_tot[t + 1 : t_post_end, b1_nn])) if (t + 1 < t_post_end) else float(P_tot[t, b1_nn])) if g4.use_r1_plate else 0.0\n"
        "                ph1_pre_n = (float(np.mean(P_tot[t_pre_lo:t, b1_nn])) if (t > t_pre_lo) else 0.0) if g4.use_r1_plate else 0.0\n"
        "                shared_7b = any((ko != k_new) and bool(key_h_hi_set[k_new] & key_h6_set[ko]) for ko in s_new_7b) if g4.use_r1_plate else False\n"
        "                if _wallach_echo_veto_g04s1(\n"
        "                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],\n"
        "                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                    use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,\n"
        "                    fast_jump_db=fj_n, has_shared_other_new=shared_7b,\n"
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag,\n"
        "                ):\n",
        "                _need_ph1_7b = g4.use_r1_plate or _s1_a1b\n"
        "                ph1_post_n = (float(np.mean(P_tot[t + 1 : t_post_end, b1_nn])) if (t + 1 < t_post_end) else float(P_tot[t, b1_nn])) if _need_ph1_7b else None\n"
        "                ph1_pre_n = (float(np.mean(P_tot[t_pre_lo:t, b1_nn])) if (t > t_pre_lo) else 0.0) if _need_ph1_7b else None\n"
        "                shared_7b = any((ko != k_new) and bool(key_h_hi_set[k_new] & key_h6_set[ko]) for ko in s_new_7b) if g4.use_r1_plate else False\n"
        "                if _wallach_echo_veto_g04s1(\n"
        "                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],\n"
        "                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                    use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,\n"
        "                    fast_jump_db=fj_n, has_shared_other_new=shared_7b,\n"
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag, use_a1b_tail_veto=_s1_a1b,\n"
        "                ):\n",
        "t_7b_a1b",
    )

    # 9. `S1-A1b` call site (c): Step 8 (`g04_s1:L2578-2587`)
    src = _replace_once(
        src,
        "                        ph1_post_r = (float(np.mean(P_tot[t + 1 : t_post_end, b1_r])) if (t + 1 < t_post_end) else float(P_tot[t, b1_r])) if g4.use_r1_plate else 0.0\n"
        "                        ph1_pre_r = (float(np.mean(P_tot[t_pre_lo:t, b1_r])) if (t > t_pre_lo) else 0.0) if g4.use_r1_plate else 0.0\n"
        "                        shared_8 = any((ko != k_r) and bool(key_h_hi_set[k_r] & key_h6_set[ko]) for ko in s_new_8) if g4.use_r1_plate else False\n"
        "                        if _wallach_echo_veto_g04s1(\n"
        "                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],\n"
        "                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                            use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_r, dop_n=dop_r_w, disp_n=disp_r_w,\n"
        "                            fast_jump_db=fj_r, has_shared_other_new=shared_8,\n"
        "                            p_h1_post=ph1_post_r, p_h1_pre=ph1_pre_r, diag_out=diag,\n"
        "                        ):\n",
        "                        _need_ph1_8 = g4.use_r1_plate or _s1_a1b\n"
        "                        ph1_post_r = (float(np.mean(P_tot[t + 1 : t_post_end, b1_r])) if (t + 1 < t_post_end) else float(P_tot[t, b1_r])) if _need_ph1_8 else None\n"
        "                        ph1_pre_r = (float(np.mean(P_tot[t_pre_lo:t, b1_r])) if (t > t_pre_lo) else 0.0) if _need_ph1_8 else None\n"
        "                        shared_8 = any((ko != k_r) and bool(key_h_hi_set[k_r] & key_h6_set[ko]) for ko in s_new_8) if g4.use_r1_plate else False\n"
        "                        if _wallach_echo_veto_g04s1(\n"
        "                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],\n"
        "                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                            use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_r, dop_n=dop_r_w, disp_n=disp_r_w,\n"
        "                            fast_jump_db=fj_r, has_shared_other_new=shared_8,\n"
        "                            p_h1_post=ph1_post_r, p_h1_pre=ph1_pre_r, diag_out=diag, use_a1b_tail_veto=_s1_a1b,\n"
        "                        ):\n",
        "t_8_a1b",
    )

    # 10. `S1-A3` post-loop vibrato gap bridge immediately before `assign_tracks_s3b` (`g04_s1:L2600-2606`)
    src = _replace_once(
        src,
        "    if g4.use_r3_swell and len(finished_events) >= 2:\n"
        "        finished_events, n_bm = bridge_same_pitch_gaps_g04s1(\n"
        "            finished_events, times, sf_tot, cd_norm, P_fast, key_h6, _norm_pol6,\n"
        "        )\n"
        "        diag[\"n_r3b_merges\"] = int(n_bm)\n",
        "    if g4.use_r3_swell and len(finished_events) >= 2:\n"
        "        finished_events, n_bm = bridge_same_pitch_gaps_g04s1(\n"
        "            finished_events, times, sf_tot, cd_norm, P_fast, key_h6, _norm_pol6,\n"
        "        )\n"
        "        diag[\"n_r3b_merges\"] = int(n_bm)\n"
        "    elif _s1_a3 and len(finished_events) >= 2:\n"
        "        finished_events, _n_a3m, _a3_ms = _bridge_same_pitch_gaps_g05s1(\n"
        "            finished_events, times, sf_tot, P_fast, P_tot, P_bg,\n"
        "            key_h6, h1_band, floor_hom, _overlap_idx, _norm_pol6, _cos_dist,\n"
        "        )\n"
        "        diag[\"n_a3_vib_merges\"] = int(_n_a3m)\n"
        "        diag[\"a3_merge_pol_cd\"] = _a3_ms[\"pol_cd\"]\n"
        "        diag[\"a3_merge_ild_diff\"] = _a3_ms[\"ild_diff\"]\n"
        "        diag[\"a3_merge_gap_ms\"] = _a3_ms[\"gap_ms\"]\n",
        "t_a3_bridge",
    )

    ns = dict(g04_s1.__dict__)
    ns["_is_flanked_12"] = g04_s3.is_flanked_12
    ns["_eval_b2_cand"] = g04_s3.eval_b2_candidate
    ns["_eval_d2_cand"] = g04_s3.eval_d2_candidate
    ns["_wallach_echo_veto_g04s1"] = wallach_fn
    ns["_anchor_onset_10ms_g05s1"] = anchor_fn
    ns["_eval_a1a_innovation"] = eval_a1a_innovation
    ns["_estimate_a2a_h1_onset"] = estimate_a2a_h1_onset
    ns["_bridge_same_pitch_gaps_g05s1"] = bridge_same_pitch_gaps_g05s1
    exec(compile(src, "<track_notes_g05s1>", "exec"), ns)
    _COMPILED_TRACK_SRC = src
    _COMPILED_TRACK = ns["track_notes_g04s1"]
    return _COMPILED_TRACK


# =============================================================================
# 3. PUBLIC ENTRYPOINT (`run_g05s1_track`)
# =============================================================================
def run_g05s1_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    s2_cfg: Any,
    s3b_cfg: Any,
    g4_cfg: Any,
    s3_cfg: Any,
    s1_cfg: Optional[G05S1Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    require_b3_exact: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop `G05-S1` tracker with mandatory quintuple caller guard & fresh `s3a_cache`.

    Always defaults to `proxy_cache=None` so blind callers cannot inadvertently enable caching.
    Runs the compiled `track_notes_g05s1` even when all `5` `G05S1Config` flags are `False` so
    `s1_0_b3_parity` exercises the exact compiled code path.
    """
    par = parents or load_parents(verify_sha=True)
    validate_quintuple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, s3_cfg, s1_cfg, par, require_b3_exact=require_b3_exact)
    assert s1_cfg is not None
    g03_s2 = par["g03_s2"]
    g04_s3 = par["g04_s3"]
    g03_s2.assert_cal_compatible(cal, require_g03=True)

    fe = fe_in if fe_in is not None else par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=int(s2_cfg.max_poly))
    s3_par = {k: par[k] for k in par if k != "g04_s3"}
    proxy = g04_s3.S3aProxyG04S3(
        s3_par, s2_cfg=s2_cfg, f3_cfg=f3_cfg, s3_cfg=s3_cfg,
        nmf_model=None, causal_builder=None, proxy_cache=proxy_cache,
    )
    call_parents = {"b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"], "s3a": proxy, "s3b": par["s3b"]}
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}

    tr_fn = _get_track_notes_g05s1(par)
    ev_raw, grid_100, tr_diag = tr_fn(
        wav, bank, cal, cfg=s3b_cfg, return_frame_grid_100ms=bool(return_grid),
        parents=call_parents, fe_in=fe, fe10_in=fe10_in,
        s3a_cache=fresh_cache, return_diagnostics=True,
        g4_cfg=g4_cfg, s3_cfg=s3_cfg, s1_cfg=s1_cfg,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "s2_cfg": dataclasses.asdict(s2_cfg),
        "g4_cfg": dataclasses.asdict(g4_cfg),
        "s3_cfg": dataclasses.asdict(s3_cfg),
        "s1_cfg": dataclasses.asdict(s1_cfg),
        "causality": s1_cfg.causality_tag(s3_cfg),
        "pins": list(PIN_IDS),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    return events, grid_100, diag


# =============================================================================
# 4. DETERMINISTIC SELFTEST (`>= 24` TESTS, `0` REAL AUDIO, `0` BLIND ACCESS)
# =============================================================================
def _make_synth_env(
    sr: int,
    dur_s: float,
    notes: Sequence[Tuple[int, float, float, float, float, float, float]],
    b1: Any,
) -> np.ndarray:
    """Deterministic stereo additive synth (`(pitch, t0, t1, pan, amp, atk_s, rel_s)`)."""
    n = int(round(dur_s * sr))
    w = np.zeros((n, 2), dtype=np.float64)
    for k, t0, t1, pan, amp, atk_s, rel_s in notes:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        if i1 <= i0:
            continue
        tt = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        f0 = float(b1.midi_to_hz(k))
        sig = np.sin(2.0 * math.pi * f0 * tt)
        for h in range(2, 7):
            if h * f0 >= 0.45 * sr:
                break
            sig += (1.0 / float(h ** 1.4)) * np.sin(2.0 * math.pi * h * f0 * tt)
        a_env = np.minimum(1.0, tt / max(atk_s, 1e-4))
        r_env = np.minimum(1.0, np.maximum(0.0, (t1 - t0) - tt) / max(rel_s, 1e-4))
        sig *= float(amp) * a_env * r_env
        gl = math.cos(0.25 * math.pi * (1.0 + pan))
        gr = math.sin(0.25 * math.pi * (1.0 + pan))
        w[i0:i1, 0] += gl * sig
        w[i0:i1, 1] += gr * sig
    return w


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


def run_selftest() -> int:
    """Run deterministic `G05-S1` self-test suite (`>= 24` checks, `0` real audio, `0` blind access)."""
    assert __debug__, "Selftest must NOT run with -O!"
    t0_all = time.perf_counter()
    results: List[Tuple[int, str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        idx = len(results) + 1
        results.append((idx, name, bool(ok), detail))
        print(f"  [{idx:02d}] {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""), flush=True)

    br = Path(__file__).resolve().parents[2]
    self_p = Path(__file__).resolve()
    raw_src = self_p.read_text(encoding="utf-8")

    # 1. AST pure import (no top-level expressions except module docstring at index 0)
    tree = ast.parse(raw_src)
    top_e = [
        n.lineno for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    chk("ast_top_expr_empty", top_e == [], f"top={top_e}")

    # 2. Zero raw private directory literal & allow_pickle=False
    priv_lit = "custodian_" + "private"
    has_priv = priv_lit in raw_src
    bad_pk = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg == "allow_pickle"
        and not (isinstance(n.value, ast.Constant) and n.value.value is False)
    ]
    chk("no_priv_literal_and_pickle_false", (not has_priv) and (bad_pk == []), f"priv={has_priv}, bad_pk={bad_pk}")

    # 3. Default proxy_cache=None on all public entrypoints
    sig_run = inspect.signature(run_g05s1_track)
    chk("proxy_cache_default_none", sig_run.parameters["proxy_cache"].default is None, f"default={sig_run.parameters['proxy_cache'].default}")

    # 4. LF-only check
    chk("lf_only_cr0", b"\r" not in self_p.read_bytes(), "cr=0")

    # 5. Audit hook negative tests (without polluting global hook yet)
    hk = _make_audit_hook("TEST")
    bad_paths = [
        f"x/{priv_lit}/a.json",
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
            hk("open", (bp,))
            hk_ok = False
        except PermissionError:
            pass
    chk("audit_hook_blocks_forbidden", hk_ok, f"{len(bad_paths)}/{len(bad_paths)}")

    install_blind_guard("G05_S1_SELFTEST")

    # 6. All 10/10 frozen observer SHAs + protocol v1.1 SHA
    bad_shas = [k for k, (rel, exp) in FROZEN_10_PATHS.items() if sha256_file(br / rel) != exp]
    proto_ok = sha256_file(br / PROTOCOL_V11_REL) == PROTOCOL_V11_SHA
    chk("frozen_10_and_protocol_shas", (bad_shas == []) and proto_ok, f"bad={bad_shas}, proto={proto_ok}")

    # 7. Load parents & compile patched tracker
    par = load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_b3 = make_b3_base_cfgs(par)
    tr_fn = _get_track_notes_g05s1(par)
    wallach_fn = _get_wallach_echo_veto_g05s1(par["g04_s1"])
    anchor_fn = _get_anchor_onset_10ms_g05s1(par["s3b"])
    chk("compile_all_patched_fns", callable(tr_fn) and callable(wallach_fn) and callable(anchor_fn), "3/3 compiled")

    # 8. G05S1Config defaults & mutual exclusion (use_a2a & use_a2b)
    c0 = G05S1Config()
    def_ok = (not c0.any_enabled()) and (c0.causality_tag(s3_b3) == "frame-local-f3kron")
    def_ok = def_ok and (G05S1Config(use_a2a_h1_bt=True).causality_tag(s3_b3) == "frame-local-f3kron+env-bt")
    me_a2 = False
    try:
        G05S1Config(use_a2a_h1_bt=True, use_a2b_fe10_flp=True)
    except ValueError:
        me_a2 = True
    chk("config_defaults_and_a2_mutex", def_ok and me_a2, f"def={def_ok}, mutex={me_a2}")

    # 9. Quintuple caller guard: rejects None, wrong s1_cfg, wrong B3 flag, and r3_swell & a3 mutex
    qg_ok = True
    try:
        validate_quintuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_b3, None, par)
        qg_ok = False
    except ValueError:
        pass
    try:
        g4_r3 = dataclasses.replace(g4_core, use_r3_swell=True)
        validate_quintuple_caller_guard(s3b_win, g4_r3, s2_skirt, s3_b3, G05S1Config(use_a3_vib_bridge=True), par)
        qg_ok = False
    except ValueError as exc:
        if "use_r3_swell" not in str(exc):
            qg_ok = False
    try:
        g4_r3 = dataclasses.replace(g4_core, use_r3_swell=True)
        validate_quintuple_caller_guard(s3b_win, g4_r3, s2_skirt, s3_b3, G05S1Config(use_a3_vib_bridge=True), par, require_b3_exact=False)
        qg_ok = False
    except ValueError as exc:
        if "use_r3_swell" not in str(exc):
            qg_ok = False
    try:
        s3_bad = dataclasses.replace(s3_b3, use_b2_am_cd=True)
        validate_quintuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_bad, c0, par, require_b3_exact=True)
        qg_ok = False
    except ValueError:
        pass
    chk("quintuple_guard_and_r3_a3_mutex", qg_ok, "None/r3+a3/b3_exact rejected")

    # 10. A1a unit test: expected-decay innovation fires on arrested decay, rejects flat drone
    fl = 1e-12
    # -2 dB/hop decay for 5 hops: [-10, -12, -14, -16, -18] dB -> mean -14 dB, sl = -2.0 dB/hop
    # dt_mid = 5.0 (t_post_end = t + 4) -> y_exp = -24 dB; p1_post = -18 dB -> innov = +6 dB >= 5.0
    pre_dec = 10.0 ** (np.array([-10.0, -12.0, -14.0, -16.0, -18.0]) / 10.0)
    ok_dec, sl_dec, inn_dec = eval_a1a_innovation(
        pre_dec, 10, 14, 10.0 ** (-1.8), 10.0 ** (-1.8), 12.0, 1.0, 1e-6, 0.35, 0.80, 5, fl
    )
    ok_flat, sl_flat, _ = eval_a1a_innovation(
        np.full(5, 1e-2), 10, 14, 1e-2, 1e-2, 12.0, 1.0, 1e-6, 0.35, 0.80, 5, fl
    )
    ok_cd0, _, _ = eval_a1a_innovation(
        pre_dec, 10, 14, 10.0 ** (-1.8), 10.0 ** (-1.8), 12.0, 1.0, 1e-6, 0.10, 0.80, 5, fl
    )
    chk(
        "a1a_ols_decay_vs_flat_and_cd",
        ok_dec and (abs(sl_dec + 2.0) < 1e-6) and (abs(inn_dec - 6.0) < 1e-3) and (not ok_flat) and (not ok_cd0),
        f"sl={sl_dec:.3f}, inn={inn_dec:.3f}, flat={ok_flat}, cd0={ok_cd0}",
    )

    # 11. A1a dynamic dt_mid (t_post_end = t+2 -> 4.0, t+3 -> 4.5, t+4 -> 5.0, t+1 -> 3.0)
    _, _, inn_2 = eval_a1a_innovation(pre_dec, 10, 12, 10.0 ** (-1.8), 10.0 ** (-1.8), 12.0, 1.0, 1e-6, 0.35, 0.80, 5, fl)
    _, _, inn_3 = eval_a1a_innovation(pre_dec, 10, 13, 10.0 ** (-1.8), 10.0 ** (-1.8), 12.0, 1.0, 1e-6, 0.35, 0.80, 5, fl)
    _, _, inn_1 = eval_a1a_innovation(pre_dec, 10, 11, 10.0 ** (-1.8), 10.0 ** (-1.8), 12.0, 1.0, 1e-6, 0.35, 0.80, 5, fl)
    chk(
        "a1a_dynamic_dt_mid",
        abs(inn_1 - 2.0) < 1e-3 and abs(inn_2 - 4.0) < 1e-3 and abs(inn_3 - 5.0) < 1e-3,
        f"inn(1,2,3,4)=({inn_1:.2f},{inn_2:.2f},{inn_3:.2f},{inn_dec:.2f})",
    )

    # 12. A1a scale invariance & fresh `_cd_h1_a1a` (no reference to guarded-branch `cd_h1_k`)
    g2 = 16.0
    ok_sc, sl_sc, inn_sc = eval_a1a_innovation(
        pre_dec * g2, 10, 14, 10.0 ** (-1.8) * g2, 10.0 ** (-1.8) * g2, 12.0, g2, 1e-6 * g2, 0.35, 0.80, 5, fl * g2
    )
    a1a_block = _COMPILED_TRACK_SRC.split("elif _s1_a1a and (t >= 5):", 1)[1].split("# 5B + 6 + 7", 1)[0]
    fresh_cd_ok = ("_cd_h1_a1a = float(np.max(cd_norm[t:t_cd_p1, b1_k]))" in a1a_block) and ("cd_h1_k" not in a1a_block)
    chk(
        "a1a_scale_inv_and_fresh_cd_h1",
        ok_sc and abs(sl_sc - sl_dec) < 1e-12 and abs(inn_sc - inn_dec) < 1e-12 and fresh_cd_ok,
        f"fresh_cd={fresh_cd_ok}, d_inn={abs(inn_sc - inn_dec):.2e}",
    )

    # 13. A1b fail-safe None (never vetoes when p_h1_post/pre is None, even with use_a1b_tail_veto=True)
    pol0 = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    lt_none = {60: {"t_s": 0.5, "t_off_s": 0.8, "tot": 10.0, "hi_ratio": 0.5, "pol6": pol0.copy(), "orig_ch": 0, "orig_lr": (5.0, 5.0), "w_h6": np.ones(6) / 6.0, "h1_peak": 5.0}}
    dg_n: Dict[str, Any] = {}
    v_none_pc = wallach_fn(60, 1.0, 9.0, 8.0, 4.5, 4.5, pol0, None, 0.9, lt_none, fl, par["b1"]._cos_dist, is_active_restrike=False, use_r1=True, p_h1_post=None, p_h1_pre=None, diag_out=dg_n, use_a1b_tail_veto=True)
    v_none_rs = wallach_fn(60, 1.0, 9.0, 8.0, 4.5, 4.5, pol0, None, 0.9, lt_none, fl, par["b1"]._cos_dist, is_active_restrike=True, p_h1_post=None, p_h1_pre=None, diag_out=dg_n, use_a1b_tail_veto=True)
    chk("a1b_none_failsafe", (not v_none_pc) and (not v_none_rs), f"pc={v_none_pc}, rs={v_none_rs}")

    # 14. A1b active-restrike veto fires at dt_on = 0.9273 s > 0.62 s (M8_04 regression guard!) & leaves prev untouched
    lt_rs = {47: {"t_s": 1.0023, "t_off_s": None, "tot": 10.0, "hi_ratio": 0.5, "pol6": pol0.copy(), "orig_ch": 0, "orig_lr": (5.0, 5.0), "w_h6": np.ones(6) / 6.0, "h1_peak": 10.0}}
    dg_rs: Dict[str, Any] = {}
    v_rs_off = wallach_fn(47, 1.9296, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_rs, fl, par["b1"]._cos_dist, is_active_restrike=True, pre_tot=15.0, use_fp3=True, p_h1_post=0.48, p_h1_pre=0.68, diag_out=dg_rs, use_a1b_tail_veto=False)
    lt_rs2 = {47: dict(lt_rs[47])}
    v_rs_on = wallach_fn(47, 1.9296, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_rs2, fl, par["b1"]._cos_dist, is_active_restrike=True, pre_tot=15.0, use_fp3=True, p_h1_post=0.48, p_h1_pre=0.68, diag_out=dg_rs, use_a1b_tail_veto=True)
    untouched = (lt_rs2[47]["t_off_s"] is None) and (lt_rs2[47]["tot"] == 10.0) and (lt_rs2[47]["h1_peak"] == 10.0)
    chk("a1b_active_restrike_gt_062s", (not v_rs_off) and v_rs_on and untouched and dg_rs.get("n_a1b_tail_veto_rs") == 1, f"off={v_rs_off}, on={v_rs_on}, untouched={untouched}")

    # 15. A1b post-close chaining (updates t_off_s ONLY, preserves tot & h1_peak, tracks chain count/span)
    lt_pc = {34: {"t_s": 0.20, "t_off_s": 0.50, "_note_orig_t_off_s": 0.50, "tot": 10.0, "hi_ratio": 0.5, "pol6": pol0.copy(), "orig_ch": 0, "orig_lr": (5.0, 5.0), "w_h6": np.ones(6) / 6.0, "h1_peak": 10.0}}
    dg_pc: Dict[str, Any] = {}
    v1 = wallach_fn(34, 0.89, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_pc, fl, par["b1"]._cos_dist, is_active_restrike=False, p_h1_post=0.52, p_h1_pre=0.91, diag_out=dg_pc, use_a1b_tail_veto=True)
    v2 = wallach_fn(34, 1.4226, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_pc, fl, par["b1"]._cos_dist, is_active_restrike=False, p_h1_post=0.27, p_h1_pre=0.44, diag_out=dg_pc, use_a1b_tail_veto=True)
    pc_ok = v1 and v2 and (lt_pc[34]["t_off_s"] == 1.4226) and (lt_pc[34]["tot"] == 10.0) and (lt_pc[34]["h1_peak"] == 10.0)
    pc_ok = pc_ok and (dg_pc.get("n_a1b_tail_veto_post") == 2) and (dg_pc.get("a1b_max_chain_cnt") == 2) and (abs(dg_pc.get("a1b_max_chain_span_s", 0.0) - 0.9226) < 1e-9)
    chk("a1b_post_close_chain_and_preserve", pc_ok, f"cnt={dg_pc.get('a1b_max_chain_cnt')}, span={dg_pc.get('a1b_max_chain_span_s', 0.0):.4f}")

    # 16. A1b post-close respects dt <= 0.62 s and rejects rising H1
    lt_pc2 = {34: {"t_s": 0.20, "t_off_s": 0.50, "tot": 10.0, "hi_ratio": 0.5, "pol6": pol0.copy(), "orig_ch": 0, "orig_lr": (5.0, 5.0), "w_h6": np.ones(6) / 6.0, "h1_peak": 10.0}}
    v_late = wallach_fn(34, 1.20, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_pc2, fl, par["b1"]._cos_dist, is_active_restrike=False, p_h1_post=0.20, p_h1_pre=0.50, use_a1b_tail_veto=True)
    v_rise = wallach_fn(34, 0.80, 20.0, 15.0, 10.0, 10.0, pol0, None, 0.9, lt_pc2, fl, par["b1"]._cos_dist, is_active_restrike=False, p_h1_post=0.90, p_h1_pre=0.50, use_a1b_tail_veto=True)
    chk("a1b_post_close_bounds", (not v_late) and (not v_rise), f"late={v_late}, rise={v_rise}")

    # 17. A2a unit test: smooth slow rise pulls back <= 80 ms; abrupt step rejected; missing -4 dB uses it0+0.020
    times_u = np.arange(40, dtype=np.float64) * 0.020
    db_slow = -20.0 + 1.5 * np.arange(40, dtype=np.float64)  # +1.5 dB/hop (+75 dB/s)
    p_slow = 10.0 ** (db_slow / 10.0)
    on_a2a = estimate_a2a_h1_onset(p_slow, times_u, 15, float(times_u[15]), 1e-12)
    # At t=15 (0.300 s), db_t = 2.5, thr = -1.5 -> j=12 (db=-2.0 <= -1.5) -> 0.240 s
    db_step = np.full(40, -20.0); db_step[14:] = 0.0; db_step[15:] = np.linspace(0.0, 10.0, 25)
    on_step = estimate_a2a_h1_onset(10.0 ** (db_step / 10.0), times_u, 15, float(times_u[15]), 1e-12)
    chk(
        "a2a_slow_rise_vs_step",
        (on_a2a is not None) and abs(on_a2a - 0.240) < 1e-9 and (on_step is None),
        f"slow={on_a2a}, step={on_step}",
    )

    # 18. A2b unit test: slow ramp >= 60 ms rt fires; fast ramp in dead zone rejected & increments n_a2b_rej_rt
    t10 = np.arange(80, dtype=np.float64) * 0.010
    amp_slow = np.clip((t10 - 0.150) / 0.160, 0.0, 1.0)  # rt_20_80 = 0.096 s >= 0.060 s
    dg_a2b: Dict[str, Any] = {}
    v_a2b = estimate_a2b_flp_onset(t10, amp_slow, 0.220, 0.700, 1e-8, "short", dg_a2b)
    # tau_20 = 0.182 s
    amp_dz = np.clip((t10 - 0.170) / 0.075, 0.0, 1.0)  # rt_20_80 = 0.045 s < 0.060 s (dead zone!)
    v_dz = estimate_a2b_flp_onset(t10, amp_dz, 0.200, 0.700, 1e-8, "short", dg_a2b)
    chk(
        "a2b_flp_slow_vs_deadzone",
        (v_a2b is not None) and abs(v_a2b - 0.182) < 1e-3 and (v_dz is None) and (dg_a2b.get("n_a2b_flp") == 1) and (dg_a2b.get("n_a2b_rej_rt") == 1),
        f"slow={v_a2b}, dz={v_dz}, diag={dg_a2b}",
    )

    # 19. A2b scale invariance
    v_a2b_sc = estimate_a2b_flp_onset(t10, amp_slow * 4.0, 0.220, 0.700, 1e-8 * 16.0, "short")
    chk("a2b_scale_inv", (v_a2b is not None) and (v_a2b_sc is not None) and abs(v_a2b - v_a2b_sc) < 1e-12, f"diff={abs((v_a2b or 0) - (v_a2b_sc or 0)):.2e}")

    # 20. A3 unit test: bridges 80 ms vibrato gap, excludes 0.0 ms snap, rejects M7_06-like silent gap
    ov_fn = par["g04_s1"]._overlap_idx
    np6_fn = par["s1b"]._norm_pol6
    cd_fn = par["b1"]._cos_dist
    n_f = 100
    ts_a3 = np.arange(n_f, dtype=np.float64) * 0.020
    sf_a3 = np.full(n_f, 0.10, dtype=np.float64)
    pf_a3 = np.full((n_f, 4), 1.0, dtype=np.float64)
    pt_a3 = np.full((n_f, 4), 1.0, dtype=np.float64)
    pb_a3 = np.full((n_f, 4), 0.01, dtype=np.float64)  # TBCR = +20 dB
    # Carve M7_06-like deep silent gap around 1.20..1.24 s (frames 59..63)
    sf_a3[58:64] = 0.90; pf_a3[60:63, :] = 0.001; pt_a3[60:63, :] = 0.05; pb_a3[60:63, :] = 0.04
    kh6 = {60: [0, 1, 2, 3]}; hb1 = {60: 0}
    evs_a3 = [
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.30, "_pol6": np6_fn(np.array([0.8, 0.2, 0.4, 0, 0, 0])), "_aspec": np.ones(7) / 7.0},
        {"pitch_midi": 60, "onset_s": 0.30, "offset_s": 0.50, "_pol6": np6_fn(np.array([0.8, 0.2, 0.4, 0, 0, 0])), "_aspec": np.ones(7) / 7.0},  # 0.0 ms -> NO
        {"pitch_midi": 60, "onset_s": 0.58, "offset_s": 1.19, "_pol6": np6_fn(np.array([0.2, 0.8, 0.4, 0, 0, 0])), "_aspec": np.ones(7) / 7.0},  # 80 ms -> YES
        {"pitch_midi": 60, "onset_s": 1.23, "offset_s": 1.50, "_pol6": np6_fn(np.array([0.5, 0.5, 0.5, 0, 0, 0])), "_aspec": np.ones(7) / 7.0},  # M7_06 40 ms silent -> NO
    ]
    m_a3, nm_a3, ms_a3 = bridge_same_pitch_gaps_g05s1(evs_a3, ts_a3, sf_a3, pf_a3, pt_a3, pb_a3, kh6, hb1, fl, ov_fn, np6_fn, cd_fn)
    a3_ok = (nm_a3 == 1) and (len(m_a3) == 3) and abs(m_a3[0]["offset_s"] - 0.30) < 1e-12 and abs(m_a3[1]["onset_s"] - 0.30) < 1e-12 and abs(m_a3[1]["offset_s"] - 1.19) < 1e-12 and (len(ms_a3["ild_diff"]) == 1)
    chk("a3_vibrato_vs_0ms_and_m706", a3_ok, f"n_merges={nm_a3}, len={len(m_a3)}, ild_diff={ms_a3['ild_diff']}")

    # 21. A3 L<->R equivariance (merged _pol6 swaps L<->R cleanly, merge count & ild_diff identical)
    evs_sw = [dict(e) for e in evs_a3]
    for e in evs_sw:
        p = e["_pol6"].copy(); p[0], p[1] = p[1], p[0]; p[3] = -p[3]; e["_pol6"] = p
    m_sw, nm_sw, ms_sw = bridge_same_pitch_gaps_g05s1(evs_sw, ts_a3, sf_a3, pf_a3, pt_a3, pb_a3, kh6, hb1, fl, ov_fn, np6_fn, cd_fn)
    p_orig = m_a3[1]["_pol6"]; p_flip = m_sw[1]["_pol6"]
    a3_eq = (nm_sw == nm_a3) and abs(p_orig[0] - p_flip[1]) < 1e-12 and abs(p_orig[1] - p_flip[0]) < 1e-12 and abs(ms_a3["ild_diff"][0] - ms_sw["ild_diff"][0]) < 1e-12
    chk("a3_lr_equivariance", a3_eq, f"nm={nm_sw}, d_ild={abs(ms_a3['ild_diff'][0]-ms_sw['ild_diff'][0]):.2e}")

    # 22. Build zero-shot 48 kHz calibration & synthetic stereo clip for end-to-end checks
    s3_par = {k: par[k] for k in par if k != "g04_s3"}
    cals_g3 = par["g03_s2"].build_calibrations(s3_par)
    bank48 = cals_g3["bank48"]
    cal48 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals_g3["cal48"], parents=s3_par))
    wav = _make_synth_env(
        48000, 1.40,
        [
            (48, 0.10, 0.90, -0.45, 0.25, 0.008, 0.080),
            (64, 0.35, 1.15, +0.35, 0.22, 0.090, 0.060),
            (55, 0.65, 1.25, -0.20, 0.18, 0.010, 0.050),
        ],
        par["b1"],
    )
    fe = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
    fe10 = par["s3b"].extract_10ms_stereo_front_end(bank48, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    chk("zero_shot_cal_48k_ok", isinstance(cal48, dict) and len(cal48) > 0, f"keys={len(cal48)}")

    # 23. End-to-end exact 0.0 parity: G05S1Config(all False) == frozen g04_s3.run_g04s3_track (B3)
    s3_par = {k: par[k] for k in par if k != "g04_s3"}
    ev_b3, _, _ = par["g04_s3"].run_g04s3_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, parents=s3_par, fe_in=fe, fe10_in=fe10, return_grid=False)
    ev_s10, _, dg_s10 = run_g05s1_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, c0, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
    p_eq, p_md = _max_ev_diff(ev_b3, ev_s10)
    chk("e2e_s10_vs_frozen_b3_parity", p_eq and (p_md == 0.0) and (ev_b3 == ev_s10), f"n={len(ev_b3)}/{len(ev_s10)}, md={p_md:.2e}")

    # 24. End-to-end scale invariance (0.25x vs 4.0x) on s1_all
    c_all = G05S1Config(use_a1a_innov=True, use_a1b_tail_veto=True, use_a2a_h1_bt=True, use_a3_vib_bridge=True)
    ev_lo, _, _ = run_g05s1_track(wav * 0.25, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, c_all, parents=par, return_grid=False)
    ev_hi, _, _ = run_g05s1_track(wav * 4.0, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, c_all, parents=par, return_grid=False)
    sc_eq, sc_md = _max_ev_diff(ev_lo, ev_hi)
    chk("e2e_scale_inv_s1_all", sc_eq and (sc_md <= 1e-12) and (ev_lo == ev_hi), f"n={len(ev_lo)}/{len(ev_hi)}, md={sc_md:.2e}")

    # 25-30. End-to-end L<->R stereo-swap equivariance (<= 1e-12) across all 5 individual flags + s1_all!
    wav_sw = np.ascontiguousarray(wav[:, ::-1])
    fe_sw = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav_sw, hop_s=0.020)
    fe10_sw = par["s3b"].extract_10ms_stereo_front_end(bank48, wav_sw, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    swap_cfgs = [
        ("a1a", G05S1Config(use_a1a_innov=True)),
        ("a1b", G05S1Config(use_a1b_tail_veto=True)),
        ("a2a", G05S1Config(use_a2a_h1_bt=True)),
        ("a2b", G05S1Config(use_a2b_fe10_flp=True)),
        ("a3", G05S1Config(use_a3_vib_bridge=True)),
        ("s1_all", c_all),
    ]
    pc_orig: Dict[bytes, Any] = {}
    pc_swap: Dict[bytes, Any] = {}
    for nm, scfg in swap_cfgs:
        eo, _, _ = run_g05s1_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, scfg, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=pc_orig)
        es, _, _ = run_g05s1_track(wav_sw, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, scfg, parents=par, fe_in=fe_sw, fe10_in=fe10_sw, return_grid=False, proxy_cache=pc_swap)
        ok_sw, md_sw = _max_ev_diff(eo, es)
        chk(f"e2e_lr_swap_{nm}", ok_sw and (md_sw <= 1e-12), f"n={len(eo)}/{len(es)}, md={md_sw:.2e}")

    # 31. End-to-end scale invariance on a2b
    ev_a2b_lo, _, _ = run_g05s1_track(wav * 0.5, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, G05S1Config(use_a2b_fe10_flp=True), parents=par, return_grid=False)
    ev_a2b_hi, _, _ = run_g05s1_track(wav * 2.0, bank48, cal48, s2_skirt, s3b_win, g4_core, s3_b3, G05S1Config(use_a2b_fe10_flp=True), parents=par, return_grid=False)
    ok_2b, md_2b = _max_ev_diff(ev_a2b_lo, ev_a2b_hi)
    chk("e2e_scale_inv_a2b", ok_2b and (md_2b <= 1e-12), f"n={len(ev_a2b_lo)}/{len(ev_a2b_hi)}, md={md_2b:.2e}")

    # 32. anchor_onset_10ms_g05s1 uniform return_hit=True returns (float, False) when chosen_res is None
    ret_nr = anchor_fn(
        k_new=21, t_det=0.5, t_next_s=1.0, dur_s=2.0,
        pol_unit=pol0, w_h=np.ones(int(par["b1"].N_B)), fe10=fe10,
        key_h10={k: [] for k in range(21, 109)}, key_h6={k: [] for k in range(21, 109)},
        res_idx_short_set=set(), res_idx_mid_set=set(),
        bmask_guard={k: np.zeros(int(par["b1"].N_B), dtype=bool) for k in range(21, 109)},
        active={}, finished_events=[], fl2=1e-12, w_lo=0.4, w_hi=0.6, w0_lo=0.38,
        is_restrike=False, return_hit=True, use_a2b_fe10_flp=True,
    )
    chk("anchor_return_hit_uniform_nores", isinstance(ret_nr, tuple) and len(ret_nr) == 2 and ret_nr[0] == 0.5 and ret_nr[1] is False, f"ret={ret_nr}")

    # 33. Required diagnostic keys present in tracker output
    req_dk = (
        "n_a1a_innov_admit", "n_a1a_tail_blocked", "n_a1b_tail_veto_rs", "n_a1b_tail_veto_post",
        "a1b_max_chain_cnt", "a1b_max_chain_span_s", "n_a2a_bt", "n_a2a_bt_low", "n_a2a_bt_mid_short",
        "n_a2b_flp", "n_a2b_rej_rt", "n_a3_vib_merges",
    )
    miss_dk = [k for k in req_dk if k not in dg_s10["tracker"]]
    chk("diag_keys_present", miss_dk == [], f"missing={miss_dk}")

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    n_tot = len(results)
    print(f"G05_S1_OBSERVER SELFTEST: {n_pass}/{n_tot} PASS in {time.perf_counter()-t0_all:.2f}s", flush=True)
    return 0 if (n_pass == n_tot and n_tot >= 24) else 1


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    ap = argparse.ArgumentParser(description="G05-S1 Dual-Regime Envelope Tracker (CPU-only).")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print("Use --selftest or import run_g05s1_track from eval_g05_s1.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
