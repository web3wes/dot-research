#!/usr/bin/env python3
"""`G04-S3` Closed-Loop Integration Observer (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements frozen `G04_S3_PROTOCOL.md` (`v1.1`, SHA-256 `94047653...`) and
Director Entry 068 (`#524`, unanimous `6/6` `GO`, pins `D-S3-1..D-S3-8`):
- `9/9` frozen observer modules (`B1..G04_S2`) verified zero-byte-edit via SHA-256.
- Mandatory triple caller guard (`WINNER_S3B_CFG`, `G04S1Config`, `G04S2Config`
  with `use_c1=False`) + fresh per-(song, arm) `s3a_cache={}`.
- `infer_frame_g04s3` & `track_notes_g04s3` compiled once from inspected frozen
  parent functions via verified single-match patches (exact `0.0` parity when
  all `G04-S3` flags are off).
- Tracks:
  - A: `s2a_1_skirt12` (`ka + {0, 12}`).
  - B1: Symmetric `async_novelty` forwarding (Step 2b + Step 5 backward prune;
    Step 7a + Step 7 ONLY, NEVER Step 8; `async_sub_witness` hard-asserted `None`).
  - B2: `R4_s7b_admit` (`is_disc`, `k not in prev_S_solved`, Step 5A per-key
    arrays, `+2.0 dB` [`1.58x`] / `+3.01 dB` [`2.0x`] subset power-domain gate).
  - C: Strictly gated `F3-NMF-ls` `extra_cands` (`raw0`, `scur`, `scur_fl10`)
    closing all `C5` bypasses (`D-S3-1` `L712` & `L775`, `D-S3-2` `S_cur`,
    downward `ka - {12, 19}` guard) + `C7` descending `drel` tie-break (`0.20`),
    comparing `non-causal` vs `causal-dictionary` (past-`[0..t]`, integer
    `c_samp + L_sub // 2 <= t_samp`, past-only `p90_fe`/`s_ref`, dynamic
    `nmf_model_hash` in both `T1.5` `proxy_cache` and internal `s3a_cache`).
  - D1: `has_res_trig` full-mix `_call_s3a` promotion (all `4` downstream
    `fit_loc is not None` behaviors retained verbatim).
  - D2: Step 8 flanked-harmonic `S_res \\ rem_res` rescue (`occ_guard_s8`,
    `pend_s8`, `1.25x` rise, `tb_res >= 3.5`, `V_rev`, `s_new_8`).
- `sys.addaudithook` installed strictly inside `run_selftest()` / `main()`
  (`AST top_expr == []`). `allow_pickle=False`. Zero private directory literals.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import importlib.util
import inspect
import math
import struct
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

PIN_IDS: Tuple[str, ...] = (
    "D-S3-1", "D-S3-2", "D-S3-3", "D-S3-4", "D-S3-5", "D-S3-6", "D-S3-7", "D-S3-8",
)

CAUSAL_MILESTONES: Tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

FROZEN_9_PATHS: Dict[str, Tuple[str, str]] = {
    "B1": ("studies/G01_S3_unified_tracker/g01_s3_observer.py", "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"),
    "S1b": ("studies/G02_S1_residual_tracker/g02_s1_observer.py", "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"),
    "S2b": ("studies/G02_S2_track_clustering/g02_s2_clusterer.py", "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2"),
    "S3a": ("studies/G02_S3_dense_representation/g02_s3_observer.py", "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"),
    "S3b": ("studies/G02_S3_dense_representation/g02_s3b_observer.py", "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16"),
    "G03_S1": ("studies/G03_F3_representation/g03_s1_observer.py", "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7"),
    "G03_S2": ("studies/G03_F3_representation/g03_s2_observer.py", "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154"),
    "G04_S1": ("studies/G04_S1_tracker_chassis/g04_s1_observer.py", "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7"),
    "G04_S2": ("studies/G04_S2_representation/g04_s2_observer.py", "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca"),
}

PROTOCOL_V11_SHA = "9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483"

FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "blind_eval_s3b",
    "blind_eval_g02_v2",
    "blind_eval_g03_v3",
    "tier_a_blind",
    "tier_b_blind",
    "blind_v2",
    "blind_v3",
    "blind_v4",
)

_PARENTS_CACHE: Optional[Dict[str, Any]] = None
_COMPILED_INFER: Optional[Any] = None
_COMPILED_TRACK: Optional[Any] = None
_COMPILED_INFER_SRC: str = ""
_COMPILED_TRACK_SRC: str = ""
_GUARD_INSTALLED = False


def is_flanked_12(kk: int, ref_s: Set[int]) -> bool:
    """Order-independent `ka + {0, 12}` ±1/2 semitone skirt proximity (`§5.2`)."""
    return any(abs(kk - (ka + off)) in (1, 2) for ka in ref_s for off in (0, 12))


def c5_suboct_allows(
    kx: int,
    active_S: Sequence[int],
    h1_pass_k: bool,
    tb_h1_k: float,
    p_h1_db: float,
    p_frame_max: float,
    ct_err_k: float,
    ct_ref: float,
) -> bool:
    """Downward `ka - {12, 19}` sub-octave guard for `shortlist[10:]` `extra_cands` (`§5.1`)."""
    if not any(kx == ka - off for ka in active_S for off in (12, 19)):
        return True
    return bool(
        bool(h1_pass_k)
        and float(tb_h1_k) >= 10.0
        and float(p_h1_db) >= (float(p_frame_max) - 20.0)
        and abs(float(ct_err_k) - float(ct_ref)) <= 20.0
    )


def eval_b2_candidate(
    kb: int,
    is_disc: bool,
    after_first_act: bool,
    in_active_pre: bool,
    in_just_closed: bool,
    in_async_nov: bool,
    in_prev_S: bool,
    frames_since_close: int,
    decay_blocked: bool,
    dop_n: float,
    p1_post: float,
    p1_pre: float,
    tb1_post: float,
    h1_post_max: float,
    floor_hom: float,
    v_rev_b1: float,
    flanked_12: bool,
    is_harm_subset: bool,
    use_b2_am_cd: bool = False,
    parent_am_rising: bool = False,
    cd_h1_k: float = 0.0,
) -> bool:
    """Exact 5-clause Track B2 `R4_s7b_admit` gate (`§5.2` item 4) + `D-S3b-1` `b2_am_cd` guard."""
    if not (is_disc and after_first_act):
        return False
    if in_active_pre or in_just_closed or in_async_nov or in_prev_S or (kb >= 97):
        return False
    if frames_since_close < 4 or decay_blocked or (dop_n < 0.72):
        return False
    pre_ref = max(p1_pre, floor_hom)
    if (p1_post < 0.004 * h1_post_max) or (p1_post < 1.58 * pre_ref) or (p1_post < 1.5 * v_rev_b1):
        return False
    if not (tb1_post >= 4.0 or flanked_12):
        return False
    if is_harm_subset and (p1_post < 2.0 * pre_ref):
        return False
    if use_b2_am_cd and is_harm_subset and parent_am_rising and (cd_h1_k < 0.25):
        return False
    return True


def eval_d2_candidate(
    kr: int,
    falling_or_decaying: bool,
    in_rem_res: bool,
    in_active_s8_pre: bool,
    in_just_closed: bool,
    blocked_pend_s8: bool,
    occ_guard_b1: bool,
    is_harm_subset: bool,
    flanked_12_active: bool,
    frames_since_close: int,
    p_raw_res_h1: float,
    p_mix_frame_max: float,
    tb_res_h1: float,
    decay_blocked: bool,
    dop_n: float,
    ph1_post: float,
    ph1_pre: float,
    floor_hom: float,
    v_rev_b1: float,
) -> bool:
    """Exact Track D2 Step 8 flanked-harmonic `S_res \\ rem_res` rescue gate (`§5.2` item 8)."""
    if falling_or_decaying:
        return False
    if in_rem_res or in_active_s8_pre or in_just_closed or (kr >= 97) or blocked_pend_s8:
        return False
    if occ_guard_b1 or is_harm_subset or (not flanked_12_active):
        return False
    if frames_since_close < 4 or (p_raw_res_h1 < p_mix_frame_max - 20.0) or (tb_res_h1 < 3.5):
        return False
    if decay_blocked or (dop_n < 0.72):
        return False
    if (ph1_post < 1.5 * v_rev_b1) or (ph1_post < 1.25 * max(ph1_pre, floor_hom)):
        return False
    return True


@dataclass(frozen=True)
class G04S3Config:
    """Modular `G04-S3` integration config (all defaults OFF == exact `G04-S2`/`G04-S1`)."""
    extra_mode: str = "none"             # "none" | "raw0" | "scur" | "scur_fl10"
    causal_dict: bool = False            # True -> causal-dictionary (past-[0..t] NMF-ls)
    forward_async_nov: bool = False      # Track B1: symmetric Step 2b + Step 5 (Steps 7a+7 only)
    use_b2_s7b_admit: bool = False       # Track B2: fresh-appearance Step 7b admission
    use_b2_am_cd: bool = False           # D-S3b-1: common-fate guard on B2 harmonic subsets (0 new constants)
    use_d1_res_fullmix: bool = False     # Track D1: promote has_res_trig to full-mix _call_s3a
    use_d2_s8_flank_rescue: bool = False # Track D2: Step 8 flanked-harmonic S_res \ rem_res rescue
    hybrid_top_k: int = 12
    max_poly: int = 8

    def __post_init__(self) -> None:
        if self.use_b2_am_cd and (not self.use_b2_s7b_admit):
            raise ValueError("G04S3Config: use_b2_am_cd=True requires use_b2_s7b_admit=True.")

    def causality_tag(self) -> str:
        """Exact `D-S3-4` causality taxonomy."""
        if self.extra_mode == "none":
            return "frame-local-f3kron"
        return "causal-dictionary" if self.causal_dict else "non-causal"

    def needs_custom_tracker(self) -> bool:
        return bool(
            self.causal_dict
            or self.forward_async_nov
            or self.use_b2_s7b_admit
            or self.use_d1_res_fullmix
            or self.use_d2_s8_flank_rescue
        )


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
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def install_blind_guard(tag: str = "G04_S3") -> None:
    """Install read-path audit guard (call ONLY from `main()` / `run_selftest()` / workers)."""
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return
    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "os.remove", "os.unlink", "os.rename", "os.mkdir", "os.rmdir"):
            for a in args[:2]:
                if isinstance(a, (str, bytes, Path)):
                    s = (a.decode("utf-8", "ignore") if isinstance(a, bytes) else str(a)).replace("\\", "/").lower()
                    for tok in FORBIDDEN_TOKENS:
                        if tok in s:
                            raise PermissionError(f"[{tag}] Blocked forbidden path access ({event}): token={tok!r}")
    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def load_parents(verify_sha: bool = True, branch_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load all `9/9` frozen zero-byte-edit observer modules with optional SHA verification."""
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None and not verify_sha:
        return _PARENTS_CACHE
    br = branch_dir if branch_dir is not None else Path(__file__).resolve().parents[2]
    if verify_sha:
        for k, (rel, exp) in FROZEN_9_PATHS.items():
            got = sha256_file(br / rel)
            if got != exp:
                raise RuntimeError(f"Frozen observer SHA mismatch for {k} ({rel}): {got} != {exp}")
    if _PARENTS_CACHE is not None:
        return _PARENTS_CACHE
    g04_s2 = _load_mod("g04_s2_observer_frz_s3", br / FROZEN_9_PATHS["G04_S2"][0])
    par = dict(g04_s2.load_parents(verify_sha=verify_sha))
    par["g04_s2"] = g04_s2
    _PARENTS_CACHE = par
    return par


def validate_triple_caller_guard(s3b_cfg: Any, g4_cfg: Any, s2_cfg: Any, g04_s2_mod: Any) -> None:
    """Entry 067 `#510` / `§1.2` / `#518`: strictly reject missing/default configs."""
    g04_s2_mod.validate_dual_caller_guard(s3b_cfg, g4_cfg)
    if s2_cfg is None:
        raise ValueError("Triple caller guard: explicit G04S2Config is required (s2_cfg=None forbidden!).")
    if not isinstance(s2_cfg, g04_s2_mod.G04S2Config):
        raise ValueError(f"Triple caller guard: s2_cfg must be G04S2Config, got {type(s2_cfg).__name__}.")
    if int(getattr(s2_cfg, "max_poly", -1)) != int(getattr(s3b_cfg, "max_poly", -2)):
        raise ValueError("Triple caller guard: s2_cfg.max_poly must match s3b_cfg.max_poly.")
    if bool(getattr(s2_cfg, "use_c1", True)):
        raise ValueError("Triple caller guard: s2_cfg.use_c1 must be False.")
    if bool(getattr(g4_cfg, "use_r1_v2", False)) and (not bool(getattr(g4_cfg, "use_r1_plate", False))):
        raise ValueError("Triple caller guard: g4_cfg.use_r1_v2 requires use_r1_plate=True.")


def calibrate_g04s3_zero_shot(cal_in: Dict[str, Any]) -> Dict[str, Any]:
    """Apply `C7` descending `drel` tie-break on existing zero-shot `ls_recall_curve` (`0` real audio)."""
    cal = copy.deepcopy(cal_in)
    diag = cal.get("g04s2_null_diag", {})
    curve = diag.get("ls_recall_curve")
    if curve:
        best_k = None
        best_row = None
        for row in curve:
            rk = (
                int(row["fp_t1"]) + int(row["fp_stk"]),
                int(row["fp_t1"]),
                int(row["fn_ctrl"]),
                int(row["fn_null"]),
                float(row["lam"]),
                float(row["tau"]),
                -float(row["drel"]),  # C7: descending drel tie-break (0.20 > 0.02)
            )
            if best_k is None or rk < best_k:
                best_k = rk
                best_row = row
        assert best_row is not None
        cal["g04s2_nmf_ls_lam"] = round(float(best_row["lam"]), 4)
        cal["g04s2_nmf_ls_tau"] = round(float(best_row["tau"]), 4)
        cal["g04s2_nmf_ls_drel"] = round(float(best_row["drel"]), 4)
        diag["nmf_ls_lam"] = cal["g04s2_nmf_ls_lam"]
        diag["nmf_ls_tau"] = cal["g04s2_nmf_ls_tau"]
        diag["nmf_ls_drel"] = cal["g04s2_nmf_ls_drel"]
        diag["ls_fp_stack"] = int(best_row["fp_stk"])
        diag["ls_fp_t1"] = int(best_row["fp_t1"])
        diag["ls_fn_null"] = int(best_row["fn_null"])
        diag["ls_fn_ctrl"] = int(best_row["fn_ctrl"])
        diag["c7_drel_desc_applied"] = True
        cal["g04s2_null_diag"] = diag
    cal["g04s3_c7_applied"] = True
    return cal


def build_calibrations(parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build native `48 kHz` & `44.1 kHz` zero-shot calibrations with `C7` descending `drel`."""
    par = parents or load_parents(verify_sha=True)
    base = par["g04_s2"].build_calibrations(par)
    return {
        "bank48": base["bank48"],
        "cal48": calibrate_g04s3_zero_shot(base["cal48"]),
        "bank441": base["bank441"],
        "cal441": calibrate_g04s3_zero_shot(base["cal441"]),
    }


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"G04-S3 patch hook {tag!r}: expected 1 match, got {n}")
    return src.replace(old, new, 1)


def _get_infer_frame_g04s3(g04_s2_mod: Any) -> Any:
    """Compile `infer_frame_g04s3` once from frozen `g04_s2.infer_frame_g04s2`."""
    global _COMPILED_INFER, _COMPILED_INFER_SRC
    if _COMPILED_INFER is not None:
        return _COMPILED_INFER
    src = inspect.getsource(g04_s2_mod.infer_frame_g04s2)

    # 1. Signature & async/extra_set setup
    src = _replace_once(
        src,
        "    extra_cands: Optional[Sequence[int]] = None,\n) -> Any:\n",
        "    extra_cands: Optional[Sequence[int]] = None,\n"
        "    s3_extra_fl10: bool = False,\n"
        "    async_novelty: Optional[Set[int]] = None,\n"
        "    async_sub_witness: Optional[Set[int]] = None,\n"
        "    s3_stats: Optional[Dict[str, int]] = None,\n"
        ") -> Any:\n",
        "inf_sig",
    )
    src = _replace_once(
        src,
        "    extra_list: List[int] = [int(kx) for kx in extra_cands if MIDI_LO <= int(kx) <= MIDI_HI] if extra_cands else []\n"
        "    has_extra = len(extra_list) > 0\n\n"
        "    if (not _force_inline) and s2c.s2a_mode == \"none\" and (not s2c.use_se_ild) and (not has_extra):\n",
        "    assert async_sub_witness is None, \"R4_sub (async_sub_witness) is permanently retired (Entry 064)!\"\n"
        "    async_set: Set[int] = {int(k) for k in async_novelty if MIDI_LO <= int(k) <= MIDI_HI} if async_novelty else set()\n"
        "    extra_list: List[int] = [int(kx) for kx in extra_cands if MIDI_LO <= int(kx) <= MIDI_HI] if extra_cands else []\n"
        "    extra_set: Set[int] = set(extra_list)\n"
        "    has_extra = len(extra_list) > 0\n\n"
        "    # D-S3-3: do NOT short-circuit when async_set is non-empty even if s2a_mode=='none'\n"
        "    if (not _force_inline) and s2c.s2a_mode == \"none\" and (not s2c.use_se_ild) and (not has_extra) and (not async_set):\n",
        "inf_init",
    )

    # 2. D-S3-1: Cached Step 1 (L712 & L730-741)
    src = _replace_once(
        src,
        "        if (not feasible or step1_cache[\"empty\"]) and (not has_extra):\n",
        "        if (not feasible or step1_cache[\"empty\"]):\n",
        "inf_s1_cache_empty",
    )
    src = _replace_once(
        src,
        "        if has_extra:\n"
        "            cand_s1_base = set(step1_cache.get(\"cand_s1\", ()))\n"
        "            changed_s1 = False\n"
        "            for kx in extra_list:\n"
        "                if kx in cand_s1_base or (best_fit1 is not None and kx == best_k1):\n"
        "                    continue\n"
        "                if float(p_raw_db[kx - MIDI_LO, 0]) < (p_frame_max - 34.0):\n"
        "                    continue\n"
        "                fk = _fit([kx], n_outer=3, mm_per_outer=10)\n"
        "                if fk[\"J\"] < best_J1:\n"
        "                    best_J1, best_k1, best_fit1 = float(fk[\"J\"]), kx, fk\n"
        "                    changed_s1 = True\n",
        "        if has_extra:\n"
        "            cand_s1_base = set(step1_cache.get(\"cand_s1\", ()))\n"
        "            feas_s1_set = set(feasible)\n"
        "            any_h1p_s1 = any(bool(h1_pass[k_f - MIDI_LO]) for k_f in feasible)\n"
        "            changed_s1 = False\n"
        "            for kx in extra_list:\n"
        "                if kx in cand_s1_base or (best_fit1 is not None and kx == best_k1):\n"
        "                    continue\n"
        "                if (kx not in feas_s1_set) or (any_h1p_s1 and (not bool(h1_pass[kx - MIDI_LO]))):\n"
        "                    continue\n"
        "                if float(p_raw_db[kx - MIDI_LO, 0]) < (p_frame_max - 34.0):\n"
        "                    continue\n"
        "                if s3_stats is not None:\n"
        "                    s3_stats[\"n_extra_promoted_s1\"] = s3_stats.get(\"n_extra_promoted_s1\", 0) + 1\n"
        "                fk = _fit([kx], n_outer=3, mm_per_outer=10)\n"
        "                if fk[\"J\"] < best_J1:\n"
        "                    best_J1, best_k1, best_fit1 = float(fk[\"J\"]), kx, fk\n"
        "                    changed_s1 = True\n",
        "inf_s1_cache_loop",
    )

    # 3. D-S3-1: Uncached Step 1 (L775 & L787-792)
    src = _replace_once(
        src,
        "        if (not feasible) and (not has_extra):\n",
        "        if (not feasible):\n",
        "inf_s1_unc_empty",
    )
    src = _replace_once(
        src,
        "        if has_extra:\n"
        "            cs1_set = set(cand_s1)\n"
        "            for kx in extra_list:\n"
        "                if kx not in cs1_set and float(p_raw_db[kx - MIDI_LO, 0]) >= (p_frame_max - 34.0):\n"
        "                    cand_s1.append(kx)\n"
        "                    cs1_set.add(kx)\n",
        "        if has_extra:\n"
        "            cs1_set = set(cand_s1)\n"
        "            feas_s1_set = set(feasible)\n"
        "            any_h1p_s1 = any(bool(h1_pass[k_f - MIDI_LO]) for k_f in feasible)\n"
        "            for kx in extra_list:\n"
        "                if kx in cs1_set:\n"
        "                    continue\n"
        "                if (kx not in feas_s1_set) or (any_h1p_s1 and (not bool(h1_pass[kx - MIDI_LO]))):\n"
        "                    continue\n"
        "                if float(p_raw_db[kx - MIDI_LO, 0]) >= (p_frame_max - 34.0):\n"
        "                    cand_s1.append(kx)\n"
        "                    cs1_set.add(kx)\n"
        "                    if s3_stats is not None:\n"
        "                        s3_stats[\"n_extra_promoted_s1\"] = s3_stats.get(\"n_extra_promoted_s1\", 0) + 1\n",
        "inf_s1_unc_loop",
    )

    # 4. Track C s3_c3_hyb_scur_fl10: strictly Step 2 (L985-1014), NOT Step 2b
    src = _replace_once(
        src,
        "                bg_h1 = max(float(tot_b[b1_idx] - vh_tot_b[b1_idx]), fl_fac * float(tot_b[b1_idx]), 2.0 * fl)\n",
        "                _eff_fl_s3 = 0.10 if (s3_extra_fl10 and (k2 in extra_set) and fl_fac > 0.10) else fl_fac\n"
        "                bg_h1 = max(float(tot_b[b1_idx] - vh_tot_b[b1_idx]), _eff_fl_s3 * float(tot_b[b1_idx]), 2.0 * fl)\n",
        "inf_s2_fl10",
    )

    # 5. C5 Step 2: lift ONLY shortlist[:10] cap + downward ka-{12,19} guard
    src = _replace_once(
        src,
        "        shortlist.sort(reverse=True)\n"
        "        cands = [k2 for _, k2 in shortlist[:10]]\n"
        "        if has_extra:\n"
        "            cands_set = set(cands)\n"
        "            for kx in extra_list:\n"
        "                if kx in S_set or kx in cands_set or _is_fifth_imd_ghost(kx, S):\n"
        "                    continue\n"
        "                if float(p_raw_db[kx - MIDI_LO, 0]) < (p_frame_max - 34.0):\n"
        "                    continue\n"
        "                b1_x = h1_band[kx]\n"
        "                h1_um_x = bool(c.use_c and s_harm_mask[b1_x] and unmask_c[b1_x])\n"
        "                if bool(b1._is_harmonic_subset_r234(kx, S)) and (not h1_um_x):\n"
        "                    continue\n"
        "                cands.append(kx)\n"
        "                cands_set.add(kx)\n",
        "        shortlist.sort(reverse=True)\n"
        "        if s3_stats is not None and len(shortlist) > 10:\n"
        "            s3_stats[\"n_shortlist_gt10\"] = s3_stats.get(\"n_shortlist_gt10\", 0) + 1\n"
        "        cands = [k2 for _, k2 in shortlist[:10]]\n"
        "        if has_extra:\n"
        "            cands_set = set(cands)\n"
        "            for _, kx in shortlist[10:]:\n"
        "                if (kx not in extra_set) or (kx in cands_set):\n"
        "                    continue\n"
        "                kxi = kx - MIDI_LO\n"
        "                if not _c5_suboct_allows(kx, S, bool(h1_pass[kxi]), float(tb_h1[kxi]), float(p_raw_db[kxi, 0]), p_frame_max, float(ct_err[kxi]), ct_ref):\n"
        "                    if s3_stats is not None:\n"
        "                        s3_stats[\"n_extra_rejected_suboct\"] = s3_stats.get(\"n_extra_rejected_suboct\", 0) + 1\n"
        "                    continue\n"
        "                if s3_stats is not None:\n"
        "                    if any(kx == ka - 24 for ka in S):\n"
        "                        s3_stats[\"n_extra_sub24\"] = s3_stats.get(\"n_extra_sub24\", 0) + 1\n"
        "                    s3_stats[\"n_extra_promoted_s2\"] = s3_stats.get(\"n_extra_promoted_s2\", 0) + 1\n"
        "                cands.append(kx)\n"
        "                cands_set.add(kx)\n",
        "inf_s2_c5_shortlist",
    )

    # 6. Track B1: symmetric async_novelty at Step 2b (L1230-1235) & Step 5 (L1317-1322)
    src = _replace_once(
        src,
        "                    fac = 0.35 if (c.use_c1 and sp_sep) else (0.45 if sp_sep else 1.0)\n"
        "                    t_s1 = (fac * tau_r2_s1) / sqrt_card\n"
        "                    t_w2 = fac * tau_r2_w2\n"
        "                else:\n"
        "                    t_s1 = tau_r34_s1 / sqrt_card\n"
        "                    t_w2 = tau_r34_w2\n",
        "                    fac = 0.35 if (c.use_c1 and sp_sep) else (0.45 if (sp_sep or (k_sub in async_set)) else 1.0)\n"
        "                    t_s1 = (fac * tau_r2_s1) / sqrt_card\n"
        "                    t_w2 = fac * tau_r2_w2\n"
        "                else:\n"
        "                    fac_34 = 0.55 if (k_sub in async_set) else 1.0\n"
        "                    t_s1 = (fac_34 * tau_r34_s1) / sqrt_card\n"
        "                    t_w2 = fac_34 * tau_r34_w2\n",
        "inf_s2b_async",
    )
    src = _replace_once(
        src,
        "                fac = 0.45 if ((d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)) else 1.0\n"
        "                t_s1, t_w2 = (fac * tau_r2_s1) / sc_drop, fac * tau_r2_w2\n"
        "            else:\n"
        "                t_s1, t_w2 = tau_r34_s1 / sc_drop, tau_r34_w2\n",
        "                fac = 0.45 if ((d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo) or (k_hi in async_set)) else 1.0\n"
        "                t_s1, t_w2 = (fac * tau_r2_s1) / sc_drop, fac * tau_r2_w2\n"
        "            else:\n"
        "                fac_34 = 0.55 if (k_hi in async_set) else 1.0\n"
        "                t_s1, t_w2 = (fac_34 * tau_r34_s1) / sc_drop, fac_34 * tau_r34_w2\n",
        "inf_s5_async",
    )

    ns = dict(g04_s2_mod.__dict__)
    ns["_c5_suboct_allows"] = c5_suboct_allows
    exec(compile(src, "<infer_frame_g04s3>", "exec"), ns)
    _COMPILED_INFER_SRC = src
    _COMPILED_INFER = ns["infer_frame_g04s2"]
    return _COMPILED_INFER


def infer_frame_g04s3(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    s2_cfg: Any,
    f3_cfg: Optional[Any] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    n_frames: int = 3,
    t_span: float = 0.25,
    step1_cache: Optional[Dict[str, Any]] = None,
    parents: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
    extra_cands: Optional[Sequence[int]] = None,
    s3_extra_fl10: bool = False,
    async_novelty: Optional[Set[int]] = None,
    async_sub_witness: Optional[Set[int]] = None,
    s3_stats: Optional[Dict[str, int]] = None,
) -> Any:
    """Public entry point for `G04-S3` frame solver (strictly closes `C5`, adds Track B1)."""
    par = parents or load_parents(verify_sha=False)
    fn = _get_infer_frame_g04s3(par["g04_s2"])
    return fn(
        v6, p_raw_db, tbcr_db, f_peak_h1, cal,
        cfg=s2_cfg, f3_cfg=f3_cfg, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
        n_frames=n_frames, t_span=t_span, step1_cache=step1_cache, parents=par,
        return_meta=return_meta, extra_cands=extra_cands, s3_extra_fl10=s3_extra_fl10,
        async_novelty=async_novelty, async_sub_witness=async_sub_witness, s3_stats=s3_stats,
    )


class CausalDictBuilder:
    """Past-`[0..t]` `causal-dictionary` `F3-NMF-ls` builder (`§5.1`, `D-S3-6`).

    Reads strictly samples `<= c_samp + (L_sub // 2) - 1` where
    `c_samp + (L_sub // 2) <= int(round(t_s * sr))`, computing `p90_fe` and `s_ref`
    exclusively over those past frames. Zero future waveform samples enter the dict.
    """

    def __init__(
        self,
        wav: np.ndarray,
        bank: Any,
        cal: Dict[str, Any],
        nmf_cfg: Any,
        parents: Dict[str, Any],
        hop_s: float = 0.020,
        stride_frames: int = 5,
    ) -> None:
        self._wav = wav
        self._bank = bank
        self._cal = cal
        self._nmf_cfg = nmf_cfg
        self._par = parents
        self._g04_s2 = parents["g04_s2"]
        self._sr = int(bank.sr)
        self._N_B = int(parents["b1"].N_B)
        self._half_sub = int(bank.specs["sub"][0]) // 2
        self._sil_thr = float(self._g04_s2.SILENT_RT_THR)
        hop_samp = max(1, int(round(hop_s * self._sr)))
        n_samp = int(len(wav))
        # Deterministic integer centers aligned to 100 ms tracker grid (no waveform read)
        cands: List[int] = []
        ti = 0
        while True:
            cs = ti * hop_samp + hop_samp // 2
            if cs >= n_samp:
                break
            if ti % stride_frames == 0:
                cands.append(cs)
            ti += 1
        self._cand_samp = cands
        self._next_idx = 0
        self._past_frames: List[Dict[str, Any]] = []
        self._past_fms: List[float] = []
        self._model: Optional[Dict[str, Any]] = None
        self._model_hash: bytes = b"\x00" * 16
        self._ms_idx = 0
        self._last_fit_frame = -999
        self._last_fit_n_act = 0
        self.n_refits = 0

    @property
    def model(self) -> Optional[Dict[str, Any]]:
        return self._model

    @property
    def model_hash(self) -> bytes:
        return self._model_hash

    def update(self, t_s: float, frame_idx: int = 0) -> Tuple[Optional[Dict[str, Any]], bytes, bool]:
        """Advance past window to `t_samp = int(round(t_s * sr))`; refresh on milestones."""
        t_samp = int(round(float(t_s) * self._sr))
        new_cs: List[int] = []
        while self._next_idx < len(self._cand_samp):
            cs = self._cand_samp[self._next_idx]
            if cs + self._half_sub <= t_samp:
                new_cs.append(cs)
                self._next_idx += 1
            else:
                break
        if new_cs:
            arr = np.asarray(new_cs, dtype=np.int64)
            for lo in range(0, len(arr), 64):
                hi = min(len(arr), lo + 64)
                ex = self._bank.extract(self._wav, centers_samp=arr[lo:hi])
                vmr = np.asarray(ex["V_mr"], dtype=np.float64)
                for j in range(hi - lo):
                    v_j = vmr[j]
                    fm_j = float(np.mean(v_j[:, :self._N_B]))
                    self._past_frames.append({"v6": v_j, "t_center_s": float(arr[lo + j]) / float(self._sr)})
                    self._past_fms.append(fm_j)
        if not self._past_fms:
            return None, self._model_hash, False
        p90 = max(float(np.percentile(self._past_fms, 90.0)), 1e-300)
        act_frames = [fr for fr, fm in zip(self._past_frames, self._past_fms) if fm > self._sil_thr * p90]
        n_act = len(act_frames)
        if n_act < 4:
            return None, self._model_hash, False
        hit_ms = (self._ms_idx < len(CAUSAL_MILESTONES)) and (n_act >= CAUSAL_MILESTONES[self._ms_idx])
        hit_per = (frame_idx - self._last_fit_frame >= 50) and (n_act > self._last_fit_n_act)
        if not (hit_ms or hit_per):
            return self._model, self._model_hash, False
        while self._ms_idx < len(CAUSAL_MILESTONES) and n_act >= CAUSAL_MILESTONES[self._ms_idx]:
            self._ms_idx += 1
        _, _, _, mod = self._g04_s2.infer_song_f3_nmf_v2(
            act_frames, self._cal, cfg=self._nmf_cfg, parents=self._par, fit_only=True,
        )
        mod["n_fit_frames"] = n_act
        new_h = self._g04_s2.compute_nmf_model_hash(mod)
        changed = (new_h != self._model_hash) or (self._model is None)
        self._model = mod
        self._model_hash = new_h
        self._last_fit_frame = int(frame_idx)
        self._last_fit_n_act = n_act
        self.n_refits += 1
        return self._model, self._model_hash, changed


class S3aProxyG04S3:
    """Proxy for `G04-S3` closed-loop tracker (`D-S3-2`, `A-B1`, `C3-N1`, `T1.5`)."""

    def __init__(
        self,
        real_parents: Dict[str, Any],
        s2_cfg: Any,
        f3_cfg: Any,
        s3_cfg: G04S3Config,
        nmf_model: Optional[Dict[str, Any]] = None,
        causal_builder: Optional[CausalDictBuilder] = None,
        proxy_cache: Optional[Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]], Dict[str, int]]]] = None,
    ) -> None:
        self._real_s3a = real_parents["s3a"]
        self._g03_s2 = real_parents["g03_s2"]
        self._g04_s2 = real_parents["g04_s2"]
        self._b1 = real_parents["b1"]
        self._parents = real_parents
        self._s2_cfg = s2_cfg
        self._f3_cfg = f3_cfg
        self._s3_cfg = s3_cfg
        self._nmf_model = nmf_model
        self._causal_builder = causal_builder
        self._proxy_cache = proxy_cache
        self._nmf_model_hash = self._g04_s2.compute_nmf_model_hash(nmf_model)
        self._cal_hash_cache: Dict[int, bytes] = {}
        self._cfg_hash_cache: Dict[int, bytes] = {}
        self._nmf_cfg = self._g04_s2.make_hybrid_nmf_cfg(s2_cfg) if s3_cfg.extra_mode != "none" else None
        self.diag: Dict[str, int] = {
            "n_calls": 0,
            "n_v6_proj_calls": 0,
            "n_v6_proj_bands": 0,
            "n_max_poly_overrides": 0,
            "min_max_poly_seen": 999,
            "n_silent_queries": 0,
            "n_proxy_cache_hits": 0,
            "n_proxy_cache_misses": 0,
            "n_causal_refits": 0,
            "n_async_nov_forwarded": 0,
            "n_shortlist_gt10": 0,
            "n_extra_promoted_s1": 0,
            "n_extra_promoted_s2": 0,
            "n_extra_rejected_suboct": 0,
            "n_extra_sub24": 0,
            "n_fit_frames": int(nmf_model.get("n_fit_frames", 0)) if nmf_model is not None else 0,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_s3a, name)

    @property
    def nmf_model_hash(self) -> bytes:
        return self._nmf_model_hash

    def set_current_time(self, t_s: float, frame_idx: int = 0, s3a_cache: Optional[Dict[bytes, Any]] = None) -> bool:
        """Advance causal dictionary and clear internal `s3a_cache` on refresh (`A-B1`)."""
        if self._causal_builder is None:
            return False
        mod, new_h, changed = self._causal_builder.update(t_s, frame_idx=frame_idx)
        if changed:
            self._nmf_model = mod
            self._nmf_model_hash = new_h
            self.diag["n_causal_refits"] = self._causal_builder.n_refits
            if mod is not None:
                self.diag["n_fit_frames"] = int(mod.get("n_fit_frames", 0))
            if s3a_cache is not None:
                s3a_cache.clear()
        return changed

    def _get_cal_hash(self, cal: Dict[str, Any]) -> bytes:
        cid = id(cal)
        ch = self._cal_hash_cache.get(cid)
        if ch is None:
            ch = self._g04_s2.compute_cal_hash(cal)
            self._cal_hash_cache[cid] = ch
        return ch

    def _get_cfg_hash(self, mp: int, use_s2: Any, use_f3: Any) -> bytes:
        hit = self._cfg_hash_cache.get(mp)
        if hit is None:
            hh = hashlib.blake2b(digest_size=24)
            self._g04_s2._upd_hash_obj(hh, use_s2)
            self._g04_s2._upd_hash_obj(hh, use_f3)
            # Hash strictly solver-relevant G04S3Config fields (tracker-only flags B2/D1/D2 do not alter infer_frame_s3a)
            self._g04_s2._upd_hash_obj(hh, (
                self._s3_cfg.extra_mode,
                bool(self._s3_cfg.extra_mode == "scur_fl10"),
                bool(self._s3_cfg.forward_async_nov),
                int(self._s3_cfg.hybrid_top_k),
                int(self._s3_cfg.max_poly),
            ))
            hit = hh.digest()
            self._cfg_hash_cache[mp] = hit
        return hit

    def compute_extra_cands(self, v6_p: np.ndarray, p_raw_db: np.ndarray, tbcr_db: np.ndarray, f_peak_h1: np.ndarray, cal: Dict[str, Any], n_frames: int, t_span: float) -> Tuple[List[int], bool]:
        """Compute `(extra_cands, is_silent)` for Track C (`D-S3-2`)."""
        mode = self._s3_cfg.extra_mode
        if mode == "none":
            return [], False
        model = self._nmf_model
        if model is None or bool(model.get("empty", True)):
            return [], False
        N_B = int(self._b1.N_B)
        s_ref = max(float(model.get("s_ref", 1e-300)), 1e-300)
        vh = np.asarray(v6_p, dtype=np.float64)[:, :N_B]
        fm = float(np.mean(vh))
        if fm <= float(self._g04_s2.SILENT_RT_THR) * s_ref:
            return [], True
        assert self._nmf_cfg is not None
        if mode == "raw0":
            tau_p = float(cal.get("g04s2_nmf_ls_tau", 0.25))
            lam_ls_p = float(cal.get("g04s2_nmf_ls_lam", 30.0))
            s_q = max(fm, float(self._g04_s2.SILENT_RT_THR) * s_ref, 1e-300)
            Vt = np.maximum(vh / s_q, 0.0) + float(self._g04_s2.EPS_FL)
            Wb_t = self._b1._build_frame_w_noise(np.asarray(v6_p, dtype=np.float64))[:N_B] / s_q
            tied = bool(model.get("two_regime_tied", True))
            rr = 0 if tied else (0 if t_span <= 0.12 else 1)
            H_t, _ = self._g04_s2._solve_h_abg_t1(
                Vt, Wb_t, np.asarray(model["g_b"], dtype=np.float64),
                np.asarray(model["W"], dtype=np.float64)[rr],
                np.asarray(model["Q"], dtype=np.float64),
                0.0, int(self._nmf_cfg.nmf_query_iter),
                use_logsum=True, lam_ls=lam_ls_p, eps_ls=float(self._nmf_cfg.eps_ls),
            )
            props = self._g04_s2.extract_nmf_ls_proposals(H_t, tau_p, top_k=int(self._s3_cfg.hybrid_top_k), thr=0.0)
            return props, False
        # D-S3-2: scur / scur_fl10 via score_frames_frozen_f3_nmf_v2 (cap_max_poly=False)
        q_fr = {
            "v6": v6_p, "p_raw_db": p_raw_db, "tbcr_db": tbcr_db,
            "f_peak_h1": f_peak_h1, "n_frames": int(n_frames), "t_span": float(t_span),
        }
        s_list, _, _ = self._g04_s2.score_frames_frozen_f3_nmf_v2(
            [q_fr], model, cal, self._nmf_cfg, parents=self._parents, cap_max_poly=False,
        )
        return list(s_list[0]), False

    def infer_frame_s3a(
        self,
        v6: np.ndarray,
        p_raw_db: np.ndarray,
        tbcr_db: np.ndarray,
        f_peak_h1: np.ndarray,
        cal: Dict[str, Any],
        max_poly: Optional[int] = None,
        h1_is_peak: Optional[np.ndarray] = None,
        mod_band_db: Optional[np.ndarray] = None,
        async_novelty: Optional[Set[int]] = None,
        async_sub_witness: Optional[Set[int]] = None,
        cfg: Optional[Any] = None,
        n_frames: int = 3,
        t_span: Optional[float] = 0.25,
        step1_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
        self._g03_s2.assert_cal_compatible(cal, require_g03=True)
        self.diag["n_calls"] += 1
        mp = max(1, int(max_poly) if max_poly is not None else int(self._s2_cfg.max_poly))
        if mp < self.diag["min_max_poly_seen"]:
            self.diag["min_max_poly_seen"] = mp
        if mp != int(self._s2_cfg.max_poly):
            self.diag["n_max_poly_overrides"] += 1

        v6_p, n_proj = self._g03_s2.project_v6_stokes_cone(v6)
        if n_proj > 0:
            self.diag["n_v6_proj_calls"] += 1
            self.diag["n_v6_proj_bands"] += n_proj
        ts = 0.25 if t_span is None else float(t_span)
        use_f3 = dataclasses.replace(self._f3_cfg, max_poly=mp)
        use_s2 = dataclasses.replace(self._s2_cfg, max_poly=mp)
        if self._s3_cfg.forward_async_nov:
            assert async_sub_witness is None, "R4_sub (async_sub_witness) is permanently retired (Entry 064)!"
        eff_nov = async_novelty if (self._s3_cfg.forward_async_nov and async_novelty) else None

        ckey: Optional[bytes] = None
        if self._proxy_cache is not None and step1_cache is None:
            hh = hashlib.blake2b(digest_size=24)
            hh.update(self._get_cfg_hash(mp, use_s2, use_f3))
            hh.update(self._get_cal_hash(cal))
            hh.update(self._nmf_model_hash)
            s_ref_val = float(self._nmf_model.get("s_ref", 1e-300)) if self._nmf_model is not None else 0.0
            hh.update(struct.pack("<ddqq?", s_ref_val, ts, mp, int(n_frames), bool(self._s3_cfg.forward_async_nov)))
            self._g04_s2._upd_hash_arr(hh, v6_p)
            self._g04_s2._upd_hash_arr(hh, p_raw_db)
            self._g04_s2._upd_hash_arr(hh, tbcr_db)
            self._g04_s2._upd_hash_arr(hh, f_peak_h1)
            self._g04_s2._upd_hash_arr(hh, h1_is_peak)
            self._g04_s2._upd_hash_arr(hh, mod_band_db)
            hh.update(b"\x01" + repr(tuple(sorted(eff_nov))).encode("ascii") if eff_nov is not None else b"\x00")
            ckey = hh.digest()
            hit = self._proxy_cache.get(ckey)
            if hit is not None:
                self.diag["n_proxy_cache_hits"] += 1
                s_c, sc_c, fit_c, d_delta = hit
                for dk, dv in d_delta.items():
                    if dv:
                        self.diag[dk] += dv
                return list(s_c), sc_c.copy(), copy.deepcopy(fit_c)
            self.diag["n_proxy_cache_misses"] += 1

        st_local: Dict[str, int] = {}
        props, is_sil = self.compute_extra_cands(v6_p, p_raw_db, tbcr_db, f_peak_h1, cal, int(n_frames), ts)
        if is_sil:
            st_local["n_silent_queries"] = 1
            S_out, scores_out, fit_out = [], np.full(N_KEYS, -1.0, dtype=np.float64), None
        else:
            if eff_nov is not None:
                st_local["n_async_nov_forwarded"] = 1
            f3_s2 = dataclasses.replace(use_s2, family="f3kron")
            res = infer_frame_g04s3(
                v6_p, p_raw_db, tbcr_db, f_peak_h1, cal,
                s2_cfg=f3_s2, f3_cfg=use_f3,
                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
                n_frames=int(n_frames), t_span=ts,
                step1_cache=step1_cache, parents=self._parents, return_meta=False,
                extra_cands=props if props else None,
                s3_extra_fl10=(self._s3_cfg.extra_mode == "scur_fl10"),
                async_novelty=eff_nov,
                async_sub_witness=None,
                s3_stats=st_local,
            )
            S_out, scores_out, fit_out = res[0], res[1], res[2]

        for dk, dv in st_local.items():
            if dv:
                self.diag[dk] = self.diag.get(dk, 0) + dv
        if ckey is not None and self._proxy_cache is not None:
            self._proxy_cache[ckey] = (list(S_out), scores_out.copy(), copy.deepcopy(fit_out), st_local)
        return S_out, scores_out, fit_out


def _get_track_notes_g04s3(g04_s1_mod: Any) -> Any:
    """Compile `track_notes_g04s3` once from frozen `g04_s1.track_notes_g04s1`."""
    global _COMPILED_TRACK, _COMPILED_TRACK_SRC
    if _COMPILED_TRACK is not None:
        return _COMPILED_TRACK
    src = inspect.getsource(g04_s1_mod.track_notes_g04s1)

    # 1. Signature & s3_cfg
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n) -> Any:\n",
        "tr_sig",
    )
    src = _replace_once(
        src,
        "        \"n_r3b_merges\": 0,\n    }\n",
        "        \"n_r3b_merges\": 0,\n"
        "        \"n_r4_s7b_admit\": 0,\n"
        "        \"n_r4_s7b_am_cd_rej\": 0,\n"
        "        \"n_d1_res_fm\": 0,\n"
        "        \"n_d2_s8_rescue\": 0,\n    }\n"
        "    _s3_fwd_nov = bool(getattr(s3_cfg, 'forward_async_nov', False))\n"
        "    _s3_b2 = bool(getattr(s3_cfg, 'use_b2_s7b_admit', False))\n"
        "    _s3_b2_am_cd = bool(getattr(s3_cfg, 'use_b2_am_cd', False))\n"
        "    _s3_d1 = bool(getattr(s3_cfg, 'use_d1_res_fullmix', False))\n"
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n",
        "tr_diag",
    )

    # 2. _call_s3a: is_step8 + nmf_model_hash keying (A-B1) + strip async_nov on Step 8 + strip async_sub
    src = _replace_once(
        src,
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n",
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "        is_step8: bool = False,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n"
        "        if _s3_fwd_nov:\n"
        "            async_sub_witness = None\n"
        "            if is_step8:\n"
        "                async_novelty = None\n",
        "tr_call_sig",
    )
    src = _replace_once(
        src,
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "            _nmh = getattr(s3a, 'nmf_model_hash', b'')\n"
        "            hh.update(_nmh if isinstance(_nmh, (bytes, bytearray)) else b'')\n"
        "            hh.update(b'8' if is_step8 else b'7')\n"
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "tr_call_hash",
    )

    # 3. Before main loop: init prev_S_solved & Step 5A per-key arrays
    src = _replace_once(
        src,
        "    for t in range(T):\n"
        "        t_s = float(times[t])\n",
        "    prev_S_solved: Set[int] = set()\n"
        "    p1_post_arr = np.zeros(N_KEYS, dtype=np.float64)\n"
        "    p1_pre_arr = np.zeros(N_KEYS, dtype=np.float64)\n"
        "    tb1_post_arr = np.full(N_KEYS, -99.0, dtype=np.float64)\n"
        "    h1_post_max_5a = floor_hom\n"
        "    _set_t_fn = getattr(s3a, 'set_current_time', None)\n"
        "    for t in range(T):\n"
        "        t_s = float(times[t])\n"
        "        if _set_t_fn is not None:\n"
        "            _set_t_fn(t_s, t, s3a_cache)\n",
        "tr_loop_init",
    )

    # 4. D-S3-5: record p1_post_arr/p1_pre_arr/tb1_post_arr BEFORE `if k in active: continue`
    src = _replace_once(
        src,
        "            h1_post_max = max(float(np.max(h1_post_all)), floor_hom)\n"
        "            t_cd_p1 = min(T, t + 2)\n"
        "            for k in ALL_PITCHES:\n"
        "                if k in active:\n"
        "                    continue\n"
        "                b1_k = h1_band[k]\n"
        "                p1_post = float(h1_post_all[k - MIDI_LO])\n"
        "                b1_post = float(np.mean(P_bg[t + 1 : t_post_end, b1_k])) if (t + 1 < t_post_end) else float(P_bg[t, b1_k])\n"
        "                p1_pre = float(np.mean(P_fast[t_pre_lo:t, b1_k])) if (t > t_pre_lo) else 0.0\n"
        "                p1_hist = float(env_hist[t, b1_k])\n"
        "                dop1 = float(dop[min(T - 1, t + 1), b1_k])\n"
        "                tb1_post = 10.0 * math.log10((p1_post + floor_hom) / (b1_post + floor_hom))\n",
        "            h1_post_max = max(float(np.max(h1_post_all)), floor_hom)\n"
        "            h1_post_max_5a = h1_post_max\n"
        "            t_cd_p1 = min(T, t + 2)\n"
        "            for k in ALL_PITCHES:\n"
        "                b1_k = h1_band[k]\n"
        "                p1_post = float(h1_post_all[k - MIDI_LO])\n"
        "                b1_post = float(np.mean(P_bg[t + 1 : t_post_end, b1_k])) if (t + 1 < t_post_end) else float(P_bg[t, b1_k])\n"
        "                p1_pre = float(np.mean(P_fast[t_pre_lo:t, b1_k])) if (t > t_pre_lo) else 0.0\n"
        "                tb1_post = 10.0 * math.log10((p1_post + floor_hom) / (b1_post + floor_hom))\n"
        "                if _s3_b2:\n"
        "                    p1_post_arr[k - MIDI_LO] = p1_post\n"
        "                    p1_pre_arr[k - MIDI_LO] = p1_pre\n"
        "                    tb1_post_arr[k - MIDI_LO] = tb1_post\n"
        "                if k in active:\n"
        "                    continue\n"
        "                p1_hist = float(env_hist[t, b1_k])\n"
        "                dop1 = float(dop[min(T - 1, t + 1), b1_k])\n",
        "tr_5a_arrays",
    )

    # 5. Track D1: promote has_res_trig to full-mix _call_s3a (keeping all 4 fit_loc side effects)
    src = _replace_once(
        src,
        "            if is_disc or stag_found or (t == first_act):\n"
        "                S_solved, _, fit_loc = _call_s3a(\n",
        "            _d1_trig = bool(_s3_d1 and (not is_disc) and (not stag_found) and has_res_trig and (t > first_act))\n"
        "            if _d1_trig:\n"
        "                diag['n_d1_res_fm'] += 1\n"
        "            if is_disc or stag_found or (t == first_act) or _d1_trig:\n"
        "                S_solved, _, fit_loc = _call_s3a(\n",
        "tr_d1_fm",
    )

    # 6. Track B2: b2_eligible + s_new_7b + prev_S_solved update strictly after Step 7b
    src = _replace_once(
        src,
        "        # 7b. Admit & update `pol6` (`D1` pre-admission snapshot strictly before loop!)\n"
        "        active_pre_admit = set(active.keys())\n"
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "        # 7b. Admit & update `pol6` (`D1` pre-admission snapshot strictly before loop!)\n"
        "        active_pre_admit = set(active.keys())\n"
        "        b2_eligible: Set[int] = set()\n"
        "        if _s3_b2 and (fit_loc is not None) and is_disc and (t > first_act):\n"
        "            _ref_b2 = active_pre_admit | set(S_solved)\n"
        "            for _kb in sorted(S_solved):\n"
        "                if (_kb in active_pre_admit) or (_kb in just_closed) or (_kb in async_nov) or (_kb in prev_S_solved) or (_kb >= 97):\n"
        "                    continue\n"
        "                _kbi = _kb - MIDI_LO\n"
        "                _p1p = float(p1_post_arr[_kbi]); _p1r = float(p1_pre_arr[_kbi]); _tb1p = float(tb1_post_arr[_kbi])\n"
        "                _b1_kb = int(h1_band[_kb])\n"
        "                _hs_b2 = _is_harmonic_subset_r234(_kb, list(active_pre_admit))\n"
        "                _b2_args = (\n"
        "                    _kb, is_disc, t > first_act, False, False, False, False,\n"
        "                    t - last_key_close_f.get(_kb, -999),\n"
        "                    _is_decaying_tail_blocked(_kb, t, max(_tb1p, 6.0)),\n"
        "                    float(_key_stats(t_ref_f, _kb)[4]),\n"
        "                    _p1p, _p1r, _tb1p, h1_post_max_5a, floor_hom, float(V_rev[_b1_kb]),\n"
        "                    _is_flanked_12(_kb, _ref_b2), _hs_b2,\n"
        "                )\n"
        "                if _eval_b2_cand(*_b2_args):\n"
        "                    if _s3_b2_am_cd and _hs_b2:\n"
        "                        _par_rise_b2 = any(\n"
        "                            float(p1_post_arr[_ka - MIDI_LO]) >= 1.58 * max(float(p1_pre_arr[_ka - MIDI_LO]), floor_hom)\n"
        "                            for _ka in active_pre_admit if (_kb - _ka) in (12, 19, 24)\n"
        "                        )\n"
        "                        if _par_rise_b2:\n"
        "                            _cd_h1_kb = float(np.max(cd_norm[t : min(T, t + 2), _b1_kb])) if _b1_kb >= 0 else 1.0\n"
        "                            if not _eval_b2_cand(*_b2_args, True, True, _cd_h1_kb):\n"
        "                                diag['n_r4_s7b_am_cd_rej'] += 1\n"
        "                                continue\n"
        "                    b2_eligible.add(_kb)\n"
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "tr_b2_elig",
    )
    src = _replace_once(
        src,
        "                if (t > first_act) and (k_new not in async_nov):\n"
        "                    continue\n",
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible):\n"
        "                    continue\n",
        "tr_b2_gate",
    )
    src = _replace_once(
        src,
        "                _admit_note(k_new, t, t_ref_f, t_next, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)\n\n"
        "        # 8. Residual-conditioned `S3a` pass\n",
        "                _admit_note(k_new, t, t_ref_f, t_next, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)\n"
        "                if k_new in b2_eligible:\n"
        "                    diag['n_r4_s7b_admit'] += 1\n"
        "            prev_S_solved = set(S_solved)\n\n"
        "        # 8. Residual-conditioned `S3a` pass\n",
        "tr_b2_prev",
    )

    # 7. Step 8: pend_s8 capture, is_step8=True, Track D2 flanked rescue
    src = _replace_once(
        src,
        "        if rem_res:\n"
        "            pend_s8 = {ks for ks in ALL_PITCHES if (ks not in active) and (ks not in rem_res) and (diff_rho_streak.get(ks, 0) >= 1)}\n",
        "        pend_s8: Set[int] = set()\n"
        "        if rem_res:\n"
        "            pend_s8 = {ks for ks in ALL_PITCHES if (ks not in active) and (ks not in rem_res) and (diff_rho_streak.get(ks, 0) >= 1)}\n",
        "tr_s8_pend",
    )
    src = _replace_once(
        src,
        "                S_res, _, fit_res = _call_s3a(\n"
        "                    v6_res, p_raw_res, tb_res, ex_loc[\"f_peak_h1\"], max(1, max_poly - len(active)),\n"
        "                    ex_loc[\"h1_is_peak\"], ex_loc[\"mod_band_db\"], nf_loc, tsp_loc,\n"
        "                    async_novelty=rem_res, async_sub_witness=None,\n"
        "                )\n",
        "                S_res, _, fit_res = _call_s3a(\n"
        "                    v6_res, p_raw_res, tb_res, ex_loc[\"f_peak_h1\"], max(1, max_poly - len(active)),\n"
        "                    ex_loc[\"h1_is_peak\"], ex_loc[\"mod_band_db\"], nf_loc, tsp_loc,\n"
        "                    async_novelty=rem_res, async_sub_witness=None, is_step8=True,\n"
        "                )\n",
        "tr_s8_call",
    )
    src = _replace_once(
        src,
        "                if fit_res is not None:\n"
        "                    s_new_8: Set[int] = s_new_7b | {\n"
        "                        kr for kr in S_res\n"
        "                        if (kr in rem_res) and (kr not in active_pre_admit) and (kr not in just_closed)\n"
        "                    }\n",
        "                if fit_res is not None:\n"
        "                    d2_eligible: Set[int] = set()\n"
        "                    if _s3_d2 and (not (falling_cd_only or all_decaying)):\n"
        "                        active_s8_pre = set(active.keys())\n"
        "                        _ref_s8 = active_s8_pre | set(S_solved)\n"
        "                        occ_guard_s8 = np.zeros(N_B, dtype=bool)\n"
        "                        for _ka8 in _ref_s8:\n"
        "                            occ_guard_s8 |= bmask_guard[_ka8][:N_B]\n"
        "                        for _kr8 in sorted(S_res):\n"
        "                            if (_kr8 in rem_res) or (_kr8 in active_s8_pre) or (_kr8 in just_closed) or (_kr8 >= 97):\n"
        "                                continue\n"
        "                            _b18 = h1_band[_kr8]; _ki8 = _kr8 - MIDI_LO\n"
        "                            _ph1_post8 = float(np.mean(P_tot[t + 1 : t_post_end, _b18])) if (t + 1 < t_post_end) else float(P_tot[t, _b18])\n"
        "                            _ph1_pre8 = float(np.mean(P_tot[t_pre_lo:t, _b18])) if (t > t_pre_lo) else 0.0\n"
        "                            _bp8 = any((_ks8 < _kr8) and bool(bmask_guard[_ks8][_b18]) for _ks8 in pend_s8)\n"
        "                            if _eval_d2_cand(\n"
        "                                _kr8, False, False, False, False, _bp8,\n"
        "                                bool(occ_guard_s8[_b18]), _is_harmonic_subset_r234(_kr8, list(_ref_s8)),\n"
        "                                _is_flanked_12(_kr8, active_s8_pre), t - last_key_close_f.get(_kr8, -999),\n"
        "                                float(p_raw_res[_ki8, 0]), p_mix_frame_max, float(tb_res[_ki8, 0]),\n"
        "                                _is_decaying_tail_blocked(_kr8, t, 8.0), float(_key_stats(t_ref_f, _kr8)[4]),\n"
        "                                _ph1_post8, _ph1_pre8, floor_hom, float(V_rev[_b18]),\n"
        "                            ):\n"
        "                                d2_eligible.add(_kr8)\n"
        "                    s_new_8: Set[int] = s_new_7b | {\n"
        "                        kr for kr in S_res\n"
        "                        if ((kr in rem_res) or (kr in d2_eligible)) and (kr not in active_pre_admit) and (kr not in just_closed)\n"
        "                    }\n",
        "tr_d2_elig",
    )
    src = _replace_once(
        src,
        "                        if (k_r not in rem_res) or (k_r in active) or (k_r in just_closed):\n"
        "                            continue\n",
        "                        if ((k_r not in rem_res) and (k_r not in d2_eligible)) or (k_r in active) or (k_r in just_closed):\n"
        "                            continue\n",
        "tr_d2_gate",
    )
    src = _replace_once(
        src,
        "                        _admit_note(k_r, t, t_ref_f, t_next, fit_res, v6_res_h, len(S_res), False, use_res_snap=True, best_ch=res_best_ch.get(k_r, 0))\n"
        "                        accepted_res.add(k_r)\n",
        "                        _admit_note(k_r, t, t_ref_f, t_next, fit_res, v6_res_h, len(S_res), False, use_res_snap=True, best_ch=res_best_ch.get(k_r, 0))\n"
        "                        accepted_res.add(k_r)\n"
        "                        if k_r in d2_eligible:\n"
        "                            last_key_trig_f[k_r] = t\n"
        "                            diag['n_d2_s8_rescue'] += 1\n",
        "tr_d2_admit",
    )

    ns = dict(g04_s1_mod.__dict__)
    ns["_is_flanked_12"] = is_flanked_12
    ns["_eval_b2_cand"] = eval_b2_candidate
    ns["_eval_d2_cand"] = eval_d2_candidate
    exec(compile(src, "<track_notes_g04s3>", "exec"), ns)
    _COMPILED_TRACK_SRC = src
    _COMPILED_TRACK = ns["track_notes_g04s1"]
    return _COMPILED_TRACK


def run_g04s3_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    s2_cfg: Any,
    s3b_cfg: Any,
    g4_cfg: Any,
    s3_cfg: Optional[G04S3Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    nmf_model_in: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop `G04-S3` tracker with mandatory triple caller guard & fresh `s3a_cache`."""
    par = parents or load_parents(verify_sha=True)
    g04_s2 = par["g04_s2"]
    g04_s1 = par["g04_s1"]
    g03_s2 = par["g03_s2"]
    validate_triple_caller_guard(s3b_cfg, g4_cfg, s2_cfg, g04_s2)
    g03_s2.assert_cal_compatible(cal, require_g03=True)
    s3c = s3_cfg if s3_cfg is not None else G04S3Config()
    assert s3c.extra_mode in ("none", "raw0", "scur", "scur_fl10"), f"Invalid extra_mode: {s3c.extra_mode}"

    fe = fe_in if fe_in is not None else par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    nmf_model = None
    causal_builder = None
    if s3c.extra_mode != "none":
        fit_cfg = g04_s2.make_hybrid_nmf_cfg(s2_cfg)
        if s3c.causal_dict:
            causal_builder = CausalDictBuilder(wav, bank, cal, fit_cfg, par)
        else:
            nmf_model = nmf_model_in if nmf_model_in is not None else g04_s2._fit_song_nmf_model_for_tracker(wav, bank, cal, fit_cfg, fe, par)

    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=int(s2_cfg.max_poly))
    proxy = S3aProxyG04S3(par, s2_cfg=s2_cfg, f3_cfg=f3_cfg, s3_cfg=s3c, nmf_model=nmf_model, causal_builder=causal_builder, proxy_cache=proxy_cache)
    call_parents = {"b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"], "s3a": proxy, "s3b": par["s3b"]}
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}

    if s3c.needs_custom_tracker():
        tr_fn = _get_track_notes_g04s3(g04_s1)
        ev_raw, grid_100, tr_diag = tr_fn(
            wav, bank, cal, cfg=s3b_cfg, return_frame_grid_100ms=bool(return_grid),
            parents=call_parents, fe_in=fe, fe10_in=fe10_in,
            s3a_cache=fresh_cache, return_diagnostics=True, g4_cfg=g4_cfg, s3_cfg=s3c,
        )
    else:
        ev_raw, grid_100, tr_diag = g04_s1.track_notes_g04s1(
            wav, bank, cal, cfg=s3b_cfg, return_frame_grid_100ms=bool(return_grid),
            parents=call_parents, fe_in=fe, fe10_in=fe10_in,
            s3a_cache=fresh_cache, return_diagnostics=True, g4_cfg=g4_cfg,
        )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "s2_cfg": dataclasses.asdict(s2_cfg),
        "g4_cfg": dataclasses.asdict(g4_cfg),
        "s3_cfg": dataclasses.asdict(s3c),
        "causality": s3c.causality_tag(),
        "pins": list(PIN_IDS),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    return events, grid_100, diag


def _make_synth_chord(sr: int, dur_s: float, notes: Sequence[Tuple[int, float, float, float, float]], b1: Any, amp: float = 0.25) -> np.ndarray:
    """Synthetic deterministic stereo chord (0 real audio) for --selftest."""
    n = int(round(dur_s * sr))
    w = np.zeros((n, 2), dtype=np.float64)
    for k, t0, t1, pan, h2_boost in notes:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        f0 = float(b1.midi_to_hz(k))
        sig = np.sin(2.0 * math.pi * f0 * t)
        for h in range(2, 7):
            if h * f0 >= 0.45 * sr:
                break
            g = (h2_boost if h == 2 else 1.0) / float(h ** 1.3)
            sig += g * np.sin(2.0 * math.pi * h * f0 * t)
        env = np.minimum(1.0, t / 0.010) * np.minimum(1.0, (t1 - t0 - t) / 0.015)
        sig *= amp * env
        gl = math.cos(0.25 * math.pi * (1.0 + pan))
        gr = math.sin(0.25 * math.pi * (1.0 + pan))
        w[i0:i1, 0] += gl * sig
        w[i0:i1, 1] += gr * sig
    return w


def run_selftest() -> int:
    """Run `>= 36` deterministic self-test checks (`0` real audio, `0` blind access)."""
    install_blind_guard("G04_S3_SELFTEST")
    t0 = time.perf_counter()
    results: List[Tuple[int, str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        idx = len(results) + 1
        results.append((idx, name, bool(ok), detail))
        st = "PASS" if ok else "FAIL"
        print(f"  [{idx:02d}] {st} {name}" + (f" ({detail})" if detail else ""), flush=True)

    # 1-4: Frozen SHAs, AST, allow_pickle, audit-hook
    br = Path(__file__).resolve().parents[2]
    sha_ok = all(sha256_file(br / rel) == exp for rel, exp in FROZEN_9_PATHS.values())
    chk("frozen_9_shas", sha_ok, f"{len(FROZEN_9_PATHS)}/9")
    self_p = Path(__file__).resolve()
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_e = [n.lineno for n in tree.body if isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant)]
    chk("ast_top_expr_empty", top_e == [], f"top={top_e}")
    bad_pk = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "allow_pickle" and not (isinstance(n.value, ast.Constant) and n.value.value is False)]
    chk("allow_pickle_false", bad_pk == [], f"bad={bad_pk}")
    blocked = False
    try:
        open(str(br / "benchmarks/G04/tier_a_blind/fake.json"), "r")
    except PermissionError:
        blocked = True
    except FileNotFoundError:
        blocked = False
    chk("audit_hook_blocks_blind", blocked)

    par = load_parents(verify_sha=True)
    g04_s2, g04_s1, g03_s2, b1 = par["g04_s2"], par["g04_s1"], par["g03_s2"], par["b1"]
    win_s3b = g03_s2.make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_c12 = g04_s1.G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15")
    g4_p0 = g04_s1.G04S1Config(max_poly=8, f1_variant="D15")
    s2_ref = g04_s2.G04S2Config(family="f3kron", s2a_mode="none")
    s2_sk12 = g04_s2.G04S2Config(family="f3kron", s2a_mode="skirt12")
    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=8)

    # 5-10: Triple caller guard
    def _rejects(a: Any, b: Any, c: Any) -> bool:
        try:
            validate_triple_caller_guard(a, b, c, g04_s2)
            return False
        except ValueError:
            return True

    chk("guard_rejects_s3b_none", _rejects(None, g4_c12, s2_ref))
    chk("guard_rejects_g4_none", _rejects(win_s3b, None, s2_ref))
    chk("guard_rejects_s2_none", _rejects(win_s3b, g4_c12, None))
    chk("guard_rejects_lockout_true", _rejects(dataclasses.replace(win_s3b, use_s3b2_lockout=True), g4_c12, s2_ref))
    chk("guard_rejects_s2_use_c1", _rejects(win_s3b, g4_c12, dataclasses.replace(s2_ref, use_c1=True)))
    chk("guard_rejects_f1_or_mp", _rejects(dataclasses.replace(win_s3b, f1_variant="X"), g4_c12, s2_ref) and _rejects(win_s3b, g4_c12, dataclasses.replace(s2_ref, max_poly=6)))
    chk("guard_accepts_valid", not _rejects(win_s3b, g4_c12, s2_sk12))

    # Build calibrations (C7)
    cals = build_calibrations(par)
    bank48, cal48, bank441, cal441 = cals["bank48"], cals["cal48"], cals["bank441"], cals["cal441"]
    chk("c7_drel_desc_48_441", cal48["g04s2_nmf_ls_drel"] == 0.2 and cal441["g04s2_nmf_ls_drel"] == 0.2,
        f"48={cal48['g04s2_nmf_ls_drel']},441={cal441['g04s2_nmf_ls_drel']}")

    # 13-15: Parity s3_0 & skirt12 vs g04_s2 / g04_s1
    w_syn = _make_synth_chord(48000, 1.2, [(48, 0.10, 0.90, -0.3, 1.0), (55, 0.10, 0.90, 0.2, 1.0), (60, 0.40, 0.95, 0.4, 1.2)], b1)
    c_pts = np.array([int(0.55 * 48000), int(0.65 * 48000), int(0.75 * 48000)], dtype=np.int64)
    ex = bank48.extract(w_syn, centers_samp=c_pts)
    v6, pr, tb = np.mean(ex["V_mr"], 0), np.median(ex["P_raw_db"], 0), np.median(ex["TBCR_db"], 0)
    S_g2, sc_g2, _ = g04_s2.infer_frame_g04s2(v6, pr, tb, ex["f_peak_h1"], cal48, cfg=s2_ref, f3_cfg=f3_cfg, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents=par)
    S_g3, sc_g3, _ = infer_frame_g04s3(v6, pr, tb, ex["f_peak_h1"], cal48, s2_cfg=s2_ref, f3_cfg=f3_cfg, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents=par)
    chk("parity_frame_s3_0", S_g2 == S_g3 and float(np.max(np.abs(sc_g2 - sc_g3))) == 0.0, f"S={S_g3}")

    S_sk2, sc_sk2, _ = g04_s2.infer_frame_g04s2(v6, pr, tb, ex["f_peak_h1"], cal48, cfg=s2_sk12, f3_cfg=f3_cfg, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents=par)
    S_sk3, sc_sk3, _ = infer_frame_g04s3(v6, pr, tb, ex["f_peak_h1"], cal48, s2_cfg=s2_sk12, f3_cfg=f3_cfg, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents=par)
    chk("parity_frame_skirt12", S_sk2 == S_sk3 and float(np.max(np.abs(sc_sk2 - sc_sk3))) == 0.0, f"S={S_sk3}")

    ev_2, _, _ = g04_s2.run_g04s2_track(w_syn, bank48, cal48, s2_ref, win_s3b, g4_c12, parents=par, return_grid=False)
    ev_3, _, _ = run_g04s3_track(w_syn, bank48, cal48, s2_ref, win_s3b, g4_c12, G04S3Config(), parents=par, return_grid=False)
    chk("parity_track_s3_0", ev_2 == ev_3, f"n={len(ev_3)}")

    # 16: C5 Step 1 empty/white-noise returns [] (both cached & uncached, D-S3-1)
    w_wn = np.random.default_rng(0).normal(0.0, 1e-4, (48000, 2))
    ex_wn = bank48.extract(w_wn, centers_samp=np.array([7200, 14400, 21600], dtype=np.int64))
    v_w, p_w, t_w = np.mean(ex_wn["V_mr"], 0), np.median(ex_wn["P_raw_db"], 0), np.median(ex_wn["TBCR_db"], 0)
    s1c_w: Dict[str, Any] = {}
    infer_frame_g04s3(v_w, p_w, t_w, ex_wn["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_wn["h1_is_peak"], ex_wn["mod_band_db"], step1_cache=s1c_w, parents=par)
    Sw_c, _, _ = infer_frame_g04s3(v_w, p_w, t_w, ex_wn["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_wn["h1_is_peak"], ex_wn["mod_band_db"], step1_cache=s1c_w, parents=par, extra_cands=[48, 52, 55, 60])
    Sw_u, _, _ = infer_frame_g04s3(v_w, p_w, t_w, ex_wn["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_wn["h1_is_peak"], ex_wn["mod_band_db"], step1_cache=None, parents=par, extra_cands=[48, 52, 55, 60])
    chk("c5_white_noise_empty_cached_and_uncached", Sw_c == [] and Sw_u == [], f"c={Sw_c},u={Sw_u}")

    # 17: C5 Step 2 rejects bogus k2>=97 and ct_err>25 / non-tonal extra_cands
    f_pk_bad = ex["f_peak_h1"].copy()
    f_pk_bad[100 - MIDI_LO] *= 1.05
    f_pk_bad[61 - MIDI_LO] *= 1.04
    S_bog, _, _ = infer_frame_g04s3(v6, pr, tb, f_pk_bad, cal48, s2_sk12, f3_cfg, ex["h1_is_peak"], ex["mod_band_db"], parents=par, extra_cands=[100, 61, 21, 108])
    chk("c5_rejects_bogus_extra", (100 not in S_bog) and (21 not in S_bog) and (108 not in S_bog), f"S={S_bog}")

    # 18: C5 R0_06 synthetic tremolo +1 st sideband rejected
    t_tr = np.arange(48000, dtype=np.float64) / 48000.0
    sig_tr = (1.0 + 0.35 * np.sin(2.0 * math.pi * 6.0 * t_tr)) * np.sin(2.0 * math.pi * float(b1.midi_to_hz(59)) * t_tr)
    for h in (2, 3, 4):
        sig_tr += (0.5 / h) * (1.0 + 0.35 * np.sin(2.0 * math.pi * 6.0 * t_tr)) * np.sin(2.0 * math.pi * h * float(b1.midi_to_hz(59)) * t_tr)
    w_tr = np.stack([0.2 * sig_tr, 0.2 * sig_tr], axis=1)
    ex_tr = bank48.extract(w_tr, centers_samp=np.array([12000, 20000, 28000], dtype=np.int64))
    S_tr, _, _ = infer_frame_g04s3(np.mean(ex_tr["V_mr"], 0), np.median(ex_tr["P_raw_db"], 0), np.median(ex_tr["TBCR_db"], 0), ex_tr["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_tr["h1_is_peak"], ex_tr["mod_band_db"], parents=par, extra_cands=[59, 71, 60])
    chk("c9_tremolo_sideband_60_rejected", S_tr == [59], f"S={S_tr}")

    # 19-20: D-S3-6 exact 0.0 causal-dictionary prefix test at 48 kHz & 44.1 kHz (non-empty extra_cands!)
    nmf_cfg = g04_s2.make_hybrid_nmf_cfg(s2_sk12)
    for tag_sr, sr_v, bk_v, cal_v in (("48k", 48000, bank48, cal48), ("44k1", 44100, bank441, cal441)):
        w_base = _make_synth_chord(sr_v, 2.5, [(48, 0.10, 1.50, -0.3, 1.0), (55, 0.20, 1.50, 0.3, 1.0), (60, 0.30, 1.50, 0.0, 1.0), (64, 0.40, 1.50, 0.2, 1.0)], b1)
        t_cut = 1.60
        t_samp = int(round(t_cut * sr_v))
        w_pert = w_base.copy()
        w_loud = _make_synth_chord(sr_v, 2.5, [(41, 1.50, 2.40, 0.0, 1.5), (53, 1.50, 2.40, -0.5, 1.5), (67, 1.50, 2.40, 0.5, 1.5)], b1, amp=2.5)
        w_pert[t_samp + 1:] = w_loud[t_samp + 1:]
        cb1 = CausalDictBuilder(w_base, bk_v, cal_v, nmf_cfg, par)
        cb2 = CausalDictBuilder(w_pert, bk_v, cal_v, nmf_cfg, par)
        m1, h1, _ = cb1.update(t_cut, frame_idx=80)
        m2, h2, _ = cb2.update(t_cut, frame_idx=80)
        # Fixed frozen v6_query before t_cut - 0.30
        ex_q = bk_v.extract(w_base, centers_samp=np.array([int(0.8 * sr_v), int(0.9 * sr_v), int(1.0 * sr_v)], dtype=np.int64))
        vq, pq, tq = np.mean(ex_q["V_mr"], 0), np.median(ex_q["P_raw_db"], 0), np.median(ex_q["TBCR_db"], 0)
        px1 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0", causal_dict=True), nmf_model=m1)
        px2 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0", causal_dict=True), nmf_model=m2)
        ec1, sil1 = px1.compute_extra_cands(vq, pq, tq, ex_q["f_peak_h1"], cal_v, 3, 0.20)
        ec2, sil2 = px2.compute_extra_cands(vq, pq, tq, ex_q["f_peak_h1"], cal_v, 3, 0.20)
        d_gb = float(np.max(np.abs(m1["g_b"] - m2["g_b"]))) if (m1 and m2) else 999.0
        d_am = float(np.max(np.abs(m1["alpha_m"] - m2["alpha_m"]))) if (m1 and m2) else 999.0
        d_pm = float(np.max(np.abs(m1["p_m"] - m2["p_m"]))) if (m1 and m2) else 999.0
        d_sr = abs(float(m1["s_ref"]) - float(m2["s_ref"])) if (m1 and m2) else 999.0
        ok_c = (m1 is not None) and (h1 == h2) and (d_am == 0.0) and (d_pm == 0.0) and (d_gb == 0.0) and (d_sr == 0.0) and (ec1 == ec2) and (len(ec1) > 0) and (not sil1)
        chk(f"causal_dict_prefix_0diff_{tag_sr}", ok_c, f"n_ec={len(ec1)},d_am={d_am},d_pm={d_pm},d_gb={d_gb},d_sr={d_sr}")

    # 21: Causal warmup (< 4 active past frames) returns model=None & does not silence-gate
    cb_w = CausalDictBuilder(w_syn, bank48, cal48, nmf_cfg, par)
    mw, hw, _ = cb_w.update(0.35, frame_idx=17)
    px_w = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0", causal_dict=True), nmf_model=mw)
    ec_w, sil_w = px_w.compute_extra_cands(v6, pr, tb, ex["f_peak_h1"], cal48, 3, 0.20)
    chk("causal_warmup_no_silence_gate", mw is None and ec_w == [] and not sil_w)

    # 22: Internal s3a_cache & T1.5 proxy_cache isolate nmf_model_hash on refresh (A-B1)
    pcache: Dict[bytes, Any] = {}
    scache: Dict[bytes, Any] = {b"dummy": ([], np.zeros(88), None)}
    w_long = _make_synth_chord(48000, 2.0, [(48, 0.05, 1.80, -0.3, 1.0), (55, 0.05, 1.80, 0.3, 1.0)], b1)
    cb_r = CausalDictBuilder(w_long, bank48, cal48, nmf_cfg, par)
    px_r = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0", causal_dict=True), causal_builder=cb_r, proxy_cache=pcache)
    chg = px_r.set_current_time(1.0, frame_idx=50, s3a_cache=scache)
    chk("causal_refresh_clears_s3a_cache", chg and len(scache) == 0 and px_r.nmf_model_hash != b"\x00" * 16)

    # 23: T1.5 proxy_cache distinguishes async_novelty, s2a_mode, extra_mode, scur_fl10, nmf_model_hash
    px_k1 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(forward_async_nov=True), proxy_cache=pcache)
    px_k2 = S3aProxyG04S3(par, s2_ref, f3_cfg, G04S3Config(forward_async_nov=True), proxy_cache=pcache)
    px_k3 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0"), nmf_model=px_r._nmf_model, proxy_cache=pcache)
    px_k4 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="scur"), nmf_model=px_r._nmf_model, proxy_cache=pcache)
    px_k5 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="scur_fl10"), nmf_model=px_r._nmf_model, proxy_cache=pcache)
    px_k1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, async_novelty={60})
    n_m1 = len(pcache)
    px_k1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, async_novelty={60})
    hit1 = px_k1.diag["n_proxy_cache_hits"]
    px_k1.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, async_novelty={67})
    n_m2 = len(pcache)
    px_k2.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48, async_novelty={60})
    n_m3 = len(pcache)
    px_k3.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48)
    n_m4 = len(pcache)
    px_k4.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48)
    n_m5 = len(pcache)
    px_k5.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48)
    n_m6 = len(pcache)
    m_alt = copy.deepcopy(px_r._nmf_model)
    m_alt["s_ref"] = float(m_alt["s_ref"]) * 1.125
    px_k6 = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="raw0"), nmf_model=m_alt, proxy_cache=pcache)
    px_k6.infer_frame_s3a(v6, pr, tb, ex["f_peak_h1"], cal48)
    n_m7 = len(pcache)
    chk("t15_proxy_cache_key_separation", hit1 == 1 and [n_m2-n_m1, n_m3-n_m2, n_m4-n_m3, n_m5-n_m4, n_m6-n_m5, n_m7-n_m6] == [1,1,1,1,1,1], f"sizes={n_m1}..{n_m7}")

    # 24: D-S3-2 scur mode returns valid list via score_frames_frozen_f3_nmf_v2
    px_sc = S3aProxyG04S3(par, s2_sk12, f3_cfg, G04S3Config(extra_mode="scur"), nmf_model=px_r._nmf_model)
    ec_sc, sil_sc = px_sc.compute_extra_cands(v6, pr, tb, ex["f_peak_h1"], cal48, 3, 0.20)
    chk("d_s3_2_scur_mode_works", isinstance(ec_sc, list) and (not sil_sc) and all(MIDI_LO <= x <= MIDI_HI for x in ec_sc), f"ec={ec_sc}")

    # 25: D-S3-3 & R4_sub hard-assert
    r4_rej = False
    try:
        infer_frame_g04s3(v6, pr, tb, ex["f_peak_h1"], cal48, s2_ref, f3_cfg, ex["h1_is_peak"], ex["mod_band_db"], parents=par, async_sub_witness={60})
    except AssertionError:
        r4_rej = True
    chk("r4_sub_hard_rejected", r4_rej)

    # 26: D-S3-3 s2a_mode='none' + async_novelty does NOT short-circuit to g03_s1
    _orig_g03_inf = par["g03_s1"].infer_frame_g03s1
    _g03_called = [0]
    def _spy_g03(*a: Any, **kw: Any) -> Any:
        _g03_called[0] += 1
        return _orig_g03_inf(*a, **kw)
    par["g03_s1"].infer_frame_g03s1 = _spy_g03
    try:
        infer_frame_g04s3(v6, pr, tb, ex["f_peak_h1"], cal48, s2_ref, f3_cfg, ex["h1_is_peak"], ex["mod_band_db"], parents=par, async_novelty=None)
        c_none = _g03_called[0]
        _g03_called[0] = 0
        S_ns, _, _ = infer_frame_g04s3(v6, pr, tb, ex["f_peak_h1"], cal48, s2_ref, f3_cfg, ex["h1_is_peak"], ex["mod_band_db"], parents=par, async_novelty={72})
        c_nov = _g03_called[0]
    finally:
        par["g03_s1"].infer_frame_g03s1 = _orig_g03_inf
    chk("d_s3_3_no_short_circuit_async", isinstance(S_ns, list) and c_none >= 1 and c_nov == 0, f"c_none={c_none},c_nov={c_nov}")

    # 27: Track B1 symmetric Step 2b + Step 5 source hooks AND behavioral retention in [0.45*tau, tau)
    b1_src_ok = (
        "(sp_sep or (k_sub in async_set))" in _COMPILED_INFER_SRC
        and "(k_hi in async_set)" in _COMPILED_INFER_SRC
        and "fac_34 = 0.55 if (k_sub in async_set)" in _COMPILED_INFER_SRC
        and "fac_34 = 0.55 if (k_hi in async_set)" in _COMPILED_INFER_SRC
    )
    b1_ret_hit = False
    for amp_oct in (0.04, 0.06, 0.08, 0.11, 0.14, 0.18, 0.22, 0.28, 0.35, 0.45):
        w_b1 = _make_synth_chord(48000, 1.0, [(48, 0.05, 0.90, 0.0, 1.0)], b1, amp=0.25) + _make_synth_chord(48000, 1.0, [(60, 0.05, 0.90, 0.0, 1.0)], b1, amp=amp_oct)
        ex_b1 = bank48.extract(w_b1, centers_samp=np.array([14400, 21600, 28800], dtype=np.int64))
        s_off, _, _ = infer_frame_g04s3(np.mean(ex_b1["V_mr"], 0), np.median(ex_b1["P_raw_db"], 0), np.median(ex_b1["TBCR_db"], 0), ex_b1["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_b1["h1_is_peak"], ex_b1["mod_band_db"], parents=par, async_novelty=None)
        s_on, _, _ = infer_frame_g04s3(np.mean(ex_b1["V_mr"], 0), np.median(ex_b1["P_raw_db"], 0), np.median(ex_b1["TBCR_db"], 0), ex_b1["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_b1["h1_is_peak"], ex_b1["mod_band_db"], parents=par, async_novelty={60})
        if (60 not in s_off) and (60 in s_on):
            b1_ret_hit = True
            break
    chk("b1_symmetric_s2b_s5_compiled_and_retains", b1_src_ok and b1_ret_hit, f"src={b1_src_ok},ret={b1_ret_hit}")

    # 28: Track B1 skips Step 8 forwarding & runs clean
    ev_b1, _, dg_b1 = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(forward_async_nov=True), parents=par)
    s8_strip_ok = ("is_step8=True" in _COMPILED_TRACK_SRC) and ("if is_step8:\n                async_novelty = None" in _COMPILED_TRACK_SRC)
    chk("b1_track_runs_and_strips_step8", isinstance(ev_b1, list) and dg_b1["causality"] == "frame-local-f3kron" and s8_strip_ok)

    # 29: C5 downward ka-{12,19} sub-octave guard (single-source-of-truth helper)
    sub_ok = (
        c5_suboct_allows(50, [60], False, 1.0, -50.0, 0.0, 40.0, 0.0)  # non-suboct allowed
        and (not c5_suboct_allows(48, [60], True, 8.0, -10.0, 0.0, 0.0, 0.0))   # weak tb rejected
        and (not c5_suboct_allows(48, [60], True, 12.0, -25.0, 0.0, 0.0, 0.0))  # too quiet rejected
        and (not c5_suboct_allows(48, [60], False, 12.0, -10.0, 0.0, 0.0, 0.0)) # no h1_pass rejected
        and (not c5_suboct_allows(41, [60], True, 12.0, -10.0, 0.0, 25.0, 0.0)) # ct_err>20 rejected (-19)
        and c5_suboct_allows(48, [60], True, 12.0, -10.0, 0.0, 5.0, 0.0)        # strong bass accepted
    )
    chk("c5_downward_suboct_guard_12_19", sub_ok)

    # 30: L <-> R swap invariance on F3-NMF-ls model (< 1e-12)
    ex_sw = bank48.extract(w_syn[:, ::-1], centers_samp=c_pts)
    fr_o = {"v6": v6, "p_raw_db": pr, "tbcr_db": tb, "f_peak_h1": ex["f_peak_h1"], "n_frames": 3, "t_span": 0.20}
    fr_s = {"v6": np.mean(ex_sw["V_mr"], 0), "p_raw_db": np.median(ex_sw["P_raw_db"], 0), "tbcr_db": np.median(ex_sw["TBCR_db"], 0), "f_peak_h1": ex_sw["f_peak_h1"], "n_frames": 3, "t_span": 0.20}
    _, sc_no, _, mo = g04_s2.infer_song_f3_nmf_v2([fr_o], cal48, cfg=nmf_cfg, parents=par, cap_max_poly=False)
    _, sc_ns, _, ms = g04_s2.infer_song_f3_nmf_v2([fr_s], cal48, cfg=nmf_cfg, parents=par, cap_max_poly=False)
    d_sw = max(float(np.max(np.abs(mo["g_b"] - ms["g_b"]))), abs(float(mo["s_ref"]) - float(ms["s_ref"])), float(np.max(np.abs(sc_no - sc_ns))))
    chk("nmf_ls_lr_swap_inv_lt_1e12", d_sw < 1e-12, f"max_diff={d_sw:.2e}")

    # 31: Track B2 single-source-of-truth gate clauses + runtime + s_new_7b wiring
    b2_kw = dict(kb=61, is_disc=True, after_first_act=True, in_active_pre=False, in_just_closed=False,
                 in_async_nov=False, in_prev_S=False, frames_since_close=10, decay_blocked=False,
                 dop_n=0.80, p1_post=2.0, p1_pre=1.0, tb1_post=2.0, h1_post_max=10.0,
                 floor_hom=1e-6, v_rev_b1=0.5, flanked_12=True, is_harm_subset=False)
    b2_gate_ok = (
        eval_b2_candidate(**b2_kw)
        and (not eval_b2_candidate(**{**b2_kw, "is_disc": False}))
        and (not eval_b2_candidate(**{**b2_kw, "in_prev_S": True}))
        and (not eval_b2_candidate(**{**b2_kw, "decay_blocked": True}))
        and (not eval_b2_candidate(**{**b2_kw, "dop_n": 0.71}))
        and (not eval_b2_candidate(**{**b2_kw, "kb": 97}))
        and (not eval_b2_candidate(**{**b2_kw, "p1_post": 1.50}))  # < 1.58x
        and (not eval_b2_candidate(**{**b2_kw, "flanked_12": False, "tb1_post": 3.9}))
        and (not eval_b2_candidate(**{**b2_kw, "is_harm_subset": True, "p1_post": 1.90}))  # < 2.0x
        and eval_b2_candidate(**{**b2_kw, "is_harm_subset": True, "p1_post": 2.05})
        and ("(ko in b2_eligible)" in _COMPILED_TRACK_SRC)
        and ("prev_S_solved = set(S_solved)" in _COMPILED_TRACK_SRC)
    )
    ev_b2, _, dg_b2 = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_b2_s7b_admit=True), parents=par)
    chk("b2_gates_and_track_clean", b2_gate_ok and isinstance(ev_b2, list) and "n_r4_s7b_admit" in dg_b2["tracker"])

    # 31b: D-S3b-1 b2_am_cd common-fate guard unit tests + __post_init__ guard + shared cache parity
    try:
        G04S3Config(use_b2_am_cd=True)
        b2_cfg_err = False
    except ValueError:
        b2_cfg_err = True
    b2_hs_kw = {**b2_kw, "kb": 71, "is_harm_subset": True, "p1_post": 2.20}
    b2_am_ok = (
        b2_cfg_err
        and (not eval_b2_candidate(**b2_hs_kw, use_b2_am_cd=True, parent_am_rising=(2.15 >= 1.58), cd_h1_k=0.099))
        and eval_b2_candidate(**b2_hs_kw, use_b2_am_cd=True, parent_am_rising=(0.70 >= 1.58), cd_h1_k=0.651)
        and eval_b2_candidate(**b2_hs_kw, use_b2_am_cd=True, parent_am_rising=(2.15 >= 1.58), cd_h1_k=0.35)
        and eval_b2_candidate(**{**b2_hs_kw, "is_harm_subset": False}, use_b2_am_cd=True, parent_am_rising=True, cd_h1_k=0.099)
        and eval_b2_candidate(**b2_hs_kw, use_b2_am_cd=False, parent_am_rising=True, cd_h1_k=0.099)
        and ("n_r4_s7b_am_cd_rej" in _COMPILED_TRACK_SRC)
        and ("use_b2_am_cd" not in inspect.getsource(S3aProxyG04S3._get_cfg_hash))
    )
    pc_b2 = {}
    _, _, _ = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_b2_s7b_admit=True), parents=par, proxy_cache=pc_b2)
    ev_b2am, _, dg_b2am = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_b2_s7b_admit=True, use_b2_am_cd=True), parents=par, proxy_cache=pc_b2)
    ev_b2am_u, _, _ = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_b2_s7b_admit=True, use_b2_am_cd=True), parents=par)
    chk("d_s3b_1_b2_am_cd_guard_and_cache", b2_am_ok and ev_b2am == ev_b2am_u and "n_r4_s7b_am_cd_rej" in dg_b2am["tracker"] and dg_b2am["proxy"]["n_proxy_cache_hits"] >= 1,
        f"hits={dg_b2am['proxy']['n_proxy_cache_hits']} rej={dg_b2am['tracker'].get('n_r4_s7b_am_cd_rej')}")

    # 32: Track D1 hook + runtime clean
    ev_d1, _, dg_d1 = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_d1_res_fullmix=True), parents=par)
    chk("d1_hook_and_track_clean", ("or _d1_trig:" in _COMPILED_TRACK_SRC) and isinstance(ev_d1, list) and "n_d1_res_fm" in dg_d1["tracker"])

    # 33: Track D2 single-source-of-truth gate (rescues 62 beside 51+12=63, rejects +12/+19, >=97, pend_s8, flat <1.25x)
    d2_kw = dict(kr=62, falling_or_decaying=False, in_rem_res=False, in_active_s8_pre=False,
                 in_just_closed=False, blocked_pend_s8=False, occ_guard_b1=False, is_harm_subset=False,
                 flanked_12_active=is_flanked_12(62, {51}), frames_since_close=10,
                 p_raw_res_h1=-15.0, p_mix_frame_max=0.0, tb_res_h1=4.0, decay_blocked=False,
                 dop_n=0.80, ph1_post=1.30, ph1_pre=1.0, floor_hom=1e-6, v_rev_b1=0.5)
    d2_gate_ok = (
        eval_d2_candidate(**d2_kw)
        and (not eval_d2_candidate(**{**d2_kw, "kr": 70, "is_harm_subset": True}))
        and (not eval_d2_candidate(**{**d2_kw, "kr": 97}))
        and (not eval_d2_candidate(**{**d2_kw, "blocked_pend_s8": True}))
        and (not eval_d2_candidate(**{**d2_kw, "occ_guard_b1": True}))
        and (not eval_d2_candidate(**{**d2_kw, "ph1_post": 1.20}))  # flat < 1.25x off=0 sideband
        and (not eval_d2_candidate(**{**d2_kw, "tb_res_h1": 3.4}))
        and (not eval_d2_candidate(**{**d2_kw, "flanked_12_active": is_flanked_12(68, {51})}))
        and ("(kr in d2_eligible)" in _COMPILED_TRACK_SRC)
        and ("last_key_trig_f[k_r] = t" in _COMPILED_TRACK_SRC)
    )
    ev_d2, _, dg_d2 = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_d2_s8_flank_rescue=True), parents=par)
    chk("d2_gates_and_track_clean", d2_gate_ok and isinstance(ev_d2, list) and "n_d2_s8_rescue" in dg_d2["tracker"])

    # 34: T1.5 shared proxy_cache exact 0.0 parity across tracker-only flags (a2 -> b2 -> d1 -> d2)
    pc_sh: Dict[bytes, Any] = {}
    ev_b2_c, _, dg_b2_c = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_b2_s7b_admit=True), parents=par, proxy_cache=pc_sh)
    ev_d2_c, _, dg_d2_c = run_g04s3_track(w_syn, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(use_d2_s8_flank_rescue=True), parents=par, proxy_cache=pc_sh)
    chk("t15_shared_cache_b2_d2_exact", ev_b2_c == ev_b2 and ev_d2_c == ev_d2 and dg_d2_c["proxy"]["n_proxy_cache_hits"] >= 1,
        f"hits={dg_d2_c['proxy']['n_proxy_cache_hits']}")

    # 35: D-S3-4 causality tags exact (C11: relabeled from duplicate #32)
    tags_ok = (
        G04S3Config().causality_tag() == "frame-local-f3kron"
        and G04S3Config(extra_mode="raw0", causal_dict=False).causality_tag() == "non-causal"
        and G04S3Config(extra_mode="scur", causal_dict=True).causality_tag() == "causal-dictionary"
    )
    chk("d_s3_4_causality_tags", tags_ok)

    # 36-41: R0 exact degree-0 gain invariance (0.5x vs 2.0x vs 100x) across B1, B2, B2+am_cd, D1, D2, C-raw0
    def _r0_eq(s3c: G04S3Config) -> bool:
        e1, _, _ = run_g04s3_track(w_syn * 0.5, bank48, cal48, s2_sk12, win_s3b, g4_c12, s3c, parents=par)
        e2, _, _ = run_g04s3_track(w_syn * 2.0, bank48, cal48, s2_sk12, win_s3b, g4_c12, s3c, parents=par)
        return [(x["pitch_midi"], x["onset_s"], x["offset_s"]) for x in e1] == [(x["pitch_midi"], x["onset_s"], x["offset_s"]) for x in e2]

    chk("r0_gain_inv_b1", _r0_eq(G04S3Config(forward_async_nov=True)))
    chk("r0_gain_inv_b2", _r0_eq(G04S3Config(use_b2_s7b_admit=True)))
    chk("r0_gain_inv_b2_am_cd", _r0_eq(G04S3Config(use_b2_s7b_admit=True, use_b2_am_cd=True)))
    chk("r0_gain_inv_d1", _r0_eq(G04S3Config(use_d1_res_fullmix=True)))
    chk("r0_gain_inv_d2", _r0_eq(G04S3Config(use_d2_s8_flank_rescue=True)))
    # Frame-level R0 < 1e-12 on 0.5x vs 100x
    ex_100 = bank48.extract(w_syn * 100.0, centers_samp=c_pts)
    ex_05 = bank48.extract(w_syn * 0.5, centers_samp=c_pts)
    _, sc_05, _ = infer_frame_g04s3(np.mean(ex_05["V_mr"], 0), np.median(ex_05["P_raw_db"], 0), np.median(ex_05["TBCR_db"], 0), ex_05["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_05["h1_is_peak"], ex_05["mod_band_db"], parents=par, extra_cands=[48, 55, 60])
    _, sc_100, _ = infer_frame_g04s3(np.mean(ex_100["V_mr"], 0), np.median(ex_100["P_raw_db"], 0), np.median(ex_100["TBCR_db"], 0), ex_100["f_peak_h1"], cal48, s2_sk12, f3_cfg, ex_100["h1_is_peak"], ex_100["mod_band_db"], parents=par, extra_cands=[48, 55, 60])
    d_r0 = float(np.max(np.abs(sc_05 - sc_100)))
    chk("r0_frame_100x_lt_1e12", d_r0 < 1e-12, f"max_diff={d_r0:.2e}")

    # 38: C5 Track C non-causal & causal-dictionary closed-loop R0 exact + Fraction gate comparator
    e_c1, _, _ = run_g04s3_track(w_syn * 0.5, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(extra_mode="raw0"), parents=par)
    e_c2, _, _ = run_g04s3_track(w_syn * 100.0, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(extra_mode="raw0"), parents=par)
    chk("r0_track_c_raw0_exact_05_2_100", _r0_eq(G04S3Config(extra_mode="raw0")) and e_c1 == e_c2)
    e_cc1, _, _ = run_g04s3_track(w_long * 0.5, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(extra_mode="scur", causal_dict=True), parents=par)
    e_cc2, _, _ = run_g04s3_track(w_long * 2.0, bank48, cal48, s2_sk12, win_s3b, g4_c12, G04S3Config(extra_mode="scur", causal_dict=True), parents=par)
    chk("r0_track_c_causal_scur_exact", e_cc1 == e_cc2)
    chk("fraction_comparator_sanity", Fraction(4, 9) >= Fraction(4444, 10000) and Fraction(1, 18) < Fraction(2, 18))

    # 39: Protocol v1.1 SHA matches byte-frozen lock (D-S3-8)
    proto_p = Path(__file__).resolve().parent / "G04_S3_PROTOCOL.md"
    p_sha = sha256_file(proto_p) if proto_p.is_file() else ""
    chk("protocol_v11_sha_match", p_sha == PROTOCOL_V11_SHA, f"{p_sha[:12]}")

    # 40: Blind-tag rejection helper sanity
    def _blind_forbidden(run_tag: str, out_dir: str, mpaths: Sequence[str], splits: Sequence[str], t11: bool, t15: bool) -> bool:
        if not (t11 or t15):
            return False
        blob = " ".join([run_tag, out_dir, *mpaths, *splits]).lower()
        return "blind" in blob

    chk("blind_tag_guard_t11_t15", _blind_forbidden("s3a_blind", "x", [], [], True, False) and _blind_forbidden("s3a", "/tmp/blind_out", [], [], False, True) and _blind_forbidden("s3a", "x", ["tier_b_blind"], [], True, False) and (not _blind_forbidden("s3a", "dev_run_s3a", ["tier_b_dev"], ["dev"], True, True)))

    n_ok = sum(1 for _, _, ok, _ in results if ok)
    n_tot = len(results)
    print(f"\n[SELFTEST] {n_ok}/{n_tot} PASS in {time.perf_counter()-t0:.2f}s (0 real audio, 0 blind access)", flush=True)
    return 0 if n_ok == n_tot else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return run_selftest()
    print("Usage: python -I -B g04_s3_observer.py --selftest")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
