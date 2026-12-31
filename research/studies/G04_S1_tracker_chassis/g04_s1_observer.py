#!/usr/bin/env python3
"""`G04-S1` `S3b-v2` Tracker Chassis & `S3b <-> F3` Interface (`R71-Branch-G`).

Implements Director Entry 062 (`#470`, unanimous 6/6 `AUTO-GO G04-S1a`) & `G04_S1_PROTOCOL.md` (`v1.2`):
- Zero-byte-edit across ALL `7` frozen parent modules (`B1`, `S1b`, `S2b`, `S3a`, `S3b`, `G03_S1`, `G03_S2`).
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()` (`AST top_expr == []`).
- Zero hardcoded private directory literals, zero `np.load` without `allow_pickle=False`,
  zero real audio enrolled, zero `general_separator_bank` reads, strictly CPU-only, degree-0 gain-invariant.
- Explicit `F3_FRAME_CFG` (`use_a/b/c/c_fix1/c_fix2=True`, all others `False`, `max_poly=8`) and
  explicit `WINNER_S3B_CFG` (`use_s3b2_lockout=False, f1_variant="D15", max_poly=8`).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib.util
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

EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
}

FORBIDDEN_TOKENS = (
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
_GUARD_INSTALLED = False


@dataclass(frozen=True)
class G04S1Config:
    """Isolated 1-factor `G04-S1/S1b` configuration (all `False` == exact `S1-0` `F3-Kron` parity).

    Note: `R2b-i` (`sf_key` `cand_set`) was permanently retired in Director Entry 063 (`#480`).
    """
    use_r1_plate: bool = False
    use_r1_v2: bool = False
    use_r2a_restrike: bool = False
    use_r2b_ii_anov: bool = False
    use_r3_swell: bool = False
    r3a_rise_fac: float = 1.10
    use_r4_async: bool = False
    use_r4_sub_only: bool = False
    max_poly: int = 8
    f1_variant: str = "D15"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard(tag: str = "G04_S1") -> None:
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad} in {s}")

    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def _branch_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_mod_checked(mod_name: str, path: Path, expected_sha: str, verify_sha: bool) -> Any:
    if verify_sha:
        got = sha256_file(path)
        if got != expected_sha:
            raise AssertionError(f"Frozen module SHA mismatch for {mod_name}: {got} != {expected_sha}")
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {mod_name} at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_frozen_shas() -> Dict[str, str]:
    br = _branch_root()
    rels = {
        "B1": "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": "studies/G03_F3_representation/g03_s2_observer.py",
    }
    out: Dict[str, str] = {}
    for k, rel in rels.items():
        got = sha256_file(br / rel)
        assert got == EXPECTED_SHAS[k], f"Frozen SHA mismatch {k}: {got} != {EXPECTED_SHAS[k]}"
        out[k] = got
    return out


def load_parents(verify_sha: bool = True) -> Dict[str, Any]:
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None:
        if verify_sha:
            verify_frozen_shas()
        return dict(_PARENTS_CACHE)
    br = _branch_root()
    g03_s2 = _load_mod_checked(
        "g03_s2_observer_frozen_g04s1",
        br / "studies" / "G03_F3_representation" / "g03_s2_observer.py",
        EXPECTED_SHAS["G03_S2"],
        verify_sha,
    )
    sub = g03_s2.load_parents(verify_sha=verify_sha)
    if verify_sha:
        verify_frozen_shas()
    _PARENTS_CACHE = dict(sub)
    _PARENTS_CACHE["g03_s2"] = g03_s2
    return dict(_PARENTS_CACHE)


def build_calibrations(parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    par = parents or load_parents(verify_sha=True)
    return par["g03_s2"].build_calibrations(par)


def _overlap_idx(times: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """`D4` 20 ms frame overlap pinned on `[lo, hi]`, clamping to nearest valid frame if empty."""
    idx = np.flatnonzero((times + 0.01 >= lo) & (times - 0.01 <= hi))
    if idx.size == 0:
        mid = 0.5 * (lo + hi)
        return np.array([int(np.clip(int(np.argmin(np.abs(times - mid))), 0, max(0, len(times) - 1)))], dtype=np.int64)
    return idx


def bridge_same_pitch_gaps_g04s1(
    finished_events: Sequence[Dict[str, Any]],
    times: np.ndarray,
    sf_tot: np.ndarray,
    cd_norm: np.ndarray,
    P_fast: np.ndarray,
    key_h6: Dict[int, List[int]],
    norm_pol6_fn: Any,
    min_gap_s: float = 0.005,
    max_gap_s: float = 0.060,
) -> Tuple[List[Dict[str, Any]], int]:
    """`(R3b)` Flux-gated `5–60 ms` left-to-right chained same-pitch gap bridge (excludes `0.0 ms` restrike snaps)."""
    if len(finished_events) < 2 or len(times) == 0:
        return [dict(e) for e in finished_events], 0
    ordered = sorted(
        (dict(e) for e in finished_events),
        key=lambda e: (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])),
    )

    def _ev_pk(ev: Dict[str, Any], bnds: List[int]) -> float:
        ix = _overlap_idx(times, float(ev["onset_s"]), float(ev["offset_s"]))
        return float(np.max(np.sum(P_fast[ix][:, bnds], axis=1)))

    merged: List[Dict[str, Any]] = []
    merged_pks: List[float] = []
    n_merges = 0
    for nxt in ordered:
        k_n = int(nxt["pitch_midi"])
        bnds = key_h6[k_n]
        pk_n = _ev_pk(nxt, bnds)
        if not merged or int(merged[-1]["pitch_midi"]) != k_n:
            merged.append(nxt)
            merged_pks.append(pk_n)
            continue
        cur = merged[-1]
        gap = float(nxt["onset_s"]) - float(cur["offset_s"])
        if (gap < min_gap_s - 1e-12) or (gap > max_gap_s + 1e-12):
            merged.append(nxt)
            merged_pks.append(pk_n)
            continue
        g_idx = _overlap_idx(times, float(cur["offset_s"]) - 0.02, float(nxt["onset_s"]) + 0.02)
        sf_max = float(np.max(sf_tot[g_idx]))
        cd_max = float(np.max(np.mean(cd_norm[g_idx][:, bnds], axis=1)))
        pf_min = float(np.min(np.sum(P_fast[g_idx][:, bnds], axis=1)))
        ref_pk = min(merged_pks[-1], pk_n)
        if (sf_max < 0.22) and (cd_max < 0.30) and (pf_min >= 0.12 * ref_pk):
            d1 = max(float(cur["offset_s"]) - float(cur["onset_s"]), 1e-6)
            d2 = max(float(nxt["offset_s"]) - float(nxt["onset_s"]), 1e-6)
            w_tot = d1 + d2
            cur["offset_s"] = max(float(cur["offset_s"]), float(nxt["offset_s"]))
            if ("_pol6" in cur) and ("_pol6" in nxt):
                cur["_pol6"] = norm_pol6_fn((d1 * np.asarray(cur["_pol6"], dtype=np.float64) + d2 * np.asarray(nxt["_pol6"], dtype=np.float64)) / w_tot)
            if ("_aspec" in cur) and ("_aspec" in nxt):
                asp = (d1 * np.asarray(cur["_aspec"], dtype=np.float64) + d2 * np.asarray(nxt["_aspec"], dtype=np.float64)) / w_tot
                asum = float(np.sum(asp))
                cur["_aspec"] = (asp / asum) if asum > 1e-30 else asp
            merged_pks[-1] = max(merged_pks[-1], pk_n)
            n_merges += 1
        else:
            merged.append(nxt)
            merged_pks.append(pk_n)

    merged.sort(key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"]), float(e["offset_s"])))
    return merged, n_merges


def _wallach_echo_veto_g04s1(
    k: int,
    t_s: float,
    post_tot: float,
    post_hi: float,
    post_l: float,
    post_r: float,
    pol_inc: np.ndarray,
    w_inc_h6: Optional[np.ndarray],
    cd_k: float,
    last_tap: Dict[int, Dict[str, Any]],
    floor_hom: float,
    cos_dist_fn: Any,
    is_active_restrike: bool = False,
    pre_tot: Optional[float] = None,
    pre_hi: Optional[float] = None,
    use_fp3: bool = False,
    use_r1: bool = False,
    use_r1_v2: bool = False,
    vr_ratio_k: float = 0.0,
    dop_n: float = 1.0,
    disp_n: float = 0.0,
    fast_jump_db: float = 99.0,
    has_shared_other_new: bool = False,
    p_h1_post: float = 0.0,
    p_h1_pre: float = 0.0,
    diag_out: Optional[Dict[str, Any]] = None,
) -> bool:
    """Wallach slapback / ping-pong echo veto (`F-P3` Entry 050 `#360` triangle-inequality amplitude fix)."""
    if k not in last_tap:
        return False
    prev = last_tap[k]
    dt_on = t_s - float(prev["t_s"])
    if dt_on <= 0.05:
        return False
    if is_active_restrike or ("t_off_s" not in prev) or (prev["t_off_s"] is None):
        dt = dt_on
    else:
        dt = min(dt_on, max(0.0, t_s - float(prev["t_off_s"])))
    if dt > 0.62:
        return False

    fl = 2.0 * floor_hom
    if use_r1 and (not is_active_restrike):
        pk_r1 = max(float(prev["tot"]), floor_hom)
        # (R1b-i) Deep diffuse modal-beat plate tail (before `if dp < 0.45`; never overwrite `prev["tot"]`!)
        if (
            (
                ((post_tot <= 0.05 * pk_r1) and (fast_jump_db < 3.0))
                or (use_r1_v2 and (post_tot <= 0.08 * pk_r1) and (fast_jump_db < 0.0))
            )
            and (vr_ratio_k >= 0.25)
            and (dop_n < 0.80)
            and (cd_k < 0.30)
        ):
            prev["t_off_s"] = t_s
            if diag_out is not None:
                diag_out["n_r1b_i_vetoes"] = int(diag_out.get("n_r1b_i_vetoes", 0)) + 1
            return True
        # (R1b-ii) Uncorroborated h1 under simultaneous shared-harmonic new-note entry
        t_off_prev = prev.get("t_off_s")
        if (
            (t_off_prev is not None)
            and (t_s - float(t_off_prev) <= 0.12)
            and has_shared_other_new
            and ((vr_ratio_k >= 0.04) or (disp_n >= 0.25))
            and (p_h1_post < 1.35 * max(p_h1_pre, floor_hom))
            and (p_h1_post <= 0.20 * max(float(prev.get("h1_peak", 0.0)), floor_hom))
        ):
            prev["t_off_s"] = t_s
            if diag_out is not None:
                diag_out["n_r1b_ii_vetoes"] = int(diag_out.get("n_r1b_ii_vetoes", 0)) + 1
            return True
    if use_fp3 and is_active_restrike and (pre_tot is not None):
        prev["tot"] = max(float(prev["tot"]), float(pre_tot))
    peak_tot = max(float(prev["tot"]), floor_hom)
    prev_hi_ratio = float(prev["hi_ratio"])
    cur_hi_ratio = post_hi / max(post_tot, floor_hom)
    dp = float(cos_dist_fn(pol_inc, prev["pol6"]))

    if dp < 0.45:
        if use_fp3 and is_active_restrike and (pre_tot is not None):
            # Triangle-inequality amplitude check (immune to exact in-phase `(1+g)^2 - 1` cross-term!)
            pt_pre = max(float(pre_tot), 0.0)
            pt_post = max(float(post_tot), 0.0)
            amp_inc = max(math.sqrt(pt_post) - math.sqrt(pt_pre), 0.0)
            amp_ok = amp_inc <= 0.80 * math.sqrt(peak_tot)
            inc_tot = max(pt_post - pt_pre, 0.0)
            if (pre_hi is not None) and (inc_tot > 0.05 * peak_tot):
                hi_ratio_use = max(float(post_hi) - float(pre_hi), 0.0) / max(inc_tot, fl)
            else:
                hi_ratio_use = cur_hi_ratio
            cd_br_ok = (cd_k < 0.20 and hi_ratio_use <= 0.95 * max(prev_hi_ratio, 1e-6)) or (
                cd_k < 0.18 and dp < 0.05 and hi_ratio_use <= 1.00 * max(prev_hi_ratio, 1e-6)
            )
            if amp_ok and cd_br_ok:
                prev["t_off_s"] = t_s
                # Do NOT overwrite `prev["tot"] = post_tot` on active-restrike veto (`#356/#360`)!
                return True
        else:
            if (post_tot <= 0.80 * peak_tot) and (cd_k < 0.25) and (cur_hi_ratio <= 0.95 * max(prev_hi_ratio, 1e-6)):
                prev["t_off_s"] = t_s
                prev["tot"] = post_tot
                return True
    else:
        orig_ch = int(prev["orig_ch"])
        orig_peak = max(float(prev["orig_lr"][orig_ch]), fl)
        orig_now = post_l if orig_ch == 0 else post_r
        orig_dropped = orig_now <= 0.50 * orig_peak
        spec_close = True
        if (w_inc_h6 is not None) and (prev.get("w_h6") is not None):
            spec_close = float(cos_dist_fn(w_inc_h6, prev["w_h6"])) <= 0.25
        if (post_tot <= 0.70 * peak_tot) and (cur_hi_ratio <= 1.15 * max(prev_hi_ratio, 1e-6)) and orig_dropped and spec_close:
            cur_ch = 0 if post_l >= post_r else 1
            prev["t_s"] = t_s
            prev["t_off_s"] = t_s
            prev["tot"] = post_tot
            prev["hi_ratio"] = cur_hi_ratio
            prev["pol6"] = pol_inc.copy()
            prev["orig_ch"] = cur_ch
            prev["orig_lr"] = (post_l, post_r)
            return True
    return False

def infer_frame_g04s1(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    cfg: Optional[Any] = None,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    n_frames: int = 3,
    t_span: float = 0.25,
    step1_cache: Optional[Dict[str, Any]] = None,
    parents: Optional[Dict[str, Any]] = None,
    return_meta: bool = False,
    async_novelty: Optional[Set[int]] = None,
    async_sub_witness: Optional[Set[int]] = None,
) -> Any:
    """Zero-shot `88`-key `F3-Kron` frame solver with Entry 055 `G1–G3` switches."""
    par = parents or load_parents(verify_sha=False)
    b1, s3a, g03_s1 = par["b1"], par["s3a"], par["g03_s1"]
    c = cfg if cfg is not None else g03_s1.G03S1Config()
    async_set: Set[int] = set(async_novelty) if async_novelty else set()
    async_sub_set: Set[int] = set(async_sub_witness) if async_sub_witness else set()
    if (not async_set) and (not async_sub_set):
        return g03_s1.infer_frame_g03s1(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            cfg=c, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
            parents={"b1": b1, "s3a": s3a}, return_meta=return_meta,
        )
    _aggregate_parents_stokes = g03_s1._aggregate_parents_stokes
    _build_unmask_map = g03_s1._build_unmask_map
    bloch6_to_stokes = g03_s1.bloch6_to_stokes
    compute_chimera_metric = g03_s1.compute_chimera_metric
    compute_coprime_anchor = g03_s1.compute_coprime_anchor
    stokes_null_power = g03_s1.stokes_null_power

    if not (c.use_c1 or c.use_a or c.use_b or c.use_c or c.use_c_hik):
        # Entry 056 G4: direct delegation to frozen `b1.infer_frame_s3a` for exact 0.0 parity vs Phase 0b `C0_B1`
        S, sc, fit = b1.infer_frame_s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal, max_poly=int(c.max_poly),
            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
        )
        if return_meta:
            return S, sc, fit, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
        return S, sc, fit

    if not (c.use_a or c.use_b or c.use_c or c.use_c_hik):
        scfg = s3a.S3aConfig(use_c1=bool(c.use_c1), max_poly=int(c.max_poly))
        S, sc, fit = s3a.infer_frame_g02s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            cfg=scfg, n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
        )
        if return_meta:
            return S, sc, fit, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
        return S, sc, fit

    N_B = int(b1.N_B)
    MIDI_LO = int(b1.MIDI_LO)
    MIDI_HI = int(b1.MIDI_HI)
    N_KEYS = int(b1.N_KEYS)
    ALL_PITCHES = b1.ALL_PITCHES

    A_k = cal["A_k"]
    A_k_T = cal.get("A_k_T") or {k: np.ascontiguousarray(v.T) for k, v in A_k.items()}
    bmask_harm = cal["bmask_harm"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    key_h_band = cal["key_h_band"]
    flat_h1 = float(cal["flat_floor_h1"])
    tau_card = float(cal["tau_card"])
    tau_foc = float(cal["tau_foc_soft"])
    tau_trim = float(cal["tau_trim_soft"])
    tau_r2_s1 = float(cal["tau_r2_s1"])
    tau_r2_w2 = float(cal["tau_r2_w2"])
    tau_r34_s1 = float(cal["tau_r34_s1"])
    tau_r34_w2 = float(cal["tau_r34_w2"])
    tau_pol_eo = float(cal["tau_pol_eo"])
    tau_mod_eo = float(cal["tau_mod_eo"])
    tau_asin_r = float(cal.get("tau_asin_r", 0.45))
    tau_asin_short = float(cal.get("tau_asin_short", max(tau_asin_r, 0.90)))
    tau_asin_eff = tau_asin_r if (n_frames >= 3 and t_span >= 0.18) else tau_asin_short
    tau_dop_r = float(cal.get("tau_dop_r", 0.50))
    tau_chimera = float(cal["g03_tau_chimera"])
    tau_ild = float(cal["g03_tau_ild"])
    tau_leak = float(cal["g03_tau_leak"])
    eff_max_poly = int(c.max_poly)

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = b1._build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    e_frame_max = max(float(np.max(tot_h)), fl)
    e_bg_med = max(float(np.median(tot_b)), fl)
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)
    ct_err = np.array([1200.0 * math.log2(max(float(f_peak_h1[ki]), 1.0) / float(b1.midi_to_hz(k))) if float(f_peak_h1[ki]) > 0.0 else 0.0 for ki, k in enumerate(ALL_PITCHES)], dtype=np.float64)

    def _fit(S_arg: List[int], **kw: Any) -> Dict[str, Any]:
        return s3a.fit_kronecker_g02s3(v6, S_arg, A_k, A_k_T, w_noise, fl, b1, use_zone_eq=False, **kw)

    # Step 0 + Step 1 (identical across all cells -> cacheable bit-identically!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    if step1_cache is not None and "done" in step1_cache:
        feasible = list(step1_cache["feasible"])
        h1_pass = step1_cache["h1_pass"]
        if not feasible or step1_cache["empty"]:
            if return_meta:
                return [], scores, step1_cache["best_fit1"], {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, step1_cache["best_fit1"]
        best_k1 = int(step1_cache["best_k1"])
        bf = step1_cache["best_fit1"]
        best_fit1 = {**bf, "p_by_k": {k: v.copy() for k, v in bf["p_by_k"].items()}, "a_by_k": {k: v.copy() for k, v in bf["a_by_k"].items()}, "pol6_by_k": {k: v.copy() for k, v in bf["pol6_by_k"].items()}}
    else:
        feasible = []
        h1_pass = np.zeros(N_KEYS, dtype=bool)
        for ki, k in enumerate(ALL_PITCHES):
            p_ref = float(np.max(p_raw_db[ki, 1:4]))
            h1_rel = float(h1_powers[ki] - p_ref) if p_ref > -190.0 else 0.0
            if k >= 97:
                ok_tonal = (tb_h1[ki] >= 12.0) and (h1_powers[ki] >= p_frame_max - 18.0)
            else:
                odd_vals = [float(tbcr_db[ki, hi]) for hi in (0, 2, 4) if tbcr_db[ki, hi] > -19.0]
                odd_med = float(np.median(odd_vals)) if odd_vals else -20.0
                n_real_h = sum(1 for hi in range(6) if tbcr_db[ki, hi] >= 7.5 and p_raw_db[ki, hi] >= p_frame_max - 36.0)
                ok_tonal = (
                    (tb_h1[ki] >= 10.0 and odd_med >= 8.0 and n_real_h >= 2)
                    or (tb_h1[ki] >= 7.5 and n_real_h >= 3 and h1_rel >= -10.0 and h1_powers[ki] >= p_frame_max - 25.0)
                    or (tb_h1[ki] >= 12.0 and n_real_h >= 2 and h1_powers[ki] >= p_frame_max - 25.0)
                    or (tb_h1[ki] >= 12.0 and h1_rel >= -8.0 and h1_powers[ki] >= p_frame_max - 3.0)
                )
            if ok_tonal: feasible.append(k)
            if (h1_rel >= flat_h1) and (tb_h1[ki] >= 6.0): h1_pass[ki] = True
        if not feasible:
            if step1_cache is not None:
                step1_cache.update({"done": True, "feasible": [], "h1_pass": h1_pass, "empty": True, "best_fit1": None})
            if return_meta: return [], scores, None, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, None
        v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
        pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum + 0.05 * max(0.0, (h1_powers[k-MIDI_LO] - p_frame_max + 25.0) / 25.0), k) for k in feasible if h1_pass[k-MIDI_LO]]
        if not pre_rank:
            pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
        pre_rank.sort(reverse=True)
        cand_s1 = [k for _, k in pre_rank[:14]]
        best_k1, best_fit1, best_J1 = cand_s1[0], None, float("inf")
        for k in cand_s1:
            fk = _fit([k], n_outer=3, mm_per_outer=10)
            if fk["J"] < best_J1:
                best_J1, best_k1, best_fit1 = fk["J"], k, fk
        assert best_fit1 is not None
        fit0 = _fit([], fixed_theta=np.zeros(6, dtype=np.float64))
        is_empty = (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05
        if step1_cache is not None:
            step1_cache.update({"done": True, "feasible": list(feasible), "h1_pass": h1_pass, "empty": is_empty, "best_k1": best_k1, "best_fit1": best_fit1})
        if is_empty:
            if return_meta: return [], scores, best_fit1, {"chimera_events": 0, "chimera_keys": set(), "unmasked_h1": set()}
            return [], scores, best_fit1

    S: List[int] = [best_k1]
    fit_S = best_fit1
    scores[best_k1 - MIDI_LO] = 1.0
    chimera_events = 0
    chimera_keys: Set[int] = set()
    unmasked_h1_keys: Set[int] = set()
    tried_chimera: Set[Tuple[int, Tuple[int, ...]]] = set()

    def _has_own_u_coal(ki_p: int, p_up: float) -> bool:
        return any(float(tbcr_db[ki_p, hi]) >= 12.0 and float(p_raw_db[ki_p, hi] - p_up) >= -18.0 for hi in (4, 6, 10))

    def _matches_imd_peak(ki_p: int, k_oct: int, k_5th: int, p_up: float) -> bool:
        if float(p_raw_db[ki_p, 0]) >= (p_up - 18.0) or _has_own_u_coal(ki_p, p_up): return False
        fp_lo, fp_oct, fp_5th = float(f_peak_h1[ki_p]), float(f_peak_h1[k_oct - MIDI_LO]), float(f_peak_h1[k_5th - MIDI_LO])
        if fp_lo <= 0.0 or fp_oct <= 0.0 or fp_5th <= 0.0: return False
        f_true = 0.5 * fp_oct; err_true = abs(fp_lo - f_true)
        for f_imd in (fp_5th - fp_oct, 2.0 * fp_oct - fp_5th):
            if abs(f_imd - f_true) < 0.0020 * fp_lo: continue
            err_imd = abs(fp_lo - f_imd)
            if err_imd < 0.45 * err_true and err_imd <= max(0.45, 0.004 * fp_lo): return True
        return False

    def _is_fifth_imd_ghost(k_lo: int, active_S: List[int]) -> bool:
        ko, k5 = k_lo + 12, k_lo + 19
        if ko not in active_S or k5 not in active_S: return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[ko - MIDI_LO, 0]), float(p_raw_db[k5 - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up): return False
        return (float(p_raw_db[ki, 0]) < (p_up - 32.0)) or _matches_imd_peak(ki, ko, k5, p_up)

    def _subset_pair_mask(ka: int, k_sub: int, active_base: List[int]) -> np.ndarray:
        s_other = np.zeros(N_B, dtype=bool)
        for ko in active_base:
            if ko != ka: s_other |= bmask_guard[ko][:N_B]
        m_pair = np.zeros(2 * N_B, dtype=bool)
        m_pair[:N_B] = (bmask_harm[ka][:N_B] | bmask_harm[k_sub][:N_B]) & (~s_other)
        b1s = h1_band[k_sub]
        if not s_other[b1s]: m_pair[b1s] = True
        return m_pair

    def _try_resolve_chimeras() -> bool:
        """G2: Check if any active `k in S` is a stereo-chimera; apply `REPLACE` or `SPLIT`."""
        nonlocal S, fit_S, chimera_events
        if chimera_events >= 6:
            return False
        changed = False
        for k_chk in list(S):
            a_v = fit_S["a_by_k"][k_chk]
            a_sum = max(float(np.sum(a_v)), 1e-30)
            if a_v.shape[0] < 7:
                continue
            inv_sh = float(np.sum(a_v[4:7]) / a_sum)
            if inv_sh < 0.45:
                continue
            og = np.zeros(N_B, dtype=bool)
            low_parents = []
            for ko in S:
                if ko != k_chk:
                    og |= bmask_guard[ko][:N_B]
                    if ko < k_chk and bool(bmask_guard[ko][h1_band[k_chk]]):
                        low_parents.append(ko)
            tk = (k_chk, tuple(low_parents))
            if tk in tried_chimera:
                continue
            is_ch, dk_up, _, _ = compute_chimera_metric(v6, k_chk, key_h_band, fit_S["pol6_by_k"][k_chk], og, fl, tau_chimera, tau_ild, MIDI_LO)
            if not is_ch:
                continue
            k_up = k_chk + dk_up
            if k_up > MIDI_HI:
                continue
            tried_chimera.add(tk)
            # Determine if h1(k_chk) is truly explained by a lower parent (REPLACE) vs free & strong (SPLIT)
            ki_c = k_chk - MIDI_LO
            b1_c = h1_band[k_chk]
            h1_explained = float(tb_h1[ki_c]) < 3.5
            if (not h1_explained) and low_parents:
                # Check if P_perp(h1 | low_parents) / I_h1 < tau_leak
                anc_lp = {}
                for lp in low_parents:
                    og_lp = np.zeros(N_B, dtype=bool)
                    for ko in S:
                        if ko != lp and ko != k_chk: og_lp |= bmask_guard[ko][:N_B]
                    anc_lp[lp] = compute_coprime_anchor(v6, lp, key_h_band, og_lp, fl, MIDI_LO)
                m_lp, u_lp, _, _ = _aggregate_parents_stokes(low_parents, anc_lp, fit_S, b1_c, A_k)
                I1_c, s1_c = bloch6_to_stokes(v6[:, b1_c])
                if m_lp == "3d" and I1_c > 4.0 * fl:
                    if stokes_null_power(v6[:, b1_c], u_lp) / I1_c < tau_leak:
                        # Confirm no unexplained strong odd h in {3,5} at h1's polarization
                        u1_c = s1_c / max(float(np.linalg.norm(s1_c)), 1e-30)
                        has_odd = False
                        for ho in (3, 5):
                            bo = int(key_h_band[ki_c, ho - 1])
                            if bo >= 0 and (not bool(og[bo])) and float(tbcr_db[ki_c, ho - 1]) >= 10.0 and float(p_raw_db[ki_c, ho - 1]) >= float(p_raw_db[ki_c, 0]) - 15.0:
                                Io, so = bloch6_to_stokes(v6[:, bo])
                                if Io > 4.0 * fl and stokes_null_power(v6[:, bo], u1_c) / Io < 0.12:
                                    has_odd = True
                        if not has_odd:
                            h1_explained = True

            S_rep = sorted(([x for x in S if x != k_chk] + ([] if k_up in S else [k_up])))
            S_split = sorted(S + ([k_up] if k_up not in S else []))
            fit_rep = _fit(S_rep, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10) if S_rep else None
            if h1_explained and fit_rep is not None and fit_rep["J"] <= fit_S["J"] + 0.008:
                S, fit_S = S_rep, fit_rep
                scores[ki_c] = -0.5
                chimera_events += 1
                chimera_keys.add(k_chk)
                changed = True
                break
            elif (not h1_explained) and (k_up not in S) and len(S_split) <= eff_max_poly:
                fit_sp = _fit(S_split, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                if fit_sp["J"] < fit_S["J"] - 0.015:
                    S, fit_S = S_split, fit_sp
                    scores[k_up - MIDI_LO] = max(scores[k_up - MIDI_LO], 0.5)
                    chimera_events += 1
                    changed = True
                    break
        return changed

    def _active_ct_ref(active_S: List[int]) -> float:
        vals = [ct_err[ka - MIDI_LO] for ka in active_S if is_pk[ka - MIDI_LO]] or [ct_err[ka - MIDI_LO] for ka in active_S]
        return float(np.clip(np.median(vals), -35.0, 35.0))

    # Step 2: Iterative Residual-Guided Active-Set Expansion
    while len(S) < eff_max_poly:
        vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
        vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
        res_pos = np.maximum(tot_h - vh_tot, 0.0)
        bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
        s_harm_mask = np.zeros(2 * N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka]

        if c.use_c:
            anchors_c, unmask_c, tb_perp_c, rho_perp_c = _build_unmask_map(v6, S, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, use_fix2=c.use_c_fix2)
        else:
            anchors_c = {}
            unmask_c = np.zeros(N_B, dtype=bool)
            tb_perp_c = np.full(N_B, -99.0, dtype=np.float64)
            rho_perp_c = np.zeros(N_B, dtype=np.float64)

        # Effective harmonic mask (`:N_B` unmasked by `P_perp` ONLY; background `N_B:` untouched per G3!)
        eff_mask_h = s_harm_mask[:N_B] & (~unmask_c)
        S_set = set(S)
        s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        ct_ref = _active_ct_ref(S)
        shortlist: List[Tuple[float, int]] = []
        step2_scored_subs: Set[int] = set()

        for k2 in ALL_PITCHES:
            if k2 in S_set or _is_fifth_imd_ghost(k2, S):
                continue
            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            is_r234 = bool(b1._is_harmonic_subset_r234(k2, S))
            h1_is_stokes_unmasked = bool(c.use_c and s_harm_mask[b1_idx] and unmask_c[b1_idx])
            if is_r234:
                if not h1_is_stokes_unmasked:
                    continue

            if float(p_raw_db[ki2, 0]) < (p_frame_max - 34.0):
                continue

            h1_free_stiff = (not bool(eff_mask_h[b1_idx]))
            # G1: scope bg_post floor strictly to mono h1_post_ratio when tb_h1 < 3.5!
            if c.use_a and float(tb_h1[ki2]) < 3.5 and (not h1_is_stokes_unmasked):
                is_adj_12 = any(abs(k2 - ka) in (1, 2) for ka in S)
                fl_fac = 0.10 if is_adj_12 else 0.50
                bg_h1 = max(float(tot_b[b1_idx] - vh_tot_b[b1_idx]), fl_fac * float(tot_b[b1_idx]), 2.0 * fl)
                h1_post_ratio = float(res_pos[b1_idx] / bg_h1)
            else:
                h1_post_ratio = float(res_pos[b1_idx] / float(bg_post[b1_idx]))

            h1_tonal_ok = (float(tb_h1[ki2]) >= 3.5) or (h1_post_ratio >= 3.5) or h1_is_stokes_unmasked
            if not h1_tonal_ok:
                continue

            # k2 >= 97 guard (G3: isolated +C_hik relaxes strictly for r=2 with tb1>=10 & p_h1>=p_max-18)
            if k2 >= 97:
                hik_ok = bool(c.use_c_hik and ((k2 - 12) in S_set) and float(tb_h1[ki2]) >= 10.0 and float(p_raw_db[ki2, 0]) >= (p_frame_max - 18.0))
                if (not hik_ok) and ((not h1_free_stiff) or float(p_raw_db[ki2, 0]) < (p_frame_max - 18.0)):
                    continue

            if h1_free_stiff and (not h1_pass[ki2]) and (not bool(is_pk[ki2])) and (not h1_is_stokes_unmasked):
                continue

            p_ref2 = float(np.max(p_raw_db[ki2, 1:4]))
            h1_rel2 = float(p_raw_db[ki2, 0] - p_ref2) if p_ref2 > -190.0 else 0.0
            upper_act = ((k2 + 12) in S_set) or ((k2 + 19) in S_set)
            h1_ok_post = (h1_rel2 >= flat_h1) and ((h1_post_ratio >= 4.0) or h1_is_stokes_unmasked)
            if not (h1_pass[ki2] or h1_ok_post):
                if not (upper_act and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 30.0 and (float(tbcr_db[ki2, 0]) >= 8.0 or h1_post_ratio >= 6.0)):
                    continue

            u_excl = bmask_harm[k2][:N_B] & (~eff_mask_h)
            if not np.any(u_excl):
                continue

            # Count tonal exclusive bands (using tb_perp on Stokes-unmasked bands!)
            u_idx = np.flatnonzero(u_excl)
            n_tonal = 0
            n_tonal_upper = 0
            sc_pre = 0.0
            for bi in u_idx:
                if unmask_c[bi]:
                    is_t = (tb_perp_c[bi] >= 4.5)
                    sc_pre += math.sqrt(max(rho_perp_c[bi] * float(tot_h[bi]), 0.0))
                else:
                    is_t = (float(res_pos[bi] / bg_post[bi]) >= 3.0)
                    sc_pre += math.sqrt(float(res_pos[bi]))
                if is_t:
                    n_tonal += 1
                    if bi != b1_idx:
                        n_tonal_upper += 1

            near_stiff_h5 = (not h1_free_stiff) or (b1_idx > 0 and bool(eff_mask_h[b1_idx - 1])) or (b1_idx + 1 < N_B and bool(eff_mask_h[b1_idx + 1]))
            suspected_alias = (k2 >= max(S) + 18) or (n_tonal_upper == 0) or near_stiff_h5
            if (not h1_is_stokes_unmasked) and suspected_alias and k2 > 35 and (abs(ct_err[ki2] - ct_ref) > 25.0):
                continue

            has_upper_h = any((float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0) for hi in (1, 2, 3))
            h1_snr_ok = (h1_post_ratio >= 10.0) or (h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 10.0)
            allow_single = (
                h1_free_stiff and h1_snr_ok and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (k2 >= 97 or has_upper_h or h1_is_stokes_unmasked or (k2 <= max(S) + 12 and float(p_raw_db[ki2, 0]) >= p_ref2 - 6.0))
            )
            if not (n_tonal >= 2 or allow_single):
                continue
            shortlist.append((sc_pre, k2))

        shortlist.sort(reverse=True)
        cands = [k2 for _, k2 in shortlist[:10]]
        best_cand: Optional[Tuple[float, int, Dict[str, Any], bool]] = None
        sqrt_card = math.sqrt(float(len(S)))

        for k2 in cands:
            if b1._is_harmonic_subset_r234(k2, S):
                step2_scored_subs.add(k2)
            u_mask = np.zeros(2 * N_B, dtype=bool)
            u_mask[:N_B] = bmask_harm[k2][:N_B] & (~eff_mask_h)
            u_mask[N_B:] = bmask_harm[k2][N_B:] & (~s_harm_mask[N_B:])  # G3: never unmask N_B:!
            if not np.any(u_mask):
                continue
            S_try = sorted(S + [k2])
            fit_try = _fit(S_try, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
            fit_S_frz = _fit(S, fixed_theta=fit_try["theta"], warm_fit=fit_S)
            damp = max(1.0, fit_S_frz["L_data"] / 2.0)
            b1_v = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
            b2_v = b1._eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
            gains = np.maximum(b1_v[u_mask] - b2_v[u_mask], 0.0)
            # G3: weight df_s on P_perp-unmasked bands by rho_perp (P_perp / I_b)
            if c.use_c:
                w_u = np.ones(int(np.sum(u_mask)), dtype=np.float64)
                u_pos = np.flatnonzero(u_mask)
                for j_i, bi in enumerate(u_pos):
                    if bi < N_B and unmask_c[bi]:
                        w_u[j_i] = max(rho_perp_c[bi], 0.05)
                gains_w = gains * w_u
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]) * w_u[None, :])), 0.02 * fit_S["z_glob"] / sqrt_card)
            else:
                gains_w = gains
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit_S["z_glob"] / sqrt_card)
            df_s = float(np.sum(gains_w)) / zf
            dt_s = float(np.sum(gains_w) - (float(np.max(gains_w)) if gains_w.size > 1 else 0.0)) / zf
            dj = max(0.0, fit_S_frz["J"] - fit_try["J"]) / damp

            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            h1_is_stokes_unmasked = bool(c.use_c and s_harm_mask[b1_idx] and unmask_c[b1_idx])
            h1_free_stiff = (not bool(eff_mask_h[b1_idx]))
            has_upper_h = any((float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0) for hi in (1, 2, 3))
            is_single_ok = (
                h1_free_stiff
                and ((float(res_pos[b1_idx] / float(bg_post[b1_idx])) >= 10.0) or (h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 10.0))
                and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (k2 >= 97 or has_upper_h or h1_is_stokes_unmasked or k2 <= max(S) + 12)
                and (df_s >= 1.35 * tau_foc)
            )
            conc_ok = is_single_ok or (k2 >= 97) or (dt_s >= 0.05 * max(df_s, 1e-12))

            if not h1_free_stiff:
                p_k2 = fit_try["pol6_by_k"][k2]
                pol_dists = [1.0 - float(np.dot(p_k2, fit_try["pol6_by_k"][ka]) / max(np.linalg.norm(p_k2) * np.linalg.norm(fit_try["pol6_by_k"][ka]), 1e-30)) for ka in S if ka < k2]
                pol_contrast = min(pol_dists) if pol_dists else 0.0
                hi_thr = tau_r34_s1 / sqrt_card
                passes = (dj >= hi_thr) and (df_s >= tau_foc) and (dt_s >= tau_trim) and conc_ok and ((pol_contrast >= 0.12) or (dj >= 1.65 * hi_thr))
                m_val = min(dj - hi_thr, df_s - tau_foc, dt_s - tau_trim)
            else:
                # If k2 was an r=2,3,4 subset unmasked by P_perp, require strong df_s and relaxed dj (scaled like spatial_sep)
                if k2 in step2_scored_subs:
                    eff_tc = (0.65 * tau_card) / sqrt_card
                    eff_tf = 0.85 * tau_foc
                    passes = ((dj >= eff_tc) and (df_s >= eff_tf) and ((dt_s >= 0.5 * tau_trim) or is_single_ok) and conc_ok) or (
                        h1_is_stokes_unmasked and tb_perp_c[b1_idx] >= 12.0 and rho_perp_c[b1_idx] >= 0.12 and dj >= 0.18 * eff_tc and df_s >= 0.45 * tau_foc
                    )
                    m_val = min(dj - eff_tc, df_s - eff_tf)
                else:
                    eff_tc = tau_card / sqrt_card
                    passes = (dj >= eff_tc) and (df_s >= tau_foc) and ((dt_s >= tau_trim) or is_single_ok) and conc_ok
                    m_val = min(dj - eff_tc, df_s - tau_foc)
                    if not is_single_ok:
                        m_val = min(m_val, dt_s - tau_trim)
            scores[ki2] = max(scores[ki2], m_val)
            if passes and (best_cand is None or dj > best_cand[0]):
                best_cand = (dj, k2, fit_try, h1_is_stokes_unmasked)

        if best_cand is not None:
            dj, k_add, fit_new, was_um = best_cand
            S = sorted(S + [k_add])
            fit_S = fit_new
            scores[k_add - MIDI_LO] = max(scores[k_add - MIDI_LO], dj)
            if was_um:
                unmasked_h1_keys.add(k_add)
            if c.use_b:
                _try_resolve_chimeras()
            continue

        # Step 2b: Dedicated Subset Witness for r in {2, 3, 4}
        # Note: `unmask_c, tb_perp_c` were computed at the top of this iteration for the exact current `S`.
        best_sub: Optional[Tuple[float, int, Dict[str, Any]]] = None
        seen_sub: Set[int] = set()
        for ka in S:
            for dk_sub in (12, 19, 24):
                k_sub = ka + dk_sub
                if k_sub > MIDI_HI or k_sub in S_set or k_sub in seen_sub or ((not c.use_c_fix1) and (k_sub in step2_scored_subs)):
                    continue
                seen_sub.add(k_sub)
                ki_s = k_sub - MIDI_LO
                b1_s = h1_band[k_sub]
                if float(p_raw_db[ki_s, 0]) < (p_frame_max - 34.0):
                    continue
                h1_um_s = bool(c.use_c and c.use_c_fix1 and s_harm_mask[b1_s] and unmask_c[b1_s])
                if not (h1_um_s and float(tb_perp_c[b1_s]) >= 3.5):
                    if c.use_a and float(tb_h1[ki_s]) < 3.5:
                        fl_fac_s = 0.10 if (c.use_c_fix1 and any(abs(k_sub - ko) in (1, 2) for ko in S)) else 0.50
                        bg_hs = max(float(tot_b[b1_s] - vh_tot_b[b1_s]), fl_fac_s * float(tot_b[b1_s]), 2.0 * fl)
                        if float(res_pos[b1_s] / bg_hs) < 3.5:
                            continue
                    elif float(tb_h1[ki_s]) < 3.5 and float(res_pos[b1_s] / float(bg_post[b1_s])) < 3.5:
                        continue
                if k_sub >= 97 and not (c.use_c_hik and dk_sub == 12 and float(tb_h1[ki_s]) >= 10.0 and float(p_raw_db[ki_s, 0]) >= p_frame_max - 18.0):
                    continue
                m_pair = _subset_pair_mask(ka, k_sub, S)
                if not np.any(m_pair):
                    continue
                S_try = sorted(S + [k_sub])
                fit_o = _fit(S_try, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                fit_S_frz = _fit(S, fixed_theta=fit_o["theta"], warm_fit=fit_S)
                damp_o = max(1.0, fit_S_frz["L_data"] / 2.0)
                dj_o = max(0.0, fit_S_frz["J"] - fit_o["J"]) / damp_o
                b1_o = b1._eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
                b2_o = b1._eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, ones_2b)
                zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_S["z_glob"] / sqrt_card)
                dw2 = max(0.0, float(np.sum(b1_o[m_pair] - b2_o[m_pair])) / zf_w2) / damp_o
                if dk_sub == 12:
                    if c.use_c1:
                        s_other = np.zeros(N_B, dtype=bool)
                        for ko in S:
                            if ko != ka: s_other |= bmask_guard[ko][:N_B]
                        w_sp = s3a.compute_subset_spatial_witness(v6, fit_S["V_hat"], fl, ka, k_sub, dk_sub, s_other, key_h_band, h1_band, MIDI_LO, N_B, n_frames=n_frames, t_span=t_span)
                        _, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (float(w_sp["d_asin"]) >= tau_asin_eff) or (float(w_sp["d_dop"]) >= tau_dop_r) or (mod_eo >= tau_mod_eo)
                    else:
                        d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                        sp_sep = (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)
                    sp_sep = sp_sep or h1_um_s  # Entry 056 G1: fresh P_perp witness strictly on dk_sub == 12
                    fac = 0.14 if (k_sub in async_sub_set) else (0.45 if ((k_sub in async_set) or sp_sep) else 1.0)
                    if c.use_c1 and sp_sep:
                        fac = min(fac, 0.35)
                    t_s1 = (fac * tau_r2_s1) / sqrt_card
                    t_w2 = fac * tau_r2_w2
                else:
                    fac_34 = 0.55 if (k_sub in async_set) else 1.0
                    t_s1 = (fac_34 * tau_r34_s1) / sqrt_card
                    t_w2 = fac_34 * tau_r34_w2
                if (dj_o >= t_s1) and (dw2 >= t_w2):
                    if best_sub is None or dj_o > best_sub[0]:
                        best_sub = (dj_o, k_sub, fit_o)
                else:
                    scores[ki_s] = max(scores[ki_s], min(dj_o - t_s1, dw2 - t_w2))
        if best_sub is not None:
            dj_o, k_sub, fit_o = best_sub
            S = sorted(S + [k_sub])
            fit_S = fit_o
            scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], dj_o)
            if c.use_b:
                _try_resolve_chimeras()
            continue
        break

    # Final chimera sweep before Step 3/5
    if c.use_b:
        for _ in range(3):
            if not _try_resolve_chimeras():
                break

    # Step 3: Protected 1-for-2 missing-fundamental / fifth-IMD cure (verbatim B1)
    for k_p in list(S):
        k_oct, k_5th = k_p + 12, k_p + 19
        if k_5th > MIDI_HI or ((k_oct in S) and (k_5th in S)): continue
        ki_p = k_p - MIDI_LO
        p_oct, p_5th = float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0])
        if p_oct < -180.0 or p_5th < -180.0 or float(tbcr_db[k_oct - MIDI_LO, 0]) < 10.0 or float(tbcr_db[k_5th - MIDI_LO, 0]) < 10.0: continue
        p_up = max(p_oct, p_5th)
        if not ((float(p_raw_db[ki_p, 0]) < p_up - 32.0 or float(tbcr_db[ki_p, 0]) < 6.0) or _matches_imd_peak(ki_p, k_oct, k_5th, p_up)): continue
        S_rep = sorted([k for k in S if k != k_p] + [k for k in (k_oct, k_5th) if k not in S])
        if len(S_rep) > eff_max_poly: continue
        fit_rep = _fit(S_rep, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
        if fit_rep["J"] < fit_S["J"] - 0.005:
            S, fit_S = S_rep, fit_rep
            scores[ki_p] = -0.5

    # Step 4: Leave-one-out IMD cleanup
    for k_p in list(S):
        if _is_fifth_imd_ghost(k_p, S) and len(S) > 1:
            S_drop = [k for k in S if k != k_p]
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
            if fit_drop["J"] <= fit_S["J"] + tau_card / math.sqrt(float(len(S_drop))):
                S, fit_S = S_drop, fit_drop
                scores[k_p - MIDI_LO] = -0.5

    # Step 5: Post-Admission Backward Prune (mirrors +C P_perp unmasking per G3!)
    pruned_any = True
    while pruned_any and len(S) > 1:
        pruned_any = False
        for k_hi in reversed(list(S)):
            parents_hi = [k_lo for k_lo in S if (k_hi - k_lo) in (12, 19, 24)]
            if not parents_hi:
                continue
            S_drop = [k for k in S if k != k_hi]
            # Mirror +C: check if k_hi's h1 is P_perp-unmasked against S_drop!
            if c.use_c:
                _, um_d, _, _ = _build_unmask_map(v6, S_drop, fit_S, cal, N_B, e_frame_max, e_bg_med, fl, t_span, use_fix2=c.use_c_fix2)
                if bool(um_d[h1_band[k_hi]]):
                    unmasked_h1_keys.add(k_hi)
                    continue
            k_lo = parents_hi[0]
            dk_sub = k_hi - k_lo
            m_pair = _subset_pair_mask(k_lo, k_hi, S_drop)
            if not np.any(m_pair): continue
            fit_drop = _fit(S_drop, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=12)
            fit_S_cmp = _fit(S, fixed_theta=fit_drop["theta"], warm_fit=fit_S)
            damp_d = max(1.0, fit_drop["L_data"] / 2.0)
            dj_drop = max(0.0, fit_drop["J"] - fit_S_cmp["J"]) / damp_d
            b1_d = b1._eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, ones_2b)
            b2_d = b1._eval_beta05_weighted_bands(v6, fit_S_cmp["V_hat"], fl, ones_2b)
            sc_drop = math.sqrt(float(len(S_drop)))
            zf_d = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_drop["z_glob"] / sc_drop)
            dw_drop = max(0.0, float(np.sum(b1_d[m_pair] - b2_d[m_pair])) / zf_d) / damp_d
            if dk_sub == 12:
                d_pol_eo, mod_eo = b1._compute_eo_witnesses(v6, k_lo, key_h_band, mod_band_db)
                sp_sep_p = (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo)
                fac = 0.14 if (k_hi in async_sub_set) else (0.45 if ((k_hi in async_set) or sp_sep_p) else 1.0)
                if c.use_c1 and sp_sep_p:
                    fac = min(fac, 0.35)
                t_s1, t_w2 = (fac * tau_r2_s1) / sc_drop, fac * tau_r2_w2
            else:
                fac_34 = 0.55 if (k_hi in async_set) else 1.0
                t_s1, t_w2 = (fac_34 * tau_r34_s1) / sc_drop, fac_34 * tau_r34_w2
            if (dj_drop < t_s1) or (dw_drop < t_w2):
                S, fit_S = S_drop, fit_drop
                scores[k_hi - MIDI_LO] = -0.5
                pruned_any = True
                break

    S_set = set(S)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        scores[ki] = max(scores[ki], 0.5) if k in S_set else min(scores[ki], -1e-3)
    if return_meta:
        return sorted(S), scores, fit_S, {"chimera_events": chimera_events, "chimera_keys": chimera_keys, "unmasked_h1": unmasked_h1_keys}
    return sorted(S), scores, fit_S

def track_notes_g04s1(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    cfg: Optional[Any] = None,
    return_frame_grid_100ms: bool = True,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    s3a_cache: Optional[Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]]] = None,
    return_diagnostics: bool = False,
    g4_cfg: Optional[G04S1Config] = None,
) -> Any:
    """`G02-S3b` dual-clock residual-innovation tracker (verbatim `S1b` base + modular `S3b-0..3b` flags)."""
    par = parents or load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s3a = par["s3a"]
    s3b_mod = par["s3b"]
    _count_am_rebounds = s3b_mod._count_am_rebounds
    anchor_onset_10ms = s3b_mod.anchor_onset_10ms
    check_rolled_lockout_bypass = s3b_mod.check_rolled_lockout_bypass
    compute_window_span = s3b_mod.compute_window_span
    extract_10ms_stereo_front_end = s3b_mod.extract_10ms_stereo_front_end
    c = cfg if cfg is not None else s3b_mod.DEFAULT_S3B_CFG
    g4 = g4_cfg if g4_cfg is not None else G04S1Config()
    max_poly = int(c.max_poly)

    _bloch6_from_z = b1._bloch6_from_z
    _cos_dist = b1._cos_dist
    _is_harmonic_subset_r234 = b1._is_harmonic_subset_r234
    midi_to_hz = b1.midi_to_hz
    assign_tracks_s3b = b1.assign_tracks_s3b
    _norm_pol6 = s1b._norm_pol6
    _key_dispersion = s1b._key_dispersion
    _kl_mm_solve = s1b._kl_mm_solve
    _build_note_template = s1b._build_note_template
    _is_fifth_imd_ghost_against = s1b._is_fifth_imd_ghost_against

    ALL_PITCHES = list(b1.ALL_PITCHES)
    S3_CENTERS = np.asarray(b1.S3_CENTERS, dtype=np.float64)
    N_B = int(b1.N_B)
    FS_REF = float(b1.FS_REF)
    SHORT_BAND_MASK = S3_CENTERS >= 950.0
    res_idx_short_set = {int(x) for x in bank.res_idx["short"]}
    res_idx_mid_set = {int(x) for x in bank.res_idx["mid"]}

    s3a_cfg = s3a.S3aConfig(
        use_c1=bool(c.use_s3a_c1),
        use_c2a=False, use_c2b=False, use_c2=False,
        use_c3=False, use_c4_eq=False, max_poly=max_poly,
    )
    s3a_cfg_key = (bool(c.use_s3a_c1), int(bank.sr), max_poly)
    _infer_s3a_raw = s3a.infer_frame_s3a

    diag: Dict[str, Any] = {
        "n_s3a_calls": 0,
        "n_s3a_cache_hits": 0,
        "n_ckpt_calls": 0,
        "n_ckpt_closes": 0,
        "n_s50_snaps": 0,
        "n_s50_restrike_snaps": 0,
        "n_lockout_bypasses": 0,
        "n_fp5_closes": 0,
        "n_r1a_hits": 0,
        "n_r1b_i_vetoes": 0,
        "n_r1b_ii_vetoes": 0,
        "n_r2a_sat_hits": 0,
        "n_r2b_pk_sf_cands": 0,
        "n_r2b_anov_adds": 0,
        "n_r3a_guards": 0,
        "n_r3b_merges": 0,
    }

    def _call_s3a(
        v6: np.ndarray,
        p_raw: np.ndarray,
        tb: np.ndarray,
        f_pk: np.ndarray,
        mp: int,
        h1_is_peak: Optional[np.ndarray],
        mod_band_db: Optional[np.ndarray],
        n_frames_ex: int,
        t_span_ex: float,
        async_novelty: Optional[Set[int]] = None,
        async_sub_witness: Optional[Set[int]] = None,
    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
        diag["n_s3a_calls"] += 1
        if s3a_cache is not None:
            hh = hashlib.blake2b(digest_size=16)
            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode("ascii"))
            hh.update(np.ascontiguousarray(v6, dtype=np.float64).tobytes())
            hh.update(np.ascontiguousarray(p_raw, dtype=np.float64).tobytes())
            hh.update(np.ascontiguousarray(tb, dtype=np.float64).tobytes())
            hh.update(np.ascontiguousarray(f_pk, dtype=np.float64).tobytes())
            hh.update(b"1" if h1_is_peak is not None else b"0")
            if h1_is_peak is not None:
                hh.update(np.ascontiguousarray(h1_is_peak).tobytes())
            hh.update(b"1" if mod_band_db is not None else b"0")
            if mod_band_db is not None:
                hh.update(np.ascontiguousarray(mod_band_db, dtype=np.float64).tobytes())
            hh.update(repr(tuple(sorted(async_novelty)) if async_novelty is not None else None).encode("ascii"))
            hh.update(repr(tuple(sorted(async_sub_witness)) if async_sub_witness is not None else None).encode("ascii"))
            key = hh.digest()
            hit = s3a_cache.get(key)
            if hit is not None:
                diag["n_s3a_cache_hits"] += 1
                return list(hit[0]), hit[1], hit[2]
        res = _infer_s3a_raw(
            v6, p_raw, tb, f_pk, cal, max_poly=mp,
            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            async_novelty=async_novelty, async_sub_witness=async_sub_witness,
            cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,
        )
        if s3a_cache is not None:
            s3a_cache[key] = (list(res[0]), res[1], res[2])
        return res

    fe = fe_in if fe_in is not None else s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    fe10 = None
    if c.use_s3b1_anchor:
        fe10 = fe10_in if fe10_in is not None else extract_10ms_stereo_front_end(bank, wav, _bloch6_from_z, N_B, hop_s=0.010)

    T = int(fe["n_frames"])
    times = fe["times"]
    V6_tot = fe["V6_tot"]
    V6_bg = fe["V6_bg"]
    V6_ema = fe["V6_ema"]
    P_tot = fe["P_tot"]
    P_fast = fe["P_fast"]
    P_bg = fe["P_bg"]
    cd_norm = fe["cd_norm"]
    cd_glob = fe["cd_glob"]
    dop = fe["dop"]
    env_hist = fe["env_hist"]
    env_hist_500_tot = fe["env_hist_500_tot"]
    sf_tot = fe["sf_tot"]
    frame_db = fe["frame_db"]
    floor_hom = float(fe["floor_hom"])
    fl2 = 2.0 * floor_hom

    key_h6 = cal["key_h6_bands"]
    key_h_band = cal["key_h_band"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    dur_s = len(wav) / float(bank.sr)

    key_h10: Dict[int, List[int]] = {}
    key_h12: Dict[int, List[int]] = {}
    key_h_hi: Dict[int, List[int]] = {}
    key_h_short: Dict[int, List[int]] = {}
    key_h6_set: Dict[int, Set[int]] = {k: set(key_h6[k]) for k in ALL_PITCHES}
    key_h_hi_set: Dict[int, Set[int]] = {}
    for ki, k in enumerate(ALL_PITCHES):
        h10 = sorted({int(b) for b in key_h_band[ki, :10] if int(b) >= 0}) or list(key_h6[k])
        key_h10[k] = h10
        key_h12[k] = sorted({int(b) for b in key_h_band[ki, 1:12] if int(b) >= 0}) or list(h10)
        hhi = sorted({int(b) for b in (key_h_band[ki, 3:10] if k <= 60 else key_h_band[ki, 1:8]) if int(b) >= 0}) or list(key_h6[k])
        key_h_hi[k] = hhi
        key_h_hi_set[k] = set(hhi)
        key_h_short[k] = [b for b in h10 if bool(SHORT_BAND_MASK[b])]

    # Per-key CDOD matrix (identical to `S1b L543–589`)
    cd_key_mat = np.zeros((T, N_KEYS), dtype=np.float64)
    sf_key = np.zeros(T, dtype=np.float64)
    p_key_fast = np.zeros((T, N_KEYS), dtype=np.float64)
    for ki, k in enumerate(ALL_PITCHES):
        p_key_fast[:, ki] = np.sum(P_fast[:, key_h6[k]], axis=1)
    p_frame_pk_max = np.max(p_key_fast, axis=1)
    for ki, k in enumerate(ALL_PITCHES):
        bnds = key_h6[k]
        pk_t = p_key_fast[:, ki]
        active_k = (pk_t > (40.0 * floor_hom)) & (pk_t >= 0.004 * np.maximum(p_frame_pk_max, floor_hom))
        if np.any(active_k):
            non_drop = np.ones(T, dtype=bool)
            if T >= 2:
                non_drop[1:] = pk_t[1:] >= 0.92 * pk_t[:-1]
            mask_k = active_k & non_drop
            if np.any(mask_k):
                cd_key_mat[mask_k, ki] = np.mean(cd_norm[mask_k][:, bnds], axis=1)
        # Note: `R2b-i` (`sf_key` per-key tonal flux) permanently retired in Entry 063 (`#480`).
    cd_key_max = np.max(cd_key_mat, axis=1)

    active_idx = np.flatnonzero(frame_db >= -34.0)
    if active_idx.size == 0:
        grid = np.full((max(1, int(math.floor(dur_s / 0.10))), N_KEYS), -1.0, dtype=np.float64) if return_frame_grid_100ms else None
        return ([], grid, diag) if return_diagnostics else ([], grid)

    novelty = 0.75 * sf_tot + 1.25 * cd_glob + 0.65 * cd_key_max
    first_act = int(active_idx[0])
    cand_frames: List[int] = [first_act]
    for t in range(max(first_act + 1, 2), T - 1):
        if frame_db[t] < -36.0:
            continue
        is_loc_pk = (novelty[t] >= novelty[t - 1]) and (novelty[t] >= novelty[t + 1])
        is_sf_pk = (sf_tot[t] >= sf_tot[t - 1]) and (sf_tot[t] >= sf_tot[t + 1])
        t_lo = max(0, t - 10)
        t_hi = max(t_lo + 1, t - 1)
        cd_base = float(np.median(cd_glob[t_lo:t_hi]))
        ck_base = float(np.median(cd_key_max[t_lo:t_hi]))
        sf_base = float(np.median(sf_tot[t_lo:t_hi]))
        strong_sf = (is_loc_pk or is_sf_pk) and (sf_tot[t] >= max(0.28, sf_base + 0.20))
        strong_cd = is_loc_pk and (cd_glob[t] >= max(0.32, cd_base + 0.16))
        strong_ck = is_loc_pk and (cd_key_max[t] >= max(0.58, ck_base + 0.30))
        strong_pk_sf = False  # R2b-i permanently retired in Entry 063 (`#480`)
        min_gap = 1 if (is_sf_pk and sf_tot[t] >= 0.38 and t >= first_act + 2) else 2
        if (strong_sf or strong_cd or strong_ck or strong_pk_sf) and (t - cand_frames[-1] >= min_gap):
            if strong_pk_sf and not (strong_sf or strong_cd or strong_ck):
                diag["n_r2b_pk_sf_cands"] += 1
            cand_frames.append(t)
    cand_set = set(cand_frames)
    next_cand_at: Dict[int, int] = {
        tf: (cand_frames[ci + 1] if (ci + 1 < len(cand_frames)) else T) for ci, tf in enumerate(cand_frames)
    }

    pf_tot_t = np.sum(P_fast, axis=1)
    pf_max = max(float(np.max(pf_tot_t)), floor_hom)
    p_fast_db = 10.0 * np.log10(np.maximum(pf_tot_t, floor_hom) / pf_max)

    ex_cache: Dict[int, Tuple[Dict[str, Any], int, float]] = {}

    def _extract_causal_s3a(t: int, t_s: float, t_next: int) -> Tuple[Dict[str, Any], int, float]:
        if t in ex_cache:
            return ex_cache[t]
        t_next_s = float(times[min(T - 1, t_next)]) if t_next < T else dur_s
        ref_db = float(p_fast_db[min(T - 1, t + 1)])
        t_snd_end = t + 1
        while t_snd_end < min(T, t_next, t + 12) and float(p_fast_db[t_snd_end]) >= ref_db - 12.0:
            t_snd_end += 1
        t_snd_s = float(times[min(T - 1, t_snd_end)]) if t_snd_end < T else dur_s
        seg_dur = max(0.04, t_next_s - t_s)
        snd_dur = max(0.04, t_snd_s - t_s)
        t_hi_s = min(t_s + 0.12, t_next_s - 0.01, max(t_s + 0.03, t_snd_s - 0.015)) if seg_dur > 0.06 else (t_s + 0.03)
        c_pts = np.unique(
            np.clip(np.linspace(t_s + 0.015, max(t_s + 0.015, t_hi_s), 3), 0.0, max(0.0, dur_s - 0.01)) * bank.sr
        ).astype(np.int64)
        n_f_ex, t_sp_ex = compute_window_span(c_pts, int(bank.sr))
        wb = (int(t_s * bank.sr), int(min(len(wav), t_next_s * bank.sr))) if seg_dur < 0.65 else None
        wav_use = wav
        loud_future = (t_next < T) and (seg_dur < 0.28) and (float(p_fast_db[min(T - 1, t_next + 1)]) >= ref_db + 6.0)
        if loud_future:
            cut_samp = int(min(len(wav), round(t_next_s * bank.sr)))
            if cut_samp < len(wav):
                wav_use = wav.copy()
                ramp = min(int(0.004 * bank.sr), cut_samp)
                if ramp > 1:
                    fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, ramp)))
                    wav_use[cut_samp - ramp : cut_samp] *= fade[:, None]
                wav_use[cut_samp:] = 0.0
        ex = bank.extract(wav_use, centers_samp=c_pts, win_bounds=wb)
        if snd_dur < 0.14 and (t_snd_end < T) and float(p_fast_db[min(T - 1, t_snd_end + 1)]) < ref_db - 15.0:
            V_adj = ex["V_mr"].copy()
            for rname in ("sub", "low", "mid"):
                L_nom_s = float(bank.specs[rname][0]) / float(bank.sr)
                if snd_dur < 0.65 * L_nom_s:
                    frac = min(1.0, snd_dur / L_nom_s)
                    fill = frac + math.sin(math.pi * frac) / math.pi
                    gain_p = min(16.0, 1.0 / max(fill * fill, 0.0625))
                    idx_r = bank.res_idx[rname]
                    V_adj[:, :, idx_r] *= gain_p
                    V_adj[:, :, N_B + idx_r] *= gain_p
            ex = dict(ex)
            ex["V_mr"] = V_adj
            tot_h = V_adj[:, 0, :N_B] + V_adj[:, 1, :N_B]
            tot_b = V_adj[:, 0, N_B:] + V_adj[:, 1, N_B:]
            p_raw_a = np.full_like(ex["P_raw_db"], -200.0)
            tb_a = np.full_like(ex["TBCR_db"], -20.0)
            for ki_a in range(N_KEYS):
                for hi_a in range(12):
                    bj = int(bank.key_h_band[ki_a, hi_a])
                    if bj >= 0:
                        p_raw_a[:, ki_a, hi_a] = 10.0 * np.log10(np.maximum(tot_h[:, bj], 1e-30) / (2.0 * FS_REF * FS_REF))
                        tb_a[:, ki_a, hi_a] = 10.0 * np.log10(np.maximum(tot_h[:, bj], 1e-30) / np.maximum(tot_b[:, bj], 1e-30))
            ex["P_raw_db"] = p_raw_a
            ex["TBCR_db"] = tb_a
        if len(ex_cache) > 8:
            ex_cache.clear()
        pack = (ex, n_f_ex, t_sp_ex)
        ex_cache[t] = pack
        return pack

    def _key_stats(t_f: int, k: int) -> Tuple[float, float, float, float, float, float]:
        bnds = key_h6[k]
        bhi = key_h_hi[k]
        vl = float(np.sum(V6_tot[t_f, 0, bnds]))
        vr = float(np.sum(V6_tot[t_f, 1, bnds]))
        tot = vl + vr
        hi_s = float(np.sum(V6_tot[t_f, 0, bhi] + V6_tot[t_f, 1, bhi]))
        pt_v = P_tot[t_f, bnds]
        pb_v = P_bg[t_f, bnds]
        pt_sum = float(np.sum(pt_v))
        dop_w = float(np.sum(pt_v * dop[t_f, bnds]) / max(pt_sum, 1e-30)) if pt_sum > 0.0 else 0.0
        tb_db = 10.0 * math.log10(max(pt_sum, 1e-30) / max(float(np.sum(pb_v)), 1e-30))
        return tot, hi_s, vl, vr, dop_w, tb_db

    active: Dict[int, Dict[str, Any]] = {}
    finished_events: List[Dict[str, Any]] = []
    last_tap: Dict[int, Dict[str, Any]] = {}
    last_key_trig_f: Dict[int, int] = {}
    last_key_close_f: Dict[int, int] = {}
    last_key_close_s: Dict[int, float] = {}
    diff_rho_streak: Dict[int, int] = {}
    streak_start_rho: Dict[int, float] = {}
    prev_dop_key: Dict[int, float] = {}
    p_res_hist: Dict[int, List[float]] = {}
    p_res_h1_hist: Dict[int, List[float]] = {}
    prev_rho_key: Dict[int, float] = {}
    dV_ring: Dict[int, np.ndarray] = {}
    just_closed_prev: Set[int] = set()
    is_am_prev: Dict[int, bool] = {}

    V_rev = np.zeros(N_B, dtype=np.float64)
    alpha_rev = 0.89
    beta_rev = 0.08
    last_solve_f = -999
    last_stag_f = -999
    last_res_trig_f = -999
    gamma_ch = np.array([0.02, 0.02, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)

    def _record_tap(k: int, t_s: float, tot: float, hi_s: float, vl: float, vr: float, pol6: np.ndarray, w_h6: np.ndarray, h1_p0: float = 0.0) -> None:
        last_tap[k] = {
            "t_s": t_s,
            "t_off_s": None,
            "tot": max(tot, fl2),
            "hi_ratio": hi_s / max(tot, fl2),
            "pol6": pol6.copy(),
            "orig_ch": 0 if vl >= vr else 1,
            "orig_lr": (vl, vr),
            "w_h6": w_h6.copy(),
            "h1_peak": max(float(h1_p0), floor_hom),
        }

    def _close_note(k: int, t_off_s: float, t_f: int) -> float:
        st = active.pop(k)
        last_key_close_f[k] = t_f
        t_on_s = float(st["onset_s"])
        min_dur = 0.040 if c.use_s3b1_anchor else 0.020
        if t_off_s <= t_on_s + min_dur - 1e-12:
            t_off_s = min(dur_s, t_on_s + 0.040)
        off_clamped = min(dur_s, t_off_s)
        last_key_close_s[k] = off_clamped
        if k in last_tap:
            last_tap[k]["t_off_s"] = off_clamped
        finished_events.append({
            "pitch_midi": k,
            "onset_s": t_on_s,
            "offset_s": off_clamped,
            "_pol6": st["pol6"],
            "_aspec": st["aspec"],
        })
        return off_clamped

    def _run_active_klmm(t_f: int, use_pred_pol: bool = False, n_iter: int = 12) -> Tuple[List[int], np.ndarray, Dict[int, float]]:
        keys = sorted(active.keys())
        if not keys:
            return [], np.zeros(0, dtype=np.float64), {}
        U = sorted({b for k in keys for b in key_h6[k]})
        U_arr = np.asarray(U, dtype=np.int32)
        V_u = V6_tot[t_f][:, U_arr]
        V_rev_u = V_rev[U_arr]
        M_list = []
        H_init = np.empty(len(keys), dtype=np.float64)
        for i, k in enumerate(keys):
            st = active[k]
            pk = st["pol6_pred"] if use_pred_pol else st["pol6"]
            M_list.append(pk[:, None] * st["w_h"][None, U_arr])
            H_init[i] = max(float(st["H"]), 0.015 * float(st["H_max"]), fl2)
        M_stack = np.stack(M_list, axis=0)
        H_out = _kl_mm_solve(V_u, M_stack, V_rev_u, H_init, floor_hom, n_iter=n_iter, tol=1e-3)
        V_hat = np.tensordot(H_out, M_stack, axes=(0, 0)) + V_rev_u[None, :] + fl2
        shares: Dict[int, float] = {}
        for i, k in enumerate(keys):
            bk = key_h6[k]
            u_pos = [U.index(b) for b in bk]
            num_s = float(H_out[i] * np.sum(M_stack[i, :, u_pos]))
            den_s = max(float(np.sum(V_hat[:, u_pos])), fl2)
            shares[k] = num_s / den_s
        return keys, H_out, shares

    def _check_octave_stagger(t: int, t_post_end: int, t_pre_lo: int, skip_keys: Set[int], cur_am: Dict[int, bool]) -> Set[int]:
        found: Set[int] = set()
        if (t + 1 in cand_set) or (t - 1 in cand_set) or (cd_glob[t] > 0.18):
            return found
        t_c1 = min(T, t + 2)
        for ka, st_a in active.items():
            ref_f = int(st_a["admit_f"]) if c.use_s3b1_anchor else int(st_a["onset_f"])
            if (t < 3) or (t - ref_f) < 3 or (ka in skip_keys):
                continue
            if c.use_fp1_trem_oct and cur_am.get(ka, False):
                continue
            ks = ka + 12
            if ks > MIDI_HI or (ks in active):
                continue
            b_ks = key_h10[ks]
            b_ks_set = set(b_ks)
            b_par_excl = [b for b in key_h10[ka] if b not in b_ks_set]
            if not b_ks or not b_par_excl:
                continue
            p_par_post = float(np.sum(P_fast[min(T - 1, t + 1), key_h6[ka]]))
            cd_sub = float(np.max(np.mean(cd_norm[t:t_c1][:, b_ks], axis=1)))
            t_p0 = max(first_act + 2, t - 2)
            cd_par = float(np.median(cd_norm[t_p0:t_c1][:, b_par_excl])) if t_p0 < t_c1 else float(np.median(cd_norm[t:t_c1][:, b_par_excl]))
            p_ks_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_end, b_ks], axis=1))) if (t + 1 < t_post_end) else float(np.sum(P_fast[t, b_ks]))
            b1_ks = h1_band[ks]
            cd_h1_ks = float(np.max(cd_norm[t:t_c1, b1_ks]))
            tb1_ks = 10.0 * math.log10((float(P_fast[min(T - 1, t + 1), b1_ks]) + floor_hom) / (float(P_bg[min(T - 1, t + 1), b1_ks]) + floor_hom))
            p1_ks_post = float(np.mean(P_fast[t + 1 : t_post_end, b1_ks])) if (t + 1 < t_post_end) else float(P_fast[t, b1_ks])
            p1_ks_pre = float(np.mean(P_fast[t_pre_lo:t, b1_ks])) if (t > t_pre_lo) else 0.0
            p_ex_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_end, b_par_excl], axis=1))) if (t + 1 < t_post_end) else float(np.sum(P_fast[t, b_par_excl]))
            p_ex_pre = float(np.mean(np.sum(P_fast[t_pre_lo:t, b_par_excl], axis=1))) if (t > t_pre_lo) else 0.0
            r_fund = ((p1_ks_post + floor_hom) / max(p1_ks_pre, floor_hom)) / max((p_ex_post + floor_hom) / max(p_ex_pre, floor_hom), 1e-6)
            if (
                (cd_sub >= 0.20) and (cd_par <= 0.04) and (cd_h1_ks >= 0.015)
                and (cd_sub >= 7.0 * max(cd_par, 0.015)) and (r_fund >= 1.12)
                and (tb1_ks >= 6.0) and (p_ks_post >= 0.003 * max(p_par_post, floor_hom))
            ):
                found.add(ks)
        return found

    def _init_band_peaks(t_init: int, bnds: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        pf_bp = np.zeros(N_B, dtype=np.float64)
        pt_bp = np.zeros(N_B, dtype=np.float64)
        pf_bp[bnds] = P_fast[t_init, bnds]
        pt_bp[bnds] = P_tot[t_init, bnds]
        return pf_bp, pt_bp

    def _admit_note(
        k_new: int,
        t: int,
        t_ref_f: int,
        t_next: int,
        fit_src: Dict[str, Any],
        v6_ref_src: np.ndarray,
        S_len: int,
        is_sub_witness: bool,
        use_res_snap: bool = False,
        best_ch: int = 0,
    ) -> None:
        bnds = key_h6[k_new]
        b1_n = h1_band[k_new]
        # Compute `(w_h, pol_unit)` BEFORE `s50` anchoring (`#359/#360`)
        w_h, w_bg, pol_unit, h_est = _build_note_template(k_new, fit_src, v6_ref_src, cal, bnds)
        asp_k = fit_src.get("a_by_k", {}).get(k_new, np.ones(7) / 7.0).copy()

        if c.use_s3b1_anchor:
            assert fe10 is not None
            t_det = 0.0 if (t == 0) else float(times[t])
            if t == 0:
                on_s = 0.0
            else:
                t_next_s = float(times[min(T - 1, t_next)]) if t_next < T else dur_s
                w_lo = max(0.0, t_det - (0.100 if use_res_snap else 0.080))
                w_hi = min(dur_s, t_det + 0.040)
                w0_lo = max(0.0, t_det - 0.120)
                on_s = anchor_onset_10ms(
                    k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,
                    pol_unit=pol_unit, w_h=w_h, fe10=fe10,
                    key_h10=key_h10, key_h6=key_h6,
                    res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,
                    bmask_guard=bmask_guard, active=active, finished_events=finished_events,
                    fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,
                )
                if abs(on_s - t_det) > 1e-4:
                    diag["n_s50_snaps"] += 1
            # Same-pitch monotonicity (`O(1)` via `last_key_close_s`)
            prev_off = last_key_close_s.get(k_new, None)
            if prev_off is not None:
                on_s = max(on_s, prev_off + 0.010)
            on_s = float(min(max(on_s, 0.0), dur_s))
            on_f = max(0, min(T - 1, int(round((on_s - 0.010) / 0.020)))) if on_s > 0.0 else 0
            # Keep `t_init_f = t_ref_f` immutable (`T2`, `#352`)
            t_init_f = t_ref_f
        else:
            on_f = t
            if use_res_snap and (k_new not in active):
                bsnap = key_h_short[k_new] if key_h_short[k_new] else bnds
                t_w0 = max(first_act, t - 5)
                t_w1 = min(T, t + 3)
                frames_w = list(range(t_w0, t_w1))
                vals_w = []
                for tf in frames_w:
                    if tf in dV_ring:
                        vals_w.append(float(np.sum(dV_ring[tf][best_ch, bsnap])))
                    elif not key_h_short[k_new]:
                        vals_w.append(float(2.0 * np.sum(P_fast[tf, bnds])))
                    else:
                        vals_w.append(float(np.sum(V6_tot[tf, best_ch, bsnap])))
                curve = np.asarray(vals_w, dtype=np.float64)
                c_min = float(np.min(curve))
                c_pk = float(np.max(curve))
                if (c_pk - c_min) > 10.0 * fl2:
                    thr = c_min + 0.35 * (c_pk - c_min)
                    for ii, val in enumerate(curve):
                        if float(val) >= thr:
                            on_f = frames_w[ii]
                            break
            else:
                if (not is_sub_witness) and S_len >= 2 and (t + 6 < T):
                    t_chk = min(T - 1, t + 1)
                    t_win_hi = min(T, t + 11)
                    p1_now_f = float(P_fast[t_chk, b1_n])
                    p1_fut_f = float(np.max(P_fast[t_chk:t_win_hi, b1_n]))
                    if p1_fut_f > 20.0 * floor_hom and p1_now_f < 0.25 * p1_fut_f:
                        for tf in range(t_chk + 1, t_win_hi):
                            if float(P_fast[tf, b1_n]) >= 0.35 * p1_fut_f:
                                on_f = tf
                                break
                if (on_f == t) and (t > first_act) and (not is_sub_witness):
                    p1_ref = float(P_fast[t_ref_f, b1_n])
                    for tb in range(max(first_act, t - 3), t + 1):
                        if float(P_fast[tb, b1_n]) >= 0.30 * p1_ref:
                            on_f = tb
                            break
            on_f = min(on_f, T - 1)
            on_s = 0.0 if (on_f == 0) else float(times[on_f])
            t_init_f = min(T - 1, max(t_ref_f, on_f + 1))

        tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_init_f, k_new)
        disp_n = _key_dispersion(V6_ema[t_init_f], bnds, floor_hom)
        b_sh = key_h_short[k_new]
        w_sh_frac = float(np.sum(w_h[b_sh])) / max(float(np.sum(w_h)), 1e-30) if b_sh else 0.0

        g_new = bmask_guard[k_new][:N_B]
        for k_hi in list(active.keys()):
            if k_hi > k_new and active[k_hi].get("from_res", False):
                if (t - int(active[k_hi]["admit_f"])) <= 2 and bool(g_new[h1_band[k_hi]]):
                    if float(_cos_dist(active[k_hi]["pol6"][:2], pol_unit[:2])) < 0.35:
                        active.pop(k_hi, None)

        pf0_k = float(np.sum(P_fast[t_init_f, bnds]))
        pf_bp, pt_bp = _init_band_peaks(t_init_f, bnds)
        occ_init = {b for ko in active if ko != k_new for b in key_h6[ko]}
        init_free = [b for b in bnds if b not in occ_init]
        active[k_new] = {
            "onset_f": on_f,
            "admit_f": t,
            "from_res": bool(use_res_snap),
            "w_adapted": False,
            "onset_s": on_s,
            "w_h": w_h,
            "w_bg": w_bg,
            "pol6": pol_unit,
            "pol6_init": pol_unit.copy(),
            "pol6_pred": pol_unit.copy(),
            "p_tot_admit": max(tot_n, fl2),
            "P_h1_prev": max(float(P_tot[t_init_f, b1_n]), floor_hom),
            "aspec": asp_k,
            "H": max(h_est, fl2),
            "H_max": max(h_est, fl2),
            "H_pred": max(h_est, fl2),
            "P_k_prev": max(tot_n, fl2),
            "dop_on": dop_n,
            "disp_on": disp_n,
            "disp_min": disp_n,
            "disp_prev": disp_n,
            "w_sh_frac": w_sh_frac,
            "p_fast_max": max(pf0_k, floor_hom),
            "p_fast_band_peak": pf_bp,
            "p_tot_band_peak": pt_bp,
            "am_prev_set": frozenset(init_free if init_free else bnds),
            "p_fast_hist_db": [(t, 0.0)],
            "h_hist_db": [(t, 0.0)],
            "low_cnt": 0,
            "pf_low_cnt": 0,
            "steep_cnt": 0,
            "rev_cnt": 0,
            "tb_low_cnt": 0,
        }
        _record_tap(k_new, on_s, tot_n, hi_n, vl_n, vr_n, pol_unit, w_h[bnds], h1_p0=float(P_tot[t_init_f, b1_n]))
        last_key_trig_f[k_new] = t

    def _harm_guard_allows(
        k: int,
        t: int,
        pol_res: np.ndarray,
        p_res_h1: float,
        p_res_h1_pre3: float,
        r3_tot: float,
        guard_parents: List[Tuple[int, np.ndarray, int, float, float]],
        cur_am: Dict[int, bool],
    ) -> bool:
        b1_k = h1_band[k]
        cd_h1 = float(np.max(cd_norm[t : min(T, t + 2), b1_k]))
        for ka, pol_ka, admit_ka, dop_ka, disp_ka in guard_parents:
            cos_lr = float(_cos_dist(pol_res[:2], pol_ka[:2]))
            lock_hops = 6 if (ka < 60) else 4
            if (t - admit_ka) < lock_hops:
                if cos_lr >= 0.50:
                    continue
                if c.use_s3b2_lockout and check_rolled_lockout_bypass(
                    k=k, t=t, ka=ka, admit_ka=admit_ka, b1_k=b1_k,
                    p_res_h1=p_res_h1, r3_tot=r3_tot, cd_h1=cd_h1, fl2=fl2,
                    dV_ring=dV_ring, cd_norm=cd_norm,
                    key_h10=key_h10, key_h_short=key_h_short,
                    active=active, is_am_ka=cur_am.get(ka, False), n_t=T,
                ):
                    diag["n_lockout_bypasses"] += 1
                    continue
                return False
            ok_pan = (cos_lr >= 0.35) and (disp_ka < 0.22) and (p_res_h1 >= 2.5 * max(p_res_h1_pre3, fl2))
            b_k_set = set(key_h10[k])
            b_par_excl = [b for b in key_h10[ka] if b not in b_k_set]
            cd_par = float(np.median(cd_norm[max(0, t - 2) : min(T, t + 2)][:, b_par_excl])) if b_par_excl else 0.0
            ok_cd = (
                (cd_h1 >= 0.25)
                and (cd_par <= 0.08)
                and (cd_h1 >= 3.5 * max(cd_par, 0.02))
                and (p_res_h1 >= 2.5 * max(p_res_h1_pre3, fl2))
            )
            if ok_cd and ((k - ka) >= 18) and (dop_ka < 0.80):
                ok_cd = (p_res_h1 >= 4.0 * max(p_res_h1_pre3, fl2)) and (r3_tot >= 2.5)
            if not (ok_pan or ok_cd):
                return False
        return True

    def _is_decaying_tail_blocked(k: int, t: int, tb1_res: float) -> bool:
        bnds = key_h6[k]
        pt_k = float(np.sum(P_tot[t, bnds]))
        eh5_k = float(np.sum(env_hist_500_tot[t, bnds]))
        if eh5_k <= fl2 or pt_k >= 0.50 * eh5_k:
            return False
        pf_now = float(np.sum(P_fast[min(T - 1, t + 1), bnds]))
        pf_pre = float(np.mean(np.sum(P_fast[max(0, t - 3) : t, bnds], axis=1))) if t > 0 else 0.0
        jump_db = 10.0 * math.log10((pf_now + floor_hom) / (pf_pre + floor_hom))
        cd_h1 = float(np.max(cd_norm[t : min(T, t + 2), h1_band[k]]))
        return not ((jump_db >= 3.0) and (cd_h1 >= 0.25) and (tb1_res >= 10.0))

    def _local_fast_jump_db(k: int, t: int) -> float:
        bnds = key_h6[k]
        pf_now = float(np.sum(P_fast[min(T - 1, t + 1), bnds]))
        pf_pre = float(np.mean(np.sum(P_fast[max(0, t - 3) : t, bnds], axis=1))) if t > 0 else 0.0
        return 10.0 * math.log10((pf_now + floor_hom) / (pf_pre + floor_hom))

    def _run_step5b_restrike(
        t: int,
        t_s: float,
        t_next: int,
        allow_disc_rs: bool,
        base_entering: Set[int],
        extra_per_key_excl: Optional[Set[int]],
        shares_act: Dict[int, float],
        is_am_map: Dict[int, bool],
    ) -> Tuple[Set[int], bool]:
        """Run `Step 5B` active-note restrike; returns `(just_restruck, updated_res_trig)`."""
        jr: Set[int] = set()
        upd_trig = False
        t_cd_hi = min(T, t + 2)
        t_post_r = min(T, t + 4)

        def _build_ent_h14(ent_keys: Set[int]) -> Set[int]:
            eh = {b for ke in ent_keys for b in key_h10[ke]}
            if eh:
                ef_arr = np.asarray([float(S3_CENTERS[b]) for b in eh], dtype=np.float64)
                tol_arr = np.maximum(45.0, 0.025 * ef_arr)
                hit_mask = np.any(np.abs(S3_CENTERS[:, None] - ef_arr[None, :]) <= tol_arr[None, :], axis=1)
                eh.update(int(bi) for bi in np.flatnonzero(hit_mask))
            return eh

        cached_eh = None if extra_per_key_excl is not None else _build_ent_h14(base_entering)
        for k in list(active.keys()):
            st = active[k]
            ref_f = int(st["admit_f"]) if c.use_s3b1_anchor else int(st["onset_f"])
            if (t - ref_f) < 6:
                continue
            is_am_k = is_am_map.get(k, False)
            b1_k = h1_band[k]
            if cached_eh is not None:
                ent_h14 = cached_eh
                has_ent = len(base_entering) > 0
            else:
                ent_k = base_entering | ((extra_per_key_excl or set()) - {k})
                ent_h14 = _build_ent_h14(ent_k)
                has_ent = len(ent_k) > 0
            excl_set = set(ent_h14)
            if has_ent:
                excl_set.add(b1_k)
            b_excl_hi = [b for b in key_h_hi[k] if b not in excl_set]
            b_excl_16 = [b for b in key_h6[k] if b not in excl_set]
            if not b_excl_hi or not b_excl_16:
                continue
            cd_hi_now = float(np.max(np.mean(cd_norm[t:t_cd_hi][:, b_excl_hi], axis=1)))
            t_b0 = max(0, t - 10)
            t_b1 = max(t_b0 + 1, t - 1)
            cd_hi_base = float(np.median(np.mean(cd_norm[t_b0:t_b1][:, b_excl_hi], axis=1))) if t >= 2 else 0.0
            p16_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_r, b_excl_16], axis=1))) if (t + 1 < t_post_r) else float(np.sum(P_fast[t, b_excl_16]))
            p16_pre = float(np.mean(np.sum(P_fast[max(0, t - 2) : t, b_excl_16], axis=1))) if (t > 0) else 0.0
            j16_db = 10.0 * math.log10((p16_post + floor_hom) / (p16_pre + floor_hom))
            cd_k_r = float(np.mean(cd_norm[t, key_h6[k]]))
            if is_am_k and not ((cd_k_r >= 0.30) and (j16_db >= 2.5)):
                continue
            if allow_disc_rs:
                sat_rs = bool(g4.use_r2a_restrike and (cd_hi_now >= 0.88) and (cd_k_r >= 0.70) and (j16_db >= 6.0) and (float(sf_tot[t]) >= 0.45))
                ok_rs = (cd_hi_now >= 0.35) and ((cd_hi_now >= 3.0 * max(cd_hi_base, 0.02)) or sat_rs) and (j16_db >= 0.40)
                if ok_rs and sat_rs and (cd_hi_now < 3.0 * max(cd_hi_base, 0.02)):
                    diag["n_r2a_sat_hits"] += 1
                if (not ok_rs) and c.use_fp4_order and (not is_am_k):
                    ok_rs = (cd_hi_now >= 0.28) and (cd_hi_now >= 10.0 * max(cd_hi_base, 0.01)) and (j16_db >= 1.5) and (cd_k_r >= 0.20)
            else:
                if is_am_k:
                    continue
                lc_now = float(np.log1p(np.sum(P_fast[t, b_excl_16]) / floor_hom))
                lc_pre = float(np.log1p(np.sum(P_fast[max(0, t - 1), b_excl_16]) / floor_hom))
                sf_k = max(0.0, lc_now - lc_pre)
                is_pk_cd = (cd_hi_now >= (float(np.mean(cd_norm[max(0, t - 1), b_excl_hi])) if t > 0 else 0.0)) and (
                    cd_hi_now >= (float(np.mean(cd_norm[min(T - 1, t + 2), b_excl_hi])) if t + 2 < T else 0.0)
                )
                _, _, _, _, dop_k_r, _ = _key_stats(t, k)
                ok_rs = is_pk_cd and (sf_k >= 0.45) and (j16_db >= 2.0) and (cd_hi_now >= 0.45) and (cd_hi_now >= 4.0 * max(cd_hi_base, 0.02)) and (dop_k_r >= 0.65)
            if not ok_rs:
                continue
            t_rf = min(T - 1, t + 1)
            tot_r, hi_r, vl_r, vr_r, dop_r, _ = _key_stats(t_rf, k)
            pre_tot_r, pre_hi_r, _, _, _, _ = _key_stats(max(0, t - 2), k)
            pol_inc = _norm_pol6(np.sum(V6_tot[t_rf][:, key_h6[k]], axis=1))
            if _wallach_echo_veto_g04s1(
                k, t_s, tot_r, hi_r, vl_r, vr_r, pol_inc, None, cd_k_r, last_tap, floor_hom,
                _cos_dist, is_active_restrike=True, pre_tot=pre_tot_r, pre_hi=pre_hi_r, use_fp3=c.use_fp3_wallach,
            ):
                continue
            w_h_old = st["w_h"].copy()
            w_bg_old = st["w_bg"].copy()
            asp_old = st["aspec"].copy()
            prev_on_s = float(st["onset_s"])
            h_old = max(float(st["H"]), fl2)
            share_k = float(shares_act.get(k, 1.0))
            bnds = key_h6[k]
            dv_inc = np.maximum(V6_tot[t_rf][:, bnds] - 0.65 * V6_tot[max(0, t - 2)][:, bnds], 0.0)
            pol_new = _norm_pol6(np.sum(dv_inc, axis=1)) if float(np.sum(dv_inc[0] + dv_inc[1])) > fl2 else pol_inc

            # Compute bounded `new_on_s` BEFORE `_close_note` (`#360` zero-overlap!)
            if c.use_s3b1_anchor:
                assert fe10 is not None
                t_next_s = float(times[min(T - 1, t_next)]) if t_next < T else dur_s
                r_lo = max(prev_on_s + 0.040, t_s - 0.080)
                r_hi = min(dur_s, t_s + 0.020)
                if r_lo < r_hi:
                    new_on_s = anchor_onset_10ms(
                        k_new=k, t_det=t_s, t_next_s=t_next_s, dur_s=dur_s,
                        pol_unit=pol_new, w_h=w_h_old, fe10=fe10,
                        key_h10=key_h10, key_h6=key_h6,
                        res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,
                        bmask_guard=bmask_guard, active=active, finished_events=finished_events,
                        fl2=fl2, w_lo=r_lo, w_hi=r_hi, w0_lo=max(prev_on_s, t_s - 0.120), is_restrike=True,
                    )
                    if abs(new_on_s - t_s) > 1e-4:
                        diag["n_s50_restrike_snaps"] += 1
                else:
                    new_on_s = r_lo
                prior_off = _close_note(k, max(prev_on_s + 0.040, new_on_s), t)
                new_on_s = float(min(max(new_on_s, prior_off), dur_s))
                new_on_f = max(0, min(T - 1, int(round((new_on_s - 0.010) / 0.020)))) if new_on_s > 0.0 else 0
            else:
                _close_note(k, t_s, t)
                new_on_s = t_s
                new_on_f = t

            h_sep = max(share_k * tot_r, float(np.sum(dv_inc[0] + dv_inc[1])), h_old, fl2)
            pf0_r = float(np.sum(P_fast[t_rf, bnds]))
            pf_bp, pt_bp = _init_band_peaks(t_rf, bnds)
            occ_r = {b for ko in active if ko != k for b in key_h6[ko]}
            free_r = [b for b in bnds if b not in occ_r]
            disp_r = _key_dispersion(V6_ema[t_rf], bnds, floor_hom)
            active[k] = {
                "onset_f": new_on_f, "admit_f": t, "from_res": False, "w_adapted": True, "onset_s": new_on_s,
                "w_h": w_h_old, "w_bg": w_bg_old,
                "pol6": pol_new, "pol6_init": pol_new.copy(), "pol6_pred": pol_new.copy(),
                "p_tot_admit": max(tot_r, fl2),
                "P_h1_prev": max(float(P_tot[t_rf, h1_band[k]]), floor_hom),
                "aspec": asp_old,
                "H": h_sep, "H_max": h_sep, "H_pred": h_sep,
                "P_k_prev": max(tot_r, fl2),
                "dop_on": dop_r, "disp_on": disp_r, "disp_min": disp_r, "disp_prev": disp_r,
                "w_sh_frac": float(np.sum(w_h_old[key_h_short[k]])) / max(float(np.sum(w_h_old)), 1e-30) if key_h_short[k] else 0.0,
                "p_fast_max": max(pf0_r, floor_hom),
                "p_fast_band_peak": pf_bp,
                "p_tot_band_peak": pt_bp,
                "am_prev_set": frozenset(free_r if free_r else bnds),
                "p_fast_hist_db": [(t, 0.0)],
                "h_hist_db": [(t, 0.0)],
                "low_cnt": 0, "pf_low_cnt": 0, "steep_cnt": 0, "rev_cnt": 0, "tb_low_cnt": 0,
            }
            _record_tap(k, new_on_s, tot_r, hi_r, vl_r, vr_r, pol_new, w_h_old[bnds], h1_p0=float(P_tot[t_rf, h1_band[k]]))
            jr.add(k)
            last_key_trig_f[k] = t
            upd_trig = True
        return jr, upd_trig

    for t in range(T):
        t_s = float(times[t])
        is_disc = (t in cand_set)
        just_closed: Set[int] = set()
        t_next = next_cand_at.get(t, T) if is_disc else min(T, t + 12)
        t_post_end = min(T, max(t + 2, min(t + 4, t_next)))
        t_pre_lo = max(0, t - 3)

        # 1. Diffuse reverb pool
        diff_in = np.maximum(1.0 - dop[t], 0.0) * P_tot[t]
        V_rev = np.minimum(alpha_rev * V_rev + beta_rev * diff_in, 0.85 * P_tot[t])

        # 2. Active-bed prediction
        v_act_h = np.zeros((6, N_B), dtype=np.float64)
        v_act_bg = np.zeros((6, N_B), dtype=np.float64)
        if active:
            keys_prev, H_inst_arr, shares_inst = _run_active_klmm(t, use_pred_pol=False, n_iter=3)
            for i, k in enumerate(keys_prev):
                st = active[k]
                bnds = key_h6[k]
                cd_k = float(np.mean(cd_norm[t, bnds]))
                h_inst = float(H_inst_arr[i])
                h_prev = float(st["H"])
                h_max = float(st["H_max"])
                age_admit = t - int(st["admit_f"])
                p_obs_k = np.sum(V6_tot[t][:, bnds], axis=1)
                p_k_now = float(p_obs_k[0] + p_obs_k[1])
                ratio_lr = p_k_now / max(float(st["P_k_prev"]), fl2)
                if (cd_k < 0.22) and (0.75 <= ratio_lr <= 1.35) and (shares_inst.get(k, 0.0) >= 0.50):
                    st["pol6_pred"] = _norm_pol6(0.35 * st["pol6"] + 0.65 * _norm_pol6(p_obs_k))
                else:
                    st["pol6_pred"] = st["pol6"].copy()
                atk_win = 4 if (k < 60) else 2
                if age_admit <= atk_win:
                    h_pred = h_inst
                elif cd_k < 0.22:
                    cap_pk = (1.60 * h_max) if (age_admit <= 8) else (1.05 * h_max)
                    h_pred = min(h_inst, cap_pk, 4.0 * max(h_prev, 0.01 * h_max))
                else:
                    h_pred = min(h_prev, h_inst)
                st["H_pred"] = max(h_pred, 0.0)
                v_act_h += st["H_pred"] * np.outer(st["pol6_pred"], st["w_h"])
                v_act_bg += st["H_pred"] * np.outer(st["pol6_pred"], st["w_bg"])

        # 3. Residual innovation
        diff_mask = dop[t] < 0.85
        I_tot_t = V6_tot[t, 0] + V6_tot[t, 1]
        I_ema_t = V6_ema[t, 0] + V6_ema[t, 1]
        V6_ema_sc = V6_ema[t] * (I_tot_t / np.maximum(I_ema_t, fl2))[None, :]
        V_obs = np.where(diff_mask[None, :], V6_ema_sc, V6_tot[t])
        V_pool = v_act_h + V_rev[None, :]
        dV_pos = np.maximum(V_obs - V_pool, 0.0)
        dP_tot_pos = np.maximum((V_obs[0] + V_obs[1]) - (V_pool[0] + V_pool[1]), 0.0)
        dV_ring[t] = dV_pos
        if (t - 8) in dV_ring:
            dV_ring.pop(t - 8, None)

        act_parent_info: Dict[int, Tuple[int, np.ndarray, int, float, float]] = {}
        for ka, st_a in active.items():
            _, _, _, _, dop_a, _ = _key_stats(t, ka)
            disp_a = _key_dispersion(V6_ema[t], key_h6[ka], floor_hom)
            act_parent_info[ka] = (ka, st_a["pol6"], int(st_a["admit_f"]), dop_a, disp_a)

        res_cand: Set[int] = set()
        res_peak_keys: Set[int] = set()
        res_best_ch: Dict[int, int] = {}
        res_pol_map: Dict[int, np.ndarray] = {}
        res_tb1_map: Dict[int, float] = {}
        res_p_h1_map: Dict[int, float] = {}
        res_p_h1_pre3_map: Dict[int, float] = {}
        res_r3_map: Dict[int, float] = {}

        if active and (t > first_act) and (frame_db[t] >= -36.0):
            occ_guard = np.zeros(N_B, dtype=bool)
            for ka in active:
                occ_guard |= bmask_guard[ka][:N_B]
            p_mix_tot_b = V6_tot[t, 0] + V6_tot[t, 1]
            eh5_pk = 2.0 * float(np.max([np.sum(env_hist_500_tot[t, key_h6[ka]]) for ka in active]))
            p_mix_peak = max(float(np.max([np.sum(p_mix_tot_b[key_h6[ka]]) for ka in active])), float(np.max(p_mix_tot_b)), 0.02 * eh5_pk, fl2)
            v6_bg_res_h = np.maximum((V6_bg[t, 0] + V6_bg[t, 1]) - (v_act_bg[0] + v_act_bg[1]), 0.15 * (V6_bg[t, 0] + V6_bg[t, 1]))
            h1_mix_max = max(float(np.max(p_mix_tot_b[[h1_band[k] for k in ALL_PITCHES]])), fl2)

            for k in ALL_PITCHES:
                if k in active:
                    continue
                bnds = key_h6[k]
                b1_k = h1_band[k]
                p_res_tot = float(np.sum(dV_pos[0, bnds] + dV_pos[1, bnds]))
                p_res_h1 = float(dV_pos[0, b1_k] + dV_pos[1, b1_k])
                hr_tot = p_res_hist.setdefault(k, [])
                hr_h1 = p_res_h1_hist.setdefault(k, [])
                p_min3_tot = min(hr_tot[-3:]) if hr_tot else 0.0
                p_min3_h1 = min(hr_h1[-3:]) if hr_h1 else 0.0
                hr_tot.append(p_res_tot)
                hr_h1.append(p_res_h1)
                if len(hr_tot) > 5:
                    del hr_tot[:-5]
                    del hr_h1[:-5]
                if (p_res_tot < 0.004 * p_mix_peak) or (p_res_h1 < 0.0015 * h1_mix_max):
                    diff_rho_streak[k] = 0
                    prev_rho_key[k] = 0.0
                    continue
                tb1_res = 10.0 * math.log10((p_res_h1 + fl2) / (float(v6_bg_res_h[b1_k]) + fl2))
                if tb1_res < 6.0:
                    diff_rho_streak[k] = 0
                    prev_rho_key[k] = 0.0
                    continue

                def _eval_rho_set(bs: List[int]) -> Tuple[float, int]:
                    num_c = np.sum(dV_pos[:, bs], axis=1)
                    den_c = np.sum(V_pool[:, bs], axis=1)
                    p_act_b = float(np.sum(v_act_h[0, bs] + v_act_h[1, bs]))
                    rc = num_c / (den_c + gamma_ch * p_act_b + float(len(bs)) * fl2)
                    c_star = int(np.argmax(rc))
                    return float(rc[c_star]), c_star

                rho_k, c_best = _eval_rho_set(bnds)
                b_excl = [b for b in bnds if not bool(occ_guard[b])]
                if len(b_excl) >= 2 or ((b1_k in b_excl) and (p_res_h1 >= 0.004 * p_mix_peak)):
                    rho_ex, c_ex = _eval_rho_set(b_excl)
                    if rho_ex > rho_k:
                        rho_k, c_best = rho_ex, c_ex

                pt_kb = P_tot[t, bnds]
                pt_ks = float(np.sum(pt_kb))
                dop_k = float(np.sum(pt_kb * dop[t, bnds]) / max(pt_ks, 1e-30)) if pt_ks > 0.0 else 0.0
                prev_d = prev_dop_key.get(k, dop_k)
                prev_dop_key[k] = dop_k
                if (dop_k < 0.85) and (float(np.sum(dP_tot_pos[bnds])) <= 0.0):
                    rho_k = 0.0

                in_guard = bool(occ_guard[b1_k])
                tau_req = 1.25 if in_guard else 0.65
                rho_prev = prev_rho_key.get(k, 0.0)
                if rho_k >= tau_req:
                    if diff_rho_streak.get(k, 0) == 0:
                        streak_start_rho[k] = rho_prev
                    diff_rho_streak[k] = diff_rho_streak.get(k, 0) + 1
                else:
                    diff_rho_streak[k] = 0
                prev_rho_key[k] = rho_k

                ok_diff = (dop_k >= 0.85) or ((diff_rho_streak[k] >= 2) and (dop_k >= prev_d - 0.02))
                ok_refrac = (t - last_key_trig_f.get(k, -999) >= 3) and (t - last_key_close_f.get(k, -999) >= 3)
                r3_tot = p_res_tot / max(p_min3_tot, fl2)
                if (rho_k >= tau_req) and ok_diff and ok_refrac:
                    if _is_decaying_tail_blocked(k, t, tb1_res):
                        continue
                    if t + 1 < T:
                        p_h1_now_m = float(V6_tot[t, 0, b1_k] + V6_tot[t, 1, b1_k])
                        p_h1_nxt_m = float(V6_tot[t + 1, 0, b1_k] + V6_tot[t + 1, 1, b1_k])
                        tb1_nxt = 10.0 * math.log10((p_h1_nxt_m + fl2) / (float(V6_bg[t + 1, 0, b1_k] + V6_bg[t + 1, 1, b1_k]) + fl2))
                        if (p_h1_nxt_m < 0.50 * p_h1_now_m) or (tb1_nxt < 6.0):
                            continue
                    pol_res = _norm_pol6(np.sum(dV_pos[:, bnds], axis=1))
                    if in_guard:
                        g_pars = [act_parent_info[ka] for ka in active if bool(bmask_guard[ka][b1_k])]
                        if not _harm_guard_allows(k, t, pol_res, p_res_h1, p_min3_h1, r3_tot, g_pars, is_am_prev):
                            continue
                    is_fresh_rise = (r3_tot >= 1.8) and ((streak_start_rho.get(k, 0.0) < 0.75 * tau_req) or (r3_tot >= 2.5))
                    if is_disc or is_fresh_rise:
                        res_cand.add(k)
                        res_best_ch[k] = c_best
                        res_pol_map[k] = pol_res
                        res_tb1_map[k] = tb1_res
                        res_p_h1_map[k] = p_res_h1
                        res_p_h1_pre3_map[k] = p_min3_h1
                        res_r3_map[k] = r3_tot
                        if (not is_disc) and is_fresh_rise:
                            bsnap = key_h_short[k] if key_h_short[k] else bnds
                            if (t + 1 >= T) or (float(np.sum(V6_tot[t + 1, c_best, bsnap])) <= 1.35 * max(float(np.sum(V6_tot[t, c_best, bsnap])), fl2)):
                                res_peak_keys.add(k)

        # 4. Joint KL-MM `H_k(t)` update & offset decoding
        shares_act: Dict[int, float] = {}
        is_am_map: Dict[int, bool] = {}
        if active:
            keys_act, H_cur_arr, shares_act = _run_active_klmm(t, use_pred_pol=True, n_iter=12)
            H_map = {keys_act[i]: float(H_cur_arr[i]) for i in range(len(keys_act))}
            for k in list(keys_act):
                st = active[k]
                bnds = key_h6[k]
                cd_k = float(np.mean(cd_norm[t, bnds]))
                h_now = H_map[k]
                st["H"] = h_now
                age_admit = t - int(st["admit_f"])
                p_obs_k = np.sum(V6_tot[t][:, bnds], axis=1)
                p_k_now = float(p_obs_k[0] + p_obs_k[1])
                p_h1_now = float(P_tot[t, h1_band[k]])
                prev_p_k = float(st["P_k_prev"])
                prev_p_h1 = float(st["P_h1_prev"])
                if k in last_tap:
                    last_tap[k]["h1_peak"] = max(float(last_tap[k]["h1_peak"]), p_h1_now)
                if (age_admit <= 8) or (cd_k < 0.18) or (g4.use_r3_swell and (age_admit <= 16) and (p_k_now > float(st["p_tot_admit"])) and (cd_k < 0.25)):
                    if h_now > float(st["H_max"]):
                        st["H_max"] = h_now
                h_max = max(float(st["H_max"]), fl2)
                h_rel_db = 10.0 * math.log10((h_now + fl2) / h_max)
                st["h_hist_db"].append((t, h_rel_db))
                if len(st["h_hist_db"]) > 30:
                    st["h_hist_db"] = st["h_hist_db"][-30:]

                adapt_f = 3 if (k < 60) else 2
                if (not st["w_adapted"]) and (age_admit >= adapt_f) and (shares_act.get(k, 0.0) >= 0.60) and (cd_k < 0.15) and (h_now > fl2):
                    bh12 = key_h12[k]
                    obs_p = (V6_tot[t, 0, bh12] + V6_tot[t, 1, bh12]) / h_now
                    st["w_h"][bh12] = np.maximum(st["w_h"][bh12], np.minimum(obs_p, 2.0 * np.max(st["w_h"][bnds])))
                    sw_new = max(float(np.sum(st["w_h"][bnds])), 1e-30)
                    st["w_h"] /= sw_new
                    st["w_bg"] /= sw_new
                    st["w_adapted"] = True

                ratio_lr = p_k_now / max(prev_p_k, fl2)
                st["P_k_prev"] = max(p_k_now, fl2)
                st["P_h1_prev"] = max(p_h1_now, floor_hom)
                if shares_act.get(k, 0.0) >= 0.50:
                    ap = 0.35 if ((cd_k < 0.22) and (0.75 <= ratio_lr <= 1.35)) else 0.80
                    st["pol6"] = _norm_pol6(ap * st["pol6"] + (1.0 - ap) * _norm_pol6(p_obs_k))

                occ_other_h6 = {b for ko in active if ko != k for b in key_h6[ko]}
                free_b = [b for b in bnds if b not in occ_other_h6]
                am_b = free_b if free_b else (key_h_short[k] if key_h_short[k] else bnds)
                _, _, _, _, dop_now, _ = _key_stats(t, k)
                dop_on = float(st["dop_on"])

                if c.use_fp2_am_hall:
                    pf_bp = st["p_fast_band_peak"]
                    pt_bp = st["p_tot_band_peak"]
                    if age_admit <= 6:
                        for bf in free_b:
                            if P_fast[t, bf] > pf_bp[bf]:
                                pf_bp[bf] = float(P_fast[t, bf])
                            if P_tot[t, bf] > pt_bp[bf]:
                                pt_bp[bf] = float(P_tot[t, bf])
                    am_b_ok = [b for b in am_b if pf_bp[b] > floor_hom]
                    cur_set = frozenset(am_b_ok)
                    expanded = bool(cur_set) and (not cur_set.issubset(st["am_prev_set"]))
                    st["am_prev_set"] = cur_set if cur_set else st["am_prev_set"]
                    if am_b_ok:
                        pf_rel_db = 10.0 * math.log10((float(np.sum(P_fast[t, am_b_ok])) + floor_hom) / max(float(np.sum(pf_bp[am_b_ok])), floor_hom))
                        if not expanded:
                            st["p_fast_hist_db"].append((t, pf_rel_db))
                            if len(st["p_fast_hist_db"]) > 30:
                                st["p_fast_hist_db"] = st["p_fast_hist_db"][-30:]
                    else:
                        pf_rel_db = h_rel_db
                else:
                    pf_k_now = float(np.sum(P_fast[t, am_b]))
                    if (age_admit <= 6) or (cd_k < 0.18):
                        if pf_k_now > float(st["p_fast_max"]):
                            st["p_fast_max"] = pf_k_now
                    pf_rel_db = 10.0 * math.log10((pf_k_now + floor_hom) / max(float(st["p_fast_max"]), floor_hom))
                    st["p_fast_hist_db"].append((t, pf_rel_db))
                    if len(st["p_fast_hist_db"]) > 30:
                        st["p_fast_hist_db"] = st["p_fast_hist_db"][-30:]

                guard_f = int(st["admit_f"]) if c.use_s3b1_anchor else int(st["onset_f"])
                if t <= guard_f + 1:
                    is_am_map[k] = False
                    continue

                if c.use_fp2_am_hall:
                    reb = max(_count_am_rebounds(st["h_hist_db"], t), _count_am_rebounds(st["p_fast_hist_db"], t))
                    is_am = (reb >= 2) or (reb >= 1 and h_rel_db > -14.0 and dop_now >= 0.65)
                else:
                    is_am = (_count_am_rebounds(st["h_hist_db"], t) >= 1) or (_count_am_rebounds(st["p_fast_hist_db"], t) >= 1)
                is_am_map[k] = is_am

                hist_map = {tf: v for tf, v in st["h_hist_db"]}
                drop_40 = (h_rel_db - hist_map[t - 2]) if ((t - 2) in hist_map) else 0.0
                drop_60 = (h_rel_db - hist_map[t - 3]) if ((t - 3) in hist_map) else 0.0

                is_swelling = bool(
                    g4.use_r3_swell
                    and (age_admit <= 10)
                    and (p_k_now >= float(g4.r3a_rise_fac) * float(st["p_tot_admit"]))
                    and (p_k_now >= 0.96 * prev_p_k)
                    and (p_h1_now >= 0.96 * prev_p_h1)
                    and (cd_k < 0.30)
                    and (frame_db[t] >= -36.0)
                    and (dop_now >= 0.70)
                )
                if is_swelling:
                    st["low_cnt"] = 0
                    st["pf_low_cnt"] = 0
                    st["steep_cnt"] = 0
                    st["tb_low_cnt"] = 0
                    diag["n_r3a_guards"] += 1
                else:
                    # (a) Crisp damper-clack / step collapse
                    if (drop_40 <= -8.0) and (h_rel_db <= -10.0) and ((not is_am) or (h_rel_db <= -16.0)):
                        _close_note(k, t_s, t)
                        just_closed.add(k)
                        continue

                    # (a2) Fast `>= 950 Hz` assist (always initialize `free_sh = []` first! `#357/#360`)
                    b_sh = key_h_short[k]
                    free_sh: List[int] = []
                    if b_sh:
                        occ_other = {b for ko in active if ko != k for b in key_h10[ko]}
                        free_sh = [b for b in b_sh if b not in occ_other]
                    if b_sh and (float(st["w_sh_frac"]) >= 0.05) and (not is_am) and (h_rel_db <= -6.0) and (drop_40 <= -2.5) and (t >= 2) and free_sh:
                        sh_now = float(np.sum(V6_tot[t, 0, free_sh] + V6_tot[t, 1, free_sh]))
                        sh_pre = float(np.sum(V6_tot[t - 2, 0, free_sh] + V6_tot[t - 2, 1, free_sh]))
                        sh_drop = 10.0 * math.log10((sh_now + fl2) / (sh_pre + fl2))
                        if sh_drop <= -10.0:
                            _close_note(k, t_s, t)
                            just_closed.add(k)
                            continue

                    # (a3) `F-P5`: low-register `P_fast` release assist when `not free_sh` (`#360`)
                    if c.use_fp5_bass_rel and (not free_sh) and (not is_am) and (age_admit >= 4) and (t >= 2):
                        w_bnds_s = max(float(np.sum(st["w_h"][bnds])), 1e-30)
                        if len(free_b) >= 2 and float(np.sum(st["w_h"][free_b])) >= 0.35 * w_bnds_s:
                            pf_bp_k = st["p_fast_band_peak"]
                            fb_ok = [b for b in free_b if pf_bp_k[b] > floor_hom] if c.use_fp2_am_hall else free_b
                            if fb_ok:
                                pf_rel_fb = (
                                    10.0 * math.log10((float(np.sum(P_fast[t, fb_ok])) + floor_hom) / max(float(np.sum(pf_bp_k[fb_ok])), floor_hom))
                                    if c.use_fp2_am_hall else pf_rel_db
                                )
                                fk = float(midi_to_hz(k))
                                adj_closed = any(
                                    (abs(kc - k) <= 4) or (abs(float(midi_to_hz(kc)) - fk) <= 45.0)
                                    for kc in (just_closed | just_closed_prev)
                                )
                                if (not adj_closed) and (h_rel_db <= -4.0) and (drop_40 <= -2.0):
                                    pf_now_f = float(np.sum(P_fast[t, free_b]))
                                    pf_pre_f = float(np.sum(P_fast[t - 2, free_b]))
                                    pf_drop_40 = 10.0 * math.log10((pf_now_f + floor_hom) / (pf_pre_f + floor_hom))
                                    if (pf_drop_40 <= -10.0) and (pf_rel_fb <= -10.0):
                                        _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                                        just_closed.add(k)
                                        diag["n_fp5_closes"] += 1
                                        continue
                                if (pf_rel_fb <= -19.0) and (h_rel_db <= -10.0):
                                    st["pf_low_cnt"] += 1
                                else:
                                    st["pf_low_cnt"] = 0
                                if st["pf_low_cnt"] >= 2:
                                    _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                                    just_closed.add(k)
                                    diag["n_fp5_closes"] += 1
                                    continue
                        else:
                            st["pf_low_cnt"] = 0

                    # (b) Steep-slope early close
                    if (not is_am) and (h_rel_db <= -15.0) and (drop_60 <= -6.0):
                        st["steep_cnt"] += 1
                    else:
                        st["steep_cnt"] = 0
                    if st["steep_cnt"] >= 2:
                        _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                        just_closed.add(k)
                        continue

                    # (c) Standard slow-decay close (+ `F-P2` diffuse-subtracted `dir_ratio <= 0.03` inside `if`!)
                    dir_close = False
                    if c.use_fp2_am_hall and (not is_am) and free_b and (h_rel_db <= -10.0) and (pf_rel_db <= -10.0) and (dop_on >= 0.72) and (dop_now < 0.75 * dop_on):
                        pt_bp_k = st["p_tot_band_peak"]
                        pk_den = max(float(np.sum(pt_bp_k[free_b])), floor_hom)
                        rev_k = float(np.sum(V_rev[free_b]))
                        dir_ratio = max(float(np.sum(P_tot[t, free_b])) - 0.85 * rev_k, 0.0) / pk_den
                        if dir_ratio <= 0.03:
                            dir_close = True
                    if (h_rel_db <= -19.0) or (frame_db[t] < -42.0) or dir_close:
                        st["low_cnt"] += 1
                    else:
                        st["low_cnt"] = 0
                    if st["low_cnt"] >= (3 if is_am else 2):
                        _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                        just_closed.add(k)
                        continue

                # (d) Reverb-tail collapse
                r_coh_db = 10.0 * math.log10(max((dop_now * h_now) / max(dop_on * h_max, fl2), 1e-12))
                if (h_rel_db <= -9.5) and (dop_on >= 0.72) and (dop_now <= 0.65 * dop_on) and (r_coh_db <= -9.5):
                    _close_note(k, t_s, t)
                    just_closed.add(k)
                    continue
                disp_now = _key_dispersion(V6_ema[t], bnds, floor_hom)
                mono_decay = False
                if (t - 10) in hist_map and (h_rel_db - hist_map[t - 10]) <= -3.0:
                    vals_10 = [hist_map[tf] for tf in range(t - 10, t + 1) if tf in hist_map]
                    if len(vals_10) >= 6 and all((vals_10[j + 1] - vals_10[j]) <= 1.0 for j in range(len(vals_10) - 1)):
                        mono_decay = True
                base_rev_hit = (not is_am) and (h_rel_db <= -11.0) and mono_decay and (disp_now >= float(st["disp_on"]) + 0.18)
                disp_2f = max(disp_now, float(st["disp_prev"]))
                st["disp_prev"] = disp_now
                if g4.use_r1_v2 and (age_admit >= 2) and (h_rel_db > -10.0) and (not is_am) and (cd_k < 0.20):
                    if disp_2f < float(st["disp_min"]):
                        st["disp_min"] = disp_2f
                disp_ref_r1 = float(st["disp_min"]) if g4.use_r1_v2 else float(st["disp_on"])
                r1a_hit = False
                if g4.use_r1_plate and (not is_am) and (h_rel_db <= -11.5) and mono_decay and (cd_k < 0.15) and (age_admit >= 4) and (disp_now >= disp_ref_r1 + 0.08):
                    vr_ratio_k = float(np.sum(V_rev[bnds])) / max(float(np.sum(P_tot[t, bnds])), floor_hom)
                    if vr_ratio_k >= 0.14:
                        dp_b = free_b if len(free_b) >= 2 else bnds
                        dp_on_k = float(_cos_dist(_norm_pol6(np.sum(V6_tot[t][:, dp_b], axis=1)), st["pol6_init"]))
                        if dp_on_k >= 0.10:
                            r1a_hit = True
                            if not base_rev_hit:
                                diag["n_r1a_hits"] += 1
                if base_rev_hit or r1a_hit:
                    st["rev_cnt"] += 1
                else:
                    st["rev_cnt"] = 0
                if st["rev_cnt"] >= 2:
                    _close_note(k, t_s, t)
                    just_closed.add(k)
                    continue

                if not is_swelling:
                    # (e) Free-band TBCR collapse
                    if free_b:
                        tb_free = 10.0 * math.log10(max(float(np.sum(P_tot[t, free_b])), 1e-30) / max(float(np.sum(P_bg[t, free_b])), 1e-30))
                        st["tb_low_cnt"] = (st["tb_low_cnt"] + 1) if (tb_free < 2.0) else 0
                        if st["tb_low_cnt"] >= 4:
                            _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                            just_closed.add(k)
                            continue
                    else:
                        st["tb_low_cnt"] = 0
        # Scope `just_closed` clack filter to `res_cand`
        closed_recent = just_closed | just_closed_prev
        if closed_recent and res_cand:
            keep_rc: Set[int] = set()
            for kr in res_cand:
                if kr in closed_recent:
                    continue
                b1_kr = h1_band[kr]
                in_cl_guard = any(bool(bmask_guard[kc][b1_kr]) for kc in closed_recent)
                if in_cl_guard and (res_tb1_map.get(kr, 0.0) < 12.0):
                    continue
                keep_rc.add(kr)
            res_cand = keep_rc
            res_peak_keys &= res_cand

        # Cross-frame harmonic-lead-time deferral
        if res_peak_keys:
            pending_sub = {ks for ks in ALL_PITCHES if (ks not in active) and ((diff_rho_streak.get(ks, 0) >= 1) or (ks in (res_cand - res_peak_keys)))}
            res_peak_keys = {
                kr for kr in res_peak_keys
                if not any((ks < kr) and bool(bmask_guard[ks][h1_band[kr]]) for ks in pending_sub)
            }

        # 5A. `is_disc` Pass 1 `async_nov_p1`
        async_nov_p1: Set[int] = set()
        if is_disc and (t > first_act):
            s_active_guard = np.zeros(N_B, dtype=bool)
            for ka in active:
                s_active_guard |= bmask_guard[ka][:N_B]
            h1_post_all = np.zeros(N_KEYS, dtype=np.float64)
            for ki_a, ka_a in enumerate(ALL_PITCHES):
                b1_a = h1_band[ka_a]
                h1_post_all[ki_a] = float(np.mean(P_fast[t + 1 : t_post_end, b1_a])) if (t + 1 < t_post_end) else float(P_fast[t, b1_a])
            h1_post_max = max(float(np.max(h1_post_all)), floor_hom)
            t_cd_p1 = min(T, t + 2)
            for k in ALL_PITCHES:
                if k in active:
                    continue
                b1_k = h1_band[k]
                p1_post = float(h1_post_all[k - MIDI_LO])
                b1_post = float(np.mean(P_bg[t + 1 : t_post_end, b1_k])) if (t + 1 < t_post_end) else float(P_bg[t, b1_k])
                p1_pre = float(np.mean(P_fast[t_pre_lo:t, b1_k])) if (t > t_pre_lo) else 0.0
                p1_hist = float(env_hist[t, b1_k])
                dop1 = float(dop[min(T - 1, t + 1), b1_k])
                tb1_post = 10.0 * math.log10((p1_post + floor_hom) / (b1_post + floor_hom))
                ref1 = max(p1_pre, 1.5 * float(V_rev[b1_k])) if (dop1 >= 0.65) else max(p1_pre, 0.85 * p1_hist, 1.5 * float(V_rev[b1_k]))
                sust1_db = 10.0 * math.log10((p1_post + floor_hom) / (ref1 + floor_hom))
                if bool(s_active_guard[b1_k]):
                    ref1_g = max(p1_pre, 0.85 * p1_hist, 1.5 * float(V_rev[b1_k]))
                    sust1_g = 10.0 * math.log10((p1_post + floor_hom) / (ref1_g + floor_hom))
                    cd_h1_k = float(np.max(cd_norm[t:t_cd_p1, b1_k]))
                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 2.0 * p1_pre) and (sust1_g >= 5.0) and (cd_h1_k >= 0.25):
                        async_nov_p1.add(k)
                else:
                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 1.10 * p1_pre) and (sust1_db >= 3.0):
                        async_nov_p1.add(k)
                    elif (
                        g4.use_r2b_ii_anov
                        and (dop1 < 0.65)
                        and (tb1_post >= 8.0)
                        and (p1_post >= 0.002 * h1_post_max)
                        and (p1_post >= 1.65 * max(p1_pre, floor_hom))
                        and (p1_post >= 1.25 * float(V_rev[b1_k]))
                        and (t - last_key_close_f.get(k, -999) >= 3)
                        and (not _is_decaying_tail_blocked(k, t, tb1_post))
                    ):
                        async_nov_p1.add(k)
                        diag["n_r2b_anov_adds"] += 1

        # 5B + 6 + 7 (ordered by `use_fp4_order`!)
        allow_disc_rs = is_disc and (sf_tot[t] >= 0.22)
        allow_local_rs = (not is_disc) and ((t + 1) not in cand_set) and ((t - 1) not in cand_set)
        just_restruck: Set[int] = set()
        recent_admit = {ka for ka, st_a in active.items() if (t - int(st_a["admit_f"])) <= 2}
        S_solved: List[int] = []
        fit_loc: Optional[Dict[str, Any]] = None
        ex_loc_pack: Optional[Tuple[Dict[str, Any], int, float]] = None
        stag_d: Set[int] = set()

        if c.use_fp4_order and is_disc:
            # `Step 7a`: solve-only `infer_frame_s3a` BEFORE `Step 5B` (no `active` mutation!)
            stag_d = _check_octave_stagger(t, t_post_end, t_pre_lo, just_closed, is_am_map)
            async_nov_pre = set(stag_d) | set(async_nov_p1) | set(res_cand)
            async_sub_pre = set(stag_d)
            has_new_pre = bool(stag_d) or bool(async_nov_p1) or bool(res_cand)
            if (t == first_act) or has_new_pre:
                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)
                ex_l, nf_l, tsp_l = ex_loc_pack
                v6_m = np.mean(ex_l["V_mr"], axis=0)
                pr_m = np.median(ex_l["P_raw_db"], axis=0)
                tb_m = np.median(ex_l["TBCR_db"], axis=0)
                S_solved, _, fit_loc = _call_s3a(
                    v6_m, pr_m, tb_m, ex_l["f_peak_h1"], max_poly,
                    ex_l["h1_is_peak"], ex_l["mod_band_db"], nf_l, tsp_l,
                    async_novelty=(async_nov_pre if (t > first_act) else None),
                    async_sub_witness=(async_sub_pre if (t > first_act) else None),
                )
                last_solve_f = t
                last_res_trig_f = t
                if stag_d:
                    last_stag_f = t
            # `Step 5B`: use solved `S_new_admit | recent_admit | (res_peak_keys - {k})`!
            if active and (t > first_act) and (frame_db[t] >= -36.0) and allow_disc_rs:
                s_new_admit = {ks for ks in S_solved if (ks not in active) and (ks not in just_closed) and (t == first_act or ks in async_nov_pre)}
                just_restruck, upd_rt = _run_step5b_restrike(
                    t, t_s, t_next, True, s_new_admit | recent_admit, res_peak_keys, shares_act, is_am_map,
                )
                if upd_rt:
                    last_res_trig_f = t
        else:
            if active and (t > first_act) and (frame_db[t] >= -36.0) and (allow_disc_rs or allow_local_rs):
                ent_base = async_nov_p1 | res_cand | recent_admit
                if c.use_fp4_order:
                    ent_base = (res_cand | recent_admit)
                    extra_ex = res_cand
                    just_restruck, upd_rt = _run_step5b_restrike(
                        t, t_s, t_next, allow_disc_rs, recent_admit, extra_ex, shares_act, is_am_map,
                    )
                else:
                    just_restruck, upd_rt = _run_step5b_restrike(
                        t, t_s, t_next, allow_disc_rs, ent_base, None, shares_act, is_am_map,
                    )
                if upd_rt:
                    last_res_trig_f = t

        # 6. Trigger decision
        stag_found: Set[int] = set()
        if (not is_disc) and active and (t > first_act + 1) and (t - last_stag_f >= 3) and (frame_db[t] >= -34.0):
            stag_found = _check_octave_stagger(t, min(T, t + 4), max(0, t - 3), just_closed | just_restruck, is_am_map)
        has_res_trig = (not is_disc) and bool(res_peak_keys) and ((t - last_res_trig_f) >= 2) and (len(active) < max_poly)
        need_checkpoint = (not is_disc) and (not stag_found) and (not has_res_trig) and bool(active) and ((t - last_solve_f) >= 40) and (frame_db[t] >= -30.0)

        if need_checkpoint:
            ex_ck, nf_ck, tsp_ck = _extract_causal_s3a(t, t_s, min(T, t + 10))
            diag["n_ckpt_calls"] += 1
            S_ck, _, _ = _call_s3a(
                np.mean(ex_ck["V_mr"], axis=0), np.median(ex_ck["P_raw_db"], axis=0), np.median(ex_ck["TBCR_db"], axis=0),
                ex_ck["f_peak_h1"], max_poly, ex_ck["h1_is_peak"], ex_ck["mod_band_db"], nf_ck, tsp_ck,
            )
            last_solve_f = t
            for k in list(active.keys()):
                if (k not in S_ck) and (not is_am_map.get(k, False)):
                    h_rel = 10.0 * math.log10((float(active[k]["H"]) + fl2) / max(float(active[k]["H_max"]), fl2))
                    if h_rel <= -12.0:
                        _close_note(k, t_s, t)
                        just_closed.add(k)
                        diag["n_ckpt_closes"] += 1
            just_closed_prev = just_closed
            is_am_prev = is_am_map
            continue

        if not (is_disc or stag_found or has_res_trig):
            just_closed_prev = just_closed
            is_am_prev = is_am_map
            continue

        # 7. Full-mix `S3a` (or reuse `Step 7a` when `use_fp4_order and is_disc`)
        if c.use_fp4_order and is_disc:
            async_nov = set(stag_d) | set(async_nov_p1) | set(res_cand)
            async_sub_set = set(stag_d)
            has_new_sust_tonal = bool(stag_d) or bool(async_nov_p1) or bool(res_cand) or bool(just_restruck)
            if (t > first_act) and (not has_new_sust_tonal):
                just_closed_prev = just_closed
                is_am_prev = is_am_map
                continue
            if ex_loc_pack is None:
                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)
            ex_loc, nf_loc, tsp_loc = ex_loc_pack
            v6_mix = np.mean(ex_loc["V_mr"], axis=0)
            p_raw_mix = np.median(ex_loc["P_raw_db"], axis=0)
            tb_mix = np.median(ex_loc["TBCR_db"], axis=0)
            p_mix_frame_max = float(np.max(p_raw_mix[:, :4]))
            t_ref_f = min(T - 1, t + 1)
        else:
            async_nov = set(stag_found) | set(async_nov_p1) | set(res_cand)
            async_sub_set = set(stag_found)
            has_new_sust_tonal = bool(stag_found) or bool(async_nov_p1) or bool(res_peak_keys) or bool(just_restruck)
            if stag_found:
                last_stag_f = t
            if is_disc:
                stag_d = _check_octave_stagger(t, t_post_end, t_pre_lo, just_restruck | just_closed, is_am_map)
                if stag_d:
                    async_sub_set.update(stag_d)
                    async_nov.update(stag_d)
                    has_new_sust_tonal = True
                    last_stag_f = t
                if res_cand:
                    has_new_sust_tonal = True
            if (t > first_act) and (not has_new_sust_tonal):
                just_closed_prev = just_closed
                is_am_prev = is_am_map
                continue
            ex_loc, nf_loc, tsp_loc = _extract_causal_s3a(t, t_s, t_next)
            v6_mix = np.mean(ex_loc["V_mr"], axis=0)
            p_raw_mix = np.median(ex_loc["P_raw_db"], axis=0)
            tb_mix = np.median(ex_loc["TBCR_db"], axis=0)
            p_mix_frame_max = float(np.max(p_raw_mix[:, :4]))
            t_ref_f = min(T - 1, t + 1)
            if is_disc or stag_found or (t == first_act):
                S_solved, _, fit_loc = _call_s3a(
                    v6_mix, p_raw_mix, tb_mix, ex_loc["f_peak_h1"], max_poly,
                    ex_loc["h1_is_peak"], ex_loc["mod_band_db"], nf_loc, tsp_loc,
                    async_novelty=(async_nov if (t > first_act) else None),
                    async_sub_witness=(async_sub_set if (t > first_act) else None),
                )
                last_solve_f = t
                last_res_trig_f = t

        # 7b. Admit & update `pol6` (`D1` pre-admission snapshot strictly before loop!)
        active_pre_admit = set(active.keys())
        s_new_7b: Set[int] = (
            {
                ko for ko in S_solved
                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov))
            }
            if (fit_loc is not None) else set()
        )
        if fit_loc is not None:
            for k_new in sorted(S_solved):
                if k_new in just_closed:
                    continue
                if k_new in active:
                    if (k_new not in just_restruck) and (k_new in fit_loc["pol6_by_k"]):
                        active[k_new]["pol6"] = _norm_pol6(0.7 * active[k_new]["pol6"] + 0.3 * _norm_pol6(fit_loc["pol6_by_k"][k_new]))
                    continue
                if (t > first_act) and (k_new not in async_nov):
                    continue
                if c.use_fp4_order and is_disc and ((k_new - 12) in just_restruck) and (k_new in stag_d):
                    continue
                tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_ref_f, k_new)
                rev_n = 2.0 * float(np.sum(V_rev[key_h6[k_new]]))
                if (t > first_act + 3) and (rev_n > 0.65 * tot_n) and (dop_n < 0.55):
                    continue
                w_try, _, pol_try, _ = _build_note_template(k_new, fit_loc, v6_mix[:, :N_B], cal, key_h6[k_new])
                cd_k_n = float(np.mean(cd_norm[t, key_h6[k_new]]))
                vr_ratio_n = float(np.sum(V_rev[key_h6[k_new]])) / max(float(np.sum(P_tot[t_ref_f, key_h6[k_new]])), floor_hom) if g4.use_r1_plate else 0.0
                disp_n_w = _key_dispersion(V6_ema[t_ref_f], key_h6[k_new], floor_hom) if g4.use_r1_plate else 0.0
                fj_n = _local_fast_jump_db(k_new, t) if g4.use_r1_plate else 99.0
                b1_nn = h1_band[k_new]
                ph1_post_n = (float(np.mean(P_tot[t + 1 : t_post_end, b1_nn])) if (t + 1 < t_post_end) else float(P_tot[t, b1_nn])) if g4.use_r1_plate else 0.0
                ph1_pre_n = (float(np.mean(P_tot[t_pre_lo:t, b1_nn])) if (t > t_pre_lo) else 0.0) if g4.use_r1_plate else 0.0
                shared_7b = any((ko != k_new) and bool(key_h_hi_set[k_new] & key_h6_set[ko]) for ko in s_new_7b) if g4.use_r1_plate else False
                if _wallach_echo_veto_g04s1(
                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],
                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,
                    use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,
                    fast_jump_db=fj_n, has_shared_other_new=shared_7b,
                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag,
                ):
                    continue
                _admit_note(k_new, t, t_ref_f, t_next, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)

        # 8. Residual-conditioned `S3a` pass
        rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}
        if S_solved and rem_res and (fit_loc is not None):
            s_pol = {ks: _norm_pol6(fit_loc["pol6_by_k"][ks]) for ks in S_solved if ks in fit_loc.get("pol6_by_k", {})}
            keep_rr: Set[int] = set()
            for kr in rem_res:
                b1_kr = h1_band[kr]
                pr = res_pol_map.get(kr, np.full(6, 0.5))
                blocked_s = False
                for ks in S_solved:
                    if bool(bmask_guard[ks][b1_kr]) and ((ks not in s_pol) or (float(_cos_dist(pr[:2], s_pol[ks][:2])) < 0.50)):
                        blocked_s = True
                        break
                if not blocked_s:
                    keep_rr.add(kr)
            rem_res = keep_rr

        falling_cd_only = (sf_tot[t] < 0.12) and (t >= 2) and (frame_db[t] < frame_db[t - 2] - 2.0)
        all_decaying = bool(active) and (t >= 4) and (frame_db[t] < frame_db[t - 4] - 2.0) and all(
            10.0 * math.log10((float(st["H"]) + fl2) / max(float(st["H_max"]), fl2)) <= -10.0 for st in active.values()
        )
        if rem_res and (falling_cd_only or all_decaying):
            rem_res = {kr for kr in rem_res if (_local_fast_jump_db(kr, t) >= 3.0) and (res_tb1_map.get(kr, 0.0) >= 12.0)}

        if rem_res:
            pend_s8 = {ks for ks in ALL_PITCHES if (ks not in active) and (ks not in rem_res) and (diff_rho_streak.get(ks, 0) >= 1)}
            rem_res = {kr for kr in rem_res if not any((ks < kr) and bool(bmask_guard[ks][h1_band[kr]]) for ks in pend_s8)}

        if active and rem_res and (len(active) < max_poly) and (has_res_trig or is_disc):
            for kr_all in rem_res:
                last_key_trig_f[kr_all] = t
            keys_m = sorted(active.keys())
            U_m = sorted({b for k in keys_m for b in key_h6[k]})
            U_m_arr = np.asarray(U_m, dtype=np.int32)
            M_m = np.stack([active[k]["pol6_pred"][:, None] * active[k]["w_h"][None, U_m_arr] for k in keys_m], axis=0)
            H_cap_m = np.array([max(1.05 * float(active[k]["H_pred"]), fl2) for k in keys_m], dtype=np.float64)
            H_loc_m = _kl_mm_solve(v6_mix[:, U_m_arr], M_m, V_rev[U_m_arr], H_cap_m, floor_hom, n_iter=3, H_cap=H_cap_m)
            v_act_loc_h = np.zeros((6, N_B), dtype=np.float64)
            v_act_loc_bg = np.zeros((6, N_B), dtype=np.float64)
            for i, k in enumerate(keys_m):
                v_act_loc_h += H_loc_m[i] * np.outer(active[k]["pol6_pred"], active[k]["w_h"])
                v_act_loc_bg += H_loc_m[i] * np.outer(active[k]["pol6_pred"], active[k]["w_bg"])
            v6_res_h = np.maximum(v6_mix[:, :N_B] - v_act_loc_h - V_rev[None, :], 0.0)
            v6_res_bg = np.maximum(v6_mix[:, N_B:] - v_act_loc_bg - 0.5 * V_rev[None, :], 0.15 * v6_mix[:, N_B:])
            v6_mix_max = max(float(np.max(v6_mix[:, :N_B])), 1e-30)
            if float(np.max(v6_res_h)) >= 1e-3 * v6_mix_max:
                v6_res = np.concatenate([v6_res_h, v6_res_bg], axis=1)
                tot_rh = v6_res_h[0] + v6_res_h[1]
                tot_rb = v6_res_bg[0] + v6_res_bg[1]
                p_raw_res = np.full((N_KEYS, 12), -200.0, dtype=np.float64)
                tb_res = np.full((N_KEYS, 12), -20.0, dtype=np.float64)
                for ki_r in range(N_KEYS):
                    for hi_r in range(12):
                        bj = int(key_h_band[ki_r, hi_r])
                        if bj >= 0:
                            p_raw_res[ki_r, hi_r] = 10.0 * math.log10(max(float(tot_rh[bj]), 1e-30) / (2.0 * FS_REF * FS_REF))
                            tb_res[ki_r, hi_r] = 10.0 * math.log10(max(float(tot_rh[bj]), 1e-30) / max(float(tot_rb[bj]), 1e-30))
                S_res, _, fit_res = _call_s3a(
                    v6_res, p_raw_res, tb_res, ex_loc["f_peak_h1"], max(1, max_poly - len(active)),
                    ex_loc["h1_is_peak"], ex_loc["mod_band_db"], nf_loc, tsp_loc,
                    async_novelty=rem_res, async_sub_witness=None,
                )
                last_res_trig_f = t
                last_solve_f = t
                if fit_res is not None:
                    s_new_8: Set[int] = s_new_7b | {
                        kr for kr in S_res
                        if (kr in rem_res) and (kr not in active_pre_admit) and (kr not in just_closed)
                    }
                    parent_pool: Dict[int, Tuple[int, np.ndarray, int, float, float]] = dict(act_parent_info)
                    if fit_loc is not None:
                        for ks in S_solved:
                            if ks not in parent_pool:
                                pk_s = _norm_pol6(fit_loc["pol6_by_k"][ks]) if ks in fit_loc.get("pol6_by_k", {}) else np.full(6, 0.5)
                                _, _, _, _, ds, _ = _key_stats(t, ks)
                                parent_pool[ks] = (ks, pk_s, t, ds, _key_dispersion(V6_ema[t], key_h6[ks], floor_hom))
                    accepted_res: Set[int] = set()
                    union_ref = set(active.keys()) | set(S_solved)
                    for k_r in sorted(S_res):
                        if (k_r not in rem_res) or (k_r in active) or (k_r in just_closed):
                            continue
                        if len(active) >= max_poly:
                            break
                        ki_r = k_r - MIDI_LO
                        if float(np.max(p_raw_res[ki_r, :4])) < (p_mix_frame_max - 28.0):
                            continue
                        w_r, _, pol_r, _ = _build_note_template(k_r, fit_res, v6_res_h, cal, key_h6[k_r])
                        b1_r = h1_band[k_r]
                        g_pars = [parent_pool[ka] for ka in parent_pool if bool(bmask_guard[ka][b1_r]) or _is_harmonic_subset_r234(k_r, [ka])]
                        if g_pars and not _harm_guard_allows(
                            k_r, t, pol_r,
                            res_p_h1_map.get(k_r, float(tot_rh[b1_r])),
                            res_p_h1_pre3_map.get(k_r, 0.0),
                            res_r3_map.get(k_r, 0.0),
                            g_pars, is_am_map,
                        ):
                            continue
                        if _is_fifth_imd_ghost_against(k_r, union_ref | accepted_res, p_raw_mix, tb_mix, ex_loc["f_peak_h1"]):
                            continue
                        bnds_r = key_h6[k_r]
                        vl_r = float(np.sum(v6_res_h[0, bnds_r]))
                        vr_r = float(np.sum(v6_res_h[1, bnds_r]))
                        tot_r = vl_r + vr_r
                        hi_r = float(np.sum(v6_res_h[0, key_h_hi[k_r]] + v6_res_h[1, key_h_hi[k_r]]))
                        cd_k_r = float(np.mean(cd_norm[t, bnds_r]))
                        vr_ratio_r = float(np.sum(V_rev[bnds_r])) / max(float(np.sum(P_tot[t_ref_f, bnds_r])), floor_hom) if g4.use_r1_plate else 0.0
                        dop_r_w = _key_stats(t_ref_f, k_r)[4] if g4.use_r1_plate else 1.0
                        disp_r_w = _key_dispersion(V6_ema[t_ref_f], bnds_r, floor_hom) if g4.use_r1_plate else 0.0
                        fj_r = _local_fast_jump_db(k_r, t) if g4.use_r1_plate else 99.0
                        ph1_post_r = (float(np.mean(P_tot[t + 1 : t_post_end, b1_r])) if (t + 1 < t_post_end) else float(P_tot[t, b1_r])) if g4.use_r1_plate else 0.0
                        ph1_pre_r = (float(np.mean(P_tot[t_pre_lo:t, b1_r])) if (t > t_pre_lo) else 0.0) if g4.use_r1_plate else 0.0
                        shared_8 = any((ko != k_r) and bool(key_h_hi_set[k_r] & key_h6_set[ko]) for ko in s_new_8) if g4.use_r1_plate else False
                        if _wallach_echo_veto_g04s1(
                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],
                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,
                            use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_r, dop_n=dop_r_w, disp_n=disp_r_w,
                            fast_jump_db=fj_r, has_shared_other_new=shared_8,
                            p_h1_post=ph1_post_r, p_h1_pre=ph1_pre_r, diag_out=diag,
                        ):
                            continue
                        _admit_note(k_r, t, t_ref_f, t_next, fit_res, v6_res_h, len(S_res), False, use_res_snap=True, best_ch=res_best_ch.get(k_r, 0))
                        accepted_res.add(k_r)
                        _, _, _, _, dr_k, _ = _key_stats(t, k_r)
                        parent_pool[k_r] = (k_r, pol_r, t, dr_k, _key_dispersion(V6_ema[t], bnds_r, floor_hom))

        just_closed_prev = just_closed
        is_am_prev = is_am_map

    for k in list(active.keys()):
        _close_note(k, dur_s, T - 1)

    if g4.use_r3_swell and len(finished_events) >= 2:
        finished_events, n_bm = bridge_same_pitch_gaps_g04s1(
            finished_events, times, sf_tot, cd_norm, P_fast, key_h6, _norm_pol6,
        )
        diag["n_r3b_merges"] = int(n_bm)

    tracked = assign_tracks_s3b(finished_events)
    grid_100: Optional[np.ndarray] = None
    if return_frame_grid_100ms:
        n_100 = max(1, int(math.floor(dur_s / 0.10)))
        grid_100 = np.full((n_100, N_KEYS), -1.0, dtype=np.float64)
        for ev in tracked:
            ki = int(ev["pitch_midi"]) - MIDI_LO
            if 0 <= ki < N_KEYS:
                i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
                i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
                if i1 > i0:
                    grid_100[i0:i1, ki] = 1.0
    if return_diagnostics:
        return tracked, grid_100, diag
    return tracked, grid_100

class S3aProxyG04:
    """Proxy replacing ONLY `s3a.infer_frame_s3a` inside `track_notes_g04s1`."""

    def __init__(
        self,
        real_parents: Dict[str, Any],
        f3_cfg: Any,
        forward_async: bool = False,
        forward_sub_only: bool = False,
    ) -> None:
        self._real_s3a = real_parents["s3a"]
        self._g03_s2 = real_parents["g03_s2"]
        self._inf_parents = {
            "b1": real_parents["b1"],
            "s3a": real_parents["s3a"],
            "g03_s1": real_parents["g03_s1"],
        }
        self._f3_cfg = f3_cfg
        self._forward_nov = bool(forward_async and (not forward_sub_only))
        self._forward_sub = bool(forward_async or forward_sub_only)
        self._forward_async = bool(forward_async)
        self.diag: Dict[str, int] = {
            "n_calls": 0,
            "n_async_nov_dropped": 0,
            "n_async_sub_dropped": 0,
            "n_async_nov_forwarded": 0,
            "n_async_sub_forwarded": 0,
            "n_v6_proj_calls": 0,
            "n_v6_proj_bands": 0,
            "n_max_poly_overrides": 0,
            "min_max_poly_seen": 999,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_s3a, name)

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
        if async_novelty:
            if self._forward_nov:
                self.diag["n_async_nov_forwarded"] += 1
            else:
                self.diag["n_async_nov_dropped"] += 1
        if async_sub_witness:
            if self._forward_sub:
                self.diag["n_async_sub_forwarded"] += 1
            else:
                self.diag["n_async_sub_dropped"] += 1
        if max_poly is not None:
            mp = int(max_poly)
            if mp < self.diag["min_max_poly_seen"]:
                self.diag["min_max_poly_seen"] = mp
            if mp != int(self._f3_cfg.max_poly):
                self.diag["n_max_poly_overrides"] += 1
        else:
            mp = int(self._f3_cfg.max_poly)

        v6_p, n_proj = self._g03_s2.project_v6_stokes_cone(v6)
        if n_proj > 0:
            self.diag["n_v6_proj_calls"] += 1
            self.diag["n_v6_proj_bands"] += n_proj
        use_cfg = dataclasses.replace(self._f3_cfg, max_poly=max(1, mp))
        ts = 0.25 if t_span is None else float(t_span)
        return infer_frame_g04s1(
            v6_p, p_raw_db, tbcr_db, f_peak_h1, cal,
            cfg=use_cfg,
            h1_is_peak=h1_is_peak,
            mod_band_db=mod_band_db,
            n_frames=int(n_frames),
            t_span=ts,
            step1_cache=step1_cache,
            parents=self._inf_parents,
            return_meta=False,
            async_novelty=(async_novelty if self._forward_nov else None),
            async_sub_witness=(async_sub_witness if self._forward_sub else None),
        )


def run_g04s1_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    cfg: Optional[G04S1Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop `G04-S1` tracker with fresh per-arm `s3a_cache={}` and explicit `WINNER_S3B_CFG` + `F3_FRAME_CFG`."""
    par = parents or load_parents(verify_sha=True)
    c = cfg if cfg is not None else G04S1Config()
    assert (not c.use_r1_v2) or c.use_r1_plate, "use_r1_v2 requires use_r1_plate=True"
    g03_s2 = par["g03_s2"]
    g03_s2.assert_cal_compatible(cal, require_g03=True)

    s3b_cfg = g03_s2.make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=c.max_poly)
    f3_cfg = g03_s2.make_f3_frame_cfg(par["g03_s1"], max_poly=c.max_poly)
    proxy = S3aProxyG04(par, f3_cfg=f3_cfg, forward_async=c.use_r4_async, forward_sub_only=c.use_r4_sub_only)
    call_parents = {
        "b1": par["b1"],
        "s1b": par["s1b"],
        "s2b": par["s2b"],
        "s3a": proxy,
        "s3b": par["s3b"],
    }
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    ev_raw, grid_100, tr_diag = track_notes_g04s1(
        wav, bank, cal,
        cfg=s3b_cfg,
        return_frame_grid_100ms=bool(return_grid),
        parents=call_parents,
        fe_in=fe_in,
        fe10_in=fe10_in,
        s3a_cache=fresh_cache,
        return_diagnostics=True,
        g4_cfg=c,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "cfg": dataclasses.asdict(c),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    return events, grid_100, diag


def cluster_events_s2b(
    wav: np.ndarray,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    parents: Dict[str, Any],
    fe: Optional[Dict[str, Any]] = None,
    variants: Sequence[str] = ("D15",),
) -> Tuple[Dict[str, List[Dict[str, Any]]], float]:
    """Delegate directly to frozen `g03_s2_observer.cluster_events_s2b` with REAL parents."""
    return parents["g03_s2"].cluster_events_s2b(wav, events, bank, cal, parents, fe=fe, variants=variants)


# =============================================================================
# DETERMINISTIC SELF-TEST (`25` UNIT TESTS, `0` REAL AUDIO!)
# =============================================================================
def run_selftest() -> int:
    install_blind_guard("G04_S1_SELFTEST")
    assert __debug__, "Must NOT run with -O!"
    t0 = time.perf_counter()
    passed = 0

    def _ok(name: str, cond: bool, detail: Any = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"[SELFTEST FAIL] {name}: {detail}")
        passed += 1

    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=__file__)
    top = [
        type(n).__name__ for n in tree.body
        if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))
        and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
        and not (isinstance(n, ast.If) and "__name__" in ast.unparse(n.test))
    ]
    _ok("01_ast_top_expr_empty", top == [], top)
    _ok("02_no_private_literal", ("custodian" + "_private") not in src)
    bad_load = [
        ast.unparse(n) for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "load"
        and not any(kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in n.keywords)
    ]
    _ok("03_no_unsafe_np_load", bad_load == [], bad_load)

    blk = True
    for p in ("C:/tmp/" + "general_separator_bank", "C:/tmp/" + "custodian_" + "private", "C:/tmp/blind_v4"):
        try:
            os.listdir(p)
            blk = False
        except PermissionError:
            pass
    _ok("04_audit_hook_blocks", blk)

    shas = verify_frozen_shas()
    _ok("05_seven_frozen_shas", len(shas) == 7)

    par = load_parents(verify_sha=True)
    b1, s1b, g03_s2 = par["b1"], par["s1b"], par["g03_s2"]
    cos_d = b1._cos_dist
    norm_p = s1b._norm_pol6

    p_orig = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    p_rot = np.array([0.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    tap = {53: {"t_s": 0.15, "t_off_s": 1.77, "tot": 100.0, "hi_ratio": 0.10, "pol6": p_orig.copy(), "orig_ch": 0, "orig_lr": (100.0, 0.0), "w_h6": None, "h1_peak": 50.0}}
    dg: Dict[str, int] = {}
    v_i = _wallach_echo_veto_g04s1(53, 1.85, 0.6, 0.3, 0.0, 0.6, p_rot, None, 0.16, tap, 1e-6, cos_d, is_active_restrike=False, use_fp3=True, use_r1=True, vr_ratio_k=0.32, dop_n=0.71, disp_n=0.42, fast_jump_db=-1.0, diag_out=dg)
    _ok("06_r1b_i_vetoes_dp_ge_045", v_i and dg.get("n_r1b_i_vetoes") == 1, (v_i, dg))
    _ok("07_r1b_i_no_tot_overwrite", tap[53]["tot"] == 100.0 and tap[53]["h1_peak"] == 50.0 and tap[53]["t_off_s"] == 1.85, tap[53])
    v_i2 = _wallach_echo_veto_g04s1(53, 1.95, 2.0, 1.0, 0.0, 2.0, p_rot, None, 0.10, tap, 1e-6, cos_d, is_active_restrike=False, use_fp3=True, use_r1=True, vr_ratio_k=0.40, dop_n=0.70, fast_jump_db=0.5, diag_out=dg)
    _ok("08_r1b_i_second_beat_vetoed", v_i2, v_i2)
    v_fj = _wallach_echo_veto_g04s1(53, 2.05, 0.6, 0.3, 0.0, 0.6, p_rot, None, 0.16, tap, 1e-6, cos_d, is_active_restrike=False, use_fp3=True, use_r1=True, vr_ratio_k=0.32, dop_n=0.71, fast_jump_db=4.5, diag_out=dg)
    _ok("09_r1b_i_allows_fresh_jump", not v_fj, v_fj)
    tap2 = {57: {"t_s": 0.15, "t_off_s": 0.91, "tot": 100.0, "hi_ratio": 0.04, "pol6": p_orig.copy(), "orig_ch": 0, "orig_lr": (100.0, 0.0), "w_h6": None, "h1_peak": 50.0}}
    v_unrel = _wallach_echo_veto_g04s1(57, 0.95, 6.0, 3.0, 6.0, 0.0, p_orig, None, 0.32, tap2, 1e-6, cos_d, use_fp3=True, use_r1=True, vr_ratio_k=0.05, disp_n=0.33, has_shared_other_new=False, p_h1_post=3.0, p_h1_pre=3.0, diag_out=dg)
    v_dry = _wallach_echo_veto_g04s1(57, 0.95, 6.0, 3.0, 6.0, 0.0, p_orig, None, 0.32, tap2, 1e-6, cos_d, use_fp3=True, use_r1=True, vr_ratio_k=0.0, disp_n=0.01, has_shared_other_new=True, p_h1_post=3.0, p_h1_pre=3.0, diag_out=dg)
    v_sh = _wallach_echo_veto_g04s1(57, 0.95, 6.0, 3.0, 6.0, 0.0, p_orig, None, 0.32, tap2, 1e-6, cos_d, use_fp3=True, use_r1=True, vr_ratio_k=0.05, disp_n=0.33, has_shared_other_new=True, p_h1_post=3.0, p_h1_pre=3.0, diag_out=dg)
    _ok("10_r1b_ii_shared_vs_unrel_dry", (not v_unrel) and (not v_dry) and v_sh and dg.get("n_r1b_ii_vetoes") == 1, (v_unrel, v_dry, v_sh, dg))
    tap3 = {57: {"t_s": 0.15, "t_off_s": 0.91, "tot": 100.0, "hi_ratio": 0.04, "pol6": p_orig.copy(), "orig_ch": 0, "orig_lr": (100.0, 0.0), "w_h6": None, "h1_peak": 50.0}}
    v_off = _wallach_echo_veto_g04s1(57, 0.95, 6.0, 3.0, 6.0, 0.0, p_orig, None, 0.32, tap3, 1e-6, cos_d, use_fp3=True, use_r1=False, vr_ratio_k=0.05, disp_n=0.33, has_shared_other_new=True, p_h1_post=3.0, p_h1_pre=3.0)
    _ok("11_r1b_default_off_exact", not v_off)

    times_t = np.arange(50, dtype=np.float64) * 0.02 + 0.01
    sf_t = np.full(50, 0.05, dtype=np.float64)
    cd_t = np.full((50, 10), 0.05, dtype=np.float64)
    pf_t = np.full((50, 10), 10.0, dtype=np.float64)
    kh6_t = {60: [0, 1], 64: [2, 3]}
    p_l = norm_p(np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.5]))
    p_r = norm_p(np.array([0.0, 1.0, 0.5, 0.5, 0.5, 0.5]))
    evs_zero = [
        {"pitch_midi": 64, "onset_s": 0.10, "offset_s": 0.25, "_pol6": p_l, "_aspec": np.array([1.0, 0.0])},
        {"pitch_midi": 64, "onset_s": 0.25, "offset_s": 0.40, "_pol6": p_l, "_aspec": np.array([1.0, 0.0])},
    ]
    mz, nmz = bridge_same_pitch_gaps_g04s1(evs_zero, times_t, sf_t, cd_t, pf_t, kh6_t, norm_p)
    _ok("12_r3b_excludes_zero_gap", len(mz) == 2 and nmz == 0, (len(mz), nmz))
    evs_3 = [
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.30, "_pol6": p_l, "_aspec": np.array([1.0, 0.0])},
        {"pitch_midi": 60, "onset_s": 0.32, "offset_s": 0.42, "_pol6": p_r, "_aspec": np.array([0.0, 1.0])},
        {"pitch_midi": 60, "onset_s": 0.46, "offset_s": 0.56, "_pol6": p_l, "_aspec": np.array([1.0, 0.0])},
    ]
    m3, nm3 = bridge_same_pitch_gaps_g04s1(evs_3, times_t, sf_t, cd_t, pf_t, kh6_t, norm_p)
    _ok("13_r3b_chained_3slice_merge", len(m3) == 1 and nm3 == 2 and abs(m3[0]["onset_s"] - 0.10) < 1e-12 and abs(m3[0]["offset_s"] - 0.56) < 1e-12, (m3, nm3))
    _ok("14_r3b_dur_weighted_aspec", abs(float(np.sum(m3[0]["_aspec"])) - 1.0) < 1e-12 and m3[0]["_aspec"][0] > m3[0]["_aspec"][1], m3[0]["_aspec"])
    pf_dip = pf_t.copy(); pf_dip[15:18, :] = 0.5
    md, nmd = bridge_same_pitch_gaps_g04s1(evs_3[:2], times_t, sf_t, cd_t, pf_dip, kh6_t, norm_p)
    sf_hi = sf_t.copy(); sf_hi[15:18] = 0.35
    ms, nms = bridge_same_pitch_gaps_g04s1(evs_3[:2], times_t, sf_hi, cd_t, pf_t, kh6_t, norm_p)
    _ok("15_r3b_blocks_dip_and_flux", len(md) == 2 and nmd == 0 and len(ms) == 2 and nms == 0, (nmd, nms))

    _ok("16_d1_snapshot_in_code", "active_pre_admit = set(active.keys())" in src and "s_new_8: Set[int] = s_new_7b |" in src)
    act_pre = {42}; jc = {45}; s_sol = [42, 45, 50, 57, 62]; anov = {50, 57, 62}
    s7b = {ko for ko in s_sol if (ko not in act_pre) and (ko not in jc) and (ko in anov)}
    s8 = s7b | {kr for kr in [57] if (kr in {57}) and (kr not in act_pre) and (kr not in jc)}
    _ok("17_d1_step7b_and_step8_visibility", (50 in s7b) and (62 in s8) and (42 not in s7b) and (45 not in s7b), (s7b, s8))
    code_only = src[:src.index("def run_selftest")]
    _ok(
        "18_d2_dual_site_init",
        code_only.count('"pol6_init":') == 2
        and code_only.count('"p_tot_admit":') == 2
        and code_only.count('"P_h1_prev":') == 2
        and code_only.count('"disp_min":') == 2
        and code_only.count('"disp_prev":') == 2,
        (code_only.count('"pol6_init":'), code_only.count('"p_tot_admit":'), code_only.count('"P_h1_prev":'), code_only.count('"disp_min":'), code_only.count('"disp_prev":')),
    )

    s3a, g03_s1 = par["s3a"], par["g03_s1"]
    bank48 = s3a.MultiResParsevalBankS3(48000)
    cal48 = g03_s1.calibrate_g03s1_zero_shot(bank48, parents={"b1": b1, "s3a": s3a})
    sr = 48000

    def _mk_note(k: int, dur: float, pan: float = 0.0, db: float = -20.0) -> np.ndarray:
        tt = np.arange(int(dur * sr), dtype=np.float64) / sr
        f0 = 440.0 * (2.0 ** ((k - 69.0) / 12.0))
        m = np.zeros_like(tt)
        for h in range(1, 10):
            if h * f0 < 20000:
                m += (1.0 / h) * np.sin(2.0 * math.pi * h * f0 * tt + 0.25 * h)
        m *= (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.6)
        m *= (10.0 ** (db / 20.0)) * 8388608.0 / max(math.sqrt(float(np.mean(m * m))), 1e-18)
        ang = (pan + 1.0) * 0.25 * math.pi
        return np.stack([m * math.cos(ang), m * math.sin(ang)], axis=1)

    w_test = np.zeros((int(1.4 * sr), 2), dtype=np.float64)
    w_test[int(0.10 * sr):int(0.60 * sr)] += _mk_note(48, 0.50, -0.3)
    w_test[int(0.25 * sr):int(0.90 * sr)] += _mk_note(60, 0.65, 0.3, -24.0)
    for i_r in range(5):
        s0 = int((0.15 + i_r * 0.155) * sr)
        n64 = _mk_note(64, 0.10, 0.0, -18.0)
        w_test[s0:s0 + len(n64)] += n64

    ev_ref, g_ref, _ = g03_s2.run_g03s2_track(w_test, bank48, cal48, cfg=g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False), parents=par, return_grid=True)
    ev_s0, g_s0, _ = run_g04s1_track(w_test, bank48, cal48, cfg=G04S1Config(), parents=par, return_grid=True)
    _ok("19_s1_0_exact_event_parity", ev_s0 == ev_ref, (ev_s0, ev_ref))
    _ok("20_s1_0_exact_grid_parity", g_s0 is not None and g_ref is not None and float(np.max(np.abs(g_s0 - g_ref))) == 0.0)

    ex = bank48.extract(w_test, centers_samp=np.array([int(x * sr) for x in (0.30, 0.35, 0.40)], dtype=np.int64))
    f3c = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
    S_r, sc_r, _ = g03_s1.infer_frame_g03s1(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, cfg=f3c, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents={"b1": b1, "s3a": s3a})
    S_g, sc_g, _ = infer_frame_g04s1(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, cfg=f3c, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents={"b1": b1, "s3a": s3a, "g03_s1": g03_s1}, async_novelty=set(), async_sub_witness=None)
    _ok("21_r4_empty_async_exact_parity", S_r == S_g and float(np.max(np.abs(sc_r - sc_g))) == 0.0)

    cfg_all = G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, use_r2b_ii_anov=True, use_r3_swell=True, r3a_rise_fac=1.05, use_r4_async=True)
    ev_a1, g_a1, dg_a1 = run_g04s1_track(w_test, bank48, cal48, cfg=cfg_all, parents=par, return_grid=True)
    _ok("22_s1_all_runs_and_no_overlap", len(ev_a1) > 0 and all(ev_a1[i]["offset_s"] > ev_a1[i]["onset_s"] for i in range(len(ev_a1))))

    ev_a05, _, _ = run_g04s1_track(w_test * 0.5, bank48, cal48, cfg=cfg_all, parents=par, return_grid=False)
    ev_a2, _, _ = run_g04s1_track(w_test * 2.0, bank48, cal48, cfg=cfg_all, parents=par, return_grid=False)
    ev_a100, _, _ = run_g04s1_track(w_test * 100.0, bank48, cal48, cfg=cfg_all, parents=par, return_grid=False)
    _ok("23_deg0_gain_inv_05x_2x", ev_a05 == ev_a1 and ev_a2 == ev_a1, (len(ev_a05), len(ev_a1), len(ev_a2)))
    _ok("24_deg0_gain_inv_100x", ev_a100 == ev_a1, (len(ev_a100), len(ev_a1)))

    ev_sil, _, dg_sil = run_g04s1_track(np.zeros((sr, 2), dtype=np.float64), bank48, cal48, cfg=cfg_all, parents=par, return_grid=False)
    fresh_sent = S3aProxyG04(par, f3_cfg=f3c, forward_async=True).diag["min_max_poly_seen"]
    exp_sil_mp = 999 if dg_sil["proxy"]["n_calls"] == 0 else 8
    _ok("25_silence_and_min_poly_sentinel", ev_sil == [] and fresh_sent == 999 and dg_sil["proxy"]["min_max_poly_seen"] == exp_sil_mp and dg_a1["proxy"]["n_async_nov_dropped"] == 0 and dg_a1["proxy"]["n_async_nov_forwarded"] >= 1, (ev_sil, fresh_sent, dg_sil["proxy"], dg_a1["proxy"]))

    # 26. Non-empty async branch executes cleanly & preserves determinism + finite scores
    S_as1, sc_as1, _ = infer_frame_g04s1(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, cfg=f3c, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents={"b1": b1, "s3a": s3a, "g03_s1": g03_s1}, async_novelty={60}, async_sub_witness={60})
    S_as2, sc_as2, _ = infer_frame_g04s1(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, cfg=f3c, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents={"b1": b1, "s3a": s3a, "g03_s1": g03_s1}, async_novelty={60}, async_sub_witness={60})
    _ok("26_r4_nonempty_async_det_finite", S_as1 == S_as2 and bool(np.all(np.isfinite(sc_as1))) and float(np.max(np.abs(sc_as1 - sc_as2))) == 0.0, (S_as1, S_as2))

    # 27. R2b-i (`sf_key`) permanently retired
    _ok("27_r2b_i_retired", ("use_r2b_starve" not in code_only) and dg_a1["tracker"]["n_r2b_pk_sf_cands"] == 0, dg_a1["tracker"]["n_r2b_pk_sf_cands"])

    # 28. R1b(i) v2 two-branch decaying-tail veto (`0.08 * pk` strictly when `fast_jump_db < 0.0`; `prev["tot"]` unchanged)
    def _cd(a: np.ndarray, b: np.ndarray) -> float:
        return 1.0 - float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-18))
    p_ref = np.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0])
    lt_1 = {58: {"t_s": 0.33, "t_off_s": 1.01, "tot": 100.0, "hi_ratio": 0.1, "pol6": p_ref.copy(), "h1_peak": 50.0}}
    lt_2 = {58: dict(lt_1[58])}
    lt_3 = {58: dict(lt_1[58])}
    v_v1 = _wallach_echo_veto_g04s1(58, 1.49, 6.0, 1.0, 3.0, 3.0, p_ref, np.ones(6), 0.20, lt_1, 1e-9, _cd, use_r1=True, use_r1_v2=False, vr_ratio_k=0.35, dop_n=0.60, fast_jump_db=-3.0)
    dg_v2: Dict[str, Any] = {}
    v_v2_dec = _wallach_echo_veto_g04s1(58, 1.49, 6.0, 1.0, 3.0, 3.0, p_ref, np.ones(6), 0.20, lt_2, 1e-9, _cd, use_r1=True, use_r1_v2=True, vr_ratio_k=0.35, dop_n=0.60, fast_jump_db=-3.0, diag_out=dg_v2)
    v_v2_ris = _wallach_echo_veto_g04s1(58, 1.49, 6.0, 1.0, 3.0, 3.0, p_ref, np.ones(6), 0.20, lt_3, 1e-9, _cd, use_r1=True, use_r1_v2=True, vr_ratio_k=0.35, dop_n=0.60, fast_jump_db=0.5)
    _ok("28_r1b_i_v2_two_branch", (not v_v1) and v_v2_dec and (not v_v2_ris) and lt_2[58]["tot"] == 100.0 and dg_v2.get("n_r1b_i_vetoes") == 1, (v_v1, v_v2_dec, v_v2_ris, lt_2[58]["tot"], dg_v2))

    # 29. R1a v2 `disp_min` 2-frame smoothed anti-ratchet guard (ignores 1-frame dip; drops on 2-frame sustain; ignores gated frames)
    dmin = 0.16; dprev = 0.16
    for dn, age, hr, iam, cdv in [(0.00, 3, -2.0, False, 0.05), (0.16, 4, -2.0, False, 0.05), (0.01, 5, -12.0, False, 0.05), (0.01, 6, -12.0, False, 0.05), (0.01, 7, -2.0, True, 0.05), (0.01, 8, -2.0, False, 0.25)]:
        d2f = max(dn, dprev); dprev = dn
        if age >= 2 and hr > -10.0 and (not iam) and cdv < 0.20 and d2f < dmin:
            dmin = d2f
    dmin_after_dip = dmin
    dprev = 0.16
    for dn in (0.03, 0.03):
        d2f = max(dn, dprev); dprev = dn
        if d2f < dmin:
            dmin = d2f
    _ok("29_r1a_v2_disp_min_2f_guard", dmin_after_dip == 0.16 and dmin == 0.03 and 'disp_ref_r1 = float(st["disp_min"]) if g4.use_r1_v2 else float(st["disp_on"])' in code_only, (dmin_after_dip, dmin))

    # 30. R3a v2 `r3a_rise_fac = 1.05` runs deterministically & gain-invariantly
    cfg_r3 = G04S1Config(use_r3_swell=True, r3a_rise_fac=1.05)
    ev_r3a, _, _ = run_g04s1_track(w_test * 0.5, bank48, cal48, cfg=cfg_r3, parents=par, return_grid=False)
    ev_r3b, _, _ = run_g04s1_track(w_test * 2.0, bank48, cal48, cfg=cfg_r3, parents=par, return_grid=False)
    _ok("30_r3a_v2_rise_fac_105_inv", ev_r3a == ev_r3b and 'float(g4.r3a_rise_fac)' in code_only, (len(ev_r3a), len(ev_r3b)))

    # 31. R4_sub_only forwards `async_sub_witness` ONLY, drops `async_novelty`, and matches direct `infer_frame_g04s1`
    prx_sub = S3aProxyG04(par, f3_cfg=f3c, forward_async=False, forward_sub_only=True)
    S_ps, sc_ps, _ = prx_sub.infer_frame_s3a(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], async_novelty={60, 67}, async_sub_witness={60})
    S_dr, sc_dr, _ = infer_frame_g04s1(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), ex["f_peak_h1"], cal48, cfg=f3c, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"], parents={"b1": b1, "s3a": s3a, "g03_s1": g03_s1}, async_novelty=None, async_sub_witness={60})
    _ok("31_r4_sub_only_proxy_and_parity", S_ps == S_dr and float(np.max(np.abs(sc_ps - sc_dr))) == 0.0 and prx_sub.diag["n_async_nov_dropped"] == 1 and prx_sub.diag["n_async_nov_forwarded"] == 0 and prx_sub.diag["n_async_sub_forwarded"] == 1, prx_sub.diag)

    # 32. Full S1b combo (`core_123_2bii_r4sub`) exact degree-0 gain invariance (`0.5x == 1.0x == 2.0x`)
    cfg_s1b = G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, use_r2b_ii_anov=True, use_r3_swell=True, r3a_rise_fac=1.05, use_r4_sub_only=True)
    e_s05, _, _ = run_g04s1_track(w_test * 0.5, bank48, cal48, cfg=cfg_s1b, parents=par, return_grid=False)
    e_s10, _, dg_s10 = run_g04s1_track(w_test, bank48, cal48, cfg=cfg_s1b, parents=par, return_grid=False)
    e_s20, _, _ = run_g04s1_track(w_test * 2.0, bank48, cal48, cfg=cfg_s1b, parents=par, return_grid=False)
    _ok("32_s1b_combo_deg0_gain_inv", e_s05 == e_s10 == e_s20 and dg_s10["tracker"]["n_r2b_pk_sf_cands"] == 0, (len(e_s05), len(e_s10), len(e_s20)))

    # 33. All 7 frozen SHAs still untouched post-selftest
    _ok("33_seven_frozen_shas_post", verify_frozen_shas() == shas)

    wall = time.perf_counter() - t0
    print(f"[G04_S1 SELFTEST] PASS {passed}/33 in {wall:.2f}s | S1b-ALL ev={len(ev_a1)} diag={dg_a1['tracker']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="G04-S1 S3b-v2 observer module.")
    ap.add_argument("--selftest", action="store_true", help="Run 25 deterministic zero-real-audio unit tests.")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print("Use --selftest to verify g04_s1_observer.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
