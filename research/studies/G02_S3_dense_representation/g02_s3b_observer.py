#!/usr/bin/env python3
"""`G02-S3b` Dual-Clock `10 ms` Onset-Anchored Residual Tracker + Frozen `S2b` Integration (`R71-Branch-G`).

GOVERNANCE & ENTRY 050 (`#355–#360`, v2) BINDING GUARDRAILS:
1. Imports untouched frozen `B1` (`8a042700...`), archived `S1b` (`c659c0b3...`), frozen `S2b` (`cc7f49fa...`),
   and Entry 049 auto-frozen `S3a` (`4fcab754...`, `C1_v2`, `0` bytes changed) lazily via `load_parents()`
   with explicit runtime SHA-256 verification. Zero file reads and zero top-level function calls at import time!
2. ZERO real audio enrolled (`0` reads of `AB-Lab` or `general_separator_bank`); `0` `blind_v2` queries.
3. `install_blind_guard()` is invoked strictly inside `run_selftest()` and `main()` (`AST top_calls == []`).
   `FORBIDDEN_SUBSTRINGS` includes `"composition.json"`; all `np.load` calls use `allow_pickle=False`.
4. Implements the exact Entry 049/050 reconciled 1-factor modular ladder:
   - `S3b-0`: Honest `(n_frames, t_span, cfg)` propagation at all `3` `infer_frame_s3a` call sites
     (`L1438` checkpoint, `L1486` full-mix, `L1579` residual) + `obs.build_parametric_88key_basis_s3` (`A_k_T`).
   - `S3b-1`: Auxiliary `10 ms`-hop stereo STFT (`short = 46 ms` + `mid = 140 ms`; `sub/low` stay `20 ms`),
     separate peak-frame `floor_10_sh`/`floor_10_mid`, extended peak lookahead `W_pk` (fixes `110 ms` swell
     truncation), `s50` (`sqrt(P)` 50% amplitude crossing), `rt20-80 <= 30 ms (short) / 55 ms (mid)`,
     `bmask_guard -> key_h10` exclusion fallback, `[-0.120, +0.020]` `occ_window`, `0.020 s` co-onset window,
     immutable `admit_f` in `L1196/L1356/L757`, bounded restrike backtrack before `_close_note`, exact `R0`
     scale invariance and `L <-> R` symmetry on the `10 ms` anchor operator.
   - `S3b-2`: Rolled-chord lockout release (`L912–916`) using `key_h10[ka]` (NOT `bmask_guard`), `t - 1` `dV_ring`
     reference (`>= +4.0 dB`), same-resolution `>= 950 Hz` (`short`) differential `CDOD` excluding harmonics of
     recently admitted notes (`admit_f >= t - 2`), `cd_h1 >= 0.25` restricted to `k >= 83` (`>= 950 Hz`).
   - `S3b-3a`: `F-P1` (`R0_06` skip `is_am` in `_check_octave_stagger`), `F-P2` (`R0_04` all-`bnds` admission-peak
     `p_fast_band_peak`/`p_tot_band_peak`, skip AM append on `am_b` expansion, `h_rel_db > -14.0`, `dir_ratio` inside
     `L1236`), `F-P3` (`A5_18` triangle-inequality amplitude Wallach, `cd_k < 0.20`, `cur_hi_ratio <= 1.00`, no
     `prev["tot"] = post_tot` overwrite on veto), `F-P4` (`Step 7a` solve -> `Step 5B` restrike with solved
     `entering_all` -> `Step 7b` admit skipping `just_restruck` & `stag_d` octaves of `just_restruck`).
   - `S3b-3b`: `F-P5` (low-register `k <= 42` `P_fast` release assist when `not free_sh`, `age_admit >= 4`,
     `drop_40 <= -2.0 dB` on `h_rel_db`, neighbor-close skip `|kc - k| <= 4` st or `|Δf| <= 45 Hz`).
   - `F1`: Single 5-way integration check `{D15, d14, ild_blend, d14+ild_blend, adm}` on untouched frozen `S2b`.
"""
from __future__ import annotations

import argparse
import ast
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

ROOT_STR = r"<DOT_WORKSPACE>"
BRANCH_REL = ("R71-Branch-G", "branch")

B1_REL = ("studies", "G01_S3_unified_tracker", "g01_s3_observer.py")
S1B_REL = ("studies", "G02_S1_residual_tracker", "g02_s1_observer.py")
S2B_REL = ("studies", "G02_S2_track_clustering", "g02_s2_clusterer.py")
S3A_REL = ("studies", "G02_S3_dense_representation", "g02_s3_observer.py")

B1_EXPECTED_SHA = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"
S1B_EXPECTED_SHA = "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"
S2B_EXPECTED_SHA = "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2"
S3A_EXPECTED_SHA = "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7"

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

_AUDIT_INSTALLED = False
_PARENTS_CACHE: Optional[Dict[str, Any]] = None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard() -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in (
            "open", "os.listdir", "os.scandir", "os.stat",
            "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
        ):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[G02-S3B AUDIT GUARD] Blocked {event} on forbidden path: {s}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


def _branch_root() -> Path:
    return Path(ROOT_STR).joinpath(*BRANCH_REL)


def _load_mod_checked(mod_name: str, path: Path, expected_sha: str, verify_sha: bool) -> Any:
    if verify_sha:
        got = sha256_file(path)
        if got != expected_sha:
            raise AssertionError(f"[G02-S3B] SHA mismatch for {path.name}: {got} != {expected_sha}")
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_parents(verify_sha: bool = True) -> Dict[str, Any]:
    """Lazily load & SHA-verify untouched frozen `B1`, `S1b`, `S2b`, `S3a` modules."""
    global _PARENTS_CACHE
    br = _branch_root()
    if _PARENTS_CACHE is not None:
        if verify_sha:
            for rel, exp in (
                (B1_REL, B1_EXPECTED_SHA),
                (S1B_REL, S1B_EXPECTED_SHA),
                (S2B_REL, S2B_EXPECTED_SHA),
                (S3A_REL, S3A_EXPECTED_SHA),
            ):
                p = br.joinpath(*rel)
                got = sha256_file(p)
                if got != exp:
                    raise AssertionError(f"[G02-S3B] SHA drift on {p.name}: {got} != {exp}")
        return _PARENTS_CACHE

    # Pre-register both module names used by `S1b` and `S3a` so B1 loads only once
    b1_path = br.joinpath(*B1_REL)
    b1 = _load_mod_checked("g01_s3_frozen_b1", b1_path, B1_EXPECTED_SHA, verify_sha)
    sys.modules.setdefault("g01_s3_observer_frozen_b1", b1)
    s1b = _load_mod_checked("g02_s1_observer_archived", br.joinpath(*S1B_REL), S1B_EXPECTED_SHA, verify_sha)
    s2b = _load_mod_checked("g02_s2_clusterer_frozen", br.joinpath(*S2B_REL), S2B_EXPECTED_SHA, verify_sha)
    s3a = _load_mod_checked("g02_s3_observer_frozen", br.joinpath(*S3A_REL), S3A_EXPECTED_SHA, verify_sha)
    _PARENTS_CACHE = {"b1": b1, "s1b": s1b, "s2b": s2b, "s3a": s3a}
    return _PARENTS_CACHE


def build_calibrations(parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build exact Entry 050 calibrations (`48k`, `44.1k G02`, `44.1k G01` with `A_k_T` rebuilt!)."""
    par = parents or load_parents(verify_sha=True)
    s3a = par["s3a"]
    bank48 = s3a.MultiResParsevalBankS3(48000)
    cal48 = s3a.calibrate_g02s3_zero_shot(bank48)
    bank441 = s3a.MultiResParsevalBankS3(44100)
    cal441 = s3a.calibrate_g02s3_zero_shot(bank441)
    # Use `s3a.build_parametric_88key_basis_s3` (rebuilds `A_k_T` for `bank441`!)
    cal441_g01 = {**cal48, **s3a.build_parametric_88key_basis_s3(bank441)}
    assert "A_k_T" in cal441_g01 and len(cal441_g01["A_k_T"]) == N_KEYS
    return {
        "bank48": bank48,
        "cal48": cal48,
        "bank441": bank441,
        "cal441": cal441,
        "cal441_g01": cal441_g01,
    }


@dataclass(frozen=True)
class S3bConfig:
    """Explicit 1-factor modular switches for `G02-S3b` (`S3b-0 -> S3b-1 -> S3b-2 -> S3b-3a -> S3b-3b`)."""
    use_s3a_c1: bool = True     # Frozen Entry 049 `C1_v2` (False = `C0` / `B1` fallback)
    use_s3b1_anchor: bool = False   # `S3b-1`: 10 ms stereo `short+mid` `s50` onset anchor + immutable `admit_f`
    use_s3b2_lockout: bool = False  # `S3b-2`: rolled-chord `L912` lockout release (`key_h10`, `t-1` ref, `short` CDOD)
    use_fp1_trem_oct: bool = False  # `S3b-3a`: skip `is_am` parent in `_check_octave_stagger`
    use_fp2_am_hall: bool = False   # `S3b-3a`: all-`bnds` peak init, `am_b` expansion skip, `dir_ratio` in `L1236`
    use_fp3_wallach: bool = False   # `S3b-3a`: triangle-inequality amplitude Wallach, `cd_k < 0.20`, no overwrite
    use_fp4_order: bool = False     # `S3b-3a`: `Step 7a -> Step 5B -> Step 7b` solved `entering_all` + `cd_hi>=0.28`
    use_fp5_bass_rel: bool = False  # `S3b-3b`: `k <= 42` `P_fast` release assist when `not free_sh`
    max_poly: int = 8
    f1_variant: str = "D15"     # One of: D15, d14, ild_blend, d14+ild_blend, adm


DEFAULT_S3B_CFG = S3bConfig(
    use_s3a_c1=True,
    use_s3b1_anchor=True,
    use_s3b2_lockout=True,
    use_fp1_trem_oct=True,
    use_fp2_am_hall=True,
    use_fp3_wallach=True,
    use_fp4_order=True,
    use_fp5_bass_rel=True,
    max_poly=8,
    f1_variant="D15",
)


def compute_window_span(c_pts: np.ndarray, sr: int) -> Tuple[int, float]:
    """Exact `(n_frames, t_span)` from `centers_samp` (`t_span == 0.0` for `<= 1` frame)."""
    arr = np.asarray(c_pts, dtype=np.int64).ravel()
    n_f = max(1, int(arr.size))
    if arr.size < 2:
        return n_f, 0.0
    span = float(int(np.max(arr)) - int(np.min(arr))) / float(sr)
    return n_f, max(0.0, span)


# =============================================================================
# 1. `S3b-1` AUXILIARY `10 ms`-HOP STEREO `short + mid` FRONT-END & `s50` ANCHOR
# =============================================================================
def extract_10ms_stereo_front_end(
    bank: Any,
    wav: np.ndarray,
    bloch6_fn: Any,
    n_b: int,
    hop_s: float = 0.010,
) -> Dict[str, Any]:
    """Compute `10 ms`-hop stereo Parseval band power on `short (46 ms)` & `mid (140 ms)` (`sub/low` stay `20 ms`)."""
    hop_samp = max(1, int(round(hop_s * float(bank.sr))))
    n_samp = int(len(wav))
    n_10 = max(1, int(math.floor(n_samp / float(hop_samp))))
    centers_10 = np.minimum(np.arange(n_10, dtype=np.int64) * hop_samp + hop_samp // 2, max(0, n_samp - 1))
    times_10 = centers_10.astype(np.float64) / float(bank.sr)

    out_p: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for rname in ("short", "mid"):
        idx = bank.res_idx[rname]
        pL = np.zeros((n_10, n_b), dtype=np.float64)
        pR = np.zeros((n_10, n_b), dtype=np.float64)
        if idx.size > 0:
            Mh = bank.Mh[rname]
            for s0 in range(0, n_10, 256):
                s1 = min(n_10, s0 + 256)
                zL, zR, sc = bank._frame_stft_batch(wav, centers_10[s0:s1], rname)
                P6 = bloch6_fn(zL, zR, sc)  # (6, T, nbins)
                pL[s0:s1, idx] = P6[0] @ Mh.T
                pR[s0:s1, idx] = P6[1] @ Mh.T
            # Peak-frame per-resolution floor (silence-invariant, degree-+2 homogeneous!)
            pm_idx = 0.5 * (pL[:, idx] + pR[:, idx])
            pk_mean = max(float(np.max(np.mean(pm_idx, axis=1))), 1e-30)
            fl_res = 1e-6 * pk_mean
        else:
            fl_res = 1e-36
        out_p[rname] = (pL, pR, fl_res)

    return {
        "hop_s": float(hop_samp) / float(bank.sr),
        "n_10": n_10,
        "times_10": times_10,
        "P10_sh_L": out_p["short"][0],
        "P10_sh_R": out_p["short"][1],
        "floor_10_sh": out_p["short"][2],
        "P10_mid_L": out_p["mid"][0],
        "P10_mid_R": out_p["mid"][1],
        "floor_10_mid": out_p["mid"][2],
    }


def _select_sym_channel_curve(
    pL: np.ndarray,
    pR: np.ndarray,
    bands: Sequence[int],
    pl_pol: float,
    pr_pol: float,
    fl_pol: float,
) -> np.ndarray:
    """Strictly `L <-> R`-equivariant channel selector (`L+R` unless `|ILD| >= 0.40` & non-tied)."""
    tot = pl_pol + pr_pol
    diff = pl_pol - pr_pol
    if tot > fl_pol and abs(diff) > 1e-12 * tot and (abs(diff) / (tot + fl_pol)) >= 0.40:
        if diff > 0.0:
            return np.sum(pL[:, bands], axis=1)
        return np.sum(pR[:, bands], axis=1)
    return 0.5 * (np.sum(pL[:, bands], axis=1) + np.sum(pR[:, bands], axis=1))


def estimate_s50_from_amp_curve(
    times_10: np.ndarray,
    amp: np.ndarray,
    t_det: float,
    w_lo: float,
    w_hi: float,
    w0_lo: float,
    wpk_hi: float,
    hard_right_s: float,
    floor_p: float,
    rt_max_s: float,
) -> Optional[float]:
    """Pure, degree-0, baseline-subtracted `s50` crossing with extended `W_pk` lookahead & `rt20-80` crisp gate.

    Returns `tau_50` clamped to `[w_lo, w_hi]` when crisp and well-peaked, or `None` when swell / flat / tail.
    """
    n = int(times_10.size)
    if n == 0 or wpk_hi <= w_lo:
        return None
    i_w0 = int(np.searchsorted(times_10, w0_lo, side="left"))
    i_wlo = int(np.searchsorted(times_10, w_lo, side="left"))
    i_wpk_hi = int(np.searchsorted(times_10, wpk_hi, side="right")) - 1
    i_w0 = max(0, min(i_w0, n - 1))
    i_wlo = max(0, min(i_wlo, n - 1))
    i_wpk_hi = max(0, min(i_wpk_hi, n - 1))
    if i_wpk_hi <= i_wlo:
        return None

    seg_pk = amp[i_wlo : i_wpk_hi + 1]
    rel_pk = int(np.argmax(seg_pk))
    i_pk = i_wlo + rel_pk
    a_pk = float(amp[i_pk])
    t_pk = float(times_10[i_pk])

    # Falling-tail guard: peak stuck at left edge of search window
    if t_pk <= w_lo + 0.010 - 1e-9:
        return None
    # Still-rising swell guard at right edge of extended `W_pk`
    if (wpk_hi < hard_right_s - 1e-6) and (t_pk >= wpk_hi - 0.010 - 1e-9) and (float(amp[i_wpk_hi]) >= 0.98 * a_pk):
        return None

    # Baseline in `W_0 = [w0_lo, min(t_pk, t_det)]`
    w0_hi_t = min(t_pk, t_det)
    i_w0_hi = int(np.searchsorted(times_10, w0_hi_t, side="right")) - 1
    i_w0_hi = max(i_w0, min(i_w0_hi, i_pk))
    seg_base = amp[i_w0 : i_w0_hi + 1]
    if seg_base.size == 0:
        return None
    i_base = i_w0 + int(np.argmin(seg_base))
    a_0 = float(amp[i_base])

    if (a_pk - a_0) <= math.sqrt(max(10.0 * floor_p, 1e-36)):
        return None
    if a_pk < 1.50 * max(a_0, 1e-30):
        return None
    if i_pk <= i_base:
        return None

    # Search normalized amplitude `u(tau)` across `[min(i_w0, i_base)..i_pk]` (`W_0 U W`)
    i_srch0 = min(i_w0, i_base)
    span_a = a_pk - a_0
    u = (amp[i_srch0 : i_pk + 1] - a_0) / span_a
    ts = times_10[i_srch0 : i_pk + 1]

    # Last index strictly `< 0.20` before peak
    idx_lt20 = np.flatnonzero(u < 0.20)
    if idx_lt20.size == 0:
        return None
    j20 = int(idx_lt20[-1])
    if j20 >= int(u.size) - 1:
        return None

    def _interp_cross(j_start: int, level: float) -> Optional[Tuple[int, float]]:
        for j in range(j_start, int(u.size) - 1):
            u0 = float(u[j])
            u1 = float(u[j + 1])
            if u0 < level <= u1:
                frac = (level - u0) / max(u1 - u0, 1e-12)
                return j, float(ts[j]) + frac * float(ts[j + 1] - ts[j])
            if u0 >= level:
                return j, float(ts[j])
        if float(u[-1]) >= level:
            return int(u.size) - 1, float(ts[-1])
        return None

    c20 = _interp_cross(j20, 0.20)
    if c20 is None:
        return None
    j_after20, tau_20 = c20
    c50 = _interp_cross(j_after20, 0.50)
    if c50 is None:
        return None
    j_after50, tau_50 = c50
    c80 = _interp_cross(j_after50, 0.80)
    if c80 is None:
        return None
    _, tau_80 = c80

    rt_20_80 = tau_80 - tau_20
    if rt_20_80 > rt_max_s + 1e-9:
        return None
    return float(min(max(tau_50, w_lo), w_hi))


def anchor_onset_10ms(
    k_new: int,
    t_det: float,
    t_next_s: float,
    dur_s: float,
    pol_unit: np.ndarray,
    w_h: np.ndarray,
    fe10: Dict[str, Any],
    key_h10: Dict[int, List[int]],
    key_h6: Dict[int, List[int]],
    res_idx_short_set: Set[int],
    res_idx_mid_set: Set[int],
    bmask_guard: Dict[int, np.ndarray],
    active: Dict[int, Dict[str, Any]],
    finished_events: Sequence[Dict[str, Any]],
    fl2: float,
    w_lo: float,
    w_hi: float,
    w0_lo: float,
    is_restrike: bool = False,
) -> float:
    """Select exclusive `short` or `mid` bands, compute symmetric stereo amplitude curve, and return anchored `on_s`."""
    # Pre-existing partners (`onset_s < t_det - 0.020 s`, co-onset window = 1 hop = 20 ms!)
    def _gather_occ(win_lo: float, win_hi: float) -> Set[int]:
        occ: Set[int] = set()
        for ka, st_a in active.items():
            if ka == k_new:
                continue
            on_a = float(st_a["onset_s"])
            if on_a < t_det - 0.020 - 1e-9:
                occ.add(ka)
        # Recently closed notes overlapping `[win_lo, win_hi]` (scan from tail for speed)
        for ev in reversed(finished_events):
            off_e = float(ev["offset_s"])
            if off_e < win_lo - 1e-9:
                if off_e < t_det - 0.500:
                    break
                continue
            ke = int(ev["pitch_midi"])
            on_e = float(ev["onset_s"])
            if ke != k_new and on_e < t_det - 0.020 - 1e-9 and on_e <= win_hi + 1e-9:
                occ.add(ke)
        return occ

    occ_wide = _gather_occ(w0_lo, t_det + 0.020)
    occ_narrow = _gather_occ(t_det - 0.060, t_det + 0.020)

    h10_k = key_h10[k_new]
    bk_sh = [b for b in h10_k if b in res_idx_short_set]
    bk_mid = [b for b in h10_k if b in res_idx_mid_set]

    def _excl_bands(bk: List[int], occ: Set[int], use_bmg: bool) -> List[int]:
        if not bk:
            return []
        if not occ:
            return list(bk)
        if use_bmg:
            out_b = []
            for b in bk:
                if not any(bool(bmask_guard[ka][b]) for ka in occ):
                    out_b.append(b)
            return out_b
        occ_h10 = {bb for ka in occ for bb in key_h10[ka]}
        return [b for b in bk if b not in occ_h10]

    chosen_res: Optional[str] = None
    chosen_bands: List[int] = []
    w_tot = max(float(np.sum(w_h)), 1e-30)

    # Tier 1: `bmask_guard` exclusion (wide, then narrow); Tier 2: `key_h10` exclusion fallback (`#357/#358/#360`)
    for use_bmg in (True, False):
        for occ_s in (occ_wide, occ_narrow):
            b_sh = _excl_bands(bk_sh, occ_s, use_bmg)
            b_md = _excl_bands(bk_mid, occ_s, use_bmg)
            if len(b_sh) >= 2 or (len(b_sh) >= 1 and float(np.sum(w_h[b_sh])) >= 0.10 * w_tot):
                chosen_res, chosen_bands = "short", b_sh
                break
            if len(b_md) >= 1:
                chosen_res, chosen_bands = "mid", b_md
                break
        if chosen_res is not None:
            break

    if chosen_res is None or not chosen_bands:
        return t_det

    times_10 = fe10["times_10"]
    # `pol_unit` is degree-0 normalized (`PL + PR == 1.0`), so use dimensionless `1e-12` floor (NOT degree-+2 `fl2`!)
    if chosen_res == "short":
        p_curve = _select_sym_channel_curve(fe10["P10_sh_L"], fe10["P10_sh_R"], chosen_bands, float(pol_unit[0]), float(pol_unit[1]), 1e-12)
        fl_p = float(fe10["floor_10_sh"])
        rt_max = 0.030
    else:
        p_curve = _select_sym_channel_curve(fe10["P10_mid_L"], fe10["P10_mid_R"], chosen_bands, float(pol_unit[0]), float(pol_unit[1]), 1e-12)
        fl_p = float(fe10["floor_10_mid"])
        rt_max = 0.055  # Entry 050 `#360`: raised `50 -> 55 ms` for `mid (140 ms)` Hann floor margin

    amp = np.sqrt(np.maximum(p_curve, 0.0))

    # For active restrike, clamp `w_lo` above local trough `t_min_trough` in `[w_lo_trough, t_det]`
    w_lo_use = w_lo
    if is_restrike:
        tr_lo = max(w_lo, t_det - 0.100)
        it0 = max(0, int(np.searchsorted(times_10, tr_lo, side="left")))
        it1 = min(int(times_10.size) - 1, max(it0, int(np.searchsorted(times_10, t_det, side="right")) - 1))
        if it1 > it0:
            i_min = it0 + int(np.argmin(amp[it0 : it1 + 1]))
            w_lo_use = max(w_lo_use, float(times_10[i_min]))
        if w_lo_use >= w_hi:
            return float(min(max(t_det, w_lo), w_hi))

    hard_right = min(dur_s, max(t_det + 0.020, t_next_s - 0.010))
    wpk_hi = min(hard_right, t_det + 0.140)
    tau_50 = estimate_s50_from_amp_curve(
        times_10=times_10,
        amp=amp,
        t_det=t_det,
        w_lo=w_lo_use,
        w_hi=w_hi,
        w0_lo=min(w0_lo, w_lo_use),
        wpk_hi=wpk_hi,
        hard_right_s=hard_right,
        floor_p=fl_p,
        rt_max_s=rt_max,
    )
    if tau_50 is None:
        return float(min(max(t_det, w_lo), w_hi))
    return float(tau_50)


# =============================================================================
# 2. `S3b-3` PURE HELPERS (`_count_am_rebounds`, `_wallach_echo_veto_s3b`)
# =============================================================================
def _count_am_rebounds(h_hist_db: Sequence[Tuple[int, float]], t_now: int) -> int:
    """Count `>= 5 dB` dip + `>= +3 dB` rebounds within last `440 ms` (`22` hops, matching `S1b L400–425`)."""
    win = [v for tf, v in h_hist_db if (t_now - tf) <= 22]
    if len(win) < 6 or (max(win) - min(win)) < 6.0:
        return 0
    seen_dip = False
    peak_so_far = win[0]
    trough = win[0]
    rebounds = 0
    for v in win[1:]:
        if v > peak_so_far:
            peak_so_far = v
        if seen_dip and (v - trough) >= 3.0:
            rebounds += 1
            seen_dip = False
            peak_so_far = v
        elif (peak_so_far - v) >= 5.0:
            if not seen_dip:
                seen_dip = True
                trough = v
            elif v < trough:
                trough = v
    return rebounds


def _wallach_echo_veto_s3b(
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


def check_rolled_lockout_bypass(
    k: int,
    t: int,
    ka: int,
    admit_ka: int,
    b1_k: int,
    p_res_h1: float,
    r3_tot: float,
    cd_h1: float,
    fl2: float,
    dV_ring: Dict[int, np.ndarray],
    cd_norm: np.ndarray,
    key_h10: Dict[int, List[int]],
    key_h_short: Dict[int, List[int]],
    active: Dict[int, Dict[str, Any]],
    is_am_ka: bool,
    n_t: int,
) -> bool:
    """`S3b-2` Entry 050 `#360` rolled-chord lockout bypass (strictly `key_h10[ka]`, `t-1` ref, `short` CDOD)."""
    dt_a = t - admit_ka
    if dt_a < 2 or is_am_ka:
        return False
    # Fresh `p_res_h1` reference strictly `>= admit_ka` (`dV_ring[tf]` has shape `(6, N_B)`!)
    if dt_a < 3:
        if (t - 1) not in dV_ring:
            return False
        dv_prev = dV_ring[t - 1]
        p_ref = float(dv_prev[0, b1_k] + dv_prev[1, b1_k])
    else:
        tfs = [tf for tf in range(max(admit_ka + 1, t - 2), t) if tf in dV_ring]
        if not tfs:
            return False
        p_ref = min(float(dV_ring[tf][0, b1_k] + dV_ring[tf][1, b1_k]) for tf in tfs)
    if p_res_h1 < 2.512 * max(p_ref, fl2) or r3_tot < 2.0:
        return False

    # Same-resolution `>= 950 Hz` (`short`) differential `CDOD` using `key_h10` (NOT `bmask_guard`!)
    ka_h10 = set(key_h10[ka])
    k_h10 = set(key_h10[k])
    b_k_sh_excl = [b for b in key_h_short[k] if b not in ka_h10]
    if not b_k_sh_excl:
        return False
    # Exclude harmonics of other recently admitted notes (`admit_f >= t - 2`) from parent exclusive set
    rec_h10: Set[int] = set()
    for ko, st_o in active.items():
        if ko != ka and ko != k and (t - int(st_o["admit_f"])) <= 2:
            rec_h10.update(key_h10[ko])
    b_par_sh_excl = [b for b in key_h_short[ka] if (b not in k_h10) and (b not in rec_h10)]
    if not b_par_sh_excl:
        return False

    t1 = min(n_t, t + 2)
    t0 = max(0, t - 2)
    cd_k_sh = float(np.max(np.mean(cd_norm[t:t1][:, b_k_sh_excl], axis=1)))
    cd_par_sh = float(np.median(cd_norm[t0:t1][:, b_par_sh_excl]))
    if not (cd_k_sh >= 0.35 and cd_par_sh <= 0.08 and cd_k_sh >= 4.0 * max(cd_par_sh, 0.02)):
        return False
    # Restrict `cd_h1 >= 0.25` to `k >= 83` (`>= 950 Hz`, `#358/#360`)
    if k >= 83 and cd_h1 < 0.25:
        return False
    return True


# =============================================================================
# 3. MAIN `G02-S3b` TRACKER (`track_notes_g02s3b`)
# =============================================================================
def track_notes_g02s3b(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    cfg: Optional[S3bConfig] = None,
    return_frame_grid_100ms: bool = True,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    s3a_cache: Optional[Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]]] = None,
    return_diagnostics: bool = False,
) -> Any:
    """`G02-S3b` dual-clock residual-innovation tracker (verbatim `S1b` base + modular `S3b-0..3b` flags)."""
    par = parents or load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s3a = par["s3a"]
    c = cfg or DEFAULT_S3B_CFG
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
    for ki, k in enumerate(ALL_PITCHES):
        h10 = sorted({int(b) for b in key_h_band[ki, :10] if int(b) >= 0}) or list(key_h6[k])
        key_h10[k] = h10
        key_h12[k] = sorted({int(b) for b in key_h_band[ki, 1:12] if int(b) >= 0}) or list(h10)
        hhi = sorted({int(b) for b in (key_h_band[ki, 3:10] if k <= 60 else key_h_band[ki, 1:8]) if int(b) >= 0}) or list(key_h6[k])
        key_h_hi[k] = hhi
        key_h_short[k] = [b for b in h10 if bool(SHORT_BAND_MASK[b])]

    # Per-key CDOD matrix (identical to `S1b L543–589`)
    cd_key_mat = np.zeros((T, N_KEYS), dtype=np.float64)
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
        min_gap = 1 if (is_sf_pk and sf_tot[t] >= 0.38 and t >= first_act + 2) else 2
        if (strong_sf or strong_cd or strong_ck) and (t - cand_frames[-1] >= min_gap):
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

    def _record_tap(k: int, t_s: float, tot: float, hi_s: float, vl: float, vr: float, pol6: np.ndarray, w_h6: np.ndarray) -> None:
        last_tap[k] = {
            "t_s": t_s,
            "t_off_s": None,
            "tot": max(tot, fl2),
            "hi_ratio": hi_s / max(tot, fl2),
            "pol6": pol6.copy(),
            "orig_ch": 0 if vl >= vr else 1,
            "orig_lr": (vl, vr),
            "w_h6": w_h6.copy(),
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
            "pol6_pred": pol_unit.copy(),
            "aspec": asp_k,
            "H": max(h_est, fl2),
            "H_max": max(h_est, fl2),
            "H_pred": max(h_est, fl2),
            "P_k_prev": max(tot_n, fl2),
            "dop_on": dop_n,
            "disp_on": disp_n,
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
        _record_tap(k_new, on_s, tot_n, hi_n, vl_n, vr_n, pol_unit, w_h[bnds])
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
                ok_rs = (cd_hi_now >= 0.35) and (cd_hi_now >= 3.0 * max(cd_hi_base, 0.02)) and (j16_db >= 0.40)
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
            if _wallach_echo_veto_s3b(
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
            active[k] = {
                "onset_f": new_on_f, "admit_f": t, "from_res": False, "w_adapted": True, "onset_s": new_on_s,
                "w_h": w_h_old, "w_bg": w_bg_old,
                "pol6": pol_new, "pol6_pred": pol_new.copy(),
                "aspec": asp_old,
                "H": h_sep, "H_max": h_sep, "H_pred": h_sep,
                "P_k_prev": max(tot_r, fl2),
                "dop_on": dop_r, "disp_on": _key_dispersion(V6_ema[t_rf], bnds, floor_hom),
                "w_sh_frac": float(np.sum(w_h_old[key_h_short[k]])) / max(float(np.sum(w_h_old)), 1e-30) if key_h_short[k] else 0.0,
                "p_fast_max": max(pf0_r, floor_hom),
                "p_fast_band_peak": pf_bp,
                "p_tot_band_peak": pt_bp,
                "am_prev_set": frozenset(free_r if free_r else bnds),
                "p_fast_hist_db": [(t, 0.0)],
                "h_hist_db": [(t, 0.0)],
                "low_cnt": 0, "pf_low_cnt": 0, "steep_cnt": 0, "rev_cnt": 0, "tb_low_cnt": 0,
            }
            _record_tap(k, new_on_s, tot_r, hi_r, vl_r, vr_r, pol_new, w_h_old[bnds])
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
                if (age_admit <= 8) or (cd_k < 0.18):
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

                p_obs_k = np.sum(V6_tot[t][:, bnds], axis=1)
                p_k_now = float(p_obs_k[0] + p_obs_k[1])
                ratio_lr = p_k_now / max(float(st["P_k_prev"]), fl2)
                st["P_k_prev"] = max(p_k_now, fl2)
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
                if (not is_am) and (h_rel_db <= -11.0) and mono_decay and (disp_now >= float(st["disp_on"]) + 0.18):
                    st["rev_cnt"] += 1
                else:
                    st["rev_cnt"] = 0
                if st["rev_cnt"] >= 2:
                    _close_note(k, t_s, t)
                    just_closed.add(k)
                    continue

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

        # 7b. Admit & update `pol6`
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
                if _wallach_echo_veto_s3b(
                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],
                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,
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
                        if _wallach_echo_veto_s3b(
                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],
                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,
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


# =============================================================================
# 4. `F1` INTEGRATION HELPER (UNTOUCHED FROZEN `S2b` `cc7f49fa...`)
# =============================================================================
F1_VARIANTS = ("D15", "d14", "ild_blend", "d14+ild_blend", "adm")


def run_s2b_variant(
    events: Sequence[Dict[str, Any]],
    feats: Dict[str, np.ndarray],
    variant: str,
    s2b_mod: Any,
    forced_k: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one of the 5 pre-registered `S2b` clustering variants on untouched `g02_s2_clusterer.py`."""
    ev_base = [{"pitch_midi": int(e["pitch_midi"]), "onset_s": float(e["onset_s"]), "offset_s": float(e["offset_s"])} for e in events]
    raw = feats["raw"]
    msk = feats["mask"]
    cnf = feats["conf"]
    raw_adm = feats["raw_adm"]
    msk_adm = feats["mask_adm"]

    if variant == "D15":
        r_use, m_use, mode = raw, msk, "dur_coon"
    elif variant == "d14":
        r_use, m_use, mode = raw, msk, "dur"
    elif variant in ("ild_blend", "d14+ild_blend"):
        r_use = raw.copy()
        for i, eb in enumerate(ev_base):
            if (eb["offset_s"] - eb["onset_s"]) >= 0.40 and msk[i, 0] > 0.5 and msk_adm[i, 0] > 0.5:
                r_use[i, 0] = 0.5 * raw[i, 0] + 0.5 * raw_adm[i, 0]
        m_use = msk
        mode = "dur_coon" if variant == "ild_blend" else "dur"
    elif variant == "adm":
        r_use, m_use, mode = raw_adm, msk_adm, "dur_coon"
    else:
        raise ValueError(f"Unknown F1 variant: {variant}")

    ev_out, diag = s2b_mod.assign_tracks_g02s2(
        ev_base, r_use, m_use, cnf,
        event_cues_mode=mode,
        forced_k=forced_k,
        return_diagnostics=True,
    )
    return ev_out, diag


def extract_and_cluster_s2b(
    wav: np.ndarray,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    parents: Optional[Dict[str, Any]] = None,
    fe: Optional[Dict[str, Any]] = None,
    variants: Sequence[str] = F1_VARIANTS,
) -> Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    par = parents or load_parents(verify_sha=True)
    b1 = par["b1"]
    s1b = par["s1b"]
    s2b = par["s2b"]
    feats = s2b.extract_event_features(
        wav=wav, sr=int(bank.sr), events=events, bank=bank, cal=cal,
        centers_hz=np.asarray(b1.S3_CENTERS, dtype=np.float64),
        fe=fe, extract_fe_fn=s1b.extract_bloch6_temporal_front_end,
        hop_s=0.020, also_admission=True,
    )
    return {v: run_s2b_variant(events, feats, v, s2b) for v in variants}


# =============================================================================
# 5. MANDATORY `26/26` UNIT INVARIANT SELFTEST (`0` REAL AUDIO TOUCHED!)
# =============================================================================
def _synth(
    sr: int,
    dur_s: float,
    pitch: int,
    t_on: float,
    t_off: float,
    amp: float = 0.15,
    pan: float = 0.0,
    n_harm: int = 10,
    roll: float = 1.1,
    atk_s: float = 0.005,
    rel_s: float = 0.020,
    seed: int = 0,
    fs_ref: float = 8388608.0,
    decay_tau: float = 0.0,
    trem_hz: float = 0.0,
    trem_depth: float = 0.0,
    f0_hz_override: Optional[float] = None,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    tt = np.arange(n, dtype=np.float64) / float(sr)
    f0 = float(f0_hz_override) if f0_hz_override is not None else 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    rng = np.random.default_rng(seed + pitch * 31)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, n_harm + 1):
        if h * f0 >= 0.44 * sr:
            break
        ph = 0.0 if seed < 0 else float(rng.uniform(0.0, 2.0 * math.pi))
        sig += (1.0 / (float(h) ** roll)) * np.sin(2.0 * math.pi * h * f0 * tt + ph)
    env = np.zeros(n, dtype=np.float64)
    i0 = max(0, int(round(t_on * sr)))
    i1 = min(n, int(round(t_off * sr)))
    if i1 > i0:
        env[i0:i1] = 1.0
        na = min(max(1, int(round(atk_s * sr))), i1 - i0)
        nr = min(max(1, int(round(rel_s * sr))), i1 - i0)
        if na > 1:
            env[i0 : i0 + na] = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, na)))
        if nr > 1:
            env[i1 - nr : i1] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, nr)))
        if decay_tau > 0.0:
            env[i0:i1] *= np.exp(-(tt[i0:i1] - t_on) / decay_tau)
        if trem_hz > 0.0 and trem_depth > 0.0:
            mod = 1.0 - 0.5 * trem_depth * (1.0 - np.cos(2.0 * math.pi * trem_hz * (tt[i0:i1] - t_on)))
            env[i0:i1] *= np.clip(mod, 0.05, 1.0)
    ang = 0.25 * math.pi * (pan + 1.0)
    out = np.zeros((n, 2), dtype=np.float64)
    out[:, 0] = sig * env * (amp * fs_ref) * math.cos(ang)
    out[:, 1] = sig * env * (amp * fs_ref) * math.sin(ang)
    return out


def _ari(la: Sequence[Any], lb: Sequence[Any]) -> float:
    n = len(la)
    if n < 2:
        return 1.0
    from collections import Counter
    ca = Counter(la)
    cb = Counter(lb)
    cab = Counter(zip(la, lb))
    c2 = lambda x: x * (x - 1) / 2.0
    idx = sum(c2(v) for v in cab.values())
    sa = sum(c2(v) for v in ca.values())
    sb = sum(c2(v) for v in cb.values())
    tot = c2(n)
    exp = sa * sb / max(tot, 1.0)
    mx = 0.5 * (sa + sb)
    if abs(mx - exp) < 1e-12:
        return 1.0 if (sa == sb) else 0.0
    return (idx - exp) / (mx - exp)


def run_selftest() -> int:
    install_blind_guard()
    t0 = time.perf_counter()
    passed = 0
    total = 26

    def _ok(num: int, label: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"SELFTEST #{num} FAILED ({label}): {detail}")
        passed += 1
        print(f"  [PASS {num:02d}/{total}] {label}" + (f" ({detail})" if detail else ""))

    # #1 Runtime SHA verification of all 4 untouched parent modules
    par = load_parents(verify_sha=True)
    par_post = load_parents(verify_sha=True)
    _ok(1, "Parent SHAs B1/S1b/S2b/S3a verified", par is par_post)

    # #2 AST top_calls == [], composition.json in FORBIDDEN, allow_pickle=False
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_calls = [st.lineno for st in tree.body if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)]
    top_assign_calls = [
        st.lineno for st in tree.body
        if isinstance(st, (ast.Assign, ast.AnnAssign)) and isinstance(st.value, ast.Call)
        and getattr(st.value.func, "id", "") not in ("S3bConfig",)
    ]
    bad_pickle = any(
        isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute) and nd.func.attr == "load"
        and any(kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in nd.keywords)
        for nd in ast.walk(tree)
    )
    _ok(2, "AST top_calls==[] & FORBIDDEN guard", (top_calls == [] and top_assign_calls == [] and "composition.json" in FORBIDDEN_SUBSTRINGS and not bad_pickle), f"top={top_calls}, assign={top_assign_calls}")

    cals = build_calibrations(par)
    bank48, cal48 = cals["bank48"], cals["cal48"]
    bank441, cal441 = cals["bank441"], cals["cal441"]
    b1, s1b, s2b, s3a = par["b1"], par["s1b"], par["s2b"], par["s3a"]
    fs_ref = float(b1.FS_REF)
    N_B = int(b1.N_B)
    res_sh_set = {int(x) for x in bank48.res_idx["short"]}
    res_md_set = {int(x) for x in bank48.res_idx["mid"]}
    key_h10_48 = {k: sorted({int(b) for b in cal48["key_h_band"][k - 21, :10] if int(b) >= 0}) for k in b1.ALL_PITCHES}
    key_h_sh_48 = {k: [b for b in key_h10_48[k] if float(b1.S3_CENTERS[b]) >= 950.0] for k in b1.ALL_PITCHES}

    # #3 `compute_window_span` exact
    n1, sp1 = compute_window_span(np.array([4800]), 48000)
    n3, sp3 = compute_window_span(np.array([720, 3240, 5760]), 48000)
    _ok(3, "compute_window_span exact", (n1 == 1 and sp1 == 0.0 and n3 == 3 and abs(sp3 - 0.105) < 1e-12 and sp3 <= 0.105 + 1e-12), f"sp1={sp1}, sp3={sp3:.4f}")

    # #4 `S3b-0` with `C0` matches `S1b` on 1 s synthetic stereo chord
    w4 = _synth(48000, 1.0, 52, 0.12, 0.72, pan=-0.5, seed=1, fs_ref=fs_ref) + _synth(48000, 1.0, 59, 0.12, 0.72, pan=0.5, seed=2, fs_ref=fs_ref)
    cal_b1 = b1.calibrate_s3_zero_shot(bank48)
    ev_s1, _ = s1b.track_notes_g02s1(w4, bank48, cal_b1, return_frame_grid_100ms=False)
    ev_s0c0, _ = track_notes_g02s3b(w4, bank48, cal48, cfg=S3bConfig(use_s3a_c1=False), return_frame_grid_100ms=False, parents=par)
    p_s1 = [(e["pitch_midi"], round(e["onset_s"], 4), round(e["offset_s"], 4)) for e in ev_s1]
    p_s0 = [(e["pitch_midi"], round(e["onset_s"], 4), round(e["offset_s"], 4)) for e in ev_s0c0]
    _ok(4, "S3b-0 C0 matches S1b parity", p_s1 == p_s0 and len(p_s1) >= 2, f"s1={p_s1}")

    # #5 `S3b-1` crisp high-register (`k=72`, `5 ms` atk) within ±12 ms at 48k & 44.1k
    w5_48 = _synth(48000, 1.0, 72, 0.253, 0.75, atk_s=0.005, seed=5, fs_ref=fs_ref)
    w5_44 = _synth(44100, 1.0, 72, 0.253, 0.75, atk_s=0.005, seed=5, fs_ref=fs_ref)
    ev5_48, _ = track_notes_g02s3b(w5_48, bank48, cal48, cfg=S3bConfig(use_s3b1_anchor=True), return_frame_grid_100ms=False, parents=par)
    ev5_44, _ = track_notes_g02s3b(w5_44, bank441, cal441, cfg=S3bConfig(use_s3b1_anchor=True), return_frame_grid_100ms=False, parents=par)
    e48 = min(abs(e["onset_s"] - 0.253) for e in ev5_48 if e["pitch_midi"] == 72)
    e44 = min(abs(e["onset_s"] - 0.253) for e in ev5_44 if e["pitch_midi"] == 72)
    _ok(5, "S3b-1 crisp k=72 +/-12 ms (48k/44.1k)", e48 <= 0.012 and e44 <= 0.012, f"e48={e48*1000:.1f}ms e44={e44*1000:.1f}ms")

    # #6 `S3b-1` crisp low-register (`k=36`, empty `short`!) uses `mid` within +/-15 ms (not -60 ms!)
    w6 = _synth(48000, 1.2, 36, 0.303, 0.90, atk_s=0.005, n_harm=10, seed=6, fs_ref=fs_ref)
    fe10_6 = extract_10ms_stereo_front_end(bank48, w6, b1._bloch6_from_z, N_B)
    w_dummy = np.ones(N_B, dtype=np.float64) / N_B
    on6 = anchor_onset_10ms(36, 0.330, 1.2, 1.2, np.full(6, 0.5), w_dummy, fe10_6, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.250, 0.370, 0.210)
    _ok(6, "S3b-1 crisp k=36 mid anchor +/-15 ms", len(key_h_sh_48[36]) == 0 and abs(on6 - 0.303) <= 0.015, f"on6={on6:.4f} err={(on6-0.303)*1000:+.1f}ms")

    # #7 `S3b-1` slow swell (`k=60`, `110 ms` atk) fails `rt20-80` and stays at `t_det`
    w7 = _synth(48000, 1.2, 60, 0.20, 0.95, atk_s=0.110, seed=7, fs_ref=fs_ref)
    fe10_7 = extract_10ms_stereo_front_end(bank48, w7, b1._bloch6_from_z, N_B)
    on7 = anchor_onset_10ms(60, 0.270, 1.2, 1.2, np.full(6, 0.5), w_dummy, fe10_7, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.190, 0.310, 0.150)
    _ok(7, "S3b-1 110 ms swell un-snapped", abs(on7 - 0.270) < 1e-12, f"on7={on7:.4f}")

    # #8 `S3b-1` restrike backtrack clamps & trims prior `offset_s` with zero overlap (decaying note 1 still active!)
    w8 = _synth(48000, 1.4, 60, 0.15, 0.65, atk_s=0.005, decay_tau=0.25, seed=81, fs_ref=fs_ref) + _synth(48000, 1.4, 60, 0.453, 1.00, atk_s=0.005, decay_tau=0.25, seed=82, fs_ref=fs_ref)
    ev8, _ = track_notes_g02s3b(w8, bank48, cal48, cfg=S3bConfig(use_s3b1_anchor=True, use_fp4_order=True), return_frame_grid_100ms=False, parents=par)
    e60 = sorted([e for e in ev8 if e["pitch_midi"] == 60], key=lambda x: x["onset_s"])
    ok8 = len(e60) >= 2 and all(e["offset_s"] >= e["onset_s"] + 0.040 - 1e-9 for e in e60) and all(e60[i + 1]["onset_s"] >= e60[i]["offset_s"] - 1e-9 for i in range(len(e60) - 1))
    _ok(8, "S3b-1 restrike clamp & zero-overlap trim", ok8, f"e60={[(round(e['onset_s'],3), round(e['offset_s'],3)) for e in e60]}")

    # #9 `S3b-1` new-note monotonicity (`onset >= prev_off + 0.010`, `dur >= 0.040`)
    w9 = _synth(48000, 1.2, 64, 0.10, 0.35, seed=91, fs_ref=fs_ref) + _synth(48000, 1.2, 64, 0.55, 0.85, seed=92, fs_ref=fs_ref)
    ev9, _ = track_notes_g02s3b(w9, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e64 = sorted([e for e in ev9 if e["pitch_midi"] == 64], key=lambda x: x["onset_s"])
    ok9 = len(e64) >= 2 and all(e["offset_s"] >= e["onset_s"] + 0.040 - 1e-9 for e in e64) and all(e64[i + 1]["onset_s"] >= e64[i]["offset_s"] + 0.010 - 1e-9 for i in range(len(e64) - 1))
    _ok(9, "S3b-1 same-pitch gap >= 10 ms & dur >= 40 ms", ok9, f"e64={[(round(e['onset_s'],3), round(e['offset_s'],3)) for e in e64]}")

    # #10 Immutability: `admit_f` guard never prematurely closes back-snapped note (checked via source & synthetic 50 ms short note)
    w10 = _synth(48000, 0.8, 72, 0.20, 0.26, atk_s=0.004, rel_s=0.010, seed=10, fs_ref=fs_ref)
    ev10, _ = track_notes_g02s3b(w10, bank48, cal48, cfg=S3bConfig(use_s3b1_anchor=True), return_frame_grid_100ms=False, parents=par)
    ok10 = 'guard_f = int(st["admit_f"]) if c.use_s3b1_anchor' in src and all(e["offset_s"] >= e["onset_s"] + 0.040 - 1e-9 for e in ev10)
    _ok(10, "S3b-1 immutable admit_f close guard", ok10, f"n={len(ev10)}")

    # #11 Pre-existing partner exclusion (held `k=48` + recently closed `-80 ms` note does NOT pull `k=60`)
    w11 = _synth(48000, 1.2, 48, 0.05, 1.00, amp=0.18, seed=111, fs_ref=fs_ref) + _synth(48000, 1.2, 60, 0.503, 0.95, amp=0.20, atk_s=0.005, seed=112, fs_ref=fs_ref) + _synth(48000, 1.2, 67, 0.10, 0.45, amp=0.18, seed=113, fs_ref=fs_ref)
    fe10_11 = extract_10ms_stereo_front_end(bank48, w11, b1._bloch6_from_z, N_B)
    act11 = {48: {"onset_s": 0.05, "admit_f": 2}}
    fin11 = [{"pitch_midi": 67, "onset_s": 0.10, "offset_s": 0.45}]  # closed 80 ms before t_det=0.53
    on11 = anchor_onset_10ms(60, 0.530, 1.2, 1.2, np.full(6, 0.5), w_dummy, fe10_11, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], act11, fin11, 1e-12, 0.430, 0.570, 0.410)
    _ok(11, "S3b-1 held+closed(-80ms) partner excl", on11 >= 0.485 and on11 <= 0.540, f"on11={on11:.4f}")

    # #12 Co-onset partner preservation (`k=48 + k=60` simultaneous at `0.30 s` do NOT exclude each other)
    w12 = _synth(48000, 1.0, 48, 0.303, 0.80, seed=121, fs_ref=fs_ref) + _synth(48000, 1.0, 60, 0.303, 0.80, seed=122, fs_ref=fs_ref)
    fe10_12 = extract_10ms_stereo_front_end(bank48, w12, b1._bloch6_from_z, N_B)
    act12 = {48: {"onset_s": 0.303, "admit_f": 15}}
    on12 = anchor_onset_10ms(60, 0.310, 1.0, 1.0, np.full(6, 0.5), w_dummy, fe10_12, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], act12, [], 1e-12, 0.230, 0.350, 0.190)
    _ok(12, "S3b-1 co-onset partner preserved", abs(on12 - 0.303) <= 0.015, f"on12={on12:.4f}")

    # #13 Degree-0 scale invariance (`base_amp >= 0.05`, scales `0.5x`, `2.0x`, `1e-2`, `1e+2`)
    w13 = _synth(48000, 1.0, 55, 0.153, 0.70, amp=0.15, pan=-0.4, seed=131, fs_ref=fs_ref) + _synth(48000, 1.0, 62, 0.303, 0.75, amp=0.12, pan=0.4, seed=132, fs_ref=fs_ref)
    base13, _ = track_notes_g02s3b(w13, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    sig_fn = lambda evs: [(e["pitch_midi"], round(e["onset_s"], 9), round(e["offset_s"], 9)) for e in evs]
    ok13 = len(base13) >= 2
    for sc in (0.5, 2.0, 1e-2, 1e2):
        ev_sc, _ = track_notes_g02s3b(w13 * sc, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
        ok13 = ok13 and (sig_fn(ev_sc) == sig_fn(base13))
    _ok(13, "Degree-0 scale invariance (0.01x..100x)", ok13, f"n={len(base13)}")

    # #14 `L <-> R` swap invariance (exact `0.0` on `S3b-1` anchor + `ARI == 1.0` on full tracker)
    w14 = _synth(48000, 1.0, 60, 0.203, 0.75, amp=0.18, pan=-0.75, seed=141, fs_ref=fs_ref) + _synth(48000, 1.0, 67, 0.403, 0.80, amp=0.18, pan=0.75, seed=142, fs_ref=fs_ref)
    fe10_14a = extract_10ms_stereo_front_end(bank48, w14, b1._bloch6_from_z, N_B)
    fe10_14b = extract_10ms_stereo_front_end(bank48, w14[:, ::-1].copy(), b1._bloch6_from_z, N_B)
    pol_l = np.array([0.85, 0.15, 0.5, 0.5, 0.5, 0.5])
    pol_r = np.array([0.15, 0.85, 0.5, 0.5, 0.5, 0.5])
    on14a = anchor_onset_10ms(60, 0.230, 1.0, 1.0, pol_l, w_dummy, fe10_14a, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.150, 0.270, 0.110)
    on14b = anchor_onset_10ms(60, 0.230, 1.0, 1.0, pol_r, w_dummy, fe10_14b, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.150, 0.270, 0.110)
    ev14a, _ = track_notes_g02s3b(w14, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    ev14b, _ = track_notes_g02s3b(w14[:, ::-1].copy(), bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    ari14 = _ari([e["track_id"] for e in ev14a], [e["track_id"] for e in ev14b]) if len(ev14a) == len(ev14b) else 0.0
    _ok(14, "L<->R swap invariance (anchor 0.0, ARI 1.0)", abs(on14a - on14b) == 0.0 and sig_fn(ev14a) == sig_fn(ev14b) and ari14 == 1.0, f"d_anc={abs(on14a-on14b):.1e} ari={ari14:.2f}")

    # #15 `S3b-2` rolled-chord `54 -> 66` bypass (+ bright `54` alone `0` `66` FP)
    cd15 = np.full((30, N_B), 0.01, dtype=np.float64)
    b66_excl = [b for b in key_h_sh_48[66] if b not in set(key_h10_48[54])]
    cd15[11, b66_excl] = 0.65
    dv15 = {9: np.zeros((6, N_B)), 10: np.full((6, N_B), 1.0)}
    act15 = {54: {"admit_f": 7}}
    byp15 = check_rolled_lockout_bypass(66, 11, 54, 7, cal48["h1_band"][66], 10.0, 3.0, 0.10, 1e-6, dv15, cd15, key_h10_48, key_h_sh_48, act15, False, 30)
    w15_solo = _synth(48000, 1.0, 54, 0.15, 0.80, n_harm=20, roll=0.8, seed=15, fs_ref=fs_ref)
    ev15_solo, _ = track_notes_g02s3b(w15_solo, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    fp66 = sum(1 for e in ev15_solo if e["pitch_midi"] == 66)
    _ok(15, "S3b-2 54->66 bypass & bright 54 solo 0 FP", byp15 and fp66 == 0, f"byp={byp15} fp66={fp66}")

    # #16 `S3b-2` sub-40 ms (`dt_a == 1 < 2`) blocked
    byp16 = check_rolled_lockout_bypass(66, 8, 54, 7, cal48["h1_band"][66], 100.0, 10.0, 0.90, 1e-6, {7: np.full((6, N_B), 0.1)}, cd15, key_h10_48, key_h_sh_48, act15, False, 30)
    _ok(16, "S3b-2 dt_a=1 (<40 ms) blocked", not byp16)

    # #17 `S3b-2` `t - 1` ref guard (`dt_a == 2` compares against `t - 1 >= admit`, NOT pre-`ka` silence!)
    dv17 = {5: np.zeros((6, N_B)), 6: np.zeros((6, N_B)), 7: np.full((6, N_B), 4.0), 8: np.full((6, N_B), 4.0)}  # t-1=8 has 4+4=8; p_res_h1=10 is only 1.25x (< 2.512x)
    cd17 = np.full((30, N_B), 0.01, dtype=np.float64)
    cd17[9, b66_excl] = 0.80
    byp17 = check_rolled_lockout_bypass(66, 9, 54, 7, cal48["h1_band"][66], 10.0, 50.0, 0.90, 1e-6, dv17, cd17, key_h10_48, key_h_sh_48, act15, False, 30)
    _ok(17, "S3b-2 t-1 ref guard blocks stale jump", not byp17)

    # #18 `F-P1` `5 Hz` tremolo on `k=54` (`12 dB` depth) does NOT spawn `k=66`
    w18 = _synth(48000, 1.8, 54, 0.15, 1.50, amp=0.18, trem_hz=5.0, trem_depth=0.75, n_harm=10, seed=18, fs_ref=fs_ref)
    ev18, _ = track_notes_g02s3b(w18, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    fp66_18 = sum(1 for e in ev18 if e["pitch_midi"] == 66)
    _ok(18, "F-P1 5 Hz tremolo k=54 spawns 0 k=66", fp66_18 == 0, f"evs={[(e['pitch_midi'], round(e['onset_s'],2)) for e in ev18]}")

    # #19 `F-P2` `43+50` starting together at `t=0`, `43` stops early -> `50` no fake AM expansion jump
    w19 = _synth(48000, 1.5, 43, 0.10, 0.45, decay_tau=0.35, seed=191, fs_ref=fs_ref) + _synth(48000, 1.5, 50, 0.10, 0.55, decay_tau=0.18, rel_s=0.12, seed=192, fs_ref=fs_ref)
    ev19, _ = track_notes_g02s3b(w19, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e50 = [e for e in ev19 if e["pitch_midi"] == 50]
    ok19 = len(e50) == 1 and e50[0]["offset_s"] <= 0.85
    _ok(19, "F-P2 43+50 co-start no fake AM spike", ok19, f"e50={[(round(e['onset_s'],2), round(e['offset_s'],2)) for e in e50]}")

    # #20 `F-P3` sustaining `k=42` + `-6 dB` `180 ms` mono slapback vetoed (single event)
    dry20 = _synth(48000, 1.6, 42, 0.10, 0.90, amp=0.16, decay_tau=0.9, seed=20, fs_ref=fs_ref)
    d_samp = int(round(0.180 * 48000))
    wet20 = np.zeros_like(dry20)
    wet20[d_samp:] = 0.5 * dry20[:-d_samp]
    ev20, _ = track_notes_g02s3b(dry20 + wet20, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e42 = [e for e in ev20 if e["pitch_midi"] == 42]
    _ok(20, "F-P3 sustaining 180 ms slapback vetoed", len(e42) == 1, f"e42={[(round(e['onset_s'],2), round(e['offset_s'],2)) for e in e42]}")

    # #21 `F-P4` 3-strike `k=53` (`0.15, 0.65, 1.15 s`) + broadband transient -> all 3 strikes detected
    rng21 = np.random.default_rng(21)
    w21 = (
        _synth(48000, 2.0, 53, 0.15, 0.58, decay_tau=0.35, seed=211, fs_ref=fs_ref)
        + _synth(48000, 2.0, 53, 0.65, 1.08, decay_tau=0.35, seed=212, fs_ref=fs_ref)
        + _synth(48000, 2.0, 53, 1.15, 1.58, decay_tau=0.35, seed=213, fs_ref=fs_ref)
    )
    for ton in (0.15, 0.65, 1.15):
        i0 = int(round(ton * 48000))
        burst = rng21.standard_normal(480) * np.exp(-np.arange(480) / 120.0) * (0.04 * fs_ref)
        w21[i0 : i0 + 480, 0] += burst
        w21[i0 : i0 + 480, 1] += burst
    ev21, _ = track_notes_g02s3b(w21, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e53 = sorted([e for e in ev21 if e["pitch_midi"] == 53], key=lambda x: x["onset_s"])
    _ok(21, "F-P4 3-strike k=53 with transient splatter", len(e53) == 3, f"e53={[(round(e['onset_s'],2), round(e['offset_s'],2)) for e in e53]}")

    # #22 `F-P5` crisp bass `k=36` closes within +80 ms; sustained `k=36` stays open
    w22a = _synth(48000, 1.2, 36, 0.10, 0.40, atk_s=0.008, rel_s=0.020, seed=221, fs_ref=fs_ref)
    w22b = _synth(48000, 1.6, 36, 0.10, 1.40, atk_s=0.008, rel_s=0.020, seed=222, fs_ref=fs_ref)
    ev22a, _ = track_notes_g02s3b(w22a, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    ev22b, _ = track_notes_g02s3b(w22b, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e36a = [e for e in ev22a if e["pitch_midi"] == 36]
    e36b = [e for e in ev22b if e["pitch_midi"] == 36]
    ok22 = (len(e36a) >= 1 and e36a[0]["offset_s"] <= 0.48) and (len(e36b) >= 1 and e36b[0]["offset_s"] >= 1.30)
    _ok(22, "F-P5 crisp bass closes <=+80 ms, sust stays open", ok22, f"a={[(round(e['offset_s'],2)) for e in e36a]} b={[(round(e['offset_s'],2)) for e in e36b]}")

    # #23 `F1` integration invariance (`assign_tracks_g02s2` preserves `(pitch, onset, offset)` verbatim)
    ev23_in = [{"pitch_midi": 52, "onset_s": 0.10, "offset_s": 0.50}, {"pitch_midi": 72, "onset_s": 0.25, "offset_s": 0.70}]
    w23 = _synth(48000, 1.0, 52, 0.10, 0.50, pan=-0.8, seed=231, fs_ref=fs_ref) + _synth(48000, 1.0, 72, 0.25, 0.70, pan=0.8, seed=232, fs_ref=fs_ref)
    res23 = extract_and_cluster_s2b(w23, ev23_in, bank48, cal48, parents=par)
    ok23 = True
    for vn, (eo, _) in res23.items():
        if [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in eo] != [(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev23_in]:
            ok23 = False
    _ok(23, "F1 S2b 5-way event invariance (0.0 drift)", ok23)

    # #24 `F-P5` adjacent bass bleed protection (`k=36` soft held + `k=40` loud stops early -> `36` NOT closed!)
    w24 = _synth(48000, 1.5, 36, 0.10, 1.30, amp=0.06, seed=241, fs_ref=fs_ref) + _synth(48000, 1.5, 40, 0.10, 0.40, amp=0.24, rel_s=0.015, seed=242, fs_ref=fs_ref)
    ev24, _ = track_notes_g02s3b(w24, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e36_24 = [e for e in ev24 if e["pitch_midi"] == 36]
    # Also verify fast pluck transient decay on sustained `k=36` doesn't close it at age < 4
    w24p = _synth(48000, 1.2, 36, 0.10, 1.00, amp=0.18, decay_tau=0.5, seed=243, fs_ref=fs_ref)
    ev24p, _ = track_notes_g02s3b(w24p, bank48, cal48, cfg=DEFAULT_S3B_CFG, return_frame_grid_100ms=False, parents=par)
    e36_p = [e for e in ev24p if e["pitch_midi"] == 36]
    ok24 = (len(e36_24) == 0 or max(e["offset_s"] for e in e36_24) >= 0.90) and (len(e36_p) >= 1 and e36_p[0]["offset_s"] >= 0.65)
    _ok(24, "F-P5 adjacent bass stop & pluck decay safe", ok24, f"e36_24={[(round(e['onset_s'],2), round(e['offset_s'],2)) for e in e36_24]} p={[(round(e['offset_s'],2)) for e in e36_p]}")

    # #25 Truncated-`W` `110 ms` swell (`t_det = t0 + 20 ms`, `mid k=36` & `short k=60` un-snapped!)
    w25_m = _synth(48000, 1.2, 36, 0.20, 0.95, atk_s=0.110, seed=251, fs_ref=fs_ref)
    w25_s = _synth(48000, 1.2, 60, 0.20, 0.95, atk_s=0.110, seed=252, fs_ref=fs_ref)
    fe25_m = extract_10ms_stereo_front_end(bank48, w25_m, b1._bloch6_from_z, N_B)
    fe25_s = extract_10ms_stereo_front_end(bank48, w25_s, b1._bloch6_from_z, N_B)
    on25_m = anchor_onset_10ms(36, 0.220, 1.2, 1.2, np.full(6, 0.5), w_dummy, fe25_m, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.140, 0.260, 0.100)
    on25_s = anchor_onset_10ms(60, 0.220, 1.2, 1.2, np.full(6, 0.5), w_dummy, fe25_s, key_h10_48, cal48["key_h6_bands"], res_sh_set, res_md_set, cal48["bmask_guard"], {}, [], 1e-12, 0.140, 0.260, 0.100)
    _ok(25, "S3b-1 truncated-W 110 ms swell (mid+short)", abs(on25_m - 0.220) < 1e-12 and abs(on25_s - 0.220) < 1e-12, f"m={on25_m:.4f} s={on25_s:.4f}")

    # #26 `F-P3` exact in-phase coherent slapback (`100 Hz, 180 ms`, `(1+0.5)^2=2.25`) vetoed + `M5_03`-like `cd_k=0.24` NOT vetoed
    lt26: Dict[int, Dict[str, Any]] = {43: {"t_s": 0.0, "t_off_s": None, "tot": 1.0, "hi_ratio": 0.4, "pol6": np.full(6, 0.5), "orig_ch": 0, "orig_lr": (0.5, 0.5), "w_h6": None}}
    v_coh = _wallach_echo_veto_s3b(43, 0.18, 2.25, 0.90, 1.125, 1.125, np.full(6, 0.5), None, 0.10, lt26, 1e-9, b1._cos_dist, is_active_restrike=True, pre_tot=1.0, pre_hi=0.40, use_fp3=True)
    no_inflate = (lt26[43]["tot"] == 1.0)
    lt26b: Dict[int, Dict[str, Any]] = {48: {"t_s": 0.41, "t_off_s": None, "tot": 1.0, "hi_ratio": 0.4, "pol6": np.full(6, 0.5), "orig_ch": 0, "orig_lr": (0.5, 0.5), "w_h6": None}}
    v_m503 = _wallach_echo_veto_s3b(48, 0.69, 1.20, 0.40, 0.60, 0.60, np.full(6, 0.5), None, 0.243, lt26b, 1e-9, b1._cos_dist, is_active_restrike=True, pre_tot=0.60, pre_hi=0.22, use_fp3=True)
    _ok(26, "F-P3 coherent slapback veto & M5_03 cd=0.243 safe", v_coh and no_inflate and (not v_m503), f"coh={v_coh} no_inf={no_inflate} m503={v_m503}")

    print(f"[G02-S3B SELFTEST] ALL {passed}/{total} PASSED in {time.perf_counter() - t0:.2f} s")
    return 0


def main() -> int:
    install_blind_guard()
    ap = argparse.ArgumentParser(description="G02-S3b dual-clock residual tracker observer.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print(f"g02_s3b_observer.py sha256={sha256_file(Path(__file__))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
