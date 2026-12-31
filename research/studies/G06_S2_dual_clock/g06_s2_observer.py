#!/usr/bin/env python3
"""`G06-S2` Track A Closed-Loop Dual-Clock & Polyphony Observer (`R71-Branch-G`, CPU-Only).

Implements certified byte-frozen `G06_S2_PROTOCOL.md v1.1` (SHA-256 `c0ffa485...`, section 2)
and Director Entry 092 (`D-E092-2`, `E92-G1`, `E92-G5`, `E92-G6`, `E92-G7`):
- Zero edits to any frozen module (`B1..G05_S3`) or `G06_S2_PROTOCOL.md v1.1`.
- `S2-0`: dispatches verbatim to frozen `g04_s3.run_g04s3_track` (sole official champion `B3`).
- `S2-REF-S2B`: dispatches verbatim to frozen `g05_s2.run_g05s2_track` (plus `D15` + `post_d15`
  hinge handled identically to `eval_g06_dev.py` `s2b_ref`, `[REF-ONLY]`).
- `S2-T1..S2-T8`: compiles `track_notes_g06s2` once from frozen `g04_s3._get_track_notes_g04s3`
  (`g04_s3._COMPILED_TRACK_SRC`, compiled from `g04_s1_observer.py:L1006-L2621`) via verified
  single-match `_replace_once` patches, toggling only explicit `G06S2Config` fields:
  - `S2-T1` / `S2-T2`: `max_poly_override in {12, 16}` synced across all `5` configs
    (`s3b_cfg`, `g4_cfg`, `s2_cfg`, `s3_cfg`, `f3_cfg`) after asserting exact `mp = 8` `B3` base.
  - `S2-T3`: `use_dr_relax` (`6` literal peak-relative comparisons across `5` ratios:
    `g04_s1:L1178`, `L1891` x2, `L2268`, `L2271`, `L2553`; `-4.77` to `-6.02 dB`).
  - `S2-T4`: `use_dc_onset_bt` (dual-clock `10 ms` slow-rise onset backtracking `<= 260 ms`
    on explicit `anchor_onset_10ms_flagged` fallback at `g04_s1:L1460` only; `+360 ms` forward
    peak walk -> tagged `causal-tracker-la360ms-d15`; `t_init_f = t_ref_f` immutable).
  - `S2-T5`: `use_fast_ckpt` (online checkpoint release `40 -> 12` hops, `h_rel <= -10.0 dB`,
    `!is_am` preserved; `g04_s1:L2347, L2360`).
  - `S2-T6`: `use_hinge_mod_standalone` (unclipped KL-MM `h_raw` capture + verbatim frozen
    `g05_s2.refine_offsets_hinge_g05s2(..., mode="mod")` post-loop, strictly pre-`assign_tracks_s3b`).
  - `S2-T7`: `use_online_slope_rel` (online `120 ms` monotone-decay slope release `<= -6.0 dB`
    over `6` hops, `!is_am`, dual-site `slope120_cnt` init at `g04_s1:L1568-L1572` & `L1785`,
    outer-conjunction reset at `g04_s1:L2150`).
  - `S2-T8`: exact union `S2-T1 + S2-T3 + S2-T4 + S2-T5 + S2-T6 + S2-T7`.
- Strictly pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs,
  `allow_pickle = False`, `proxy_cache = None` default on all public entrypoints, fresh
  `s3a_cache = {}` per `(item, arm)`.
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

PROTOCOL_V11_REL = "studies/G06_S2_dual_clock/G06_S2_PROTOCOL.md"
PROTOCOL_V11_SHA = "c0ffa4859fd420f5075f47dc9152a66733326f2a285e7b3494a4d78f019cc5d9"

ALL_TRACK_A_ARMS: Tuple[str, ...] = (
    "S2-0",
    "S2-REF-S2B",
    "S2-T1",
    "S2-T2",
    "S2-T3",
    "S2-T4",
    "S2-T5",
    "S2-T6",
    "S2-T7",
    "S2-T8",
)
CAND_TRACK_A_ARMS: Tuple[str, ...] = (
    "S2-T1",
    "S2-T2",
    "S2-T3",
    "S2-T4",
    "S2-T5",
    "S2-T6",
    "S2-T7",
    "S2-T8",
)
VALID_MAX_POLY: Tuple[int, ...] = (8, 12, 16)

_COMPILED_ANCHOR_S2: Optional[Any] = None
_COMPILED_ANCHOR_S2_SRC: str = ""
_COMPILED_TRACK_S2: Optional[Any] = None
_COMPILED_TRACK_S2_SRC: str = ""


class G06S2Config:
    """Isolated `G06-S2` Track A flags (all defaults OFF / `max_poly_override = 8` == `B3`)."""

    max_poly_override: int = 8
    use_dr_relax: bool = False
    use_dc_onset_bt: bool = False
    use_fast_ckpt: bool = False
    use_hinge_mod_standalone: bool = False
    use_online_slope_rel: bool = False

    def __post_init__(self) -> None:
        if type(self.max_poly_override) is not int or self.max_poly_override not in VALID_MAX_POLY:
            raise ValueError(
                f"G06S2Config.max_poly_override must be int in {VALID_MAX_POLY}, "
                f"got {self.max_poly_override!r}"
            )
        for fname in (
            "use_dr_relax",
            "use_dc_onset_bt",
            "use_fast_ckpt",
            "use_hinge_mod_standalone",
            "use_online_slope_rel",
        ):
            val = getattr(self, fname)
            if type(val) is not bool:
                raise TypeError(f"G06S2Config.{fname} must be bool, got {type(val).__name__}")

    def is_default_b3(self) -> bool:
        return (
            self.max_poly_override == 8
            and not self.use_dr_relax
            and not self.use_dc_onset_bt
            and not self.use_fast_ckpt
            and not self.use_hinge_mod_standalone
            and not self.use_online_slope_rel
        )

    def causality_tag(self) -> str:
        if self.use_hinge_mod_standalone and self.use_dc_onset_bt:
            return "post-hinge-la360ms-d15"
        if self.use_hinge_mod_standalone:
            return "post-hinge-d15"
        if self.use_dc_onset_bt:
            return "causal-tracker-la360ms-d15"
        return "causal-tracker-d15"


G06S2Config = dataclasses.dataclass(frozen=True)(G06S2Config)

S2_0_CFG = G06S2Config()
S2_T1_CFG = G06S2Config(max_poly_override=12)
S2_T2_CFG = G06S2Config(max_poly_override=16)
S2_T3_CFG = G06S2Config(use_dr_relax=True)
S2_T4_CFG = G06S2Config(use_dc_onset_bt=True)
S2_T5_CFG = G06S2Config(use_fast_ckpt=True)
S2_T6_CFG = G06S2Config(use_hinge_mod_standalone=True)
S2_T7_CFG = G06S2Config(use_online_slope_rel=True)
S2_ALL_CFG = G06S2Config(
    max_poly_override=12,
    use_dr_relax=True,
    use_dc_onset_bt=True,
    use_fast_ckpt=True,
    use_hinge_mod_standalone=True,
    use_online_slope_rel=True,
)
S2_T8_CFG = S2_ALL_CFG

TRACK_A_CFG_BY_ARM: Dict[str, G06S2Config] = {
    "S2-0": S2_0_CFG,
    "S2-T1": S2_T1_CFG,
    "S2-T2": S2_T2_CFG,
    "S2-T3": S2_T3_CFG,
    "S2-T4": S2_T4_CFG,
    "S2-T5": S2_T5_CFG,
    "S2-T6": S2_T6_CFG,
    "S2-T7": S2_T7_CFG,
    "S2-T8": S2_T8_CFG,
}

TRACK_A_CAUSALITY_BY_ARM: Dict[str, str] = {
    "S2-0": "causal-tracker-d15",
    "S2-REF-S2B": "post-hinge-d15",
    "S2-T1": "causal-tracker-d15",
    "S2-T2": "causal-tracker-d15",
    "S2-T3": "causal-tracker-d15",
    "S2-T4": "causal-tracker-la360ms-d15",
    "S2-T5": "causal-tracker-d15",
    "S2-T6": "post-hinge-d15",
    "S2-T7": "causal-tracker-d15",
    "S2-T8": "post-hinge-la360ms-d15",
}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"G06-S2 patch {label!r}: expected exactly 1 match, found {cnt}.")
    return src.replace(old, new, 1)


def _exact_val_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_exact_val_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_exact_val_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def make_g06s2_b3_cfgs(
    ev6: Any,
    g04_s3: Any,
    s3_par: Dict[str, Any],
    max_poly: int = 8,
) -> Tuple[Any, Any, Any, Any, Any]:
    """Build exact `mp = 8` `B3` base tuple via frozen `ev6`, then sync all `5` configs to `max_poly`."""
    if type(max_poly) is not int or max_poly not in VALID_MAX_POLY:
        raise ValueError(f"max_poly must be int in {VALID_MAX_POLY}, got {max_poly!r}")
    b_s3b, b_g4, b_s2, b_s3 = ev6.build_and_assert_b3_cfgs(g04_s3, s3_par)
    if max_poly == 8:
        s3b_c, g4_c, s2_c, s3_c = b_s3b, b_g4, b_s2, b_s3
    else:
        s3b_c = dataclasses.replace(b_s3b, max_poly=max_poly)
        g4_c = dataclasses.replace(b_g4, max_poly=max_poly)
        s2_c = dataclasses.replace(b_s2, max_poly=max_poly)
        s3_c = dataclasses.replace(b_s3, max_poly=max_poly)
    f3_c = s3_par["g03_s2"].make_f3_frame_cfg(s3_par["g03_s1"], max_poly=max_poly)

    g04_s2 = s3_par["g04_s2"]
    g04_s2.validate_dual_caller_guard(s3b_c, g4_c)
    g04_s3.validate_triple_caller_guard(s3b_c, g4_c, s2_c, g04_s2)

    assert int(s3b_c.max_poly) == max_poly
    assert int(g4_c.max_poly) == max_poly
    assert int(s2_c.max_poly) == max_poly
    assert int(s3_c.max_poly) == max_poly
    assert int(f3_c.max_poly) == max_poly

    for name, cur, base in (
        ("s3b_cfg", s3b_c, b_s3b),
        ("g4_cfg", g4_c, b_g4),
        ("s2_cfg", s2_c, b_s2),
        ("s3_cfg", s3_c, b_s3),
    ):
        dc = dataclasses.asdict(cur)
        db = dataclasses.asdict(base)
        assert set(dc.keys()) == set(db.keys()), f"{name}: key mismatch"
        for k in db:
            if k == "max_poly":
                continue
            assert _exact_val_eq(dc[k], db[k]), f"{name}.{k} drifted: {dc[k]!r} != {db[k]!r}"
    return s3b_c, g4_c, s2_c, s3_c, f3_c


def make_g06s2_s2b_ref_cfgs(
    obs_g5s3: Any,
    par_full: Dict[str, Any],
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Build canonical locked `6`-tuple configs for frozen `S2-REF-S2B` (`[REF-ONLY]`)."""
    up6 = obs_g5s3.make_g05_s2_winner_cfgs(par_full)
    s2_par = {k: par_full[k] for k in par_full if k not in ("g05_s2", "g05_s3")}
    par_full["g05_s2"].validate_sextuple_caller_guard(*up6, s2_par)
    return up6


# =============================================================================
# 1. Pure Helpers (`S2-T4` slow-rise curve & onset, `S2-T7` slope predicate)
# =============================================================================
def select_dc_10ms_db_curve(
    b1: int,
    fe10: Mapping[str, Any],
    times: np.ndarray,
    P_tot: np.ndarray,
    floor_hom: float,
    res_idx_short_set: Set[int],
    res_idx_mid_set: Set[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(times_10, db_10)` (`L <-> R` symmetric, degree-`0` after differencing; `v1.1 L94`)."""
    times_10 = np.asarray(fe10["times_10"], dtype=np.float64)
    if times_10.size == 0:
        return times_10, np.empty(0, dtype=np.float64)
    if b1 in res_idx_short_set:
        p_10 = np.asarray(fe10["P10_sh_L"][:, b1], dtype=np.float64) + np.asarray(fe10["P10_sh_R"][:, b1], dtype=np.float64)
        fl_p = float(fe10["floor_10_sh"])
    elif b1 in res_idx_mid_set:
        p_10 = np.asarray(fe10["P10_mid_L"][:, b1], dtype=np.float64) + np.asarray(fe10["P10_mid_R"][:, b1], dtype=np.float64)
        fl_p = float(fe10["floor_10_mid"])
    else:
        p_10 = np.interp(times_10, np.asarray(times, dtype=np.float64), np.asarray(P_tot[:, b1], dtype=np.float64))
        fl_p = float(floor_hom)
    db_10 = 10.0 * np.log10(np.maximum(p_10, 0.0) + max(fl_p, 1e-300))
    return times_10, db_10


def estimate_dc_slow_rise_from_db(
    times_10: np.ndarray,
    db_10: np.ndarray,
    t_det: float,
    prev_off: Optional[float] = None,
    diag_out: Optional[Dict[str, Any]] = None,
) -> float:
    """`S2-T4` slow-rise onset backtracking `(t_foot, t_peak_m6, tau_rise)` (`v1.1 L95-L97`, `E92-G7`)."""
    t_det_f = float(t_det)
    n_10 = int(times_10.size)
    if n_10 == 0 or int(db_10.size) != n_10:
        if diag_out is not None:
            diag_out["n_dc_bt_skip_rise"] = int(diag_out.get("n_dc_bt_skip_rise", 0)) + 1
        return t_det_f

    i_det = int(np.argmin(np.abs(times_10 - t_det_f)))

    # Forward peak walk up to `+360 ms` (`36` hops), stopping on `> 0.5 dB` dip
    ipk = i_det
    db_pk = float(db_10[i_det])
    j_hi = min(n_10 - 1, i_det + 36)
    for j in range(i_det + 1, j_hi + 1):
        vj = float(db_10[j])
        if vj >= db_pk - 0.5:
            if vj > db_pk:
                db_pk = vj
                ipk = j
        else:
            break

    # Backward foot walk up to `-360 ms` (`36` hops), stopping on `> 0.5 dB` rebound
    i_foot = i_det
    db_foot = float(db_10[i_det])
    j_lo = max(0, i_det - 36)
    for j in range(i_det - 1, j_lo - 1, -1):
        vj = float(db_10[j])
        if vj <= db_foot + 0.5:
            if vj < db_foot:
                db_foot = vj
                i_foot = j
        else:
            break

    rise_db = db_pk - db_foot
    t_foot = float(times_10[i_foot])
    t_peak_m6: Optional[float] = None
    if rise_db >= 6.0 and ipk > i_foot:
        lvl = db_pk - 6.0
        for j in range(ipk - 1, i_foot - 1, -1):
            vj = float(db_10[j])
            if vj <= lvl:
                denom = float(db_10[j + 1]) - vj
                frac = ((lvl - vj) / denom) if denom > 1e-12 else 0.0
                t_peak_m6 = float(times_10[j]) + frac * float(times_10[j + 1] - times_10[j])
                break

    tau_rise = (t_peak_m6 - t_foot) if t_peak_m6 is not None else -1.0
    if rise_db < 6.0 or t_peak_m6 is None or tau_rise < 0.060 or (ipk - i_foot) < 6 or i_det <= i_foot:
        if diag_out is not None:
            diag_out["n_dc_bt_skip_rise"] = int(diag_out.get("n_dc_bt_skip_rise", 0)) + 1
        return t_det_f

    max_step = float(np.max(np.diff(db_10[i_foot : i_det + 1])))
    if max_step >= 4.5:
        if diag_out is not None:
            diag_out["n_dc_bt_skip_steep"] = int(diag_out.get("n_dc_bt_skip_steep", 0)) + 1
        return t_det_f

    thr_db = max(db_foot + 3.0, db_pk - 10.0)
    if float(db_10[i_det]) <= thr_db:
        t_cross = float(times_10[i_det])
    else:
        t_cross = t_foot
        for j in range(i_det - 1, i_foot - 1, -1):
            vj = float(db_10[j])
            if vj <= thr_db:
                denom = float(db_10[j + 1]) - vj
                frac = ((thr_db - vj) / denom) if denom > 1e-12 else 0.0
                t_cross = float(times_10[j]) + frac * float(times_10[j + 1] - times_10[j])
                break

    min_allowed = max(0.0, t_det_f - 0.260, (float(prev_off) + 0.010) if prev_off is not None else 0.0)
    if t_det_f >= min_allowed:
        on_s = float(min(t_det_f, max(min_allowed, t_cross)))
    else:
        on_s = float(min_allowed)

    if on_s < t_det_f - 1e-4 and diag_out is not None:
        diag_out["n_dc_bt_fire"] = int(diag_out.get("n_dc_bt_fire", 0)) + 1
        pb_list = diag_out.get("dc_bt_pullback_ms")
        if isinstance(pb_list, list):
            pb_list.append(float((t_det_f - on_s) * 1000.0))
    return on_s


def estimate_dc_slow_rise_onset(
    k_new: int,
    t_det: float,
    b1: int,
    fe10: Mapping[str, Any],
    times: np.ndarray,
    P_tot: np.ndarray,
    floor_hom: float,
    res_idx_short_set: Set[int],
    res_idx_mid_set: Set[int],
    prev_off: Optional[float] = None,
    diag_out: Optional[Dict[str, Any]] = None,
) -> float:
    """`S2-T4` onset wrapper combining `select_dc_10ms_db_curve` and `estimate_dc_slow_rise_from_db`."""
    _ = int(k_new)
    times_10, db_10 = select_dc_10ms_db_curve(
        b1, fe10, times, P_tot, floor_hom, res_idx_short_set, res_idx_mid_set,
    )
    return estimate_dc_slow_rise_from_db(times_10, db_10, t_det, prev_off=prev_off, diag_out=diag_out)


def eval_s2_t7_slope_cond(
    is_am: bool,
    age_admit: int,
    h_rel_db: float,
    free_b: Sequence[int],
    pf_rel_db: float,
    t: int,
    hist_map: Mapping[int, float],
) -> bool:
    """`S2-T7` single combined monotone-decay predicate (`v1.1 L101`)."""
    if is_am or age_admit < 6 or h_rel_db > -10.0 or (not free_b) or pf_rel_db > -10.0:
        return False
    if (t - 6) not in hist_map:
        return False
    vals_6 = [float(hist_map[tf]) for tf in range(t - 6, t + 1) if tf in hist_map]
    if len(vals_6) != 7:
        return False
    if (float(h_rel_db) - vals_6[0]) > -6.0:
        return False
    return all((vals_6[j + 1] - vals_6[j]) <= 0.5 for j in range(6))


# =============================================================================
# 2. Single-Match Patched Compilers (`anchor_onset_10ms_flagged`, `track_notes_g06s2`)
# =============================================================================
def get_anchor_onset_10ms_flagged(s3b_mod: Any) -> Any:
    """Compile `anchor_onset_10ms_flagged` once from frozen `g02_s3b.anchor_onset_10ms`.

    Returns `(on_s: float, did_fallback: bool)` where `did_fallback` is `True` strictly on the
    `L470-L471` (`chosen_res is None or not chosen_bands`), `L495-L496` (`w_lo_use >= w_hi`),
    and `L512-L513` (`tau_50 is None`) branches, and `False` on a genuine `s50` hit (`L514`,
    even if `tau_50 == t_det`).
    """
    global _COMPILED_ANCHOR_S2, _COMPILED_ANCHOR_S2_SRC
    if _COMPILED_ANCHOR_S2 is not None:
        return _COMPILED_ANCHOR_S2
    src = inspect.getsource(s3b_mod.anchor_onset_10ms)

    src = _replace_once(
        src,
        "    is_restrike: bool = False,\n) -> float:\n",
        "    is_restrike: bool = False,\n) -> Tuple[float, bool]:\n",
        "a_s2_sig",
    )
    src = _replace_once(
        src,
        "    if chosen_res is None or not chosen_bands:\n"
        "        return t_det\n",
        "    if chosen_res is None or not chosen_bands:\n"
        "        return float(t_det), True\n",
        "a_s2_nores",
    )
    src = _replace_once(
        src,
        "        if w_lo_use >= w_hi:\n"
        "            return float(min(max(t_det, w_lo), w_hi))\n",
        "        if w_lo_use >= w_hi:\n"
        "            return float(min(max(t_det, w_lo), w_hi)), True\n",
        "a_s2_rs",
    )
    src = _replace_once(
        src,
        "    if tau_50 is None:\n"
        "        return float(min(max(t_det, w_lo), w_hi))\n"
        "    return float(tau_50)\n",
        "    if tau_50 is None:\n"
        "        return float(min(max(t_det, w_lo), w_hi)), True\n"
        "    return float(tau_50), False\n",
        "a_s2_t50",
    )

    ns = dict(s3b_mod.__dict__)
    exec(compile(src, "<anchor_onset_10ms_flagged_g06s2>", "exec"), ns)
    _COMPILED_ANCHOR_S2_SRC = src
    _COMPILED_ANCHOR_S2 = ns["anchor_onset_10ms"]
    return _COMPILED_ANCHOR_S2


def get_track_notes_g06s2(par: Dict[str, Any]) -> Any:
    """Compile `track_notes_g06s2` once on top of frozen `g04_s3._COMPILED_TRACK_SRC`."""
    global _COMPILED_TRACK_S2, _COMPILED_TRACK_S2_SRC
    if _COMPILED_TRACK_S2 is not None:
        return _COMPILED_TRACK_S2
    g04_s1 = par["g04_s1"]
    g04_s3 = par["g04_s3"]
    g05_s2 = par["g05_s2"]
    s3b_mod = par["s3b"]
    g04_s3._get_track_notes_g04s3(g04_s1)
    src = str(g04_s3._COMPILED_TRACK_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled g04_s3._COMPILED_TRACK_SRC.")

    anchor_flagged_fn = get_anchor_onset_10ms_flagged(s3b_mod)

    # 1. Signature: add explicit `s2_g06_cfg` and optional `capture_cd_max` (for `ST-3` only)
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s2_g06_cfg: Optional[Any] = None,\n"
        "    capture_cd_max: bool = False,\n) -> Any:\n",
        "s2_sig",
    )

    # 2. Local flags, `_h_segs` buffer, and `G06-S2` diagnostic counters
    src = _replace_once(
        src,
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n",
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n"
        "    _s2_dr_relax = bool(getattr(s2_g06_cfg, 'use_dr_relax', False))\n"
        "    _s2_dc_bt = bool(getattr(s2_g06_cfg, 'use_dc_onset_bt', False))\n"
        "    _s2_fast_ckpt = bool(getattr(s2_g06_cfg, 'use_fast_ckpt', False))\n"
        "    _s2_hinge_mod = bool(getattr(s2_g06_cfg, 'use_hinge_mod_standalone', False))\n"
        "    _s2_slope_rel = bool(getattr(s2_g06_cfg, 'use_online_slope_rel', False))\n"
        "    _h_segs: Dict[int, List[Tuple[float, float, List[Tuple[int, float]]]]] = {}\n"
        "    diag['n_dc_bt_fire'] = 0\n"
        "    diag['n_dc_bt_skip_rise'] = 0\n"
        "    diag['n_dc_bt_skip_steep'] = 0\n"
        "    diag['dc_bt_pullback_ms'] = []\n"
        "    diag['n_slope120_closes'] = 0\n"
        "    diag['n_a2_hinge_eval'] = 0\n"
        "    diag['n_a2_hinge_fire'] = 0\n"
        "    diag['n_a2_hinge_skip_len'] = 0\n"
        "    diag['n_a2_hinge_skip_drop'] = 0\n"
        "    diag['n_a2_hinge_skip_slope'] = 0\n"
        "    diag['n_a2_hinge_skip_fit'] = 0\n"
        "    diag['n_a2_hinge_segs_matched'] = 0\n"
        "    diag['a2_hinge_shift_ms'] = []\n",
        "s2_diag",
    )

    # 3. `S2-T3`: `6` literal peak-relative comparisons across `5` ratios (`E92-G1`)
    src = _replace_once(
        src,
        "        active_k = (pk_t > (40.0 * floor_hom)) & (pk_t >= 0.004 * np.maximum(p_frame_pk_max, floor_hom))\n",
        "        active_k = (pk_t > (40.0 * floor_hom)) & (pk_t >= (0.001 if _s2_dr_relax else 0.004) * np.maximum(p_frame_pk_max, floor_hom))\n",
        "s2_t3_active_k",
    )
    src = _replace_once(
        src,
        "    cd_key_max = np.max(cd_key_mat, axis=1)\n",
        "    cd_key_max = np.max(cd_key_mat, axis=1)\n"
        "    if capture_cd_max:\n"
        "        diag['cd_key_col_max'] = np.max(cd_key_mat, axis=0).tolist() if T > 0 else [0.0] * N_KEYS\n",
        "s2_t3_cd_cap",
    )
    src = _replace_once(
        src,
        "                if (p_res_tot < 0.004 * p_mix_peak) or (p_res_h1 < 0.0015 * h1_mix_max):\n",
        "                if (p_res_tot < (0.001 if _s2_dr_relax else 0.004) * p_mix_peak) or (p_res_h1 < (0.0005 if _s2_dr_relax else 0.0015) * h1_mix_max):\n",
        "s2_t3_step3",
    )
    src = _replace_once(
        src,
        "                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 2.0 * p1_pre) and (sust1_g >= 5.0) and (cd_h1_k >= 0.25):\n",
        "                    if (tb1_post >= 6.0) and (p1_post >= (0.0005 if _s2_dr_relax else 0.002) * h1_post_max) and (p1_post >= 2.0 * p1_pre) and (sust1_g >= 5.0) and (cd_h1_k >= 0.25):\n",
        "s2_t3_step5a_g",
    )
    src = _replace_once(
        src,
        "                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 1.10 * p1_pre) and (sust1_db >= 3.0):\n",
        "                    if (tb1_post >= 6.0) and (p1_post >= (0.0005 if _s2_dr_relax else 0.002) * h1_post_max) and (p1_post >= 1.10 * p1_pre) and (sust1_db >= 3.0):\n",
        "s2_t3_step5a_u",
    )
    src = _replace_once(
        src,
        "                        if float(np.max(p_raw_res[ki_r, :4])) < (p_mix_frame_max - 28.0):\n",
        "                        if float(np.max(p_raw_res[ki_r, :4])) < (p_mix_frame_max - (34.0 if _s2_dr_relax else 28.0)):\n",
        "s2_t3_step8",
    )

    # 4. `S2-T4`: dual-clock `10 ms` slow-rise onset backtrack strictly at `g04_s1:L1460` (`16` spaces, `E92-G1`)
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
        "                if _s2_dc_bt:\n"
        "                    on_s, _did_fb = _anchor_onset_10ms_flagged(\n"
        "                        k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,\n"
        "                        pol_unit=pol_unit, w_h=w_h, fe10=fe10,\n"
        "                        key_h10=key_h10, key_h6=key_h6,\n"
        "                        res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                        bmask_guard=bmask_guard, active=active, finished_events=finished_events,\n"
        "                        fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,\n"
        "                    )\n"
        "                    if not _did_fb:\n"
        "                        if abs(on_s - t_det) > 1e-4:\n"
        "                            diag[\"n_s50_snaps\"] += 1\n"
        "                    elif (t > first_act) and (float(sf_tot[t]) < 0.30):\n"
        "                        on_s = _estimate_dc_slow_rise_onset(\n"
        "                            k_new=k_new, t_det=t_det, b1=b1_n,\n"
        "                            fe10=fe10, times=times, P_tot=P_tot, floor_hom=floor_hom,\n"
        "                            res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                            prev_off=last_key_close_s.get(k_new, None),\n"
        "                            diag_out=diag,\n"
        "                        )\n"
        "                else:\n"
        "                    on_s = anchor_onset_10ms(\n"
        "                        k_new=k_new, t_det=t_det, t_next_s=t_next_s, dur_s=dur_s,\n"
        "                        pol_unit=pol_unit, w_h=w_h, fe10=fe10,\n"
        "                        key_h10=key_h10, key_h6=key_h6,\n"
        "                        res_idx_short_set=res_idx_short_set, res_idx_mid_set=res_idx_mid_set,\n"
        "                        bmask_guard=bmask_guard, active=active, finished_events=finished_events,\n"
        "                        fl2=fl2, w_lo=w_lo, w_hi=w_hi, w0_lo=w0_lo, is_restrike=False,\n"
        "                    )\n"
        "                    if abs(on_s - t_det) > 1e-4:\n"
        "                        diag[\"n_s50_snaps\"] += 1\n",
        "s2_t4_anchor",
    )

    # 5. `S2-T6` unclipped `h_raw` capture + `S2-T7` dual-site `slope120_cnt` init (`E92-G6`)
    src = _replace_once(
        src,
        "            \"p_fast_hist_db\": [(t, 0.0)],\n"
        "            \"h_hist_db\": [(t, 0.0)],\n"
        "            \"low_cnt\": 0,\n"
        "            \"pf_low_cnt\": 0,\n"
        "            \"steep_cnt\": 0,\n"
        "            \"rev_cnt\": 0,\n"
        "            \"tb_low_cnt\": 0,\n",
        "            \"p_fast_hist_db\": [(t, 0.0)],\n"
        "            \"h_hist_db\": [(t, 0.0)],\n"
        "            \"h_raw\": [(int(t), float(max(h_est, fl2)))] if _s2_hinge_mod else [],\n"
        "            \"low_cnt\": 0,\n"
        "            \"pf_low_cnt\": 0,\n"
        "            \"steep_cnt\": 0,\n"
        "            \"slope120_cnt\": 0,\n"
        "            \"rev_cnt\": 0,\n"
        "            \"tb_low_cnt\": 0,\n",
        "s2_admit_init",
    )
    src = _replace_once(
        src,
        "                \"p_fast_hist_db\": [(t, 0.0)],\n"
        "                \"h_hist_db\": [(t, 0.0)],\n"
        "                \"low_cnt\": 0, \"pf_low_cnt\": 0, \"steep_cnt\": 0, \"rev_cnt\": 0, \"tb_low_cnt\": 0,\n",
        "                \"p_fast_hist_db\": [(t, 0.0)],\n"
        "                \"h_hist_db\": [(t, 0.0)],\n"
        "                \"h_raw\": [(int(t), float(max(h_sep, fl2)))] if _s2_hinge_mod else [],\n"
        "                \"low_cnt\": 0, \"pf_low_cnt\": 0, \"steep_cnt\": 0, \"slope120_cnt\": 0, \"rev_cnt\": 0, \"tb_low_cnt\": 0,\n",
        "s2_restrike_init",
    )
    src = _replace_once(
        src,
        "                st[\"h_hist_db\"].append((t, h_rel_db))\n",
        "                st[\"h_hist_db\"].append((t, h_rel_db))\n"
        "                if _s2_hinge_mod:\n"
        "                    st[\"h_raw\"].append((int(t), float(h_now)))\n",
        "s2_s4_hraw",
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
        "        if _s2_hinge_mod:\n"
        "            _h_segs.setdefault(k, []).append((t_on_s, off_clamped, st.get(\"h_raw\", [])))\n",
        "s2_close_hseg",
    )

    # 6. `S2-T7`: online `120 ms` monotone-decay slope release (`g04_s1:L2150`, outer `else:` reset)
    src = _replace_once(
        src,
        "                    st[\"steep_cnt\"] = 0\n"
        "                    st[\"tb_low_cnt\"] = 0\n",
        "                    st[\"steep_cnt\"] = 0\n"
        "                    st[\"slope120_cnt\"] = 0\n"
        "                    st[\"tb_low_cnt\"] = 0\n",
        "s2_t7_swell_reset",
    )
    src = _replace_once(
        src,
        "                    # (c) Standard slow-decay close (+ `F-P2` diffuse-subtracted `dir_ratio <= 0.03` inside `if`!)\n",
        "                    # (b2) `S2-T7` online `120 ms` monotone-decay slope release\n"
        "                    if _s2_slope_rel:\n"
        "                        if _eval_s2_t7_slope_cond(is_am, age_admit, h_rel_db, free_b, pf_rel_db, t, hist_map):\n"
        "                            st[\"slope120_cnt\"] += 1\n"
        "                        else:\n"
        "                            st[\"slope120_cnt\"] = 0\n"
        "                        if st[\"slope120_cnt\"] >= 2:\n"
        "                            _close_note(k, max(st[\"onset_s\"] + 0.04, t_s - 0.02), t)\n"
        "                            just_closed.add(k)\n"
        "                            diag[\"n_slope120_closes\"] += 1\n"
        "                            continue\n"
        "                    # (c) Standard slow-decay close (+ `F-P2` diffuse-subtracted `dir_ratio <= 0.03` inside `if`!)\n",
        "s2_t7_step4",
    )

    # 7. `S2-T5`: faster online checkpoint release (`g04_s1:L2347, L2360`)
    src = _replace_once(
        src,
        "        need_checkpoint = (not is_disc) and (not stag_found) and (not has_res_trig) and bool(active) and ((t - last_solve_f) >= 40) and (frame_db[t] >= -30.0)\n",
        "        need_checkpoint = (not is_disc) and (not stag_found) and (not has_res_trig) and bool(active) and ((t - last_solve_f) >= (12 if _s2_fast_ckpt else 40)) and (frame_db[t] >= -30.0)\n",
        "s2_t5_hops",
    )
    src = _replace_once(
        src,
        "                    if h_rel <= -12.0:\n",
        "                    if h_rel <= (-10.0 if _s2_fast_ckpt else -12.0):\n",
        "s2_t5_hrel",
    )

    # 8. `S2-T6`: standalone frozen `Hinge-Off mod` in-place post-loop, strictly pre-`assign_tracks_s3b`
    src = _replace_once(
        src,
        "    tracked = assign_tracks_s3b(finished_events)\n",
        "    if _s2_hinge_mod and finished_events:\n"
        "        _h_st = _refine_offsets_hinge_g05s2(finished_events, _h_segs, times, fl2, 'mod')\n"
        "        for _hk, _hv in _h_st.items():\n"
        "            diag[_hk] = _hv\n"
        "    tracked = assign_tracks_s3b(finished_events)\n",
        "s2_t6_hinge",
    )

    ns = dict(g04_s1.__dict__)
    ns["_is_flanked_12"] = g04_s3.is_flanked_12
    ns["_eval_b2_cand"] = g04_s3.eval_b2_candidate
    ns["_eval_d2_cand"] = g04_s3.eval_d2_candidate
    ns["_anchor_onset_10ms_flagged"] = anchor_flagged_fn
    ns["_estimate_dc_slow_rise_onset"] = estimate_dc_slow_rise_onset
    ns["_eval_s2_t7_slope_cond"] = eval_s2_t7_slope_cond
    ns["_refine_offsets_hinge_g05s2"] = g05_s2.refine_offsets_hinge_g05s2
    exec(compile(src, "<track_notes_g06s2>", "exec"), ns)
    _COMPILED_TRACK_S2_SRC = src
    _COMPILED_TRACK_S2 = ns["track_notes_g04s1"]
    return _COMPILED_TRACK_S2


# =============================================================================
# 3. Public Entrypoint (`run_g06s2_track`)
# =============================================================================
def run_g06s2_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    arm: str,
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs_by_mp: Optional[Mapping[int, Tuple[Any, Any, Any, Any, Any]]] = None,
    s2b_up6: Optional[Tuple[Any, Any, Any, Any, Any, Any]] = None,
    use_compiled_for_default: bool = False,
    capture_cd_max: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run one `G06-S2` Track A arm with `proxy_cache = None` default & fresh `s3a_cache = {}`.

    Note: `D15` clustering (`g04_s2.cluster_events_s2b`) and (for `S2-REF-S2B`) `apply_post_d15_hinge_g05s2`
    are called immediately after this function by the evaluator, mirroring `eval_g06_dev.py:L1358-L1401`.
    """
    if arm not in ALL_TRACK_A_ARMS:
        raise ValueError(f"Unknown Track A arm: {arm!r}")
    g04_s3 = par_full["g04_s3"]
    g05_s2 = par_full["g05_s2"]
    g03_s2 = par_full["g03_s2"]

    if arm == "S2-REF-S2B":
        up6 = s2b_up6 if s2b_up6 is not None else make_g06s2_s2b_ref_cfgs(par_full["g05_s3"], par_full)
        u_s3b, u_g4, u_s2, u_s3, u_s1, u_s2g = up6
        s2_par = {k: par_full[k] for k in par_full if k not in ("g05_s2", "g05_s3")}
        return g05_s2.run_g05s2_track(
            wav=wav, bank=bank, cal=cal,
            s2_cfg=u_s2, s3b_cfg=u_s3b, g4_cfg=u_g4, s3_cfg=u_s3,
            s1_cfg=u_s1, s2_g05_cfg=u_s2g,
            parents=s2_par, fe_in=fe_in, fe10_in=fe10_in,
            return_grid=bool(return_grid), proxy_cache=proxy_cache,
        )

    cfg_s2 = TRACK_A_CFG_BY_ARM[arm]
    mp = int(cfg_s2.max_poly_override)
    if b3_cfgs_by_mp is not None and mp in b3_cfgs_by_mp:
        s3b_c, g4_c, s2_c, s3_c, f3_c = b3_cfgs_by_mp[mp]
    else:
        s3b_c, g4_c, s2_c, s3_c, f3_c = make_g06s2_b3_cfgs(ev6, g04_s3, s3_par, max_poly=mp)

    if arm == "S2-0" and (not use_compiled_for_default) and (not capture_cd_max):
        return g04_s3.run_g04s3_track(
            wav=wav, bank=bank, cal=cal,
            s2_cfg=s2_c, s3b_cfg=s3b_c, g4_cfg=g4_c, s3_cfg=s3_c,
            parents=s3_par, fe_in=fe_in, fe10_in=fe10_in,
            return_grid=bool(return_grid), proxy_cache=proxy_cache, nmf_model_in=None,
        )

    g04_s2 = s3_par["g04_s2"]
    g04_s3.validate_triple_caller_guard(s3b_c, g4_c, s2_c, g04_s2)
    g03_s2.assert_cal_compatible(cal, require_g03=True)
    fe = fe_in if fe_in is not None else s3_par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)

    proxy = g04_s3.S3aProxyG04S3(
        s3_par, s2_cfg=s2_c, f3_cfg=f3_c, s3_cfg=s3_c,
        nmf_model=None, causal_builder=None, proxy_cache=proxy_cache,
    )
    call_parents = {
        "b1": s3_par["b1"],
        "s1b": s3_par["s1b"],
        "s2b": s3_par["s2b"],
        "s3a": proxy,
        "s3b": s3_par["s3b"],
    }
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    tr_fn = get_track_notes_g06s2(par_full)
    ev_raw, grid_100, tr_diag = tr_fn(
        wav, bank, cal, cfg=s3b_c, return_frame_grid_100ms=bool(return_grid),
        parents=call_parents, fe_in=fe, fe10_in=fe10_in,
        s3a_cache=fresh_cache, return_diagnostics=True,
        g4_cfg=g4_c, s3_cfg=s3_c, s2_g06_cfg=cfg_s2, capture_cd_max=bool(capture_cd_max),
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "arm": arm,
        "s2_g06_cfg": dataclasses.asdict(cfg_s2),
        "max_poly": mp,
        "causality": cfg_s2.causality_tag(),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag),
    }
    return events, grid_100, diag


def run_g06s2_track_clustered(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    fe: Optional[Dict[str, Any]],
    fe10: Optional[Dict[str, Any]],
    arm: str,
    need_cluster: bool,
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs_by_mp: Optional[Mapping[int, Tuple[Any, Any, Any, Any, Any]]] = None,
    s2b_up6: Optional[Tuple[Any, Any, Any, Any, Any, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """Run Track A arm + frozen `D15` clustering (and `post_d15` hinge for `S2-REF-S2B`)."""
    ev_pre, _, dg = run_g06s2_track(
        wav=wav, bank=bank, cal=cal, arm=arm,
        s3_par=s3_par, par_full=par_full, ev6=ev6,
        fe_in=fe, fe10_in=fe10, return_grid=False,
        proxy_cache=proxy_cache, b3_cfgs_by_mp=b3_cfgs_by_mp, s2b_up6=s2b_up6,
    )
    inv_delta = 0.0
    if arm == "S2-REF-S2B":
        g05_s2 = par_full["g05_s2"]
        if need_cluster:
            cl, inv = par_full["g04_s2"].cluster_events_s2b(wav, ev_pre, bank, cal, s3_par, fe=fe, variants=("D15",))
            ev_cl = cl["D15"]
            inv_delta = float(inv)
        else:
            ev_cl = ev_pre
        dg_fin = copy.deepcopy(dg)
        ev_fin = par_full["g03_s2"].strip_events(g05_s2.apply_post_d15_hinge_g05s2(ev_cl, dg_fin))
        tr_d = dg_fin.get("tracker", {})
        _pd_pend = "_post" + "_d15_pending"
        _pd_map = "_post" + "_d15_hinge_map"
        assert not tr_d.get(_pd_pend, False), "S2-REF-S2B pending hinge flag still True!"
        tr_d.pop(_pd_map, None)
        tr_d.pop(_pd_pend, None)
        return ev_fin, dg_fin, inv_delta

    if need_cluster:
        cl, inv = par_full["g04_s2"].cluster_events_s2b(wav, ev_pre, bank, cal, s3_par, fe=fe, variants=("D15",))
        ev_fin = par_full["g03_s2"].strip_events(cl["D15"])
        inv_delta = float(inv)
    else:
        ev_fin = par_full["g03_s2"].strip_events(ev_pre)
    return ev_fin, dg, inv_delta
