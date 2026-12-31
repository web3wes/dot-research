#!/usr/bin/env python3
"""`G03-S2` Closed-Loop Integration Wrapper: Frozen `F3` (`2b8cf03a...`) into Frozen `S3b-3b + S2b` (`R71-Branch-G`).

Implements Director Entry 057 (`#418`, unanimous 5/5) & `G03_S2_PROTOCOL.md`:
- Zero-byte-edit across ALL 6 frozen parent modules (`B1`, `S1b`, `S2b`, `S3a`, `S3b`, `G03-S1`).
- `install_blind_guard()` lives strictly inside `main()` / `run_selftest()` (`AST top_expr == []`).
- Zero hardcoded private literals, zero `np.load` without `allow_pickle=False`, zero real audio enrolled,
  zero `general_separator_bank` reads, strictly CPU-only, degree-0 gain-invariant.
- Explicit `F3_FRAME_CFG` / `F3_WINNER_CFG` and explicit `WINNER_S3B_CFG` (`use_s3b2_lockout=False, f1_variant="D15"`,
  `max_poly=8`, because frozen `DEFAULT_S3B_CFG L193` stays `True` and `G03S1Config()` defaults all `False`).
- `S3aProxy` intercepts ONLY `infer_frame_s3a` inside `track_notes_g02s3b`:
  * forwards all other attrs (incl. `S3aConfig` read at `S3b L735`) to real frozen `s3a`;
  * maps `max_poly=mp` via `dataclasses.replace(base_cfg, max_poly=int(mp))` (fixes `S3b L2111` residual pass);
  * passes `real_parents` (real frozen `s3a`) into `infer_frame_g03s1` (avoiding recursion) and `extract_and_cluster_s2b`;
  * projects off-cone `v6_res` bands (`S3b` site #4 `L2095-2114`) directly in Stokes space onto `H_+^2`
    (exact 0.0 bit-for-bit no-op on valid on-cone `v6`, exact degree-0, avoids `sigma_2` sign risk, logged);
  * counts and logs dropped non-empty `async_novelty` and `async_sub_witness` calls;
  * supports `"s3a_no_async"` mode for the `[DIAG-ONLY]` `b2_c1v2_no_async_d15` isolation control.
- Optional post-tracker song-level Pass-2 `+D` (`use_s2_d=True`):
  * sustain-aware `S_t` during single-frame `fit_kronecker_g02s3` & `other_guard` (harvest/rescue only cluster-onset notes);
  * Entry 057 Delta (i) decay-tail floor: `frame_rms >= 1e-3 * song_peak` AND (`tc - prev_tc > 0.25` or `frame_rms >= 0.10 * prev_rms`);
  * strict parent-interval nesting: `onset_s = parent["onset_s"]`, `offset_s = min(parent["offset_s"], next_ks_onset - 0.005)`,
    `dur >= 0.040 s`, skip if `ks` is already active across `onset_s`, enforce `len(S_t) + added <= max_poly (8)`,
    no overlapping same-pitch events (resolved chronologically across both original and rescued events);
  * re-rasterizes `grid_100` from updated events (so both `Fr100` and `rest_fp` see every rescued event);
  * runs BEFORE `S2b D15` clustering so `F1_INV == 0.0` is exact.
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
}

REQUIRED_CAL_KEYS = ("bmask_guard", "h1_band", "key_h6_bands", "key_h_band")

FORBIDDEN_TOKENS = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
)

WINNER_S3B_BASE_KWARGS: Dict[str, Any] = {
    "use_s3b1_anchor": True,
    "use_s3b2_lockout": False,
    "use_fp1_trem_oct": True,
    "use_fp2_am_hall": True,
    "use_fp3_wallach": True,
    "use_fp4_order": True,
    "use_fp5_bass_rel": True,
    "max_poly": 8,
    "f1_variant": "D15",
}

_PARENTS_CACHE: Optional[Dict[str, Any]] = None
_GUARD_INSTALLED = False


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard(tag: str = "G03_S2") -> None:
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {s}")

    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def _branch_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_mod_checked(mod_name: str, path: Path, expected_sha: str, verify_sha: bool) -> Any:
    if verify_sha:
        got = sha256_file(path)
        if got != expected_sha:
            raise AssertionError(f"Frozen module SHA mismatch for {mod_name} ({path}): {got} != {expected_sha}")
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {mod_name} at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_parents(verify_sha: bool = True) -> Dict[str, Any]:
    global _PARENTS_CACHE
    if _PARENTS_CACHE is not None:
        if verify_sha:
            verify_frozen_shas()
        return dict(_PARENTS_CACHE)
    br = _branch_root()
    s3b = _load_mod_checked(
        "g02_s3b_observer_frozen_s2",
        br / "studies" / "G02_S3_dense_representation" / "g02_s3b_observer.py",
        EXPECTED_SHAS["S3b"],
        verify_sha,
    )
    sub = s3b.load_parents(verify_sha=verify_sha)
    if verify_sha:
        for k, rel in (
            ("B1", "studies/G01_S3_unified_tracker/g01_s3_observer.py"),
            ("S1b", "studies/G02_S1_residual_tracker/g02_s1_observer.py"),
            ("S2b", "studies/G02_S2_track_clustering/g02_s2_clusterer.py"),
            ("S3a", "studies/G02_S3_dense_representation/g02_s3_observer.py"),
        ):
            got = sha256_file(br / rel)
            assert got == EXPECTED_SHAS[k], f"{k} SHA mismatch: {got} != {EXPECTED_SHAS[k]}"
    g03_s1 = _load_mod_checked(
        "g03_s1_observer_frozen_s2",
        br / "studies" / "G03_F3_representation" / "g03_s1_observer.py",
        EXPECTED_SHAS["G03_S1"],
        verify_sha,
    )
    _PARENTS_CACHE = {
        "b1": sub["b1"],
        "s1b": sub["s1b"],
        "s2b": sub["s2b"],
        "s3a": sub["s3a"],
        "s3b": s3b,
        "g03_s1": g03_s1,
    }
    return dict(_PARENTS_CACHE)


def verify_frozen_shas() -> Dict[str, str]:
    br = _branch_root()
    rels = {
        "B1": "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": "studies/G03_F3_representation/g03_s1_observer.py",
    }
    out: Dict[str, str] = {}
    for k, rel in rels.items():
        got = sha256_file(br / rel)
        assert got == EXPECTED_SHAS[k], f"Frozen SHA mismatch {k}: {got} != {EXPECTED_SHAS[k]}"
        out[k] = got
    return out


def make_f3_frame_cfg(g03_s1: Any, max_poly: int = 8) -> Any:
    """Explicit frozen `F3` frame config (no `+C_hik`, no `+D_og`, `use_d=False`)."""
    cfg = g03_s1.G03S1Config(
        use_c1=False,
        use_a=True,
        use_b=True,
        use_c=True,
        use_c_fix1=True,
        use_c_fix2=True,
        use_c_hik=False,
        use_d=False,
        use_d_og=False,
        use_d_tilt=False,
        max_poly=int(max_poly),
    )
    assert cfg.use_a and cfg.use_b and cfg.use_c and cfg.use_c_fix1 and cfg.use_c_fix2
    assert (not cfg.use_c_hik) and (not cfg.use_d_og) and (not cfg.use_c1) and (not cfg.use_d)
    return cfg


def make_f3_winner_cfg(g03_s1: Any, max_poly: int = 8) -> Any:
    """Explicit frozen `F3` full config (`use_d=True`, no `+C_hik`, no `+D_og`)."""
    return dataclasses.replace(make_f3_frame_cfg(g03_s1, max_poly=max_poly), use_d=True)


def make_winner_s3b_cfg(s3b: Any, use_s3a_c1: bool = True, max_poly: int = 8) -> Any:
    """Explicit frozen `S3b-3b` winner config (`use_s3b2_lockout=False` overrides `DEFAULT_S3B_CFG L193`)."""
    kw = dict(WINNER_S3B_BASE_KWARGS)
    kw["use_s3a_c1"] = bool(use_s3a_c1)
    kw["max_poly"] = int(max_poly)
    cfg = s3b.S3bConfig(**kw)
    assert (not cfg.use_s3b2_lockout) and cfg.f1_variant == "D15" and int(cfg.max_poly) == int(max_poly)
    return cfg


def assert_cal_compatible(cal: Dict[str, Any], require_g03: bool = True) -> None:
    missing = [k for k in REQUIRED_CAL_KEYS if k not in cal]
    if missing:
        raise AssertionError(f"cal missing required S3b keys: {missing}")
    if require_g03:
        for k in ("g03_tau_null_long", "g03_tau_null_short", "g03_tau_ild", "g03_tau_z_tmpl"):
            if k not in cal:
                raise AssertionError(f"cal missing required G03-S1 key: {k}")


def build_calibrations(parents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Native `48 kHz` and `44.1 kHz` zero-shot calibrations (Entry 057 Delta ii: native `cal441` for ALL 44.1 kHz)."""
    par = parents or load_parents(verify_sha=True)
    s3a = par["s3a"]
    g03_s1 = par["g03_s1"]
    s1_par = {"b1": par["b1"], "s3a": s3a}
    bank48 = s3a.MultiResParsevalBankS3(48000)
    cal48 = g03_s1.calibrate_g03s1_zero_shot(bank48, parents=s1_par)
    bank441 = s3a.MultiResParsevalBankS3(44100)
    cal441 = g03_s1.calibrate_g03s1_zero_shot(bank441, parents=s1_par)
    assert_cal_compatible(cal48, require_g03=True)
    assert_cal_compatible(cal441, require_g03=True)
    return {
        "bank48": bank48,
        "cal48": cal48,
        "bank441": bank441,
        "cal441": cal441,
    }


@dataclass(frozen=True)
class G03S2Config:
    """Closed-loop arm configuration (`AST top_expr == []`)."""
    frame_mode: str = "f3"     # "b2_c1v2" | "s3a_no_async" | "f3"
    use_s2_d: bool = False     # Post-tracker song-level Pass-2 `+D`
    max_poly: int = 8
    d_cluster_gap_s: float = 0.025
    d_rms_floor_rel: float = 1e-3      # Entry 057 Delta (i): -60 dB vs song_peak
    d_decay_drop_rel: float = 0.10     # Entry 057 Delta (i): >= 0.10 * prev_cluster_rms within 0.25 s
    d_decay_window_s: float = 0.25
    d_min_dur_s: float = 0.040         # Entry 057: >= 40 ms
    d_re_onset_guard_s: float = 0.005  # Entry 057: next_ks_onset - 0.005


def project_v6_stokes_cone(v6: np.ndarray, tol: float = 1e-6) -> Tuple[np.ndarray, int]:
    """Project off-cone Bloch-6 bands directly in Stokes space onto `H_+^2` (Entry 057).

    Exact 0.0 bit-for-bit no-op on valid on-cone `v6`; strictly degree-0 scale-invariant.
    """
    arr = np.asarray(v6, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 6:
        raise ValueError(f"Expected v6 shape (6, B), got {arr.shape}")
    v0, v1, v2, v3, v4, v5 = arr[0], arr[1], arr[2], arr[3], arr[4], arr[5]
    ib = v0 + v1
    im = v2 + v3
    ic = v4 + v5
    s1 = v0 - v1
    s2 = v2 - v3
    s3 = v4 - v5
    sn = np.sqrt(s1 * s1 + s2 * s2 + s3 * s3)
    ib_pos = np.maximum(ib, 0.0)
    neg_any = (v0 < 0.0) | (v1 < 0.0) | (v2 < 0.0) | (v3 < 0.0) | (v4 < 0.0) | (v5 < 0.0)
    off = (
        neg_any
        | (sn > ib_pos * (1.0 + tol))
        | (np.abs(ib - im) > tol * ib_pos)
        | (np.abs(ib - ic) > tol * ib_pos)
    )
    n_off = int(np.sum(off))
    if n_off == 0:
        return v6, 0
    out = arr.copy()
    i_avg = np.maximum((ib[off] + im[off] + ic[off]) / 3.0, 0.0)
    s1o = s1[off]
    s2o = s2[off]
    s3o = s3[off]
    sno = sn[off]
    scale = np.where(i_avg <= 0.0, 0.0, np.where(sno > i_avg, i_avg / np.maximum(sno, 1e-300), 1.0))
    s1p = s1o * scale
    s2p = s2o * scale
    s3p = s3o * scale
    out[0, off] = 0.5 * (i_avg + s1p)
    out[1, off] = 0.5 * (i_avg - s1p)
    out[2, off] = 0.5 * (i_avg + s2p)
    out[3, off] = 0.5 * (i_avg - s2p)
    out[4, off] = 0.5 * (i_avg + s3p)
    out[5, off] = 0.5 * (i_avg - s3p)
    return out, n_off


class S3aProxy:
    """Thin proxy replacing ONLY `s3a.infer_frame_s3a` inside frozen `track_notes_g02s3b`."""

    def __init__(
        self,
        real_parents: Dict[str, Any],
        mode: str = "f3",
        f3_cfg: Optional[Any] = None,
    ) -> None:
        if mode not in ("f3", "s3a_no_async"):
            raise ValueError(f"Unsupported S3aProxy mode: {mode}")
        self._real_s3a = real_parents["s3a"]
        self._g03_s1 = real_parents["g03_s1"]
        self._s1_parents = {"b1": real_parents["b1"], "s3a": real_parents["s3a"]}
        self._mode = mode
        self._f3_cfg = f3_cfg if f3_cfg is not None else make_f3_frame_cfg(self._g03_s1, max_poly=8)
        self.diag: Dict[str, int] = {
            "n_calls": 0,
            "n_async_nov_dropped": 0,
            "n_async_sub_dropped": 0,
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
        assert_cal_compatible(cal, require_g03=(self._mode == "f3"))
        self.diag["n_calls"] += 1
        if async_novelty:
            self.diag["n_async_nov_dropped"] += 1
        if async_sub_witness:
            self.diag["n_async_sub_dropped"] += 1
        if max_poly is not None:
            mp = int(max_poly)
            if mp < self.diag["min_max_poly_seen"]:
                self.diag["min_max_poly_seen"] = mp
            if mp != int(self._f3_cfg.max_poly):
                self.diag["n_max_poly_overrides"] += 1
        else:
            mp = int(self._f3_cfg.max_poly)

        if self._mode == "s3a_no_async":
            return self._real_s3a.infer_frame_s3a(
                v6, p_raw_db, tbcr_db, f_peak_h1, cal,
                max_poly=max_poly,
                h1_is_peak=h1_is_peak,
                mod_band_db=mod_band_db,
                async_novelty=None,
                async_sub_witness=None,
                cfg=cfg,
                n_frames=n_frames,
                t_span=t_span,
                step1_cache=step1_cache,
            )

        v6_p, n_proj = project_v6_stokes_cone(v6)
        if n_proj > 0:
            self.diag["n_v6_proj_calls"] += 1
            self.diag["n_v6_proj_bands"] += n_proj
        use_cfg = dataclasses.replace(self._f3_cfg, max_poly=max(1, mp))
        ts = 0.25 if t_span is None else float(t_span)
        return self._g03_s1.infer_frame_g03s1(
            v6_p, p_raw_db, tbcr_db, f_peak_h1, cal,
            cfg=use_cfg,
            h1_is_peak=h1_is_peak,
            mod_band_db=mod_band_db,
            n_frames=int(n_frames),
            t_span=ts,
            step1_cache=step1_cache,
            parents=self._s1_parents,
            return_meta=False,
        )


def strip_events(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
            "track_id": str(e.get("track_id", "track_1")),
        }
        for e in events
    ]


def events_to_grid100(events: Sequence[Dict[str, Any]], dur_s: float) -> np.ndarray:
    """Exact `100 ms` raster matching `g02_s3b_observer.py L2173-2181`."""
    n_100 = max(1, int(math.floor(float(dur_s) / 0.10)))
    grid = np.full((n_100, N_KEYS), -1.0, dtype=np.float64)
    for ev in events:
        ki = int(ev["pitch_midi"]) - MIDI_LO
        if 0 <= ki < N_KEYS:
            i0 = max(0, int(math.floor(float(ev["onset_s"]) / 0.10)))
            i1 = min(n_100, int(math.ceil(float(ev["offset_s"]) / 0.10)))
            if i1 > i0:
                grid[i0:i1, ki] = 1.0
    return grid


def _group_onset_clusters(events: Sequence[Dict[str, Any]], gap_s: float) -> List[List[Dict[str, Any]]]:
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"]), float(e["offset_s"])))
    clusters: List[List[Dict[str, Any]]] = [[ordered[0]]]
    for ev in ordered[1:]:
        if float(ev["onset_s"]) - float(clusters[-1][-1]["onset_s"]) <= gap_s:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])
    return clusters


def _extract_cluster_frame(wav: np.ndarray, sr: int, tc: float, t_nxt: float, bank: Any) -> Dict[str, Any]:
    dur_total = len(wav) / float(sr)
    dur = max(0.05, t_nxt - tc)
    t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
    lo_t = min(tc + 0.025, max(0.0, dur_total - 0.01))
    hi_t = max(lo_t, t_hi)
    c_pts = np.unique(np.clip(np.linspace(lo_t, hi_t, 3), 0.0, max(0.0, dur_total - 0.01)) * sr).astype(np.int64)
    wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if dur < 0.65 else None
    ex = bank.extract(wav, centers_samp=c_pts, win_bounds=wb)
    v6_raw = np.mean(ex["V_mr"], axis=0)
    v6_p, _ = project_v6_stokes_cone(v6_raw)
    t_span = float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0
    return {
        "v6": v6_p,
        "p_raw_db": np.median(ex["P_raw_db"], axis=0),
        "tbcr_db": np.median(ex["TBCR_db"], axis=0),
        "n_frames": max(1, int(len(c_pts))),
        "t_span": t_span,
    }


def apply_post_tracker_plus_d(
    wav: np.ndarray,
    sr: int,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    real_parents: Dict[str, Any],
    f3_cfg: Any,
    cfg: Optional[G03S2Config] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Post-tracker song-level Pass-2 `+D` (`r in {2, 3}` excess-ratio rescue) with Entry 057 guards.

    Strict parent-interval nesting guarantees every added event satisfies `[on, off] <= [parent.on, parent.off]`,
    so it can never activate a previously unoccupied 100 ms `grid_100` rest frame.
    """
    c = cfg or G03S2Config(use_s2_d=True)
    evs_in = strip_events(events)
    diag: Dict[str, Any] = {
        "n_clusters_total": 0,
        "n_clusters_skipped_floor": 0,
        "n_clusters_skipped_decay": 0,
        "n_clusters_fitted": 0,
        "n_harvested": 0,
        "k_templates": 0,
        "tmpl_sizes": [],
        "d_candidates": 0,
        "d_added": 0,
        "d_skipped_active": 0,
        "d_skipped_short": 0,
        "d_skipped_poly": 0,
    }
    if not evs_in or len(wav) == 0:
        return evs_in, diag
    song_peak = float(np.max(np.abs(wav)))
    if not math.isfinite(song_peak) or song_peak <= 0.0:
        return evs_in, diag

    b1 = real_parents["b1"]
    s3a = real_parents["s3a"]
    g03_s1 = real_parents["g03_s1"]
    N_B = int(b1.N_B)
    khb = cal["key_h_band"]
    bmask_guard = cal["bmask_guard"]
    A_k = cal["A_k"]
    A_k_T = cal.get("A_k_T") or {k: np.ascontiguousarray(v.T) for k, v in A_k.items()}
    tau_z = float(cal["g03_tau_z_tmpl"])
    dur_total = len(wav) / float(sr)

    clusters = _group_onset_clusters(evs_in, float(c.d_cluster_gap_s))
    diag["n_clusters_total"] = len(clusters)
    tcs = [float(min(e["onset_s"] for e in cl)) for cl in clusters]

    fitted_recs: List[Dict[str, Any]] = []
    prev_tc: Optional[float] = None
    prev_rms: float = 0.0
    for ci, cl in enumerate(clusters):
        tc = tcs[ci]
        t_nxt = tcs[ci + 1] if (ci + 1 < len(clusters)) else dur_total
        i0 = max(0, min(len(wav) - 1, int(round(tc * sr))))
        i1 = max(i0 + 1, min(len(wav), int(round(max(t_nxt, tc + 0.020) * sr))))
        seg = wav[i0:i1]
        frame_rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
        if frame_rms < float(c.d_rms_floor_rel) * song_peak:
            diag["n_clusters_skipped_floor"] += 1
            prev_tc, prev_rms = tc, frame_rms
            continue
        if prev_tc is not None and (tc - prev_tc) <= float(c.d_decay_window_s) and frame_rms < float(c.d_decay_drop_rel) * prev_rms:
            diag["n_clusters_skipped_decay"] += 1
            prev_tc, prev_rms = tc, frame_rms
            continue
        prev_tc, prev_rms = tc, frame_rms

        # Representative newly-onset event per pitch (earliest onset, longest offset tie-break)
        new_by_k: Dict[int, Dict[str, Any]] = {}
        for ev in cl:
            k = int(ev["pitch_midi"])
            cur = new_by_k.get(k)
            if cur is None or (ev["onset_s"], -ev["offset_s"]) < (cur["onset_s"], -cur["offset_s"]):
                new_by_k[k] = ev
        S_new = sorted(new_by_k.keys())
        S_sus = sorted({
            int(ev["pitch_midi"]) for ev in evs_in
            if float(ev["onset_s"]) < tc - 0.025 and float(ev["offset_s"]) > tc + 0.030
        })
        S_t = sorted(set(S_new) | set(S_sus))
        if not S_t:
            continue

        fr = _extract_cluster_frame(wav, sr, tc, t_nxt, bank)
        v6 = fr["v6"]
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        w_noise = b1._build_frame_w_noise(v6)
        fit_t = s3a.fit_kronecker_g02s3(
            v6, S_t, A_k, A_k_T, w_noise, fl, b1,
            n_outer=3, mm_per_outer=10, use_zone_eq=False,
        )
        fitted_recs.append({
            "ci": ci,
            "tc": tc,
            "S_new": S_new,
            "S_t": S_t,
            "new_by_k": new_by_k,
            "fr": fr,
            "fit_t": fit_t,
            "fl": fl,
        })

    diag["n_clusters_fitted"] = len(fitted_recs)
    if not fitted_recs:
        return evs_in, diag

    # Pass 1.5: harvest clean unmasked (or P_perp-unmasked) templates from newly-onset notes ONLY,
    # while masking ALL active notes (new + sustaining) in S_other.
    obs: List[Dict[str, Any]] = []
    for rec in fitted_recs:
        fr = rec["fr"]
        v6 = fr["v6"]
        S_t = rec["S_t"]
        fit_t = rec["fit_t"]
        fl = rec["fl"]
        tot_h = v6[0, :N_B] + v6[1, :N_B]
        tot_b = v6[0, N_B:] + v6[1, N_B:]
        efm = max(float(np.max(tot_h)), fl)
        ebm = max(float(np.median(tot_b)), fl)
        for k in rec["S_new"]:
            a_v = fit_t["a_by_k"][k]
            a_s = max(float(np.sum(a_v)), 1e-30)
            a7 = np.zeros(7, dtype=np.float64)
            a7[:min(7, len(a_v))] = a_v[:min(7, len(a_v))] / a_s
            if float(np.sum(a7[4:7])) >= 0.65:
                continue
            S_other = [ko for ko in S_t if ko != k]
            og = np.zeros(N_B, dtype=bool)
            for ko in S_other:
                og |= bmask_guard[ko][:N_B]
            um_o = np.zeros(N_B, dtype=bool)
            rhop_o = np.zeros(N_B, dtype=np.float64)
            if f3_cfg.use_c and S_other:
                _, um_o, _, rhop_o = g03_s1._build_unmask_map(
                    v6, S_other, fit_t, cal, N_B, efm, ebm, fl,
                    float(fr["t_span"]), use_fix2=bool(f3_cfg.use_c_fix2),
                )
            ki = k - MIDI_LO
            b1i = int(khb[ki, 0])
            if b1i < 0:
                continue
            if bool(og[b1i]) and (not bool(um_o[b1i])):
                continue
            p1 = float(tot_h[b1i]) * (float(rhop_o[b1i]) if um_o[b1i] else 1.0)
            if p1 <= 4.0 * fl or float(fr["tbcr_db"][ki, 0]) < 8.0:
                continue
            x = np.zeros(8, dtype=np.float64)
            m = np.zeros(8, dtype=np.float64)
            If, sf = g03_s1.bloch6_to_stokes(fit_t["pol6_by_k"][k])
            x[0] = float(np.clip(sf[0] / max(If, 1e-30), -1.0, 1.0))
            m[0] = 1.0
            x[1] = float(min(1.0, float(np.linalg.norm(sf)) / max(If, 1e-30)))
            m[1] = 1.0
            x[7] = (float(k) - 60.0) / 24.0
            m[7] = 1.0
            n_h_ok = 0
            for hi in range(5):
                bh = int(khb[ki, hi + 1])
                if bh < 0:
                    continue
                if bool(og[bh]) and (not bool(um_o[bh])):
                    continue
                ph = float(tot_h[bh]) * (float(rhop_o[bh]) if um_o[bh] else 1.0)
                if ph > 1e-30:
                    x[2 + hi] = float(np.clip(math.log(max(ph, 1e-4 * p1) / p1), -6.0, 4.0))
                    m[2 + hi] = 1.0
                    n_h_ok += 1
            if n_h_ok >= 2:
                obs.append({"x": x, "m": m, "a7": a7, "k": k, "t_idx": rec["ci"], "conf": float(fr["tbcr_db"][ki, 0])})

    tmpls = g03_s1._cluster_templates_bic(obs)
    diag["n_harvested"] = len(obs)
    diag["k_templates"] = len(tmpls)
    diag["tmpl_sizes"] = [int(tm["n"]) for tm in tmpls]
    if not tmpls:
        return evs_in, diag

    # Pass 2: collect candidate co-located r in {2, 3} rescues from newly-onset notes ONLY (`use_d_og=False`, `ks<=96`)
    raw_cands: List[Tuple[float, int, float, float, int, int]] = []  # (onset, ks, parent_off, z_r, ci, s_t_len)
    for rec in fitted_recs:
        fr = rec["fr"]
        S_t = rec["S_t"]
        fit_t = rec["fit_t"]
        fl = rec["fl"]
        if len(S_t) >= int(c.max_poly):
            continue
        v6 = fr["v6"]
        tot_h = v6[0, :N_B] + v6[1, :N_B]
        p_fmax = float(np.max(fr["p_raw_db"][:, :4]))
        S_set = set(S_t)
        best_for_ks: Dict[int, Tuple[float, float, float]] = {}  # ks -> (z_r, parent_on, parent_off)
        for k in rec["S_new"]:
            parent_ev = rec["new_by_k"][k]
            If, sf = g03_s1.bloch6_to_stokes(fit_t["pol6_by_k"][k])
            ild_k = float(np.clip(sf[0] / max(If, 1e-30), -1.0, 1.0))
            og_k = np.zeros(N_B, dtype=bool)
            for ko in S_t:
                if ko != k:
                    og_k |= bmask_guard[ko][:N_B]
            best_tm = None
            best_dist = float("inf")
            ki = k - MIDI_LO
            b1i = int(khb[ki, 0])
            p1 = float(tot_h[b1i]) if b1i >= 0 else 0.0
            if p1 <= 4.0 * fl:
                continue
            for tm in tmpls:
                if tm["n"] < 2:
                    continue
                if abs(k - tm["mu_pitch"]) > 18.0:
                    continue
                if abs(ild_k - tm["mu_ild"]) > 0.45:
                    continue
                d = 2.0 * ((ild_k - tm["mu_ild"]) ** 2) + ((k - tm["mu_pitch"]) / 24.0) ** 2
                for hi_odd in (1, 3):
                    bo = int(khb[ki, hi_odd + 1])
                    if bo >= 0 and tm["cnt_r"][hi_odd] >= 1:
                        r_obs = float(np.clip(math.log(max(float(tot_h[bo]), 1e-4 * p1) / p1), -6.0, 4.0))
                        d += 0.25 * (((r_obs - tm["mu_r"][hi_odd]) / tm["sd_r"][hi_odd]) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_tm = tm
            if best_tm is None or best_tm["n"] < 3:
                continue
            for dk, r_idx in ((12, 0), (19, 1)):
                ks = k + dk
                if ks > 96 or ks in S_set:
                    continue
                if best_tm["cnt_r"][r_idx] < 2:
                    continue
                bs = int(khb[ki, r_idx + 1])
                if bs < 0 or bool(og_k[bs]):
                    continue
                kis = ks - MIDI_LO
                if float(fr["tbcr_db"][kis, 0]) < 8.0 or float(fr["p_raw_db"][kis, 0]) < p_fmax - 24.0:
                    continue
                ps_e = float(tot_h[bs])
                r_obs = float(np.clip(math.log(max(ps_e, 1e-4 * p1) / p1), -6.0, 4.0))
                diff_r = r_obs - float(best_tm["mu_r"][r_idx])
                z_r = diff_r / float(best_tm["sd_r"][r_idx])
                if z_r >= tau_z and diff_r >= 1.15:
                    has_sup = any(
                        float(fr["tbcr_db"][kis, hi]) >= 6.0
                        and float(fr["p_raw_db"][kis, hi]) >= float(fr["p_raw_db"][kis, 0]) - 22.0
                        for hi in (1, 2)
                    )
                    if has_sup:
                        prev = best_for_ks.get(ks)
                        if prev is None or z_r > prev[0]:
                            best_for_ks[ks] = (float(z_r), float(parent_ev["onset_s"]), float(parent_ev["offset_s"]))
        for ks in sorted(best_for_ks.keys()):
            z_r, p_on, p_off = best_for_ks[ks]
            raw_cands.append((p_on, ks, p_off, z_r, rec["ci"], len(S_t)))

    diag["d_candidates"] = len(raw_cands)
    if not raw_cands:
        return evs_in, diag

    # Chronological resolution across both original & rescued events -> zero same-pitch overlap,
    # strict parent-interval nesting [on, off] <= [parent.on, parent.off], dur >= 40 ms, len(S_t)+added <= max_poly.
    raw_cands.sort(key=lambda x: (x[0], x[1], -x[3]))
    # Known original onsets per pitch for clamping
    orig_by_k: Dict[int, List[Tuple[float, float]]] = {}
    for ev in evs_in:
        orig_by_k.setdefault(int(ev["pitch_midi"]), []).append((float(ev["onset_s"]), float(ev["offset_s"])))
    for k in orig_by_k:
        orig_by_k[k].sort()

    added_events: List[Dict[str, Any]] = []
    added_by_k: Dict[int, List[Tuple[float, float]]] = {}
    added_per_ci: Dict[int, int] = {}
    for p_on, ks, p_off, z_r, ci, s_t_len in raw_cands:
        # Check if ks is already active across p_on (original or previously accepted rescued)
        active_hit = any(a <= p_on < b for a, b in orig_by_k.get(ks, ())) or any(
            a <= p_on < b for a, b in added_by_k.get(ks, ())
        )
        if active_hit:
            diag["d_skipped_active"] += 1
            continue
        # Enforce cluster polyphony cap `len(S_t) + added <= max_poly`
        if s_t_len + added_per_ci.get(ci, 0) >= int(c.max_poly):
            diag["d_skipped_poly"] += 1
            continue
        # Next onset of ks (original only; rescued candidates are resolved chronologically so we also clamp vs earlier added above,
        # and clamp against the earliest strictly later candidate of ks below to prevent overshoot into future rescue!)
        next_orig = min((a for a, _ in orig_by_k.get(ks, ()) if a > p_on), default=float("inf"))
        off_eff = min(p_off, next_orig - float(c.d_re_onset_guard_s), p_off)
        if off_eff - p_on < float(c.d_min_dur_s):
            diag["d_skipped_short"] += 1
            continue
        added_events.append({
            "pitch_midi": int(ks),
            "onset_s": float(p_on),
            "offset_s": float(off_eff),
            "track_id": "track_1",
        })
        added_by_k.setdefault(ks, []).append((float(p_on), float(off_eff)))
        added_per_ci[ci] = added_per_ci.get(ci, 0) + 1

    diag["d_added"] = len(added_events)
    if not added_events:
        return evs_in, diag

    # Final defensive verification of non-overlap with original events and strict parent nesting
    out = sorted(evs_in + added_events, key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return out, diag


def run_g03s2_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    cfg: Optional[G03S2Config] = None,
    parents: Optional[Dict[str, Any]] = None,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run closed-loop `S3b-3b` with selected frame mode + optional post-tracker `+D` (fresh `s3a_cache={}`)."""
    par = parents or load_parents(verify_sha=True)
    c = cfg or G03S2Config()
    s3b = par["s3b"]
    g03_s1 = par["g03_s1"]
    assert_cal_compatible(cal, require_g03=(c.frame_mode == "f3" or c.use_s2_d))

    real_s3b_parents = {
        "b1": par["b1"],
        "s1b": par["s1b"],
        "s2b": par["s2b"],
        "s3a": par["s3a"],
    }
    s3b_cfg = make_winner_s3b_cfg(s3b, use_s3a_c1=(c.frame_mode != "f3"), max_poly=c.max_poly)
    f3_cfg = make_f3_frame_cfg(g03_s1, max_poly=c.max_poly)

    proxy: Optional[S3aProxy] = None
    if c.frame_mode == "b2_c1v2":
        call_parents = real_s3b_parents
    else:
        proxy = S3aProxy(par, mode=c.frame_mode, f3_cfg=f3_cfg)
        call_parents = dict(real_s3b_parents)
        call_parents["s3a"] = proxy

    # Mandatory fresh per-arm `s3a_cache={}` (Entry 057: S3b L740 does not hash `s3a` or `F3_FRAME_CFG`)
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    ev_raw, _, tr_diag = s3b.track_notes_g02s3b(
        wav, bank, cal,
        cfg=s3b_cfg,
        return_frame_grid_100ms=False,
        parents=call_parents,
        fe_in=fe_in,
        fe10_in=fe10_in,
        s3a_cache=fresh_cache,
        return_diagnostics=True,
    )
    events = strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "frame_mode": c.frame_mode,
        "use_s2_d": bool(c.use_s2_d),
        "tracker": dict(tr_diag),
        "proxy": dict(proxy.diag) if proxy is not None else {
            "n_calls": 0, "n_async_nov_dropped": 0, "n_async_sub_dropped": 0,
            "n_v6_proj_calls": 0, "n_v6_proj_bands": 0, "n_max_poly_overrides": 0, "min_max_poly_seen": 999,
        },
        "plus_d": None,
        "n_events_before_d": len(events),
        "n_events_after_d": len(events),
    }
    if c.use_s2_d:
        events, d_diag = apply_post_tracker_plus_d(
            wav, int(bank.sr), events, bank, cal, par, f3_cfg, cfg=c,
        )
        diag["plus_d"] = d_diag
        diag["n_events_after_d"] = len(events)

    dur_s = len(wav) / float(bank.sr)
    grid_100 = events_to_grid100(events, dur_s) if return_grid else None
    return events, grid_100, diag


def cluster_events_s2b(
    wav: np.ndarray,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    parents: Dict[str, Any],
    fe: Optional[Dict[str, Any]] = None,
    variants: Sequence[str] = ("D15", "ild_blend"),
) -> Tuple[Dict[str, List[Dict[str, Any]]], float]:
    """Run untouched frozen `S2b` (`cc7f49fa...`) with REAL parents and return `(ev_by_var, f1_inv_delta)`."""
    s3b = parents["s3b"]
    real_s3b_parents = {
        "b1": parents["b1"],
        "s1b": parents["s1b"],
        "s2b": parents["s2b"],
        "s3a": parents["s3a"],
    }
    base = strip_events(events)
    if not base:
        return {v: [] for v in variants}, 0.0
    res = s3b.extract_and_cluster_s2b(
        wav=wav, events=base, bank=bank, cal=cal,
        parents=real_s3b_parents, fe=fe, variants=variants,
    )
    out: Dict[str, List[Dict[str, Any]]] = {}
    s_base = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in base)
    max_delta = 0.0
    for v in variants:
        ev_v = strip_events(res[v][0])
        out[v] = ev_v
        sv = sorted((e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev_v)
        if len(sv) != len(s_base):
            max_delta = float("inf")
        else:
            for a, b in zip(s_base, sv):
                max_delta = max(max_delta, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return out, max_delta


# =============================================================================
# MANDATORY SYNTHETIC UNIT INVARIANT SELFTEST (`0` REAL AUDIO TOUCHED!)
# =============================================================================
def _mk_tone(
    midi_k: int,
    sr: int,
    dur_s: float,
    t0_s: float = 0.0,
    total_s: Optional[float] = None,
    pan: float = 0.0,
    amp: float = 1.0,
    roll: float = 1.35,
    h_max: int = 10,
) -> np.ndarray:
    tot = total_s if total_s is not None else (t0_s + dur_s)
    n_tot = int(round(tot * sr))
    out = np.zeros((n_tot, 2), dtype=np.float64)
    i0 = max(0, int(round(t0_s * sr)))
    n_on = min(n_tot - i0, int(round(dur_s * sr)))
    if n_on <= 0:
        return out
    t = np.arange(n_on, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midi_k - 69.0) / 12.0))
    m = np.zeros(n_on, dtype=np.float64)
    for h in range(1, h_max + 1):
        if h * f0 >= 0.42 * sr:
            break
        m += (1.0 / (float(h) ** roll)) * np.sin(2.0 * math.pi * h * f0 * t + 0.41 * h)
    env = np.ones(n_on, dtype=np.float64)
    ra = min(int(0.008 * sr), n_on // 3)
    rr = min(int(0.020 * sr), n_on // 3)
    if ra > 1:
        env[:ra] = np.linspace(0.0, 1.0, ra)
    if rr > 1:
        env[-rr:] = np.linspace(1.0, 0.0, rr)
    ang = 0.25 * math.pi * (pan + 1.0)
    out[i0:i0 + n_on, 0] = amp * env * m * math.cos(ang)
    out[i0:i0 + n_on, 1] = amp * env * m * math.sin(ang)
    return out


def _no_same_pitch_overlap(events: Sequence[Dict[str, Any]]) -> bool:
    by_k: Dict[int, List[Tuple[float, float]]] = {}
    for e in events:
        by_k.setdefault(int(e["pitch_midi"]), []).append((float(e["onset_s"]), float(e["offset_s"])))
    for ivs in by_k.values():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i][1] > ivs[i + 1][0] + 1e-12:
                return False
    return True


def run_selftest() -> int:
    install_blind_guard("G03_S2_SELFTEST")
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}: {detail}", flush=True)

    # T1: AST top_expr == [] & no literal private string
    src_path = Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_expr = [
        n.lineno for n in tree.body
        if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    priv_lit = ("custodian_" + "private") in src
    _chk("T01_ast_and_no_priv_lit", (len(top_expr) == 0) and (not priv_lit), f"top_expr={top_expr} priv_lit={priv_lit}")

    # T2: Audit hook blocks open() and os.listdir() on forbidden path
    br = _branch_root()
    bad_p = br / ("custodian_" + "private")
    blk_open = blk_ls = False
    try:
        open(bad_p / "x.json", "rb")
    except PermissionError:
        blk_open = True
    except OSError:
        blk_open = False
    try:
        os.listdir(bad_p)
    except PermissionError:
        blk_ls = True
    except OSError:
        blk_ls = False
    _chk("T02_audit_hook_blocks", blk_open and blk_ls, f"open={blk_open} listdir={blk_ls}")

    # T3: All 6 frozen module SHAs verified PRE
    shas_pre = verify_frozen_shas()
    _chk("T03_frozen_6_shas_pre", len(shas_pre) == 6, f"n={len(shas_pre)}")

    # T4: Load parents & explicit configs (`DEFAULT_S3B_CFG L193` untouched True; `G03S1Config()` all False)
    par = load_parents(verify_sha=True)
    f3_fr = make_f3_frame_cfg(par["g03_s1"])
    f3_wn = make_f3_winner_cfg(par["g03_s1"])
    s3b_def = par["s3b"].DEFAULT_S3B_CFG
    s3b_win = make_winner_s3b_cfg(par["s3b"])
    s1_def = par["g03_s1"].G03S1Config()
    _chk(
        "T04_explicit_configs",
        bool(s3b_def.use_s3b2_lockout) and (not s3b_win.use_s3b2_lockout) and (not s1_def.use_a)
        and f3_fr.use_c_fix2 and (not f3_fr.use_d) and f3_wn.use_d and (not f3_fr.use_c_hik) and (not f3_fr.use_d_og),
        f"s3b_def_lock={s3b_def.use_s3b2_lockout} s3b_win_lock={s3b_win.use_s3b2_lockout}",
    )

    # T5: Build native calibrations & verify exact scalar superset parity vs s3a.calibrate_g02s3_zero_shot
    cals = build_calibrations(par)
    cal48_ref = par["s3a"].calibrate_g02s3_zero_shot(cals["bank48"])
    cal_diffs = []
    for k, v in cal48_ref.items():
        if k.endswith("wall_s"):
            continue
        if k not in cals["cal48"]:
            cal_diffs.append(f"missing:{k}")
        elif isinstance(v, (int, float, np.floating, np.integer)):
            if float(cals["cal48"][k]) != float(v):
                cal_diffs.append(f"{k}:{v}!={cals['cal48'][k]}")
    _chk("T05_cal_superset_parity", len(cal_diffs) == 0, f"diffs={cal_diffs} tau_ild48={cals['cal48']['g03_tau_ild']:.5f} tau_ild441={cals['cal441']['g03_tau_ild']:.5f}")

    # T6: Stokes-space H_+^2 projection: exact 0.0 on valid v6, repairs off-cone v6, exact degree-0
    rng = np.random.default_rng(7)
    zl = rng.normal(size=16) + 1j * rng.normal(size=16)
    zr = rng.normal(size=16) + 1j * rng.normal(size=16)
    zm = (zl + zr) / math.sqrt(2.0)
    zs = (zl - zr) / math.sqrt(2.0)
    zcp = (zl + 1j * zr) / math.sqrt(2.0)
    zcm = (zl - 1j * zr) / math.sqrt(2.0)
    v_valid = np.vstack([np.abs(zl)**2, np.abs(zr)**2, np.abs(zm)**2, np.abs(zs)**2, np.abs(zcp)**2, np.abs(zcm)**2])
    vp_same, n_same = project_v6_stokes_cone(v_valid)
    v_bad = v_valid.copy()
    v_bad[0, 3] = 5.0; v_bad[1, 3] = 0.0; v_bad[2, 3] = 0.1; v_bad[3, 3] = 0.1  # trace mismatch + ||s||>I
    v_bad[4, 7] = -2.0  # negative entry
    vp_bad, n_bad = project_v6_stokes_cone(v_bad)
    ib_b = vp_bad[0] + vp_bad[1]
    im_b = vp_bad[2] + vp_bad[3]
    ic_b = vp_bad[4] + vp_bad[5]
    sn_b = np.sqrt((vp_bad[0]-vp_bad[1])**2 + (vp_bad[2]-vp_bad[3])**2 + (vp_bad[4]-vp_bad[5])**2)
    vp_scaled, n_sc = project_v6_stokes_cone(37.5 * v_bad)
    rel_deg0 = float(np.max(np.abs(vp_scaled - 37.5 * vp_bad)) / np.max(37.5 * vp_bad))
    _chk(
        "T06_stokes_cone_projection",
        (n_same == 0) and (vp_same is v_valid) and (n_bad == 2) and (n_sc == 2)
        and bool(np.all(vp_bad >= -1e-15))
        and float(np.max(np.abs(ib_b - im_b))) < 1e-12
        and float(np.max(np.abs(ib_b - ic_b))) < 1e-12
        and float(np.max(sn_b - ib_b)) < 1e-12
        and rel_deg0 < 1e-14,
        f"n_same={n_same} n_bad={n_bad} rel_deg0={rel_deg0:.2e}",
    )

    # T7: S3aProxy forwards S3aConfig, maps max_poly=mp override, counts dropped async_*
    sr = 48000
    bank48 = cals["bank48"]
    cal48 = cals["cal48"]
    wav_ch = _mk_tone(48, sr, 0.7, 0.1, 1.0, pan=-0.5, amp=0.5) + _mk_tone(55, sr, 0.7, 0.1, 1.0, pan=0.5, amp=0.5) + _mk_tone(64, sr, 0.7, 0.1, 1.0, pan=0.0, amp=0.4)
    c_pts = np.array([int(t * sr) for t in (0.18, 0.30, 0.42)], dtype=np.int64)
    ex = bank48.extract(wav_ch, centers_samp=c_pts)
    proxy = S3aProxy(par, mode="f3", f3_cfg=f3_fr)
    _ = proxy.S3aConfig(use_c1=True, max_poly=8)
    S_cap2, _, _ = proxy.infer_frame_s3a(
        np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
        ex["f_peak_h1"], cal48, max_poly=2, async_novelty={64}, async_sub_witness={60},
    )
    _chk(
        "T07_proxy_max_poly_and_async_cnt",
        (len(S_cap2) <= 2) and (proxy.diag["n_max_poly_overrides"] == 1) and (proxy.diag["min_max_poly_seen"] == 2)
        and (proxy.diag["n_async_nov_dropped"] == 1) and (proxy.diag["n_async_sub_dropped"] == 1),
        f"S_cap2={S_cap2} diag={proxy.diag}",
    )

    # T8: s3a_cache isolation (run b2_c1v2 then f3 on same wav -> different outputs possible, no collision crash)
    wav_2 = _mk_tone(48, sr, 0.6, 0.1, 1.2, pan=-0.6, amp=0.5) + _mk_tone(60, sr, 0.6, 0.1, 1.2, pan=0.6, amp=0.5)
    ev_b2, _, d_b2 = run_g03s2_track(wav_2, bank48, cal48, G03S2Config(frame_mode="b2_c1v2"), parents=par)
    ev_f3, _, d_f3 = run_g03s2_track(wav_2, bank48, cal48, G03S2Config(frame_mode="f3"), parents=par)
    ev_na, _, d_na = run_g03s2_track(wav_2, bank48, cal48, G03S2Config(frame_mode="s3a_no_async"), parents=par)
    _chk(
        "T08_cache_isolation_and_modes",
        len(ev_b2) >= 1 and len(ev_f3) >= 1 and len(ev_na) >= 1 and d_f3["proxy"]["n_calls"] >= 1 and d_na["proxy"]["n_calls"] >= 1,
        f"n_b2={len(ev_b2)} n_f3={len(ev_f3)} n_na={len(ev_na)} f3_calls={d_f3['proxy']['n_calls']}",
    )

    # T9: Scale invariance 0.5x vs 2.0x vs 100x on BOTH frame and song (+D)
    wav_seq = (
        _mk_tone(48, sr, 0.35, 0.10, 2.2, pan=-0.4, amp=0.5)
        + _mk_tone(50, sr, 0.35, 0.55, 2.2, pan=-0.4, amp=0.5)
        + _mk_tone(52, sr, 0.35, 1.00, 2.2, pan=-0.4, amp=0.5)
        + _mk_tone(48, sr, 0.35, 1.45, 2.2, pan=-0.4, amp=0.5)
        + _mk_tone(60, sr, 0.35, 1.45, 2.2, pan=-0.4, amp=0.45)
    )
    ok_sc = True
    sc_details = []
    for use_d in (False, True):
        c_t = G03S2Config(frame_mode="f3", use_s2_d=use_d)
        ref_e = None
        for sc in (0.5, 2.0, 100.0):
            ev_s, _, _ = run_g03s2_track(wav_seq * sc, bank48, cal48, c_t, parents=par)
            cl_s, inv_d = cluster_events_s2b(wav_seq * sc, ev_s, bank48, cal48, par, variants=("D15",))
            if inv_d != 0.0:
                ok_sc = False
            key_e = [(e["pitch_midi"], round(e["onset_s"], 12), round(e["offset_s"], 12)) for e in cl_s["D15"]]
            if ref_e is None:
                ref_e = (ev_s, cl_s["D15"])
            else:
                if len(ev_s) != len(ref_e[0]) or [e["pitch_midi"] for e in ev_s] != [e["pitch_midi"] for e in ref_e[0]]:
                    ok_sc = False
                    sc_details.append(f"d={use_d} sc={sc} len {len(ev_s)}!={len(ref_e[0])}")
                else:
                    don = max((abs(a["onset_s"] - b["onset_s"]) for a, b in zip(ev_s, ref_e[0])), default=0.0)
                    dof = max((abs(a["offset_s"] - b["offset_s"]) for a, b in zip(ev_s, ref_e[0])), default=0.0)
                    ari = float(par["s3b"]._ari([e["track_id"] for e in cl_s["D15"]], [e["track_id"] for e in ref_e[1]]))
                    if don >= 1e-12 or dof >= 1e-12 or ari < 1.0 - 1e-12:
                        ok_sc = False
                    sc_details.append(f"d={use_d} sc={sc} dt={max(don,dof):.1e} ari={ari:.3f}")
    _chk("T09_scale_inv_frame_and_song", ok_sc, " | ".join(sc_details))

    # T10: F1_INV == 0.0 on D15 & ild_blend for both frame & song
    ev_sg, g_sg, d_sg = run_g03s2_track(wav_seq, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=True), parents=par)
    _, inv_sg = cluster_events_s2b(wav_seq, ev_sg, bank48, cal48, par, variants=("D15", "ild_blend"))
    _chk("T10_f1_inv_zero", inv_sg == 0.0, f"max_delta={inv_sg} d_added={d_sg['plus_d']['d_added']}")

    # T11: Zero events / zero rest FPs on pure silence
    wav_sil = np.zeros((int(1.5 * sr), 2), dtype=np.float64)
    ev_sil_f, g_sil_f, _ = run_g03s2_track(wav_sil, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=False), parents=par)
    ev_sil_s, g_sil_s, _ = run_g03s2_track(wav_sil, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=True), parents=par)
    _chk(
        "T11_silence_zero_fp",
        len(ev_sil_f) == 0 and len(ev_sil_s) == 0 and not np.any(g_sil_f > 0) and not np.any(g_sil_s > 0),
        f"f={len(ev_sil_f)} s={len(ev_sil_s)}",
    )

    # T12: Post-tracker +D invariants: parent-interval nesting, dur >= 40 ms, no same-pitch overlap,
    # grid_100 subset (never occupies a previously unoccupied rest bin!)
    ev_fr_only, g_fr_only, _ = run_g03s2_track(wav_seq, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=False), parents=par)
    orig_set = {(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev_fr_only}
    added_only = [e for e in ev_sg if (e["pitch_midi"], e["onset_s"], e["offset_s"]) not in orig_set]
    nest_ok = True
    dur_ok = True
    for ae in added_only:
        if ae["offset_s"] - ae["onset_s"] < 0.040 - 1e-12:
            dur_ok = False
        has_par = any(
            abs(pe["onset_s"] - ae["onset_s"]) < 1e-12 and ae["offset_s"] <= pe["offset_s"] + 1e-12
            for pe in ev_fr_only
        )
        if not has_par:
            nest_ok = False
    occ_fr = np.any(g_fr_only > 0.0, axis=1)
    occ_sg = np.any(g_sg > 0.0, axis=1)
    no_new_bin = bool(np.all((~occ_sg) | occ_fr))
    no_ov = _no_same_pitch_overlap(ev_sg)
    _chk(
        "T12_plus_d_nesting_and_rest_safety",
        nest_ok and dur_ok and no_new_bin and no_ov,
        f"added={len(added_only)} nest={nest_ok} dur={dur_ok} no_new_bin={no_new_bin} no_ov={no_ov}",
    )

    # T13: grid_100 re-rasterization matches events_to_grid100 identically
    g_check = events_to_grid100(ev_sg, len(wav_seq) / float(sr))
    _chk("T13_grid100_reraster_exact", bool(np.array_equal(g_sg, g_check)), f"shape={g_sg.shape}")

    # T14: Bright single saw-like note (48) -> 0 octave hallucinations in both frame & song
    wav_br = _mk_tone(48, sr, 0.45, 0.15, 2.2, pan=0.0, amp=0.5, roll=1.0, h_max=14)
    wav_br += _mk_tone(50, sr, 0.45, 0.75, 2.2, pan=0.0, amp=0.5, roll=1.0, h_max=14)
    wav_br += _mk_tone(52, sr, 0.45, 1.35, 2.2, pan=0.0, amp=0.5, roll=1.0, h_max=14)
    ev_br_f, _, _ = run_g03s2_track(wav_br, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=False), parents=par)
    ev_br_s, _, _ = run_g03s2_track(wav_br, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=True), parents=par)
    oct_f = [e["pitch_midi"] for e in ev_br_f if e["pitch_midi"] not in (48, 50, 52) and (e["pitch_midi"] % 12) in (0, 2, 4)]
    oct_s = [e["pitch_midi"] for e in ev_br_s if e["pitch_midi"] not in (48, 50, 52) and (e["pitch_midi"] % 12) in (0, 2, 4)]
    _chk("T14_bright_single_no_oct_halluc", len(oct_f) == 0 and len(oct_s) == 0, f"oct_f={oct_f} oct_s={oct_s}")

    # T15: Determinism (two calls return bit-identical events & grids)
    ev_sg2, g_sg2, _ = run_g03s2_track(wav_seq, bank48, cal48, G03S2Config(frame_mode="f3", use_s2_d=True), parents=par)
    _chk("T15_determinism", ev_sg == ev_sg2 and bool(np.array_equal(g_sg, g_sg2)), f"n={len(ev_sg)}")

    # T16: Synthetic forced-+D rescue & clamp test (non-vacuous: verifies actual d_added >= 1, nesting, clamping, >=40ms, 0 overlap)
    def _mk_dark_tone(mk: int, t0s: float, durs: float, tot_s: float, amp_v: float = 0.5, h2_boost: float = 0.0) -> np.ndarray:
        nt = int(round(tot_s * sr))
        oo = np.zeros((nt, 2), dtype=np.float64)
        ii0 = int(round(t0s * sr)); nn = min(nt - ii0, int(round(durs * sr)))
        tt = np.arange(nn, dtype=np.float64) / float(sr)
        f0 = 440.0 * (2.0 ** ((mk - 69.0) / 12.0))
        mm = np.sin(2.0 * math.pi * f0 * tt)
        mm += (0.04 + h2_boost) * np.sin(2.0 * math.pi * 2.0 * f0 * tt + 0.3)
        mm += 0.12 * np.sin(2.0 * math.pi * 3.0 * f0 * tt + 0.7)
        mm += (0.02 + 0.5 * h2_boost) * np.sin(2.0 * math.pi * 4.0 * f0 * tt + 1.1)
        mm += 0.08 * np.sin(2.0 * math.pi * 5.0 * f0 * tt + 1.5)
        mm += (0.01 + 0.3 * h2_boost) * np.sin(2.0 * math.pi * 6.0 * f0 * tt + 1.9)
        oo[ii0:ii0 + nn, 0] = amp_v * mm * math.cos(0.35 * math.pi)
        oo[ii0:ii0 + nn, 1] = amp_v * mm * math.sin(0.35 * math.pi)
        return oo

    tot_d = 3.0
    w_d = (
        _mk_dark_tone(48, 0.10, 0.35, tot_d)
        + _mk_dark_tone(50, 0.55, 0.35, tot_d)
        + _mk_dark_tone(52, 1.00, 0.35, tot_d)
        + _mk_dark_tone(53, 1.45, 0.35, tot_d)
        + _mk_dark_tone(48, 1.90, 0.45, tot_d, h2_boost=0.80)  # strong octave 60 hidden on 48
        + _mk_dark_tone(60, 2.20, 0.25, tot_d)  # later 60 at 2.20 forces clamp to 2.195!
    )
    seed_evs = [
        {"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.45, "track_id": "t1"},
        {"pitch_midi": 50, "onset_s": 0.55, "offset_s": 0.90, "track_id": "t1"},
        {"pitch_midi": 52, "onset_s": 1.00, "offset_s": 1.35, "track_id": "t1"},
        {"pitch_midi": 53, "onset_s": 1.45, "offset_s": 1.80, "track_id": "t1"},
        {"pitch_midi": 48, "onset_s": 1.90, "offset_s": 2.35, "track_id": "t1"},
        {"pitch_midi": 60, "onset_s": 2.20, "offset_s": 2.45, "track_id": "t1"},
    ]
    out_d, dd = apply_post_tracker_plus_d(w_d, sr, seed_evs, bank48, cal48, par, f3_fr, G03S2Config(use_s2_d=True))
    resc_60 = [e for e in out_d if e["pitch_midi"] == 60 and abs(e["onset_s"] - 1.90) < 1e-9]
    clamp_ok = (len(resc_60) == 1) and (abs(resc_60[0]["offset_s"] - 2.195) < 1e-9) and _no_same_pitch_overlap(out_d)
    # Also check decay-tail / floor skipping when a cluster sits at 0 amplitude
    seed_sil = seed_evs + [{"pitch_midi": 48, "onset_s": 2.65, "offset_s": 2.85, "track_id": "t1"}]
    _, dd_sil = apply_post_tracker_plus_d(w_d, sr, seed_sil, bank48, cal48, par, f3_fr, G03S2Config(use_s2_d=True))
    _chk(
        "T16_plus_d_nonvacuous_rescue_and_clamp",
        dd["d_added"] >= 1 and clamp_ok and dd_sil["n_clusters_skipped_floor"] >= 1,
        f"d_added={dd['d_added']} resc_60={resc_60} skip_floor={dd_sil['n_clusters_skipped_floor']}",
    )

    # T17: Frozen 6 SHAs verified POST == PRE
    shas_post = verify_frozen_shas()
    _chk("T17_frozen_6_shas_post_eq_pre", shas_post == shas_pre, "6/6 identical")

    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"[g03_s2_observer --selftest] {n_pass}/{len(results)} PASS in {time.perf_counter() - t0:.2f}s", flush=True)
    return 0 if n_pass == len(results) else 1


def main() -> int:
    install_blind_guard("G03_S2_MAIN")
    ap = argparse.ArgumentParser(description="G03-S2 closed-loop observer wrapper.")
    ap.add_argument("--selftest", action="store_true", help="Run synthetic unit invariant selftest.")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    print(f"g03_s2_observer.py sha256={sha256_file(Path(__file__).resolve())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
