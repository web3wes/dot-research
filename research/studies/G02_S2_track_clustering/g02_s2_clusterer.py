#!/usr/bin/env python3
"""`G02-S2` Song-Level Persistent Polyphonic Instrument Clustering (`F1`, Decoupled Post-Event Module).

GOVERNANCE & ENTRY 044 (`#299–#303`) BINDING GUARDRAILS:
1. Decoupled post-event module: ZERO edits to frozen `B1` (`8a042700...`) or archived `S1b` (`c659c0b3...`).
   Strictly preserves `(pitch_midi, onset_s, offset_s)` verbatim (`M50/M100/Off50/Fr100` `Δ == 0.000e+00`).
2. ZERO real audio enrolled (`0` reads of `AB-Lab` or `general_separator_bank`); `0` `blind_v2` queries.
3. `install_blind_guard()` is invoked ONLY in `run_selftest()` and `main()` (never at import time!).
4. Implements ALL Entry 044 consolidated v2 amendments (`P1–P7`, `#299–#303`):
   - `P1`: Fixed-variance spherical GMM (`sigma_0 = 0.55`) on weighted `x_d = w_d * raw_d`,
     `Δd_K = D_eff + 1` over active dims (`std_raw_d > 0.02`, `n_valid >= 2`), `b_mono <= 1.5`,
     and post-BIC minimum inter-centroid separation merge (`||mu_u - mu_v||_2 < tau_sep = 0.95`).
   - `P2`: Span-bounded gesture contraction (`|Δatk_sharp| <= 0.30`, `|Δh_slope| <= 0.50`,
     `|Δlat| <= 0.35`, component spans `<= 0.060 s` onset, `<= 0.120 s` offset, `<= 0.25` ILD, no dup pitch).
   - `P3`: Exact per-dim validity mask `m_{i,d} in [0, 1]` (marginalized in E/M-step, zero imputation);
     backward sub-hop `LAT` on baseline-subtracted `f_b >= 613 Hz` `P_fast` (`P_tot` fallback);
     band-count-normalized harmonic ratios; `h1`-absent `formant` mask; strict `iso == 0` frame drop
     with incremental-onset `ILD` fallback when `iso == 0` everywhere.
   - `P4`: `D = 13` orthogonal degree-`0` dims (`ild, dop_temp, ms, disp` + `8` timbre + `1` reg);
     `r_xy` dropped from primary vector (saved alongside `|IC|` as auxiliary cache stats);
     smooth `ms` taper `m_{i,ms} = clip((dop_temp - 0.60) / 0.25, 0, 1)^2`.
   - `P5`: Same-pitch unison masking BEFORE `±0.02 s` `T_body` edge-trim; strict `|ΔILD| >= 0.40`
     on `gap <= 0.060 s`; `1e-9` rounded farthest-first tie-break; sorted Gauss-Seidel traversal;
     soft CANNOT-LINK `-4.0` in E-step AND `-4.0 * min(C_m, C_n)` per violated edge `(m < n)` in `BIC` `LL_w`.
   - `P6`: Symmetric `f_co_sym >= 0.70` (`min(|E_u|, |E_v|) >= 2`, `>= 2` distinct onset clusters);
     guarded singleton merge checks `len(events_in_v) == 1` and un-averaged `||x_v - mu_u||_2 / sigma_0 <= 2.2`.
   - `P7`: Canonical `(min_onset_s, min_pitch_midi)` track IDs `"track_1".."track_K"`; `0` RNG.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
B1_PATH = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
S1B_PATH = BRANCH_ROOT / "studies" / "G02_S1_residual_tracker" / "g02_s1_observer.py"
B1_EXPECTED_SHA256 = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"
S1B_EXPECTED_SHA256 = "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8"

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

FEATURE_NAMES_D13: Tuple[str, ...] = (
    "ild",          # 0
    "dop_temp",     # 1
    "ms",           # 2
    "disp",         # 3
    "lat",          # 4
    "atk_sharp",    # 5
    "sustain",      # 6
    "decay_diff",   # 7
    "odd_even",     # 8
    "h_slope",      # 9
    "formant",      # 10
    "onset_noise",  # 11
    "reg",          # 12
)

DEFAULT_WEIGHTS_D13 = np.array(
    [1.90, 0.85, 0.50, 1.05, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.55],
    dtype=np.float64,
)
DEFAULT_W_DUR = 0.50
DEFAULT_W_COON = 0.35

MIDI_LO = 21
N_KEYS = 88
_AUDIT_INSTALLED = False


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
                        raise PermissionError(f"[G02-S2 AUDIT GUARD] Blocked {event} on forbidden path: {s}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


# NOTE: Never call `install_blind_guard()` at module import time (matches frozen B1 & archived S1b).


# =============================================================================
# 1. SHARED MIXTURE-ONLY DEGREE-0 FEATURE EXTRACTOR (`D = 13` + AUX + ADM)
# =============================================================================
def _interp_curve_at(times: np.ndarray, curve: np.ndarray, t_query: float) -> float:
    if len(times) == 0:
        return 0.0
    if t_query <= float(times[0]):
        return float(curve[0])
    if t_query >= float(times[-1]):
        return float(curve[-1])
    return float(np.interp(t_query, times, curve))


def _backward_lat_ms(
    times: np.ndarray,
    seg: np.ndarray,
) -> float:
    """Walk backward from `argmax(seg)` to `90%` and `10%` of peak with linear sub-hop interpolation (`#301` #2)."""
    pk_rel = int(np.argmax(seg))
    pk_val = float(seg[pk_rel])
    if pk_rel == 0 or pk_val <= 0.0:
        return 0.0
    lvl90 = 0.90 * pk_val
    lvl10 = 0.10 * pk_val
    t90 = float(times[0])
    found90 = False
    for r in range(pk_rel - 1, -1, -1):
        if float(seg[r]) <= lvl90:
            v0, v1 = float(seg[r]), float(seg[r + 1])
            frac = (lvl90 - v0) / max(v1 - v0, 1e-30) if v1 > v0 else 1.0
            frac = min(max(frac, 0.0), 1.0)
            t90 = float(times[r]) + frac * (float(times[r + 1]) - float(times[r]))
            found90 = True
            break
    if not found90:
        t90 = float(times[0])

    t10 = float(times[0])
    found10 = False
    for r in range(pk_rel - 1, -1, -1):
        if float(seg[r]) <= lvl10:
            v0, v1 = float(seg[r]), float(seg[r + 1])
            frac = (lvl10 - v0) / max(v1 - v0, 1e-30) if v1 > v0 else 1.0
            frac = min(max(frac, 0.0), 1.0)
            t10 = float(times[r]) + frac * (float(times[r + 1]) - float(times[r]))
            found10 = True
            break
    if not found10:
        t10 = float(times[0])
    return max(0.0, (t90 - t10) * 1000.0)


def _compute_window_features(
    frames: np.ndarray,
    t_on: float,
    t_off: float,
    dur: float,
    onset_masked: bool,
    hb_pairs: List[Tuple[int, int]],
    b_all: List[int],
    excl_mat_i: np.ndarray,  # (len(frames), N_B) bool
    iso_vals: np.ndarray,    # (len(frames),) float64
    V6_tot: np.ndarray,
    V6_ema: np.ndarray,
    P_tot: np.ndarray,
    P_fast: np.ndarray,
    P_bg: np.ndarray,
    dop_fe: np.ndarray,
    times: np.ndarray,
    hop_s: float,
    centers_hz: np.ndarray,
    floor_hom: float,
    inc_v6: Optional[np.ndarray] = None,
    use_top_half: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(raw_13, mask_13, aux_3)` for one event window (`raw[12]` register left `0.0` for song-mean pass)."""
    raw = np.zeros(13, dtype=np.float64)
    mask = np.ones(13, dtype=np.float64)
    aux = np.zeros(3, dtype=np.float64)  # (r_xy, ic_abs, ic_mask)
    fl2 = 2.0 * floor_hom
    T = len(times)
    if len(frames) == 0 or len(b_all) == 0:
        mask[:12] = 0.0
        return raw, mask, aux

    # Strictly drop `iso == 0` frames whenever ANY `iso > 0` frame exists (`#301` #4)
    if np.any(iso_vals > 0.0):
        keep = iso_vals > 0.0
        frames = frames[keep]
        excl_mat_i = excl_mat_i[keep]
        iso_vals = iso_vals[keep]

    # Top-50% `iso(i, t)` when `>= 4` frames (tie-break on quantized relative energy for 0.5x/2.0x determinism)
    if use_top_half and len(frames) >= 4:
        k_keep = max(2, int(math.ceil(0.5 * len(frames))))
        e_f = np.sum(P_tot[frames][:, b_all], axis=1)
        e_max = max(float(np.max(e_f)), floor_hom, 1e-30)
        order = sorted(
            range(len(frames)),
            key=lambda idx: (-round(float(iso_vals[idx]), 9), -round(float(e_f[idx] / e_max), 9), int(frames[idx])),
        )
        sel = sorted(order[:k_keep])
        frames = frames[sel]
        excl_mat_i = excl_mat_i[sel]
        iso_vals = iso_vals[sel]

    # Power-and-isolation weighted pooling across `frames`
    v6_pool = np.zeros(6, dtype=np.float64)
    v6_ema_band = np.zeros((6, len(b_all)), dtype=np.float64)
    v6_ema_pool = np.zeros(6, dtype=np.float64)
    dop_num = 0.0
    dop_den = 0.0
    fc_num = 0.0
    fc_den = 0.0
    h_energy_acc: Dict[int, float] = {}
    h_weight_acc: Dict[int, float] = {}
    b_excl_seen: Set[int] = set()
    b_use_seen: Set[int] = set()
    h1_excl_seen = False

    for fi, t in enumerate(frames):
        iso_t = float(iso_vals[fi])
        ex_row = excl_mat_i[fi]
        b_ex = [b for b in b_all if bool(ex_row[b])]
        for b in b_ex:
            b_excl_seen.add(b)
        b_use = b_ex if len(b_ex) >= 2 else b_all
        for b in b_use:
            b_use_seen.add(b)
        # Explicit shape safety: `V6_tot[t][:, b_use]` is `(6, len(b_use))`
        vt = V6_tot[t][:, b_use]
        ve = V6_ema[t][:, b_use]
        pt_b = P_tot[t, b_use]
        i_sum = float(np.sum(vt[0] + vt[1]))
        alpha_t = (iso_t + 0.05) * max(i_sum, 0.0)
        if alpha_t <= 0.0:
            alpha_t = (iso_t + 0.05) * fl2
        v6_pool += alpha_t * np.sum(vt, axis=1)
        v6_ema_pool += alpha_t * np.sum(ve, axis=1)
        dop_num += alpha_t * float(np.sum(pt_b * dop_fe[t, b_use]))
        dop_den += alpha_t * float(np.sum(pt_b))
        fc_num += alpha_t * float(np.sum(pt_b * centers_hz[b_use]))
        fc_den += alpha_t * float(np.sum(pt_b))

        # Per-band EMA accumulator on `b_use` for cross-harmonic dispersion `disp_i`
        for bi_loc, b in enumerate(b_all):
            if b in b_use:
                v6_ema_band[:, bi_loc] += alpha_t * V6_ema[t, :, b]

        # Exclusive-band per-harmonic energy for `odd_even` & `h_slope`
        for h, b in hb_pairs:
            if bool(ex_row[b]):
                if h == 1:
                    h1_excl_seen = True
                h_energy_acc[h] = h_energy_acc.get(h, 0.0) + alpha_t * float(P_tot[t, b])
                h_weight_acc[h] = h_weight_acc.get(h, 0.0) + alpha_t

    # --- Spatial (`4` orthogonal dims, `0..3`) + auxiliary `(r_xy, ic_abs, ic_mask)` ---
    v_ild = inc_v6 if (inc_v6 is not None and float(inc_v6[0] + inc_v6[1]) > 5.0 * fl2) else v6_pool
    pl_i = float(v_ild[0])
    pr_i = float(v_ild[1])
    I_i = pl_i + pr_i
    # Scale-consistent denominator using `v_ild` magnitude relative to `floor_hom`
    if I_i > 0.0:
        ild_i = (pl_i - pr_i) / I_i
    else:
        ild_i = 0.0
        mask[0] = 0.0
    ild_i = float(np.clip(ild_i, -1.0, 1.0))

    if dop_den > 0.0:
        dop_temp_i = float(np.clip(dop_num / dop_den, 0.0, 1.0))
    else:
        dop_temp_i = 0.0
        mask[1] = 0.0

    pm_i = float(v6_pool[2])
    ps_i = float(v6_pool[3])
    ms_den = pm_i + ps_i
    if ms_den > 0.0:
        ms_i = float(np.clip((pm_i - ps_i) / ms_den, -1.0, 1.0))
    else:
        ms_i = 0.0
    # Smooth taper (`#300` #3, `#303` #2): `w_ms_eff = 0.25 * clip((dop_temp - 0.60)/0.25, 0, 1)`
    ms_taper = float(np.clip((dop_temp_i - 0.60) / 0.25, 0.0, 1.0)) if mask[1] > 0.0 and ms_den > 0.0 else 0.0
    mask[2] = ms_taper * ms_taper

    # Cross-harmonic Bloch dispersion `disp_i` from `V6_ema` (`#301` #1)
    sx_b = v6_ema_band[2] - v6_ema_band[3]
    sy_b = v6_ema_band[4] - v6_ema_band[5]
    sz_b = v6_ema_band[0] - v6_ema_band[1]
    si_b = v6_ema_band[0] + v6_ema_band[1]
    si_sum = float(np.sum(si_b))
    if si_sum > 0.0:
        sx_s = float(np.sum(sx_b))
        sy_s = float(np.sum(sy_b))
        sz_s = float(np.sum(sz_b))
        disp_i = float(np.clip(1.0 - math.sqrt(sx_s * sx_s + sy_s * sy_s + sz_s * sz_s) / si_sum, 0.0, 1.0))
    else:
        disp_i = 0.0
        mask[3] = 0.0

    # Auxiliary spatial (`r_xy`, `|IC|`) saved for ablation (`Entry 044 #2`)
    i_ema = float(v6_ema_pool[0] + v6_ema_pool[1])
    if i_ema > 0.0:
        sx_e = float(v6_ema_pool[2] - v6_ema_pool[3])
        sy_e = float(v6_ema_pool[4] - v6_ema_pool[5])
        xy_e = math.sqrt(sx_e * sx_e + sy_e * sy_e)
        aux[0] = float(np.clip(xy_e / i_ema, 0.0, 1.0))
        pl_e = max(float(v6_ema_pool[0]), 0.0)
        pr_e = max(float(v6_ema_pool[1]), 0.0)
        ild_e = (pl_e - pr_e) / i_ema
        if abs(ild_e) <= 0.90 and (pl_e * pr_e) > 0.0:
            aux[1] = float(np.clip(xy_e / (2.0 * math.sqrt(pl_e * pr_e)), 0.0, 1.0))
            aux[2] = 1.0

    raw[0] = ild_i
    raw[1] = dop_temp_i
    raw[2] = ms_i
    raw[3] = disp_i

    # --- Temporal & Harmonic Timbre (`8` dims, `4..11`) ---
    b_use_list = sorted(b_excl_seen) if len(b_excl_seen) >= 2 else (sorted(b_use_seen) if b_use_seen else list(b_all))
    b_atk_hi = [b for b in b_use_list if float(centers_hz[b]) >= 613.0]
    if b_atk_hi:
        p_curve = np.sum(P_fast[:, b_atk_hi], axis=1)
        fl_sub = float(len(b_atk_hi)) * floor_hom
    else:
        p_curve = np.sum(P_tot[:, b_use_list], axis=1)
        fl_sub = float(len(b_use_list)) * floor_hom

    p_pre = _interp_curve_at(times, p_curve, t_on - 0.02) if t_on >= 0.02 else 0.0
    p_sub = np.maximum(p_curve - p_pre, 0.0)

    # 4: `lat_i` (backward walk from peak over `[max(0, t_on-0.04), min(t_off, t_on+0.30)]`)
    i_lo = max(0, int(np.searchsorted(times, max(0.0, t_on - 0.04), side="left")))
    i_hi = min(T, int(np.searchsorted(times, min(t_off, t_on + 0.30), side="right")))
    if onset_masked or dur < 0.06 or (i_hi - i_lo) < 2:
        mask[4] = 0.0
    else:
        seg = p_sub[i_lo:i_hi]
        if float(np.max(seg)) <= 5.0 * fl_sub:
            mask[4] = 0.0
        else:
            t_10_90_ms = _backward_lat_ms(times[i_lo:i_hi], seg)
            raw[4] = float(np.clip(math.log1p(t_10_90_ms / 10.0) / 3.0, 0.0, 2.0))

    # 5: `atk_sharp_i` (masked for `dur < 0.14 s` or `onset_masked`, Entry 044 #3)
    if onset_masked or dur < 0.14:
        mask[5] = 0.0
    else:
        p1 = _interp_curve_at(times, p_sub, t_on + 0.04)
        p2 = _interp_curve_at(times, p_sub, t_on + 0.12)
        if max(p1, p2) <= 2.0 * fl_sub:
            mask[5] = 0.0
        else:
            raw[5] = float(np.clip(math.log((p1 + fl_sub) / (p2 + fl_sub)) / 4.0, -2.0, 2.0))

    # 6: `sustain_i` (masked for `dur < 0.20 s`, Entry 044 #3)
    if dur < 0.20:
        mask[6] = 0.0
    else:
        t_mid = min(t_off, t_on + 0.20)
        j_lo = max(0, int(np.searchsorted(times, t_on, side="left")))
        j_hi = min(T, max(j_lo + 1, int(np.searchsorted(times, t_mid, side="right"))))
        pk_s = float(np.max(p_curve[j_lo:j_hi])) if j_hi > j_lo else 0.0
        pm_s = _interp_curve_at(times, p_curve, t_mid)
        if pk_s <= 2.0 * fl_sub:
            mask[6] = 0.0
        else:
            raw[6] = float(np.clip(math.log((min(pm_s, pk_s) + fl_sub) / (pk_s + fl_sub)) / 4.0, -2.0, 0.0))

    # 7: `decay_diff_i` (masked for `dur < 0.20 s` or empty `B_hi`/`B_lo`, mean over active exclusive bands)
    b_hi_ex = [b for h, b in hb_pairs if h >= 4 and b in b_excl_seen]
    b_lo_ex = [b for h, b in hb_pairs if h <= 2 and b in b_excl_seen]
    if dur < 0.20 or len(b_hi_ex) == 0 or len(b_lo_ex) == 0:
        mask[7] = 0.0
    else:
        t_atk = t_on + 0.04
        t_mid = min(t_off, t_on + 0.20)
        eh_mid = float(np.mean([_interp_curve_at(times, P_tot[:, b], t_mid) for b in b_hi_ex]))
        el_mid = float(np.mean([_interp_curve_at(times, P_tot[:, b], t_mid) for b in b_lo_ex]))
        eh_atk = float(np.mean([_interp_curve_at(times, P_tot[:, b], t_atk) for b in b_hi_ex]))
        el_atk = float(np.mean([_interp_curve_at(times, P_tot[:, b], t_atk) for b in b_lo_ex]))
        if max(eh_mid, el_mid, eh_atk, el_atk) <= 2.0 * floor_hom:
            mask[7] = 0.0
        else:
            val = (math.log((eh_mid + floor_hom) / (el_mid + floor_hom)) -
                   math.log((eh_atk + floor_hom) / (el_atk + floor_hom))) / 3.0
            raw[7] = float(np.clip(val, -2.0, 2.0))

    # 8: `odd_even_i` (band-count normalized mean over active exclusive harmonics)
    odd_hs = [h for h in (1, 3, 5) if h in h_energy_acc and h_weight_acc[h] > 0.0]
    even_hs = [h for h in (2, 4, 6) if h in h_energy_acc and h_weight_acc[h] > 0.0]
    if len(odd_hs) == 0 or len(even_hs) == 0:
        mask[8] = 0.0
    else:
        e_odd = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in odd_hs]))
        e_even = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in even_hs]))
        if max(e_odd, e_even) <= 2.0 * floor_hom:
            mask[8] = 0.0
        else:
            raw[8] = float(np.clip(math.log((e_odd + floor_hom) / (e_even + floor_hom)) / 3.0, -2.0, 2.0))

    # 9: `h_slope_i` (band-count normalized mean over `{4,5,6}` vs `{1,2,3}`)
    hi_hs = [h for h in (4, 5, 6) if h in h_energy_acc and h_weight_acc[h] > 0.0]
    lo_hs = [h for h in (1, 2, 3) if h in h_energy_acc and h_weight_acc[h] > 0.0]
    if len(hi_hs) == 0 or len(lo_hs) == 0:
        mask[9] = 0.0
    else:
        e_hi = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in hi_hs]))
        e_lo = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in lo_hs]))
        if max(e_hi, e_lo) <= 2.0 * floor_hom:
            mask[9] = 0.0
        else:
            raw[9] = float(np.clip(math.log((e_hi + floor_hom) / (e_lo + floor_hom)) / 3.0, -2.0, 2.0))

    # 10: `formant_i` (masked whenever `h=1` is absent from `B_excl`, `@perceiver #302` #3)
    if (not h1_excl_seen) or fc_den <= 0.0:
        mask[10] = 0.0
    else:
        fc_hz = max(fc_num / fc_den, 1.0)
        raw[10] = float(np.clip(math.log2(fc_hz / 440.0) / 4.0, -2.0, 2.0))

    # 11: `onset_noise_i`
    if onset_masked:
        mask[11] = 0.0
    else:
        o_lo = max(0, int(np.searchsorted(times, t_on, side="left")))
        o_hi = min(T, max(o_lo + 1, int(np.searchsorted(times, min(t_off, t_on + 0.06), side="right"))))
        if o_hi <= o_lo:
            mask[11] = 0.0
        else:
            e_bg = float(np.mean(P_bg[o_lo:o_hi][:, b_use_list]))
            e_h = float(np.mean(P_tot[o_lo:o_hi][:, b_use_list]))
            if e_h <= 2.0 * floor_hom:
                mask[11] = 0.0
            else:
                raw[11] = float(np.clip(math.log((e_bg + floor_hom) / (e_h + floor_hom)) / 3.0, -2.0, 2.0))

    return raw, mask, aux


def extract_event_features(
    wav: Optional[np.ndarray],
    sr: int,
    events: Sequence[Dict[str, Any]],
    bank: Any,
    cal: Dict[str, Any],
    centers_hz: np.ndarray,
    fe: Optional[Dict[str, Any]] = None,
    extract_fe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    hop_s: float = 0.020,
    also_admission: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract mixture-only degree-`0` `D = 13` features & validity masks for `events` (never reads GT track labels!)."""
    n_ev = len(events)
    if n_ev == 0:
        return {
            "raw": np.zeros((0, 13), dtype=np.float64),
            "mask": np.zeros((0, 13), dtype=np.float64),
            "conf": np.zeros((0,), dtype=np.float64),
            "aux_spatial": np.zeros((0, 3), dtype=np.float64),
            "raw_adm": np.zeros((0, 13), dtype=np.float64),
            "mask_adm": np.zeros((0, 13), dtype=np.float64),
        }

    if fe is None:
        if wav is None or extract_fe_fn is None:
            raise ValueError("Provide `fe` or both `wav` and `extract_fe_fn`.")
        fe = extract_fe_fn(bank, wav, hop_s=hop_s)

    times = np.asarray(fe["times"], dtype=np.float64)
    hop_s = float(fe.get("hop_s", hop_s))
    V6_tot = np.asarray(fe["V6_tot"], dtype=np.float64)
    V6_ema = np.asarray(fe["V6_ema"], dtype=np.float64)
    P_tot = np.asarray(fe["P_tot"], dtype=np.float64)
    P_fast = np.asarray(fe["P_fast"], dtype=np.float64)
    P_bg = np.asarray(fe["P_bg"], dtype=np.float64)
    dop_fe = np.asarray(fe["dop"], dtype=np.float64)
    floor_hom = float(fe["floor_hom"])
    T, n_b = P_tot.shape

    key_h_band = cal["key_h_band"]
    h1_band = cal["h1_band"]
    key_h6 = cal["key_h6_bands"]
    bmask_guard = cal["bmask_guard"]

    # Exact `(h, b)` table per pitch (avoiding index shift when harmonics exceed `F_MAX_HZ`)
    hb_by_k: Dict[int, List[Tuple[int, int]]] = {}
    ball_by_k: Dict[int, List[int]] = {}
    guard_by_k: Dict[int, np.ndarray] = {}
    for k in range(MIDI_LO, MIDI_LO + N_KEYS):
        ki = k - MIDI_LO
        pairs: List[Tuple[int, int]] = []
        seen_b: Set[int] = set()
        for h in range(1, 7):
            b = int(key_h_band[ki, h - 1])
            if h == 1 and b < 0:
                b = int(h1_band[k])
            if 0 <= b < n_b and b not in seen_b:
                pairs.append((h, b))
                seen_b.add(b)
        if not pairs:
            for hi, b in enumerate(key_h6[k]):
                if 0 <= int(b) < n_b and int(b) not in seen_b:
                    pairs.append((hi + 1, int(b)))
                    seen_b.add(int(b))
        hb_by_k[k] = pairs
        ball_by_k[k] = [b for _, b in pairs]
        gm = np.asarray(bmask_guard[k], dtype=bool)
        guard_by_k[k] = gm[:n_b].copy()

    pitches = [int(np.clip(int(e["pitch_midi"]), MIDI_LO, MIDI_LO + N_KEYS - 1)) for e in events]
    onsets = [float(e["onset_s"]) for e in events]
    offsets = [float(e["offset_s"]) for e in events]

    # Precompute frame occupancy count `(T, n_b)` & same-pitch active count
    occ_count = np.zeros((T, n_b), dtype=np.int32)
    same_pitch_events: Dict[int, List[int]] = {}
    ev_frame_ranges: List[Tuple[int, int]] = []
    for i in range(n_ev):
        k = pitches[i]
        same_pitch_events.setdefault(k, []).append(i)
        f0 = int(np.searchsorted(times, onsets[i] - 1e-9, side="left"))
        f1 = int(np.searchsorted(times, offsets[i] + 1e-9, side="right"))
        f0 = max(0, min(f0, T))
        f1 = max(f0, min(f1, T))
        if f1 == f0 and T > 0:
            near = int(np.clip(round((0.5 * (onsets[i] + offsets[i]) - float(times[0])) / hop_s), 0, T - 1))
            f0, f1 = near, near + 1
        ev_frame_ranges.append((f0, f1))
        if f1 > f0:
            occ_count[f0:f1] += guard_by_k[k].astype(np.int32)

    raw_out = np.zeros((n_ev, 13), dtype=np.float64)
    mask_out = np.zeros((n_ev, 13), dtype=np.float64)
    conf_out = np.zeros((n_ev,), dtype=np.float64)
    aux_out = np.zeros((n_ev, 3), dtype=np.float64)
    raw_adm = np.zeros((n_ev, 13), dtype=np.float64)
    mask_adm = np.zeros((n_ev, 13), dtype=np.float64)

    for i in range(n_ev):
        k = pitches[i]
        t_on = onsets[i]
        t_off = max(offsets[i], t_on + 1e-4)
        dur = t_off - t_on
        f0, f1 = ev_frame_ranges[i]
        f_all = np.arange(f0, f1, dtype=np.int64)
        if len(f_all) == 0:
            conf_out[i] = 0.08
            mask_out[i, 12] = 1.0
            mask_adm[i, 12] = 1.0
            continue

        # Same-pitch unison masking BEFORE `±0.02 s` `T_body` edge-trim (`Entry 044 #6`)
        sp_mask = np.zeros(len(f_all), dtype=bool)
        on_ov = 0.0
        on_win_hi = min(t_off, t_on + 0.08)
        on_win_len = max(on_win_hi - t_on, 1e-6)
        others_sp = [j for j in same_pitch_events[k] if j != i]
        for j in others_sp:
            sp_mask |= (times[f_all] >= onsets[j] - 1e-9) & (times[f_all] <= offsets[j] + 1e-9)
            ov_s = max(0.0, min(on_win_hi, offsets[j]) - max(t_on, onsets[j]))
            on_ov = max(on_ov, ov_s)
        onset_masked = (on_ov / on_win_len) >= 0.50

        unov_idx = np.flatnonzero(~sp_mask)
        if len(unov_idx) == 0:
            c_mult = 0.25
            sel_idx = np.arange(len(f_all), dtype=np.int64)
        else:
            c_mult = 1.0
            sel_idx = unov_idx

        unov_dur = len(sel_idx) * hop_s
        # Trim `±0.02 s` from edges, skipping overlap boundary when unmasked `dur <= 0.12 s`
        left_is_ov = (len(unov_idx) > 0) and (int(sel_idx[0]) > 0) and bool(sp_mask[int(sel_idx[0]) - 1])
        right_is_ov = (len(unov_idx) > 0) and (int(sel_idx[-1]) < len(f_all) - 1) and bool(sp_mask[int(sel_idx[-1]) + 1])
        trim_lo = t_on + 0.02 if (not left_is_ov) else (t_on + 0.02 if unov_dur > 0.12 else -1e9)
        trim_hi = t_off - 0.02 if (not right_is_ov) else (t_off - 0.02 if unov_dur > 0.12 else 1e9)
        cand_frames = f_all[sel_idx]
        if len(cand_frames) >= 3:
            if left_is_ov and unov_dur > 0.12:
                cand_frames = cand_frames[1:]
            elif not left_is_ov:
                sub = cand_frames[times[cand_frames] >= trim_lo - 1e-9]
                if len(sub) >= 1:
                    cand_frames = sub
            if right_is_ov and unov_dur > 0.12 and len(cand_frames) >= 2:
                cand_frames = cand_frames[:-1]
            elif not right_is_ov:
                sub = cand_frames[times[cand_frames] <= trim_hi + 1e-9]
                if len(sub) >= 1:
                    cand_frames = sub

        gk = guard_by_k[k].astype(np.int32)
        b_all = ball_by_k[k]
        hb_pairs = hb_by_k[k]
        excl_mat = (occ_count[cand_frames] - gk[None, :]) <= 0
        iso_vals = np.sum(excl_mat[:, b_all], axis=1).astype(np.float64) / float(max(len(b_all), 1))

        # Incremental-onset `ILD` fallback when `iso == 0` everywhere & an earlier parent masks all `b_all` (`#301` #4)
        inc_v6: Optional[np.ndarray] = None
        if len(iso_vals) > 0 and float(np.max(iso_vals)) == 0.0:
            has_parent = False
            for j in range(n_ev):
                if j == i or pitches[j] == k:
                    continue
                if onsets[i] > onsets[j] + 0.06 and offsets[j] >= onsets[i] + 0.02:
                    if all(bool(guard_by_k[pitches[j]][b]) for b in b_all):
                        has_parent = True
                        break
            if has_parent and t_on >= 0.02:
                i_p0 = max(0, int(np.searchsorted(times, t_on + 0.02, side="left")))
                i_p1 = min(T, max(i_p0 + 1, int(np.searchsorted(times, min(t_off, t_on + 0.08), side="right"))))
                i_pre = int(np.clip(round((t_on - 0.02 - float(times[0])) / hop_s), 0, T - 1))
                v_post = np.mean(V6_tot[i_p0:i_p1][:, :, b_all], axis=0)  # (6, len(b_all))
                v_pre = V6_tot[i_pre][:, b_all]
                inc_v6 = np.sum(np.maximum(v_post - v_pre, 0.0), axis=1)

        r_i, m_i, a_i = _compute_window_features(
            cand_frames, t_on, t_off, dur, onset_masked, hb_pairs, b_all, excl_mat, iso_vals,
            V6_tot, V6_ema, P_tot, P_fast, P_bg, dop_fe, times, hop_s, centers_hz, floor_hom,
            inc_v6=inc_v6, use_top_half=True,
        )
        raw_out[i] = r_i
        mask_out[i] = m_i
        aux_out[i] = a_i
        iso_pos = iso_vals[iso_vals > 0.0] if np.any(iso_vals > 0.0) else iso_vals
        conf_out[i] = float(np.clip(float(np.mean(iso_pos)) * c_mult, 0.08, 1.0))

        # Admission-window ablation (`[t_on + 0.02, t_on + 0.06]`)
        if also_admission:
            a0 = max(f0, int(np.searchsorted(times, t_on + 0.02 - 1e-9, side="left")))
            a1 = min(f1, max(a0 + 1, int(np.searchsorted(times, t_on + 0.06 + 1e-9, side="right"))))
            if a1 <= a0:
                adm_frames = f_all[:1]
            else:
                adm_frames = np.arange(a0, a1, dtype=np.int64)
            ex_adm = (occ_count[adm_frames] - gk[None, :]) <= 0
            iso_adm = np.sum(ex_adm[:, b_all], axis=1).astype(np.float64) / float(max(len(b_all), 1))
            ra, ma, _ = _compute_window_features(
                adm_frames, t_on, t_off, dur, onset_masked, hb_pairs, b_all, ex_adm, iso_adm,
                V6_tot, V6_ema, P_tot, P_fast, P_bg, dop_fe, times, hop_s, centers_hz, floor_hom,
                inc_v6=inc_v6, use_top_half=False,
            )
            raw_adm[i] = ra
            mask_adm[i] = ma

    # Confidence-weighted song-mean register `r_i = (k_i - mu_k) / 40.0`
    mu_k = float(np.sum(conf_out * np.asarray(pitches, dtype=np.float64)) / max(float(np.sum(conf_out)), 1e-12))
    reg_col = (np.asarray(pitches, dtype=np.float64) - mu_k) / 40.0
    raw_out[:, 12] = reg_col
    mask_out[:, 12] = 1.0
    if also_admission:
        raw_adm[:, 12] = reg_col
        mask_adm[:, 12] = 1.0

    return {
        "raw": raw_out,
        "mask": mask_out,
        "conf": conf_out,
        "aux_spatial": aux_out,
        "raw_adm": raw_adm,
        "mask_adm": mask_adm,
    }


# =============================================================================
# 2. POLYPHONIC-NATIVE DETERMINISTIC SPHERICAL-GMM CLUSTERER (`assign_tracks_g02s2`)
# =============================================================================
def _count_distinct_onset_clusters(onsets: Sequence[float], gap_s: float = 0.050) -> int:
    if len(onsets) == 0:
        return 0
    s = sorted(float(t) for t in onsets)
    cnt = 1
    last = s[0]
    for t in s[1:]:
        if t - last > gap_s:
            cnt += 1
            last = t
    return cnt


def _joint_l2(
    mu_u: np.ndarray,
    val_u: np.ndarray,
    mu_v: np.ndarray,
    val_v: np.ndarray,
    c_u: float = 1.0,
    c_v: float = 1.0,
    min_cov: float = 0.15,
) -> float:
    """Euclidean distance over jointly covered dims (`val/C >= min_cov`, `#307 C4`)."""
    cov_u = val_u / max(float(c_u), 1e-12)
    cov_v = val_v / max(float(c_v), 1e-12)
    jv = (cov_u >= min_cov) & (cov_v >= min_cov)
    if not np.any(jv):
        return 0.0
    diff = mu_u[jv] - mu_v[jv]
    return float(math.sqrt(float(np.sum(diff * diff))))


def _recompute_cluster_stats(
    labels: np.ndarray,
    k_cur: int,
    X: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    x_global: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    D = X.shape[1]
    mus = np.zeros((k_cur, D), dtype=np.float64)
    val = np.zeros((k_cur, D), dtype=np.float64)
    cl_w = np.zeros((k_cur,), dtype=np.float64)
    for v in range(k_cur):
        idx = np.flatnonzero(labels == v)
        if len(idx) == 0:
            mus[v] = x_global
            continue
        cl_w[v] = float(np.sum(C[idx]))
        w = C[idx, None] * M[idx]
        den = np.sum(w, axis=0)
        val[v] = den
        pos = den > 1e-12
        mus[v, pos] = np.sum(w[:, pos] * X[idx][:, pos], axis=0) / den[pos]
        mus[v, ~pos] = x_global[~pos]
    return mus, val, cl_w


def _contract_gesture_nodes(
    ev_sorted: List[Dict[str, Any]],
    raw_s: np.ndarray,
    mask_s: np.ndarray,
    ild_idx: Optional[int],
    lat_idx: Optional[int],
    atk_idx: Optional[int],
    hslope_idx: Optional[int],
    enable_contraction: bool = True,
) -> List[List[int]]:
    """Span-bounded deterministic gesture-node contraction (`Entry 044 #4`, NO transitive chaining!)."""
    n = len(ev_sorted)
    if (not enable_contraction) or n <= 1:
        return [[i] for i in range(n)]

    on = [float(e["onset_s"]) for e in ev_sorted]
    off = [float(e["offset_s"]) for e in ev_sorted]
    pk = [int(e["pitch_midi"]) for e in ev_sorted]

    # Collect pairwise eligible edges sorted deterministically
    edges: List[Tuple[float, float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dt_on = abs(on[j] - on[i])
            if on[j] - on[i] > 0.040 + 1e-9:
                break
            if pk[i] == pk[j]:
                continue
            if abs(off[j] - off[i]) > 0.120 + 1e-9:
                continue
            d_ild = 0.0
            if ild_idx is not None and mask_s[i, ild_idx] > 0.5 and mask_s[j, ild_idx] > 0.5:
                d_ild = abs(float(raw_s[i, ild_idx]) - float(raw_s[j, ild_idx]))
                if d_ild > 0.22 + 1e-9:
                    continue
            if atk_idx is not None and mask_s[i, atk_idx] > 0.5 and mask_s[j, atk_idx] > 0.5:
                if abs(float(raw_s[i, atk_idx]) - float(raw_s[j, atk_idx])) > 0.30 + 1e-9:
                    continue
            if hslope_idx is not None and mask_s[i, hslope_idx] > 0.5 and mask_s[j, hslope_idx] > 0.5:
                if abs(float(raw_s[i, hslope_idx]) - float(raw_s[j, hslope_idx])) > 0.50 + 1e-9:
                    continue
            if lat_idx is not None and mask_s[i, lat_idx] > 0.5 and mask_s[j, lat_idx] > 0.5:
                if abs(float(raw_s[i, lat_idx]) - float(raw_s[j, lat_idx])) > 0.35 + 1e-9:
                    continue
            edges.append((round(dt_on, 9), round(d_ild, 9), i, j))
    edges.sort()

    parent = list(range(n))
    comp_members: Dict[int, List[int]] = {i: [i] for i in range(n)}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        merged = comp_members[ri] + comp_members[rj]
        # No duplicate pitch inside a gesture node
        if len({pk[a] for a in merged}) != len(merged):
            continue
        # Hard component span caps (`#300` #2, `Entry 044 #4`)
        ons = [on[a] for a in merged]
        if max(ons) - min(ons) > 0.060 + 1e-9:
            continue
        offs = [off[a] for a in merged]
        if max(offs) - min(offs) > 0.120 + 1e-9:
            continue
        if ild_idx is not None:
            ilds = [float(raw_s[a, ild_idx]) for a in merged if mask_s[a, ild_idx] > 0.5]
            if ilds and (max(ilds) - min(ilds) > 0.25 + 1e-9):
                continue
        if ri > rj:
            ri, rj = rj, ri
        parent[rj] = ri
        comp_members[ri] = sorted(merged)
        del comp_members[rj]

    nodes = list(comp_members.values())
    nodes.sort(key=lambda grp: (min(on[a] for a in grp), min(pk[a] for a in grp), grp[0]))
    return nodes


def _build_cannot_link(
    nodes: List[List[int]],
    ev_sorted: List[Dict[str, Any]],
    raw_s: np.ndarray,
    mask_s: np.ndarray,
    ild_idx: Optional[int],
    timbre_cols: Sequence[int],
) -> List[Set[int]]:
    n_nodes = len(nodes)
    cl: List[Set[int]] = [set() for _ in range(n_nodes)]
    on = [float(e["onset_s"]) for e in ev_sorted]
    off = [float(e["offset_s"]) for e in ev_sorted]
    pk = [int(e["pitch_midi"]) for e in ev_sorted]

    # Index nodes by pitch for fast lookup
    by_pitch: Dict[int, List[Tuple[int, int]]] = {}
    for mi, grp in enumerate(nodes):
        for idx in grp:
            by_pitch.setdefault(pk[idx], []).append((mi, idx))

    for _, plist in by_pitch.items():
        if len(plist) < 2:
            continue
        for a in range(len(plist)):
            ma, ia = plist[a]
            for b in range(a + 1, len(plist)):
                mb, ib = plist[b]
                if ma == mb or mb in cl[ma]:
                    continue
                ov = min(off[ia], off[ib]) - max(on[ia], on[ib])
                gap = max(on[ia], on[ib]) - min(off[ia], off[ib])
                has_ild = (ild_idx is not None and mask_s[ia, ild_idx] > 0.5 and mask_s[ib, ild_idx] > 0.5)
                d_ild = abs(float(raw_s[ia, ild_idx]) - float(raw_s[ib, ild_idx])) if has_ild else 0.0

                is_cl = False
                if ov >= 0.100 - 1e-9:
                    if d_ild >= 0.22 - 1e-9:
                        is_cl = True
                    elif timbre_cols:
                        tc = np.asarray(timbre_cols, dtype=np.int64)
                        jv = (mask_s[ia, tc] > 0.5) & (mask_s[ib, tc] > 0.5)
                        if np.any(jv):
                            diff = raw_s[ia, tc[jv]] - raw_s[ib, tc[jv]]
                            if math.sqrt(float(np.sum(diff * diff))) >= 0.90 - 1e-9:
                                is_cl = True
                elif (0.0 - 1e-9) <= gap <= 0.060 + 1e-9:
                    # Strict `|ΔILD| >= 0.40` on `gap <= 0.060 s` (`Entry 044 #6`, `#300` #5)
                    if d_ild >= 0.40 - 1e-9:
                        is_cl = True
                if is_cl:
                    cl[ma].add(mb)
                    cl[mb].add(ma)
    return cl


def _fit_spherical_gmm(
    X: np.ndarray,         # (M, D)
    M_mask: np.ndarray,    # (M, D) in [0, 1]
    C: np.ndarray,         # (M,)
    node_keys: List[Tuple[float, int, int]],
    cl_adj: List[Set[int]],
    k: int,
    sigma_0: float,
    cl_penalty: float,
    x_global: np.ndarray,
    em_temp: float = 0.65,
    dirichlet_alpha: float = 0.5,
    forced_k_mode: bool = False,
    max_iter: int = 40,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministic weighted spherical GMM with sharp-E (`sigma_em`), Dirichlet `pi_w`, and exact missing-dim marginalization."""
    n_m, D = X.shape
    inv_2s2 = 0.5 / (sigma_0 * sigma_0)
    log_norm_d = 0.5 * math.log(2.0 * math.pi * sigma_0 * sigma_0)
    sigma_em = max(sigma_0 * float(em_temp), 1e-4)
    inv_2sem2 = 0.5 / (sigma_em * sigma_em)
    log_norm_em = 0.5 * math.log(2.0 * math.pi * sigma_em * sigma_em)
    n_valid = np.sum(M_mask, axis=1)  # (M,)
    mx = M_mask * X
    mx2 = np.sum(mx * X, axis=1)      # (M,)

    def _sq_dists(mu_mat: np.ndarray) -> np.ndarray:
        d2 = mx2[:, None] - 2.0 * (mx @ mu_mat.T) + (M_mask @ (mu_mat * mu_mat).T)
        return np.maximum(d2, 0.0)

    if k == 1:
        labels = np.zeros(n_m, dtype=np.int32)
        mus, val, cl_w = _recompute_cluster_stats(labels, 1, X, M_mask, C, x_global)
        sq = _sq_dists(mus)[:, 0]
        ll_w = float(np.sum(C * (-inv_2s2 * sq - n_valid * log_norm_d)))
        for m in range(n_m):
            for nb in cl_adj[m]:
                if nb > m:
                    ll_w -= cl_penalty * min(float(C[m]), float(C[nb]))
        return labels, mus, val, cl_w, ll_w

    # Deterministic farthest-first init (`1e-9` distance rounding `#299` #4)
    sq_mean = _sq_dists(x_global[None, :])[:, 0]
    seeds: List[int] = [min(range(n_m), key=lambda m: (round(float(sq_mean[m]), 9), node_keys[m]))]
    mus = np.zeros((k, D), dtype=np.float64)
    mus[0] = np.where(M_mask[seeds[0]] > 1e-9, X[seeds[0]], x_global)
    min_d2 = _sq_dists(mus[0:1])[:, 0]
    used_s = set(seeds)
    for si in range(1, k):
        best_m = max(
            (m for m in range(n_m) if m not in used_s),
            key=lambda m: (round(float(C[m] * min_d2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]),
        )
        seeds.append(best_m)
        used_s.add(best_m)
        mus[si] = np.where(M_mask[best_m] > 1e-9, X[best_m], x_global)
        min_d2 = np.minimum(min_d2, _sq_dists(mus[si : si + 1])[:, 0])

    pi_w = np.full(k, 1.0 / float(k), dtype=np.float64)
    sq_all = _sq_dists(mus)
    cur_lbl = np.argmin(np.round(sq_all, 12), axis=1).astype(np.int32)
    cl_nodes = [m for m in range(n_m) if cl_adj[m]]
    free_mask = np.ones(n_m, dtype=bool)
    if cl_nodes:
        free_mask[cl_nodes] = False
    has_free = bool(np.any(free_mask))
    prev_ll = -1e300
    revivals = 0
    resp = np.zeros((n_m, k), dtype=np.float64)

    for _ in range(max_iter):
        log_pi = np.log(np.maximum(pi_w, 1e-6))
        sq_all = _sq_dists(mus)
        base_logp = log_pi[None, :] - inv_2sem2 * sq_all - (n_valid[:, None] * log_norm_em)

        # Vectorized E-step for all nodes with empty `cl_adj` (100% mathematically identical!)
        ll_data = 0.0
        if has_free:
            bf = base_logp[free_mask]
            lpm = np.max(bf, axis=1, keepdims=True)
            exf = np.exp(bf - lpm)
            sexf = np.maximum(np.sum(exf, axis=1, keepdims=True), 1e-300)
            resp[free_mask] = exf / sexf
            cur_lbl[free_mask] = np.argmax(np.round(bf, 12), axis=1).astype(np.int32)
            ll_data += float(np.sum(C[free_mask] * (lpm[:, 0] + np.log(sexf[:, 0]))))

        # Sequential Gauss-Seidel only on nodes participating in CANNOT-LINK edges
        for m in cl_nodes:
            lp = base_logp[m].copy()
            for nb in cl_adj[m]:
                lp[int(cur_lbl[nb])] -= cl_penalty
            lp_max = float(np.max(lp))
            ex = np.exp(lp - lp_max)
            s_ex = float(np.sum(ex))
            resp[m] = ex / max(s_ex, 1e-300)
            cur_lbl[m] = int(np.argmax(np.round(lp, 12)))
            ll_data += float(C[m]) * (lp_max + math.log(max(s_ex, 1e-300)))

        # Vectorized M-step with symmetric Dirichlet MAP prior (`#307 C1`, `#309 #3`)
        cw = C[:, None] * resp  # (M, k)
        nk = np.sum(cw, axis=0)
        pi_w = (nk + dirichlet_alpha) / max(float(np.sum(nk)) + dirichlet_alpha * float(k), 1e-12)
        den = cw.T @ M_mask     # (k, D)
        num = cw.T @ mx         # (k, D)
        pos = den > 1e-12
        mus = np.where(pos, num / np.where(pos, den, 1.0), x_global[None, :])

        # Deterministic dead-unit revival in `forced_k` mode (`#309 #4`)
        if forced_k_mode and revivals < 3:
            counts = np.bincount(cur_lbl, minlength=k)
            empties = np.flatnonzero(counts == 0)
            if len(empties) > 0:
                sq_cur = _sq_dists(mus)
                active_u = [u for u in range(k) if counts[u] > 0]
                revived_any = False
                for ev_c in empties:
                    if not active_u:
                        break
                    cands = [m for m in range(n_m) if counts[int(cur_lbl[m])] >= 2]
                    if not cands:
                        break
                    md2 = np.min(sq_cur[:, active_u], axis=1)
                    bm = max(cands, key=lambda m: (round(float(C[m] * md2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]))
                    old_u = int(cur_lbl[bm])
                    counts[old_u] -= 1
                    counts[int(ev_c)] += 1
                    cur_lbl[bm] = int(ev_c)
                    mus[int(ev_c)] = np.where(M_mask[bm] > 1e-9, X[bm], x_global)
                    active_u.append(int(ev_c))
                    revived_any = True
                if revived_any:
                    revivals += 1
                    prev_ll = -1e300
                    continue

        if abs(ll_data - prev_ll) < tol:
            break
        prev_ll = ll_data

    # Final non-emptying guarantee for `forced_k_mode` whenever `n_m >= k` (`#307 C1`)
    if forced_k_mode and n_m >= k:
        counts = np.bincount(cur_lbl, minlength=k)
        sq_cur = _sq_dists(mus)
        for ev_c in np.flatnonzero(counts == 0):
            active_u = [u for u in range(k) if counts[u] > 0]
            cands = [m for m in range(n_m) if counts[int(cur_lbl[m])] >= 2]
            if not cands or not active_u:
                break
            md2 = np.min(sq_cur[:, active_u], axis=1)
            bm = max(cands, key=lambda m: (round(float(C[m] * md2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]))
            counts[int(cur_lbl[bm])] -= 1
            counts[int(ev_c)] += 1
            cur_lbl[bm] = int(ev_c)
            mus[int(ev_c)] = np.where(M_mask[bm] > 1e-9, X[bm], x_global)

    # Compact non-empty clusters & evaluate exact `LL_w(K)` for BIC strictly at physical `sigma_0`!
    used_lbls = sorted({int(x) for x in cur_lbl})
    remap = {old: new for new, old in enumerate(used_lbls)}
    labels = np.array([remap[int(x)] for x in cur_lbl], dtype=np.int32)
    mus_c, val_c, cl_w = _recompute_cluster_stats(labels, len(used_lbls), X, M_mask, C, x_global)
    pi_c = (cl_w + dirichlet_alpha) / max(float(np.sum(cl_w)) + dirichlet_alpha * float(len(used_lbls)), 1e-12)
    sq_fin = _sq_dists(mus_c)
    base_fin = np.log(np.maximum(pi_c, 1e-6))[None, :] - inv_2s2 * sq_fin - (n_valid[:, None] * log_norm_d)
    lp_max = np.max(base_fin, axis=1)
    ll_mix = float(np.sum(C * (lp_max + np.log(np.maximum(np.sum(np.exp(base_fin - lp_max[:, None]), axis=1), 1e-300)))))
    for m in cl_nodes:
        lm = int(labels[m])
        for nb in cl_adj[m]:
            if nb > m and int(labels[nb]) == lm:
                ll_mix -= cl_penalty * min(float(C[m]), float(C[nb]))
    return labels, mus_c, val_c, cl_w, ll_mix


def _append_event_cues(
    ev_s: Sequence[Dict[str, Any]],
    raw_s: np.ndarray,
    mask_s: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Append zero-re-cache degree-0 `log_dur` & onset-only `log_coon` (`#311 #1`)."""
    n = len(ev_s)
    cols_r: List[np.ndarray] = []
    if mode in ("dur", "dur_coon"):
        durs = np.array([max(float(e["offset_s"]) - float(e["onset_s"]), 0.02) for e in ev_s], dtype=np.float64)
        ldur = np.clip(np.log2(durs / 0.25) / 2.5, -2.0, 2.0)
        cols_r.append(ldur[:, None])
    if mode == "dur_coon":
        ons = np.array([float(e["onset_s"]) for e in ev_s], dtype=np.float64)
        pks = np.array([int(e["pitch_midi"]) for e in ev_s], dtype=np.int32)
        co = (np.abs(ons[:, None] - ons[None, :]) <= 0.040 + 1e-9) & (pks[:, None] != pks[None, :])
        cnt = np.sum(co, axis=1).astype(np.float64)
        lcoon = np.clip(np.log2(1.0 + cnt) / 2.0, 0.0, 2.0)
        cols_r.append(lcoon[:, None])
    if not cols_r:
        return raw_s, mask_s
    ext_r = np.hstack(cols_r)
    ext_m = np.ones((n, ext_r.shape[1]), dtype=np.float64)
    return np.hstack([raw_s, ext_r]), np.hstack([mask_s, ext_m])


def assign_tracks_g02s2(
    events: Sequence[Dict[str, Any]],
    raw: np.ndarray,
    mask: Optional[np.ndarray] = None,
    conf: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    sigma_0: float = 0.45,
    em_temp: float = 0.65,
    dirichlet_alpha: float = 0.5,
    b_mono_max: float = 1.50,
    b_mono_hi: float = 0.28,
    b_mono_span: float = 0.15,
    cm_rescale_cap: float = 2.0,
    tau_sep: float = 0.95,
    singleton_z: float = 2.40,
    f_co_sym_thr: float = 0.70,
    cl_penalty: float = 4.0,
    max_k: int = 12,
    forced_k: Optional[int] = None,
    event_cues_mode: str = "dur_coon",
    w_dur: float = DEFAULT_W_DUR,
    w_coon: float = DEFAULT_W_COON,
    enable_contraction: bool = True,
    enable_post_merges: bool = True,
    ild_idx: Optional[int] = 0,
    lat_idx: Optional[int] = 4,
    atk_idx: Optional[int] = 5,
    hslope_idx: Optional[int] = 9,
    timbre_cols: Optional[Sequence[int]] = None,
    mono_boost_cols: Optional[Sequence[int]] = None,
    return_diagnostics: bool = False,
) -> Any:
    """Assign persistent polyphonic `track_id`s to `events` (`G02-S2b` Entry 045 spherical GMM)."""
    n_ev = len(events)
    if n_ev == 0:
        return ([], {"k_hat": 0, "m_nodes": 0}) if return_diagnostics else []

    raw_arr = np.asarray(raw, dtype=np.float64)
    d_in = raw_arr.shape[1]
    assert raw_arr.shape[0] == n_ev
    mask_arr = np.ones((n_ev, d_in), dtype=np.float64) if mask is None else np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    conf_arr = np.ones((n_ev,), dtype=np.float64) if conf is None else np.clip(np.asarray(conf, dtype=np.float64), 0.01, 1.0)

    # Canonical input ordering (guarantees exact permutation invariance!)
    perm = sorted(
        range(n_ev),
        key=lambda i: (round(float(events[i]["onset_s"]), 6), int(events[i]["pitch_midi"]), round(float(events[i]["offset_s"]), 6), i),
    )
    ev_s = [events[i] for i in perm]
    raw_s = raw_arr[perm]
    mask_s = mask_arr[perm]
    conf_s = conf_arr[perm]

    # Append zero-re-cache `log_dur` & `log_coon` ONLY when given the standard `D = 13` cache & no fixed `len==13` override
    use_cue_mode = event_cues_mode if (d_in == 13 and (weights is None or len(weights) > 13)) else "none"
    if use_cue_mode != "none":
        raw_s, mask_s = _append_event_cues(ev_s, raw_s, mask_s, use_cue_mode)
    D = raw_s.shape[1]

    if weights is None:
        if d_in == 13 and D == 13:
            w = DEFAULT_WEIGHTS_D13.copy()
        elif d_in == 13 and D == 14:
            w = np.concatenate([DEFAULT_WEIGHTS_D13, np.array([w_dur], dtype=np.float64)])
        elif d_in == 13 and D == 15:
            w = np.concatenate([DEFAULT_WEIGHTS_D13, np.array([w_dur, w_coon], dtype=np.float64)])
        elif D == 14:
            w = np.concatenate([DEFAULT_WEIGHTS_D13, np.array([w_dur], dtype=np.float64)])
        elif D == 15:
            w = np.concatenate([DEFAULT_WEIGHTS_D13, np.array([w_dur, w_coon], dtype=np.float64)])
        else:
            w = np.ones(D, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).copy()
        assert len(w) == D, f"weights len {len(w)} != D {D}"
    w_ref = max(float(np.max(w)), 1e-12)

    if timbre_cols is None:
        timbre_cols = list(range(4, 12)) if d_in == 13 else []
    if mono_boost_cols is None:
        mono_boost_cols = list(range(4, D)) if d_in == 13 else []

    # Single-event fast path
    if n_ev == 1:
        out_s = [{
            "pitch_midi": int(ev_s[0]["pitch_midi"]),
            "onset_s": float(ev_s[0]["onset_s"]),
            "offset_s": float(ev_s[0]["offset_s"]),
            "track_id": "track_1",
        }]
        return (out_s, {"k_hat": 1, "m_nodes": 1, "d_eff": 1.0, "b_mono": 1.0}) if return_diagnostics else out_s

    # Continuous mono boost using `wstd` widened ramp (`0.28 / 0.15`, `#308 #3`; never `MAD`!)
    std_ild = 0.0
    if ild_idx is not None and mono_boost_cols:
        vm = mask_s[:, ild_idx] > 0.5
        if np.sum(vm) >= 2:
            wi = conf_s[vm]
            iv = raw_s[vm, ild_idx]
            mu_i = float(np.sum(wi * iv) / max(float(np.sum(wi)), 1e-12))
            std_ild = math.sqrt(max(float(np.sum(wi * ((iv - mu_i) ** 2)) / max(float(np.sum(wi)), 1e-12)), 0.0))
        b_mono = 1.0 + (b_mono_max - 1.0) * float(np.clip((b_mono_hi - std_ild) / max(b_mono_span, 1e-6), 0.0, 1.0))
        for col in mono_boost_cols:
            w[int(col)] *= b_mono
        # Cap boosted `w_dur_eff <= 0.70` at `sigma_0 <= 0.45` (`@musician #312 #2`, prevents `gt_02`/`gt_01` oversplit!)
        if use_cue_mode in ("dur", "dur_coon") and D >= 14 and sigma_0 <= 0.48:
            w[13] = min(w[13], 0.70)
    else:
        b_mono = 1.0

    # Fixed-denominator smooth-gated monotone `D_eff` (`#307 C2`, `#309 #2`, `mask > 0.1` for continuous `ms`!)
    w2_sum = 0.0
    for d in range(D):
        vm = mask_s[:, d] > 0.1
        if int(np.sum(vm)) >= 2:
            wd = conf_s[vm] * mask_s[vm, d]
            vd = raw_s[vm, d]
            swd = max(float(np.sum(wd)), 1e-12)
            md = float(np.sum(wd * vd) / swd)
            sd = math.sqrt(max(float(np.sum(wd * ((vd - md) ** 2)) / swd), 0.0))
            gate = float(np.clip(sd / 0.05, 0.0, 1.0))
            w2_sum += float(w[d] * w[d]) * (gate * gate)
    d_eff = max(1.0, w2_sum / (w_ref * w_ref))

    # Weighted features `x_d = w_d * raw_d`
    X_ev = raw_s * w[None, :]

    # Step 1: Span-bounded gesture-node contraction
    nodes = _contract_gesture_nodes(ev_s, raw_s, mask_s, ild_idx, lat_idx, atk_idx, hslope_idx, enable_contraction)
    n_m = len(nodes)
    X_m = np.zeros((n_m, D), dtype=np.float64)
    M_m = np.zeros((n_m, D), dtype=np.float64)
    C_m = np.zeros((n_m,), dtype=np.float64)
    node_keys: List[Tuple[float, int, int]] = []
    for mi, grp in enumerate(nodes):
        cg = conf_s[grp]
        mg = mask_s[grp]
        xg = X_ev[grp]
        wm = cg[:, None] * mg
        den = np.sum(wm, axis=0)
        c_sum = float(np.sum(cg))
        pos = den > 1e-12
        X_m[mi, pos] = np.sum(wm[:, pos] * xg[:, pos], axis=0) / den[pos]
        M_m[mi] = den / max(c_sum, 1e-12)
        C_m[mi] = min(c_sum, 2.5)
        node_keys.append((min(float(ev_s[a]["onset_s"]) for a in grp), min(int(ev_s[a]["pitch_midi"]) for a in grp), mi))

    # Bounded node-weight rescale (`#309 #3`, cures `M_eff` starvation while capping noise gain at `2.0x`!)
    if cm_rescale_cap > 1.0 and n_m > 0:
        s_c = min(float(cm_rescale_cap), 1.0 / max(float(np.mean(C_m)), 1e-6))
        if s_c > 1.0:
            C_m = C_m * s_c

    # Global weighted mean per dim
    w_glob = C_m[:, None] * M_m
    den_g = np.sum(w_glob, axis=0)
    x_global = np.zeros(D, dtype=np.float64)
    pg = den_g > 1e-12
    x_global[pg] = np.sum(w_glob[:, pg] * X_m[:, pg], axis=0) / den_g[pg]

    # Step 2: Unison CANNOT-LINK
    cl_adj = _build_cannot_link(nodes, ev_s, raw_s, mask_s, ild_idx, timbre_cols)

    # Step 3: Deterministic spherical GMM + `BIC` (or `forced_k` oracle-K diagnostic mode)
    k_upper = min(int(max_k), n_m)
    m_eff = float(np.sum(C_m))
    log_m = math.log(max(m_eff, 2.0))
    bic_table: Dict[int, float] = {}

    if forced_k is not None:
        kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
        labels, mus, val, cl_w, ll_w = _fit_spherical_gmm(
            X_m, M_m, C_m, node_keys, cl_adj, kf, sigma_0, cl_penalty, x_global,
            em_temp=em_temp, dirichlet_alpha=dirichlet_alpha, forced_k_mode=True,
        )
        bic_table[kf] = -2.0 * ll_w + (kf * (d_eff + 1.0) - 1.0) * log_m
        k_bic = len(mus)
    else:
        best_bic = float("inf")
        best_pack = None
        for k_try in range(1, k_upper + 1):
            lbl, mu_k, val_k, cl_wk, ll_w = _fit_spherical_gmm(
                X_m, M_m, C_m, node_keys, cl_adj, k_try, sigma_0, cl_penalty, x_global,
                em_temp=em_temp, dirichlet_alpha=dirichlet_alpha, forced_k_mode=False,
            )
            k_act = len(mu_k)
            pen = (k_act * (d_eff + 1.0) - 1.0) * log_m
            bic = -2.0 * ll_w + pen
            bic_table[k_try] = bic
            if bic < best_bic - 1e-9 or best_pack is None:
                best_bic = bic
                best_pack = (lbl, mu_k, val_k, cl_wk, k_act)
        assert best_pack is not None
        labels, mus, val, cl_w, k_bic = best_pack

    def _clusters_compatible(u: int, v: int) -> bool:
        nu = np.flatnonzero(labels == u)
        nv_set = set(int(x) for x in np.flatnonzero(labels == v))
        for m in nu:
            if cl_adj[int(m)] & nv_set:
                return False
        return True

    def _merge_pair(u: int, v: int) -> None:
        nonlocal labels, mus, val, cl_w
        if u > v:
            u, v = v, u
        labels[labels == v] = u
        used = sorted({int(x) for x in labels})
        remap = {old: new for new, old in enumerate(used)}
        labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
        mus, val, cl_w = _recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

    on_all = np.array([float(e["onset_s"]) for e in ev_s], dtype=np.float64)
    off_all = np.array([float(e["offset_s"]) for e in ev_s], dtype=np.float64)
    dur_all = np.maximum(off_all - on_all, 0.0)
    pk_all = np.array([int(e["pitch_midi"]) for e in ev_s], dtype=np.int32)

    # Post-BIC merges (skipped when `forced_k` is requested so oracle-K diagnostics inspect exact `K_gt`!)
    if enable_post_merges and forced_k is None:
        # Step 4: Post-BIC minimum inter-centroid separation merge (`tau_sep = 0.95`, `#302 #1`, `#307 C4`)
        if tau_sep > 0.0:
            while len(mus) >= 2:
                k_cur = len(mus)
                best_d = tau_sep - 1e-9
                best_uv: Optional[Tuple[int, int]] = None
                for u in range(k_cur):
                    for v in range(u + 1, k_cur):
                        if not _clusters_compatible(u, v):
                            continue
                        d_uv = _joint_l2(mus[u], val[u], mus[v], val[v], float(cl_w[u]), float(cl_w[v]))
                        if d_uv < best_d:
                            best_d = d_uv
                            best_uv = (u, v)
                if best_uv is None:
                    break
                _merge_pair(best_uv[0], best_uv[1])

        # Step 5: Guarded singleton merge (`len(events_in_v) == 1`, un-averaged `||x_v - mu_u||_2 / sigma_0 <= singleton_z`)
        if singleton_z > 0.0 and n_ev >= 4:
            while len(mus) >= 2:
                k_cur = len(mus)
                best_z = singleton_z + 1e-9
                best_uv = None
                for v in range(k_cur):
                    nv = np.flatnonzero(labels == v)
                    n_ev_v = sum(len(nodes[int(m)]) for m in nv)
                    if n_ev_v != 1:
                        continue
                    for u in range(k_cur):
                        if u == v or not _clusters_compatible(u, v):
                            continue
                        z_uv = _joint_l2(mus[v], val[v], mus[u], val[u], float(cl_w[v]), float(cl_w[u])) / sigma_0
                        if z_uv < best_z:
                            best_z = z_uv
                            best_uv = (u, v)
                if best_uv is None:
                    break
                _merge_pair(best_uv[0], best_uv[1])

        # Step 6: Symmetric common-fate linked-stack merge (`f_co_sym >= 0.70`, vectorized NumPy!)
        if f_co_sym_thr > 0.0:
            while len(mus) >= 2:
                k_cur = len(mus)
                best_f = f_co_sym_thr - 1e-9
                best_uv = None
                ev_by_c: List[np.ndarray] = []
                for c_idx in range(k_cur):
                    ev_c: List[int] = []
                    for m in np.flatnonzero(labels == c_idx):
                        ev_c.extend(nodes[int(m)])
                    ev_by_c.append(np.asarray(ev_c, dtype=np.int64))

                for u in range(k_cur):
                    eu = ev_by_c[u]
                    if len(eu) < 2 or _count_distinct_onset_clusters(on_all[eu]) < 2:
                        continue
                    for v in range(u + 1, k_cur):
                        evv = ev_by_c[v]
                        if len(evv) < 2 or _count_distinct_onset_clusters(on_all[evv]) < 2:
                            continue
                        if not _clusters_compatible(u, v):
                            continue
                        if ild_idx is not None:
                            mu_mask = mask_s[eu, ild_idx] > 0.5
                            mv_mask = mask_s[evv, ild_idx] > 0.5
                            if np.any(mu_mask) and np.any(mv_mask):
                                if abs(float(np.mean(raw_s[eu[mu_mask], ild_idx])) - float(np.mean(raw_s[evv[mv_mask], ild_idx]))) > 0.25 + 1e-9:
                                    continue
                        don = np.abs(on_all[eu, None] - on_all[None, evv]) <= 0.040 + 1e-9
                        dpk = pk_all[eu, None] != pk_all[None, evv]
                        cand = don & dpk
                        if not np.any(cand):
                            continue
                        otol = np.maximum(0.120, 0.20 * np.minimum(dur_all[eu, None], dur_all[None, evv])) + 1e-9
                        doff = np.abs(off_all[eu, None] - off_all[None, evv]) <= otol
                        pair_m = cand & doff
                        f_sym = float(int(np.sum(np.any(pair_m, axis=1))) + int(np.sum(np.any(pair_m, axis=0)))) / float(len(eu) + len(evv))
                        if f_sym > best_f:
                            best_f = f_sym
                            best_uv = (u, v)
                if best_uv is None:
                    break
                _merge_pair(best_uv[0], best_uv[1])

    # Step 7: Canonical `track_id` ordering by `(min_onset_s, min_pitch_midi)`
    k_fin = len(mus)
    ev_lbl = np.zeros(n_ev, dtype=np.int32)
    for mi, grp in enumerate(nodes):
        for a in grp:
            ev_lbl[a] = int(labels[mi])
    c_order = sorted(
        range(k_fin),
        key=lambda c_idx: (
            min(float(ev_s[a]["onset_s"]) for a in range(n_ev) if ev_lbl[a] == c_idx),
            min(int(ev_s[a]["pitch_midi"]) for a in range(n_ev) if ev_lbl[a] == c_idx),
            c_idx,
        ),
    )
    id_map = {c_idx: f"track_{rank + 1}" for rank, c_idx in enumerate(c_order)}

    # Emit exact verbatim `(pitch_midi, onset_s, offset_s)` in sorted canonical order (matches `assign_tracks_s3b`!)
    out: List[Dict[str, Any]] = []
    for a in range(n_ev):
        e = ev_s[a]
        out.append({
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
            "track_id": id_map[int(ev_lbl[a])],
        })

    if return_diagnostics:
        diag = {
            "k_hat": k_fin,
            "k_bic": k_bic,
            "m_nodes": n_m,
            "m_eff": round(m_eff, 4),
            "d_eff": round(d_eff, 4),
            "b_mono": round(b_mono, 4),
            "std_ild": round(std_ild, 4),
            "n_cl_edges": sum(len(s) for s in cl_adj) // 2,
        }
        return out, diag
    return out


# =============================================================================
# 3. EXPANDED `20/20` `--selftest` SUITE (ZERO REAL AUDIO TOUCHED!)
# =============================================================================
def _synth_stereo_note(
    sr: int,
    dur_s: float,
    t_on: float,
    t_off: float,
    pitch: int,
    pan: float = 0.0,
    amps: Sequence[float] = (1.0, 0.5, 0.33, 0.25, 0.2, 0.16),
    atk_s: float = 0.015,
    rel_s: float = 0.025,
    phase_shift_rad: float = 0.0,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    for hi, a in enumerate(amps, start=1):
        ph = 2.0 * math.pi * (hi * f0) * np.maximum(t - t_on, 0.0)
        sig_l += a * np.sin(ph)
        sig_r += a * np.sin(ph + phase_shift_rad * hi)
    env = np.zeros(n, dtype=np.float64)
    i0 = max(0, int(round(t_on * sr)))
    i1 = min(n, int(round(t_off * sr)))
    if i1 > i0:
        m = i1 - i0
        env[i0:i1] = 1.0
        na = min(m, max(1, int(round(atk_s * sr))))
        nr = min(m, max(1, int(round(rel_s * sr))))
        env[i0 : i0 + na] *= np.linspace(0.0, 1.0, na)
        env[i1 - nr : i1] *= np.linspace(1.0, 0.0, nr)
    ang = (pan + 1.0) * 0.25 * math.pi
    gl, gr = math.cos(ang), math.sin(ang)
    return np.stack([gl * env * sig_l, gr * env * sig_r], axis=1)


def _mk_feat(n: int, base: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.tile(np.asarray(base, dtype=np.float64), (n, 1))
    msk = np.ones((n, len(base)), dtype=np.float64)
    return arr, msk


def run_selftest() -> None:
    import importlib.util

    install_blind_guard()

    # #1: Audit guard blocks forbidden paths (including `composition.json`)
    for bad in [
        ROOT / "agent-sound-search" / "gt_benchmark" / "external_eval" / "x.wav",
        BRANCH_ROOT / "custodian_private" / "G02" / "tier_a_blind_v2" / "manifest.json",
        BRANCH_ROOT / "benchmarks" / "G01" / "general_separator_bank" / "foo.npy",
        BRANCH_ROOT / "foo" / "pairing.json",
        BRANCH_ROOT / "foo" / "composition.json",
        BRANCH_ROOT / "foo" / "waves.npz",
    ]:
        blocked = False
        try:
            os.path.exists(bad)
            with open(bad, "rb"):
                pass
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = False
        assert blocked, f"[#1] Failed to block {bad}"
    print("[PASS 01/20] Audit guard blocks all forbidden paths (incl. composition.json)")

    # #2: Empty & single-event
    out0, d0 = assign_tracks_g02s2([], np.zeros((0, 13)), return_diagnostics=True)
    assert out0 == [] and d0["k_hat"] == 0
    e1 = [{"pitch_midi": 60, "onset_s": 0.25, "offset_s": 0.90}]
    out1, d1 = assign_tracks_g02s2(e1, np.zeros((1, 13)), return_diagnostics=True)
    assert len(out1) == 1 and out1[0]["track_id"] == "track_1" and d1["k_hat"] == 1
    print("[PASS 02/20] Empty & single-event determinism")

    # Load frozen S1b front-end (and verify SHAs!) for synthetic-audio tests #3, #10, #11, #19
    assert sha256_file(B1_PATH) == B1_EXPECTED_SHA256
    assert sha256_file(S1B_PATH) == S1B_EXPECTED_SHA256
    spec = importlib.util.spec_from_file_location("g02_s1b_selftest", str(S1B_PATH))
    assert spec is not None and spec.loader is not None
    s1b = importlib.util.module_from_spec(spec)
    sys.modules["g02_s1b_selftest"] = s1b
    spec.loader.exec_module(s1b)
    bank = s1b.MultiResParsevalBankS3(48000)
    cal = s1b.build_parametric_88key_basis_s3(bank)
    centers = s1b.S3_CENTERS
    fe_fn = s1b.extract_bloch6_temporal_front_end

    # #3: Exact 0.5x / 2.0x scale invariance
    w = (
        _synth_stereo_note(48000, 1.8, 0.10, 0.80, 48, pan=-0.6)
        + _synth_stereo_note(48000, 1.8, 0.10, 0.80, 55, pan=-0.6)
        + _synth_stereo_note(48000, 1.8, 0.95, 1.65, 64, pan=+0.7, amps=(1.0, 0.05, 0.6, 0.02, 0.3, 0.01))
    )
    ev3 = [
        {"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.80},
        {"pitch_midi": 55, "onset_s": 0.10, "offset_s": 0.80},
        {"pitch_midi": 64, "onset_s": 0.95, "offset_s": 1.65},
    ]
    f_lo = extract_event_features(0.5 * w, 48000, ev3, bank, cal, centers, extract_fe_fn=fe_fn)
    f_hi = extract_event_features(2.0 * w, 48000, ev3, bank, cal, centers, extract_fe_fn=fe_fn)
    md = float(np.max(np.abs(f_lo["raw"] - f_hi["raw"])))
    mm = float(np.max(np.abs(f_lo["mask"] - f_hi["mask"])))
    assert md < 1e-12 and mm < 1e-12, f"[#3] scale diff raw={md} mask={mm}"
    t_lo = assign_tracks_g02s2(ev3, f_lo["raw"], f_lo["mask"], f_lo["conf"])
    t_hi = assign_tracks_g02s2(ev3, f_hi["raw"], f_hi["mask"], f_hi["conf"])
    assert [e["track_id"] for e in t_lo] == [e["track_id"] for e in t_hi]
    print(f"[PASS 03/20] 0.5x/2.0x scale invariance (max_abs_diff={md:.2e})")

    # #4: Polyphonic 3-note chords with 2.5 s phrase gap -> K*=1 (beating 1.60 s TTL!)
    ev4 = [
        {"pitch_midi": p, "onset_s": t0, "offset_s": t0 + 0.6}
        for t0 in (0.10, 3.20, 6.30)
        for p in (48, 52, 55)
    ]
    r4, m4 = _mk_feat(len(ev4), [0.1, 0.95, 0.8, 0.05, 0.2, 0.1, -0.1, 0.0, 0.2, -0.3, 0.0, -1.0, 0.0])
    for i, e in enumerate(ev4):
        r4[i, 12] = (e["pitch_midi"] - 51.67) / 40.0
    o4, d4 = assign_tracks_g02s2(ev4, r4, m4, return_diagnostics=True)
    assert d4["k_hat"] == 1 and d4["m_nodes"] == 3, f"[#4] {d4}"
    print(f"[PASS 04/20] Polyphonic chords across 2.5 s phrase gap -> K*=1 (nodes={d4['m_nodes']})")

    # #5 & #6: Permutation invariance + verbatim (pitch, onset, offset) preservation
    rng_idx = [7, 2, 0, 8, 4, 1, 6, 3, 5]
    ev5 = [
        {"pitch_midi": 48, "onset_s": 0.1234, "offset_s": 0.7891},
        {"pitch_midi": 64, "onset_s": 0.1234, "offset_s": 0.7891},
        {"pitch_midi": 52, "onset_s": 0.5000, "offset_s": 1.1000},
        {"pitch_midi": 67, "onset_s": 0.5000, "offset_s": 1.1000},
        {"pitch_midi": 55, "onset_s": 0.9000, "offset_s": 1.5000},
        {"pitch_midi": 72, "onset_s": 0.9000, "offset_s": 1.5000},
        {"pitch_midi": 48, "onset_s": 1.3000, "offset_s": 1.9000},
        {"pitch_midi": 64, "onset_s": 1.3000, "offset_s": 1.9000},
        {"pitch_midi": 50, "onset_s": 1.7000, "offset_s": 2.3000},
    ]
    r5 = np.zeros((9, 13))
    for i in range(9):
        r5[i, 0] = -0.7 if i % 2 == 0 else +0.7
    r5[:, 1] = 0.95
    oa = assign_tracks_g02s2(ev5, r5)
    ob = assign_tracks_g02s2([ev5[i] for i in rng_idx], r5[rng_idx])
    assert oa == ob, "[#5] Permutation changed output!"
    assert {(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in oa} == {(e["pitch_midi"], e["onset_s"], e["offset_s"]) for e in ev5}
    assert oa[0]["track_id"] == "track_1" and oa[1]["track_id"] == "track_2"
    print("[PASS 05/20] Permutation invariance & canonical track_id ordering")
    print("[PASS 06/20] Verbatim (pitch_midi, onset_s, offset_s) preservation")

    # #7: Unison crossing CANNOT-LINK (both overlap >= 100 ms & gap <= 60 ms |ΔILD| >= 0.40)
    ev7a = [{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.8}, {"pitch_midi": 60, "onset_s": 0.5, "offset_s": 1.2}]
    r7a = np.zeros((2, 13)); r7a[0, 0] = -0.30; r7a[1, 0] = +0.30
    o7a, d7a = assign_tracks_g02s2(ev7a, r7a, return_diagnostics=True)
    assert d7a["k_hat"] == 2 and d7a["n_cl_edges"] == 1
    ev7b = [{"pitch_midi": 60, "onset_s": 0.1, "offset_s": 0.5}, {"pitch_midi": 60, "onset_s": 0.54, "offset_s": 1.0}]
    r7b = np.zeros((2, 13)); r7b[0, 0] = -0.25; r7b[1, 0] = +0.25  # |ΔILD|=0.50 >= 0.40
    o7b, d7b = assign_tracks_g02s2(ev7b, r7b, return_diagnostics=True)
    assert d7b["k_hat"] == 2 and d7b["n_cl_edges"] == 1
    # Ensure small |ΔILD|=0.25 on gap=40 ms does NOT trigger CANNOT-LINK (protects repeated notes!)
    r7c = np.zeros((2, 13)); r7c[0, 0] = -0.10; r7c[1, 0] = +0.15
    _, d7c = assign_tracks_g02s2(ev7b, r7c, return_diagnostics=True)
    assert d7c["n_cl_edges"] == 0 and d7c["k_hat"] == 1
    print("[PASS 07/20] Unison crossing CANNOT-LINK (overlap & strict 0.40 gap handoff)")

    # #8: Unbounded union-find chaining blocked + |Δatk_sharp| = 0.60 does NOT weld
    ev8 = [{"pitch_midi": 48 + i, "onset_s": 0.10 + 0.035 * i, "offset_s": 0.60} for i in range(5)]
    r8 = np.zeros((5, 13)); m8 = np.ones((5, 13))
    nodes8 = _contract_gesture_nodes(ev8, r8, m8, 0, 4, 5, 9)
    assert len(nodes8) >= 3 and all(max(ev8[a]["onset_s"] for a in g) - min(ev8[a]["onset_s"] for a in g) <= 0.060 + 1e-9 for g in nodes8)
    ev8b = [{"pitch_midi": 36, "onset_s": 0.10, "offset_s": 0.80}, {"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.80}]
    r8b = np.zeros((2, 13)); r8b[0, 5] = 0.0; r8b[1, 5] = 0.60
    nodes8b = _contract_gesture_nodes(ev8b, r8b, np.ones((2, 13)), 0, 4, 5, 9)
    assert len(nodes8b) == 2
    print(f"[PASS 08/20] Span-bounded contraction blocks chaining (nodes={len(nodes8)}) & |d_atk|=0.60 weld")

    # #9: Symmetric f_co_sym: 4+4 co-onset dyads merge to K*=1; 2-note bass + 40-note pad stays K*=2
    ev9a, r9a = [], []
    for ti, t0 in enumerate((0.2, 1.0, 1.8, 2.6)):
        ev9a.append({"pitch_midi": 48, "onset_s": t0, "offset_s": t0 + 0.5})
        r9a.append([0.0, 0.95, 0.8, 0.05, 0.1, 0.9, -0.8, -0.5, 0.8, 0.6, 0.2, -0.2, -0.3])
        ev9a.append({"pitch_midi": 60, "onset_s": t0 + 0.01, "offset_s": t0 + 0.52})
        r9a.append([0.0, 0.80, 0.5, 0.15, 0.9, -0.8, -0.05, 0.2, -0.7, -0.9, -0.2, -1.5, +0.3])
    _, d9a = assign_tracks_g02s2(ev9a, np.array(r9a), return_diagnostics=True)
    assert d9a["k_hat"] == 1, f"[#9a] expected K*=1 linked stack, got {d9a}"
    ev9b, r9b = [], []
    for ti in range(40):
        t0 = 0.2 + 0.4 * ti
        ev9b.append({"pitch_midi": 64, "onset_s": t0, "offset_s": t0 + 0.35})
        r9b.append([0.0, 0.9, 0.7, 0.1, 0.7, -0.7, -0.1, 0.0, -0.5, -0.7, 0.3, -1.5, +0.2])
    for t0 in (0.2, 4.2, 8.2, 12.2):
        ev9b.append({"pitch_midi": 36, "onset_s": t0, "offset_s": t0 + 0.35})
        r9b.append([-0.15, 0.95, 0.9, 0.05, 0.1, 0.9, -0.8, -0.4, 0.9, 0.8, -0.5, -0.2, -0.5])
    _, d9b = assign_tracks_g02s2(ev9b, np.array(r9b), return_diagnostics=True)
    assert d9b["k_bic"] >= 2 and d9b["k_hat"] == 2, f"[#9b] expected K*=2 (4-note downbeat bass vs 40-note pad, f_co_asym=1.0, f_co_sym=0.18), got {d9b}"
    print("[PASS 09/20] Symmetric f_co_sym merges 4+4 stack (K*=1) & protects 4-note bass vs 40-note pad (K*=2)")

    # #10: Same-pitch unison masking before T_body edge-trim (`A6b_03`-style 100 ms slices)
    w10 = (
        _synth_stereo_note(48000, 1.5, 0.20, 1.00, 52, pan=-0.9)
        + _synth_stereo_note(48000, 1.5, 0.30, 1.10, 52, pan=+0.9)
    )
    ev10 = [{"pitch_midi": 52, "onset_s": 0.20, "offset_s": 1.00}, {"pitch_midi": 52, "onset_s": 0.30, "offset_s": 1.10}]
    f10 = extract_event_features(w10, 48000, ev10, bank, cal, centers, extract_fe_fn=fe_fn)
    assert f10["raw"][0, 0] > 0.4 and f10["raw"][1, 0] < -0.4, f"[#10] bad ILD {f10['raw'][:,0]}"
    assert f10["mask"][1, 4] == 0.0 and f10["mask"][1, 5] == 0.0, f"[#10] buried note lat/atk not masked {f10['mask'][1]}"
    print(f"[PASS 10/20] Same-pitch masking before trim (ILD={f10['raw'][0,0]:+.2f}/{f10['raw'][1,0]:+.2f}, buried lat/atk masked)")

    # #11: `iso == 0` frame drop + incremental-onset `ILD` fallback on octave-masked stereo tone
    w11 = (
        _synth_stereo_note(48000, 1.4, 0.10, 0.90, 48, pan=-0.85, amps=(1.0, 0.5, 0.33, 0.25, 0.2, 0.16, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05))
        + _synth_stereo_note(48000, 1.4, 0.50, 1.25, 60, pan=+0.85, amps=(1.0, 0.6, 0.4, 0.3, 0.2, 0.15))
    )
    ev11 = [{"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.90}, {"pitch_midi": 60, "onset_s": 0.50, "offset_s": 1.25}]
    f11 = extract_event_features(w11, 48000, ev11, bank, cal, centers, extract_fe_fn=fe_fn)
    assert f11["raw"][0, 0] > 0.5 and f11["raw"][1, 0] < -0.4, f"[#11] iso==0 drop failed: {f11['raw'][:,0]}"
    # Fully masked octave (`60` inside `48` `0.10..1.25`, starting at `0.50`) -> incremental-onset `ILD` fallback!
    w11b = (
        _synth_stereo_note(48000, 1.4, 0.10, 1.25, 48, pan=-0.85, amps=(0.8, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02))
        + _synth_stereo_note(48000, 1.4, 0.50, 0.90, 60, pan=+0.85, amps=(1.2, 0.8, 0.6, 0.4, 0.3, 0.2))
    )
    ev11b = [{"pitch_midi": 48, "onset_s": 0.10, "offset_s": 1.25}, {"pitch_midi": 60, "onset_s": 0.50, "offset_s": 0.90}]
    f11b = extract_event_features(w11b, 48000, ev11b, bank, cal, centers, extract_fe_fn=fe_fn)
    assert f11b["raw"][1, 0] < -0.3, f"[#11b] incremental-onset ILD fallback failed: {f11b['raw'][1,0]}"
    print(f"[PASS 11/20] iso==0 frame drop ({f11['raw'][1,0]:+.2f}) & incremental-onset ILD fallback ({f11b['raw'][1,0]:+.2f})")

    # #12: M=6 hard-pan (`K*=2`, `#299` #5)
    ev12 = [{"pitch_midi": 48 + i, "onset_s": 0.2 * i, "offset_s": 0.2 * i + 0.4} for i in range(6)]
    r12 = np.zeros((6, 13)); r12[:3, 0] = -0.8; r12[3:, 0] = +0.8; r12[:, 1] = 0.95
    _, d12 = assign_tracks_g02s2(ev12, r12, return_diagnostics=True)
    assert d12["k_hat"] == 2, f"[#12] {d12}"
    print("[PASS 12/20] M=6 hard-pan -> K*=2")

    # #13: M=6 center-pan timbre+register (`K*=2`, `#299` #5)
    r13 = np.zeros((6, 13))
    r13[:, 0] = 0.0; r13[:, 1] = 0.95
    r13[:3, 4:10] = [0.1, 0.9, -0.9, -0.5, 0.8, 0.6]; r13[:3, 12] = -0.45
    r13[3:, 4:10] = [0.9, -0.8, -0.05, 0.4, -0.8, -0.7]; r13[3:, 12] = +0.45
    _, d13 = assign_tracks_g02s2(ev12, r13, return_diagnostics=True)
    assert d13["k_hat"] == 2, f"[#13] {d13}"
    print(f"[PASS 13/20] M=6 center-pan timbre+register -> K*=2 (b_mono={d13['b_mono']}, d_eff={d13['d_eff']})")

    # #14: M=2 `M4_02`-style 1-note bass + strum (`K*=2`, both M=2 `conf=[1,1]` and 1 bass + 5 contracted chord `C_m=2.5`)
    ev14 = [{"pitch_midi": 36, "onset_s": 0.1, "offset_s": 1.0}, {"pitch_midi": 60, "onset_s": 0.3, "offset_s": 1.0}]
    r14 = np.zeros((2, 13))
    r14[0, 0] = -0.65; r14[0, 5] = -0.4; r14[0, 9] = -0.6; r14[0, 12] = -0.35
    r14[1, 0] = +0.65; r14[1, 5] = +0.5; r14[1, 9] = +0.5; r14[1, 12] = +0.35
    _, d14 = assign_tracks_g02s2(ev14, r14, conf=np.array([1.0, 1.0]), return_diagnostics=True)
    assert d14["k_hat"] == 2, f"[#14a] {d14}"
    ev14b = [{"pitch_midi": 36, "onset_s": 0.1, "offset_s": 1.0}] + [
        {"pitch_midi": 52 + 4 * j, "onset_s": 0.30 + 0.01 * j, "offset_s": 1.0} for j in range(5)
    ]
    r14b = np.vstack([r14[0:1], np.tile(r14[1:2], (5, 1))])
    _, d14b = assign_tracks_g02s2(ev14b, r14b, return_diagnostics=True)
    assert d14b["k_hat"] == 2 and d14b["m_nodes"] == 2, f"[#14b] {d14b}"
    print("[PASS 14/20] M=2 M4_02-style 1-note bass + strum -> K*=2 (both 1+1 and 1+5 contracted)")

    # #15: M=2 `A6b_01/02`-style same-pan minor velocity drift (`K*=1`)
    ev15 = [{"pitch_midi": 40, "onset_s": 0.1, "offset_s": 0.85}, {"pitch_midi": 45, "onset_s": 0.9, "offset_s": 1.6}]
    r15 = np.zeros((2, 13))
    r15[0, 0] = 0.0; r15[0, 5] = 0.30; r15[0, 9] = -0.20; r15[0, 12] = -0.06
    r15[1, 0] = 0.0; r15[1, 5] = 0.45; r15[1, 9] = -0.05; r15[1, 12] = +0.06
    _, d15 = assign_tracks_g02s2(ev15, r15, return_diagnostics=True)
    assert d15["k_hat"] == 1, f"[#15] {d15}"
    print("[PASS 15/20] M=2 A6b_01/02-style same-pan minor drift -> K*=1")

    # #16: M=4 `M2_03`-style mono staggered-release chord (`K*=1`)
    ev16 = [
        {"pitch_midi": 48, "onset_s": 0.15, "offset_s": 2.05},
        {"pitch_midi": 52, "onset_s": 0.15, "offset_s": 1.55},
        {"pitch_midi": 55, "onset_s": 0.15, "offset_s": 1.10},
        {"pitch_midi": 64, "onset_s": 0.15, "offset_s": 0.65},
    ]
    r16 = np.zeros((4, 13))
    r16[:, 0] = 0.08; r16[:, 1] = 0.98
    r16[:, 9] = [-0.25, -0.15, -0.05, +0.10]
    r16[:, 12] = (np.array([48, 52, 55, 64]) - 54.75) / 40.0
    _, d16 = assign_tracks_g02s2(ev16, r16, return_diagnostics=True)
    assert d16["k_hat"] == 1 and d16["m_nodes"] == 4, f"[#16] {d16}"
    print("[PASS 16/20] M=4 M2_03-style mono staggered-release chord -> K*=1")

    # #17: M=20 & M_eff=60 stereo-spread key-mapped piano (`K*=1`, `@perceiver #302` #1!)
    for n_p in (20, 60):
        ev17 = [{"pitch_midi": 36 + (i % 36), "onset_s": 0.25 * i, "offset_s": 0.25 * i + 0.4} for i in range(n_p)]
        r17 = np.zeros((n_p, 13))
        ks = np.array([e["pitch_midi"] for e in ev17], dtype=np.float64)
        u = (ks - 54.0) / 18.0  # [-1, +1]
        r17[:, 0] = 0.14 * u    # stereo key-map spread |ΔILD| = 0.28 across 36 st
        r17[:, 1] = 0.90
        r17[:, 9] = 0.18 * u
        r17[:, 10] = 0.22 * u
        r17[:, 12] = (ks - np.mean(ks)) / 40.0
        _, d17 = assign_tracks_g02s2(ev17, r17, return_diagnostics=True)
        assert d17["k_hat"] == 1, f"[#17 n={n_p}] {d17}"
    print("[PASS 17/20] M=20 & M_eff=60 stereo-spread key-mapped piano -> K*=1 (tau_sep guards!)")

    # #18: 3-track dense `mean(c_i) = 0.25` split (`K*=3`, `#301` #5)
    ev18 = [{"pitch_midi": 40 + (i % 3) * 14 + (i % 2), "onset_s": 0.2 * i, "offset_s": 0.2 * i + 0.5} for i in range(36)]
    r18 = np.zeros((36, 13))
    pans = [-0.85, 0.0, +0.85]
    for i in range(36):
        g = i % 3
        r18[i, 0] = pans[g]
        r18[i, 1] = 0.92
        r18[i, 5] = [-0.6, 0.0, +0.7][g]
        r18[i, 12] = [-0.4, 0.0, +0.4][g]
    _, d18 = assign_tracks_g02s2(ev18, r18, conf=np.full(36, 0.25), return_diagnostics=True)
    assert d18["k_hat"] == 3, f"[#18] {d18}"
    print("[PASS 18/20] 3-track dense mean(c_i)=0.25 -> K*=3")

    # #19: Masked-harmonic sawtooth (`48+60` -> `odd_even` masked `m=0`) & `60 ms` staccato + backward `LAT`
    w19 = (
        _synth_stereo_note(48000, 1.0, 0.10, 0.70, 48, pan=0.0)
        + _synth_stereo_note(48000, 1.0, 0.10, 0.70, 60, pan=0.0)
        + _synth_stereo_note(48000, 1.0, 0.80, 0.86, 67, pan=0.0)
    )
    ev19 = [
        {"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.70},
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.70},
        {"pitch_midi": 67, "onset_s": 0.80, "offset_s": 0.86},
    ]
    f19 = extract_event_features(w19, 48000, ev19, bank, cal, centers, extract_fe_fn=fe_fn)
    assert f19["mask"][0, 8] == 0.0, f"[#19] 48 odd_even should be masked when 60 masks even harmonics: {f19['mask'][0]}"
    assert f19["mask"][1, 10] == 0.0, f"[#19] 60 formant should be masked when h1 absent from B_excl: {f19['mask'][1]}"
    assert f19["mask"][2, 5] == 0.0 and f19["mask"][2, 6] == 0.0 and f19["mask"][2, 7] == 0.0, f"[#19] 60 ms staccato not masked"
    # Backward `LAT` clock-skew invariance (shift `t_on` by +30 ms on slow-attack tone!)
    w_lat = _synth_stereo_note(48000, 1.0, 0.20, 0.80, 64, pan=0.0, atk_s=0.14)
    fl_a = extract_event_features(w_lat, 48000, [{"pitch_midi": 64, "onset_s": 0.20, "offset_s": 0.80}], bank, cal, centers, extract_fe_fn=fe_fn)
    fl_b = extract_event_features(w_lat, 48000, [{"pitch_midi": 64, "onset_s": 0.23, "offset_s": 0.80}], bank, cal, centers, extract_fe_fn=fe_fn)
    assert abs(fl_a["raw"][0, 4] - fl_b["raw"][0, 4]) < 0.05, f"[#19] LAT clock skew: {fl_a['raw'][0,4]} vs {fl_b['raw'][0,4]}"
    print(f"[PASS 19/20] Masked-harmonic 48+60, 60 ms staccato mask, & backward LAT invariance (diff={abs(fl_a['raw'][0,4]-fl_b['raw'][0,4]):.4f})")

    # #20: Guarded singleton un-averaged L2 scale (default sigma0=0.55 keeps ||Δ||=2.09; active singleton step merges 1.05 < 1.20 while keeping 1.65 > 1.20!) & `dop_temp` vs `disp`
    ev20 = [{"pitch_midi": 60 + i, "onset_s": 0.3 * i, "offset_s": 0.3 * i + 0.5} for i in range(6)]
    r20_def = np.zeros((6, 13)); r20_def[:5, 0] = -0.35; r20_def[5, 0] = +0.75  # 1.9*1.10 = 2.09 > 1.21
    _, d20d = assign_tracks_g02s2(ev20, r20_def, return_diagnostics=True)
    assert d20d["k_bic"] == 2 and d20d["k_hat"] == 2, f"[#20d] {d20d}"
    r20_keep = np.zeros((6, 13)); r20_keep[:5, 0] = 0.0; r20_keep[5, 0] = 0.87  # 1.9*0.87 = 1.653
    _, d20k = assign_tracks_g02s2(ev20, r20_keep, sigma_0=0.35, singleton_z=3.4, return_diagnostics=True)  # thr = 1.19
    assert d20k["k_bic"] == 2 and d20k["k_hat"] == 2, f"[#20k] {d20k}"
    r20_mrg = np.zeros((6, 13)); r20_mrg[:5, 0] = 0.0; r20_mrg[5, 0] = 0.55     # 1.9*0.55 = 1.045 < 1.19 (and > tau_sep=0.95!)
    _, d20m = assign_tracks_g02s2(ev20, r20_mrg, sigma_0=0.25, singleton_z=4.76, tau_sep=0.95, return_diagnostics=True)  # thr = 1.19
    assert d20m["k_bic"] == 2 and d20m["k_hat"] == 1, f"[#20m] {d20m}"
    # LTI phase-dispersed stereo tone: high `dop_temp` (~1.0, each band stationary!) AND high `disp` (cross-harmonic rotated!)
    w_lti = _synth_stereo_note(48000, 1.0, 0.10, 0.85, 52, pan=0.0, amps=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0), phase_shift_rad=1.05)
    f_lti = extract_event_features(w_lti, 48000, [{"pitch_midi": 52, "onset_s": 0.10, "offset_s": 0.85}], bank, cal, centers, extract_fe_fn=fe_fn)
    assert f_lti["raw"][0, 1] > 0.95 and f_lti["raw"][0, 3] > 0.60, f"[#20 lti] dop={f_lti['raw'][0,1]} disp={f_lti['raw'][0,3]}"
    print(f"[PASS 20/23] Singleton L2 scale (keep=2, merge=1) & LTI dop_temp={f_lti['raw'][0,1]:.3f} vs disp={f_lti['raw'][0,3]:.3f}")

    # #21: `oracle_k` non-collapse on imbalanced `1:5` `M4_02` & `2:4` `M3_02` (`#307 C1`)
    ev21a = [{"pitch_midi": 36 + 4 * i, "onset_s": 0.2 * i, "offset_s": 0.2 * i + 0.5} for i in range(6)]
    r21a = np.zeros((6, 13)); r21a[0, 0] = -0.25; r21a[1:, 0] = +0.20  # Δ = 0.855 < 2*sigma_0 = 0.90!
    _, d21a = assign_tracks_g02s2(ev21a, r21a, forced_k=2, return_diagnostics=True)
    assert d21a["k_hat"] == 2, f"[#21a] imbalanced 1:5 oracle_k collapsed: {d21a}"
    r21b = np.zeros((6, 13)); r21b[:2, 5] = -0.35; r21b[2:, 5] = +0.35; r21b[:2, 12] = -0.25; r21b[2:, 12] = +0.20
    _, d21b = assign_tracks_g02s2(ev21a, r21b, forced_k=2, return_diagnostics=True)
    assert d21b["k_hat"] == 2, f"[#21b] imbalanced 2:4 mono oracle_k collapsed: {d21b}"
    print("[PASS 21/23] oracle_k non-collapse on imbalanced 1:5 & 2:4 (dead-unit revival + sharp-E)")

    # #22: `D_eff` strict monotonicity when zeroing `ild` (fixed weights) & no mono cliff (`b_mono_max=1.5`)
    ev22 = [{"pitch_midi": 48 + i, "onset_s": 0.25 * i, "offset_s": 0.25 * i + 0.5} for i in range(8)]
    r22_st = np.zeros((8, 13)); r22_st[:4, 0] = -0.6; r22_st[4:, 0] = +0.6; r22_st[:4, 4:10] = -0.5; r22_st[4:, 4:10] = +0.5
    r22_mo = r22_st.copy(); r22_mo[:, 0] = 0.0
    _, d22_st = assign_tracks_g02s2(ev22, r22_st, b_mono_max=1.0, return_diagnostics=True)
    _, d22_mo = assign_tracks_g02s2(ev22, r22_mo, b_mono_max=1.0, return_diagnostics=True)
    _, d22_mb = assign_tracks_g02s2(ev22, r22_mo, b_mono_max=1.5, return_diagnostics=True)
    assert d22_mo["d_eff"] <= d22_st["d_eff"] + 1e-9, f"[#22] D_eff non-monotone: {d22_st['d_eff']} -> {d22_mo['d_eff']}"
    assert d22_mb["d_eff"] <= 3.5, f"[#22] D_eff mono cliff: {d22_mb['d_eff']}"
    print(f"[PASS 22/23] D_eff monotone ({d22_st['d_eff']:.2f} -> {d22_mo['d_eff']:.2f}, boosted mono={d22_mb['d_eff']:.2f})")

    # #23: Mixed-duration `K=1` guard vs `w_dur=0.65` + `log_coon` pad/arp separation + `_joint_l2` coverage guard (`#307 C4, C6`)
    ev23_k1 = [
        {"pitch_midi": 52 + (i % 7), "onset_s": 0.6 * i, "offset_s": 0.6 * i + (0.15 if i % 2 == 0 else 0.55)}
        for i in range(12)
    ]
    r23_k1 = np.zeros((12, 13)); r23_k1[:, 0] = 0.0; r23_k1[:, 1] = 0.95
    _, d23_k1 = assign_tracks_g02s2(ev23_k1, r23_k1, return_diagnostics=True)
    assert d23_k1["k_hat"] == 1, f"[#23a] mixed-duration K=1 over-split: {d23_k1}"
    # Same-synth center-pan pad (4-note chords, 2.0 s) vs arp (1-note 0.07 s) -> K*=2!
    ev23_pa = []
    for bar in range(4):
        t0 = bar * 2.0
        for p in (48, 52, 55, 59):
            ev23_pa.append({"pitch_midi": p, "onset_s": t0, "offset_s": t0 + 1.95})
        for step in range(8):
            ev23_pa.append({"pitch_midi": 64 + (step % 4) * 2, "onset_s": t0 + 0.25 * step + 0.125, "offset_s": t0 + 0.25 * step + 0.195})
    r23_pa = np.zeros((len(ev23_pa), 13)); r23_pa[:, 1] = 0.95
    _, d23_pa = assign_tracks_g02s2(ev23_pa, r23_pa, return_diagnostics=True)
    assert d23_pa["k_hat"] == 2, f"[#23b] same-synth pad+arp should split K*=2: {d23_pa}"
    # `_joint_l2` ignores dim with coverage `0.001 < 0.15`
    jl = _joint_l2(np.array([10.0, 0.0]), np.array([0.001, 1.0]), np.array([-10.0, 0.0]), np.array([0.001, 1.0]), 1.0, 1.0)
    assert jl == 0.0, f"[#23c] _joint_l2 failed coverage guard: {jl}"
    print("[PASS 23/23] Mixed-duration K=1 guard, same-synth pad+arp K*=2, & _joint_l2 coverage guard")
    print("\nALL 23/23 G02-S2b SELFTESTS PASS (0 real audio touched, 0 blind_v2 queries)!")


def main() -> int:
    install_blind_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
