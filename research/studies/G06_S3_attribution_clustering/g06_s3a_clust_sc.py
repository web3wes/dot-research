#!/usr/bin/env python3
"""`G06-S3a` Track `S3a-Clust` (`S3-C0..C4`) & Track `S3a-SC` (`S3-G1..G3`) (`R71-Branch-G`, CPU-Only).

Implements certified byte-frozen `G06_S3a_ADDENDUM.md v1.1` (SHA-256 `2ddd41bc...`, §3–§4)
and Director Entry 098 binding amendments (`E98-G2`, `[M-S3a-P-R2-N2]`):
- Zero edits to any frozen module (`g02_s2_clusterer.py`, `g06_s2_rc_gates.py`, `g06_s1r_*`).
- Track `S3a-Clust` (`S3-C0..S3-C4`, `0.0` event detection drift, `c^0` & `L <-> R` invariant):
  - `S3-C0`: verbatim frozen `g02_s2_clusterer` (`D15`, exact `0.0` parity vs Phase 0c / `G06-S0`).
  - `S3-C1`: unit-weighted native `raw_s` (`w_d = 1.0`), native spread gate `g_d = clip(sd_d/0.05, 0, 1)`,
    `d_eff = max(1, sum g_d^2)`, pooled across-cluster diagonal empirical-Bayes variance floored at
    `>= sigma_0^2 = 0.2025` (zero tight-pan variance inversion & zero unpenalized per-cluster BIC DOF),
    smooth uncapped `C_m`, `max_k = 8`, neutral-abstain `_joint_mahalanobis_rms -> None`.
  - `S3-C2`: two-pass residual Bloch-6 stereo unmixing (`E98-G2` aggregate active-frame ratio +
    `[M-S3a-P-R2-N2]` combined multi-masker proportional `<= 0.95 * P_tot[t, b]` cap + soft Wiener
    dominance retaining `iso == 0` frames) feeding frozen `D15` solver.
  - `S3-C3`: strict single-factor purity on frozen `D15` `b_use` (ZERO `S3-C2` unmixing / Wiener
    weighting), appending `4` cues (`ipd_mag_i`, `ic_mag_i`, OLS-detrended `plv_mod_i`, `0..40 ms`
    `micro_atk_i`) with weights `[0.60, 0.60, 0.50, 0.60]` + GLRT-guarded Step 6 (`|dILD| <= 0.25`,
    `f_co_sym >= 0.70`, `median |dt_on| <= 20 ms`, RMS `d_nonpan_glrt <= 1.65`, `|J_np| == 0` abstain).
  - `S3-C4`: exact union `S3-C1 + S3-C2 + S3-C3` (`D = 19`, zero extra tuned constants).
- Track `S3a-SC` (`S2-OL0`, `S2-RC2`, `S3-G1`, `S3-G2`, `S3-G3`, strictly on frozen `S2-RC2` survivors):
  - `S3-G1`: `h = 7..9` (`off in {34, 36, 38}`) unconditional faint-overtone veto (`P < 0.10 * e4`)
    with per-offset (`34 / 36 / 38`) veto tracking.
  - `S3-G2`: `off == 12` phase-decorrelation-invariant `d_ild_matched < 0.14` + `roe_valid is True`
    and `rv <= 0.0` (abstaining whenever uncomputable).
  - `S3-G3`: spatially consistent (`d_ild_raw < 0.14 or ds_raw < 0.22`) `>= 2`-fundamental
    additive-overtone accounting (`ki = k - 12`, `P_safe = max(P, 0) + eps_p`, flanking-partial
    log-interpolation, `r_multi <= 0.65`, `0`-neighbor abstain).
- Strictly pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO_88 = 21
MIDI_HI_88 = 108
N_KEYS_88 = 88

MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97

ALL_CLUST_ARMS: Tuple[str, ...] = ("S3-C0", "S3-C1", "S3-C2", "S3-C3", "S3-C4")
CAND_CLUST_ARMS: Tuple[str, ...] = ("S3-C1", "S3-C2", "S3-C3", "S3-C4")

ALL_SC_ARMS: Tuple[str, ...] = ("S2-OL0", "S2-RC2", "S3-G1", "S3-G2", "S3-G3")
CAND_SC_ARMS: Tuple[str, ...] = ("S3-G1", "S3-G2", "S3-G3")

SC_COMBO_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("rc2_or_g1_g2_g3", ("rc2", "g1", "g2", "g3")),
    ("rc2_or_rc3_or_g1_g2_g3", ("rc2", "rc3", "g1", "g2", "g3")),
)

G3_OFF_TO_H0: Dict[int, int] = {12: 2, 19: 3, 24: 4, 28: 5, 31: 6}
G1_OFFS: Tuple[int, ...] = (34, 36, 38)

# Non-pan dims for Step 6 GLRT (`D = 19`: lat=4, atk_sharp=5, odd_even=8, h_slope=9, ipd=15, ic=16, plv=17, micro_atk=18)
NONPAN_GLRT_DIMS: Tuple[int, ...] = (4, 5, 8, 9, 15, 16, 17, 18)


# =============================================================================
# 1. Shared Event-Frame & Bloch-6 Helpers for Track `S3a-Clust`
# =============================================================================
def _norm_pol6_unit(v: np.ndarray, fl2: float) -> np.ndarray:
    arr = np.maximum(np.asarray(v, dtype=np.float64).ravel()[:6], 0.0)
    s = float(arr[0] + arr[1])
    if s <= fl2:
        return np.full(6, 0.5, dtype=np.float64)
    return arr / s


def _project_v6_stokes_cone_vec(v6: np.ndarray) -> np.ndarray:
    """Closed-form `6`-channel Stokes-cone PSD projection (`(6,)` vector, `c^0` & `L <-> R` symmetric)."""
    arr = np.asarray(v6, dtype=np.float64)
    ll = max(float(arr[0]), 0.0)
    rr = max(float(arr[1]), 0.0)
    re_lr = 0.5 * (float(arr[2]) - float(arr[3]))
    im_lr = 0.5 * (float(arr[4]) - float(arr[5]))
    r_max = math.sqrt(ll * rr)
    mag = math.hypot(re_lr, im_lr)
    if mag > r_max and mag > 1e-300:
        sc = r_max / mag
        re_lr *= sc
        im_lr *= sc
    s = ll + rr
    return np.array([
        ll,
        rr,
        max(0.5 * (s + 2.0 * re_lr), 0.0),
        max(0.5 * (s - 2.0 * re_lr), 0.0),
        max(0.5 * (s + 2.0 * im_lr), 0.0),
        max(0.5 * (s - 2.0 * im_lr), 0.0),
    ], dtype=np.float64)


def _interp_uncoll_profile_9(
    uncoll_p_by_h: Mapping[int, float],
    valid_hs: Sequence[int],
    fl2: float,
) -> Dict[int, float]:
    """Log-linear harmonic power interpolation on `h = 1..9` with non-increasing upper cap (`c^0`)."""
    avail = sorted((int(h), max(float(p), fl2)) for h, p in uncoll_p_by_h.items())
    if not avail:
        return {}
    out: Dict[int, float] = {}
    hs_av = [h for h, _ in avail]
    lp_av = [math.log(p) for _, p in avail]
    lh_av = [math.log(float(h)) for h in hs_av]

    for h_t in valid_hs:
        h = int(h_t)
        if h in uncoll_p_by_h:
            out[h] = max(float(uncoll_p_by_h[h]), fl2)
            continue
        lh = math.log(float(h))
        if len(avail) == 1:
            h0 = hs_av[0]
            p0 = avail[0][1]
            if h >= h0:
                out[h] = max(p0 * ((float(h0) / float(h)) ** 2), fl2)
            else:
                out[h] = max(p0, fl2)
            continue
        # Flanking interpolation if inside `[hs_av[0], hs_av[-1]]`
        if hs_av[0] < h < hs_av[-1]:
            idx_hi = 0
            while hs_av[idx_hi] < h:
                idx_hi += 1
            idx_lo = idx_hi - 1
            frac = (lh - lh_av[idx_lo]) / max(lh_av[idx_hi] - lh_av[idx_lo], 1e-12)
            out[h] = max(math.exp(lp_av[idx_lo] + frac * (lp_av[idx_hi] - lp_av[idx_lo])), fl2)
        elif h > hs_av[-1]:
            # Non-increasing upper slope cap
            sl = (lp_av[-1] - lp_av[-2]) / max(lh_av[-1] - lh_av[-2], 1e-12)
            sl = min(0.0, sl)
            out[h] = max(math.exp(lp_av[-1] + sl * (lh - lh_av[-1])), fl2)
        else:
            # Below minimum uncollided harmonic: conservative lower extension (non-increasing slope)
            sl = (lp_av[1] - lp_av[0]) / max(lh_av[1] - lh_av[0], 1e-12)
            out[h] = max(math.exp(lp_av[0] + min(0.0, sl) * (lh - lh_av[0])), fl2)
    return out


def _compute_s3_c3_four_cues(
    f_all: np.ndarray,
    dur: float,
    onset_masked: bool,
    v6_pool: np.ndarray,
    b_mod: Sequence[int],
    b_atk_use: Sequence[int],
    P_tot: np.ndarray,
    P_fast: np.ndarray,
    fl2: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `4` `S3-C3` non-pan cues (`ipd_mag_i, ic_mag_i, plv_mod_i, micro_atk_i`, `c^0` & `L <-> R`)."""
    raw4 = np.zeros(4, dtype=np.float64)
    mask4 = np.zeros(4, dtype=np.float64)

    # 1. `ipd_mag_i` = `2 * |Im(C_LR_pool)| / (I_pool + fl2)` in `[0, 1]`
    # 2. `ic_mag_i` = `|C_LR_pool| / sqrt(C_LL_pool * C_RR_pool + fl2^2)` in `[0, 1]`
    c_ll = max(float(v6_pool[0]), 0.0)
    c_rr = max(float(v6_pool[1]), 0.0)
    i_pool = c_ll + c_rr
    if i_pool > 0.0:
        re_lr = 0.5 * (float(v6_pool[2]) - float(v6_pool[3]))
        im_lr = 0.5 * (float(v6_pool[4]) - float(v6_pool[5]))
        raw4[0] = float(np.clip((2.0 * abs(im_lr)) / (i_pool + fl2), 0.0, 1.0))
        mask4[0] = 1.0
        mag_lr = math.hypot(re_lr, im_lr)
        raw4[1] = float(np.clip(mag_lr / math.sqrt(c_ll * c_rr + fl2 * fl2), 0.0, 1.0))
        mask4[1] = 1.0

    # 3. `plv_mod_i`: `dur >= 0.160 s` (`>= 8` frames) & `>= 2` valid bands, OLS-detrended log-power corr
    if dur >= 0.160 - 1e-9 and len(f_all) >= 8 and len(b_mod) >= 2:
        n_f = len(f_all)
        t_c = np.arange(n_f, dtype=np.float64)
        t_c = t_c - float(np.mean(t_c))
        t_den = max(float(np.sum(t_c * t_c)), 1e-12)
        detr: List[np.ndarray] = []
        for b in b_mod:
            y = np.log(np.maximum(P_tot[f_all, b], 0.0) + fl2)
            yc = y - float(np.mean(y))
            slope = float(np.sum(t_c * yc)) / t_den
            yr = yc - slope * t_c
            sd = float(np.std(yr))
            if sd >= 1e-4:
                detr.append(yr / sd)
        if len(detr) >= 2:
            corrs: List[float] = []
            for a_i in range(len(detr)):
                for b_i in range(a_i + 1, len(detr)):
                    c_ab = float(np.mean(detr[a_i] * detr[b_i]))
                    corrs.append(float(np.clip(c_ab, -1.0, 1.0)))
            raw4[2] = float(np.clip(0.5 * (1.0 + float(np.mean(corrs))), 0.0, 1.0))
            mask4[2] = 1.0

    # 4. `micro_atk_i`: `dur >= 0.060 s` (`>= 3` frames) & `not onset_masked`, `0..40 ms` vs `>= 40 ms`
    if (not onset_masked) and dur >= 0.060 - 1e-9 and len(f_all) >= 3 and len(b_atk_use) >= 1:
        f_on = int(f_all[0])
        f_end = int(f_all[-1]) + 1
        if f_on + 2 < f_end:
            p_on = float(np.mean(np.sum(P_fast[f_on : f_on + 2][:, b_atk_use], axis=1)))
            p_sus = float(np.mean(np.sum(P_tot[f_on + 2 : f_end][:, b_atk_use], axis=1)))
            raw4[3] = float(np.clip(math.log((p_on + fl2) / (p_sus + fl2)), -3.0, 3.0) / 3.0)
            mask4[3] = 1.0

    return raw4, mask4


def extract_event_features_s3a(
    events: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    centers_hz: np.ndarray,
    fe: Dict[str, Any],
    s2b_mod: Any,
    use_unmix: bool = False,
    compute_c3_cues: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract `D = 13` (plus optional `4` `S3-C3` cues) mixture-only features for Track `S3a-Clust`.

    - `use_unmix=False, compute_c3_cues=False`: delegates verbatim to frozen `g02_s2_clusterer.extract_event_features`.
    - `use_unmix=False, compute_c3_cues=True`: strict single-factor `S3-C3` (frozen `D15` `b_use`, ZERO unmixing/Wiener).
    - `use_unmix=True`: `S3-C2` two-pass residual Bloch-6 stereo unmixing (`E98-G2` + `[M-S3a-P-R2-N2]`) + soft Wiener
      dominance retaining `iso == 0` frames; when `compute_c3_cues=True` (`S3-C4`), computes the `4` cues on unmixed bands.
    """
    n_ev = len(events)
    if (not use_unmix) and (not compute_c3_cues):
        return s2b_mod.extract_event_features(
            wav=None, sr=0, events=events, bank=None, cal=cal,
            centers_hz=centers_hz, fe=fe, also_admission=False,
        )

    if n_ev == 0:
        out_empty: Dict[str, np.ndarray] = {
            "raw": np.zeros((0, 13), dtype=np.float64),
            "mask": np.zeros((0, 13), dtype=np.float64),
            "conf": np.zeros((0,), dtype=np.float64),
        }
        if compute_c3_cues:
            out_empty["c3_raw"] = np.zeros((0, 4), dtype=np.float64)
            out_empty["c3_mask"] = np.zeros((0, 4), dtype=np.float64)
        return out_empty

    times = np.asarray(fe["times"], dtype=np.float64)
    hop_s = float(fe.get("hop_s", 0.020))
    V6_tot = np.asarray(fe["V6_tot"], dtype=np.float64)
    V6_ema = np.asarray(fe["V6_ema"], dtype=np.float64)
    P_tot = np.asarray(fe["P_tot"], dtype=np.float64)
    P_fast = np.asarray(fe["P_fast"], dtype=np.float64)
    P_bg = np.asarray(fe["P_bg"], dtype=np.float64)
    dop_fe = np.asarray(fe["dop"], dtype=np.float64)
    floor_hom = float(fe["floor_hom"])
    fl2 = 2.0 * floor_hom
    T, n_b = P_tot.shape

    key_h_band = cal["key_h_band"]
    h1_band = cal["h1_band"]
    key_h6 = cal["key_h6_bands"]
    bmask_guard = cal["bmask_guard"]

    hb_by_k: Dict[int, List[Tuple[int, int]]] = {}
    hb9_by_k: Dict[int, List[Tuple[int, int]]] = {}
    ball_by_k: Dict[int, List[int]] = {}
    guard_by_k: Dict[int, np.ndarray] = {}
    for k in range(MIDI_LO_88, MIDI_LO_88 + N_KEYS_88):
        ki = k - MIDI_LO_88
        pairs6: List[Tuple[int, int]] = []
        seen6: Set[int] = set()
        for h in range(1, 7):
            b = int(key_h_band[ki, h - 1])
            if h == 1 and b < 0:
                b = int(h1_band[k])
            if 0 <= b < n_b and b not in seen6:
                pairs6.append((h, b))
                seen6.add(b)
        if not pairs6:
            for hi, b in enumerate(key_h6[k]):
                if 0 <= int(b) < n_b and int(b) not in seen6:
                    pairs6.append((hi + 1, int(b)))
                    seen6.add(int(b))
        pairs9: List[Tuple[int, int]] = []
        seen9: Set[int] = set()
        for h in range(1, min(10, key_h_band.shape[1] + 1)):
            b = int(key_h_band[ki, h - 1])
            if h == 1 and b < 0:
                b = int(h1_band[k])
            if 0 <= b < n_b and b not in seen9:
                pairs9.append((h, b))
                seen9.add(b)
        hb_by_k[k] = pairs6
        hb9_by_k[k] = pairs9 if pairs9 else pairs6
        ball_by_k[k] = [b for _, b in pairs6]
        guard_by_k[k] = np.asarray(bmask_guard[k], dtype=bool)[:n_b].copy()

    pitches = [int(np.clip(int(e["pitch_midi"]), MIDI_LO_88, MIDI_HI_88)) for e in events]
    onsets = [float(e["onset_s"]) for e in events]
    offsets = [float(e["offset_s"]) for e in events]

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

    # Precompute candidate frames, `onset_masked`, and `c_mult` for every event (exact `g02_s2` logic)
    ev_prep: List[Dict[str, Any]] = []
    for i in range(n_ev):
        k = pitches[i]
        t_on = onsets[i]
        t_off = max(offsets[i], t_on + 1e-4)
        dur = t_off - t_on
        f0, f1 = ev_frame_ranges[i]
        f_all = np.arange(f0, f1, dtype=np.int64)
        if len(f_all) == 0:
            ev_prep.append({"empty": True, "f_all": f_all, "dur": dur, "t_on": t_on, "t_off": t_off})
            continue
        sp_mask = np.zeros(len(f_all), dtype=bool)
        on_ov = 0.0
        on_win_hi = min(t_off, t_on + 0.08)
        on_win_len = max(on_win_hi - t_on, 1e-6)
        for j in same_pitch_events[k]:
            if j == i:
                continue
            sp_mask |= (times[f_all] >= onsets[j] - 1e-9) & (times[f_all] <= offsets[j] + 1e-9)
            on_ov = max(on_ov, max(0.0, min(on_win_hi, offsets[j]) - max(t_on, onsets[j])))
        onset_masked = (on_ov / on_win_len) >= 0.50
        unov_idx = np.flatnonzero(~sp_mask)
        if len(unov_idx) == 0:
            c_mult = 0.25
            sel_idx = np.arange(len(f_all), dtype=np.int64)
        else:
            c_mult = 1.0
            sel_idx = unov_idx
        unov_dur = len(sel_idx) * hop_s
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
        excl_mat = (occ_count[cand_frames] - gk[None, :]) <= 0
        b_all = ball_by_k[k]
        iso_vals = np.sum(excl_mat[:, b_all], axis=1).astype(np.float64) / float(max(len(b_all), 1))
        ev_prep.append({
            "empty": False, "f_all": f_all, "cand_frames": cand_frames,
            "excl_mat": excl_mat, "iso_vals": iso_vals, "c_mult": c_mult,
            "onset_masked": onset_masked, "dur": dur, "t_on": t_on, "t_off": t_off,
        })

    # --- Standalone `S3-C3` (`use_unmix=False, compute_c3_cues=True`): frozen `D15` features + exact `4` cues on `b_use` ---
    if not use_unmix:
        base_f = s2b_mod.extract_event_features(
            wav=None, sr=0, events=events, bank=None, cal=cal,
            centers_hz=centers_hz, fe=fe, also_admission=False,
        )
        c3_raw = np.zeros((n_ev, 4), dtype=np.float64)
        c3_mask = np.zeros((n_ev, 4), dtype=np.float64)
        for i in range(n_ev):
            pr = ev_prep[i]
            if pr["empty"]:
                continue
            k = pitches[i]
            b_all = ball_by_k[k]
            frames = pr["cand_frames"]
            excl_mat = pr["excl_mat"]
            iso_vals = pr["iso_vals"]
            if np.any(iso_vals > 0.0):
                keep = iso_vals > 0.0
                frames = frames[keep]
                excl_mat = excl_mat[keep]
                iso_vals = iso_vals[keep]
            if len(frames) >= 4:
                k_keep = max(2, int(math.ceil(0.5 * len(frames))))
                e_f = np.sum(P_tot[frames][:, b_all], axis=1)
                e_max = max(float(np.max(e_f)), floor_hom, 1e-30)
                order = sorted(
                    range(len(frames)),
                    key=lambda idx: (-round(float(iso_vals[idx]), 9), -round(float(e_f[idx] / e_max), 9), int(frames[idx])),
                )
                sel = sorted(order[:k_keep])
                frames = frames[sel]
                excl_mat = excl_mat[sel]
                iso_vals = iso_vals[sel]
            v6_pool = np.zeros(6, dtype=np.float64)
            b_excl_seen: Set[int] = set()
            b_use_seen: Set[int] = set()
            frame_packs: List[Tuple[float, float, np.ndarray]] = []
            for fi, t in enumerate(frames):
                iso_t = float(iso_vals[fi])
                ex_row = excl_mat[fi]
                b_ex = [b for b in b_all if bool(ex_row[b])]
                b_excl_seen.update(b_ex)
                b_use = b_ex if len(b_ex) >= 2 else b_all
                b_use_seen.update(b_use)
                vt = V6_tot[t][:, b_use]
                i_sum = float(np.sum(vt[0] + vt[1]))
                frame_packs.append((iso_t, max(i_sum, 0.0), np.sum(vt, axis=1)))
            if frame_packs:
                i_scale = max(float(np.mean([ip for _, ip, _ in frame_packs])), fl2)
                for iso_t, i_pos, vt_sum in frame_packs:
                    alpha_t = (iso_t + 0.05) * ((i_pos if i_pos > 0.0 else fl2) / i_scale)
                    v6_pool += alpha_t * vt_sum
            b_mod = sorted(b_excl_seen)
            b_atk_use = sorted(b_excl_seen) if len(b_excl_seen) >= 2 else (sorted(b_use_seen) if b_use_seen else list(b_all))
            r4, m4 = _compute_s3_c3_four_cues(
                pr["f_all"], pr["dur"], pr["onset_masked"], v6_pool, b_mod, b_atk_use, P_tot, P_fast, fl2,
            )
            c3_raw[i] = r4
            c3_mask[i] = m4
        out_c3 = dict(base_f)
        out_c3["c3_raw"] = c3_raw
        out_c3["c3_mask"] = c3_mask
        return out_c3

    # --- `S3-C2` / `S3-C4` Two-Pass Residual Bloch-6 Stereo Unmixing + Soft Wiener Dominance ---
    # Pass 1: Build uncollided source templates `(pol6_hat_j, P_base_j_by_band, U_j, U_mean_j)` per event `j`
    frame_to_maskers: Dict[int, List[int]] = {}
    src_templates: List[Optional[Dict[str, Any]]] = [None] * n_ev
    for j in range(n_ev):
        pr = ev_prep[j]
        if pr["empty"]:
            continue
        k_j = pitches[j]
        hb9 = hb9_by_k[k_j]
        f_all_j = pr["f_all"]
        gk_j = guard_by_k[k_j].astype(np.int32)
        ex_all_j = (occ_count[f_all_j] - gk_j[None, :]) <= 0

        v6_uncoll_pool = np.zeros(6, dtype=np.float64)
        p_sum_by_h: Dict[int, float] = {}
        cnt_by_h: Dict[int, int] = {}
        u_bands_set: Set[int] = set()
        for fi, t in enumerate(f_all_j):
            ex_r = ex_all_j[fi]
            for h, b in hb9:
                if bool(ex_r[b]):
                    u_bands_set.add(b)
                    v6_uncoll_pool += V6_tot[t, :, b]
                    p_sum_by_h[h] = p_sum_by_h.get(h, 0.0) + float(P_tot[t, b])
                    cnt_by_h[h] = cnt_by_h.get(h, 0) + 1
        if (not u_bands_set) or float(v6_uncoll_pool[0] + v6_uncoll_pool[1]) <= fl2:
            continue

        pol6_hat = _norm_pol6_unit(v6_uncoll_pool, fl2)
        uncoll_p_by_h = {h: p_sum_by_h[h] / float(cnt_by_h[h]) for h in p_sum_by_h if cnt_by_h[h] > 0}
        valid_hs = [h for h, _ in hb9]
        p_interp_h = _interp_uncoll_profile_9(uncoll_p_by_h, valid_hs, fl2)
        p_base_by_band: Dict[int, float] = {b: p_interp_h[h] for h, b in hb9 if h in p_interp_h}

        # Binding `E98-G2`: aggregate active-frame scale ratio over `U_j` & `frames(j)`
        u_bands = sorted(u_bands_set)
        u_series = np.sum(P_tot[f_all_j][:, u_bands], axis=1)
        u_mean_j = max(float(np.mean(u_series)), fl2)
        scale_by_t = {int(f_all_j[fi]): float(u_series[fi]) / u_mean_j for fi in range(len(f_all_j))}
        src_templates[j] = {
            "pol6_hat": pol6_hat,
            "p_base_by_band": p_base_by_band,
            "scale_by_t": scale_by_t,
        }
        for t_int in f_all_j:
            frame_to_maskers.setdefault(int(t_int), []).append(j)

    # Pass 2: Unmixed feature extraction for every event (NEVER drops `iso == 0` frames!)
    raw_out = np.zeros((n_ev, 13), dtype=np.float64)
    mask_out = np.ones((n_ev, 13), dtype=np.float64)
    conf_out = np.zeros((n_ev,), dtype=np.float64)
    c3_raw = np.zeros((n_ev, 4), dtype=np.float64) if compute_c3_cues else None
    c3_mask = np.zeros((n_ev, 4), dtype=np.float64) if compute_c3_cues else None

    for i in range(n_ev):
        pr = ev_prep[i]
        if pr["empty"]:
            mask_out[i, :12] = 0.0
            conf_out[i] = 0.08
            continue
        k = pitches[i]
        t_on, t_off, dur = pr["t_on"], pr["t_off"], pr["dur"]
        onset_masked = pr["onset_masked"]
        f_all = pr["f_all"]
        frames = pr["cand_frames"]
        excl_mat = pr["excl_mat"]
        iso_vals = pr["iso_vals"]
        hb_pairs = hb_by_k[k]
        b_all = ball_by_k[k]
        if len(frames) == 0 or len(b_all) == 0:
            mask_out[i, :12] = 0.0
            conf_out[i] = 0.08
            continue

        v6_pool = np.zeros(6, dtype=np.float64)
        v6_ema_band = np.zeros((6, len(b_all)), dtype=np.float64)
        dop_num = 0.0
        dop_den = 0.0
        fc_num = 0.0
        fc_den = 0.0
        h_energy_acc: Dict[int, float] = {}
        h_weight_acc: Dict[int, float] = {}
        b_excl_seen: Set[int] = set()
        b_wiener_seen: Set[int] = set()
        w_sum_ev = 0.0
        w_cnt_ev = 0
        h1_seen = False

        for fi, t_np in enumerate(frames):
            t = int(t_np)
            ex_row = excl_mat[fi]
            active_maskers = frame_to_maskers.get(t, ())
            for bi_loc, (h_num, b) in enumerate(hb_pairs):
                i_tot_tb = float(V6_tot[t, 0, b] + V6_tot[t, 1, b])
                i_ema_tb = float(V6_ema[t, 0, b] + V6_ema[t, 1, b])
                if bool(ex_row[b]):
                    v6_u = V6_tot[t, :, b]
                    v6_e_u = V6_ema[t, :, b]
                    w_w = 1.0
                    b_excl_seen.add(b)
                else:
                    # Subtract every co-active uncollided masker `j != i` in exact `V6_tot` units (`I = 2 * P_tot`)
                    # with combined multi-masker proportional `<= 0.95 * I_tot` cap (`[M-S3a-P-R2-N2]`)
                    sum_i_hat = 0.0
                    sum_v6_raw = np.zeros(6, dtype=np.float64)
                    for j in active_maskers:
                        if j == i:
                            continue
                        tpl = src_templates[j]
                        if tpl is None:
                            continue
                        pb_j = tpl["p_base_by_band"].get(b)
                        if pb_j is None:
                            continue
                        i_hat_jt = 2.0 * float(tpl["scale_by_t"].get(t, 1.0)) * float(pb_j)
                        if i_hat_jt > 0.0:
                            sum_i_hat += i_hat_jt
                            sum_v6_raw += i_hat_jt * tpl["pol6_hat"]
                    if sum_i_hat > 0.0:
                        sc_tot = min(1.0, (0.95 * max(i_tot_tb, 0.0)) / max(sum_i_hat, fl2))
                        sc_ema = min(1.0, (0.95 * max(i_ema_tb, 0.0)) / max(sum_i_hat, fl2))
                        v6_u = _project_v6_stokes_cone_vec(V6_tot[t, :, b] - sc_tot * sum_v6_raw)
                        v6_e_u = _project_v6_stokes_cone_vec(V6_ema[t, :, b] - sc_ema * sum_v6_raw)
                        w_w = float(np.clip((float(v6_u[0] + v6_u[1])) / (i_tot_tb + fl2), 0.05, 1.0))
                    else:
                        v6_u = V6_tot[t, :, b]
                        v6_e_u = V6_ema[t, :, b]
                        w_w = 0.05
                if w_w >= 0.15:
                    b_wiener_seen.add(b)
                    if h_num == 1:
                        h1_seen = True
                i_u = max(float(v6_u[0] + v6_u[1]), 0.0)
                p_u = 0.5 * i_u
                w_tot = w_w
                w_sum_ev += w_w
                w_cnt_ev += 1
                v6_pool += w_tot * v6_u
                v6_ema_band[:, bi_loc] += w_tot * v6_e_u
                # Compute local DoP on `v6_u` for unmixed bands (`L <-> R` & `c^0` exact)
                sx_u = float(v6_u[2] - v6_u[3])
                sy_u = float(v6_u[4] - v6_u[5])
                sz_u = float(v6_u[0] - v6_u[1])
                dop_u = float(np.clip(math.sqrt(sx_u * sx_u + sy_u * sy_u + sz_u * sz_u) / max(i_u + fl2, 1e-30), 0.0, 1.0)) if (not bool(ex_row[b])) else float(dop_fe[t, b])
                dop_num += w_tot * p_u * dop_u
                dop_den += w_tot * p_u
                fc_num += w_tot * p_u * float(centers_hz[b])
                fc_den += w_tot * p_u
                h_energy_acc[h_num] = h_energy_acc.get(h_num, 0.0) + w_tot * p_u
                h_weight_acc[h_num] = h_weight_acc.get(h_num, 0.0) + w_tot

        # Spatial `0..3`
        pl_i = float(v6_pool[0])
        pr_i = float(v6_pool[1])
        I_i = pl_i + pr_i
        if I_i > 0.0:
            raw_out[i, 0] = float(np.clip((pl_i - pr_i) / I_i, -1.0, 1.0))
        else:
            mask_out[i, 0] = 0.0
        if dop_den > 0.0:
            dop_temp_i = float(np.clip(dop_num / dop_den, 0.0, 1.0))
            raw_out[i, 1] = dop_temp_i
        else:
            dop_temp_i = 0.0
            mask_out[i, 1] = 0.0
        pm_i, ps_i = float(v6_pool[2]), float(v6_pool[3])
        ms_den = pm_i + ps_i
        if ms_den > 0.0:
            raw_out[i, 2] = float(np.clip((pm_i - ps_i) / ms_den, -1.0, 1.0))
        ms_taper = float(np.clip((dop_temp_i - 0.60) / 0.25, 0.0, 1.0)) if (mask_out[i, 1] > 0.0 and ms_den > 0.0) else 0.0
        mask_out[i, 2] = ms_taper * ms_taper

        sx_b = v6_ema_band[2] - v6_ema_band[3]
        sy_b = v6_ema_band[4] - v6_ema_band[5]
        sz_b = v6_ema_band[0] - v6_ema_band[1]
        si_b = v6_ema_band[0] + v6_ema_band[1]
        si_sum = float(np.sum(si_b))
        if si_sum > 0.0:
            sx_s, sy_s, sz_s = float(np.sum(sx_b)), float(np.sum(sy_b)), float(np.sum(sz_b))
            raw_out[i, 3] = float(np.clip(1.0 - math.sqrt(sx_s * sx_s + sy_s * sy_s + sz_s * sz_s) / si_sum, 0.0, 1.0))
        else:
            mask_out[i, 3] = 0.0

        # Temporal & Harmonic Timbre `4..11` (matching frozen `g02_s2._compute_window_features`)
        b_use_list = sorted(b_excl_seen) if len(b_excl_seen) >= 2 else (sorted(b_wiener_seen) if len(b_wiener_seen) >= 2 else list(b_all))
        b_atk_hi = [b for b in b_use_list if float(centers_hz[b]) >= 613.0]
        if b_atk_hi:
            p_curve = np.sum(P_fast[:, b_atk_hi], axis=1)
            fl_sub = float(len(b_atk_hi)) * floor_hom
        else:
            p_curve = np.sum(P_tot[:, b_use_list], axis=1)
            fl_sub = float(len(b_use_list)) * floor_hom
        p_pre = s2b_mod._interp_curve_at(times, p_curve, t_on - 0.02) if t_on >= 0.02 else 0.0
        p_sub = np.maximum(p_curve - p_pre, 0.0)

        i_lo = max(0, int(np.searchsorted(times, max(0.0, t_on - 0.04), side="left")))
        i_hi = min(T, int(np.searchsorted(times, min(t_off, t_on + 0.30), side="right")))
        if onset_masked or dur < 0.06 or (i_hi - i_lo) < 2 or float(np.max(p_sub[i_lo:i_hi])) <= 5.0 * fl_sub:
            mask_out[i, 4] = 0.0
        else:
            t_10_90 = s2b_mod._backward_lat_ms(times[i_lo:i_hi], p_sub[i_lo:i_hi])
            raw_out[i, 4] = float(np.clip(math.log1p(t_10_90 / 10.0) / 3.0, 0.0, 2.0))

        if onset_masked or dur < 0.14:
            mask_out[i, 5] = 0.0
        else:
            p1 = s2b_mod._interp_curve_at(times, p_sub, t_on + 0.04)
            p2 = s2b_mod._interp_curve_at(times, p_sub, t_on + 0.12)
            if max(p1, p2) <= 2.0 * fl_sub:
                mask_out[i, 5] = 0.0
            else:
                raw_out[i, 5] = float(np.clip(math.log((p1 + fl_sub) / (p2 + fl_sub)) / 4.0, -2.0, 2.0))

        if dur < 0.20:
            mask_out[i, 6] = 0.0
        else:
            t_mid = min(t_off, t_on + 0.20)
            j_lo = max(0, int(np.searchsorted(times, t_on, side="left")))
            j_hi = min(T, max(j_lo + 1, int(np.searchsorted(times, t_mid, side="right"))))
            pk_s = float(np.max(p_curve[j_lo:j_hi])) if j_hi > j_lo else 0.0
            pm_s = s2b_mod._interp_curve_at(times, p_curve, t_mid)
            if pk_s <= 2.0 * fl_sub:
                mask_out[i, 6] = 0.0
            else:
                raw_out[i, 6] = float(np.clip(math.log((min(pm_s, pk_s) + fl_sub) / (pk_s + fl_sub)) / 4.0, -2.0, 0.0))

        b_hi_ex = [b for h, b in hb_pairs if h >= 4 and (b in b_excl_seen or b in b_wiener_seen)]
        b_lo_ex = [b for h, b in hb_pairs if h <= 2 and (b in b_excl_seen or b in b_wiener_seen)]
        if dur < 0.20 or not b_hi_ex or not b_lo_ex:
            mask_out[i, 7] = 0.0
        else:
            t_atk = t_on + 0.04
            t_mid = min(t_off, t_on + 0.20)
            eh_mid = float(np.mean([s2b_mod._interp_curve_at(times, P_tot[:, b], t_mid) for b in b_hi_ex]))
            el_mid = float(np.mean([s2b_mod._interp_curve_at(times, P_tot[:, b], t_mid) for b in b_lo_ex]))
            eh_atk = float(np.mean([s2b_mod._interp_curve_at(times, P_tot[:, b], t_atk) for b in b_hi_ex]))
            el_atk = float(np.mean([s2b_mod._interp_curve_at(times, P_tot[:, b], t_atk) for b in b_lo_ex]))
            if max(eh_mid, el_mid, eh_atk, el_atk) <= 2.0 * floor_hom:
                mask_out[i, 7] = 0.0
            else:
                val = (math.log((eh_mid + floor_hom) / (el_mid + floor_hom)) - math.log((eh_atk + floor_hom) / (el_atk + floor_hom))) / 3.0
                raw_out[i, 7] = float(np.clip(val, -2.0, 2.0))

        odd_hs = [h for h in (1, 3, 5) if h in h_energy_acc and h_weight_acc[h] > 0.0]
        even_hs = [h for h in (2, 4, 6) if h in h_energy_acc and h_weight_acc[h] > 0.0]
        if (not odd_hs) or (not even_hs):
            mask_out[i, 8] = 0.0
        else:
            e_odd = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in odd_hs]))
            e_even = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in even_hs]))
            if max(e_odd, e_even) <= 2.0 * floor_hom:
                mask_out[i, 8] = 0.0
            else:
                raw_out[i, 8] = float(np.clip(math.log((e_odd + floor_hom) / (e_even + floor_hom)) / 3.0, -2.0, 2.0))

        hi_hs = [h for h in (4, 5, 6) if h in h_energy_acc and h_weight_acc[h] > 0.0]
        lo_hs = [h for h in (1, 2, 3) if h in h_energy_acc and h_weight_acc[h] > 0.0]
        if (not hi_hs) or (not lo_hs):
            mask_out[i, 9] = 0.0
        else:
            e_hi = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in hi_hs]))
            e_lo = float(np.mean([h_energy_acc[h] / h_weight_acc[h] for h in lo_hs]))
            if max(e_hi, e_lo) <= 2.0 * floor_hom:
                mask_out[i, 9] = 0.0
            else:
                raw_out[i, 9] = float(np.clip(math.log((e_hi + floor_hom) / (e_lo + floor_hom)) / 3.0, -2.0, 2.0))

        if (not h1_seen) or fc_den <= 0.0:
            mask_out[i, 10] = 0.0
        else:
            raw_out[i, 10] = float(np.clip(math.log2(max(fc_num / fc_den, 1.0) / 440.0) / 4.0, -2.0, 2.0))

        if onset_masked:
            mask_out[i, 11] = 0.0
        else:
            o_lo = max(0, int(np.searchsorted(times, t_on, side="left")))
            o_hi = min(T, max(o_lo + 1, int(np.searchsorted(times, min(t_off, t_on + 0.06), side="right"))))
            if o_hi <= o_lo:
                mask_out[i, 11] = 0.0
            else:
                e_bg = float(np.mean(P_bg[o_lo:o_hi][:, b_use_list]))
                e_h = float(np.mean(P_tot[o_lo:o_hi][:, b_use_list]))
                if e_h <= 2.0 * floor_hom:
                    mask_out[i, 11] = 0.0
                else:
                    raw_out[i, 11] = float(np.clip(math.log((e_bg + floor_hom) / (e_h + floor_hom)) / 3.0, -2.0, 2.0))

        mean_w = w_sum_ev / float(max(w_cnt_ev, 1))
        conf_out[i] = float(np.clip(mean_w * pr["c_mult"], 0.08, 1.0))

        if compute_c3_cues and c3_raw is not None and c3_mask is not None:
            b_mod = sorted(b_excl_seen) if len(b_excl_seen) >= 2 else sorted(b_wiener_seen)
            r4, m4 = _compute_s3_c3_four_cues(
                f_all, dur, onset_masked, v6_pool, b_mod, b_use_list, P_tot, P_fast, fl2,
            )
            c3_raw[i] = r4
            c3_mask[i] = m4

    mu_k = float(np.sum(conf_out * np.asarray(pitches, dtype=np.float64)) / max(float(np.sum(conf_out)), 1e-12))
    raw_out[:, 12] = (np.asarray(pitches, dtype=np.float64) - mu_k) / 40.0
    mask_out[:, 12] = 1.0

    out_d: Dict[str, np.ndarray] = {"raw": raw_out, "mask": mask_out, "conf": conf_out}
    if compute_c3_cues and c3_raw is not None and c3_mask is not None:
        out_d["c3_raw"] = c3_raw
        out_d["c3_mask"] = c3_mask
    return out_d


# =============================================================================
# 2. Pooled-EB Diagonal GMM (`S3-C1`/`S3-C4`) & GLRT Step 6 (`S3-C3`/`S3-C4`)
# =============================================================================
def _joint_mahalanobis_rms(
    mu_u: np.ndarray,
    val_u: np.ndarray,
    mu_v: np.ndarray,
    val_v: np.ndarray,
    sigma_sq: np.ndarray,
    active_g: np.ndarray,
    c_u: float,
    c_v: float,
    min_cov: float = 0.15,
) -> Optional[float]:
    """Neutral-abstain RMS standardized Mahalanobis distance (`None` when `|jv| == 0`, NEVER `0.0`!)."""
    cov_u = val_u / max(float(c_u), 1e-12)
    cov_v = val_v / max(float(c_v), 1e-12)
    jv = (cov_u >= min_cov) & (cov_v >= min_cov) & (active_g > 0.1)
    n_jv = int(np.sum(jv))
    if n_jv == 0:
        return None
    diff = mu_u[jv] - mu_v[jv]
    return float(math.sqrt(float(np.mean((diff * diff) / np.maximum(sigma_sq[jv], 1e-12)))))


def _fit_pooled_eb_diag_gmm(
    X: np.ndarray,          # (M, D)
    M_eff: np.ndarray,      # (M, D)
    C: np.ndarray,          # (M,)
    node_keys: List[Tuple[float, int, int]],
    cl_adj: List[Set[int]],
    k: int,
    sigma_0_sq: float,
    cl_penalty: float,
    x_global: np.ndarray,
    s2b_mod: Any,
    em_temp: float = 0.65,
    dirichlet_alpha: float = 0.5,
    forced_k_mode: bool = False,
    max_iter: int = 40,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministic pooled-variance diagonal empirical-Bayes GMM (`sigma_d^2 >= sigma_0^2 = 0.2025` ALWAYS)."""
    n_m, D = X.shape
    sig_sq = np.full(D, sigma_0_sq, dtype=np.float64)
    mx = M_eff * X
    t_sq = float(em_temp * em_temp)

    def _mahal_sq(mu_mat: np.ndarray, s_sq: np.ndarray) -> np.ndarray:
        inv_s = 1.0 / np.maximum(s_sq, 1e-12)
        w_m = M_eff * inv_s[None, :]
        w_mx = w_m * X
        w_mx2 = np.sum(w_mx * X, axis=1)
        d2 = w_mx2[:, None] - 2.0 * np.matmul(w_mx, mu_mat.T) + np.matmul(w_m, (mu_mat * mu_mat).T)
        return np.maximum(d2, 0.0)

    def _log_norm_vec(s_sq: np.ndarray) -> np.ndarray:
        ln_d = 0.5 * np.log(2.0 * math.pi * np.maximum(s_sq, 1e-12))
        return np.matmul(M_eff, ln_d)

    def _pooled_eb_var(resp_mat: np.ndarray, mu_mat: np.ndarray) -> np.ndarray:
        # `cw = C[:, None] * resp_mat` `(M, k)`
        cw = C[:, None] * resp_mat
        den_d = np.sum(np.matmul(cw.T, M_eff), axis=0)  # (D,)
        # `sum_{m, c} cw[m, c] * M_eff[m, d] * (X[m, d] - mu[c, d])^2`
        num_d = np.zeros(D, dtype=np.float64)
        for c_i in range(mu_mat.shape[0]):
            w_c = cw[:, c_i]
            if float(np.sum(w_c)) <= 1e-12:
                continue
            diff = X - mu_mat[c_i : c_i + 1, :]
            num_d += np.sum((w_c[:, None] * M_eff) * (diff * diff), axis=0)
        s_pool = np.where(den_d > 1e-12, num_d / np.maximum(den_d, 1e-12), sigma_0_sq)
        return np.maximum(sigma_0_sq, 0.65 * s_pool + 0.35 * sigma_0_sq)

    if k == 1:
        labels = np.zeros(n_m, dtype=np.int32)
        mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, 1, X, M_eff, C, x_global)
        sig_sq = _pooled_eb_var(np.ones((n_m, 1), dtype=np.float64), mus)
        sq = _mahal_sq(mus, sig_sq)[:, 0]
        ln_v = _log_norm_vec(sig_sq)
        ll_w = float(np.sum(C * (-0.5 * sq - ln_v)))
        for m in range(n_m):
            for nb in cl_adj[m]:
                if nb > m:
                    ll_w -= cl_penalty * min(float(C[m]), float(C[nb]))
        return labels, mus, val, cl_w, sig_sq, ll_w

    # Deterministic farthest-first init
    sq_mean = _mahal_sq(x_global[None, :], sig_sq)[:, 0]
    seeds: List[int] = [min(range(n_m), key=lambda m: (round(float(sq_mean[m]), 9), node_keys[m]))]
    mus = np.zeros((k, D), dtype=np.float64)
    mus[0] = np.where(M_eff[seeds[0]] > 1e-9, X[seeds[0]], x_global)
    min_d2 = _mahal_sq(mus[0:1], sig_sq)[:, 0]
    used_s = set(seeds)
    for si in range(1, k):
        best_m = max(
            (m for m in range(n_m) if m not in used_s),
            key=lambda m: (round(float(C[m] * min_d2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]),
        )
        seeds.append(best_m)
        used_s.add(best_m)
        mus[si] = np.where(M_eff[best_m] > 1e-9, X[best_m], x_global)
        min_d2 = np.minimum(min_d2, _mahal_sq(mus[si : si + 1], sig_sq)[:, 0])

    pi_w = np.full(k, 1.0 / float(k), dtype=np.float64)
    sq_all = _mahal_sq(mus, sig_sq)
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
        s_em_sq = np.maximum(sig_sq * t_sq, 1e-8)
        log_pi = np.log(np.maximum(pi_w, 1e-6))
        sq_em = _mahal_sq(mus, s_em_sq)
        ln_em = np.matmul(M_eff, 0.5 * np.log(2.0 * math.pi * s_em_sq))
        base_logp = log_pi[None, :] - 0.5 * sq_em - ln_em[:, None]

        ll_data = 0.0
        if has_free:
            bf = base_logp[free_mask]
            lpm = np.max(bf, axis=1, keepdims=True)
            exf = np.exp(bf - lpm)
            sexf = np.maximum(np.sum(exf, axis=1, keepdims=True), 1e-300)
            resp[free_mask] = exf / sexf
            cur_lbl[free_mask] = np.argmax(np.round(bf, 12), axis=1).astype(np.int32)
            ll_data += float(np.sum(C[free_mask] * (lpm[:, 0] + np.log(sexf[:, 0]))))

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

        cw = C[:, None] * resp
        nk = np.sum(cw, axis=0)
        pi_w = (nk + dirichlet_alpha) / max(float(np.sum(nk)) + dirichlet_alpha * float(k), 1e-12)
        den = np.matmul(cw.T, M_eff)
        num = np.matmul(cw.T, mx)
        pos = den > 1e-12
        mus = np.where(pos, num / np.where(pos, den, 1.0), x_global[None, :])
        sig_sq = _pooled_eb_var(resp, mus)

        if forced_k_mode and revivals < 3:
            counts = np.bincount(cur_lbl, minlength=k)
            empties = np.flatnonzero(counts == 0)
            if len(empties) > 0:
                sq_cur = _mahal_sq(mus, sig_sq)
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
                    counts[int(cur_lbl[bm])] -= 1
                    counts[int(ev_c)] += 1
                    cur_lbl[bm] = int(ev_c)
                    mus[int(ev_c)] = np.where(M_eff[bm] > 1e-9, X[bm], x_global)
                    active_u.append(int(ev_c))
                    revived_any = True
                if revived_any:
                    revivals += 1
                    prev_ll = -1e300
                    continue

        if abs(ll_data - prev_ll) < tol:
            break
        prev_ll = ll_data

    if forced_k_mode and n_m >= k:
        counts = np.bincount(cur_lbl, minlength=k)
        sq_cur = _mahal_sq(mus, sig_sq)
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
            mus[int(ev_c)] = np.where(M_eff[bm] > 1e-9, X[bm], x_global)

    used_lbls = sorted({int(x) for x in cur_lbl})
    remap = {old: new for new, old in enumerate(used_lbls)}
    labels = np.array([remap[int(x)] for x in cur_lbl], dtype=np.int32)
    k_act = len(used_lbls)
    mus_c, val_c, cl_w = s2b_mod._recompute_cluster_stats(labels, k_act, X, M_eff, C, x_global)
    hard_resp = np.zeros((n_m, k_act), dtype=np.float64)
    hard_resp[np.arange(n_m), labels] = 1.0
    sig_sq_fin = _pooled_eb_var(hard_resp, mus_c)
    pi_c = (cl_w + dirichlet_alpha) / max(float(np.sum(cl_w)) + dirichlet_alpha * float(k_act), 1e-12)
    sq_fin = _mahal_sq(mus_c, sig_sq_fin)
    ln_fin = _log_norm_vec(sig_sq_fin)
    base_fin = np.log(np.maximum(pi_c, 1e-6))[None, :] - 0.5 * sq_fin - ln_fin[:, None]
    lp_max = np.max(base_fin, axis=1)
    ll_mix = float(np.sum(C * (lp_max + np.log(np.maximum(np.sum(np.exp(base_fin - lp_max[:, None]), axis=1), 1e-300)))))
    for m in cl_nodes:
        lm = int(labels[m])
        for nb in cl_adj[m]:
            if nb > m and int(labels[nb]) == lm:
                ll_mix -= cl_penalty * min(float(C[m]), float(C[nb]))
    return labels, mus_c, val_c, cl_w, sig_sq_fin, ll_mix


def _step6_glrt_merge_loop(
    labels: np.ndarray,
    mus: np.ndarray,
    val: np.ndarray,
    cl_w: np.ndarray,
    nodes: List[List[int]],
    ev_s: Sequence[Dict[str, Any]],
    raw_s: np.ndarray,
    mask_s: np.ndarray,
    X_m: np.ndarray,
    M_m: np.ndarray,
    C_m: np.ndarray,
    x_global: np.ndarray,
    cl_adj: List[Set[int]],
    sigma_np_sq: np.ndarray,
    s2b_mod: Any,
    f_co_sym_thr: float = 0.70,
    tau_glrt: float = 1.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Step 6 GLRT-guarded `P2/P6` linked-stack merge (`S3-C3` & `S3-C4`, `v1.1 L224-L228`)."""
    on_all = np.array([float(e["onset_s"]) for e in ev_s], dtype=np.float64)
    off_all = np.array([float(e["offset_s"]) for e in ev_s], dtype=np.float64)
    dur_all = np.maximum(off_all - on_all, 0.0)
    pk_all = np.array([int(e["pitch_midi"]) for e in ev_s], dtype=np.int32)
    np_cols = np.array([d for d in NONPAN_GLRT_DIMS if d < raw_s.shape[1]], dtype=np.int64)

    def _compat(u: int, v: int) -> bool:
        nu = np.flatnonzero(labels == u)
        nv_set = {int(x) for x in np.flatnonzero(labels == v)}
        for m in nu:
            if cl_adj[int(m)] & nv_set:
                return False
        return True

    while len(mus) >= 2:
        k_cur = len(mus)
        best_f = f_co_sym_thr - 1e-9
        best_uv: Optional[Tuple[int, int]] = None
        ev_by_c: List[np.ndarray] = []
        for c_idx in range(k_cur):
            ev_c: List[int] = []
            for m in np.flatnonzero(labels == c_idx):
                ev_c.extend(nodes[int(m)])
            ev_by_c.append(np.asarray(ev_c, dtype=np.int64))

        for u in range(k_cur):
            eu = ev_by_c[u]
            if len(eu) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[eu]) < 2:
                continue
            for v in range(u + 1, k_cur):
                evv = ev_by_c[v]
                if len(evv) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[evv]) < 2:
                    continue
                if not _compat(u, v):
                    continue
                # Retained frozen `|dILD| <= 0.25` pre-check
                mu_m = mask_s[eu, 0] > 0.5
                mv_m = mask_s[evv, 0] > 0.5
                if np.any(mu_m) and np.any(mv_m):
                    if abs(float(np.mean(raw_s[eu[mu_m], 0])) - float(np.mean(raw_s[evv[mv_m], 0]))) > 0.25 + 1e-9:
                        continue
                dt_mat = np.abs(on_all[eu, None] - on_all[None, evv])
                don = dt_mat <= 0.040 + 1e-9
                dpk = pk_all[eu, None] != pk_all[None, evv]
                cand = don & dpk
                if not np.any(cand):
                    continue
                otol = np.maximum(0.120, 0.20 * np.minimum(dur_all[eu, None], dur_all[None, evv])) + 1e-9
                doff = np.abs(off_all[eu, None] - off_all[None, evv]) <= otol
                pair_m = cand & doff
                if not np.any(pair_m):
                    continue
                f_sym = float(int(np.sum(np.any(pair_m, axis=1))) + int(np.sum(np.any(pair_m, axis=0)))) / float(len(eu) + len(evv))
                if f_sym <= best_f:
                    continue
                # Micro-synchrony check (`median |dt_on| <= 20 ms`)
                med_dt = float(np.median(dt_mat[pair_m]))
                if med_dt > 0.020 + 1e-9:
                    continue
                # Non-pan GLRT over jointly covered dims (`cov >= 0.15`; abstain on `|J_np| == 0`!)
                cov_u = np.mean(mask_s[eu][:, np_cols], axis=0)
                cov_v = np.mean(mask_s[evv][:, np_cols], axis=0)
                j_np = (cov_u >= 0.15) & (cov_v >= 0.15)
                if not np.any(j_np):
                    continue
                cols_j = np_cols[j_np]
                w_u = mask_s[eu][:, cols_j]
                w_v = mask_s[evv][:, cols_j]
                mu_u_np = np.sum(w_u * raw_s[eu][:, cols_j], axis=0) / np.maximum(np.sum(w_u, axis=0), 1e-12)
                mu_v_np = np.sum(w_v * raw_s[evv][:, cols_j], axis=0) / np.maximum(np.sum(w_v, axis=0), 1e-12)
                d_glrt = float(math.sqrt(float(np.mean(((mu_u_np - mu_v_np) ** 2) / np.maximum(sigma_np_sq[cols_j], 1e-12)))))
                if d_glrt <= tau_glrt + 1e-9:
                    best_f = f_sym
                    best_uv = (u, v)

        if best_uv is None:
            break
        u_m, v_m = best_uv
        if u_m > v_m:
            u_m, v_m = v_m, u_m
        labels[labels == v_m] = u_m
        used = sorted({int(x) for x in labels})
        remap = {old: new for new, old in enumerate(used)}
        labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
        mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

    return labels, mus, val, cl_w


def _emit_canonical_clustered(
    ev_s: Sequence[Dict[str, Any]],
    nodes: List[List[int]],
    labels: np.ndarray,
    k_fin: int,
) -> List[Dict[str, Any]]:
    n_ev = len(ev_s)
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
    return [
        {
            "pitch_midi": int(ev_s[a]["pitch_midi"]),
            "onset_s": float(ev_s[a]["onset_s"]),
            "offset_s": float(ev_s[a]["offset_s"]),
            "track_id": id_map[int(ev_lbl[a])],
        }
        for a in range(n_ev)
    ]


def assign_tracks_s3a_arm(
    arm: str,
    events: Sequence[Dict[str, Any]],
    feat_pack: Mapping[str, np.ndarray],
    s2b_mod: Any,
    forced_k: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one `G06-S3a` Track `S3a-Clust` arm (`S3-C0..S3-C4`), guaranteeing exact `0.0` event drift."""
    if arm not in ALL_CLUST_ARMS:
        raise ValueError(f"Unknown Track S3a-Clust arm: {arm!r}")
    n_ev = len(events)
    if n_ev == 0:
        return [], {"k_hat": 0, "m_nodes": 0, "d_eff": 0.0}

    raw_in = np.asarray(feat_pack["raw"], dtype=np.float64)
    mask_in = np.clip(np.asarray(feat_pack["mask"], dtype=np.float64), 0.0, 1.0)
    conf_in = np.clip(np.asarray(feat_pack["conf"], dtype=np.float64), 0.01, 1.0)

    # `S3-C0` & `S3-C2`: frozen `D15` solver verbatim (`S3-C2` differs strictly by its unmixed `feat_pack`)
    if arm in ("S3-C0", "S3-C2"):
        out, dg = s2b_mod.assign_tracks_g02s2(
            events, raw_in, mask=mask_in, conf=conf_in,
            event_cues_mode="dur_coon", forced_k=forced_k, return_diagnostics=True,
        )
        return out, dict(dg)

    # Canonical input ordering (exact permutation invariance)
    perm = sorted(
        range(n_ev),
        key=lambda i: (round(float(events[i]["onset_s"]), 6), int(events[i]["pitch_midi"]), round(float(events[i]["offset_s"]), 6), i),
    )
    ev_s = [events[i] for i in perm]
    raw_s = raw_in[perm]
    mask_s = mask_in[perm]
    conf_s = conf_in[perm]
    raw_s, mask_s = s2b_mod._append_event_cues(ev_s, raw_s, mask_s, "dur_coon")  # D = 15

    if arm in ("S3-C3", "S3-C4"):
        c3_r = np.asarray(feat_pack["c3_raw"], dtype=np.float64)[perm]
        c3_m = np.clip(np.asarray(feat_pack["c3_mask"], dtype=np.float64)[perm], 0.0, 1.0)
        raw_s = np.hstack([raw_s, c3_r])
        mask_s = np.hstack([mask_s, c3_m])  # D = 19

    D = int(raw_s.shape[1])
    if n_ev == 1:
        return [{
            "pitch_midi": int(ev_s[0]["pitch_midi"]),
            "onset_s": float(ev_s[0]["onset_s"]),
            "offset_s": float(ev_s[0]["offset_s"]),
            "track_id": "track_1",
        }], {"k_hat": 1, "m_nodes": 1, "d_eff": 1.0}

    # --- `S3-C3`: frozen `D15` Steps 1–5 + `4` non-pan cues `[0.60, 0.60, 0.50, 0.60]` + GLRT Step 6 ---
    if arm == "S3-C3":
        w = np.concatenate([
            s2b_mod.DEFAULT_WEIGHTS_D13,
            np.array([float(s2b_mod.DEFAULT_W_DUR), float(s2b_mod.DEFAULT_W_COON), 0.60, 0.60, 0.50, 0.60], dtype=np.float64),
        ])
        w_ref = max(float(np.max(w)), 1e-12)
        sigma_0 = 0.45
        vm0 = mask_s[:, 0] > 0.5
        std_ild = 0.0
        if int(np.sum(vm0)) >= 2:
            wi = conf_s[vm0]
            iv = raw_s[vm0, 0]
            mu_i = float(np.sum(wi * iv) / max(float(np.sum(wi)), 1e-12))
            std_ild = math.sqrt(max(float(np.sum(wi * ((iv - mu_i) ** 2)) / max(float(np.sum(wi)), 1e-12)), 0.0))
        b_mono = 1.0 + 0.50 * float(np.clip((0.28 - std_ild) / 0.15, 0.0, 1.0))
        for col in range(4, D):
            w[col] *= b_mono
        w[13] = min(w[13], 0.70)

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

        X_ev = raw_s * w[None, :]
        nodes = s2b_mod._contract_gesture_nodes(ev_s, raw_s, mask_s, 0, 4, 5, 9, True)
        n_m = len(nodes)
        X_m = np.zeros((n_m, D), dtype=np.float64)
        M_m = np.zeros((n_m, D), dtype=np.float64)
        C_m = np.zeros((n_m,), dtype=np.float64)
        node_keys: List[Tuple[float, int, int]] = []
        for mi, grp in enumerate(nodes):
            cg, mg, xg = conf_s[grp], mask_s[grp], X_ev[grp]
            wm = cg[:, None] * mg
            den = np.sum(wm, axis=0)
            c_sum = float(np.sum(cg))
            pos = den > 1e-12
            X_m[mi, pos] = np.sum(wm[:, pos] * xg[:, pos], axis=0) / den[pos]
            M_m[mi] = den / max(c_sum, 1e-12)
            C_m[mi] = min(c_sum, 2.5)
            node_keys.append((min(float(ev_s[a]["onset_s"]) for a in grp), min(int(ev_s[a]["pitch_midi"]) for a in grp), mi))
        if n_m > 0:
            s_c = min(2.0, 1.0 / max(float(np.mean(C_m)), 1e-6))
            if s_c > 1.0:
                C_m = C_m * s_c
        w_glob = C_m[:, None] * M_m
        den_g = np.sum(w_glob, axis=0)
        x_global = np.zeros(D, dtype=np.float64)
        pg = den_g > 1e-12
        x_global[pg] = np.sum(w_glob[:, pg] * X_m[:, pg], axis=0) / den_g[pg]

        timbre_cols = list(range(4, 12)) + [15, 16, 17, 18]
        cl_adj = s2b_mod._build_cannot_link(nodes, ev_s, raw_s, mask_s, 0, timbre_cols)
        k_upper = min(12, n_m)
        m_eff = float(np.sum(C_m))
        log_m = math.log(max(m_eff, 2.0))
        if forced_k is not None:
            kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
            labels, mus, val, cl_w, _ = s2b_mod._fit_spherical_gmm(
                X_m, M_m, C_m, node_keys, cl_adj, kf, sigma_0, 4.0, x_global,
                em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=True,
            )
            k_bic = len(mus)
        else:
            best_bic = float("inf")
            best_pack = None
            for k_try in range(1, k_upper + 1):
                lbl, mu_k, val_k, cl_wk, ll_w = s2b_mod._fit_spherical_gmm(
                    X_m, M_m, C_m, node_keys, cl_adj, k_try, sigma_0, 4.0, x_global,
                    em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=False,
                )
                k_act = len(mu_k)
                bic = -2.0 * ll_w + (k_act * (d_eff + 1.0) - 1.0) * log_m
                if bic < best_bic - 1e-9 or best_pack is None:
                    best_bic = bic
                    best_pack = (lbl, mu_k, val_k, cl_wk, k_act)
            assert best_pack is not None
            labels, mus, val, cl_w, k_bic = best_pack

        if forced_k is None:
            def _compat_c3(u: int, v: int) -> bool:
                nu = np.flatnonzero(labels == u)
                nv_set = {int(x) for x in np.flatnonzero(labels == v)}
                return not any(cl_adj[int(m)] & nv_set for m in nu)

            def _merge_c3(u: int, v: int) -> None:
                nonlocal labels, mus, val, cl_w
                if u > v:
                    u, v = v, u
                labels[labels == v] = u
                used = sorted({int(x) for x in labels})
                remap = {old: new for new, old in enumerate(used)}
                labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
                mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

            while len(mus) >= 2:
                k_cur = len(mus)
                best_d, best_uv = 0.95 - 1e-9, None
                for u in range(k_cur):
                    for v in range(u + 1, k_cur):
                        if not _compat_c3(u, v):
                            continue
                        d_uv = s2b_mod._joint_l2(mus[u], val[u], mus[v], val[v], float(cl_w[u]), float(cl_w[v]))
                        if d_uv < best_d:
                            best_d, best_uv = d_uv, (u, v)
                if best_uv is None:
                    break
                _merge_c3(best_uv[0], best_uv[1])

            if n_ev >= 4:
                while len(mus) >= 2:
                    k_cur = len(mus)
                    best_z, best_uv = 2.40 + 1e-9, None
                    for v in range(k_cur):
                        nv = np.flatnonzero(labels == v)
                        if sum(len(nodes[int(m)]) for m in nv) != 1:
                            continue
                        for u in range(k_cur):
                            if u == v or not _compat_c3(u, v):
                                continue
                            z_uv = s2b_mod._joint_l2(mus[v], val[v], mus[u], val[u], float(cl_w[v]), float(cl_w[u])) / sigma_0
                            if z_uv < best_z:
                                best_z, best_uv = z_uv, (u, v)
                    if best_uv is None:
                        break
                    _merge_c3(best_uv[0], best_uv[1])

            sigma_np_sq = np.full(D, sigma_0 * sigma_0, dtype=np.float64)
            labels, mus, val, cl_w = _step6_glrt_merge_loop(
                labels, mus, val, cl_w, nodes, ev_s, raw_s, mask_s, X_m, M_m, C_m, x_global,
                cl_adj, sigma_np_sq, s2b_mod, f_co_sym_thr=0.70, tau_glrt=1.65,
            )

        out = _emit_canonical_clustered(ev_s, nodes, labels, len(mus))
        return out, {"k_hat": len(mus), "k_bic": k_bic, "m_nodes": n_m, "d_eff": round(d_eff, 4)}

    # --- `S3-C1` (`D = 15`) & `S3-C4` (`D = 19`): Unit-weighted Pooled-EB Diagonal Variance GMM/BIC ---
    sigma_0_sq = 0.2025  # `0.45^2`
    sigma_0 = math.sqrt(sigma_0_sq)
    g_d = np.zeros(D, dtype=np.float64)
    for d in range(D):
        vm = mask_s[:, d] > 0.1
        if int(np.sum(vm)) >= 2:
            wd = conf_s[vm] * mask_s[vm, d]
            vd = raw_s[vm, d]
            swd = max(float(np.sum(wd)), 1e-12)
            md = float(np.sum(wd * vd) / swd)
            sd = math.sqrt(max(float(np.sum(wd * ((vd - md) ** 2)) / swd), 0.0))
            g_d[d] = float(np.clip(sd / sigma_0, 0.0, 1.0))
    g2 = g_d * g_d
    d_eff = max(1.0, float(np.sum(g2)))

    nodes = s2b_mod._contract_gesture_nodes(ev_s, raw_s, mask_s, 0, 4, 5, 9, True)
    n_m = len(nodes)
    X_m = np.zeros((n_m, D), dtype=np.float64)
    M_m = np.zeros((n_m, D), dtype=np.float64)
    C_m = np.zeros((n_m,), dtype=np.float64)
    node_keys = []
    for mi, grp in enumerate(nodes):
        cg, mg, xg = conf_s[grp], mask_s[grp], raw_s[grp]  # Unit weights `w_d = 1.0`!
        wm = cg[:, None] * mg
        den = np.sum(wm, axis=0)
        c_sum = float(np.sum(cg))
        pos = den > 1e-12
        X_m[mi, pos] = np.sum(wm[:, pos] * xg[:, pos], axis=0) / den[pos]
        M_m[mi] = den / max(c_sum, 1e-12)
        C_m[mi] = c_sum / (1.0 + 0.15 * max(0.0, c_sum - 2.5))
        node_keys.append((min(float(ev_s[a]["onset_s"]) for a in grp), min(int(ev_s[a]["pitch_midi"]) for a in grp), mi))

    if n_m > 0:
        s_c = min(2.0, 1.0 / max(float(np.mean(C_m)), 1e-6))
        if s_c > 1.0:
            C_m = C_m * s_c

    M_eff = M_m * g2[None, :]
    w_glob = C_m[:, None] * M_eff
    den_g = np.sum(w_glob, axis=0)
    x_global = np.zeros(D, dtype=np.float64)
    pg = den_g > 1e-12
    x_global[pg] = np.sum(w_glob[:, pg] * X_m[:, pg], axis=0) / den_g[pg]

    timbre_cols = list(range(4, 12)) + ([15, 16, 17, 18] if D >= 19 else [])
    cl_adj = s2b_mod._build_cannot_link(nodes, ev_s, raw_s, mask_s, 0, timbre_cols)
    k_upper = min(8, n_m)
    m_eff = float(np.sum(C_m))
    log_m = math.log(max(m_eff, 2.0))

    if forced_k is not None:
        kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
        labels, mus, val, cl_w, sig_sq, _ = _fit_pooled_eb_diag_gmm(
            X_m, M_eff, C_m, node_keys, cl_adj, kf, sigma_0_sq, 4.0, x_global,
            s2b_mod, em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=True,
        )
        k_bic = len(mus)
    else:
        best_bic = float("inf")
        best_pack = None
        for k_try in range(1, k_upper + 1):
            lbl, mu_k, val_k, cl_wk, s_sq_k, ll_w = _fit_pooled_eb_diag_gmm(
                X_m, M_eff, C_m, node_keys, cl_adj, k_try, sigma_0_sq, 4.0, x_global,
                s2b_mod, em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=False,
            )
            k_act = len(mu_k)
            bic = -2.0 * ll_w + (k_act * (d_eff + 1.0) - 1.0) * log_m
            if bic < best_bic - 1e-9 or best_pack is None:
                best_bic = bic
                best_pack = (lbl, mu_k, val_k, cl_wk, s_sq_k, k_act)
        assert best_pack is not None
        labels, mus, val, cl_w, sig_sq, k_bic = best_pack

    if forced_k is None:
        def _compat_eb(u: int, v: int) -> bool:
            nu = np.flatnonzero(labels == u)
            nv_set = {int(x) for x in np.flatnonzero(labels == v)}
            return not any(cl_adj[int(m)] & nv_set for m in nu)

        def _merge_eb(u: int, v: int) -> None:
            nonlocal labels, mus, val, cl_w
            if u > v:
                u, v = v, u
            labels[labels == v] = u
            used = sorted({int(x) for x in labels})
            remap = {old: new for new, old in enumerate(used)}
            labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
            mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

        # Recompute cluster stats on `M_m` (un-gated) so `cov = val / cl_w` measures true raw coverage
        mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(mus), X_m, M_m, C_m, x_global)

        # Step 4: Neutral-abstain RMS Mahalanobis merge (`tau_sep_rms = 0.85`)
        while len(mus) >= 2:
            k_cur = len(mus)
            best_d, best_uv = 0.85 - 1e-9, None
            for u in range(k_cur):
                for v in range(u + 1, k_cur):
                    if not _compat_eb(u, v):
                        continue
                    d_uv = _joint_mahalanobis_rms(mus[u], val[u], mus[v], val[v], sig_sq, g_d, float(cl_w[u]), float(cl_w[v]))
                    if d_uv is not None and d_uv < best_d:
                        best_d, best_uv = d_uv, (u, v)
            if best_uv is None:
                break
            _merge_eb(best_uv[0], best_uv[1])

        # Step 5: Guarded singleton merge (`singleton_z_rms = 2.40`, neutral abstain on `None`)
        if n_ev >= 4:
            while len(mus) >= 2:
                k_cur = len(mus)
                best_z, best_uv = 2.40 + 1e-9, None
                for v in range(k_cur):
                    nv = np.flatnonzero(labels == v)
                    if sum(len(nodes[int(m)]) for m in nv) != 1:
                        continue
                    for u in range(k_cur):
                        if u == v or not _compat_eb(u, v):
                            continue
                        z_uv = _joint_mahalanobis_rms(mus[v], val[v], mus[u], val[u], sig_sq, g_d, float(cl_w[v]), float(cl_w[u]))
                        if z_uv is not None and z_uv < best_z:
                            best_z, best_uv = z_uv, (u, v)
                if best_uv is None:
                    break
                _merge_eb(best_uv[0], best_uv[1])

        # Step 6: `S3-C1` retains frozen linked-stack merge; `S3-C4` uses GLRT-guarded Step 6 with pooled `sig_sq`
        if arm == "S3-C4":
            labels, mus, val, cl_w = _step6_glrt_merge_loop(
                labels, mus, val, cl_w, nodes, ev_s, raw_s, mask_s, X_m, M_m, C_m, x_global,
                cl_adj, sig_sq, s2b_mod, f_co_sym_thr=0.70, tau_glrt=1.65,
            )
        else:
            on_all = np.array([float(e["onset_s"]) for e in ev_s], dtype=np.float64)
            off_all = np.array([float(e["offset_s"]) for e in ev_s], dtype=np.float64)
            dur_all = np.maximum(off_all - on_all, 0.0)
            pk_all = np.array([int(e["pitch_midi"]) for e in ev_s], dtype=np.int32)
            while len(mus) >= 2:
                k_cur = len(mus)
                best_f, best_uv = 0.70 - 1e-9, None
                ev_by_c = []
                for c_idx in range(k_cur):
                    ev_c = []
                    for m in np.flatnonzero(labels == c_idx):
                        ev_c.extend(nodes[int(m)])
                    ev_by_c.append(np.asarray(ev_c, dtype=np.int64))
                for u in range(k_cur):
                    eu = ev_by_c[u]
                    if len(eu) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[eu]) < 2:
                        continue
                    for v in range(u + 1, k_cur):
                        evv = ev_by_c[v]
                        if len(evv) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[evv]) < 2:
                            continue
                        if not _compat_eb(u, v):
                            continue
                        mu_m = mask_s[eu, 0] > 0.5
                        mv_m = mask_s[evv, 0] > 0.5
                        if np.any(mu_m) and np.any(mv_m):
                            if abs(float(np.mean(raw_s[eu[mu_m], 0])) - float(np.mean(raw_s[evv[mv_m], 0]))) > 0.25 + 1e-9:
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
                            best_f, best_uv = f_sym, (u, v)
                if best_uv is None:
                    break
                _merge_eb(best_uv[0], best_uv[1])

    out = _emit_canonical_clustered(ev_s, nodes, labels, len(mus))
    return out, {
        "k_hat": len(mus),
        "k_bic": k_bic,
        "m_nodes": n_m,
        "d_eff": round(d_eff, 4),
        "min_sigma_sq": round(float(np.min(sig_sq)), 6),
    }


def run_all_clust_arms_for_events(
    events: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    centers_hz: np.ndarray,
    fe: Dict[str, Any],
    s2b_mod: Any,
    forced_k: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Run all `5` `S3-C0..C4` arms on one event list, sharing `3` feature packs cleanly."""
    f_base = extract_event_features_s3a(events, cal, centers_hz, fe, s2b_mod, use_unmix=False, compute_c3_cues=False)
    f_c3 = extract_event_features_s3a(events, cal, centers_hz, fe, s2b_mod, use_unmix=False, compute_c3_cues=True)
    f_unmix = extract_event_features_s3a(events, cal, centers_hz, fe, s2b_mod, use_unmix=True, compute_c3_cues=True)

    pack_by_arm = {
        "S3-C0": f_base,
        "S3-C1": f_base,
        "S3-C2": f_unmix,
        "S3-C3": f_c3,
        "S3-C4": f_unmix,
    }
    out_ev: Dict[str, List[Dict[str, Any]]] = {}
    out_dg: Dict[str, Dict[str, Any]] = {}
    for arm in ALL_CLUST_ARMS:
        evs, dg = assign_tracks_s3a_arm(arm, events, pack_by_arm[arm], s2b_mod, forced_k=forced_k)
        out_ev[arm] = evs
        out_dg[arm] = dg
    return out_ev, out_dg


# =============================================================================
# 3. Track `S3a-SC` — Bounded `G01_SC` Open-Loop Frontier (`S3-G1..S3-G3`)
# =============================================================================
def _g3_predict_harmonic_power(
    lo_ki: int,
    h_c: int,
    u_hs: Sequence[int],
    P_tot: np.ndarray,
    eps_p: float,
) -> Optional[float]:
    """Exact `v1.1 §4.1` domain-safe flanking-partial log-interpolation (`ki = k - 12`, `c^0`)."""
    if not u_hs:
        return None

    def _p_safe(h_1based: int) -> float:
        return max(float(P_tot[lo_ki, h_1based - 1]), 0.0) + eps_p

    lower = [h for h in u_hs if h <= h_c]
    upper = [h for h in u_hs if h > h_c]
    # Exact flanking `h_a < h_c < h_b`
    strict_lower = [h for h in u_hs if h < h_c]
    if strict_lower and upper:
        h_a = strict_lower[-1]
        h_b = upper[0]
        lpa = math.log(_p_safe(h_a))
        lpb = math.log(_p_safe(h_b))
        frac = (math.log(float(h_c)) - math.log(float(h_a))) / max(math.log(float(h_b)) - math.log(float(h_a)), 1e-12)
        return float(math.exp(lpa + frac * (lpb - lpa)))
    if len(lower) >= 2:
        h_a, h_b = lower[-2], lower[-1]
        if h_b == h_c:
            return float(_p_safe(h_b))
        lpa = math.log(_p_safe(h_a))
        lpb = math.log(_p_safe(h_b))
        sl = min(0.0, (lpb - lpa) / max(math.log(float(h_b)) - math.log(float(h_a)), 1e-12))
        return float(math.exp(lpb + sl * (math.log(float(h_c)) - math.log(float(h_b)))))
    if len(lower) == 1:
        h_u = lower[0]
        return float(_p_safe(h_u) * ((float(h_u) / float(h_c)) ** 2))
    return None


def solve_s3a_sc_all(
    score_s1r0_97: np.ndarray,
    rc_fix_res: Mapping[str, Any],
    ex_s3: Mapping[str, Any],
    base_s0: Mapping[str, Any],
    mw_ext: Optional[Any],
    fe: Any,
    sv: Any,
    srm: Any,
    rcg: Any,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Run frozen `S2-OL0`/`S2-RC2` + single-factor `S3-G1`, `S3-G2`, `S3-G3` strictly on `S2-RC2` survivors.

    Throughout `§4`, `ki = k - 12` (`MIDI_LO_97 = 12`, `N_KEYS_97 = 97`, `N_HARM_MAX = 9`).
    """
    rc_pack = rcg.solve_s2_rc_all(
        score_s1r0_97=score_s1r0_97,
        rc_fix_res=rc_fix_res,
        ex_s3=ex_s3,
        base_s0=base_s0,
        mw_ext=mw_ext,
        fe=fe,
        sv=sv,
        srm=srm,
        modes=("rc2", "rc3"),
        record_trace=bool(record_trace),
    )

    sc_ol0 = np.asarray(score_s1r0_97, dtype=np.float64).copy()
    sc_rc2 = np.asarray(rc_pack["scores"]["S2-RC2"], dtype=np.float64).copy()
    out_scores: Dict[str, np.ndarray] = {
        "S2-OL0": sc_ol0,
        "S2-RC2": sc_rc2,
        "S3-G1": sc_rc2.copy(),
        "S3-G2": sc_rc2.copy(),
        "S3-G3": sc_rc2.copy(),
    }

    rc_cands: List[int] = list(rc_pack["rc_cands"])
    v_rc2: List[bool] = list(rc_pack["veto_masks"]["rc2"])
    v_rc3: List[bool] = list(rc_pack["veto_masks"]["rc3"])
    v_g1: List[bool] = list(v_rc2)
    v_g2: List[bool] = list(v_rc2)
    v_g3: List[bool] = list(v_rc2)
    g1_veto_offsets_by_cand: List[List[int]] = [[] for _ in rc_cands]

    sel_s0: List[int] = sorted(int(k) for k in base_s0["selected"])
    sel_s0_set: Set[int] = set(sel_s0)
    p_ref = float(ex_s3.get("p_ref", 0.0))
    if not rc_cands or p_ref <= 0.0:
        return {
            "scores": out_scores,
            "rc_cands": rc_cands,
            "veto_masks": {"rc2": v_rc2, "rc3": v_rc3, "g1": v_g1, "g2": v_g2, "g3": v_g3},
            "g1_veto_offsets_by_cand": g1_veto_offsets_by_cand,
            "sub_a0_bypass_off_kept": list(rc_pack["sub_a0_bypass_off_kept"]),
            "trace": list(rc_pack["trace"]),
        }

    valid = ex_s3["valid"]
    is_pk = ex_s3["is_pk"]
    snr0 = ex_s3["snr_sp_db"]
    P_tot = ex_s3["P_tot"]
    C_LL, C_RR, C_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    f0_97 = ex_s3["f0_97"]
    f_nyq = float(ex_s3["f_nyq"])
    proj_map_s0: Mapping[int, Tuple[float, float, complex, float]] = base_s0["proj"]
    eps_p = 1e-12 * p_ref
    n_harm_max = int(P_tot.shape[1])

    roe_raw_cache: Dict[int, Optional[float]] = {}

    def _get_roe_valid(lo_k: int) -> Optional[float]:
        if lo_k not in roe_raw_cache:
            if (lo_k - 12) in sel_s0_set or (lo_k - 24) in sel_s0_set:
                roe_raw_cache[lo_k] = None
            else:
                lo_ki = lo_k - MIDI_LO_97
                rv, _, _ = fe.compute_r_oe_from_powers(P_tot[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                roe_raw_cache[lo_k] = float(rv) if (rv is not None and math.isfinite(float(rv))) else None
        return roe_raw_cache[lo_k]

    trace_rows: List[Dict[str, Any]] = list(rc_pack["trace"]) if record_trace else []

    for ci_c, k in enumerate(rc_cands):
        # Strictly evaluate `S3-G1..G3` on `S2-RC2` survivors (`k >= 21`, `not v_rc2[ci_c]`)
        if v_rc2[ci_c] or k < MIDI_LO_88:
            continue
        ki = k - MIDI_LO_97
        skip_h1_k = bool((k - 12) in sel_s0_set)
        R_k = sv._estimate_key_projector(C_LL, C_RR, C_LR, is_pk, valid, snr0, ki, p_ref, skip_h1=skip_h1_k)
        r_k = rcg.native_res_for_hz(float(f0_97[ki]))

        # --- `S3-G1`: `h = 7..9` (`off in {34, 36, 38}`) faint overtone veto ---
        g1_hit_offs: List[int] = []
        p_h1_k = float(P_tot[ki, 0])
        for lo_k in sel_s0:
            off = k - lo_k
            if off not in G1_OFFS:
                continue
            lo_ki = lo_k - MIDI_LO_97
            e4 = float(srm._p_env4(P_tot, valid, lo_ki))
            if p_h1_k < 0.10 * e4:
                g1_hit_offs.append(int(off))
        if g1_hit_offs:
            v_g1[ci_c] = True
            g1_veto_offsets_by_cand[ci_c] = sorted(set(g1_hit_offs))
            out_scores["S3-G1"][ki] = -1.0

        # --- `S3-G2`: `off == 12` phase-decorrelation-invariant `d_ild_matched < 0.14` + `roe_valid` & `rv <= 0` ---
        g2_veto = False
        g2_diag_info: Optional[Dict[str, Any]] = None
        for lo_k in sel_s0:
            if (k - lo_k) != 12:
                continue
            R_lo = proj_map_s0.get(lo_k)
            if R_lo is None:
                continue
            lo_ki = lo_k - MIDI_LO_97
            d_ild_raw = 0.5 * abs((float(R_lo[0]) - float(R_lo[1])) - (float(R_k[0]) - float(R_k[1])))
            r_lo = rcg.native_res_for_hz(float(f0_97[lo_ki]))
            d_ild_m = d_ild_raw
            if r_lo != r_k and mw_ext is not None:
                R_lo_m = mw_ext.get_projector(r_lo, lo_k, skip_h1=False)
                R_k_m = mw_ext.get_projector(r_lo, k, skip_h1=skip_h1_k)
                d_ild_m = 0.5 * abs((float(R_lo_m[0]) - float(R_lo_m[1])) - (float(R_k_m[0]) - float(R_k_m[1])))
            rv = _get_roe_valid(lo_k)
            roe_valid = rv is not None
            if roe_valid and float(rv) <= 0.0 and d_ild_m < 0.14:
                g2_veto = True
            g2_diag_info = {
                "lo_k": int(lo_k), "d_ild_matched": round(d_ild_m, 6),
                "roe_valid": roe_valid, "roe": round(float(rv), 6) if rv is not None else None,
            }
            if g2_veto:
                break
        if g2_veto:
            v_g2[ci_c] = True
            out_scores["S3-G2"][ki] = -1.0

        # --- `S3-G3`: Spatially consistent `>= 2`-fundamental additive-overtone accounting (`h = 2..6`) ---
        qual_funds: List[Tuple[int, int]] = []
        for lo_k in sel_s0:
            off = k - lo_k
            h_0 = G3_OFF_TO_H0.get(off)
            if h_0 is None:
                continue
            R_lo = proj_map_s0.get(lo_k)
            if R_lo is None:
                continue
            ds_raw = float(sv._stokes_dist_itd(R_lo[0], R_lo[1], R_lo[2], R_k[0], R_k[1], R_k[2], h_0))
            d_ild_raw = 0.5 * abs((float(R_lo[0]) - float(R_lo[1])) - (float(R_k[0]) - float(R_k[1])))
            if (d_ild_raw < 0.14) or (ds_raw < 0.22):
                qual_funds.append((int(lo_k), int(h_0)))

        g3_veto = False
        r_multi_val: Optional[float] = None
        if len(qual_funds) >= 2:
            f0_k = float(f0_97[ki])
            k_odd_freqs = [float(hm) * f0_k for hm in (1, 3, 5)]
            u_by_lo: Dict[int, List[int]] = {}
            for lo_k, _ in qual_funds:
                lo_ki = lo_k - MIDI_LO_97
                f0_lo = float(f0_97[lo_ki])
                other_freqs = [
                    float(hp) * float(f0_97[ok - MIDI_LO_97])
                    for ok in sel_s0 if ok != lo_k
                    for hp in range(1, 7)
                ]
                u_hs: List[int] = []
                for hu in range(1, n_harm_max + 1):
                    if not bool(valid[lo_ki, hu - 1]):
                        continue
                    f_hu = float(hu) * f0_lo
                    if f_hu <= 0.0:
                        continue
                    if any(abs(12.0 * math.log2(f_hu / fk_m)) <= 0.50 for fk_m in k_odd_freqs if fk_m > 0.0):
                        continue
                    if any(abs(12.0 * math.log2(f_hu / fo_m)) <= 0.50 for fo_m in other_freqs if fo_m > 0.0):
                        continue
                    u_hs.append(hu)
                u_by_lo[lo_k] = u_hs

            ratios_hm: List[float] = []
            for hm in (1, 3, 5):
                if hm > n_harm_max or not bool(valid[ki, hm - 1]):
                    continue
                pred_sum = 0.0
                n_contrib = 0
                for lo_k, h_0 in qual_funds:
                    p_hat = _g3_predict_harmonic_power(lo_k - MIDI_LO_97, h_0 * hm, u_by_lo[lo_k], P_tot, eps_p)
                    if p_hat is not None:
                        pred_sum += p_hat
                        n_contrib += 1
                if n_contrib >= 2:
                    p_obs = max(float(P_tot[ki, hm - 1]), 0.0) + eps_p
                    ratios_hm.append(math.log(p_obs / (pred_sum + eps_p)))
            if ratios_hm:
                r_multi_val = float(np.mean(ratios_hm))
                if r_multi_val <= 0.65:
                    g3_veto = True
        if g3_veto:
            v_g3[ci_c] = True
            out_scores["S3-G3"][ki] = -1.0

        if record_trace:
            trace_rows.append({
                "k": int(k),
                "s3_g1_veto": bool(v_g1[ci_c]),
                "s3_g1_offs": list(g1_veto_offsets_by_cand[ci_c]),
                "s3_g2_veto": bool(v_g2[ci_c]),
                "s3_g2_info": g2_diag_info,
                "s3_g3_veto": bool(v_g3[ci_c]),
                "s3_g3_n_qual": len(qual_funds),
                "s3_g3_r_multi": round(r_multi_val, 6) if r_multi_val is not None else None,
            })

    return {
        "scores": out_scores,
        "rc_cands": rc_cands,
        "veto_masks": {"rc2": v_rc2, "rc3": v_rc3, "g1": v_g1, "g2": v_g2, "g3": v_g3},
        "g1_veto_offsets_by_cand": g1_veto_offsets_by_cand,
        "sub_a0_bypass_off_kept": list(rc_pack["sub_a0_bypass_off_kept"]),
        "trace": trace_rows,
    }
