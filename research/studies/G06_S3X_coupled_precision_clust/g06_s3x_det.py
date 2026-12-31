#!/usr/bin/env python3
"""`G06-S3X` Track `S3X-Det` Causal Precision-Gated `Delta_+ C` Arms (`R71-Branch-G`, CPU-Only).

Implements ratified byte-frozen `G06_S3X_PROTOCOL.md v1.1` (SHA-256 `6d529a8e...`, §2)
and Director Entry 102 binding amendments (`E102-A1`, `E102-A2`, `E102-A4`, `E102-A6`):
- Zero edits to any frozen module (`B1..G06_S3`) or `G06_S3X_PROTOCOL.md v1.1`.
- `S3X-0`: dispatches verbatim to frozen `g04_s3.run_g04s3_track` (sole official champion `B3`).
- `S3X-D1`: pre-admission full-spectrum `h = 2..16` causal overtone veto (`E101-G1`, retiring
  `S3-G3`) against full co-active pool `S_base U active_keys U r2_acc` in ascending pitch order,
  uncollided `rho_jump(lo_k, k)`, spatial-unmixing-preserving `d_ild_sep = max(d_ild_innov,
  d_ild_uncoll)`, Nyquist-guarded odd-interpolated `r_oe` with strict `None` abstention and
  `S3-G2` `<= 0.0` threshold, stereo-gated `h = 3..6` (`{19, 24, 28, 31}`), unconditional
  `h = 7..16` (`off >= 34`) faint-overtone veto, and `< 0.040 s` `_close_note` stub guard.
- `S3X-D2`: `S3X-D1` + causal masker-skirt-safe tonal-peak clack guard, causal `[t-10..t-4]`
  AM-tremolo guard with `d_ild_am >= 0.14` / staccato-trough `< 0.15 * pre_am_max` / collided-band
  escapes, true causal `fe["P_fast"]` (`46 ms`) local emergence gate (`>= 3.0 dB`, crisp fast
  path `>= 6.0 dB`), self-contained causal `t - 1` `2`-hop witness (`2.0 * P_bg[t - 1]`), and
  `120 ms` same-pitch refractory cooldown (`E101-G2`).
- `S3X-D3`: `S3X-D2` + conservative high-register precision guard (`k >= 84` only; zero hard
  register ban and zero unconditional veto on distinct-pan `h = 3..6` treble chords).
- Strictly causal `0 ms` lookahead (`E94-G3` programmatic crosscheck), exact `c^0` scale and
  `L <-> R` swap invariance, pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF,
  `0` literal at-signs, `proxy_cache = None` default, fresh `s3a_cache = {}` per `(item, arm)`.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO = 21
MIDI_HI = 108
N_KEYS = 88

PROTOCOL_V11_REL = "studies/G06_S3X_coupled_precision_clust/G06_S3X_PROTOCOL.md"
PROTOCOL_V11_SHA = "6d529a8e0a4dcd4f0c0f63ed1a1227b4ad384a2b7ca05e310ad80e43cd2ed9b6"

ALL_DET_ARMS: Tuple[str, ...] = (
    "S3X-0",
    "S3X-D1",
    "S3X-D2",
    "S3X-D3",
)
CAND_DET_ARMS: Tuple[str, ...] = (
    "S3X-D1",
    "S3X-D2",
    "S3X-D3",
)
TRACK_DET_CAUSALITY_BY_ARM: Dict[str, str] = {
    "S3X-0": "causal-tracker-d15",
    "S3X-D1": "causal-tracker-d15",
    "S3X-D2": "causal-tracker-d15",
    "S3X-D3": "causal-tracker-d15",
}

HARM_OFFS_2_16: Tuple[int, ...] = (
    12, 19, 24, 28, 31, 34, 36, 38, 40, 42, 43, 44, 45, 46, 47, 48,
)
HARM_OFFS_2_16_SET: Set[int] = set(HARM_OFFS_2_16)
HARM_H3_H6_SET: Set[int] = {19, 24, 28, 31}

GATE_REJECT_NAMES: Tuple[str, ...] = (
    "overtone_case_A",
    "case_B",
    "am",
    "tonal_peak",
    "emergence",
    "two_hop",
    "refractory",
    "treble",
)

_COMPILED_TRACK_S3X: Optional[Any] = None
_COMPILED_TRACK_S3X_SRC: str = ""


class S3xDetConfig:
    """Frozen `G06-S3X` Track `S3X-Det` arm configuration."""

    arm: str = "S3X-0"

    def __post_init__(self) -> None:
        if type(self.arm) is not str or self.arm not in ALL_DET_ARMS:
            raise ValueError(f"S3xDetConfig.arm must be in {ALL_DET_ARMS}, got {self.arm!r}")

    def is_default_b3(self) -> bool:
        return self.arm == "S3X-0"

    def causality_tag(self) -> str:
        return "causal-tracker-d15"


S3xDetConfig = dataclasses.dataclass(frozen=True)(S3xDetConfig)

DET_CFG_BY_ARM: Dict[str, S3xDetConfig] = {a: S3xDetConfig(arm=a) for a in ALL_DET_ARMS}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"G06-S3X patch {label!r}: expected exactly 1 match, found {cnt}.")
    return src.replace(old, new, 1)


def _compute_key_roe_pair(
    key_h_band: np.ndarray,
    lo_k: int,
    p_tot: np.ndarray,
    dp_p: np.ndarray,
    eps: float,
    f_nyq: float,
    pool_all: Set[int],
) -> Tuple[Optional[float], Optional[float]]:
    """Nyquist-guarded odd-interpolated `r_oe` on `(p_tot, dp_p)` with strict `None` abstention.

    Mirrors frozen `g06_s1_frontend.compute_r_oe_from_powers` (`G06_CONTRACT.md:L129`) and
    `g06_s3a_clust_sc._get_roe_valid` (`L1643`): abstains (`(None, None)`) whenever
    `(lo_k - 12)` or `(lo_k - 24)` is in `pool_all`, or when `0` valid `m in {1..4}` remain.
    """
    if ((lo_k - 12) in pool_all) or ((lo_k - 24) in pool_all):
        return None, None
    lki = lo_k - MIDI_LO
    if lki < 0 or lki >= N_KEYS:
        return None, None
    n_cols = int(key_h_band.shape[1])
    f_lo = 440.0 * (2.0 ** ((float(lo_k) - 69.0) / 12.0))
    vals_tot: List[float] = []
    vals_inn: List[float] = []
    for m in (1, 2, 3, 4):
        if float(2 * m + 1) * f_lo >= f_nyq - 1.0:
            continue
        i_lo = 2 * m - 2
        i_e = 2 * m - 1
        i_hi = 2 * m
        if i_hi >= n_cols:
            continue
        b_lo = int(key_h_band[lki, i_lo])
        b_e = int(key_h_band[lki, i_e])
        b_hi = int(key_h_band[lki, i_hi])
        if b_lo < 0 or b_e < 0 or b_hi < 0:
            continue
        pe_t = max(float(p_tot[b_e]), 0.0)
        po_t = math.sqrt(max(float(p_tot[b_lo]), 0.0) * max(float(p_tot[b_hi]), 0.0))
        vals_tot.append(math.log((pe_t + eps) / (po_t + eps)))
        pe_i = max(float(dp_p[b_e]), 0.0)
        po_i = math.sqrt(max(float(dp_p[b_lo]), 0.0) * max(float(dp_p[b_hi]), 0.0))
        vals_inn.append(math.log((pe_i + eps) / (po_i + eps)))
    if not vals_tot:
        return None, None
    inv_m = 1.0 / float(len(vals_tot))
    return float(sum(vals_tot) * inv_m), float(sum(vals_inn) * inv_m)


def _compute_prev_hop_innov_metrics(
    frame_idx: int,
    V6_tot_ref: Optional[np.ndarray],
    P_bg_ref: Optional[np.ndarray],
    N_B: int,
    s3a_det_mod: Any,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Self-contained causal `t - 1` `Delta_+ C` witness (`§2.3.4`, `0` hidden state, `0 ms` lookahead).

    Uses exact background power `B_innov_prev = max(max(2.0 * P_bg[t - 1], 0.10 * P_pre_prev), eps_prev)`,
    since `g02_s1_observer.py:L198` defines `P_bg = 0.5 * (V6_bg[:, 0] + V6_bg[:, 1])`.
    """
    t_prev = frame_idx - 1
    if t_prev < 2 or V6_tot_ref is None or P_bg_ref is None:
        return None
    T_tot = int(V6_tot_ref.shape[0])
    if t_prev >= T_tot or t_prev >= int(P_bg_ref.shape[0]):
        return None
    u0 = max(0, frame_idx - 5)
    u1 = min(max(1, frame_idx - 2), T_tot)
    if u1 <= u0:
        return None

    c_ll, c_rr, c_lr = s3a_det_mod.proj_psd_2x2(*s3a_det_mod.bloch6_to_cov(V6_tot_ref[t_prev, :, :N_B]))
    P_h_prev = c_ll + c_rr
    p_ref_prev = max(float(np.mean(P_h_prev)), 1e-30)
    eps_prev = 1e-12 * p_ref_prev

    pre_ll = np.zeros(N_B, dtype=np.float64)
    pre_rr = np.zeros(N_B, dtype=np.float64)
    pre_lr = np.zeros(N_B, dtype=np.complex128)
    n_pre = u1 - u0
    for u in range(u0, u1):
        u_ll, u_rr, u_lr = s3a_det_mod.proj_psd_2x2(*s3a_det_mod.bloch6_to_cov(V6_tot_ref[u, :, :N_B]))
        pre_ll += u_ll
        pre_rr += u_rr
        pre_lr += u_lr
    inv_n = 1.0 / float(n_pre)
    pre_ll *= inv_n
    pre_rr *= inv_n
    pre_lr *= inv_n

    dp_ll, dp_rr, _ = s3a_det_mod.pos_part_herm2x2_arrays(
        c_ll - 0.85 * pre_ll,
        c_rr - 0.85 * pre_rr,
        c_lr - 0.85 * pre_lr,
    )
    dp_P_prev = dp_ll + dp_rr
    P_pre_prev = pre_ll + pre_rr
    P_b_prev = 2.0 * np.maximum(np.asarray(P_bg_ref[t_prev, :N_B], dtype=np.float64), 0.0)
    B_innov_prev = np.maximum(np.maximum(P_b_prev, 0.10 * P_pre_prev), eps_prev)
    tbcr_prev = 10.0 * np.log10((dp_P_prev + eps_prev) / (B_innov_prev + eps_prev))
    g_prev = dp_P_prev / (P_pre_prev + eps_prev)
    return tbcr_prev, g_prev


def compute_s3x_det_view_and_cands(
    arm: str,
    v6_p: np.ndarray,
    frame_idx: int,
    t_s: float,
    V6_tot_ref: Optional[np.ndarray],
    P_tot_ref: Optional[np.ndarray],
    P_fast_ref: Optional[np.ndarray],
    P_bg_ref: Optional[np.ndarray],
    active_keys: Set[int],
    last_key_close_f: Mapping[int, int],
    first_act: int,
    S_base: Sequence[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    h1_is_peak: Optional[np.ndarray],
    cal: Mapping[str, Any],
    b1_mod: Any,
    g04_s3_mod: Any,
    s3a_det_mod: Any,
    diag_out: Optional[Dict[str, Any]] = None,
    f_nyq: float = 22050.0,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, float]]]:
    """Compute `Delta_+ C` view & precision-gated candidates for `S3X-D1`, `S3X-D2`, or `S3X-D3`.

    Strictly causal (`0 ms` lookahead), exact `c^0` scale and `L <-> R` swap invariant.
    Populates `E102-A1` (`case_b_veto_count`) and `E102-A4` (`gate_rejects`) on `diag_out`
    with zero effect on candidate admission decisions.
    """
    N_B = int(b1_mod.N_B)
    key_h_band = cal["key_h_band"]
    c_ll, c_rr, c_lr = s3a_det_mod.bloch6_to_cov(v6_p[:, :N_B])
    b_ll, b_rr, _ = s3a_det_mod.bloch6_to_cov(v6_p[:, N_B:])
    P_h = c_ll + c_rr
    P_b = b_ll + b_rr
    p_ref = max(float(np.mean(P_h)), 1e-30)
    eps = 1e-12 * p_ref
    p_h_max = max(float(np.max(P_h)), eps)

    if frame_idx < 2 or V6_tot_ref is None:
        v_bg = s3a_det_mod.cov_to_bloch6(
            0.5 * np.maximum(P_b, eps), 0.5 * np.maximum(P_b, eps), np.zeros(N_B, dtype=np.complex128),
        )
        return np.zeros((6, N_B), dtype=np.float64), v_bg, []

    T_tot = int(V6_tot_ref.shape[0])
    u0_pre = max(0, frame_idx - 4)
    u1_pre = min(max(1, frame_idx - 1), T_tot)
    if u1_pre <= u0_pre:
        v_bg = s3a_det_mod.cov_to_bloch6(
            0.5 * np.maximum(P_b, eps), 0.5 * np.maximum(P_b, eps), np.zeros(N_B, dtype=np.complex128),
        )
        return np.zeros((6, N_B), dtype=np.float64), v_bg, []

    # Step 1: Convex mean of PSD-projected `C_tot(u, b)` over `pre_slice = [t-4..t-2]`
    pre_ll = np.zeros(N_B, dtype=np.float64)
    pre_rr = np.zeros(N_B, dtype=np.float64)
    pre_lr = np.zeros(N_B, dtype=np.complex128)
    n_pre = u1_pre - u0_pre
    for u in range(u0_pre, u1_pre):
        u_ll, u_rr, u_lr = s3a_det_mod.proj_psd_2x2(*s3a_det_mod.bloch6_to_cov(V6_tot_ref[u, :, :N_B]))
        pre_ll += u_ll
        pre_rr += u_rr
        pre_lr += u_lr
    inv_n = 1.0 / float(n_pre)
    pre_ll *= inv_n
    pre_rr *= inv_n
    pre_lr *= inv_n

    # Step 2: Closed-form positive innovation `Delta_+ C = (C_post - 0.85 * C_pre)_+`
    dp_ll, dp_rr, dp_lr = s3a_det_mod.pos_part_herm2x2_arrays(
        c_ll - 0.85 * pre_ll,
        c_rr - 0.85 * pre_rr,
        c_lr - 0.85 * pre_lr,
    )
    dp_P = dp_ll + dp_rr
    V_view = s3a_det_mod.cov_to_bloch6(dp_ll, dp_rr, dp_lr)

    P_pre = pre_ll + pre_rr
    B_innov = np.maximum(np.maximum(P_b, 0.10 * P_pre), eps)
    V_bg_view = s3a_det_mod.cov_to_bloch6(0.5 * B_innov, 0.5 * B_innov, np.zeros(N_B, dtype=np.complex128))
    tbcr_innov_db = 10.0 * np.log10((dp_P + eps) / (B_innov + eps))
    g_innov = dp_P / (P_pre + eps)

    s_sorted = sorted({int(k) for k in S_base if MIDI_LO <= int(k) <= MIDI_HI})
    s_set = set(s_sorted)
    act_set = {int(k) for k in active_keys if MIDI_LO <= int(k) <= MIDI_HI}
    h1_pass, ct_err, p_frame_max, ct_ref = s3a_det_mod._suboct_ctx(
        s_sorted, p_raw_db, tbcr_db, f_peak_h1, cal, b1_mod,
    )

    def _log_reject(gate: str, k_r: int, em_tot: Optional[float] = None, em_unc: Optional[float] = None) -> None:
        if diag_out is None:
            return
        by_g = diag_out.get("reject_by_gate")
        if by_g is not None and gate in by_g:
            by_g[gate] += 1
        rej_list = diag_out.get("gate_rejects")
        if rej_list is not None:
            rej_list.append((round(float(t_s), 4), int(k_r), gate, em_tot, em_unc))

    # Step 3: Build raw `Delta_+ C` candidate pool `R_raw(t)` (`§2.1.2` + `§2.4` treble tightening)
    r_raw_items: List[Tuple[int, int, List[int], float]] = []
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in s_set:
            continue
        b1 = int(key_h_band[ki, 0])
        if b1 < 0:
            continue
        if float(tbcr_innov_db[b1]) < 6.0 or float(g_innov[b1]) < 0.35:
            continue
        if 10.0 * math.log10((float(dp_P[b1]) + eps) / p_h_max) < -34.0:
            continue
        h_bands = s3a_det_mod._valid_h_bands(key_h_band, ki, 6)
        hit_std: List[int] = []
        tb_std = 0.0
        for _, b in h_bands:
            if float(tbcr_innov_db[b]) >= 6.0 and float(g_innov[b]) >= 0.35:
                hit_std.append(b)
                tb_std += float(tbcr_innov_db[b])
        if len(hit_std) < 2:
            continue
        if s3a_det_mod._is_fifth_imd_ghost_frame(k, s_sorted, p_raw_db, tbcr_db, f_peak_h1):
            continue
        if not g04_s3_mod.c5_suboct_allows(
            k, s_sorted, bool(h1_pass[ki]), float(tbcr_db[ki, 0]),
            float(p_raw_db[ki, 0]), p_frame_max, float(ct_err[ki]), ct_ref,
        ):
            continue

        if arm == "S3X-D3" and k >= 84:
            hit_hi: List[int] = []
            tb_hi = 0.0
            for _, b in h_bands:
                if float(tbcr_innov_db[b]) >= 10.0 and float(g_innov[b]) >= 0.60:
                    hit_hi.append(b)
                    tb_hi += float(tbcr_innov_db[b])
            min_hits_hi = min(3, len(h_bands))
            if float(tbcr_innov_db[b1]) < 10.0 or float(g_innov[b1]) < 0.60 or len(hit_hi) < min_hits_hi:
                _log_reject("treble", k)
                continue
            r_raw_items.append((k, b1, hit_hi, tb_hi))
        else:
            r_raw_items.append((k, b1, hit_std, tb_std))

    if not r_raw_items:
        return V_view, V_bg_view, []

    # Cache per-key band helpers across ascending loop
    b4_cache: Dict[int, List[int]] = {}
    h6_cache: Dict[int, List[int]] = {}
    h6_set_cache: Dict[int, Set[int]] = {}
    lo_env_cache: Dict[int, Tuple[float, float, float, int, Optional[float]]] = {}

    def _get_b4(kk: int) -> List[int]:
        res = b4_cache.get(kk)
        if res is None:
            res = [b for _, b in s3a_det_mod._valid_h_bands(key_h_band, kk - MIDI_LO, 4)]
            b4_cache[kk] = res
        return res

    def _get_h6(kk: int) -> List[int]:
        res = h6_cache.get(kk)
        if res is None:
            res = [b for _, b in s3a_det_mod._valid_h_bands(key_h_band, kk - MIDI_LO, 6)]
            h6_cache[kk] = res
            h6_set_cache[kk] = set(res)
        return res

    def _get_h6_set(kk: int) -> Set[int]:
        if kk not in h6_set_cache:
            _get_h6(kk)
        return h6_set_cache[kk]

    def _get_lo_env(lo_k: int) -> Optional[Tuple[float, float, float, int, Optional[float]]]:
        if lo_k in lo_env_cache:
            return lo_env_cache[lo_k]
        b4_lo = _get_b4(lo_k)
        if not b4_lo:
            return None
        e4_tot = float(np.mean(P_h[b4_lo]))
        e4_inn = float(np.mean(dp_P[b4_lo]))
        ild_lo = s3a_det_mod.ild_from_cov_scalar(
            float(np.sum(c_ll[b4_lo])), float(np.sum(c_rr[b4_lo])), eps,
        )
        lki = lo_k - MIDI_LO
        b1_lo = int(key_h_band[lki, 0])
        b_h3 = int(key_h_band[lki, 2])
        b_h5 = int(key_h_band[lki, 4])
        if b1_lo >= 0 and b_h3 >= 0 and b_h5 >= 0:
            r19: Optional[float] = math.log(
                (float(dp_P[b_h3]) + eps) / (math.sqrt(max(float(dp_P[b1_lo]), 0.0) * max(float(dp_P[b_h5]), 0.0)) + eps)
            )
        else:
            r19 = None
        pack = (e4_tot, e4_inn, ild_lo, b1_lo, r19)
        lo_env_cache[lo_k] = pack
        return pack

    # Precompute `S3X-D2/D3` per-frame AM & `P_fast` slices lazily
    is_d23 = arm in ("S3X-D2", "S3X-D3")
    am_active = bool(is_d23 and frame_idx >= 6 and P_tot_ref is not None and frame_idx < int(P_tot_ref.shape[0]))
    if am_active:
        u_am_lo = max(0, frame_idx - 10)
        u_am_hi = frame_idx - 3
        if u_am_hi <= u_am_lo:
            am_active = False
        else:
            assert P_tot_ref is not None
            pre_am_max = np.max(P_tot_ref[u_am_lo:u_am_hi, :N_B], axis=0)
            trough_min = np.min(P_tot_ref[max(0, frame_idx - 4):frame_idx, :N_B], axis=0)
            pt_now = P_tot_ref[frame_idx, :N_B]
            if V6_tot_ref is not None:
                v6_am_ll_mean = np.mean(V6_tot_ref[u_am_lo:u_am_hi, 0, :N_B], axis=0)
                v6_am_rr_mean = np.mean(V6_tot_ref[u_am_lo:u_am_hi, 1, :N_B], axis=0)
            else:
                v6_am_ll_mean = None
                v6_am_rr_mean = None
    else:
        pre_am_max = None
        trough_min = None
        pt_now = None
        v6_am_ll_mean = None
        v6_am_rr_mean = None

    has_pfast = bool(
        is_d23 and P_fast_ref is not None and frame_idx < int(P_fast_ref.shape[0]) and u1_pre <= int(P_fast_ref.shape[0])
    )
    if has_pfast:
        assert P_fast_ref is not None
        pf_t = np.asarray(P_fast_ref[frame_idx, :N_B], dtype=np.float64)
        pf_pre_mean = np.mean(np.asarray(P_fast_ref[u0_pre:u1_pre, :N_B], dtype=np.float64), axis=0)
        eps_pf = 1e-12 * max(float(np.mean(pf_t)), 1e-30)
    else:
        pf_t = None
        pf_pre_mean = None
        eps_pf = 1e-30

    prev_hop_cache: Optional[Tuple[bool, Optional[Tuple[np.ndarray, np.ndarray]]]] = None
    r2_acc_set: Set[int] = set()
    cands: List[Tuple[float, int, np.ndarray]] = []
    s_new_base = s_set - act_set

    # Step 4: Ascending-pitch deterministic screening (`§2.2` + `§2.3`)
    for k, b1, hit_bands, tb_sum in r_raw_items:
        ki = k - MIDI_LO
        h6_k = _get_h6(k)
        h6_k_set = _get_h6_set(k)
        b4_k = _get_b4(k)
        ild_k_innov = (
            s3a_det_mod.ild_from_cov_scalar(float(np.sum(dp_ll[b4_k])), float(np.sum(dp_rr[b4_k])), eps)
            if b4_k else 0.0
        )

        pool_all = s_set | act_set | r2_acc_set
        p_lo_list = sorted(lo_k for lo_k in pool_all if MIDI_LO <= lo_k < k and (k - lo_k) in HARM_OFFS_2_16_SET)

        p_h1_tot = float(P_h[b1])
        p_h1_inn = float(dp_P[b1])
        faint_thr = 0.20 if (arm == "S3X-D3" and k >= 84) else 0.10

        veto_gate: Optional[str] = None
        for lo_k in p_lo_list:
            env_pack = _get_lo_env(lo_k)
            if env_pack is None:
                continue
            e4_tot, e4_inn, ild_lo, b1_lo, lo_r19_inn = env_pack
            b4_lo = _get_b4(lo_k)
            h6_lo_set = _get_h6_set(lo_k)

            # Uncollided jump ratio (`§2.2` prevents async octave self-contamination)
            b_lo_uncoll = [b for b in b4_lo if b not in h6_k_set]
            if not b_lo_uncoll:
                b_lo_uncoll = b4_lo
            rho_jump = float(np.sum(dp_P[b_lo_uncoll])) / max(float(np.sum(P_pre[b_lo_uncoll])), eps)

            # Spatial-unmixing-preserving amplitude-only ILD separation (`d_ild_sep`)
            d_ild_innov = 0.5 * abs(ild_lo - ild_k_innov)
            b4_k_uncoll = [b for b in b4_k if b not in h6_lo_set]
            if b4_k_uncoll:
                ild_k_uncoll = s3a_det_mod.ild_from_cov_scalar(
                    float(np.sum(c_ll[b4_k_uncoll])), float(np.sum(c_rr[b4_k_uncoll])), eps,
                )
                d_ild_uncoll = 0.5 * abs(ild_lo - ild_k_uncoll)
            else:
                d_ild_uncoll = 0.0
            d_ild_sep = max(d_ild_innov, d_ild_uncoll)

            is_co_onset = (lo_k in s_new_base) or (lo_k in r2_acc_set) or (rho_jump >= 0.35)
            off = k - lo_k

            if is_co_onset:
                # Case A.1: Unconditional `S2-RC2 | S3-G1` faint-overtone veto (`off >= 34` ONLY)
                if off >= 34 and ((p_h1_tot < faint_thr * e4_tot) or (p_h1_inn < faint_thr * e4_inn)):
                    veto_gate = "overtone_case_A"
                    break
                # Case A.2: `S3-G2` phase-decorrelation-invariant octave veto (`off == 12`)
                if off == 12:
                    if d_ild_sep < 0.14:
                        roe_tot, roe_inn = _compute_key_roe_pair(
                            key_h_band, lo_k, P_h, dp_P, eps, f_nyq, pool_all,
                        )
                        if (roe_tot is not None) and (roe_inn is not None) and (roe_tot <= 0.0) and (roe_inn <= 0.0):
                            veto_gate = "overtone_case_A"
                            break
                # Case A.3: Stereo-aligned bright-attack `h = 3..6` veto (`off in {19, 24, 28, 31}`)
                elif off in HARM_H3_H6_SET:
                    if d_ild_sep < 0.14:
                        if off == 19:
                            if (
                                (p_h1_tot < faint_thr * e4_tot)
                                or (p_h1_inn < faint_thr * e4_inn)
                                or ((lo_r19_inn is not None) and (lo_r19_inn <= 0.65))
                            ):
                                veto_gate = "overtone_case_A"
                                break
                        elif off == 24:
                            _, roe_inn = _compute_key_roe_pair(
                                key_h_band, lo_k, P_h, dp_P, eps, f_nyq, pool_all,
                            )
                            escaped_24 = (
                                (b1_lo >= 0)
                                and (p_h1_inn >= 0.25 * float(dp_P[b1_lo]))
                                and (roe_inn is not None)
                                and (roe_inn > 0.0)
                            )
                            if (
                                (p_h1_tot < faint_thr * e4_tot)
                                or (p_h1_inn < faint_thr * e4_inn)
                                or (not escaped_24)
                            ):
                                veto_gate = "overtone_case_A"
                                break
                        else:  # off in (28, 31)
                            if (p_h1_tot < faint_thr * e4_tot) or (p_h1_inn < 0.35 * e4_inn):
                                veto_gate = "overtone_case_A"
                                break
                # Case A.4: Ultra-high overtone `h = 7..16` stereo-aligned veto (`off >= 34`)
                elif off >= 34:
                    if (d_ild_sep < 0.14) and (p_h1_tot < 0.25 * e4_tot):
                        veto_gate = "overtone_case_A"
                        break
            else:
                # Case B: Asynchronous upper entry sustaining-tail leakage guard (`E102-A1` tracked)
                if (p_h1_tot < 0.05 * e4_tot) and (d_ild_sep < 0.14) and (p_h1_inn < 0.15 * p_h1_tot):
                    if diag_out is not None:
                        diag_out["case_b_veto_count"] = int(diag_out.get("case_b_veto_count", 0)) + 1
                    veto_gate = "case_B"
                    break

        if veto_gate is not None:
            _log_reject(veto_gate, k)
            continue

        # Step 5: `S3X-D2` & `S3X-D3` causal temporal / clack guards (`§2.3`, `E101-G2`)
        if is_d23:
            # 5.1 Broadband damper-clack tonal-peak guard (masker-skirt safe)
            adj = [b for b in (b1 - 1, b1 + 1) if 0 <= b < N_B]
            dp_is_peak = bool(adj) and (float(dp_P[b1]) > max(float(dp_P[b]) for b in adj))
            tonal_peak_ok = (h1_is_peak is None) or bool(h1_is_peak[ki]) or dp_is_peak
            if not tonal_peak_ok:
                _log_reject("tonal_peak", k)
                continue

            # 5.2 Causal `[t-10..t-4]` AM-tremolo guard with spatial/staccato/collided escapes (`E102-A6`)
            if am_active:
                assert pre_am_max is not None and trough_min is not None and pt_now is not None
                if b4_k and (v6_am_ll_mean is not None) and (v6_am_rr_mean is not None):
                    ild_pre_am = s3a_det_mod.ild_from_cov_scalar(
                        float(np.sum(v6_am_ll_mean[b4_k])), float(np.sum(v6_am_rr_mean[b4_k])), eps,
                    )
                    d_ild_am = 0.5 * abs(ild_k_innov - ild_pre_am)
                else:
                    d_ild_am = 0.0  # `E102-A6` empty-`b4_k` edge guard
                if d_ild_am < 0.14:
                    n_am_ok = 0
                    for b in h6_k:
                        if (float(pt_now[b]) > 1.15 * float(pre_am_max[b])) or (
                            float(trough_min[b]) < 0.15 * float(pre_am_max[b])
                        ):
                            n_am_ok += 1
                    b1_am_ok = (float(pt_now[b1]) > 1.15 * float(pre_am_max[b1])) or (
                        float(trough_min[b1]) < 0.15 * float(pre_am_max[b1])
                    )
                    if k >= 60 and (not b1_am_ok):
                        b1_coll_lo = any(
                            b1 in _get_h6_set(lo_a) for lo_a in act_set if MIDI_LO <= lo_a < k
                        )
                    else:
                        b1_coll_lo = True
                    if not (n_am_ok >= 2 and b1_coll_lo):
                        _log_reject("am", k)
                        continue

            # 5.3 Causal `fe["P_fast"]` (`46 ms`) local emergence gate (`>= 3.0 dB` for `t > first_act`)
            if has_pfast and h6_k:
                assert pf_t is not None and pf_pre_mean is not None
                pf_now_k = float(np.sum(pf_t[h6_k]))
                pf_pre_k = float(np.sum(pf_pre_mean[h6_k]))
                emerge_db = 10.0 * math.log10((pf_now_k + eps_pf) / (pf_pre_k + eps_pf))
            else:
                emerge_db = 99.0

            if frame_idx > first_act and emerge_db < 3.0:
                # `E102-A4` diagnostic: uncollided-band `P_fast` emergence (evaluator-only)
                em_uncoll: Optional[float] = None
                if has_pfast and pf_t is not None and pf_pre_mean is not None:
                    co_other: Set[int] = set()
                    for ko in (s_set | act_set):
                        if ko != k:
                            co_other |= _get_h6_set(ko)
                    h6_u = [b for b in h6_k if b not in co_other]
                    if h6_u:
                        em_uncoll = round(
                            10.0 * math.log10(
                                (float(np.sum(pf_t[h6_u])) + eps_pf) / (float(np.sum(pf_pre_mean[h6_u])) + eps_pf)
                            ),
                            4,
                        )
                _log_reject("emergence", k, round(emerge_db, 4), em_uncoll)
                continue

            # 5.4 Causal `>= 2`-hop confirmation & `120 ms` per-pitch refractory cooldown
            crisp_attack = (emerge_db >= 6.0) and tonal_peak_ok
            if (frame_idx - int(last_key_close_f.get(k, -999))) < 6:
                if not crisp_attack:
                    _log_reject("refractory", k)
                    continue

            if not crisp_attack:
                if frame_idx < 3:
                    prev_hop_ok = True
                else:
                    if prev_hop_cache is None:
                        prev_hop_cache = (
                            True,
                            _compute_prev_hop_innov_metrics(frame_idx, V6_tot_ref, P_bg_ref, N_B, s3a_det_mod),
                        )
                    pm = prev_hop_cache[1]
                    if pm is None:
                        prev_hop_ok = True
                    else:
                        tb_p, g_p = pm
                        prev_hop_ok = (
                            float(tb_p[b1]) >= 6.0
                            and float(g_p[b1]) >= 0.35
                            and sum(1 for b in h6_k if float(tb_p[b]) >= 6.0 and float(g_p[b]) >= 0.35) >= 2
                        )
                if not prev_hop_ok:
                    _log_reject("two_hop", k)
                    continue

        # Candidate survives all pre-admission gates!
        pol_k = s3a_det_mod.norm_pol6_checked(np.sum(V_view[:, hit_bands], axis=1), eps)
        if pol_k is None:
            continue
        r2_acc_set.add(k)
        cands.append((-tb_sum, k, pol_k))

    cands.sort(key=lambda x: (x[0], x[1]))
    ranked = [(k, pol_k, -neg_sc) for neg_sc, k, pol_k in cands[:3]]
    return V_view, V_bg_view, ranked


class S3aProxyG06S3X:
    """Wraps frozen `g04_s3.S3aProxyG04S3` with precision-gated `S3X-D1..D3` + guarded KL-MM."""

    def __init__(
        self,
        base_proxy: Any,
        arm: str,
        s3_par: Dict[str, Any],
        g04_s3_mod: Any,
        s3a_det_mod: Any,
        proxy_cache: Optional[Dict[bytes, Any]] = None,
        f_nyq: float = 22050.0,
    ) -> None:
        if arm not in ALL_DET_ARMS:
            raise ValueError(f"Unknown S3aProxyG06S3X arm: {arm!r}")
        self._base = base_proxy
        self._arm = arm
        self._b1 = s3_par["b1"]
        self._g03_s2 = s3_par["g03_s2"]
        self._g04_s2 = s3_par["g04_s2"]
        self._g04_s3 = g04_s3_mod
        self._s3a_det = s3a_det_mod
        self._N_B = int(self._b1.N_B)
        self._proxy_cache = proxy_cache
        self._f_nyq = float(f_nyq)
        self._frame_idx: int = -1
        self._t_s: float = 0.0
        self._V6_tot_ref: Optional[np.ndarray] = None
        self._P_tot_ref: Optional[np.ndarray] = None
        self._P_fast_ref: Optional[np.ndarray] = None
        self._P_bg_ref: Optional[np.ndarray] = None
        self._active_keys: Set[int] = set()
        self._last_key_close_f: Dict[int, int] = {}
        self._first_act: int = 0
        self._dur_s: float = 0.0
        self.diag: Dict[str, Any] = {
            "arm": arm,
            "n_calls": 0,
            "n_scored_calls": 0,
            "n_rep_cands_proposed": 0,
            "n_rep_admitted_calls": 0,
            "n_rep_admitted_keys": 0,
            "n_proxy_cache_hits": 0,
            "n_proxy_cache_misses": 0,
            "case_b_veto_count": 0,
            "h1_is_peak_none_frames": 0,
            "reject_by_gate": {g: 0 for g in GATE_REJECT_NAMES},
            "gate_rejects": [],
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _get_nmf_model_hash(self) -> bytes:
        return getattr(self._base, "nmf_model_hash", b"")

    nmf_model_hash = property(_get_nmf_model_hash)

    def set_frame_context(
        self,
        frame_idx: int,
        V6_tot: Optional[np.ndarray],
        P_tot: Optional[np.ndarray],
        P_fast: Optional[np.ndarray],
        P_bg: Optional[np.ndarray],
        active_keys: Sequence[int],
        last_key_close_f: Mapping[int, int],
        first_act: int,
        dur_s: float,
        t_s: Optional[float] = None,
    ) -> None:
        self._frame_idx = int(frame_idx)
        self._t_s = float(t_s) if t_s is not None else float(frame_idx) * 0.020
        self._V6_tot_ref = V6_tot
        self._P_tot_ref = P_tot
        self._P_fast_ref = P_fast
        self._P_bg_ref = P_bg
        self._active_keys = {int(k) for k in active_keys}
        self._last_key_close_f = {int(k): int(v) for k, v in last_key_close_f.items() if (int(frame_idx) - int(v)) < 6}
        self._first_act = int(first_act)
        self._dur_s = float(dur_s)

    def get_cache_context_bytes(
        self,
        swell_only: bool = False,
        is_checkpoint: bool = False,
    ) -> bytes:
        """Exact context bytes hashed into both tracker `s3a_cache` and `proxy_cache` (`§2.1.5`)."""
        hh = hashlib.blake2b(digest_size=24)
        hh.update(self._arm.encode("ascii"))
        hh.update(b"1" if swell_only else b"0")
        hh.update(b"1" if is_checkpoint else b"0")
        t = self._frame_idx
        hh.update(struct.pack("<q?d", t, bool(t == self._first_act), round(self._dur_s, 6)))
        hh.update(repr(sorted(self._active_keys)).encode("ascii"))
        hh.update(repr(sorted((k, v) for k, v in self._last_key_close_f.items() if t - v < 6)).encode("ascii"))
        if self._arm != "S3X-0":
            if self._V6_tot_ref is not None and t > 0:
                v_sl = np.ascontiguousarray(self._V6_tot_ref[max(0, t - 5) : t, :, :self._N_B], dtype=np.float64)
                hh.update(b"V")
                hh.update(v_sl.tobytes())
            if self._P_tot_ref is not None and t >= 0:
                pt_sl = np.ascontiguousarray(
                    self._P_tot_ref[max(0, t - 10) : min(int(self._P_tot_ref.shape[0]), t + 1), :self._N_B],
                    dtype=np.float64,
                )
                hh.update(b"T")
                hh.update(pt_sl.tobytes())
            if self._P_fast_ref is not None and t >= 0:
                pf_sl = np.ascontiguousarray(
                    self._P_fast_ref[max(0, t - 4) : min(int(self._P_fast_ref.shape[0]), t + 1), :self._N_B],
                    dtype=np.float64,
                )
                hh.update(b"F")
                hh.update(pf_sl.tobytes())
            if self._P_bg_ref is not None and t >= 1 and (t - 1) < int(self._P_bg_ref.shape[0]):
                pb_sl = np.ascontiguousarray(self._P_bg_ref[max(0, t - 1), :self._N_B], dtype=np.float64)
                hh.update(b"B")
                hh.update(pb_sl.tobytes())
        return hh.digest()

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
        swell_only: bool = False,
        is_step8: bool = False,
        is_checkpoint: bool = False,
    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
        self.diag["n_calls"] += 1
        S_base, sc_base, fit_base = self._base.infer_frame_s3a(
            v6, p_raw_db, tbcr_db, f_peak_h1, cal,
            max_poly=max_poly, h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,
            async_novelty=async_novelty, async_sub_witness=async_sub_witness,
            cfg=cfg, n_frames=n_frames, t_span=t_span, step1_cache=step1_cache,
        )
        if self._arm == "S3X-0" or is_step8 or is_checkpoint:
            return S_base, sc_base, fit_base

        self.diag["n_scored_calls"] += 1
        if h1_is_peak is None:
            self.diag["h1_is_peak_none_frames"] += 1

        mp = max(1, int(max_poly) if max_poly is not None else int(self._base._s2_cfg.max_poly))
        if len(S_base) >= mp:
            return S_base, sc_base, fit_base

        v6_p, _ = self._g03_s2.project_v6_stokes_cone(v6)
        N_B = self._N_B
        p_ref = max(float(np.mean(v6_p[0, :N_B] + v6_p[1, :N_B])), 1e-30)
        eps = 1e-12 * p_ref

        ckey: Optional[bytes] = None
        if self._proxy_cache is not None and step1_cache is None:
            hh = hashlib.blake2b(digest_size=24)
            hh.update(b"S3X_DET_V1")
            hh.update(self.get_cache_context_bytes(swell_only, is_checkpoint))
            hh.update(struct.pack("<q?", mp, bool(is_step8)))
            hh.update(repr(tuple(sorted(S_base))).encode("ascii"))
            self._g04_s2._upd_hash_arr(hh, v6_p)
            self._g04_s2._upd_hash_arr(hh, p_raw_db)
            self._g04_s2._upd_hash_arr(hh, tbcr_db)
            self._g04_s2._upd_hash_arr(hh, f_peak_h1)
            self._g04_s2._upd_hash_arr(hh, h1_is_peak)
            self._g04_s2._upd_hash_arr(hh, mod_band_db)
            ckey = hh.digest()
            hit = self._proxy_cache.get(ckey)
            if hit is not None:
                self.diag["n_proxy_cache_hits"] += 1
                s_c, sc_c, fit_c, n_prop, n_adm = hit
                self.diag["n_rep_cands_proposed"] += int(n_prop)
                if n_adm > 0:
                    self.diag["n_rep_admitted_calls"] += 1
                    self.diag["n_rep_admitted_keys"] += int(n_adm)
                return list(s_c), sc_c.copy(), copy.deepcopy(fit_c)
            self.diag["n_proxy_cache_misses"] += 1

        V_view, V_bg_view, ranked = compute_s3x_det_view_and_cands(
            arm=self._arm,
            v6_p=v6_p,
            frame_idx=self._frame_idx,
            t_s=self._t_s,
            V6_tot_ref=self._V6_tot_ref,
            P_tot_ref=self._P_tot_ref,
            P_fast_ref=self._P_fast_ref,
            P_bg_ref=self._P_bg_ref,
            active_keys=self._active_keys,
            last_key_close_f=self._last_key_close_f,
            first_act=self._first_act,
            S_base=S_base,
            p_raw_db=p_raw_db,
            tbcr_db=tbcr_db,
            f_peak_h1=f_peak_h1,
            h1_is_peak=h1_is_peak,
            cal=cal,
            b1_mod=self._b1,
            g04_s3_mod=self._g04_s3,
            s3a_det_mod=self._s3a_det,
            diag_out=self.diag,
            f_nyq=self._f_nyq,
        )

        self.diag["n_rep_cands_proposed"] += len(ranked)
        # Reuses verbatim frozen `E98-G1` `12`-step `H_base_innov` KL-MM admission (`arm = "S3a-R2"`)
        S_out, sc_out, fit_out, rep_adm = self._s3a_det.guarded_residual_klmm_admit(
            "S3a-R2", V_view, V_bg_view, S_base, sc_base, fit_base,
            ranked, cal, N_B, mp, eps,
        )
        if rep_adm:
            self.diag["n_rep_admitted_calls"] += 1
            self.diag["n_rep_admitted_keys"] += len(rep_adm)
        if ckey is not None and self._proxy_cache is not None:
            self._proxy_cache[ckey] = (list(S_out), sc_out.copy(), copy.deepcopy(fit_out), len(ranked), len(rep_adm))
        return S_out, sc_out, fit_out


def get_track_notes_g06s3x(par: Dict[str, Any], s3a_det_mod: Any) -> Any:
    """Compile `track_notes_g06s3x` once on top of frozen `g04_s3._COMPILED_TRACK_SRC` (`0 ms` lookahead)."""
    global _COMPILED_TRACK_S3X, _COMPILED_TRACK_S3X_SRC
    if _COMPILED_TRACK_S3X is not None:
        return _COMPILED_TRACK_S3X
    g04_s1 = par["g04_s1"]
    g04_s3 = par["g04_s3"]
    g04_s3._get_track_notes_g04s3(g04_s1)
    src = str(g04_s3._COMPILED_TRACK_SRC)
    if not src:
        raise RuntimeError("Failed to read compiled g04_s3._COMPILED_TRACK_SRC.")

    # 1. Signature: add `s3x_det_cfg`
    src = _replace_once(
        src,
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n) -> Any:\n",
        "    g4_cfg: Optional[G04S1Config] = None,\n"
        "    s3_cfg: Optional[Any] = None,\n"
        "    s3x_det_cfg: Optional[Any] = None,\n) -> Any:\n",
        "s3x_sig",
    )

    # 2. Wrap `_build_note_template` via frozen `s3a_det._build_note_template_s3a`
    src = _replace_once(
        src,
        "    _build_note_template = s1b._build_note_template\n",
        "    _orig_build_note_template = s1b._build_note_template\n"
        "    def _build_note_template(k_t, fit_t, v6_t, cal_t, bnds_t):\n"
        "        return _build_note_template_s3a_fn(k_t, fit_t, v6_t, cal_t, bnds_t, _orig_build_note_template, _norm_pol6, N_B)\n",
        "s3x_bnt",
    )

    # 3. Local flags & diagnostics
    src = _replace_once(
        src,
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n",
        "    _s3_d2 = bool(getattr(s3_cfg, 'use_d2_s8_flank_rescue', False))\n"
        "    _s3x_arm = str(getattr(s3x_det_cfg, 'arm', 'S3X-0'))\n"
        "    diag['n_rep_admitted'] = 0\n"
        "    diag['n_eof_stubs_dropped'] = 0\n",
        "s3x_diag",
    )

    # 4. Mandatory `< 0.040 s` stub guard inside `_close_note` (`§2.1.4(b)`, non-baseline arms only)
    src = _replace_once(
        src,
        "        finished_events.append({\n"
        "            \"pitch_midi\": k,\n"
        "            \"onset_s\": t_on_s,\n"
        "            \"offset_s\": off_clamped,\n"
        "            \"_pol6\": st[\"pol6\"],\n"
        "            \"_aspec\": st[\"aspec\"],\n"
        "        })\n"
        "        return off_clamped\n",
        "        if (_s3x_arm != 'S3X-0') and ((off_clamped - t_on_s) < 0.040 - 1e-12):\n"
        "            diag['n_eof_stubs_dropped'] += 1\n"
        "            return off_clamped\n"
        "        finished_events.append({\n"
        "            \"pitch_midi\": k,\n"
        "            \"onset_s\": t_on_s,\n"
        "            \"offset_s\": off_clamped,\n"
        "            \"_pol6\": st[\"pol6\"],\n"
        "            \"_aspec\": st[\"aspec\"],\n"
        "        })\n"
        "        return off_clamped\n",
        "s3x_close_stub_guard",
    )

    # 5. Extend `_call_s3a` with `is_checkpoint` and full cache context bytes (`§2.1.5`)
    src = _replace_once(
        src,
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "        is_step8: bool = False,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n",
        "        async_sub_witness: Optional[Set[int]] = None,\n"
        "        is_step8: bool = False,\n"
        "        is_checkpoint: bool = False,\n"
        "    ) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:\n",
        "s3x_call_sig",
    )
    src = _replace_once(
        src,
        "            hh.update(b'8' if is_step8 else b'7')\n"
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "            hh.update(b'8' if is_step8 else b'7')\n"
        "            _ctx_fn = getattr(s3a, 'get_cache_context_bytes', None)\n"
        "            if _ctx_fn is not None:\n"
        "                hh.update(_ctx_fn(False, is_checkpoint))\n"
        "            hh.update(repr((s3a_cfg_key, mp, n_frames_ex, round(t_span_ex, 9))).encode(\"ascii\"))\n",
        "s3x_call_hash",
    )
    src = _replace_once(
        src,
        "        res = _infer_s3a_raw(\n"
        "            v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "            h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "            async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "            cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "        )\n",
        "        if _s3x_arm != 'S3X-0':\n"
        "            res = _infer_s3a_raw(\n"
        "                v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "                async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "                cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "                is_step8=is_step8, is_checkpoint=is_checkpoint,\n"
        "            )\n"
        "        else:\n"
        "            res = _infer_s3a_raw(\n"
        "                v6, p_raw, tb, f_pk, cal, max_poly=mp,\n"
        "                h1_is_peak=h1_is_peak, mod_band_db=mod_band_db,\n"
        "                async_novelty=async_novelty, async_sub_witness=async_sub_witness,\n"
        "                cfg=s3a_cfg, n_frames=n_frames_ex, t_span=t_span_ex,\n"
        "            )\n",
        "s3x_call_fwd",
    )

    # 6. Full frame-context plumbing at top of loop AND right before Step 7a `_call_s3a` (after Step 6 closures!)
    src = _replace_once(
        src,
        "        if _set_t_fn is not None:\n"
        "            _set_t_fn(t_s, t, s3a_cache)\n",
        "        if _set_t_fn is not None:\n"
        "            _set_t_fn(t_s, t, s3a_cache)\n"
        "        _set_ctx_fn = getattr(s3a, 'set_frame_context', None)\n"
        "        if _set_ctx_fn is not None:\n"
        "            _set_ctx_fn(t, V6_tot, P_tot, P_fast, P_bg, active.keys(), last_key_close_f, first_act, dur_s, t_s)\n",
        "s3x_frame_ctx_top",
    )
    src = _replace_once(
        src,
        "                S_solved, _, fit_loc = _call_s3a(\n"
        "                    v6_m, pr_m, tb_m, ex_l[\"f_peak_h1\"], max_poly,\n"
        "                    ex_l[\"h1_is_peak\"], ex_l[\"mod_band_db\"], nf_l, tsp_l,\n"
        "                    async_novelty=(async_nov_pre if (t > first_act) else None),\n"
        "                    async_sub_witness=(async_sub_pre if (t > first_act) else None),\n"
        "                )\n",
        "                if _set_ctx_fn is not None:\n"
        "                    _set_ctx_fn(t, V6_tot, P_tot, P_fast, P_bg, active.keys(), last_key_close_f, first_act, dur_s, t_s)\n"
        "                S_solved, _, fit_loc = _call_s3a(\n"
        "                    v6_m, pr_m, tb_m, ex_l[\"f_peak_h1\"], max_poly,\n"
        "                    ex_l[\"h1_is_peak\"], ex_l[\"mod_band_db\"], nf_l, tsp_l,\n"
        "                    async_novelty=(async_nov_pre if (t > first_act) else None),\n"
        "                    async_sub_witness=(async_sub_pre if (t > first_act) else None),\n"
        "                )\n",
        "s3x_frame_ctx_s7a",
    )

    # 7. Mark checkpoint call `is_checkpoint=True`
    src = _replace_once(
        src,
        "            S_ck, _, _ = _call_s3a(\n"
        "                np.mean(ex_ck[\"V_mr\"], axis=0), np.median(ex_ck[\"P_raw_db\"], axis=0), np.median(ex_ck[\"TBCR_db\"], axis=0),\n"
        "                ex_ck[\"f_peak_h1\"], max_poly, ex_ck[\"h1_is_peak\"], ex_ck[\"mod_band_db\"], nf_ck, tsp_ck,\n"
        "            )\n",
        "            S_ck, _, _ = _call_s3a(\n"
        "                np.mean(ex_ck[\"V_mr\"], axis=0), np.median(ex_ck[\"P_raw_db\"], axis=0), np.median(ex_ck[\"TBCR_db\"], axis=0),\n"
        "                ex_ck[\"f_peak_h1\"], max_poly, ex_ck[\"h1_is_peak\"], ex_ck[\"mod_band_db\"], nf_ck, tsp_ck,\n"
        "                is_checkpoint=True,\n"
        "            )\n",
        "s3x_ckpt_flag",
    )

    # 8. Step 7b `rep_eligible` guarded pass-through + `§2.1.4(a)` EOF pre-admission skip
    src = _replace_once(
        src,
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "        rep_eligible: Set[int] = set(fit_loc.get('rep_admitted', ())) if (fit_loc is not None) else set()\n"
        "        s_new_7b: Set[int] = (\n"
        "            {\n"
        "                ko for ko in S_solved\n"
        "                if (ko not in active_pre_admit) and (ko not in just_closed) and ((t == first_act) or (ko in async_nov) or (ko in b2_eligible) or (ko in rep_eligible))\n"
        "            }\n"
        "            if (fit_loc is not None) else set()\n"
        "        )\n",
        "s3x_s7b_elig",
    )
    src = _replace_once(
        src,
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible):\n"
        "                    continue\n",
        "                if (t > first_act) and (k_new not in async_nov) and (k_new not in b2_eligible) and (k_new not in rep_eligible):\n"
        "                    continue\n"
        "                if (k_new in rep_eligible) and (len(active) >= max_poly):\n"
        "                    continue\n"
        "                if (_s3x_arm != 'S3X-0') and (k_new in rep_eligible) and (t_s > dur_s - 0.040 + 1e-12):\n"
        "                    continue\n",
        "s3x_s7b_gate",
    )
    src = _replace_once(
        src,
        "                if k_new in b2_eligible:\n"
        "                    diag['n_r4_s7b_admit'] += 1\n",
        "                if k_new in b2_eligible:\n"
        "                    diag['n_r4_s7b_admit'] += 1\n"
        "                if k_new in rep_eligible:\n"
        "                    diag['n_rep_admitted'] += 1\n",
        "s3x_s7b_cnt",
    )

    ns = dict(g04_s1.__dict__)
    ns["_is_flanked_12"] = g04_s3.is_flanked_12
    ns["_eval_b2_cand"] = g04_s3.eval_b2_candidate
    ns["_eval_d2_cand"] = g04_s3.eval_d2_candidate
    ns["_build_note_template_s3a_fn"] = s3a_det_mod._build_note_template_s3a
    exec(compile(src, "<track_notes_g06s3x>", "exec"), ns)
    _COMPILED_TRACK_S3X_SRC = src
    _COMPILED_TRACK_S3X = ns["track_notes_g04s1"]
    return _COMPILED_TRACK_S3X


def verify_det_causality_crosscheck(par: Dict[str, Any], s3a_det_mod: Any) -> Dict[str, Any]:
    """Programmatic `E94-G3` causality crosscheck over `S3X-0` & `S3X-D1..D3` (`0 ms` lookahead)."""
    get_track_notes_g06s3x(par, s3a_det_mod)
    src = _COMPILED_TRACK_S3X_SRC
    forbidden_la = (
        "estimate_dc_slow_rise",
        "refine_offsets_hinge",
        "anchor_onset_10ms_flagged",
    )
    has_forbidden_la = any(tok in src for tok in forbidden_la)
    expected = dict(TRACK_DET_CAUSALITY_BY_ARM)
    observed: Dict[str, str] = {}
    for a in ALL_DET_ARMS:
        observed[a] = "NON_CAUSAL_VIOLATION" if has_forbidden_la else DET_CFG_BY_ARM[a].causality_tag()
    exact = bool((not has_forbidden_la) and (observed == expected))
    return {"exact": exact, "expected": expected, "observed": observed}


def run_g06s3x_track(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    arm: str,
    s3_par: Dict[str, Any],
    par_full: Dict[str, Any],
    ev6: Any,
    s3a_det_mod: Any,
    fe_in: Optional[Dict[str, Any]] = None,
    fe10_in: Optional[Dict[str, Any]] = None,
    return_grid: bool = False,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs: Optional[Tuple[Any, Any, Any, Any, Any]] = None,
    use_compiled_for_default: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Dict[str, Any]]:
    """Run one `G06-S3X` Track `S3X-Det` arm (`proxy_cache = None` default; fresh `s3a_cache = {}`)."""
    if arm not in ALL_DET_ARMS:
        raise ValueError(f"Unknown Track S3X-Det arm: {arm!r}")
    g04_s3 = par_full["g04_s3"]
    g03_s2 = par_full["g03_s2"]
    g04_s2 = s3_par["g04_s2"]

    if b3_cfgs is not None:
        s3b_c, g4_c, s2_c, s3_c, f3_c = b3_cfgs
    else:
        s3b_c, g4_c, s2_c, s3_c = ev6.build_and_assert_b3_cfgs(g04_s3, s3_par)
        f3_c = g03_s2.make_f3_frame_cfg(s3_par["g03_s1"], max_poly=8)

    if arm == "S3X-0" and (not use_compiled_for_default):
        return g04_s3.run_g04s3_track(
            wav=wav, bank=bank, cal=cal,
            s2_cfg=s2_c, s3b_cfg=s3b_c, g4_cfg=g4_c, s3_cfg=s3_c,
            parents=s3_par, fe_in=fe_in, fe10_in=fe10_in,
            return_grid=bool(return_grid), proxy_cache=proxy_cache, nmf_model_in=None,
        )

    g04_s3.validate_triple_caller_guard(s3b_c, g4_c, s2_c, g04_s2)
    g03_s2.assert_cal_compatible(cal, require_g03=True)
    fe = fe_in if fe_in is not None else s3_par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)

    base_proxy = g04_s3.S3aProxyG04S3(
        s3_par, s2_cfg=s2_c, f3_cfg=f3_c, s3_cfg=s3_c,
        nmf_model=None, causal_builder=None, proxy_cache=proxy_cache,
    )
    det_cfg = DET_CFG_BY_ARM[arm]
    f_nyq = 0.5 * float(getattr(bank, "sr", 44100))
    proxy = S3aProxyG06S3X(
        base_proxy, arm=arm, s3_par=s3_par, g04_s3_mod=g04_s3,
        s3a_det_mod=s3a_det_mod, proxy_cache=proxy_cache, f_nyq=f_nyq,
    )
    call_parents = {
        "b1": s3_par["b1"],
        "s1b": s3_par["s1b"],
        "s2b": s3_par["s2b"],
        "s3a": proxy,
        "s3b": s3_par["s3b"],
    }
    fresh_cache: Dict[bytes, Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]] = {}
    tr_fn = get_track_notes_g06s3x(par_full, s3a_det_mod)
    ev_raw, grid_100, tr_diag = tr_fn(
        wav, bank, cal, cfg=s3b_c, return_frame_grid_100ms=bool(return_grid),
        parents=call_parents, fe_in=fe, fe10_in=fe10_in,
        s3a_cache=fresh_cache, return_diagnostics=True,
        g4_cfg=g4_c, s3_cfg=s3_c, s3x_det_cfg=det_cfg,
    )
    events = g03_s2.strip_events(ev_raw)
    diag: Dict[str, Any] = {
        "arm": arm,
        "s3x_det_cfg": dataclasses.asdict(det_cfg),
        "causality": det_cfg.causality_tag(),
        "tracker": dict(tr_diag),
        "proxy_base": dict(base_proxy.diag),
        "proxy_s3x": dict(proxy.diag),
    }
    return events, grid_100, diag


def run_g06s3x_track_clustered(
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
    s3a_det_mod: Any,
    proxy_cache: Optional[Dict[bytes, Any]] = None,
    b3_cfgs: Optional[Tuple[Any, Any, Any, Any, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """Run Track `S3X-Det` arm + frozen `D15` clustering (exact `B3` pipeline)."""
    ev_pre, _, dg = run_g06s3x_track(
        wav=wav, bank=bank, cal=cal, arm=arm,
        s3_par=s3_par, par_full=par_full, ev6=ev6, s3a_det_mod=s3a_det_mod,
        fe_in=fe, fe10_in=fe10, return_grid=False,
        proxy_cache=proxy_cache, b3_cfgs=b3_cfgs,
    )
    inv_delta = 0.0
    if need_cluster:
        cl, inv = par_full["g04_s2"].cluster_events_s2b(wav, ev_pre, bank, cal, s3_par, fe=fe, variants=("D15",))
        ev_fin = par_full["g03_s2"].strip_events(cl["D15"])
        inv_delta = float(inv)
    else:
        ev_fin = par_full["g03_s2"].strip_events(ev_pre)
    return ev_fin, dg, inv_delta
