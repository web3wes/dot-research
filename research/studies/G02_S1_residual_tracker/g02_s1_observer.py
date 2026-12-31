#!/usr/bin/env python3
"""`G02-S1` Matched-Resolution Bloch-6 Active-Bed Residual Tracker (`F2 + F4`, `S3a` Frozen Bit-Identical).

GOVERNANCE & ENTRY 041 (`#277–#281`) BINDING GUARDRAILS:
1. Strict 1-factor boundary: imports `MultiResParsevalBankS3`, `calibrate_s3_zero_shot`, `infer_frame_s3a`,
   `assign_tracks_s3b`, `track_notes_s3b`, and scoring helpers verbatim from untouched archived `B1`
   (`studies/G01_S3_unified_tracker/g01_s3_observer.py`), asserting its SHA-256 at import time!
   - `S3a max_abs_diff == 0.000e+00` by construction.
   - `assign_tracks_s3b` untouched (`F1` persistent polyphonic clustering parked for `G02-S2`).
2. ZERO real audio enrolled (`0` reads of `AB-Lab` or `general_separator_bank`); `0` `blind_v2` queries.
3. Custody audit hook (`sys.addaudithook`) blocks `custodian_private`, `external_eval`,
   `build_external_eval`, `general_separator_bank`, `pairing.json`, `composition.json`, `waves.npz`.
4. Incorporates ALL Entry 041 pre-code audit catches (`#277–#281`):
   - `#281` #1 & `#280` #3: Matched-resolution `V6_tot` (`sub/low/mid/short`, `46 ms` strictly `>= 950 Hz`,
     NO `Mh_fast` `< 950 Hz` subtraction bleed!).
   - `#277` #1, `#278`, `#279` #1, `#281` #1: EQ-included template `fit_loc["g_2b"] * (A_k[k] @ a_by_k[k])`
     normalized over `B_k = key_h6[k]`, keeping full `:N_B` + `N_B:` background ring for subtraction.
   - `#277` #1, `#279` #2, `#281` #2, #4: `V_rev` with `alpha_rev=0.89`, `beta_rev=0.08` (DC gain `0.727`),
     driven by `P_tot = 0.5*(PL+PR)` (matching `u_diff = ones(6)`), clamped `<= 0.85 * P_tot` on EVERY frame.
   - `#279` #3, `#280` #2, `#281` #3: Causal EMA `V6_ema` (`lam=0.72`) on diffuse bands (`dop < 0.85`) to
     eliminate Jensen's-inequality `M/S` leak, plus cross-harmonic Bloch-vector dispersion `disp_k` for LTI Hall.
   - `#277` #2, `#278`, `#279` #4, `#280` #1, `#281` #5–#6: Power-unit slew-limited `H_k^pred` (`<= 4.0x` = `+6 dB/20 ms`
     up to `1.05 * H_k_max` when `cd_k < 0.22`, frozen at `min(H_prev, H_inst)` when `cd_k >= 0.22`) and fast
     chorus-safe `p_k` (`alpha_p=0.35` when steady `cd_k < 0.22`).
   - `#278` #1 & `#281` #5: Per-channel `max_{c in 0..5}` residual innovation `rho_k` over `B_k` and `B_k \\ B_act`
     with channel-specific regularization (`0.02` on `L/R`, `0.10` on `M/S/Q+/Q-`).
   - `#277` #3, `#279` #5, `#280` #5, `#281` #4: Faithful `(6, 2*N_B)` residual-`S3a` with soft floored `bg` ring
     (`>= 0.15 * V6_bg`), `-30 dB` full-mix gate, recomputed `p_raw_res_db`/`tbcr_res_db`, and post-filter against
     `A(t) U S_solved` for `r=2,3,4` multiples, stiff-guard ghosts, and fifth-IMD ghosts.
   - `#278` #2, `#280` #4, `#281` #6: Wallach precedence-effect slapback/ping-pong echo veto applied to BOTH
     active restrikes and inactive re-entries, split by same-pan vs opposite-pan (`last_tap` updated on vetoed taps).
   - `#277` #4, `#279` #6–#7, `#280` #4: Positive-initialized `12`-iter vectorized KL-MM `H_k(t)` (`early-stop < 1e-3`)
     and slope-aware release gate (`-19 dB` standard, `-15 dB` only on steep `<= -6 dB/60 ms` when not AM-periodic,
     `-8 dB/40 ms` clack, `>= 950 Hz` crisp fast-drop assist, and `DoP` + `disp_k` LTI Hall collapse).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
B1_PATH = BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "g01_s3_observer.py"
B1_EXPECTED_SHA256 = "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f"

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
)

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
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[G02-S1 AUDIT GUARD] Blocked {event} on forbidden path: {s}")

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


# `#283` custody fix: invoke `install_blind_guard()` in `run_selftest()`/`main()` (matching frozen `B1`), NOT at import time!


def _load_frozen_b1():
    if "g01_s3_frozen_b1" in sys.modules:
        return sys.modules["g01_s3_frozen_b1"]
    actual_sha = sha256_file(B1_PATH)
    if actual_sha != B1_EXPECTED_SHA256:
        raise RuntimeError(
            f"[G02-S1] Frozen B1 SHA mismatch! Got {actual_sha}, expected {B1_EXPECTED_SHA256}"
        )
    spec = importlib.util.spec_from_file_location("g01_s3_frozen_b1", str(B1_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g01_s3_frozen_b1"] = mod
    spec.loader.exec_module(mod)
    return mod


_B1 = _load_frozen_b1()

# Re-export frozen B1 components & helpers verbatim (`S3a` bit-identical by construction!)
MultiResParsevalBankS3 = _B1.MultiResParsevalBankS3
build_parametric_88key_basis_s3 = _B1.build_parametric_88key_basis_s3
calibrate_s3_zero_shot = _B1.calibrate_s3_zero_shot
infer_frame_s3a = _B1.infer_frame_s3a
assign_tracks_s3b = _B1.assign_tracks_s3b
track_notes_s3b = _B1.track_notes_s3b
_scores_to_metrics_88 = _B1._scores_to_metrics_88
_score_frame_grid_100ms = _B1._score_frame_grid_100ms
_score_track_f1 = _B1._score_track_f1
_bloch6_from_z = _B1._bloch6_from_z
_cos_dist = _B1._cos_dist
_is_harmonic_subset_r234 = _B1._is_harmonic_subset_r234
midi_to_hz = _B1.midi_to_hz

MIDI_LO = int(_B1.MIDI_LO)
MIDI_HI = int(_B1.MIDI_HI)
N_KEYS = int(_B1.N_KEYS)
ALL_PITCHES = list(_B1.ALL_PITCHES)
S3_CENTERS = np.asarray(_B1.S3_CENTERS, dtype=np.float64)
N_B = int(_B1.N_B)
FS_REF = float(_B1.FS_REF)
SHORT_BAND_MASK = S3_CENTERS >= 950.0  # `#281` #1: exact `46 ms` band domain (zero `< 950 Hz` bleed!)


# =============================================================================
# 1. MATCHED-RESOLUTION BLOCH-6 TEMPORAL FRONT-END (EXACT DEGREE-0/2 SCALING)
# =============================================================================
def extract_bloch6_temporal_front_end(
    bank: Any,
    wav: np.ndarray,
    hop_s: float = 0.020,
) -> Dict[str, Any]:
    """Compute matched-resolution `V6_tot`, `V6_bg`, `V6_ema`, `P_fast`, `CDOD`, `DoP`, and env histories in 1 STFT pass."""
    hop_samp = int(round(hop_s * bank.sr))
    n_samp = len(wav)
    n_frames = max(1, int(math.floor(n_samp / float(hop_samp))))
    centers = np.minimum(np.arange(n_frames, dtype=np.int64) * hop_samp + hop_samp // 2, max(0, n_samp - 1))
    times = centers.astype(np.float64) / float(bank.sr)

    V6_tot = np.zeros((n_frames, 6, N_B), dtype=np.float64)
    V6_bg = np.zeros((n_frames, 6, N_B), dtype=np.float64)
    P_fast = np.zeros((n_frames, N_B), dtype=np.float64)
    C_res = np.zeros((n_frames, N_B), dtype=np.float64)

    for rname in ("sub", "low", "mid", "short"):
        idx = bank.res_idx[rname]
        if idx.size == 0:
            continue
        Mh = bank.Mh[rname]
        Mb = bank.Mb[rname]
        ZL_all = np.empty((n_frames, bank.nbins[rname]), dtype=np.complex128)
        ZR_all = np.empty((n_frames, bank.nbins[rname]), dtype=np.complex128)
        sc = 1.0
        for s0 in range(0, n_frames, 256):
            s1 = min(n_frames, s0 + 256)
            zL, zR, sc = bank._frame_stft_batch(wav, centers[s0:s1], rname)
            ZL_all[s0:s1] = zL
            ZR_all[s0:s1] = zR

        # Exact same `_bloch6_from_z` scaling as `bank.extract()["V_mr"]` (`V6[0]+V6[1] = PL+PR = 2*P_tot`)
        P6 = _bloch6_from_z(ZL_all, ZR_all, sc)  # (6, T, nbins)
        for ch in range(6):
            V6_tot[:, ch, idx] = P6[ch] @ Mh.T
            V6_bg[:, ch, idx] = P6[ch] @ Mb.T

        if rname == "short":
            Pt_s = 0.5 * (P6[0] + P6[1])
            P_fast = Pt_s @ bank.Mh_fast.T
            if n_frames >= 3:
                magL = np.abs(ZL_all)
                magR = np.abs(ZR_all)
                phL = np.angle(ZL_all)
                phR = np.angle(ZR_all)
                predL = magL[1:-1] * np.exp(1j * (2.0 * phL[1:-1] - phL[:-2]))
                predR = magR[1:-1] * np.exp(1j * (2.0 * phR[1:-1] - phR[:-2]))
                errL = (ZL_all[2:].real - predL.real) ** 2 + (ZL_all[2:].imag - predL.imag) ** 2
                errR = (ZR_all[2:].real - predR.real) ** 2 + (ZR_all[2:].imag - predR.imag) ** 2
                C_res[2:] = (0.5 * (errL + errR) * sc) @ bank.Mh_fast.T
                errL1 = (ZL_all[1].real - ZL_all[0].real) ** 2 + (ZL_all[1].imag - ZL_all[0].imag) ** 2
                errR1 = (ZR_all[1].real - ZR_all[0].real) ** 2 + (ZR_all[1].imag - ZR_all[0].imag) ** 2
                C_res[1] = (0.5 * (errL1 + errR1) * sc) @ bank.Mh_fast.T

    P_tot = 0.5 * (V6_tot[:, 0, :] + V6_tot[:, 1, :])
    P_bg = 0.5 * (V6_bg[:, 0, :] + V6_bg[:, 1, :])

    frame_mean = np.mean(P_fast, axis=1)
    p_max_mean = max(float(np.max(frame_mean)), 1e-30)
    floor_hom = 1e-6 * p_max_mean

    cd_norm = np.zeros_like(C_res)
    if n_frames >= 2:
        cd_norm[1:] = C_res[1:] / (P_fast[:-1] + P_fast[1:] + floor_hom)
    w_pw = np.sqrt(P_fast + floor_hom)
    cd_glob = np.sum(w_pw * cd_norm, axis=1) / np.maximum(np.sum(w_pw, axis=1), 1e-30)

    # Causal EMA `V6_ema` (`lam = 0.72`, `tau ~ 61 ms`) + polarization-invariant `DoP(t, b)` (`#280` #2, `#281` #3)
    lam = 0.72
    V6_ema = np.empty_like(V6_tot)
    V6_ema[0] = V6_tot[0]
    for t in range(1, n_frames):
        V6_ema[t] = lam * V6_ema[t - 1] + (1.0 - lam) * V6_tot[t]
    sx = V6_ema[:, 2, :] - V6_ema[:, 3, :]  # 2 * Re(zL zR*)
    sy = V6_ema[:, 4, :] - V6_ema[:, 5, :]  # -2 * Im(zL zR*)
    sz = V6_ema[:, 0, :] - V6_ema[:, 1, :]  # PL - PR
    si = V6_ema[:, 0, :] + V6_ema[:, 1, :]  # PL + PR
    dop = np.clip(np.sqrt(sx * sx + sy * sy + sz * sz) / np.maximum(si + 2.0 * floor_hom, 1e-30), 0.0, 1.0)

    env_hist = np.zeros_like(P_fast)
    env_hist_500_tot = np.zeros_like(P_tot)
    hist_300 = max(1, int(round(0.30 / hop_s)))
    hist_500 = max(1, int(round(0.50 / hop_s)))  # `#288` #5: explicit 500 ms buffer for `#287` #2 tail gate
    for t in range(n_frames):
        env_hist[t] = P_fast[0] if t == 0 else np.max(P_fast[max(0, t - hist_300) : t], axis=0)
        env_hist_500_tot[t] = P_tot[0] if t == 0 else np.max(P_tot[max(0, t - hist_500) : t], axis=0)

    sf_tot = np.zeros(n_frames, dtype=np.float64)
    if n_frames >= 2:
        log_cur = np.log1p(P_fast[1:] / floor_hom)
        log_ref = np.log1p(np.maximum(P_fast[:-1], 0.35 * env_hist[1:]) / floor_hom)
        pos_diff = np.maximum(log_cur - log_ref, 0.0)
        sf_tot[1:] = np.sum(w_pw[1:] * pos_diff, axis=1) / np.maximum(np.sum(w_pw[1:], axis=1), 1e-30)

    frame_tot = np.sum(P_fast, axis=1)
    frame_db = 10.0 * np.log10(np.maximum(frame_tot, 1e-30) / max(float(np.max(frame_tot)), 1e-30))

    return {
        "hop_s": hop_s,
        "n_frames": n_frames,
        "times": times,
        "centers": centers,
        "V6_tot": V6_tot,
        "V6_bg": V6_bg,
        "V6_ema": V6_ema,
        "P_tot": P_tot,
        "P_fast": P_fast,
        "P_bg": P_bg,
        "cd_norm": cd_norm,
        "cd_glob": cd_glob,
        "dop": dop,
        "env_hist": env_hist,
        "env_hist_500_tot": env_hist_500_tot,
        "sf_tot": sf_tot,
        "frame_db": frame_db,
        "floor_hom": floor_hom,
    }


# =============================================================================
# 2. VECTORIZED BLOCH-6 HELPERS (KL-MM, DISPERSION, TEMPLATES, WALLACH VETO)
# =============================================================================
def _norm_pol6(p: np.ndarray) -> np.ndarray:
    arr = np.maximum(np.asarray(p, dtype=np.float64).ravel()[:6], 0.0)
    if arr.size < 6:
        return np.full(6, 0.5, dtype=np.float64)
    s = float(arr[0] + arr[1])
    if s <= 1e-30:
        return np.full(6, 0.5, dtype=np.float64)
    return arr / s


def _key_dispersion(V6_ema_t: np.ndarray, bnds: List[int], floor_hom: float) -> float:
    """Cross-harmonic Bloch-vector dispersion `disp_k in [0, 1]` (`#281` #3, exact degree-0 LTI Hall detector)."""
    v = V6_ema_t[:, bnds]
    sx = float(np.sum(v[2] - v[3]))
    sy = float(np.sum(v[4] - v[5]))
    sz = float(np.sum(v[0] - v[1]))
    si = float(np.sum(v[0] + v[1]))
    if si <= 2.0 * floor_hom:
        return 0.0
    return float(np.clip(1.0 - math.sqrt(sx * sx + sy * sy + sz * sz) / si, 0.0, 1.0))


def _kl_mm_solve(
    V_u: np.ndarray,
    M_stack: np.ndarray,
    V_rev_u: np.ndarray,
    H_init: np.ndarray,
    floor_hom: float,
    n_iter: int = 12,
    tol: float = 1e-3,
    H_cap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized nonnegative KL-divergence Multiplicative Updates (`#279` #7, `#280` #4, degree-+2 homogeneous)."""
    H = np.maximum(H_init.astype(np.float64, copy=True), 1e-30)
    if H_cap is not None:
        H = np.minimum(H, H_cap)
    M_sum = np.maximum(np.sum(M_stack, axis=(1, 2)), 1e-30)
    fl2 = 2.0 * floor_hom
    for _ in range(n_iter):
        V_hat = np.tensordot(H, M_stack, axes=(0, 0)) + V_rev_u[None, :] + fl2
        ratio = V_u / V_hat
        num = np.sum(M_stack * ratio[None, :, :], axis=(1, 2))
        H_new = H * (num / M_sum)
        if H_cap is not None:
            H_new = np.minimum(H_new, H_cap)
        rel = float(np.max(np.abs(H_new - H) / np.maximum(H, fl2)))
        H = H_new
        if rel < tol:
            break
    return H


def _build_note_template(
    k: int,
    fit_loc: Optional[Dict[str, Any]],
    v6_ref: np.ndarray,
    cal: Dict[str, Any],
    bnds_h6: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build EQ-included matched-res `(w_h, w_bg, pol6_unit, h_scale)` normalized over `B_k = key_h6[k]` (`#279` #1, `#281` #1)."""
    A_k = cal["A_k"]
    pol_raw = None
    w_h = None
    w_bg = None
    if fit_loc is not None and (k in fit_loc.get("a_by_k", {})) and ("g_2b" in fit_loc):
        raw_2b = np.maximum(fit_loc["g_2b"] * (A_k[k] @ fit_loc["a_by_k"][k]), 0.0)
        w_h = raw_2b[:N_B]
        w_bg = raw_2b[N_B:]
        if k in fit_loc.get("pol6_by_k", {}):
            pol_raw = np.asarray(fit_loc["pol6_by_k"][k], dtype=np.float64)

    if w_h is None or float(np.sum(w_h[bnds_h6])) <= 1e-30:
        w_h = np.zeros(N_B, dtype=np.float64)
        w_bg = np.zeros(N_B, dtype=np.float64)
        p_obs = v6_ref[0, bnds_h6] + v6_ref[1, bnds_h6]
        sp = float(np.sum(p_obs))
        if sp > 1e-30:
            w_h[bnds_h6] = p_obs / sp
        else:
            w_h[bnds_h6] = 1.0 / max(len(bnds_h6), 1)
        s_w = 1.0
    else:
        s_w = float(np.sum(w_h[bnds_h6]))
        w_h = w_h / s_w
        w_bg = w_bg / s_w

    if pol_raw is None:
        pol_obs = np.sum(v6_ref[:, bnds_h6], axis=1)
        pol_unit = _norm_pol6(pol_obs)
        h_est = float(pol_obs[0] + pol_obs[1])
    else:
        pol_unit = _norm_pol6(pol_raw)
        h_est = s_w * float(pol_raw[0] + pol_raw[1])
        if h_est <= 1e-30:
            h_est = float(np.sum(v6_ref[0, bnds_h6] + v6_ref[1, bnds_h6]))

    return w_h, w_bg, pol_unit, max(h_est, 1e-30)


def _is_fifth_imd_ghost_against(
    k_lo: int,
    active_set: Set[int],
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
) -> bool:
    """Reject quadratic/cubic fifth-IMD ghosts of `active_set` (`#281` #4, `R0_05` guard)."""
    k_oct, k_5th = k_lo + 12, k_lo + 19
    if (k_oct not in active_set) or (k_5th not in active_set):
        return False
    ki = k_lo - MIDI_LO
    p_up = max(float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0]))
    for hi in (4, 6, 10):
        if float(tbcr_db[ki, hi]) >= 12.0 and float(p_raw_db[ki, hi] - p_up) >= -18.0:
            return False
    if float(p_raw_db[ki, 0]) < (p_up - 32.0):
        return True
    if float(p_raw_db[ki, 0]) >= (p_up - 18.0):
        return False
    fp_lo = float(f_peak_h1[ki])
    fp_oct = float(f_peak_h1[k_oct - MIDI_LO])
    fp_5th = float(f_peak_h1[k_5th - MIDI_LO])
    if fp_lo <= 0.0 or fp_oct <= 0.0 or fp_5th <= 0.0:
        return False
    f_true = 0.5 * fp_oct
    err_true = abs(fp_lo - f_true)
    for f_imd in (fp_5th - fp_oct, 2.0 * fp_oct - fp_5th):
        if abs(f_imd - f_true) < 0.0020 * fp_lo:
            continue
        err_imd = abs(fp_lo - f_imd)
        if err_imd < 0.45 * err_true and err_imd <= max(0.45, 0.004 * fp_lo):
            return True
    return False


def _detect_am_periodic(h_hist_db: List[Tuple[int, float]], t_now: int) -> bool:
    """Detect active periodic `3–9 Hz` AM (`>= 1` dip `<= -5 dB` + rebound `>= +3 dB` within `440 ms`, `#286` #1 & `#289` #1 fixed!)."""
    win = [v for tf, v in h_hist_db if (t_now - tf) <= 22]
    if len(win) < 6:
        return False
    if (max(win) - min(win)) < 6.0:
        return False
    seen_dip = False
    peak_so_far = win[0]
    trough = win[0]
    rebounds = 0
    for v in win[1:]:
        if v > peak_so_far:
            peak_so_far = v
        # `#286` #1: check rebound BEFORE `(peak_so_far - v) >= 5.0` so decaying tremolo is never skipped!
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
    return rebounds >= 1


def _wallach_echo_veto(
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
    is_active_restrike: bool = False,
) -> bool:
    """Wallach precedence-effect slapback / ping-pong echo veto (`#278` #2, `#280` #4, `#281` #6, `#288` #2 `t_off_s` fix)."""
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
    peak_tot = max(float(prev["tot"]), floor_hom)
    prev_hi_ratio = float(prev["hi_ratio"])
    cur_hi_ratio = post_hi / max(post_tot, floor_hom)
    dp = _cos_dist(pol_inc, prev["pol6"])
    fl = 2.0 * floor_hom

    if dp < 0.45:
        # Same-pan slapback (`M5_01`: `-1.2 dB = 0.76x`, `cd=0.11`, darker; keeps `M5_03 cd=0.37` & `M5_04 cd=0.76`!)
        if (post_tot <= 0.80 * peak_tot) and (cd_k < 0.25) and (cur_hi_ratio <= 0.95 * max(prev_hi_ratio, 1e-6)):
            # `#288` #2: update `t_off_s` & `tot` on same-pan veto for decaying multi-tap feedback!
            prev["t_off_s"] = t_s
            prev["tot"] = post_tot
            return True
    else:
        # Opposite-pan ping-pong (`M5_02`: `cd ~ 0.98`, attenuated, same/darker, prior direct channel dropped!)
        orig_ch = int(prev["orig_ch"])  # 0=L, 1=R
        orig_peak = max(float(prev["orig_lr"][orig_ch]), fl)
        orig_now = post_l if orig_ch == 0 else post_r
        orig_dropped = orig_now <= 0.50 * orig_peak
        spec_close = True
        if (w_inc_h6 is not None) and (prev.get("w_h6") is not None):
            spec_close = _cos_dist(w_inc_h6, prev["w_h6"]) <= 0.25
        if (post_tot <= 0.70 * peak_tot) and (cur_hi_ratio <= 1.15 * max(prev_hi_ratio, 1e-6)) and orig_dropped and spec_close:
            # Update `last_tap` so decaying 2nd ping-pong tap back on original channel is also vetoed (`#281` #6)!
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


# =============================================================================
# 3. `G02-S1` TRACKER (`track_notes_g02s1`, 1-FACTOR REPLACEMENT FOR `track_notes_s3b`)
# =============================================================================
def track_notes_g02s1(
    wav: np.ndarray,
    bank: Any,
    cal: Dict[str, Any],
    max_poly: int = 8,
    return_frame_grid_100ms: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
    """`G02-S1` causal 6-channel Bloch residual-innovation + joint KL-MM `H_k(t)` tracker (`S3a` & `assign_tracks_s3b` frozen)."""
    fe = extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
    T = int(fe["n_frames"])
    times = fe["times"]
    V6_tot = fe["V6_tot"]        # (T, 6, N_B) matched-res, PL+PR units
    V6_bg = fe["V6_bg"]          # (T, 6, N_B) matched-res bg ring
    V6_ema = fe["V6_ema"]        # (T, 6, N_B) causal EMA (`lam=0.72`)
    P_tot = fe["P_tot"]          # (T, N_B) 0.5*(PL+PR)
    P_fast = fe["P_fast"]        # (T, N_B) 46 ms fast power
    P_bg = fe["P_bg"]            # (T, N_B) 0.5*(PL_bg+PR_bg)
    cd_norm = fe["cd_norm"]      # (T, N_B)
    cd_glob = fe["cd_glob"]      # (T,)
    dop = fe["dop"]              # (T, N_B)
    env_hist = fe["env_hist"]    # (T, N_B) 300 ms
    env_hist_500_tot = fe["env_hist_500_tot"]  # (T, N_B) 500 ms P_tot (`#288` #5)
    sf_tot = fe["sf_tot"]        # (T,)
    frame_db = fe["frame_db"]    # (T,)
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
    key_h1_4: Dict[int, List[int]] = {}
    key_h_short: Dict[int, List[int]] = {}
    for ki, k in enumerate(ALL_PITCHES):
        h10 = sorted({int(b) for b in key_h_band[ki, :10] if int(b) >= 0}) or list(key_h6[k])
        key_h10[k] = h10
        key_h12[k] = sorted({int(b) for b in key_h_band[ki, 1:12] if int(b) >= 0}) or list(h10)
        hhi = sorted({int(b) for b in (key_h_band[ki, 3:10] if k <= 60 else key_h_band[ki, 1:8]) if int(b) >= 0}) or list(key_h6[k])
        key_h_hi[k] = hhi
        h14 = sorted({int(b) for b in key_h_band[ki, :4] if int(b) >= 0}) or list(key_h6[k][:2])
        key_h1_4[k] = h14
        key_h_short[k] = [b for b in h10 if bool(SHORT_BAND_MASK[b])]

    # Per-key `CDOD` matrix (identical to `S3b` for global `cand_frames` + band-local checks)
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
        return [], grid

    # Step A: Global temporal discontinuity anchors (same clean peak-picker as `S3b`)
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

    ex_cache: Dict[int, Dict[str, Any]] = {}

    def _extract_causal_s3a(t: int, t_s: float, t_next: int) -> Dict[str, Any]:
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
        ex_cache[t] = ex
        return ex

    def _key_stats(t: int, k: int) -> Tuple[float, float, float, float, float, float]:
        """Return `(tot_sum, hi_sum, l_sum, r_sum, dop_w, tb_db)` on `key_h6[k]` (`V6_tot` PL+PR units)."""
        bnds = key_h6[k]
        bhi = key_h_hi[k]
        vl = float(np.sum(V6_tot[t, 0, bnds]))
        vr = float(np.sum(V6_tot[t, 1, bnds]))
        tot = vl + vr
        hi_s = float(np.sum(V6_tot[t, 0, bhi] + V6_tot[t, 1, bhi]))
        pt_v = P_tot[t, bnds]
        pb_v = P_bg[t, bnds]
        pt_sum = float(np.sum(pt_v))
        dop_w = float(np.sum(pt_v * dop[t, bnds]) / max(pt_sum, 1e-30)) if pt_sum > 0.0 else 0.0
        tb_db = 10.0 * math.log10(max(pt_sum, 1e-30) / max(float(np.sum(pb_v)), 1e-30))
        return tot, hi_s, vl, vr, dop_w, tb_db

    # Step B: Causal frame-by-frame walk
    active: Dict[int, Dict[str, Any]] = {}
    finished_events: List[Dict[str, Any]] = []
    last_tap: Dict[int, Dict[str, Any]] = {}
    last_key_trig_f: Dict[int, int] = {}
    last_key_close_f: Dict[int, int] = {}
    diff_rho_streak: Dict[int, int] = {}
    streak_start_rho: Dict[int, float] = {}
    prev_dop_key: Dict[int, float] = {}
    p_res_hist: Dict[int, List[float]] = {}
    p_res_h1_hist: Dict[int, List[float]] = {}
    prev_rho_key: Dict[int, float] = {}
    dV_ring: Dict[int, np.ndarray] = {}  # `#287` #4: short residual ring for `[t-5..t+2]` snap
    just_closed_prev: Set[int] = set()

    # Corrected diffuse reverb pool (`#277` #1, `#279` #2, `#281` #2): RT60 ~ 2.37 s, DC gain 0.727, clamped <= 0.85*P_tot EVERY frame!
    V_rev = np.zeros(N_B, dtype=np.float64)
    alpha_rev = 0.89
    beta_rev = 0.08
    last_solve_f = -999
    last_stag_f = -999
    last_res_trig_f = -999
    gamma_ch = np.array([0.02, 0.02, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)  # `#278` #1 + `#281` #5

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

    def _close_note(k: int, t_off_s: float, t_f: int) -> None:
        st = active.pop(k)
        last_key_close_f[k] = t_f
        t_on_s = float(st["onset_s"])
        if t_off_s <= t_on_s + 0.020:
            t_off_s = min(dur_s, t_on_s + 0.040)
        off_clamped = min(dur_s, t_off_s)
        if k in last_tap:
            last_tap[k]["t_off_s"] = off_clamped  # `#288` #2: Wallach `dt` for notes `> 0.62 s`!
        finished_events.append({
            "pitch_midi": k,
            "onset_s": t_on_s,
            "offset_s": off_clamped,
            "_pol6": st["pol6"],
            "_aspec": st["aspec"],
        })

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
            # `#279` #6 & `#280` #4: positive degree-+2 homogeneous init (zero absorbing-zero lockup!)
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

    def _check_octave_stagger(t: int, t_post_end: int, t_pre_lo: int, skip_keys: Set[int]) -> Set[int]:
        found: Set[int] = set()
        if (t + 1 in cand_set) or (t - 1 in cand_set) or (cd_glob[t] > 0.18):
            return found
        t_c1 = min(T, t + 2)
        for ka, st_a in active.items():
            if (t < 3) or (t - st_a["onset_f"]) < 3 or (ka in skip_keys):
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

    def _admit_note(
        k_new: int,
        t: int,
        t_ref_f: int,
        fit_src: Dict[str, Any],
        v6_ref_src: np.ndarray,
        S_len: int,
        is_sub_witness: bool,
        use_res_snap: bool = False,
        dV_pos_t: Optional[np.ndarray] = None,
        best_ch: int = 0,
    ) -> None:
        bnds = key_h6[k_new]
        b1_n = h1_band[k_new]
        on_f = t
        if use_res_snap and (k_new not in active):
            # `#287` #4: search `[t-5..t+2]` (`-100..+40 ms`) over residual `dV_ring` (with `P_fast` fallback when `key_h_short` empty) and `c_min = np.min(curve)`!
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
        w_h, w_bg, pol_unit, h_est = _build_note_template(k_new, fit_src, v6_ref_src, cal, bnds)
        asp_k = fit_src.get("a_by_k", {}).get(k_new, np.ones(7) / 7.0).copy()
        tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_init_f, k_new)
        disp_n = _key_dispersion(V6_ema[t_init_f], bnds, floor_hom)

        # Short-band fast power baseline (strictly `f_b >= 950 Hz`, `#281` #1)
        b_sh = key_h_short[k_new]
        w_sh_frac = float(np.sum(w_h[b_sh])) / max(float(np.sum(w_h)), 1e-30) if b_sh else 0.0
        p_sh_init = float(np.sum(V6_tot[t_init_f, 0, b_sh] + V6_tot[t_init_f, 1, b_sh])) if b_sh else 0.0

        # `#288` #5 & `#289` #3: retroactively pop (no stub) residual-only upper harmonics pre-fired 1-2 hops before `k_new`!
        g_new = bmask_guard[k_new][:N_B]
        for k_hi in list(active.keys()):
            if k_hi > k_new and active[k_hi].get("from_res", False):
                if (t - int(active[k_hi]["admit_f"])) <= 2 and bool(g_new[h1_band[k_hi]]):
                    if _cos_dist(active[k_hi]["pol6"][:2], pol_unit[:2]) < 0.35:
                        active.pop(k_hi, None)

        pf0_k = float(np.sum(P_fast[t_init_f, bnds]))
        active[k_new] = {
            "onset_f": on_f,
            "admit_f": t,  # `#286` #2: immutable admission frame (never backtracked!)
            "from_res": bool(use_res_snap),  # `#288` #5: tracks residual-only admissions
            "w_adapted": False,  # `#286` #4b: one-shot `h=2..12` pickup-comb adaptation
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
            "p_fast_hist_db": [(t, 0.0)],  # `#289` #1: crisp `46 ms` AM history (immune to `350 ms` Hann washout!)
            "h_hist_db": [(t, 0.0)],
            "low_cnt": 0,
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
    ) -> bool:
        """Strict `bmask_guard` / `r=2,3,4` bypass (`#286` #2/#4a, `#287` #1/#3, `#289` #5).
        Each tuple in `guard_parents` is `(ka, pol_ka, admit_f_ka, dop_ka, disp_ka)`."""
        b1_k = h1_band[k]
        cd_h1 = float(np.max(cd_norm[t : min(T, t + 2), b1_k]))
        for ka, pol_ka, admit_ka, dop_ka, disp_ka in guard_parents:
            cos_lr = _cos_dist(pol_res[:2], pol_ka[:2])
            # `#287` #3 & `#286` #2: per-parent multi-res Hann rise-time lockout via immutable `admit_f` (`120 ms` / `80 ms`),
            # bypassed ONLY by hard opposite-ear `(L, R)` intensity pan (`cos_lr >= 0.50`, impossible for own harmonics!)
            lock_hops = 6 if (ka < 60) else 4
            if (t - admit_ka) < lock_hops:
                if cos_lr < 0.50:
                    return False
                continue
            # `#287` #1: intensity-only `(L, R)` distinct pan + low parent dispersion + real fundamental jump
            ok_pan = (cos_lr >= 0.35) and (disp_ka < 0.22) and (p_res_h1 >= 2.5 * max(p_res_h1_pre3, fl2))
            # `#284` #1 + `#286` #4a: differential CDOD + parent exclusive `cd_par` + chorus `h>=3` jump guard
            b_k_set = set(key_h10[k])
            b_par_excl = [b for b in key_h10[ka] if b not in b_k_set]
            cd_par = float(np.median(cd_norm[max(0, t - 2) : min(T, t + 2)][:, b_par_excl])) if b_par_excl else 0.0
            ok_cd = (
                (cd_h1 >= 0.25)
                and (cd_par <= 0.08)
                and (cd_h1 >= 3.5 * max(cd_par, 0.02))
                and (p_res_h1 >= 2.5 * max(p_res_h1_pre3, fl2))
            )
            # Chorus `Δφ_h ∝ h` scaling guard (`#286` #4a): `h >= 3` (`k - ka >= 18`) under `dop_ka < 0.80` needs sharp jump!
            if ok_cd and ((k - ka) >= 18) and (dop_ka < 0.80):
                ok_cd = (p_res_h1 >= 4.0 * max(p_res_h1_pre3, fl2)) and (r3_tot >= 2.5)
            if not (ok_pan or ok_cd):
                return False
        return True

    def _is_decaying_tail_blocked(k: int, t: int, tb1_res: float) -> bool:
        """`#287` #2: reject decaying tails (`P_tot_k < 0.50 * env_hist_500_tot_k`) REGARDLESS of `DoP` unless `+3 dB` jump + `cd_h1` + `tb1_res`."""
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

    for t in range(T):
        t_s = float(times[t])
        is_disc = (t in cand_set)
        just_closed: Set[int] = set()
        t_next = next_cand_at.get(t, T) if is_disc else min(T, t + 12)
        t_post_end = min(T, max(t + 2, min(t + 4, t_next)))
        t_pre_lo = max(0, t - 3)

        # 1. Corrected diffuse reverb pool (`#277` #1, `#279` #2, `#281` #2 — clamped EVERY frame!)
        diff_in = np.maximum(1.0 - dop[t], 0.0) * P_tot[t]
        V_rev = np.minimum(alpha_rev * V_rev + beta_rev * diff_in, 0.85 * P_tot[t])

        # 2. Slew-rate-limited active-bed prediction & chorus-safe `p_k_pred` BEFORE residual innovation (`#277–#288`)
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
                # Fast chorus-safe `p_k` prediction when smooth & steady (`#281` #5)
                p_obs_k = np.sum(V6_tot[t][:, bnds], axis=1)
                p_k_now = float(p_obs_k[0] + p_obs_k[1])
                ratio_lr = p_k_now / max(float(st["P_k_prev"]), fl2)
                if (cd_k < 0.22) and (0.75 <= ratio_lr <= 1.35) and (shares_inst.get(k, 0.0) >= 0.50):
                    st["pol6_pred"] = _norm_pol6(0.35 * st["pol6"] + 0.65 * _norm_pol6(p_obs_k))
                else:
                    st["pol6_pred"] = st["pol6"].copy()

                # `#286` #2 & `#287` #3: do NOT freeze `H_k^pred` during initial multi-res Hann attack (`<=4` for `k<60`, `<=2` for `k>=60`)!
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

        # 3. Per-channel `max_c` band-local Bloch-6 residual innovation (`#278–#289`)
        # `#288` #1: trace-rescale `V6_ema[t]` to instantaneous `V6_tot[t]` power on `diff_mask` (zero `61 ms` energy overhang!)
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

        # Precompute current active-parent `(ka, pol_ka, admit_f, dop_ka, disp_ka)` for `F14`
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
            # `#287` #2: anchor `p_mix_peak` with `0.02 * env_hist_500_tot` peak to prevent decaying-tail blowups!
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
                # Update 5-frame residual history rings (`#289` #2)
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
                # `#285` E4: require `len(b_excl) >= 2` (or `b1_k in b_excl` with real `h1` power) before overriding `rho_k`!
                if len(b_excl) >= 2 or ((b1_k in b_excl) and (p_res_h1 >= 0.004 * p_mix_peak)):
                    rho_ex, c_ex = _eval_rho_set(b_excl)
                    if rho_ex > rho_k:
                        rho_k, c_best = rho_ex, c_ex

                # `#289` #5: power-weighted `dop_k` (matching `_key_stats`, NOT unweighted mean!)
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
                        streak_start_rho[k] = rho_prev  # `#289` #2: track `rho` at streak start!
                    diff_rho_streak[k] = diff_rho_streak.get(k, 0) + 1
                else:
                    diff_rho_streak[k] = 0
                prev_rho_key[k] = rho_k

                ok_diff = (dop_k >= 0.85) or ((diff_rho_streak[k] >= 2) and (dop_k >= prev_d - 0.02))
                ok_refrac = (t - last_key_trig_f.get(k, -999) >= 3) and (t - last_key_close_f.get(k, -999) >= 3)
                r3_tot = p_res_tot / max(p_min3_tot, fl2)
                if (rho_k >= tau_req) and ok_diff and ok_refrac:
                    # `#287` #2 & `#289` #4: filter decaying tails BEFORE `res_cand` enters `async_nov`!
                    if _is_decaying_tail_blocked(k, t, tb1_res):
                        continue
                    # `#286` #6b: candidate-local survival (instead of global `frame_db` drop!)
                    if (t + 1 < T):
                        p_h1_now_m = float(V6_tot[t, 0, b1_k] + V6_tot[t, 1, b1_k])
                        p_h1_nxt_m = float(V6_tot[t + 1, 0, b1_k] + V6_tot[t + 1, 1, b1_k])
                        tb1_nxt = 10.0 * math.log10((p_h1_nxt_m + fl2) / (float(V6_bg[t + 1, 0, b1_k] + V6_bg[t + 1, 1, b1_k]) + fl2))
                        if (p_h1_nxt_m < 0.50 * p_h1_now_m) or (tb1_nxt < 6.0):
                            continue
                    pol_res = _norm_pol6(np.sum(dV_pos[:, bnds], axis=1))
                    if in_guard:
                        g_pars = [act_parent_info[ka] for ka in active if bool(bmask_guard[ka][b1_k])]
                        if not _harm_guard_allows(k, t, pol_res, p_res_h1, p_min3_h1, r3_tot, g_pars):
                            continue
                    # `#289` #2: 3-hop ratio `r3 >= 1.8` AND `streak_start_rho < 0.75 * tau_req` (works across `streak == 2`!)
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

        # 4. Joint multi-frame KL-MM `H_k(t)` update & slope-aware offset decoding (`F4` cure, `#277–#289`)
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

                # `#286` #4b: one-shot `h=2..12` pickup-comb adaptation when steady & dominant
                adapt_f = 3 if (k < 60) else 2
                if (not st["w_adapted"]) and (age_admit >= adapt_f) and (shares_act.get(k, 0.0) >= 0.60) and (cd_k < 0.15) and (h_now > fl2):
                    bh12 = key_h12[k]
                    obs_p = (V6_tot[t, 0, bh12] + V6_tot[t, 1, bh12]) / h_now
                    st["w_h"][bh12] = np.maximum(st["w_h"][bh12], np.minimum(obs_p, 2.0 * np.max(st["w_h"][bnds])))
                    sw_new = max(float(np.sum(st["w_h"][bnds])), 1e-30)
                    st["w_h"] /= sw_new
                    st["w_bg"] /= sw_new
                    st["w_adapted"] = True

                # Update `p_k` strictly when `k` dominates `>= 50%` of its bands (`#281` #5)
                p_obs_k = np.sum(V6_tot[t][:, bnds], axis=1)
                p_k_now = float(p_obs_k[0] + p_obs_k[1])
                ratio_lr = p_k_now / max(float(st["P_k_prev"]), fl2)
                st["P_k_prev"] = max(p_k_now, fl2)
                if shares_act.get(k, 0.0) >= 0.50:
                    ap = 0.35 if ((cd_k < 0.22) and (0.75 <= ratio_lr <= 1.35)) else 0.80
                    st["pol6"] = _norm_pol6(ap * st["pol6"] + (1.0 - ap) * _norm_pol6(p_obs_k))

                # `#289` #1: crisp `46 ms` `P_fast` AM history (immune to `350 ms` Hann washout on `MIDI 54` `R0_06`!)
                occ_other_h6 = {b for ko in active if ko != k for b in key_h6[ko]}
                free_b = [b for b in bnds if b not in occ_other_h6]
                am_b = free_b if free_b else (key_h_short[k] if key_h_short[k] else bnds)
                pf_k_now = float(np.sum(P_fast[t, am_b]))
                if (age_admit <= 6) or (cd_k < 0.18):
                    if pf_k_now > float(st["p_fast_max"]):
                        st["p_fast_max"] = pf_k_now
                pf_rel_db = 10.0 * math.log10((pf_k_now + floor_hom) / max(float(st["p_fast_max"]), floor_hom))
                st["p_fast_hist_db"].append((t, pf_rel_db))
                if len(st["p_fast_hist_db"]) > 30:
                    st["p_fast_hist_db"] = st["p_fast_hist_db"][-30:]

                if t <= int(st["onset_f"]) + 1:
                    is_am_map[k] = False
                    continue

                is_am = _detect_am_periodic(st["h_hist_db"], t) or _detect_am_periodic(st["p_fast_hist_db"], t)
                is_am_map[k] = is_am
                hist_map = {tf: v for tf, v in st["h_hist_db"]}
                drop_40 = (h_rel_db - hist_map[t - 2]) if ((t - 2) in hist_map) else 0.0
                drop_60 = (h_rel_db - hist_map[t - 3]) if ((t - 3) in hist_map) else 0.0

                # (a) Crisp damper-clack / step collapse
                if (drop_40 <= -8.0) and (h_rel_db <= -10.0) and ((not is_am) or (h_rel_db <= -16.0)):
                    _close_note(k, t_s, t)
                    just_closed.add(k)
                    continue
                # `#287` #5a: fast `>= 950 Hz` assist summing strictly over `free_sh` (NOT all `b_sh`!)
                b_sh = key_h_short[k]
                if b_sh and (float(st["w_sh_frac"]) >= 0.05) and (not is_am) and (h_rel_db <= -6.0) and (drop_40 <= -2.5) and (t >= 2):
                    occ_other = {b for ko in active if ko != k for b in key_h10[ko]}
                    free_sh = [b for b in b_sh if b not in occ_other]
                    if free_sh:
                        sh_now = float(np.sum(V6_tot[t, 0, free_sh] + V6_tot[t, 1, free_sh]))
                        sh_pre = float(np.sum(V6_tot[t - 2, 0, free_sh] + V6_tot[t - 2, 1, free_sh]))
                        sh_drop = 10.0 * math.log10((sh_now + fl2) / (sh_pre + fl2))
                        if sh_drop <= -10.0:
                            _close_note(k, t_s, t)
                            just_closed.add(k)
                            continue

                # (b) Steep-slope early close (`#277` #4, `#279` #6)
                if (not is_am) and (h_rel_db <= -15.0) and (drop_60 <= -6.0):
                    st["steep_cnt"] += 1
                else:
                    st["steep_cnt"] = 0
                if st["steep_cnt"] >= 2:
                    _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                    just_closed.add(k)
                    continue

                # (c) Standard slow-decay close (`-19 dB`, `3` frames if AM-periodic!)
                if (h_rel_db <= -19.0) or (frame_db[t] < -42.0):
                    st["low_cnt"] += 1
                else:
                    st["low_cnt"] = 0
                if st["low_cnt"] >= (3 if is_am else 2):
                    _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                    just_closed.add(k)
                    continue

                # (d) Reverb-tail collapse: temporal `DoP` drop OR cross-harmonic dispersion jump (`#281` #3 LTI Hall!)
                _, _, _, _, dop_now, _ = _key_stats(t, k)
                dop_on = float(st["dop_on"])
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

                # (e) Free-band TBCR collapse (only when exclusive unoccupied bands exist!)
                if free_b:
                    tb_free = 10.0 * math.log10(max(float(np.sum(P_tot[t, free_b])), 1e-30) / max(float(np.sum(P_bg[t, free_b])), 1e-30))
                    st["tb_low_cnt"] = (st["tb_low_cnt"] + 1) if (tb_free < 2.0) else 0
                    if st["tb_low_cnt"] >= 4:
                        _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02), t)
                        just_closed.add(k)
                        continue
                else:
                    st["tb_low_cnt"] = 0

        # `#287` #5c & `#289` #4: scope `just_closed` clack filter to `res_cand` BEFORE `async_nov` & Step 5!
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

        # `#289` #3: cross-frame harmonic-lead-time deferral (`M1_02` `78,94 @ 0.57` before `66 @ 0.59`!)
        if res_peak_keys:
            pending_sub = {ks for ks in ALL_PITCHES if (ks not in active) and ((diff_rho_streak.get(ks, 0) >= 1) or (ks in (res_cand - res_peak_keys)))}
            res_peak_keys = {
                kr for kr in res_peak_keys
                if not any((ks < kr) and bool(bmask_guard[ks][h1_band[kr]]) for ks in pending_sub)
            }

        # 5A. Compute `is_disc` Pass 1 `async_nov_p1` BEFORE Step 5 restrike (`#284` #2, fixes companion-note splits!)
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

        # 5B. Ordered, gated active-note restrike (`#284` #2, `#285` E2, `#286` #5, `#287` #5b, `#288` #4, `#289` #1)
        just_restruck: Set[int] = set()
        allow_disc_rs = is_disc and (sf_tot[t] >= 0.22)
        allow_local_rs = (not is_disc) and ((t + 1) not in cand_set) and ((t - 1) not in cand_set)  # `#288` #4 + `#26a` `±1`-hop guard around `cand_set`!
        if active and (t > first_act) and (frame_db[t] >= -36.0) and (allow_disc_rs or allow_local_rs):
            recent_admit = {ka for ka, st_a in active.items() if (t - int(st_a["admit_f"])) <= 2}
            entering_all = async_nov_p1 | res_cand | recent_admit
            entering_h14 = {b for ke in entering_all for b in key_h10[ke]}
            # Full-spectrum `46 ms` Hann main-lobe exclusion (`max(45 Hz, 0.025 * f)`) around `entering_h14` (`#287` #5b + `#26a`: catches `980 vs 989 Hz` & `1960 vs 1976 Hz` `h=3/5` bleed!)
            ent_freqs = [float(S3_CENTERS[b]) for b in entering_h14]
            if ent_freqs:
                ef_arr = np.asarray(ent_freqs, dtype=np.float64)
                tol_arr = np.maximum(45.0, 0.025 * ef_arr)
                hit_mask = np.any(np.abs(S3_CENTERS[:, None] - ef_arr[None, :]) <= tol_arr[None, :], axis=1)
                entering_h14.update(int(bi) for bi in np.flatnonzero(hit_mask))
            has_entering = len(entering_all) > 0
            t_cd_hi = min(T, t + 2)
            t_post_r = min(T, t + 4)
            for k in list(active.keys()):
                st = active[k]
                if (t - int(st["onset_f"])) < 6:
                    continue
                is_am_k = is_am_map.get(k, False)
                b1_k = h1_band[k]
                excl_set = set(entering_h14)
                if has_entering:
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
                else:
                    # Strict band-local peak restrike on non-`is_disc` frames (for quiet 3rd-track repeated notes!)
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
                if ok_rs:
                    t_rf = min(T - 1, t + 1)
                    tot_r, hi_r, vl_r, vr_r, dop_r, _ = _key_stats(t_rf, k)
                    pol_inc = _norm_pol6(np.sum(V6_tot[t_rf][:, key_h6[k]], axis=1))
                    if _wallach_echo_veto(k, t_s, tot_r, hi_r, vl_r, vr_r, pol_inc, None, cd_k_r, last_tap, floor_hom, is_active_restrike=True):
                        continue
                    w_h_old = st["w_h"].copy()
                    w_bg_old = st["w_bg"].copy()
                    asp_old = st["aspec"].copy()
                    h_old = max(float(st["H"]), fl2)
                    share_k = float(shares_act.get(k, 1.0))
                    _close_note(k, t_s, t)
                    bnds = key_h6[k]
                    dv_inc = np.maximum(V6_tot[t_rf][:, bnds] - 0.65 * V6_tot[max(0, t - 2)][:, bnds], 0.0)
                    pol_new = _norm_pol6(np.sum(dv_inc, axis=1)) if float(np.sum(dv_inc[0] + dv_inc[1])) > fl2 else pol_inc
                    # `#285` E2 & `#286` #5: initialize restrike `H`/`H_max` from separated share (NOT raw overlapped `tot_r`!)
                    h_sep = max(share_k * tot_r, float(np.sum(dv_inc[0] + dv_inc[1])), h_old, fl2)
                    pf0_r = float(np.sum(P_fast[t_rf, bnds]))
                    active[k] = {
                        "onset_f": t, "admit_f": t, "from_res": False, "w_adapted": True, "onset_s": t_s,
                        "w_h": w_h_old, "w_bg": w_bg_old,
                        "pol6": pol_new, "pol6_pred": pol_new.copy(),
                        "aspec": asp_old,
                        "H": h_sep, "H_max": h_sep, "H_pred": h_sep,
                        "P_k_prev": max(tot_r, fl2),
                        "dop_on": dop_r, "disp_on": _key_dispersion(V6_ema[t_rf], bnds, floor_hom),
                        "w_sh_frac": float(np.sum(w_h_old[key_h_short[k]])) / max(float(np.sum(w_h_old)), 1e-30) if key_h_short[k] else 0.0,
                        "p_fast_max": max(pf0_r, floor_hom),
                        "p_fast_hist_db": [(t, 0.0)],
                        "h_hist_db": [(t, 0.0)],
                        "low_cnt": 0, "steep_cnt": 0, "rev_cnt": 0, "tb_low_cnt": 0,
                    }
                    _record_tap(k, t_s, tot_r, hi_r, vl_r, vr_r, pol_new, w_h_old[bnds])
                    just_restruck.add(k)
                    last_key_trig_f[k] = t
                    last_res_trig_f = t

        # 6. Trigger decision: `is_disc`, `stag_found`, `res_peak_keys`, or close-only `need_checkpoint`
        stag_found: Set[int] = set()
        if (not is_disc) and active and (t > first_act + 1) and (t - last_stag_f >= 3) and (frame_db[t] >= -34.0):
            stag_found = _check_octave_stagger(t, min(T, t + 4), max(0, t - 3), just_closed | just_restruck)
        # `#286` #6a: `2`-hop (`40 ms`) cooldown for non-harmonic pitches (harmonics stay locked `6/4` hops via `admit_f`!)
        has_res_trig = (not is_disc) and bool(res_peak_keys) and ((t - last_res_trig_f) >= 2) and (len(active) < max_poly)
        need_checkpoint = (not is_disc) and (not stag_found) and (not has_res_trig) and bool(active) and ((t - last_solve_f) >= 40) and (frame_db[t] >= -30.0)

        if need_checkpoint:
            ex_ck = _extract_causal_s3a(t, t_s, min(T, t + 10))
            S_ck, _, _ = infer_frame_s3a(
                np.mean(ex_ck["V_mr"], axis=0), np.median(ex_ck["P_raw_db"], axis=0), np.median(ex_ck["TBCR_db"], axis=0),
                ex_ck["f_peak_h1"], cal, max_poly=max_poly, h1_is_peak=ex_ck["h1_is_peak"], mod_band_db=ex_ck["mod_band_db"],
            )
            last_solve_f = t
            for k in list(active.keys()):
                if (k not in S_ck) and (not is_am_map.get(k, False)):
                    h_rel = 10.0 * math.log10((float(active[k]["H"]) + fl2) / max(float(active[k]["H_max"]), fl2))
                    if h_rel <= -12.0:
                        _close_note(k, t_s, t)
                        just_closed.add(k)
            just_closed_prev = just_closed
            continue

        if not (is_disc or stag_found or has_res_trig):
            just_closed_prev = just_closed
            continue

        # 7. Full-mix `S3a` at `is_disc` / `stag_found` (`#285` E1: strict `async_sub_set = set(stag_found)`!)
        async_nov: Set[int] = set(stag_found) | set(async_nov_p1) | set(res_cand)
        async_sub_set: Set[int] = set(stag_found)
        has_new_sust_tonal = bool(stag_found) or bool(async_nov_p1) or bool(res_peak_keys) or bool(just_restruck)
        if stag_found:
            last_stag_f = t
        if is_disc:
            stag_d = _check_octave_stagger(t, t_post_end, t_pre_lo, just_restruck | just_closed)
            if stag_d:
                async_sub_set.update(stag_d)
                async_nov.update(stag_d)
                has_new_sust_tonal = True
                last_stag_f = t
            if res_cand:
                has_new_sust_tonal = True

        if (t > first_act) and (not has_new_sust_tonal):
            just_closed_prev = just_closed
            continue

        ex_loc = _extract_causal_s3a(t, t_s, t_next)
        v6_mix = np.mean(ex_loc["V_mr"], axis=0)
        p_raw_mix = np.median(ex_loc["P_raw_db"], axis=0)
        tb_mix = np.median(ex_loc["TBCR_db"], axis=0)
        p_mix_frame_max = float(np.max(p_raw_mix[:, :4]))
        t_ref_f = min(T - 1, t + 1)

        S_solved: List[int] = []
        fit_loc: Optional[Dict[str, Any]] = None
        if is_disc or stag_found or (t == first_act):
            S_solved, _, fit_loc = infer_frame_s3a(
                v6_mix, p_raw_mix, tb_mix, ex_loc["f_peak_h1"], cal, max_poly=max_poly,
                h1_is_peak=ex_loc["h1_is_peak"], mod_band_db=ex_loc["mod_band_db"],
                async_novelty=(async_nov if (t > first_act) else None),
                async_sub_witness=(async_sub_set if (t > first_act) else None),
            )
            last_solve_f = t
            last_res_trig_f = t  # `#284` #1 / `#285` E1: cooldown after full-mix solve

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
                tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_ref_f, k_new)
                rev_n = 2.0 * float(np.sum(V_rev[key_h6[k_new]]))
                # `#289` #4: removed unreachable dead code `(k_new not in async_nov)`!
                if (t > first_act + 3) and (rev_n > 0.65 * tot_n) and (dop_n < 0.55):
                    continue
                w_try, _, pol_try, _ = _build_note_template(k_new, fit_loc, v6_mix[:, :N_B], cal, key_h6[k_new])
                cd_k_n = float(np.mean(cd_norm[t, key_h6[k_new]]))
                if _wallach_echo_veto(k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]], cd_k_n, last_tap, floor_hom, is_active_restrike=False):
                    continue
                _admit_note(k_new, t, t_ref_f, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)

        # 8. Faithful `(6, 2*N_B)` residual-conditioned `S3a` pass (`#277–#289`)
        rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}
        # `#285` E1 & `#286` #3: strip `k` inside `bmask_guard` of `S_solved` (unless hard opposite-ear `cosLR >= 0.50`!)
        if S_solved and rem_res and (fit_loc is not None):
            s_pol = {ks: _norm_pol6(fit_loc["pol6_by_k"][ks]) for ks in S_solved if ks in fit_loc.get("pol6_by_k", {})}
            keep_rr: Set[int] = set()
            for kr in rem_res:
                b1_kr = h1_band[kr]
                pr = res_pol_map.get(kr, np.full(6, 0.5))
                blocked_s = False
                for ks in S_solved:
                    if bool(bmask_guard[ks][b1_kr]) and ((ks not in s_pol) or (_cos_dist(pr[:2], s_pol[ks][:2]) < 0.50)):
                        blocked_s = True
                        break
                if not blocked_s:
                    keep_rr.add(kr)
            rem_res = keep_rr

        # `#288` #3 & `#285` E4: gate Step 8 entry itself on falling `cd`-only release frames & all-decaying tails!
        falling_cd_only = (sf_tot[t] < 0.12) and (t >= 2) and (frame_db[t] < frame_db[t - 2] - 2.0)
        all_decaying = bool(active) and (t >= 4) and (frame_db[t] < frame_db[t - 4] - 2.0) and all(
            10.0 * math.log10((float(st["H"]) + fl2) / max(float(st["H_max"]), fl2)) <= -10.0 for st in active.values()
        )
        if rem_res and (falling_cd_only or all_decaying):
            rem_res = {kr for kr in rem_res if (_local_fast_jump_db(kr, t) >= 3.0) and (res_tb1_map.get(kr, 0.0) >= 12.0)}

        # Also apply `#289` #3 cross-frame deferral to `rem_res`
        if rem_res:
            pend_s8 = {ks for ks in ALL_PITCHES if (ks not in active) and (ks not in rem_res) and (diff_rho_streak.get(ks, 0) >= 1)}
            rem_res = {kr for kr in rem_res if not any((ks < kr) and bool(bmask_guard[ks][h1_band[kr]]) for ks in pend_s8)}

        if active and rem_res and (len(active) < max_poly) and (has_res_trig or is_disc):
            # `#285` E3: mark `last_key_trig_f` for ALL evaluated `rem_res` candidates (including rejected ones!)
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
                # `#285` E1: pass `async_sub_witness=None` (active bed already subtracted!)
                S_res, _, fit_res = infer_frame_s3a(
                    v6_res, p_raw_res, tb_res, ex_loc["f_peak_h1"], cal, max_poly=max(1, max_poly - len(active)),
                    h1_is_peak=ex_loc["h1_is_peak"], mod_band_db=ex_loc["mod_band_db"],
                    async_novelty=rem_res,
                    async_sub_witness=None,
                )
                last_res_trig_f = t
                last_solve_f = t
                if fit_res is not None:
                    # `#285` E3 & `#286` #3: build `parent_pool` covering `active | S_solved | accepted_res` (age 0 for `S_solved | accepted_res`)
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
                            g_pars,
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
                        if _wallach_echo_veto(k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r], cd_k_r, last_tap, floor_hom, is_active_restrike=False):
                            continue
                        _admit_note(
                            k_r, t, t_ref_f, fit_res, v6_res_h, len(S_res),
                            False, use_res_snap=True,
                            dV_pos_t=dV_pos, best_ch=res_best_ch.get(k_r, 0),
                        )
                        accepted_res.add(k_r)
                        _, _, _, _, dr_k, _ = _key_stats(t, k_r)
                        parent_pool[k_r] = (k_r, pol_r, t, dr_k, _key_dispersion(V6_ema[t], bnds_r, floor_hom))

        just_closed_prev = just_closed

    # Close all still-active notes cleanly at track end
    for k in list(active.keys()):
        _close_note(k, dur_s, T - 1)

    # Strictly reuse untouched `assign_tracks_s3b` (`F1` parked for `G02-S2`!)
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
    return tracked, grid_100


# =============================================================================
# 4. MANDATORY `24/24` `--selftest` (`20/20` `B1` + `4` `G02-S1`, ZERO REAL AUDIO!)
# =============================================================================
def _synth_tone(
    sr: int,
    dur_s: float,
    pitch: int,
    t_on: float,
    t_off: float,
    gain: float,
    pan_l: float,
    pan_r: float,
    n_harm: int = 8,
    rolloff: float = 1.15,
    atk_s: float = 0.012,
    rel_s: float = 0.025,
    phase_seed: int = 0,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = midi_to_hz(pitch)
    rng = np.random.default_rng(phase_seed + pitch * 17)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, n_harm + 1):
        if h * f0 >= 12000.0:
            break
        sig += (1.0 / (float(h) ** rolloff)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0.0, 2.0 * math.pi))
    env = np.zeros(n, dtype=np.float64)
    i0 = max(0, int(round(t_on * sr)))
    i1 = min(n, int(round(t_off * sr)))
    if i1 > i0:
        env[i0:i1] = 1.0
        na = min(max(1, int(round(atk_s * sr))), i1 - i0)
        nr = min(max(1, int(round(rel_s * sr))), i1 - i0)
        env[i0 : i0 + na] = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, na)))
        env[i1 - nr : i1] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, nr)))
    sig = sig * env * (gain * FS_REF * 0.12)
    return np.column_stack([sig * pan_l, sig * pan_r])


def run_selftest() -> None:
    install_blind_guard()
    # Verify B1 SHA lock & extended `general_separator_bank` audit hook
    assert sha256_file(B1_PATH) == B1_EXPECTED_SHA256, "B1 SHA mismatch!"
    for bad in [
        ROOT / "soul-midi-pipeline" / "output" / "general_separator_bank" / "x.wav",
        BRANCH_ROOT / "custodian_private" / "G02" / "x.json",
        ROOT / "agent-sound-search" / "gt_benchmark" / "external_eval" / "x.txt",
    ]:
        blocked = False
        try:
            open(bad, "rb")
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = False
        assert blocked, f"Audit guard FAILED on {bad}"
    print("[g02_s1 selftest] #0 Frozen B1 SHA + general_separator_bank/custodian_private audit guard PASS.", flush=True)

    # Delegate & verify all 20/20 untouched B1 invariants first!
    _B1.run_selftest()
    print("[g02_s1 selftest] #1..#20 Delegated untouched B1 invariants PASS.", flush=True)

    sr = 48000
    bank = MultiResParsevalBankS3(sr)
    cal = calibrate_s3_zero_shot(bank)

    # #21: 3-track binaural `-12 dB` Right-panned residual unmasking under loud Left-panned 2-note pad
    dur21 = 2.4
    w21 = (
        _synth_tone(sr, dur21, 48, 0.0, 2.2, 1.0, 1.0, 0.0, n_harm=10, rolloff=1.0, phase_seed=1)
        + _synth_tone(sr, dur21, 55, 0.0, 2.2, 0.9, 1.0, 0.0, n_harm=10, rolloff=1.1, phase_seed=2)
        + _synth_tone(sr, dur21, 64, 0.70, 1.25, 0.251, 0.0, 1.0, n_harm=8, rolloff=1.0, phase_seed=3)  # -12 dB Right
        + _synth_tone(sr, dur21, 69, 1.45, 2.00, 0.251, 0.0, 1.0, n_harm=8, rolloff=1.0, phase_seed=4)  # -12 dB Right
    )
    ev21, _ = track_notes_g02s1(w21, bank, cal)
    hit64 = any(e["pitch_midi"] == 64 and abs(e["onset_s"] - 0.70) <= 0.06 for e in ev21)
    hit69 = any(e["pitch_midi"] == 69 and abs(e["onset_s"] - 1.45) <= 0.06 for e in ev21)
    assert hit64 and hit69 and len(ev21) <= 5, f"#21 Binaural -12 dB unmasking FAILED: {ev21}"
    print(f"[g02_s1 selftest] #21 3-track binaural -12 dB residual unmasking PASS ({len(ev21)} ev: 64 & 69 recovered).", flush=True)

    # #22: (a) 2-track modulating chorused bed 0 FP + (b) `72%` `5 Hz` tremolo `1/1` (both unipolar & bipolar!)
    dur22 = 2.0
    n22 = int(dur22 * sr)
    t22 = np.arange(n22, dtype=np.float64) / float(sr)
    dl = 0.0020 + 0.0014 * np.sin(2.0 * math.pi * 1.2 * t22)
    dr = 0.0020 - 0.0014 * np.sin(2.0 * math.pi * 1.2 * t22 + 0.9)
    ch_w = np.zeros((n22, 2), dtype=np.float64)
    for pitch in (48, 55):
        f0 = midi_to_hz(pitch)
        for h in range(1, 10):
            amp = 1.0 / (float(h) ** 1.2)
            ch_w[:, 0] += amp * (0.65 * np.sin(2 * math.pi * h * f0 * t22) + 0.55 * np.sin(2 * math.pi * h * f0 * (t22 - dl)))
            ch_w[:, 1] += amp * (0.65 * np.sin(2 * math.pi * h * f0 * t22) + 0.55 * np.sin(2 * math.pi * h * f0 * (t22 - dr)))
    env22 = np.ones(n22, dtype=np.float64)
    env22[: int(0.02 * sr)] = np.linspace(0.0, 1.0, int(0.02 * sr))
    env22[int(1.85 * sr) :] = np.linspace(1.0, 0.0, n22 - int(1.85 * sr))
    ch_w *= env22[:, None] * (FS_REF * 0.10)
    ev22_ch, _ = track_notes_g02s1(ch_w, bank, cal)
    p22_ch = sorted({e["pitch_midi"] for e in ev22_ch})
    assert p22_ch == [48, 55] and len(ev22_ch) == 2, f"#22a Chorus bed FP FAILED: {ev22_ch}"

    base_tr = _synth_tone(sr, 2.0, 60, 0.0, 1.85, 1.0, 1.0, 1.0, n_harm=8, rolloff=1.1, phase_seed=11)
    tr_uni = base_tr * (1.0 - 0.36 * (1.0 + np.cos(2.0 * math.pi * 5.0 * t22)))[:, None]
    ev22_uni, _ = track_notes_g02s1(tr_uni, bank, cal)
    assert len(ev22_uni) == 1 and ev22_uni[0]["pitch_midi"] == 60, f"#22b Unipolar 72% tremolo FAILED: {ev22_uni}"
    tr_bi = base_tr * np.clip(1.0 - 0.52 * np.cos(2.0 * math.pi * 5.0 * t22), 0.20, 1.60)[:, None]
    ev22_bi, _ = track_notes_g02s1(tr_bi, bank, cal)
    assert len(ev22_bi) == 1 and ev22_bi[0]["pitch_midi"] == 60, f"#22c Deep AM tremolo FAILED: {ev22_bi}"
    print("[g02_s1 selftest] #22 Chorus bed 0 FP + 5 Hz tremolo 1/1 (unipolar & deep AM) PASS.", flush=True)

    # #23: Short note releasing under louder pad + non-octave quiet hold survival
    dur23 = 2.0
    w23_a = (
        _synth_tone(sr, dur23, 48, 0.0, 1.85, 1.0, 0.9, 0.9, n_harm=10, rolloff=1.0, phase_seed=21)
        + _synth_tone(sr, dur23, 64, 0.0, 0.65, 0.75, 0.7, 1.0, n_harm=8, rolloff=1.0, rel_s=0.020, phase_seed=22)
    )
    ev23_a, _ = track_notes_g02s1(w23_a, bank, cal)
    e64 = [e for e in ev23_a if e["pitch_midi"] == 64]
    e48 = [e for e in ev23_a if e["pitch_midi"] == 48]
    assert len(e64) == 1 and abs(e64[0]["offset_s"] - 0.65) <= 0.13, f"#23a Short release under pad FAILED: {ev23_a}"
    assert len(e48) == 1 and e48[0]["offset_s"] >= 1.70, f"#23a Pad hold FAILED: {ev23_a}"

    # Non-octave quiet hold survival (quiet 55 held 0..1.85 while loud 64 releases at 0.65)
    w23_b = (
        _synth_tone(sr, dur23, 55, 0.0, 1.85, 0.35, 0.9, 0.9, n_harm=8, rolloff=1.1, phase_seed=23)
        + _synth_tone(sr, dur23, 64, 0.0, 0.65, 1.0, 0.9, 0.9, n_harm=8, rolloff=1.0, rel_s=0.020, phase_seed=24)
    )
    ev23_b, _ = track_notes_g02s1(w23_b, bank, cal)
    e55 = [e for e in ev23_b if e["pitch_midi"] == 55]
    assert len(e55) == 1 and e55[0]["offset_s"] >= 1.65, f"#23b Quiet non-octave hold chopped FAILED: {ev23_b}"
    print(f"[g02_s1 selftest] #23 Short-release under pad (off={e64[0]['offset_s']:.3f}s) + quiet hold survival PASS.", flush=True)

    # #24: Ping-pong L->R slapback veto (`1/1`) vs fresh independent-phase restrike (`3/3`) + exact `0.5x/2.0x` scale invariance
    dur24 = 2.0
    w_pp = (
        _synth_tone(sr, dur24, 60, 0.0, 0.45, 1.0, 1.0, 0.0, n_harm=8, rolloff=1.0, phase_seed=31)
        + _synth_tone(sr, dur24, 60, 0.36, 0.81, 0.50, 0.0, 1.0, n_harm=8, rolloff=1.25, phase_seed=31)  # -6 dB R echo
        + _synth_tone(sr, dur24, 60, 0.72, 1.17, 0.25, 1.0, 0.0, n_harm=8, rolloff=1.45, phase_seed=31)  # -12 dB L echo
    )
    ev24_pp, _ = track_notes_g02s1(w_pp, bank, cal)
    assert len(ev24_pp) == 1 and ev24_pp[0]["pitch_midi"] == 60, f"#24a Ping-pong veto FAILED: {ev24_pp}"

    w_rs = (
        _synth_tone(sr, dur24, 60, 0.0, 0.25, 1.0, 0.9, 0.9, n_harm=8, rolloff=1.0, phase_seed=41)
        + _synth_tone(sr, dur24, 60, 0.28, 0.53, 0.85, 0.9, 0.9, n_harm=8, rolloff=1.0, phase_seed=42)
        + _synth_tone(sr, dur24, 60, 0.56, 0.85, 0.90, 0.9, 0.9, n_harm=8, rolloff=1.0, phase_seed=43)
    )
    ev24_rs, _ = track_notes_g02s1(w_rs, bank, cal)
    assert len(ev24_rs) == 3, f"#24b Fresh 3/3 restrike FAILED: {ev24_rs}"

    ev_lo, _ = track_notes_g02s1(w21 * 0.5, bank, cal)
    ev_hi, _ = track_notes_g02s1(w21 * 2.0, bank, cal)
    assert ev_lo == ev_hi, f"#24c Exact 0.5x/2.0x scale invariance FAILED:\n  lo={ev_lo}\n  hi={ev_hi}"
    print("[g02_s1 selftest] #24 Ping-pong veto (1/1) + fresh restrike (3/3) + exact 0.5x/2.0x invariance PASS.", flush=True)

    # #25: Post-onset `t+1` bright sawtooth / stereo-phaser `0` phantom overtones + decaying `_detect_am_periodic` + trace-rescaled `V6_ema`
    assert _detect_am_periodic([(i, v) for i, v in enumerate([0, -3, -8, -12, -8, -5.5, -9, -15.7])], 7), "#25a Decaying AM detector FAILED!"
    assert _detect_am_periodic([(i, v) for i, v in enumerate([0, -1, -5, -11, -6, -11, -6, -11, -6])], 8), "#25b Sustained AM detector FAILED!"
    # Low-register bright sawtooth (E2=40, `350 ms` Hann rise vs `46 ms` upper harmonics) -> strictly 1 event!
    w25_saw = _synth_tone(sr, 1.5, 40, 0.10, 1.10, 1.0, 0.9, 0.9, n_harm=20, rolloff=0.75, atk_s=0.008, phase_seed=51)
    ev25_saw, _ = track_notes_g02s1(w25_saw, bank, cal)
    assert len(ev25_saw) == 1 and ev25_saw[0]["pitch_midi"] == 40, f"#25c Bright low saw t+1 overtone cascade FAILED: {ev25_saw}"
    # Stereo-phaser-like per-harmonic L/R phase rotation (`F#2=42`, `#287` #1) -> strictly 1 event!
    n25 = int(1.5 * sr)
    t25 = np.arange(n25, dtype=np.float64) / float(sr)
    f42 = midi_to_hz(42)
    ph_w = np.zeros((n25, 2), dtype=np.float64)
    for h in range(1, 16):
        amp = 1.0 / (float(h) ** 0.95)
        dphi = 1.1 * h + 0.5 * np.sin(2.0 * math.pi * 0.6 * t25 + 0.4 * h)
        ph_w[:, 0] += amp * np.sin(2.0 * math.pi * h * f42 * t25)
        ph_w[:, 1] += amp * np.sin(2.0 * math.pi * h * f42 * t25 + dphi)
    env25 = np.zeros(n25, dtype=np.float64)
    i0, i1 = int(0.10 * sr), int(1.10 * sr)
    env25[i0:i1] = 1.0
    env25[i0 : i0 + 480] = np.linspace(0.0, 1.0, 480)
    env25[i1 - 960 : i1] = np.linspace(1.0, 0.0, 960)
    ph_w *= env25[:, None] * (FS_REF * 0.10)
    ev25_ph, _ = track_notes_g02s1(ph_w, bank, cal)
    assert len(ev25_ph) == 1 and ev25_ph[0]["pitch_midi"] == 42, f"#25d Phaser overtone cascade FAILED: {ev25_ph}"
    print("[g02_s1 selftest] #25 Decaying AM + bright E2 saw (1/1) + stereo phaser F#2 (1/1) PASS.", flush=True)

    # #26: Sustained dyad + entering 3rd note `0` companion-note split + `0.80 s` long-note `200 ms` delay tap Wallach veto
    w26_a = (
        _synth_tone(sr, 2.2, 48, 0.10, 1.95, 1.0, 0.9, 0.9, n_harm=10, rolloff=1.0, phase_seed=61)
        + _synth_tone(sr, 2.2, 55, 0.10, 1.95, 0.9, 0.9, 0.9, n_harm=10, rolloff=1.0, phase_seed=62)
        + _synth_tone(sr, 2.2, 60, 0.55, 0.85, 0.85, 0.9, 0.9, n_harm=8, rolloff=1.0, phase_seed=63)
        + _synth_tone(sr, 2.2, 64, 1.15, 1.45, 0.85, 0.9, 0.9, n_harm=8, rolloff=1.0, phase_seed=64)
    )
    ev26_a, _ = track_notes_g02s1(w26_a, bank, cal)
    c48 = sum(1 for e in ev26_a if e["pitch_midi"] == 48)
    c55 = sum(1 for e in ev26_a if e["pitch_midi"] == 55)
    assert c48 == 1 and c55 == 1, f"#26a Companion-note restrike split FAILED (48:{c48}, 55:{c55}): {ev26_a}"
    # Long `0.80 s` note (`> 0.62 s`!) followed by a darker `200 ms` echo tap after offset (`#288` #2)
    lt_test = {60: {"t_s": 0.0, "t_off_s": 0.80, "tot": 1.0, "hi_ratio": 0.30, "pol6": np.array([0.5, 0.5, 1.0, 0.0, 0.5, 0.5]), "orig_ch": 0, "orig_lr": (0.5, 0.5), "w_h6": None}}
    assert _wallach_echo_veto(60, 1.00, 0.45, 0.08, 0.225, 0.225, np.array([0.5, 0.5, 1.0, 0.0, 0.5, 0.5]), None, 0.10, lt_test, 1e-6, is_active_restrike=False), "#26b Long-note t_off_s Wallach veto FAILED!"
    assert not _wallach_echo_veto(60, 1.00, 0.95, 0.32, 0.475, 0.475, np.array([0.5, 0.5, 1.0, 0.0, 0.5, 0.5]), None, 0.65, lt_test, 1e-6, is_active_restrike=False), "#26c Fresh loud restrike falsely vetoed!"
    print("[g02_s1 selftest] #26 Zero companion-note splits (48:1, 55:1) + long-note Wallach t_off_s veto PASS.", flush=True)
    print("ALL 26/26 SELFTESTS PASS", flush=True)


def main() -> int:
    install_blind_guard()
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return 0
    print(f"g02_s1_observer ready (frozen B1 SHA={B1_EXPECTED_SHA256[:12]}). Use --selftest or eval_g02_dev.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
