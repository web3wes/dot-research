#!/usr/bin/env python3
"""`G06-S2` Track B Bounded Single-Factor `S1R-RC` Carry-Forward Gates (`R71-Branch-G`, CPU-Only).

Implements certified byte-frozen `G06_S2_PROTOCOL.md v1.1` (SHA-256 `c0ffa485...`, section 3)
and Director Entry 092 (`D-E092-2`, `E92-G4`, `E92-G8`):
- Zero edits to any frozen module (`g01_s3_observer.py`, `g06_s1_frontend.py`,
  `g06_s1_solvers.py`, `g06_s1r_frontend.py`, `g06_s1r_solvers.py`).
- Strictly `<= 3` single-factor candidate arms (`S2-RC1`, `S2-RC2`, `S2-RC3`) plus open-loop
  baseline `S2-OL0` (frozen `S1R-0`) and reference comparator `S2-RC-REF` (frozen `S1R-RC`,
  `[REF-ONLY]`). Zero new numeric constants.
- `_frame_stft_batch_keep`: verbatim mirror of `g01_s3_observer.py:L283-L338` executing
  `np.fft.rfft` once per `(probe, rname)` (zero extra FFTs), keeping `[:, :nb_keep]` up to
  `ceil(13500.0 / df_r) + 16` and feeding `[:, :b1_bank.nbins[rname]]` into `S3SCMMatchedBank`'s
  exact pass (`0.0` `max_abs_diff`).
- `S2-RC1`: matched-window `L_match = max(L_lo, L_k)` cross-band Stokes comparison via sparse
  `(lo, hi)` spans algebraically identical to `g06_s1r_frontend._build_sub_a0_masks` using
  integer sample count `L_r = int(b1_bank.specs[r_lo][0])` (`E92-G4`), populating full `(97, 9)`
  scratch arrays at true `ki = key_midi - 12`, raw unsubtracted tensor (`skip_h1 = False` for
  `R_lo_m`, `skip_h1 = ((k - 12) in sel_s0_set)` for `R_k_m`), and `7`-arg `sv._stokes_dist_itd`.
- `S2-RC2`: unconditional `HIGH_HARM` `P_tot[ki, 0] < 0.10 * _p_env4(P_tot, valid, lo_ki)` veto.
- `S2-RC3`: pure spatial `ds < 0.22` veto on `HIGH_HARM` `h = 10..16` (intentionally non-nested:
  drops both `P/e4 < 0.10` and `d_ild < 0.14`).
- Non-promoted diagnostics: per-key boolean veto masks `(v_ref, v_rc1, v_rc2, v_rc3)` for
  logical-`OR` veto unions (`rc1_or_rc2`, `rc1_or_rc3`, `rc2_or_rc3`, `rc1_or_rc2_or_rc3`;
  `v_rc3` uses raw `ds` strictly per `v1.1:L133` & `E92-G8`), `E91-G7` `k < 21` `bypass_off`
  survival list (Step `(a)+(b)` applied to `k < 21`), and `g01_sc_escape_trace` records.
- Pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs (`np.matmul`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88
N_HARM_MAX = 9
F_MAX_HZ = 12800.0
KEEP_MAX_HZ = 13500.0

ALL_TRACK_B_ARMS: Tuple[str, ...] = (
    "S2-OL0",
    "S2-RC-REF",
    "S2-RC1",
    "S2-RC2",
    "S2-RC3",
)
CAND_TRACK_B_ARMS: Tuple[str, ...] = (
    "S2-RC1",
    "S2-RC2",
    "S2-RC3",
)
RES_ORDER: Tuple[str, ...] = ("sub", "low", "mid", "short")
RC_MODES: Tuple[str, ...] = ("ref", "rc1", "rc2", "rc3")
MODE_TO_ARM: Dict[str, str] = {
    "ref": "S2-RC-REF",
    "rc1": "S2-RC1",
    "rc2": "S2-RC2",
    "rc3": "S2-RC3",
}


def native_res_for_hz(f0_hz: float) -> str:
    """Exact `S3` native fundamental resolution (`g06_s1r_frontend.py:L207`)."""
    f0 = float(f0_hz)
    if f0 < 75.0:
        return "sub"
    if f0 < 260.0:
        return "low"
    if f0 < 950.0:
        return "mid"
    return "short"


def frame_stft_batch_keep(
    b1_bank: Any,
    wav: np.ndarray,
    centers: np.ndarray,
    rname: str,
    win_bounds: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Single-pass mirror of `g01_s3_observer.py:L283-L338` keeping bins up to `13.5 kHz + 16`."""
    L_nom, nfft = b1_bank.specs[rname]
    L_nom = int(L_nom)
    nfft = int(nfft)
    nb_orig = int(b1_bank.nbins[rname])
    df_r = float(b1_bank.dfs[rname])
    nb_keep = min(nfft // 2 + 1, int(math.ceil(KEEP_MAX_HZ / df_r)) + 16)
    if nb_keep < nb_orig:
        nb_keep = nb_orig

    use_wb = False
    if (win_bounds is not None) and (rname in ("short", "mid")):
        s_lo, s_hi = int(win_bounds[0]), int(win_bounds[1])
        min_len = int(0.120 * b1_bank.sr) if rname == "mid" else int(0.046 * b1_bank.sr)
        if (s_hi - s_lo) >= min_len:
            use_wb = True
            L_eff = min(L_nom, s_hi - s_lo)
        else:
            L_eff = L_nom
    else:
        L_eff = L_nom

    if L_eff == L_nom:
        w = b1_bank.wins[rname]
        scale = float(b1_bank.scales[rname])
    else:
        w = np.hanning(L_eff).astype(np.float64)
        scale = 2.0 / (float(nfft) * max(float(np.sum(w * w)), 1e-30))

    half = L_eff // 2
    if use_wb:
        seg_wav = wav[max(0, s_lo) : min(len(wav), s_hi)]
        n_seg = len(seg_wav)
        if n_seg < L_eff:
            xp = np.pad(seg_wav, ((0, L_eff - n_seg), (0, 0)), mode="constant")
            loc_c = np.full(len(centers), half, dtype=np.int64)
        else:
            xp = seg_wav
            loc_c = np.clip(centers - max(0, s_lo), half, n_seg - (L_eff - half))
        seg_l = np.empty((len(centers), L_eff), dtype=np.float64)
        seg_r = np.empty((len(centers), L_eff), dtype=np.float64)
        for ti, c in enumerate(loc_c):
            st = int(c) - half
            seg_l[ti] = xp[st : st + L_eff, 0] * w
            seg_r[ti] = xp[st : st + L_eff, 1] * w
    else:
        xp = np.pad(wav, ((half, L_eff - half), (0, 0)), mode="constant")
        seg_l = np.empty((len(centers), L_eff), dtype=np.float64)
        seg_r = np.empty((len(centers), L_eff), dtype=np.float64)
        for ti, c in enumerate(centers):
            st = int(c)
            seg_l[ti] = xp[st : st + L_eff, 0] * w
            seg_r[ti] = xp[st : st + L_eff, 1] * w

    zl_keep = np.fft.rfft(seg_l, n=nfft, axis=1)[:, :nb_keep]
    zr_keep = np.fft.rfft(seg_r, n=nfft, axis=1)[:, :nb_keep]
    return zl_keep, zr_keep, scale


def extract_cluster_both_keep(
    s3_bank: Any,
    fr_mod: Any,
    wav: np.ndarray,
    centers_samp: np.ndarray,
    p_ref: float,
    win_bounds: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]:
    """Single-pass extraction mirroring `S3SCMMatchedBank.extract_cluster_both` (`0` extra FFTs).

    Returns `(ex_s3, f3_frame, v6_s3_raw, keep_stft)` where `ex_s3`, `f3_frame`, `v6_s3_raw` match
    frozen `s3_bank.extract_cluster_both` with `0.0` `max_abs_diff`.
    """
    centers = np.asarray(centers_samp, dtype=np.int64)
    M = int(len(centers))
    n_b = int(s3_bank.n_b)
    b1_bank = s3_bank.b1_bank
    b1_mod = s3_bank.b1_mod
    v_mr = np.zeros((M, 6, 2 * n_b), dtype=np.float64)
    v_sub9 = np.zeros((M, 6, 2 * s3_bank.n_sub9), dtype=np.float64)
    p_tot_by_res: Dict[str, np.ndarray] = {}
    keep_stft: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    if p_ref > 0.0 and M > 0 and len(wav) > 0:
        for rname in RES_ORDER:
            zl_k, zr_k, sc = frame_stft_batch_keep(b1_bank, wav, centers, rname, win_bounds=win_bounds)
            keep_stft[rname] = (zl_k, zr_k, sc)
            nb = int(b1_bank.nbins[rname])
            zl = zl_k[:, :nb]
            zr = zr_k[:, :nb]
            p6 = b1_mod._bloch6_from_z(zl, zr, sc)
            p_tot_by_res[rname] = np.mean(p6[0] + p6[1], axis=0)
            idx = b1_bank.res_idx[rname]
            mh_t = b1_bank.Mh[rname].T
            mb_t = b1_bank.Mb[rname].T
            for ch in range(6):
                v_mr[:, ch, idx] = np.matmul(p6[ch], mh_t)
                v_mr[:, ch, n_b + idx] = np.matmul(p6[ch], mb_t)
            if rname == "sub":
                mh9_t = s3_bank.mh_sub9.T
                mb9_t = s3_bank.mb_sub9.T
                for ch in range(6):
                    v_sub9[:, ch, : s3_bank.n_sub9] = np.matmul(p6[ch], mh9_t)
                    v_sub9[:, ch, s3_bank.n_sub9 :] = np.matmul(p6[ch], mb9_t)
    else:
        for rname in RES_ORDER:
            p_tot_by_res[rname] = np.zeros(int(b1_bank.nbins[rname]), dtype=np.float64)

    tot_h = v_mr[:, 0, :n_b] + v_mr[:, 1, :n_b]
    tot_b = v_mr[:, 0, n_b:] + v_mr[:, 1, n_b:]
    tot_h9 = v_sub9[:, 0, : s3_bank.n_sub9] + v_sub9[:, 1, : s3_bank.n_sub9]

    p_raw_db = np.full((M, N_KEYS_88, 12), -200.0, dtype=np.float64)
    tbcr_db = np.full((M, N_KEYS_88, 12), -20.0, dtype=np.float64)
    if M > 0:
        ph_all = tot_h[:, s3_bank.khb_idx]
        pb_all = tot_b[:, s3_bank.khb_idx]
        denom_fs = 2.0 * float(s3_bank.fs_ref) * float(s3_bank.fs_ref)
        pr_val = 10.0 * np.log10(np.maximum(ph_all, 1e-30) / denom_fs)
        tb_val = 10.0 * np.log10(np.maximum(ph_all, 1e-30) / np.maximum(pb_all, 1e-30))
        p_raw_db[:, s3_bank.khb_valid] = pr_val[:, s3_bank.khb_valid]
        tbcr_db[:, s3_bank.khb_valid] = tb_val[:, s3_bank.khb_valid]

    f_peak_h1 = np.zeros(N_KEYS_88, dtype=np.float64)
    h1_is_peak = np.ones(N_KEYS_88, dtype=bool)
    for ki, (rn, df, lo, hi, f0) in enumerate(s3_bank.h1_88_meta):
        if hi <= lo:
            f_peak_h1[ki] = f0
            continue
        sp = p_tot_by_res[rn]
        pk_rel = int(np.argmax(sp[lo : hi + 1]))
        bi = lo + pk_rel
        h1_is_peak[ki] = (
            (0 < pk_rel < (hi - lo))
            and (float(sp[bi]) > float(sp[bi - 1]))
            and (float(sp[bi]) > float(sp[bi + 1]))
        )
        y0 = math.log(max(float(sp[bi - 1]), 1e-30))
        y1 = math.log(max(float(sp[bi]), 1e-30))
        y2 = math.log(max(float(sp[bi + 1]), 1e-30))
        denom = y0 - 2.0 * y1 + y2
        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
        f_peak_h1[ki] = (float(bi) + delta) * df

    if M >= 3:
        fl_m = max(float(np.mean(tot_h)) * 1e-5, 1e-30)
        mod_band_db = np.std(10.0 * np.log10(tot_h + fl_m), axis=0)
    else:
        mod_band_db = np.zeros(n_b, dtype=np.float64)

    is_pk_slot = np.zeros(s3_bank.n_kh, dtype=bool)
    if p_ref > 0.0 and M > 0:
        for rname in RES_ORDER:
            sp = p_tot_by_res[rname]
            nb_m1 = len(sp) - 1
            idx = b1_bank.res_idx[rname]
            lo_arr, hi_arr = s3_bank.mh_bounds[rname]
            for loc_i, gi in enumerate(idx):
                lo = int(lo_arr[loc_i])
                hi = int(hi_arr[loc_i])
                if hi <= lo:
                    continue
                pk_rel = int(np.argmax(sp[lo : hi + 1]))
                bi = lo + pk_rel
                if 0 < pk_rel < (hi - lo) and 0 < bi < nb_m1:
                    is_pk_slot[int(gi)] = (float(sp[bi]) > float(sp[bi - 1])) and (float(sp[bi]) > float(sp[bi + 1]))
        sp_sub = p_tot_by_res["sub"]
        nb_sm1 = len(sp_sub) - 1
        for s_i in range(s3_bank.n_sub9):
            lo = int(s3_bank.sub9_lo[s_i])
            hi = int(s3_bank.sub9_hi[s_i])
            if hi <= lo:
                continue
            pk_rel = int(np.argmax(sp_sub[lo : hi + 1]))
            bi = lo + pk_rel
            if 0 < pk_rel < (hi - lo) and 0 < bi < nb_sm1:
                is_pk_slot[n_b + s_i] = (float(sp_sub[bi]) > float(sp_sub[bi - 1])) and (float(sp_sub[bi]) > float(sp_sub[bi + 1]))

    if M > 0:
        v6_s3_raw = np.mean(v_mr, axis=0)
        v6_s9_mean = np.mean(v_sub9, axis=0)
    else:
        v6_s3_raw = np.zeros((6, 2 * n_b), dtype=np.float64)
        v6_s9_mean = np.zeros((6, 2 * s3_bank.n_sub9), dtype=np.float64)

    c_ll_s3, c_rr_s3, c_lr_s3 = fr_mod.bloch6_to_cov(v6_s3_raw[:, :n_b])
    b_ll_s3, b_rr_s3, b_lr_s3 = fr_mod.bloch6_to_cov(v6_s3_raw[:, n_b:])
    v6_rt = np.empty_like(v6_s3_raw)
    v6_rt[:, :n_b] = fr_mod.cov_to_bloch6_axis0(c_ll_s3, c_rr_s3, c_lr_s3)
    v6_rt[:, n_b:] = fr_mod.cov_to_bloch6_axis0(b_ll_s3, b_rr_s3, b_lr_s3)

    c_ll_s9, c_rr_s9, c_lr_s9 = fr_mod.bloch6_to_cov(v6_s9_mean[:, : s3_bank.n_sub9])
    b_ll_s9, b_rr_s9, b_lr_s9 = fr_mod.bloch6_to_cov(v6_s9_mean[:, s3_bank.n_sub9 :])

    c_ll_all = np.concatenate([c_ll_s3, c_ll_s9])
    c_rr_all = np.concatenate([c_rr_s3, c_rr_s9])
    c_lr_all = np.concatenate([c_lr_s3, c_lr_s9])
    b_ll_all = np.concatenate([b_ll_s3, b_ll_s9])
    b_rr_all = np.concatenate([b_rr_s3, b_rr_s9])
    b_lr_all = np.concatenate([b_lr_s3, b_lr_s9])

    if M <= 0:
        p_early_all = np.zeros(s3_bank.n_kh, dtype=np.float64)
        p_late_all = np.zeros(s3_bank.n_kh, dtype=np.float64)
    elif M < 2:
        p_early_all = np.concatenate([tot_h[0], tot_h9[0]])
        p_late_all = p_early_all.copy()
    else:
        m_mid = M // 2
        p_early_all = np.concatenate([np.mean(tot_h[:m_mid], axis=0), np.mean(tot_h9[:m_mid], axis=0)])
        p_late_all = np.concatenate([np.mean(tot_h[m_mid:], axis=0), np.mean(tot_h9[m_mid:], axis=0)])

    C_LL = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    C_RR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    C_LR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.complex128)
    B_LL = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    B_RR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    B_LR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.complex128)
    P_early = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    P_late = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
    is_pk_kh = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=bool)
    vi = s3_bank.kh_map[s3_bank.valid_kh]
    C_LL[s3_bank.valid_kh] = c_ll_all[vi]
    C_RR[s3_bank.valid_kh] = c_rr_all[vi]
    C_LR[s3_bank.valid_kh] = c_lr_all[vi]
    B_LL[s3_bank.valid_kh] = b_ll_all[vi]
    B_RR[s3_bank.valid_kh] = b_rr_all[vi]
    B_LR[s3_bank.valid_kh] = b_lr_all[vi]
    P_early[s3_bank.valid_kh] = p_early_all[vi]
    P_late[s3_bank.valid_kh] = p_late_all[vi]
    is_pk_kh[s3_bank.valid_kh] = is_pk_slot[vi]
    if p_ref > 0.0 and M > 0:
        is_pk_kh[9:, 0] = h1_is_peak
    else:
        is_pk_kh[:, :] = False

    snr_kh = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
    snr_kh[s3_bank.valid_kh] = s3_bank.fe_mod.snr_sp_2x2_batch(
        c_ll_all[vi], c_rr_all[vi], c_lr_all[vi],
        b_ll_all[vi], b_rr_all[vi], b_lr_all[vi],
        p_ref=float(p_ref),
    )
    f_pk_h1_97 = s3_bank.f0_97.copy()
    if p_ref > 0.0 and M > 0:
        f_pk_h1_97[9:] = f_peak_h1
        sp_sub = p_tot_by_res["sub"]
        df_sub = float(b1_bank.dfs["sub"])
        for s_i in range(s3_bank.n_sub9):
            lo = int(s3_bank.sub9_lo[s_i])
            hi = int(s3_bank.sub9_hi[s_i])
            if hi <= lo:
                continue
            bi = lo + int(np.argmax(sp_sub[lo : hi + 1]))
            if 0 < bi < len(sp_sub) - 1:
                y0 = math.log(max(float(sp_sub[bi - 1]), 1e-30))
                y1 = math.log(max(float(sp_sub[bi]), 1e-30))
                y2 = math.log(max(float(sp_sub[bi + 1]), 1e-30))
                denom = y0 - 2.0 * y1 + y2
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
                f_pk_h1_97[s_i] = (float(bi) + delta) * df_sub

    P_tot = C_LL + C_RR
    B_tot = B_LL + B_RR
    l1, l2 = s3_bank.fe_mod.eigvals_2x2_herm(C_LL, C_RR, C_LR)
    rho2_kh = np.where((l1 + l2) > 0.0, l2 / np.where((l1 + l2) > 0.0, l1 + l2, 1.0), 0.0)
    t_span = float(centers[-1] - centers[0]) / float(s3_bank.sr) if M >= 2 else 0.0

    ex_s3: Dict[str, Any] = {
        "C_LL": C_LL, "C_RR": C_RR, "C_LR": C_LR,
        "B_LL": B_LL, "B_RR": B_RR, "B_LR": B_LR,
        "P_tot": P_tot, "B_tot": B_tot,
        "P_early": P_early, "P_late": P_late,
        "snr_sp_db": snr_kh, "rho2": rho2_kh,
        "is_pk": is_pk_kh, "L_kh": s3_bank.L_kh.copy(),
        "valid": s3_bank.valid_kh.copy(), "f_pk_h1": f_pk_h1_97,
        "f0_97": s3_bank.f0_97, "f_nyq": s3_bank.f_nyq,
        "p_ref": float(p_ref), "n_frames": max(1, M),
        "t_span": t_span,
    }
    f3_frame: Dict[str, Any] = {
        "v6": v6_rt,
        "p_raw_db": np.median(p_raw_db, axis=0) if M > 0 else np.full((N_KEYS_88, 12), -200.0, dtype=np.float64),
        "tbcr_db": np.median(tbcr_db, axis=0) if M > 0 else np.full((N_KEYS_88, 12), -20.0, dtype=np.float64),
        "f_peak_h1": f_peak_h1,
        "h1_is_peak": h1_is_peak,
        "mod_band_db": mod_band_db,
        "n_frames": max(1, M),
        "t_span": t_span,
    }
    return ex_s3, f3_frame, v6_s3_raw, keep_stft


def _merge_closed_spans(raw_spans: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    if not raw_spans:
        return ()
    ordered = sorted((int(a), int(b)) for a, b in raw_spans if int(b) >= int(a))
    if not ordered:
        return ()
    merged: List[List[int]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + 1:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return tuple((x[0], x[1]) for x in merged)


def sparse_sub_a0_spans(
    fc_hz: float,
    sr: int,
    L_r: int,
    df: float,
    nb: int,
) -> Tuple[int, int, Tuple[Tuple[int, int], ...], float]:
    """Sparse `(lo, hi, bg_spans, bg_scale)` algebraically identical to `_build_sub_a0_masks`.

    NOTE (`E92-G4`): `L_r` MUST be the integer sample count `int(b1_bank.specs[r_lo][0])`,
    matching `g06_s1r_frontend.py:L96, L102` (NOT seconds).
    """
    fc = float(fc_hz)
    L_samp = int(L_r)
    semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
    vib_in_ratio = 2.0 ** (38.0 / 1200.0) - 1.0
    vib_bg_ratio = 2.0 ** (45.0 / 1200.0) - 1.0
    lobe_clear_hz = 1.85 / (float(L_samp) / float(sr))

    semi_gap = fc * semi_ratio
    hw = min(max(df * 1.15, fc * vib_in_ratio), 0.42 * semi_gap)
    lo = max(1, int(math.floor((fc - hw) / df)))
    hi = min(nb - 1, int(math.ceil((fc + hw) / df)))
    if hi < lo:
        hi = lo
    n_h = float(hi - lo + 1)

    bg_in = max(lobe_clear_hz, fc * vib_bg_ratio, 1.35 * hw)
    bg_out = min(bg_in + max(df * 2.5, 0.030 * fc), max(bg_in + df * 2.0, 0.72 * semi_gap))
    b1_lo = max(1, int(math.floor((fc - bg_out) / df)))
    b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / df)))
    b2_lo = min(nb - 2, int(math.ceil((fc + bg_in) / df)))
    b2_hi = min(nb - 1, max(b2_lo, int(math.ceil((fc + bg_out) / df))))

    raw_bg: List[Tuple[int, int]] = []
    if b1_hi >= b1_lo and b1_hi < lo:
        raw_bg.append((b1_lo, b1_hi))
    if b2_hi >= b2_lo and b2_lo > hi:
        raw_bg.append((b2_lo, b2_hi))
    bg_spans = _merge_closed_spans(raw_bg)
    n_bg = sum(b - a + 1 for a, b in bg_spans)
    if n_bg < 2:
        fb_lo = min(nb - 3, max(hi + 2, int(math.ceil((fc + lobe_clear_hz) / df))))
        fb_hi = min(nb - 1, fb_lo + 3)
        raw_bg.append((fb_lo, fb_hi))
        bg_spans = _merge_closed_spans(raw_bg)
        n_bg = sum(b - a + 1 for a, b in bg_spans)
    bg_scale = n_h / max(float(n_bg), 1.0)
    return lo, hi, bg_spans, bg_scale


class MatchedWindowSpanBank:
    """Reusable per-`sr` cache of sparse matched-window harmonic spans (`0` dense `(9, 32769)`)."""

    def __init__(self, s3_bank: Any, fr_mod: Any, fe_mod: Any, sv_mod: Any) -> None:
        self.s3_bank = s3_bank
        self.b1_bank = s3_bank.b1_bank
        self.b1_mod = s3_bank.b1_mod
        self.fr_mod = fr_mod
        self.fe_mod = fe_mod
        self.sv_mod = sv_mod
        self.sr = int(s3_bank.sr)
        self.f0_97 = np.asarray(s3_bank.f0_97, dtype=np.float64)
        self.f_max_hz = float(s3_bank.f_max_hz)
        self._key_spans: Dict[Tuple[str, int, int], List[Tuple[int, int, int, Tuple[Tuple[int, int], ...], float]]] = {}

    def get_key_spans(
        self, r_lo: str, key_midi: int, nb_keep: int,
    ) -> List[Tuple[int, int, int, Tuple[Tuple[int, int], ...], float]]:
        ck = (r_lo, int(key_midi), int(nb_keep))
        hit = self._key_spans.get(ck)
        if hit is not None:
            return hit
        ki = int(key_midi) - MIDI_LO_97
        f0 = float(self.f0_97[ki])
        L_r = int(self.b1_bank.specs[r_lo][0])  # Integer samples (`E92-G4`)
        df_r = float(self.b1_bank.dfs[r_lo])
        out: List[Tuple[int, int, int, Tuple[Tuple[int, int], ...], float]] = []
        for hi_idx in range(N_HARM_MAX):
            fc = float(hi_idx + 1) * f0
            if fc > self.f_max_hz:
                break
            lo, hi, bg_spans, bg_scale = sparse_sub_a0_spans(fc, self.sr, L_r, df_r, int(nb_keep))
            out.append((hi_idx, lo, hi, bg_spans, bg_scale))
        self._key_spans[ck] = out
        return out


class ProbeMatchedExtractor:
    """Per-probe lazy matched-window projector extractor on retained `(ZL_keep, ZR_keep, scale)`."""

    def __init__(
        self,
        span_bank: MatchedWindowSpanBank,
        keep_stft: Mapping[str, Tuple[np.ndarray, np.ndarray, float]],
        p_ref: float,
    ) -> None:
        self.sb = span_bank
        self.keep_stft = keep_stft
        self.p_ref = float(p_ref)
        self._p6_mean: Dict[str, np.ndarray] = {}
        self._sp_tot: Dict[str, np.ndarray] = {}
        self._row_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._proj_cache: Dict[Tuple[str, int, bool], Tuple[float, float, complex, float]] = {}

    def _get_mean_p6(self, r_lo: str) -> Tuple[np.ndarray, np.ndarray]:
        hit = self._p6_mean.get(r_lo)
        if hit is not None:
            return hit, self._sp_tot[r_lo]
        zl_k, zr_k, sc_k = self.keep_stft[r_lo]
        p6 = self.sb.b1_mod._bloch6_from_z(zl_k, zr_k, float(sc_k))
        p6m = np.stack([np.mean(p6[ch], axis=0) for ch in range(6)], axis=0).astype(np.float64, copy=False)
        sp_tot = p6m[0] + p6m[1]
        self._p6_mean[r_lo] = p6m
        self._sp_tot[r_lo] = sp_tot
        return p6m, sp_tot

    def _get_key_arrays_97(
        self, r_lo: str, key_midi: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ck = (r_lo, int(key_midi))
        hit = self._row_cache.get(ck)
        if hit is not None:
            return hit
        p6m, sp_tot = self._get_mean_p6(r_lo)
        nb_keep = int(p6m.shape[1])
        nb_m1 = nb_keep - 1
        spans = self.sb.get_key_spans(r_lo, key_midi, nb_keep)
        ki = int(key_midi) - MIDI_LO_97

        # Full `(97, 9)` scratch arrays populated strictly at true `ki = key_midi - 12` (`v1.1 L126`)
        C_LL = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        C_RR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.float64)
        C_LR = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=np.complex128)
        valid = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=bool)
        is_pk = np.zeros((N_KEYS_97, N_HARM_MAX), dtype=bool)
        snr_db = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)

        if spans and self.p_ref > 0.0:
            n_val = len(spans)
            sig6 = np.zeros((6, n_val), dtype=np.float64)
            bg6 = np.zeros((6, n_val), dtype=np.float64)
            hi_idxs: List[int] = []
            for j, (hi_idx, lo, hi, bg_spans, bg_scale) in enumerate(spans):
                hi_idxs.append(hi_idx)
                sig6[:, j] = np.sum(p6m[:, lo : hi + 1], axis=1)
                if bg_spans:
                    acc = np.zeros(6, dtype=np.float64)
                    for a, b in bg_spans:
                        acc += np.sum(p6m[:, a : b + 1], axis=1)
                    bg6[:, j] = acc * float(bg_scale)
                valid[ki, hi_idx] = True
                if hi > lo:
                    pk_rel = int(np.argmax(sp_tot[lo : hi + 1]))
                    bi = lo + pk_rel
                    if 0 < pk_rel < (hi - lo) and 0 < bi < nb_m1:
                        is_pk[ki, hi_idx] = (float(sp_tot[bi]) > float(sp_tot[bi - 1])) and (float(sp_tot[bi]) > float(sp_tot[bi + 1]))

            c_ll, c_rr, c_lr = self.sb.fr_mod.bloch6_to_cov(sig6)
            b_ll, b_rr, b_lr = self.sb.fr_mod.bloch6_to_cov(bg6)
            snr_v = self.sb.fe_mod.snr_sp_2x2_batch(c_ll, c_rr, c_lr, b_ll, b_rr, b_lr, p_ref=self.p_ref)
            for j, hi_idx in enumerate(hi_idxs):
                C_LL[ki, hi_idx] = float(c_ll[j])
                C_RR[ki, hi_idx] = float(c_rr[j])
                C_LR[ki, hi_idx] = complex(c_lr[j])
                snr_db[ki, hi_idx] = float(snr_v[j])

        pack = (C_LL, C_RR, C_LR, is_pk, valid, snr_db)
        self._row_cache[ck] = pack
        return pack

    def get_projector(
        self, r_lo: str, key_midi: int, skip_h1: bool,
    ) -> Tuple[float, float, complex, float]:
        ck = (r_lo, int(key_midi), bool(skip_h1))
        hit = self._proj_cache.get(ck)
        if hit is not None:
            return hit
        if r_lo not in self.keep_stft or self.p_ref <= 0.0:
            res = (0.5, 0.5, 0.0j, 0.5)
            self._proj_cache[ck] = res
            return res
        C_LL, C_RR, C_LR, is_pk, valid, snr_db = self._get_key_arrays_97(r_lo, key_midi)
        ki = int(key_midi) - MIDI_LO_97
        res = self.sb.sv_mod._estimate_key_projector(
            C_LL, C_RR, C_LR, is_pk, valid, snr_db, ki, self.p_ref, skip_h1=bool(skip_h1),
        )
        self._proj_cache[ck] = res
        return res


def solve_s2_rc_all(
    score_s1r0_97: np.ndarray,
    rc_fix_res: Mapping[str, Any],
    ex_s3: Mapping[str, Any],
    base_s0: Mapping[str, Any],
    mw_ext: Optional[ProbeMatchedExtractor],
    fe: Any,
    sv: Any,
    srm: Any,
    modes: Sequence[str] = RC_MODES,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Evaluate `S2-RC-REF` and `S2-RC1..S2-RC3` plus veto masks & `E91-G7` `bypass_off` survival."""
    sc0 = np.asarray(score_s1r0_97, dtype=np.float64)
    assert len(sc0) == N_KEYS_97, f"Expected 97-key score array, got {len(sc0)}"
    sel_s0: List[int] = list(base_s0["selected"])
    sel_s0_set = set(sel_s0)
    rc_sel = sorted(int(k) for k in rc_fix_res.get("selected", []))
    modes_t = tuple(modes)
    for md in modes_t:
        if md not in RC_MODES:
            raise ValueError(f"Unknown Track B RC mode: {md!r}")

    out_scores: Dict[str, np.ndarray] = {MODE_TO_ARM[md]: sc0.copy() for md in modes_t}
    rc_cands: List[int] = []
    veto_masks: Dict[str, List[bool]] = {md: [] for md in modes_t}
    sub_a0_bypass_off_kept: List[int] = []
    trace_rows: List[Dict[str, Any]] = []

    p_ref = float(ex_s3["p_ref"])
    if (not rc_sel) or (p_ref <= 0.0):
        return {
            "scores": out_scores,
            "rc_cands": rc_cands,
            "veto_masks": veto_masks,
            "sub_a0_bypass_off_kept": sub_a0_bypass_off_kept,
            "trace": trace_rows,
        }

    valid = ex_s3["valid"]
    is_pk = ex_s3["is_pk"]
    snr0 = ex_s3["snr_sp_db"]
    P_tot = ex_s3["P_tot"]
    C_LL, C_RR, C_LR = ex_s3["C_LL"], ex_s3["C_RR"], ex_s3["C_LR"]
    f0_97 = ex_s3["f0_97"]
    f_nyq = float(ex_s3["f_nyq"])
    proj_map_s0: Mapping[int, Tuple[float, float, complex, float]] = base_s0["proj"]
    res_P_adj: np.ndarray = base_s0["res_P_mvdr_adj"]
    rc_scores = rc_fix_res["scores"]
    eps_p = 1e-12 * p_ref

    all_off_map = dict(sv.ALL_HARM_SHADOW_OFFSETS)
    high_off_map = dict(sv.HIGH_HARM_SHADOW_OFFSETS)
    roe_cache: Dict[int, float] = {}
    r19_cache: Dict[int, float] = {}
    need_rc1_or_trace = ("rc1" in modes_t) or bool(record_trace)

    def _get_roe(lo_k: int) -> float:
        if lo_k not in roe_cache:
            if (lo_k - 12) in sel_s0_set or (lo_k - 24) in sel_s0_set:
                roe_cache[lo_k] = 0.0
            else:
                lo_ki = lo_k - MIDI_LO_97
                rv, _, _ = fe.compute_r_oe_from_powers(P_tot[lo_ki], valid[lo_ki], float(f0_97[lo_ki]), f_nyq, p_ref)
                roe_cache[lo_k] = float(rv) if rv is not None else 0.0
        return roe_cache[lo_k]

    def _get_r19(lo_k: int) -> float:
        if lo_k not in r19_cache:
            lo_ki = lo_k - MIDI_LO_97
            if bool(valid[lo_ki, 0]) and bool(valid[lo_ki, 2]) and bool(valid[lo_ki, 4]):
                p1 = max(float(P_tot[lo_ki, 0]), 0.0)
                p3 = max(float(P_tot[lo_ki, 2]), 0.0)
                p5 = max(float(P_tot[lo_ki, 4]), 0.0)
                r19_cache[lo_k] = math.log((p3 + eps_p) / (math.sqrt(p1 * p5) + eps_p))
            else:
                r19_cache[lo_k] = 0.0
        return r19_cache[lo_k]

    for k in rc_sel:
        if k in sel_s0_set or not (MIDI_LO_97 <= k <= MIDI_HI_97):
            continue
        ki = k - MIDI_LO_97
        sc_add = float(rc_scores[ki])
        if sc_add <= 0.0:
            continue
        rc_cands.append(int(k))

        # Step (a): Harmonic comb support
        pass_a = bool(srm._n_h_hit(snr0, valid, is_pk, ki) >= 2)
        # Step (b): Adjacent-semitone non-coincident MVDR skirt check
        pass_b = True
        if (k - 1) in sel_s0_set or (k + 1) in sel_s0_set:
            if not bool(is_pk[ki, 0]) or float(snr0[ki, 0]) < 10.0 or float(res_P_adj[ki, 0]) < 0.25 * float(P_tot[ki, 0]):
                pass_b = False

        # Sub-`A0` (`k < 21`): verbatim `g06_s1r_solvers.py:L1113-L1115` (`bypass_on`)
        if k < MIDI_LO_88:
            if pass_a and pass_b:
                sub_a0_bypass_off_kept.append(int(k))
            for md in modes_t:
                veto_masks[md].append(False)
                out_scores[MODE_TO_ARM[md]][ki] = sc_add
            continue

        if (not pass_a) or (not pass_b):
            for md in modes_t:
                veto_masks[md].append(True)
            continue

        # Step (c): Upper-harmonic shadow check vs every `lo_k in sel_s0`
        skip_h1_k = bool((k - 12) in sel_s0_set)
        R_k = sv._estimate_key_projector(C_LL, C_RR, C_LR, is_pk, valid, snr0, ki, p_ref, skip_h1=skip_h1_k)
        r_k = native_res_for_hz(float(f0_97[ki]))
        rej_by_mode: Dict[str, bool] = {md: False for md in modes_t}

        for lo_k in sel_s0:
            off = k - lo_k
            if off <= 0:
                continue
            h_rat = all_off_map.get(off)
            h_hi = None if h_rat is not None else high_off_map.get(off)
            if h_rat is None and h_hi is None:
                continue
            R_lo = proj_map_s0.get(lo_k)
            if R_lo is None:
                continue
            lo_ki = lo_k - MIDI_LO_97
            h_use = h_rat if h_rat is not None else h_hi
            ds_raw = float(sv._stokes_dist_itd(R_lo[0], R_lo[1], R_lo[2], R_k[0], R_k[1], R_k[2], h_use))
            d_ild_raw = 0.5 * abs((float(R_lo[0]) - float(R_lo[1])) - (float(R_k[0]) - float(R_k[1])))

            ds_m = ds_raw
            d_ild_m = d_ild_raw
            if need_rc1_or_trace:
                r_lo = native_res_for_hz(float(f0_97[lo_ki]))
                if r_lo != r_k and mw_ext is not None:
                    R_lo_m = mw_ext.get_projector(r_lo, lo_k, skip_h1=False)
                    R_k_m = mw_ext.get_projector(r_lo, k, skip_h1=skip_h1_k)
                    ds_m = float(sv._stokes_dist_itd(R_lo_m[0], R_lo_m[1], R_lo_m[2], R_k_m[0], R_k_m[1], R_k_m[2], h_use))
                    d_ild_m = 0.5 * abs((float(R_lo_m[0]) - float(R_lo_m[1])) - (float(R_k_m[0]) - float(R_k_m[1])))

            pair_veto: Dict[str, bool] = {}
            if h_rat is not None:
                esc_raw = False
                roe_v: Optional[float] = None
                r19_v: Optional[float] = None
                if off == 12:
                    roe_v = _get_roe(lo_k)
                    esc_raw = bool(roe_v > 0.65)
                elif off == 19:
                    r19_v = _get_r19(lo_k)
                    esc_raw = bool(r19_v > 0.65)
                v_std = bool((ds_raw < 0.22) and (not esc_raw))
                v_m = bool((ds_m < 0.22) and (not esc_raw))
                pair_veto = {"ref": v_std, "rc1": v_m, "rc2": v_std, "rc3": v_std}
                e4_a = float(srm._p_env4(P_tot, valid, lo_ki))
                p_over_e4 = (float(P_tot[ki, 0]) / e4_a) if e4_a > 0.0 else None
                if record_trace:
                    trace_rows.append({
                        "k": int(k), "lo_k": int(lo_k), "off": int(off),
                        "ds_raw": round(ds_raw, 6), "ds_matched": round(ds_m, 6),
                        "d_ild_raw": round(d_ild_raw, 6), "d_ild_matched": round(d_ild_m, 6),
                        "p_over_e4": round(p_over_e4, 6) if p_over_e4 is not None else None,
                        "roe": round(roe_v, 6) if roe_v is not None else None,
                        "r19": round(r19_v, 6) if r19_v is not None else None,
                        "veto_by_arm": {MODE_TO_ARM[md]: bool(pair_veto[md]) for md in RC_MODES},
                    })
            else:
                e4 = float(srm._p_env4(P_tot, valid, lo_ki))
                p_h1_k = float(P_tot[ki, 0])
                is_faint = bool(p_h1_k < 0.10 * e4)
                pair_veto = {
                    "ref": bool((d_ild_raw < 0.14 or ds_raw < 0.22) and is_faint),
                    "rc1": bool((d_ild_m < 0.14 or ds_m < 0.22) and is_faint),
                    "rc2": bool(is_faint),
                    "rc3": bool(ds_raw < 0.22),
                }
                if record_trace:
                    p_over_e4 = (p_h1_k / e4) if e4 > 0.0 else None
                    trace_rows.append({
                        "k": int(k), "lo_k": int(lo_k), "off": int(off),
                        "ds_raw": round(ds_raw, 6), "ds_matched": round(ds_m, 6),
                        "d_ild_raw": round(d_ild_raw, 6), "d_ild_matched": round(d_ild_m, 6),
                        "p_over_e4": round(p_over_e4, 6) if p_over_e4 is not None else None,
                        "roe": None, "r19": None,
                        "veto_by_arm": {MODE_TO_ARM[md]: bool(pair_veto[md]) for md in RC_MODES},
                    })

            for md in modes_t:
                if pair_veto[md]:
                    rej_by_mode[md] = True
            if (not record_trace) and all(rej_by_mode.values()):
                break

        for md in modes_t:
            is_rej = bool(rej_by_mode[md])
            veto_masks[md].append(is_rej)
            if not is_rej:
                out_scores[MODE_TO_ARM[md]][ki] = sc_add

    return {
        "scores": out_scores,
        "rc_cands": rc_cands,
        "veto_masks": veto_masks,
        "sub_a0_bypass_off_kept": sub_a0_bypass_off_kept,
        "trace": trace_rows,
    }


def solve_s2_rc_arm(
    mode: str,
    score_s1r0_97: np.ndarray,
    rc_fix_res: Mapping[str, Any],
    ex_s3: Mapping[str, Any],
    base_s0: Mapping[str, Any],
    mw_ext: Optional[ProbeMatchedExtractor],
    fe: Any,
    sv: Any,
    srm: Any,
) -> np.ndarray:
    """Single-mode convenience wrapper returning `97`-key score array."""
    res = solve_s2_rc_all(
        score_s1r0_97=score_s1r0_97, rc_fix_res=rc_fix_res, ex_s3=ex_s3, base_s0=base_s0,
        mw_ext=mw_ext, fe=fe, sv=sv, srm=srm, modes=(mode,), record_trace=False,
    )
    return res["scores"][MODE_TO_ARM[mode]]


def combine_rc_veto_masks(
    sel_s0: Sequence[int],
    rc_cands: Sequence[int],
    veto_masks: Mapping[str, Sequence[bool]],
    combo_modes: Sequence[str],
) -> List[int]:
    """Logical-`OR` veto union (`= intersection of admitted rc_sel additions, unioned with sel_s0`).

    Strictly faithful to `v1.1:L133` & `E92-G8` (`v_rc3` uses raw `ds`).
    """
    admitted: Set[int] = {int(k) for k in sel_s0}
    for i, k in enumerate(rc_cands):
        if not any(bool(veto_masks[md][i]) for md in combo_modes):
            admitted.add(int(k))
    return sorted(admitted)
