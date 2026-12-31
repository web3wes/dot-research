#!/usr/bin/env python3
"""`G06-S1R` Lossless `S3`-Matched `2x2` SCM Front End (`R71-Branch-G`, `dev` ONLY).

Implements `studies/G06_S1R_matched_res/G06_S1R_PROTOCOL.md v1.2` (`section 2`, `E89-G1..G10`):
- Wraps frozen `MultiResParsevalBankS3` (`studies/G01_S3_unified_tracker/g01_s3_observer.py:L174-L414`)
  with zero edits to any frozen module, preserving its exact `600 / 350 / 140 / 46 ms` Parseval
  window schedule, `Mh / Mb` masks, `FS_REF = 32768.0`, `F_MAX_HZ = 12800.0`, and raw loaded `wav`
  scaling (zero arbitrary `FS_REF * 0.05 / sqrt(p_ref)` rescaling).
- Calls `b1_bank._frame_stft_batch()` once per resolution (`sub, low, mid, short`) in a single pass
  and reuses `"sub"` (`600 ms`, `nfft = 65536`) STFTs for the `9` sub-`A0` `MIDI [12, 20]` `h = 1`
  bands (`72/72` `h = 2..9` map directly into `S3_CENTERS`; `0` extra FFTs).
- Exact algebraic Bloch-6 inverse `V_mr -> 2x2` Hermitian SCM (`g01_s3_observer.py:L157-L168`):
  `cLL = PL`, `cRR = PR`, `Re(cLR) = 0.5 * (PM - PS)`, `Im(cLR) = +0.5 * (PC_p - PC_m)`.
- Exposes exact `21`-key `ex_s3` dict (`g06_s1_frontend.py:L573-L584`) and `CombGeometry` duck-type
  attributes (`n_kh`, `kh_map`, `f0_97`, `buckets[{idxs, L_s}]`) so frozen `solve_s1_a/c/d` execute
  verbatim without edits.
- Pure geometric `count_f_nseg()` helper mirroring `g06_s1_frontend.py:L882-L943` (zero FFT / bicoh).
- Pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs (`np.matmul`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88
N_HARM_MAX = 9


def midi_to_hz(k: float) -> float:
    return 440.0 * (2.0 ** ((float(k) - 69.0) / 12.0))


def bloch6_to_cov(v6: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact inverse of `g01_s3_observer._bloch6_from_z` (`axis=0` order `[PL, PR, PM, PS, PC_p, PC_m]`)."""
    c_ll = np.asarray(v6[0], dtype=np.float64)
    c_rr = np.asarray(v6[1], dtype=np.float64)
    re_lr = 0.5 * (np.asarray(v6[2], dtype=np.float64) - np.asarray(v6[3], dtype=np.float64))
    im_lr = 0.5 * (np.asarray(v6[4], dtype=np.float64) - np.asarray(v6[5], dtype=np.float64))
    return c_ll, c_rr, re_lr + 1j * im_lr


def cov_to_bloch6_axis0(c_ll: np.ndarray, c_rr: np.ndarray, c_lr: np.ndarray) -> np.ndarray:
    """Forward map from `2x2` Hermitian `(c_ll, c_rr, c_lr)` to `(6, ...)` Bloch-6 `[PL, PR, PM, PS, PC_p, PC_m]`."""
    re_lr = np.real(c_lr)
    im_lr = np.imag(c_lr)
    pm = 0.5 * (c_ll + c_rr + 2.0 * re_lr)
    ps = 0.5 * (c_ll + c_rr - 2.0 * re_lr)
    pcp = 0.5 * (c_ll + c_rr + 2.0 * im_lr)
    pcm = 0.5 * (c_ll + c_rr - 2.0 * im_lr)
    return np.stack([c_ll, c_rr, pm, ps, pcp, pcm], axis=0)


def count_f_nseg(f_k: float, gon: float, goff: float, dur_total: float, sr: int) -> int:
    """Exact geometric window-count loop mirroring `g06_s1_frontend.py:L882-L943` (zero FFT / bicoherence)."""
    f_nyq = 0.5 * float(sr)
    if f_k <= 10.0 or 2.0 * f_k >= f_nyq - 1.0:
        return 0
    span_eff = min(1.00, max(0.0, float(goff) - float(gon)))
    if span_eff <= 0.0:
        return 0
    n_s = max(0, int(round(float(dur_total) * float(sr))))
    L_s = float(np.clip(8.0 / float(f_k), 0.040, 0.160))
    L = max(32, int(round(L_s * float(sr))))
    if L > n_s:
        return 0
    hop_b2 = max(16, L // 2)
    half = L // 2
    t_a = float(gon)
    i_start = int(round(max(0.0, t_a) * float(sr)))
    min_lim = i_start
    c_start = int(round(max(0.0, t_a + 0.02) * float(sr)))
    t_lim = min(float(dur_total), t_a + span_eff)
    i_lim = min(n_s, int(round(t_lim * float(sr))))
    c_end = int(round(min(float(dur_total) - 0.01, t_lim) * float(sr)))
    max_lim = i_lim
    c = max(c_start, min_lim + half)
    seen: Set[int] = set()
    cnt = 0
    while c <= c_end and cnt < 20:
        if c - half >= min_lim and c - half + L <= max_lim:
            bk = c // hop_b2
            if bk not in seen:
                seen.add(bk)
                cnt += 1
        c += hop_b2
    return cnt


def _build_sub_a0_masks(
    fcs: np.ndarray, sr: int, L_r: int, df: float, nb: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `g01_s3_observer.py:L217-L257` for the `9` sub-`A0` `h = 1` bands (`MIDI 12..20`)."""
    semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
    vib_in_ratio = 2.0 ** (38.0 / 1200.0) - 1.0
    vib_bg_ratio = 2.0 ** (45.0 / 1200.0) - 1.0
    lobe_clear_hz = 1.85 / (float(L_r) / float(sr))
    mh = np.zeros((len(fcs), nb), dtype=np.float64)
    mb = np.zeros((len(fcs), nb), dtype=np.float64)
    for loc_i, fc_v in enumerate(fcs):
        fc = float(fc_v)
        semi_gap = fc * semi_ratio
        hw = min(max(df * 1.15, fc * vib_in_ratio), 0.42 * semi_gap)
        lo = max(1, int(math.floor((fc - hw) / df)))
        hi = min(nb - 1, int(math.ceil((fc + hw) / df)))
        if hi < lo:
            hi = lo
        mh[loc_i, lo : hi + 1] = 1.0
        n_h = float(hi - lo + 1)

        bg_in = max(lobe_clear_hz, fc * vib_bg_ratio, 1.35 * hw)
        bg_out = min(bg_in + max(df * 2.5, 0.030 * fc), max(bg_in + df * 2.0, 0.72 * semi_gap))
        b1_lo = max(1, int(math.floor((fc - bg_out) / df)))
        b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / df)))
        b2_lo = min(nb - 2, int(math.ceil((fc + bg_in) / df)))
        b2_hi = min(nb - 1, max(b2_lo, int(math.ceil((fc + bg_out) / df))))
        bg_mask = np.zeros(nb, dtype=bool)
        if b1_hi >= b1_lo and b1_hi < lo:
            bg_mask[b1_lo : b1_hi + 1] = True
        if b2_hi >= b2_lo and b2_lo > hi:
            bg_mask[b2_lo : b2_hi + 1] = True
        n_bg = int(np.sum(bg_mask))
        if n_bg < 2:
            fb_lo = min(nb - 3, max(hi + 2, int(math.ceil((fc + lobe_clear_hz) / df))))
            fb_hi = min(nb - 1, fb_lo + 3)
            bg_mask[fb_lo : fb_hi + 1] = True
            n_bg = int(np.sum(bg_mask))
        mb[loc_i, bg_mask] = n_h / max(float(n_bg), 1.0)
    return mh, mb


class S3SCMMatchedBank:
    """Single-pass `MultiResParsevalBankS3` wrapper exposing `2x2` Hermitian SCMs & `S1R-0-cal` frames."""

    def __init__(self, sr: int, b1_mod: Any, b1_bank: Any, fe_mod: Any) -> None:
        self.sr = int(sr)
        self.f_nyq = 0.5 * float(self.sr)
        self.b1_mod = b1_mod
        self.b1_bank = b1_bank
        self.fe_mod = fe_mod
        self.centers_s3 = np.asarray(b1_mod.S3_CENTERS, dtype=np.float64)
        self.n_b = int(len(self.centers_s3))
        self.fs_ref = float(b1_mod.FS_REF)
        self.f_max_hz = float(b1_mod.F_MAX_HZ)
        self.all_pitches_88 = [int(k) for k in b1_mod.ALL_PITCHES]
        self.f0_97 = np.array([midi_to_hz(MIDI_LO_97 + i) for i in range(N_KEYS_97)], dtype=np.float64)

        # `9` sub-`A0` `h = 1` bands (`MIDI 12..20`) reusing `"sub"` (`600 ms`, `nfft = 65536`) STFT
        self.n_sub9 = 9
        self.n_kh = self.n_b + self.n_sub9
        self.sub9_fcs = self.f0_97[:9].copy()
        l_sub = int(b1_bank.specs["sub"][0])
        self.mh_sub9, self.mb_sub9 = _build_sub_a0_masks(
            self.sub9_fcs, self.sr, l_sub, float(b1_bank.dfs["sub"]), int(b1_bank.nbins["sub"]),
        )

        # Unified `kh_map` `(97, 9)` indexing `[0..n_b-1]` (`S3_CENTERS`) and `[n_b..n_b+8]` (`sub9`)
        kh_map = np.full((N_KEYS_97, N_HARM_MAX), -1, dtype=np.int32)
        for k_i in range(N_KEYS_88):
            kh_map[k_i + 9, :] = np.asarray(b1_bank.key_h_band[k_i, :N_HARM_MAX], dtype=np.int32)
        for s_i in range(self.n_sub9):
            kh_map[s_i, 0] = self.n_b + s_i
            f0 = float(self.f0_97[s_i])
            for hi in range(1, N_HARM_MAX):
                fh = float(hi + 1) * f0
                if fh <= self.f_max_hz:
                    j = int(np.argmin(np.abs(self.centers_s3 - fh)))
                    if abs(float(self.centers_s3[j]) - fh) <= max(1.0, fh * 0.022):
                        kh_map[s_i, hi] = j
        self.kh_map = kh_map
        self.valid_kh = kh_map >= 0

        # Precompute `CombGeometry`-compatible `buckets` (`"idxs"`, `"L_s"`) and nominal `L_kh`
        self.buckets: List[Dict[str, Any]] = []
        l_flat = np.full(self.n_kh, 0.046, dtype=np.float64)
        for rname in ("sub", "low", "mid", "short"):
            l_samp = int(b1_bank.specs[rname][0])
            l_s = float(l_samp) / float(self.sr)
            idxs = np.asarray(b1_bank.res_idx[rname], dtype=np.int64)
            if rname == "sub":
                idxs = np.concatenate([idxs, np.arange(self.n_b, self.n_kh, dtype=np.int64)])
            self.buckets.append({"rname": rname, "idxs": idxs, "L_s": l_s})
            l_flat[idxs] = l_s
        self.L_kh = np.full((N_KEYS_97, N_HARM_MAX), 0.046, dtype=np.float64)
        self.L_kh[self.valid_kh] = l_flat[self.kh_map[self.valid_kh]]

        # Precompute `(lo, hi)` bin spans of each `Mh` row for fast `is_pk_slot` computation
        self.mh_bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for rname in ("sub", "low", "mid", "short"):
            mh = b1_bank.Mh[rname]
            lo_arr = np.argmax(mh > 0.0, axis=1).astype(np.int64)
            hi_arr = (mh.shape[1] - 1 - np.argmax((mh > 0.0)[:, ::-1], axis=1)).astype(np.int64)
            self.mh_bounds[rname] = (lo_arr, hi_arr)
        self.sub9_lo = np.argmax(self.mh_sub9 > 0.0, axis=1).astype(np.int64)
        self.sub9_hi = (self.mh_sub9.shape[1] - 1 - np.argmax((self.mh_sub9 > 0.0)[:, ::-1], axis=1)).astype(np.int64)

        # Precompute `S3` `h1_is_peak` bin spans matching `g01_s3_observer.py:L379-L398`
        self.h1_88_meta: List[Tuple[str, float, int, int, float]] = []
        semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
        for k in self.all_pitches_88:
            f0 = float(b1_mod.midi_to_hz(k))
            rn = "sub" if f0 < 75.0 else ("low" if f0 < 260.0 else ("mid" if f0 < 950.0 else "short"))
            df = float(b1_bank.dfs[rn])
            nb = int(b1_bank.nbins[rn])
            hw = min(f0 * 0.025, f0 * semi_ratio * 0.42)
            lo = max(1, int(math.floor((f0 - hw) / df)))
            hi = min(nb - 2, int(math.ceil((f0 + hw) / df)))
            self.h1_88_meta.append((rn, df, lo, hi, f0))

        # Vectorized lookup for `(88, 12)` `key_h_band`
        khb = np.asarray(b1_bank.key_h_band, dtype=np.int32)
        self.khb_valid = khb >= 0
        self.khb_idx = np.where(self.khb_valid, khb, 0)

    def extract_cluster_both(
        self,
        wav: np.ndarray,
        centers_samp: np.ndarray,
        p_ref: float,
        win_bounds: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
        """Single-pass extraction returning `(ex_s3, f3_frame, v6_s3_raw)` (zero extra FFTs)."""
        centers = np.asarray(centers_samp, dtype=np.int64)
        M = int(len(centers))
        n_b = self.n_b
        v_mr = np.zeros((M, 6, 2 * n_b), dtype=np.float64)
        v_sub9 = np.zeros((M, 6, 2 * self.n_sub9), dtype=np.float64)
        p_tot_by_res: Dict[str, np.ndarray] = {}

        if p_ref > 0.0 and M > 0 and len(wav) > 0:
            for rname in ("sub", "low", "mid", "short"):
                zl, zr, sc = self.b1_bank._frame_stft_batch(wav, centers, rname, win_bounds=win_bounds)
                p6 = self.b1_mod._bloch6_from_z(zl, zr, sc)
                p_tot_by_res[rname] = np.mean(p6[0] + p6[1], axis=0)
                idx = self.b1_bank.res_idx[rname]
                mh_t = self.b1_bank.Mh[rname].T
                mb_t = self.b1_bank.Mb[rname].T
                for ch in range(6):
                    v_mr[:, ch, idx] = np.matmul(p6[ch], mh_t)
                    v_mr[:, ch, n_b + idx] = np.matmul(p6[ch], mb_t)
                if rname == "sub":
                    mh9_t = self.mh_sub9.T
                    mb9_t = self.mb_sub9.T
                    for ch in range(6):
                        v_sub9[:, ch, : self.n_sub9] = np.matmul(p6[ch], mh9_t)
                        v_sub9[:, ch, self.n_sub9 :] = np.matmul(p6[ch], mb9_t)
        else:
            for rname in ("sub", "low", "mid", "short"):
                p_tot_by_res[rname] = np.zeros(int(self.b1_bank.nbins[rname]), dtype=np.float64)

        tot_h = v_mr[:, 0, :n_b] + v_mr[:, 1, :n_b]
        tot_b = v_mr[:, 0, n_b:] + v_mr[:, 1, n_b:]
        tot_h9 = v_sub9[:, 0, : self.n_sub9] + v_sub9[:, 1, : self.n_sub9]

        # Per-frame `P_raw_db` & `TBCR_db` mirroring `g01_s3_observer.py:L365-L374`
        p_raw_db = np.full((M, N_KEYS_88, 12), -200.0, dtype=np.float64)
        tbcr_db = np.full((M, N_KEYS_88, 12), -20.0, dtype=np.float64)
        if M > 0:
            ph_all = tot_h[:, self.khb_idx]
            pb_all = tot_b[:, self.khb_idx]
            denom_fs = 2.0 * self.fs_ref * self.fs_ref
            pr_val = 10.0 * np.log10(np.maximum(ph_all, 1e-30) / denom_fs)
            tb_val = 10.0 * np.log10(np.maximum(ph_all, 1e-30) / np.maximum(pb_all, 1e-30))
            p_raw_db[:, self.khb_valid] = pr_val[:, self.khb_valid]
            tbcr_db[:, self.khb_valid] = tb_val[:, self.khb_valid]

        # `f_peak_h1` & `h1_is_peak` mirroring `g01_s3_observer.py:L377-L398`
        f_peak_h1 = np.zeros(N_KEYS_88, dtype=np.float64)
        h1_is_peak = np.ones(N_KEYS_88, dtype=bool)
        for ki, (rn, df, lo, hi, f0) in enumerate(self.h1_88_meta):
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

        # Interior local-maximum check per slot inside `Mh` (`g01_s3_observer.py:L390-L392`)
        is_pk_slot = np.zeros(self.n_kh, dtype=bool)
        if p_ref > 0.0 and M > 0:
            for rname in ("sub", "low", "mid", "short"):
                sp = p_tot_by_res[rname]
                nb_m1 = len(sp) - 1
                idx = self.b1_bank.res_idx[rname]
                lo_arr, hi_arr = self.mh_bounds[rname]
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
            for s_i in range(self.n_sub9):
                lo = int(self.sub9_lo[s_i])
                hi = int(self.sub9_hi[s_i])
                if hi <= lo:
                    continue
                pk_rel = int(np.argmax(sp_sub[lo : hi + 1]))
                bi = lo + pk_rel
                if 0 < pk_rel < (hi - lo) and 0 < bi < nb_sm1:
                    is_pk_slot[n_b + s_i] = (float(sp_sub[bi]) > float(sp_sub[bi - 1])) and (float(sp_sub[bi]) > float(sp_sub[bi + 1]))

        # Mean Bloch-6 -> `2x2` Hermitian SCM -> round-trip `v6_rt` for `S1R-0-cal`
        if M > 0:
            v6_s3_raw = np.mean(v_mr, axis=0)
            v6_s9_mean = np.mean(v_sub9, axis=0)
        else:
            v6_s3_raw = np.zeros((6, 2 * n_b), dtype=np.float64)
            v6_s9_mean = np.zeros((6, 2 * self.n_sub9), dtype=np.float64)

        c_ll_s3, c_rr_s3, c_lr_s3 = bloch6_to_cov(v6_s3_raw[:, :n_b])
        b_ll_s3, b_rr_s3, b_lr_s3 = bloch6_to_cov(v6_s3_raw[:, n_b:])
        v6_rt = np.empty_like(v6_s3_raw)
        v6_rt[:, :n_b] = cov_to_bloch6_axis0(c_ll_s3, c_rr_s3, c_lr_s3)
        v6_rt[:, n_b:] = cov_to_bloch6_axis0(b_ll_s3, b_rr_s3, b_lr_s3)

        c_ll_s9, c_rr_s9, c_lr_s9 = bloch6_to_cov(v6_s9_mean[:, : self.n_sub9])
        b_ll_s9, b_rr_s9, b_lr_s9 = bloch6_to_cov(v6_s9_mean[:, self.n_sub9 :])

        c_ll_all = np.concatenate([c_ll_s3, c_ll_s9])
        c_rr_all = np.concatenate([c_rr_s3, c_rr_s9])
        c_lr_all = np.concatenate([c_lr_s3, c_lr_s9])
        b_ll_all = np.concatenate([b_ll_s3, b_ll_s9])
        b_rr_all = np.concatenate([b_rr_s3, b_rr_s9])
        b_lr_all = np.concatenate([b_lr_s3, b_lr_s9])

        # `P_early` / `P_late` (`M < 2` guarded, zero `NaN`)
        if M <= 0:
            p_early_all = np.zeros(self.n_kh, dtype=np.float64)
            p_late_all = np.zeros(self.n_kh, dtype=np.float64)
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
        vi = self.kh_map[self.valid_kh]
        C_LL[self.valid_kh] = c_ll_all[vi]
        C_RR[self.valid_kh] = c_rr_all[vi]
        C_LR[self.valid_kh] = c_lr_all[vi]
        B_LL[self.valid_kh] = b_ll_all[vi]
        B_RR[self.valid_kh] = b_rr_all[vi]
        B_LR[self.valid_kh] = b_lr_all[vi]
        P_early[self.valid_kh] = p_early_all[vi]
        P_late[self.valid_kh] = p_late_all[vi]
        is_pk_kh[self.valid_kh] = is_pk_slot[vi]
        # Preserve frozen `S3` `h1_is_peak` for `MIDI [21, 108]`, `h = 1`
        if p_ref > 0.0 and M > 0:
            is_pk_kh[9:, 0] = h1_is_peak
        else:
            is_pk_kh[:, :] = False

        snr_kh = np.full((N_KEYS_97, N_HARM_MAX), -100.0, dtype=np.float64)
        snr_kh[self.valid_kh] = self.fe_mod.snr_sp_2x2_batch(
            c_ll_all[vi], c_rr_all[vi], c_lr_all[vi],
            b_ll_all[vi], b_rr_all[vi], b_lr_all[vi],
            p_ref=float(p_ref),
        )
        f_pk_h1_97 = self.f0_97.copy()
        if p_ref > 0.0 and M > 0:
            f_pk_h1_97[9:] = f_peak_h1
            sp_sub = p_tot_by_res["sub"]
            df_sub = float(self.b1_bank.dfs["sub"])
            for s_i in range(self.n_sub9):
                lo = int(self.sub9_lo[s_i])
                hi = int(self.sub9_hi[s_i])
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
        l1, l2 = self.fe_mod.eigvals_2x2_herm(C_LL, C_RR, C_LR)
        rho2_kh = np.where((l1 + l2) > 0.0, l2 / np.where((l1 + l2) > 0.0, l1 + l2, 1.0), 0.0)
        t_span = float(centers[-1] - centers[0]) / float(self.sr) if M >= 2 else 0.0

        ex_s3: Dict[str, Any] = {
            "C_LL": C_LL, "C_RR": C_RR, "C_LR": C_LR,
            "B_LL": B_LL, "B_RR": B_RR, "B_LR": B_LR,
            "P_tot": P_tot, "B_tot": B_tot,
            "P_early": P_early, "P_late": P_late,
            "snr_sp_db": snr_kh, "rho2": rho2_kh,
            "is_pk": is_pk_kh, "L_kh": self.L_kh.copy(),
            "valid": self.valid_kh.copy(), "f_pk_h1": f_pk_h1_97,
            "f0_97": self.f0_97, "f_nyq": self.f_nyq,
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
        return ex_s3, f3_frame, v6_s3_raw
