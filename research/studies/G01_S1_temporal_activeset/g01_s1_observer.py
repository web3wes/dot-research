#!/usr/bin/env python3
"""`G01-S1` Time-Resolved Multi-Resolution Active-Set & Causal Decay State Observer (`S1a -> S1b`, `R71-Branch-G`).

STRICT GOVERNANCE (`G01_S1_PROTOCOL.md` + Director Entries 029 & 030):
- Writes ONLY inside `R71-Branch-G/branch/studies/G01_S1_temporal_activeset/`.
- Enforces `sys.addaudithook` blocking `external_eval`, `build_external_eval.py`, `custodian_private`,
  `pairing.json`, `composition.json`, and `waves.npz` (`0` `blind_test` queries!).
- Consumes native `48,000 Hz` (`Tier A dev`) and native `44,100 Hz` (`Tier B dev`) stereo `float64` directly
  with ZERO audio resampling and ZERO clipping of `> 0 dBFS` float32 headroom.
- Exact 3-band physical-ms symmetric Hann STFT (`350 / 140 / 46 ms`, `hop = 20 ms`) with exact cross-res &
  cross-`sr` Parseval normalization `P6_r = (2 / (N_r * sum(w_r^2))) * B6(Z_L, Z_R)` verified to `0.500000`
  for sinusoids AND equal-Hz broadband noise PSD (zero `8x` step across FFT lengths!).
- Clean 2-rung internal factorial holding `49`-key cross-bank enrollment spectral basis `W_k^spec` FIXED:
  - `S1a` (Factor 1): Memoryless multi-res active-set `|S| <= 8` + soft residual `rho_S`
                      + active-cardinality scaling `dJ_card = sqrt(|S|) * dJ_glob`
                      + two-layer fifth-to-bass coalition cure (flat single-panel `floor_h1` + complexity-guarded
                        `1-for-1` / `1-for-2` replacement with untrimmed `h=1` in `U_coal`)
                      + joint leave-one-out backward prune.
  - `S1b` (Factor 1 + Factor 2): Causal AR-NMF state `H_k(t)` + slew-limited broadband common-mode gain `g_0(t)`
                      + strict `0.5x/2.0x`-invariant unit-matched pre-echo (`E_short_td / E_long_td < 1e-2`)
                      + scale-invariant global rest suppression (NEW pitches ONLY, per-note `H_k_peak` closure!)
                      + coherent multi-harmonic re-strike innovation & `L_short` causal pre-onset differential.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
WORKER_S04_PATH = BRANCH_ROOT / "runs" / "S04_non_tbcr_residual" / "worker_s04.py"
EXPECTED_S04_SHA = "b9c60e438e852df2e8dc3050afa686d3651ce1639b672a18e49de881da7c826d"
TIER_B_DEV_ROOT = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
COMPLETE_GT_TIER_B = [
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
]

FS_REF = 8388608.0
MIDI_LO = 36
MIDI_HI = 84
N_KEYS = 49
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))
OVERTONE_DELTAS = (12, 19, 24, 28, 31)
HOP_S = 0.020  # 20.0 ms physical hop (960 @ 48 kHz, 882 @ 44.1 kHz)

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


def midi_to_hz(m: float) -> float:
    return float(440.0 * (2.0 ** ((float(m) - 69.0) / 12.0)))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_blind_guard() -> None:
    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    if bad in s:
                        raise PermissionError(f"[G01-S1 BLIND GUARD] Blocked {event} on forbidden path: {s}")
    sys.addaudithook(_hook)


# =============================================================================
# 1. EXACT 3-BAND NATIVE-SR MULTI-RESOLUTION PARSEVAL BLOCH-6 FRONT-END
# =============================================================================
def _build_unique_r1_centers() -> np.ndarray:
    raw: List[float] = []
    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        for h in range(1, 13):
            fh = h * f0
            if fh <= 4800.0:
                raw.append(fh)
    raw.sort()
    uniq: List[float] = []
    for f in raw:
        if not uniq or abs(f - uniq[-1]) > 0.25:
            uniq.append(f)
    return np.asarray(uniq, dtype=np.float64)


R1_CENTERS = _build_unique_r1_centers()
N_B = len(R1_CENTERS)  # 286 harmonic bands


def _build_cos6_basis(centers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-mean unit-RMS P=6 log-frequency cosine spline basis matching `worker_s04.py` `M1_cos6` bit-for-bit."""
    u = np.log2(centers / 440.0)
    u_min, u_max = float(u.min()), float(u.max())
    u_span = max(u_max - u_min, 1e-12)
    u_norm = (u - u_min) / u_span
    Psi = np.zeros((len(centers), 6), dtype=np.float64)
    om_diag = np.zeros(6, dtype=np.float64)
    for m in range(1, 7):
        col = np.cos(m * math.pi * u_norm)
        col = col - float(np.mean(col))
        sc = float(np.sqrt(np.mean(col * col))) + 1e-12
        Psi[:, m - 1] = col / sc
        om_diag[m - 1] = ((m * math.pi / u_span) ** 4) * 0.5
    return Psi, np.diag(om_diag)


PSI_COS6, OMEGA_COS6 = _build_cos6_basis(R1_CENTERS)
MU_COS6 = 0.20
ETA_CAP = math.log(10.0 ** 1.5)  # +-15 dB gauge cap matching worker_s04.py
TAU_COAL = 0.02  # Single-panel complexity margin for Layer B coalition swaps (Entry 030 #3)


def _bloch6_from_z(ZL: np.ndarray, ZR: np.ndarray, scale: float) -> np.ndarray:
    """Compute Parseval-scaled `(6, T, F)` Bloch-6 channels from `(T, F)` complex spectra."""
    pl = (ZL.real * ZL.real + ZL.imag * ZL.imag) * scale
    pr = (ZR.real * ZR.real + ZR.imag * ZR.imag) * scale
    re_lr = (ZL.real * ZR.real + ZL.imag * ZR.imag) * scale
    im_lr = (ZL.imag * ZR.real - ZL.real * ZR.imag) * scale
    hs = 0.5 * (pl + pr)
    return np.stack(
        [
            pl,
            pr,
            np.maximum(hs + re_lr, 0.0),
            np.maximum(hs - re_lr, 0.0),
            np.maximum(hs + im_lr, 0.0),
            np.maximum(hs - im_lr, 0.0),
        ],
        axis=0,
    )


class MultiResParsevalBank:
    """Native-`sr` (`44.1 / 48 kHz`) exact 3-band physical-ms symmetric Hann Parseval Bloch-6 extractor."""

    def __init__(self, sr: int) -> None:
        self.sr = int(sr)
        self.hop = int(round(HOP_S * self.sr))
        # Exact physical-ms symmetric Hann windows (#188 Rayleigh catch)
        self.specs = {
            "low": (int(round(0.350 * self.sr)), 32768),    # f < 220 Hz
            "mid": (int(round(0.140 * self.sr)), 16384),    # 220 <= f < 900 Hz
            "short": (int(round(0.046 * self.sr)), 4096),   # f >= 900 Hz + onset clock
        }
        self.wins: Dict[str, np.ndarray] = {}
        self.scales: Dict[str, float] = {}
        self.dfs: Dict[str, float] = {}
        self.nbins: Dict[str, int] = {}
        for name, (L, nfft) in self.specs.items():
            w = np.hanning(L).astype(np.float64)
            w_e = float(np.sum(w * w))
            self.wins[name] = w
            # Exact Parseval constant: sum_{bins in lobe} (2 / (N_fft * sum(w^2))) * |Z|^2 == 0.500000 for unit cos!
            self.scales[name] = 2.0 / (float(nfft) * w_e)
            self.dfs[name] = float(self.sr) / float(nfft)
            self.nbins[name] = min(nfft // 2 + 1, int(math.ceil(5200.0 / self.dfs[name])) + 16)

        # Assign each of the 286 R1_CENTERS to its physical resolution band
        self.band_res: List[str] = [
            "low" if fc < 220.0 else ("mid" if fc < 900.0 else "short") for fc in R1_CENTERS
        ]
        # Build per-resolution sparse band-summation matrices (N_r_bands, nbins_r) for fast BLAS projection
        self.res_idx: Dict[str, np.ndarray] = {}
        self.Mh: Dict[str, np.ndarray] = {}
        self.Mb: Dict[str, np.ndarray] = {}
        self.Mb1: Dict[str, np.ndarray] = {}
        self.Mb2: Dict[str, np.ndarray] = {}
        for rname in ("low", "mid", "short"):
            idxs = [i for i, rn in enumerate(self.band_res) if rn == rname]
            self.res_idx[rname] = np.asarray(idxs, dtype=np.int64)
            nb = self.nbins[rname]
            df = self.dfs[rname]
            Mh = np.zeros((len(idxs), nb), dtype=np.float64)
            Mb = np.zeros((len(idxs), nb), dtype=np.float64)
            Mb1 = np.zeros((len(idxs), nb), dtype=np.float64)
            Mb2 = np.zeros((len(idxs), nb), dtype=np.float64)
            L_r_s = float(self.specs[rname][0]) / float(self.sr)
            lobe_clear_hz = 1.9 / L_r_s  # Clear Hann main lobe (-28 dB) so flanking bg never measures the tone itself!
            for row_i, b_idx in enumerate(idxs):
                fc = float(R1_CENTERS[b_idx])
                semi_gap = fc * (2.0 ** (1.0 / 12.0) - 1.0)
                hw = min(max(2.2, fc * (2.0 ** (28.0 / 1200.0) - 1.0)), 0.42 * semi_gap)
                h_lo = max(1, int(math.floor((fc - hw) / df)))
                h_hi = min(nb - 1, int(math.ceil((fc + hw) / df)))
                n_h = float(h_hi - h_lo + 1)
                Mh[row_i, h_lo : h_hi + 1] = 1.0
                bg_in = max(lobe_clear_hz, fc * (2.0 ** (38.0 / 1200.0) - 1.0))
                bg_out = bg_in + max(1.2 / L_r_s, fc * (2.0 ** (24.0 / 1200.0) - 1.0))
                b1_lo = max(1, int(math.floor((fc - bg_out) / df)))
                b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / df)))
                b2_lo = min(nb - 2, int(math.ceil((fc + bg_in) / df)))
                b2_hi = min(nb - 1, max(b2_lo, int(math.ceil((fc + bg_out) / df))))
                n_bg1 = max(b1_hi - b1_lo + 1, 1)
                n_bg2 = max(b2_hi - b2_lo + 1, 1)
                w_bg = n_h / float(n_bg1 + n_bg2)
                Mb[row_i, b1_lo : b1_hi + 1] = w_bg
                Mb[row_i, b2_lo : b2_hi + 1] = w_bg
                Mb1[row_i, b1_lo : b1_hi + 1] = n_h / float(n_bg1)
                Mb2[row_i, b2_lo : b2_hi + 1] = n_h / float(n_bg2)
            self.Mh[rname] = Mh
            self.Mb[rname] = Mb
            self.Mb1[rname] = Mb1
            self.Mb2[rname] = Mb2

        # Precompute harmonic-check index lookup (49 keys x h in {1, 2, 3, 5}) on the exact multi-res bands!
        self.key_h_band: np.ndarray = np.full((N_KEYS, 4), -1, dtype=np.int64)
        self.key_h_list = (1, 2, 3, 5)
        for ki, k in enumerate(ALL_PITCHES):
            f0 = midi_to_hz(k)
            for hi, h in enumerate(self.key_h_list):
                fh = h * f0
                if fh <= 4800.0:
                    j = int(np.argmin(np.abs(R1_CENTERS - fh)))
                    if abs(R1_CENTERS[j] - fh) <= max(2.5, fh * 0.015):
                        self.key_h_band[ki, hi] = j

        # Precompute short-window (46 ms) harmonic bins for sharp multi-harmonic onset/restrike detection (up to 6 harmonics >= 120 Hz)
        self.n_short_h = 6
        self.short_h_bins: List[List[Tuple[int, int, int, int, int, int]]] = []
        df_s = self.dfs["short"]
        nb_s = self.nbins["short"]
        lobe_short_hz = 1.9 / (float(self.specs["short"][0]) / float(self.sr))  # ~41.3 Hz clear of 46 ms Hann main lobe!
        for k in ALL_PITCHES:
            f0 = midi_to_hz(k)
            hs = []
            for h in range(1, 9):
                fh = h * f0
                if fh < 120.0 or fh > 4800.0:
                    continue
                hw = max(df_s * 1.1, fh * 0.020)
                lo = max(1, int(math.floor((fh - hw) / df_s)))
                hi = min(nb_s - 1, int(math.ceil((fh + hw) / df_s)))
                bg_in = max(lobe_short_hz, 1.8 * hw)
                bg_out = bg_in + max(28.0, 1.5 * hw)
                b1_lo = max(1, int(math.floor((fh - bg_out) / df_s)))
                b1_hi = max(b1_lo, int(math.floor((fh - bg_in) / df_s)))
                b2_lo = min(nb_s - 2, int(math.ceil((fh + bg_in) / df_s)))
                b2_hi = min(nb_s - 1, max(b2_lo, int(math.ceil((fh + bg_out) / df_s))))
                hs.append((lo, hi, b1_lo, b1_hi, b2_lo, b2_hi))
                if len(hs) >= self.n_short_h:
                    break
            self.short_h_bins.append(hs)

    def _frame_stft_batch(self, wav: np.ndarray, centers: np.ndarray, rname: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, nfft = self.specs[rname]
        w = self.wins[rname]
        w_e = float(np.sum(w * w))
        nb = self.nbins[rname]
        half = L // 2
        # Zero-pad head & tail so every center sample has exact symmetric Hann support
        pad_l = half
        pad_r = L - half
        xp = np.pad(wav, ((pad_l, pad_r), (0, 0)), mode="constant")
        T = len(centers)
        seg_l = np.empty((T, L), dtype=np.float64)
        seg_r = np.empty((T, L), dtype=np.float64)
        for ti, c in enumerate(centers):
            st = int(c)  # center c maps to c + pad_l in xp, so [c + pad_l - half, c + pad_l - half + L) == [c, c + L)
            seg_l[ti] = xp[st : st + L, 0] * w
            seg_r[ti] = xp[st : st + L, 1] * w
        td_power = 0.5 * (np.sum(seg_l * seg_l, axis=1) + np.sum(seg_r * seg_r, axis=1)) / w_e
        ZL = np.fft.rfft(seg_l, n=nfft, axis=1)[:, :nb]
        ZR = np.fft.rfft(seg_r, n=nfft, axis=1)[:, :nb]
        return ZL, ZR, td_power

    def extract(self, wav: np.ndarray, centers_samp: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Extract exact 3-band multi-res Parseval Bloch-6 tensor & parallel native-dBFS observables."""
        n = len(wav)
        if centers_samp is None:
            centers = np.arange(0, n, self.hop, dtype=np.int64)
            if len(centers) == 0:
                centers = np.array([0], dtype=np.int64)
        else:
            centers = np.asarray(centers_samp, dtype=np.int64)
        T = len(centers)
        V_mr = np.zeros((T, 6, 2 * N_B), dtype=np.float64)

        # Short-window direct energy & IC (46 ms exact causal clock!)
        L_s, _ = self.specs["short"]
        w_s = self.wins["short"]
        w_s_e = float(np.sum(w_s * w_s))
        half_s = L_s // 2
        xp_s = np.pad(wav, ((half_s, L_s - half_s), (0, 0)), mode="constant")
        E_short_lin = np.empty(T, dtype=np.float64)
        IC_short = np.empty(T, dtype=np.float64)
        for ti, c in enumerate(centers):
            st = int(c)
            sl = xp_s[st : st + L_s, 0] * w_s
            sr_ = xp_s[st : st + L_s, 1] * w_s
            el = float(np.sum(sl * sl))
            er = float(np.sum(sr_ * sr_))
            E_short_lin[ti] = 0.5 * (el + er) / w_s_e
            cross = float(np.sum(sl * sr_))
            IC_short[ti] = abs(cross) / max(math.sqrt(el * er), 1e-30)
        E_short_dbfs = 10.0 * np.log10(np.maximum(E_short_lin, 1e-30) / (FS_REF * FS_REF))

        P_short_mid: Optional[np.ndarray] = None
        E_long_td: Optional[np.ndarray] = None
        mid_b_min = np.zeros((T, N_B), dtype=np.float64)
        for rname in ("low", "mid", "short"):
            ZL, ZR, td_pow = self._frame_stft_batch(wav, centers, rname)
            if rname == "low":
                E_long_td = td_pow
            P6 = _bloch6_from_z(ZL, ZR, self.scales[rname])  # (6, T, nb)
            if rname == "short":
                P_short_mid = P6[2]  # (T, nb_short) Mid channel Parseval power
            Mh = self.Mh[rname]  # (nr, nb)
            Mb = self.Mb[rname]
            idx = self.res_idx[rname]
            for ch in range(6):
                # (T, nb) @ (nb, nr) -> (T, nr)
                V_mr[:, ch, idx] = P6[ch] @ Mh.T
                V_mr[:, ch, N_B + idx] = P6[ch] @ Mb.T
            # Quieter flanking side min(bg1, bg2) for TBCR_db (#200 #1: immune to adjacent chord tones!)
            mid_b_min[:, idx] = np.minimum(P6[2] @ self.Mb1[rname].T, P6[2] @ self.Mb2[rname].T)

        assert E_long_td is not None
        E_mr_lin = np.sum(V_mr[:, 2, :N_B], axis=1)
        # Pre-EQ raw Mid harmonic powers & symmetric equal-Hz TBCR (dB) on exact multi-res harmonic bands (T, 49, 4)
        # (Symmetric Mb guarantees monotonic sidelobe slopes from adjacent notes NEVER fake local peaks!)
        P_raw_db = np.full((T, N_KEYS, 4), -200.0, dtype=np.float64)
        TBCR_db = np.full((T, N_KEYS, 4), -20.0, dtype=np.float64)
        mid_h = V_mr[:, 2, :N_B]
        mid_b = V_mr[:, 2, N_B:]
        for ki in range(N_KEYS):
            for hi in range(4):
                bj = int(self.key_h_band[ki, hi])
                if bj >= 0:
                    ph = mid_h[:, bj]
                    pb = mid_b[:, bj]
                    P_raw_db[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / (FS_REF * FS_REF))
                    TBCR_db[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / np.maximum(pb, 1e-30))

        # Short-window (46 ms) per-key tonal harmonic power (T, 49, n_short_h) for coherent re-strike & onset refinement
        P_short_kh = np.full((T, N_KEYS, self.n_short_h), -200.0, dtype=np.float64)
        TB_short_kh = np.full((T, N_KEYS, self.n_short_h), -20.0, dtype=np.float64)
        assert P_short_mid is not None
        for ki in range(N_KEYS):
            for hi, (lo, hi_b, b1_lo, b1_hi, b2_lo, b2_hi) in enumerate(self.short_h_bins[ki]):
                if hi >= self.n_short_h:
                    break
                ph = np.sum(P_short_mid[:, lo : hi_b + 1], axis=1)
                bg1 = np.sum(P_short_mid[:, b1_lo : b1_hi + 1], axis=1) / float(max(b1_hi - b1_lo + 1, 1))
                bg2 = np.sum(P_short_mid[:, b2_lo : b2_hi + 1], axis=1) / float(max(b2_hi - b2_lo + 1, 1))
                # Use quieter flanking side (robust to adjacent chord tones!) scaled to exact harmonic bin count
                bg = np.maximum(np.minimum(bg1, bg2), 1e-30) * float(hi_b - lo + 1)
                P_short_kh[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / (FS_REF * FS_REF))
                TB_short_kh[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / bg)

        return {
            "sr": self.sr,
            "centers_samp": centers,
            "time_s": centers.astype(np.float64) / float(self.sr),
            "V_mr": V_mr,
            "E_short_lin": E_short_lin,
            "E_short_dbfs": E_short_dbfs,
            "E_long_td": E_long_td,
            "E_mr_lin": E_mr_lin,
            "IC_short": IC_short,
            "P_raw_db": P_raw_db,
            "TBCR_db": TBCR_db,
            "P_short_kh": P_short_kh,
            "TB_short_kh": TB_short_kh,
        }


# =============================================================================
# 2. EXACT `worker_s04` `M1_cos6` BETA=0.5 SOLVER (EXACT 0.5x/2.0x SCALE INVARIANT!)
# =============================================================================
def _beta_loss_raw_sum(v_t: np.ndarray, v_hat: np.ndarray) -> float:
    """Exact beta=0.5 divergence `sum(2 * (sqrt(v) - sqrt(vh))^2 / sqrt(vh))` — homogeneous of degree +0.5!"""
    sv = np.sqrt(np.maximum(v_t, 1e-30))
    sh = np.sqrt(np.maximum(v_hat, 1e-30))
    return float(np.sum(2.0 * ((sv - sh) ** 2) / sh))


def _fit_beta05_mm_vec(
    v_flat: np.ndarray,
    W_cols: np.ndarray,
    floor: float,
    w_init: Optional[np.ndarray] = None,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    """Exact monotone MM for beta=0.5 divergence `D_0.5(v || W w + floor)` matching `worker_s04.py`."""
    n_c = W_cols.shape[1]
    if n_c == 0:
        return _beta_loss_raw_sum(v_flat, np.full_like(v_flat, floor)), np.zeros(0, dtype=np.float64)
    if w_init is not None and w_init.shape == (n_c,):
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(np.maximum(v_flat - floor, 0.0))) + 1e-30
        col_s = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / n_c) / col_s, 1e-15)
    prev_loss = float("inf")
    for it in range(max_iter):
        vh = W_cols @ w + floor
        inv_s = 1.0 / np.sqrt(vh)
        num = W_cols.T @ (v_flat * (inv_s * inv_s * inv_s))
        den = W_cols.T @ inv_s + 1e-30
        w = np.maximum(w * ((np.maximum(num, 0.0) / den) ** (2.0 / 3.0)), 1e-15)
        if (it + 1) % 10 == 0 or it == max_iter - 1:
            loss = _beta_loss_raw_sum(v_flat, W_cols @ w + floor)
            if abs(prev_loss - loss) <= tol * max(1.0, abs(loss)):
                return loss, w
            prev_loss = loss
    return _beta_loss_raw_sum(v_flat, W_cols @ w + floor), w


def _fit_m1_cos6_frame(
    v6: np.ndarray,  # (6, 2*N_B)
    W_cols: np.ndarray,  # (6*2*N_B, K_cols)
    fl: float,
    theta_init: Optional[np.ndarray] = None,
    w_init: Optional[np.ndarray] = None,
    n_outer: int = 5,
    mm_per_outer: int = 15,
) -> Dict[str, Any]:
    """Exact `0.5x`-scale-invariant `M1_cos6` beta=0.5 Bloch-6 + smooth EQ `g(f)=exp(Psi theta)` on 1 frame."""
    v_flat = v6.reshape(-1) + fl
    z_glob = max(float(np.sum(np.sqrt(v_flat))), 1e-30)
    theta = np.zeros(6, dtype=np.float64) if (theta_init is None or len(theta_init) != 6) else theta_init.astype(np.float64, copy=True)
    K = W_cols.shape[1]
    if w_init is not None and len(w_init) == K:
        w = np.maximum(w_init.astype(np.float64, copy=True), 1e-15)
    else:
        v_sum = float(np.sum(np.maximum(v_flat - fl, 0.0))) + 1e-30
        col_s = np.sum(W_cols, axis=0) + 1e-30
        w = np.maximum((v_sum / max(K, 1)) / col_s, 1e-15)

    V3 = v_flat.reshape(6, 2, N_B)

    def _eval_J(u_flat: np.ndarray, th: np.ndarray) -> Tuple[float, float, np.ndarray]:
        eta = np.clip(PSI_COS6 @ th, -ETA_CAP, ETA_CAP)
        g = np.exp(eta)
        g_2b = np.concatenate([g, g])
        g_flat = np.tile(g_2b, 6)
        data_n = _beta_loss_raw_sum(v_flat, g_flat * u_flat + fl) / z_glob
        pen = 0.5 * MU_COS6 * float(th @ (OMEGA_COS6 @ th))
        return data_n + pen, data_n, g

    g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
    for _ in range(n_outer):
        g_flat = np.tile(np.concatenate([g, g]), 6)
        _, w = _fit_beta05_mm_vec(v_flat, W_cols * g_flat[:, None], fl, w_init=w, max_iter=mm_per_outer, tol=1e-6)
        u_flat = W_cols @ w
        u3 = u_flat.reshape(6, 2, N_B)
        J_cur, _, g = _eval_J(u_flat, theta)
        for _nt in range(2):
            Vh3 = g[None, None, :] * u3 + fl
            inv32 = Vh3 ** (-1.5)
            r_b = g * np.sum(u3 * inv32 * (Vh3 - V3), axis=(0, 1))
            h_b = 0.5 * g * np.sum(u3 * inv32 * (Vh3 + V3), axis=(0, 1))
            grad = (PSI_COS6.T @ r_b) / z_glob + MU_COS6 * (OMEGA_COS6 @ theta)
            H = (PSI_COS6.T * (h_b / z_glob)[None, :]) @ PSI_COS6 + MU_COS6 * OMEGA_COS6 + 1e-6 * np.eye(6)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            improved = False
            while alpha >= 0.0625:
                th_try = theta - alpha * step
                J_try, _, g_try = _eval_J(u_flat, th_try)
                if J_try <= J_cur + 1e-12:
                    theta, J_cur, g = th_try, J_try, g_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break

    g_2b = np.concatenate([g, g])
    g_flat = np.tile(g_2b, 6)
    _, w = _fit_beta05_mm_vec(v_flat, W_cols * g_flat[:, None], fl, w_init=w, max_iter=20, tol=1e-6)
    u_flat = W_cols @ w
    J_fin, L_data, g_fin = _eval_J(u_flat, theta)
    g_2b = np.concatenate([g_fin, g_fin])
    V_hat = g_2b[None, :] * u_flat.reshape(6, 2 * N_B) + fl
    return {
        "J": J_fin,
        "L_data": L_data,
        "theta": theta,
        "g_2b": g_2b,
        "w": w,
        "V_hat": V_hat,
        "z_glob": z_glob,
    }


def _eval_beta05_weighted_bands(v6: np.ndarray, V_hat: np.ndarray, fl: float, w_b: np.ndarray) -> np.ndarray:
    """Return per-band (`2*N_B`,) exact beta=0.5 divergence weighted by `w_b` (exact degree +0.5)."""
    sv = np.sqrt(np.maximum(v6 + fl, 1e-30))
    sh = np.sqrt(np.maximum(V_hat, 1e-30))
    d_6b = 2.0 * ((sv - sh) ** 2) / sh
    return np.sum(d_6b, axis=0) * w_b


# =============================================================================
# 3. SINGLE-PANEL PUBLIC ENROLLMENT CALIBRATION (FIXED 49-KEY SPECTRAL BASIS)
# =============================================================================
def _identify_constituents_mr(segs10: List[np.ndarray]) -> Tuple[List[int], Dict[int, Set[int]]]:
    n = len(segs10)
    assert n == 10
    norms = [float(np.linalg.norm(w)) for w in segs10]
    sum_of: Dict[int, Set[int]] = {}
    for k in range(n):
        for i in range(n):
            if i == k:
                continue
            for j in range(i + 1, n):
                if j == k:
                    continue
                if float(np.linalg.norm(segs10[k] - (segs10[i] + segs10[j]))) / max(norms[k], 1e-30) < 1e-4:
                    sum_of[k] = {i, j}
                    break
            if k in sum_of:
                break
    bases = [i for i in range(n) if i not in sum_of]
    assert len(bases) == 4
    cmap = {i: ({i} if i in bases else set(sum_of[i])) for i in range(n)}
    return bases, cmap


def calibrate_s1_panel(
    segs_667: List[np.ndarray],
    book: np.ndarray,
    bank48: MultiResParsevalBank,
) -> Dict[str, Any]:
    """Calibrate fixed 49-key spectral basis `W_k^spec` + single-panel `S1a` thresholds (`0` blind queries!)."""
    t0 = time.perf_counter()
    by_lbl: Dict[Tuple[int, ...], List[int]] = {}
    for i in range(len(book)):
        ks = tuple(int(k + MIDI_LO) for k in np.flatnonzero(book[i] > 0.5))
        by_lbl.setdefault(ks, []).append(i)

    # Extract sustained centroid [0.10 s .. 0.62 s] on 5 evenly spaced multi-res Parseval centers per take
    enr_centers = np.array([int(t * 48000) for t in (0.12, 0.24, 0.36, 0.48, 0.60)], dtype=np.int64)
    V_enr: Dict[int, np.ndarray] = {}
    P_raw_enr: Dict[int, np.ndarray] = {}
    TB_enr: Dict[int, np.ndarray] = {}
    sf_enr: Dict[int, float] = {}
    for i, s in enumerate(segs_667):
        mid = (s[:, 0] + s[:, 1]) * 0.7071067811865475
        side = (s[:, 1] - s[:, 0]) * 0.7071067811865475
        em, es = float(np.sum(mid * mid)), float(np.sum(side * side))
        sf_enr[i] = es / max(em + es, 1e-30)
        if i == 666:  # empty control
            V_enr[i] = np.zeros((6, 2 * N_B), dtype=np.float64)
            continue
        # Only need single-key rows (490) for W_k^spec & single-panel LOAO calibration!
        if len(np.flatnonzero(book[i] > 0.5)) == 1:
            ex = bank48.extract(s, centers_samp=enr_centers)
            V_enr[i] = np.mean(ex["V_mr"], axis=0)  # (6, 2*N_B)
            P_raw_enr[i] = np.median(ex["P_raw_db"], axis=0)  # (49, 4)
            TB_enr[i] = np.median(ex["TBCR_db"], axis=0)  # (49, 4)

    bases_k: Dict[int, List[int]] = {}
    cmap_k: Dict[int, Dict[int, Set[int]]] = {}
    W_spec: Dict[int, np.ndarray] = {}
    W_base: Dict[int, np.ndarray] = {}
    bmask_harm: Dict[int, np.ndarray] = {}
    bmask_guard: Dict[int, np.ndarray] = {}
    bmask_w2: Dict[int, np.ndarray] = {}
    bmask_full: Dict[int, np.ndarray] = {}
    floor_h1: Dict[int, float] = {}
    h1_panel_rels: List[float] = []
    ko_clav: Dict[int, List[int]] = {}
    ko_mk80: Dict[int, List[int]] = {}

    for ki, k in enumerate(ALL_PITCHES):
        idxs = by_lbl[(k,)]
        bases_k[k], cmap_k[k] = _identify_constituents_mr([segs_667[i] for i in idxs])
        cols = np.stack([V_enr[i].reshape(-1) for i in idxs], axis=1)  # (6*2*N_B, 10)
        # Unit-normalize each column so W_k^spec carries pure spectral/stereo shape (exact 0.5x invariance!)
        col_norm = np.maximum(np.sum(cols, axis=0, keepdims=True), 1e-30)
        W_spec[k] = cols / col_norm
        W_base[k] = W_spec[k][:, bases_k[k]]

        # LOIO keep_override column indices
        c_cols, m_cols = [], []
        for pos, idx in enumerate(idxs):
            cset = cmap_k[k][pos]
            if len(cset) == 1:
                (c_cols if sf_enr[idx] < 1e-10 else m_cols).append(pos)
            else:
                bl = sorted(cset)
                s0 = sf_enr[idxs[bl[0]]] >= 1e-10
                s1 = sf_enr[idxs[bl[1]]] >= 1e-10
                if (not s0) and (not s1):
                    c_cols.append(pos)
                elif s0 and s1:
                    m_cols.append(pos)
        ko_clav[k] = c_cols
        ko_mk80[k] = m_cols

        # Strictly 1 band per harmonic in bmask_harm (so drop-max dt_soft NEVER double-counts 1 peak!),
        # plus wider +-1.8% collision mask bmask_guard for s_harm_mask main-lobe shoulder exclusion!
        f0 = midi_to_hz(k)
        hm = np.zeros(2 * N_B, dtype=bool)
        gm = np.zeros(2 * N_B, dtype=bool)
        w2m = np.zeros(2 * N_B, dtype=bool)
        for h in range(1, 13):
            fh = h * f0
            if fh > 4800.0:
                break
            tol_hz = max(2.5, fh * 0.018)
            j = int(np.argmin(np.abs(R1_CENTERS - fh)))
            if abs(R1_CENTERS[j] - fh) <= tol_hz:
                hm[j] = True
                if h in (1, 3, 5):
                    w2m[j] = True
            hits = np.flatnonzero(np.abs(R1_CENTERS - fh) <= tol_hz)
            if hits.size > 0:
                gm[hits] = True
        bmask_harm[k] = hm
        bmask_guard[k] = gm
        bmask_w2[k] = w2m

        # Full mask: harmonics where max atomic base has TBCR >= 15 dB (captures stiff upper partials!)
        fm = hm.copy()
        for bp in bases_k[k]:
            v6 = V_enr[idxs[bp]]
            tb = 10.0 * np.log10(np.maximum(v6[2, :N_B], 1e-30) / np.maximum(v6[2, N_B:], 1e-30))
            fm[:N_B] |= (tb >= 15.0)
        bmask_full[k] = fm

        # Collect raw pre-EQ h1 relative to max(h2, h3) across all atomic bases on this panel (#194!)
        for bp in bases_k[k]:
            pr = P_raw_enr[idxs[bp]][ki]  # (h1, h2, h3, h5)
            h1_panel_rels.append(float(pr[0] - max(pr[1], pr[2])))

    # Flat single-panel calibrated pre-EQ fundamental floor capped <= -33.0 dB (#194 + #198 E3 + #201 #3):
    # Clears 980/980 real Clavinet pickup-null singles cross-bank while rejecting 6/6 fifth-to-bass hijacks (-39.4..-69.2 dB)!
    flat_floor_h1 = min(float(min(h1_panel_rels) - 4.5), -33.0)
    for k in ALL_PITCHES:
        floor_h1[k] = flat_floor_h1

    # Single-panel LOAO calibration on all 49*4 = 196 atomic singles (`|S|=1 -> sqrt(1)=1.0`!)
    card_null, foc_null, trim_null, r2_card_null, r2_w2_null = [], [], [], [], []
    for ki, k in enumerate(ALL_PITCHES):
        idxs = by_lbl[(k,)]
        for bp in bases_k[k]:
            idx = idxs[bp]
            v6 = V_enr[idx]
            fl = max(float(np.mean(v6[2])) * 1e-4, 1e-12)
            keep = [p for p in range(10) if not (cmap_k[k][p] & cmap_k[k][bp])]
            W1 = W_spec[k][:, keep]
            fit1 = _fit_m1_cos6_frame(v6, W1, fl, n_outer=5, mm_per_outer=14)
            rho = np.clip(1.0 - fit1["V_hat"][2] / (v6[2] + fl), 0.0, 1.0)
            best_card, best_foc, best_trim = 0.0, 0.0, 0.0
            cand_sc = []
            for k2 in ALL_PITCHES:
                if k2 == k or (k2 - k) in (12, 24):
                    continue
                u = bmask_harm[k2] & ~bmask_full[k]
                n_u = int(np.sum(u))
                if n_u < 2:
                    continue
                sc = float(np.sum(rho[u] * np.sqrt(v6[2, u]))) / math.sqrt(float(n_u))
                cand_sc.append((sc, k2))
            cand_sc.sort(reverse=True)
            for _, k2 in cand_sc[:3]:
                W12 = np.concatenate([W1, W_spec[k2]], axis=1)
                fit12 = _fit_m1_cos6_frame(v6, W12, fl, theta_init=fit1["theta"], n_outer=4, mm_per_outer=14)
                dj_card = max(0.0, fit1["J"] - fit12["J"])  # sqrt(|S|=1) == 1.0
                g_f = np.tile(fit12["g_2b"], 6)
                _, w1_frz = _fit_beta05_mm_vec(v6.reshape(-1) + fl, W1 * g_f[:, None], fl, max_iter=30, tol=1e-5)
                V1_frz = fit12["g_2b"][None, :] * (W1 @ w1_frz).reshape(6, 2 * N_B) + fl
                u_mask = bmask_harm[k2]
                w_soft = rho * u_mask.astype(np.float64)
                d_before = _eval_beta05_weighted_bands(v6, V1_frz, fl, w_soft)
                d_after = _eval_beta05_weighted_bands(v6, fit12["V_hat"], fl, w_soft)
                gains = np.maximum(d_before - d_after, 0.0)[u_mask]
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.15 * fit12["z_glob"], 1e-30)
                df_soft = float(np.sum(gains)) / zf
                dt_soft = float(np.sum(gains) - np.max(gains)) / zf if gains.size >= 2 else 0.0
                best_card = max(best_card, dj_card)
                best_foc = max(best_foc, df_soft)
                best_trim = max(best_trim, dt_soft)
            card_null.append(best_card)
            foc_null.append(best_foc)
            trim_null.append(best_trim)

            # Single-panel r=2 octave null with frozen-g focused `{2,6,10}` (`h={1,3,5}` of k+12) witness (#198 E4, #202 #2)!
            if k + 12 <= MIDI_HI:
                ku = k + 12
                W_oct = np.concatenate([W1, W_spec[ku]], axis=1)
                fit_o = _fit_m1_cos6_frame(v6, W_oct, fl, theta_init=fit1["theta"], n_outer=4, mm_per_outer=14)
                r2_card_null.append(max(0.0, fit1["J"] - fit_o["J"]))
                g_fo = np.tile(fit_o["g_2b"], 6)
                _, w1_fo = _fit_beta05_mm_vec(v6.reshape(-1) + fl, W1 * g_fo[:, None], fl, max_iter=30, tol=1e-5)
                V1_fo = fit_o["g_2b"][None, :] * (W1 @ w1_fo).reshape(6, 2 * N_B) + fl
                u_w2 = bmask_w2[ku]
                if int(np.sum(u_w2)) >= 1:
                    d_bo = _eval_beta05_weighted_bands(v6, V1_fo, fl, u_w2.astype(np.float64))
                    d_ao = _eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, u_w2.astype(np.float64))
                    go = np.maximum(d_bo - d_ao, 0.0)[u_w2]
                    zo = max(float(np.sum(np.sqrt((v6 + fl)[:, u_w2]))), 0.15 * fit_o["z_glob"], 1e-30)
                    r2_w2_null.append(float(np.sum(go)) / zo)

    tau_card = max(0.025, float(np.percentile(card_null, 95)) * 1.45)
    tau_foc_soft = max(0.05, float(np.percentile(foc_null, 95)) * 1.45)
    tau_trim_soft = max(0.015, float(np.percentile(trim_null, 95)) * 1.45)
    # Joint (dj_card AND df_w2) octave gate calibrated strictly from single-panel LOAO (replaces inflated unfocused 0.733!)
    tau_r2_s1 = max(0.045, float(np.percentile(r2_card_null, 95)) * 1.15)
    tau_r2_w2 = max(0.040, float(np.percentile(r2_w2_null, 95)) * 1.35) if r2_w2_null else 0.12

    return {
        "W_spec": W_spec,
        "W_base": W_base,
        "bmask_harm": bmask_harm,
        "bmask_guard": bmask_guard,
        "bmask_w2": bmask_w2,
        "bmask_full": bmask_full,
        "floor_h1": floor_h1,
        "flat_floor_h1": round(flat_floor_h1, 3),
        "keep_override": {"full": None, "clav_only": ko_clav, "mk80_only": ko_mk80},
        "tau_card": round(tau_card, 5),
        "tau_foc_soft": round(tau_foc_soft, 5),
        "tau_trim_soft": round(tau_trim_soft, 5),
        "tau_r2_s1": round(tau_r2_s1, 5),
        "tau_r2_w2": round(tau_r2_w2, 5),
        "cal_wall_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 4. RUNG `S1a` — MEMORYLESS MULTI-RES ACTIVE-SET (|S| <= 8) + COALITION CURE
# =============================================================================
def infer_frame_s1a(
    v6: np.ndarray,
    p_raw_db: np.ndarray,  # (49, 4) for h in (1, 2, 3, 5)
    tbcr_db: np.ndarray,   # (49, 4) min-flank TBCR
    cal: Dict[str, Any],
    keep_override: Optional[Dict[int, List[int]]] = None,
    max_poly: int = 8,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
    """Memoryless single-frame `S1a` active-set inference (`|S| <= 8`, soft residual + 2-layer coalition cure)."""
    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    mid_e = float(np.sum(v6[2, :N_B]))
    if mid_e <= 1e-24:
        return [], scores, None

    W_spec = cal["W_spec"]
    W_base = cal.get("W_base", W_spec)
    bmask_harm = cal["bmask_harm"]
    bmask_guard = cal.get("bmask_guard", bmask_harm)
    bmask_w2 = cal.get("bmask_w2", bmask_harm)
    floor_h1 = cal["floor_h1"]
    tau_card = cal["tau_card"]
    tau_foc = cal["tau_foc_soft"]
    tau_trim = cal["tau_trim_soft"]
    tau_r2 = cal["tau_r2_s1"]
    tau_r2_w2 = cal.get("tau_r2_w2", 0.12)

    def _W(k: int) -> np.ndarray:
        if keep_override and k in keep_override:
            return W_spec[k][:, keep_override[k]]
        return W_spec[k]

    def _W_scr(k: int) -> np.ndarray:
        if keep_override and k in keep_override:
            return W_spec[k][:, keep_override[k]]
        return W_base[k]

    fl = max(float(np.mean(v6[2])) * 1e-4, 1e-12)

    # Layer A Pre-EQ Fundamental Gate (flat single-panel floor_h1 <= -33 dB) + min-flank Step-1 tonal feasibility
    feas_strict: List[int] = []
    feas_relaxed: List[int] = []
    h1_pass: Dict[int, bool] = {}
    h1_rel_map: Dict[int, float] = {}
    for ki, k in enumerate(ALL_PITCHES):
        tb1 = float(tbcr_db[ki, 0])
        odd_tbs = [float(tbcr_db[ki, j]) for j in (0, 2, 3) if tbcr_db[ki, j] > -19.0]
        tb_odd = float(np.median(odd_tbs)) if odd_tbs else -20.0
        h1_rel = float(p_raw_db[ki, 0] - max(float(p_raw_db[ki, 1]), float(p_raw_db[ki, 2])))
        h1_rel_map[k] = h1_rel
        ok_h1 = h1_rel >= floor_h1[k]
        h1_pass[k] = ok_h1
        if (tb1 >= 9.0 and tb_odd >= 10.0) or (tb1 >= 10.0 and h1_rel >= -5.0):
            feas_relaxed.append(k)
            if ok_h1:
                feas_strict.append(k)
    feas = feas_strict if feas_strict else feas_relaxed
    if not feas:
        return [], scores, None

    # Step 1: Screen top-8 via fast M0 on atomic bases, then pick Step-1 winner via smooth-EQ M1_cos6!
    v_flat = v6.reshape(-1) + fl
    z_f = max(float(np.sum(np.sqrt(v_flat))), 1e-30)
    m0_sc = {k: _fit_beta05_mm_vec(v_flat, _W_scr(k), fl, max_iter=20, tol=1e-4)[0] / z_f for k in feas}
    top8 = sorted(feas, key=lambda c: m0_sc[c])[:8]
    m1_fits = {k: _fit_m1_cos6_frame(v6, _W(k), fl, n_outer=5, mm_per_outer=14) for k in top8}
    k1 = min(top8, key=lambda c: m1_fits[c]["J"])
    other_j = [m1_fits[c]["J"] for c in top8 if c != k1]
    scores[k1 - MIDI_LO] = max(1e-3, (min(other_j) - m1_fits[k1]["J"]) * 10.0 if other_j else 10.0)

    S: List[int] = [k1]
    fit_S = m1_fits[k1]

    # Step 2: Iterative Soft-Residual Active-Set Addition up to `|S| <= max_poly` (8)
    # G01-S1c fixes (#198 E3, #200 #1, #202 #1/#2):
    # - NO pre-subtraction TBCR lockout (F-014!);
    # - Scale-normalized residual shortlist [:10];
    # - Pure-sine mk80_pp dt_soft rescue;
    # - T-A6-2 -32 dB relative h1 guard on upper_already_active;
    # - Joint (dj_card AND df_w2) frozen-g focused octave witness!
    while len(S) < max_poly:
        W_S = np.concatenate([_W(ka) for ka in S], axis=1)
        rho = np.clip(1.0 - fit_S["V_hat"][2] / (v6[2] + fl), 0.0, 1.0)
        res_h_post = np.maximum(v6[2, :N_B] - fit_S["V_hat"][2, :N_B], 0.0)
        res_b_post = np.maximum(v6[2, N_B:] - fit_S["V_hat"][2, N_B:], 0.0)
        s_harm_mask = np.zeros(N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka][:N_B]
        sqrt_card = math.sqrt(float(len(S)))
        max_act_h1_db = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        cands: List[Tuple[float, int]] = []
        for ki, k2 in enumerate(ALL_PITCHES):
            if k2 in S:
                continue
            is_up_oct = any((k2 - ka) in (12, 24) for ka in S)
            upper_already_active = ((k2 + 12) in S) or ((k2 + 19) in S)
            if not h1_pass[k2] and not is_up_oct:
                # #198 E3 / #197 T-A6-2 fix: allow pp lower octave under active ff upper ONLY if h1 is within -32 dB of active!
                if (not upper_already_active) or (float(p_raw_db[ki, 0]) < max_act_h1_db - 32.0):
                    continue
            if is_up_oct and float(tbcr_db[ki, 0]) < 3.0:
                continue
            u = bmask_harm[k2]
            n_u = int(np.sum(u))
            if n_u < 2:
                continue
            # Post-subtraction EXCLUSIVE residual tonal contrast (F-014 compliant!):
            # Checks ONLY k2's harmonics NOT already owned by S, using floored post-subtraction bg so over-subtraction
            # cannot zero the denominator; requires >= 2 tonal bands >= +4.8 dB OR clean pure h1 >= +10 dB!
            if not is_up_oct:
                u_excl = u[:N_B] & (~s_harm_mask)
                if np.any(u_excl):
                    bg_eff = np.maximum(res_b_post[u_excl], 0.25 * v6[2, N_B:][u_excl]) + fl
                    ratios = res_h_post[u_excl] / bg_eff
                    n_tonal = int(np.sum(ratios >= 3.0))
                    # Also require >= 1 of the lowest 3 exclusive partials (h1..h3) to beat post-subtraction bg
                    # (blocks high-harmonic alias ghosts like k=39 whose h1..h3 are pure noise while h5/h7 clip ripples!)
                    n_low_tonal = int(np.sum(ratios[:3] >= 3.0))
                    is_pure_h1 = (float(tbcr_db[ki, 0]) >= 10.0) and (h1_rel_map[k2] >= -10.0)
                    if (n_tonal < 2 or n_low_tonal < 1) and not is_pure_h1:
                        continue
            # Scale-normalized degree-+0.5 residual shortlist (#202 #2) so loud bass never buries quiet treble!
            sc_raw = float(np.sum(rho[u] * np.sqrt(v6[2, u]))) / math.sqrt(float(n_u))
            if sc_raw > 0.0:
                cands.append((sc_raw, k2))
        if not cands:
            break
        cands.sort(reverse=True)
        shortlist = [k2 for _, k2 in cands[:10]]
        for ka in S[:3]:
            ku = ka + 12
            if ku <= MIDI_HI and ku not in S and ku not in shortlist and float(tbcr_db[ku - MIDI_LO, 0]) >= 3.0:
                shortlist.append(ku)

        best_k: Optional[int] = None
        best_margin = -1e9
        best_fit = None
        for k2 in shortlist:
            is_up_oct = any((k2 - ka) in (12, 24) for ka in S)
            W_try = np.concatenate([W_S, _W(k2)], axis=1)
            fit_try = _fit_m1_cos6_frame(v6, W_try, fl, theta_init=fit_S["theta"], n_outer=4, mm_per_outer=14)
            dj_card = sqrt_card * (fit_S["J"] - fit_try["J"])

            g_f = np.tile(fit_try["g_2b"], 6)
            _, wS_frz = _fit_beta05_mm_vec(v_flat, W_S * g_f[:, None], fl, max_iter=30, tol=1e-5)
            VS_frz = fit_try["g_2b"][None, :] * (W_S @ wS_frz).reshape(6, 2 * N_B) + fl

            if is_up_oct:
                # Frozen-g focused `{2,6,10}` (`h={1,3,5}` of k2) octave witness!
                u_w2 = bmask_w2[k2]
                if int(np.sum(u_w2)) >= 1:
                    d_bo = _eval_beta05_weighted_bands(v6, VS_frz, fl, u_w2.astype(np.float64))
                    d_ao = _eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, u_w2.astype(np.float64))
                    go = np.maximum(d_bo - d_ao, 0.0)[u_w2]
                    zo = max(float(np.sum(np.sqrt((v6 + fl)[:, u_w2]))), 0.15 * fit_try["z_glob"] / sqrt_card, 1e-30)
                    df_w2 = float(np.sum(go)) / zo
                else:
                    df_w2 = 0.0
                m = min(dj_card - tau_r2, df_w2 - tau_r2_w2)
            else:
                u_mask = bmask_harm[k2]
                w_soft = rho * u_mask.astype(np.float64)
                d_bef = _eval_beta05_weighted_bands(v6, VS_frz, fl, w_soft)
                d_aft = _eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, w_soft)
                gains = np.maximum(d_bef - d_aft, 0.0)[u_mask]
                zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.15 * fit_try["z_glob"] / sqrt_card, 1e-30)
                df_soft = float(np.sum(gains)) / zf
                dt_soft = float(np.sum(gains) - np.max(gains)) / zf if gains.size >= 2 else 0.0
                # Standard multi-harmonic acceptance OR pure-sine mk80_pp rescue (#202 #1 catch!)
                # Level guard (>= max_act_h1_db - 24 dB) protects real -18 dB mk80_pp while blocking -28..-45 dB single-bin IMD sum/diff tones!
                m_std = min(dj_card - tau_card, df_soft - tau_foc, dt_soft - tau_trim)
                tb1_2 = float(tbcr_db[k2 - MIDI_LO, 0])
                p1_2 = float(p_raw_db[k2 - MIDI_LO, 0])
                if tb1_2 >= 15.0 and h1_rel_map[k2] >= -10.0 and p1_2 >= (max_act_h1_db - 24.0):
                    m_pure = min(dj_card - tau_card, df_soft - max(0.50, 2.5 * tau_foc))
                    m = max(m_std, m_pure)
                else:
                    m = m_std

            if m > 0.0 and m > best_margin:
                best_margin = m
                best_k = k2
                best_fit = fit_try
            elif scores[k2 - MIDI_LO] < 0.0:
                neg_m = min(m, -1e-6)
                if scores[k2 - MIDI_LO] == -1.0 or neg_m > scores[k2 - MIDI_LO]:
                    scores[k2 - MIDI_LO] = neg_m

        if best_k is None or best_fit is None:
            break
        S.append(best_k)
        fit_S = best_fit
        scores[best_k - MIDI_LO] = max(1e-3, best_margin * 10.0)

    # Step 3: Layer B — Complexity-Guarded `1-for-2` & `1-for-1` Sub-Harmonic Coalition Replacement
    changed = True
    while changed and len(S) <= max_poly:
        changed = False
        for kp in list(S):
            candidates_rep: List[Tuple[List[int], np.ndarray]] = []
            if kp + 19 <= MIDI_HI:
                S_12 = sorted(set([x for x in S if x != kp] + [kp + 12, kp + 19]))
                if len(S_12) <= max_poly:
                    u_12 = bmask_harm[kp] & ~(bmask_harm[kp + 12] | bmask_harm[kp + 19])
                    candidates_rep.append((S_12, u_12))
            if kp + 12 <= MIDI_HI:
                S_11 = sorted(set([x for x in S if x != kp] + [kp + 12]))
                if len(S_11) <= max_poly and S_11 != sorted(S):
                    u_11 = bmask_harm[kp] & ~bmask_harm[kp + 12]
                    candidates_rep.append((S_11, u_11))

            for S_rep, u_coal in candidates_rep:
                W_rep = np.concatenate([_W(ka) for ka in S_rep], axis=1)
                fit_rep = _fit_m1_cos6_frame(v6, W_rep, fl, theta_init=fit_S["theta"], n_outer=5, mm_per_outer=14)
                if fit_rep["J"] >= fit_S["J"] - TAU_COAL:
                    continue
                if int(np.sum(u_coal)) >= 1:
                    W_both = np.concatenate([W_rep, _W(kp)], axis=1)
                    fit_both = _fit_m1_cos6_frame(v6, W_both, fl, theta_init=fit_rep["theta"], n_outer=4, mm_per_outer=14)
                    dj_kp = math.sqrt(float(len(S_rep))) * (fit_rep["J"] - fit_both["J"])
                    g_f = np.tile(fit_both["g_2b"], 6)
                    _, wrep_frz = _fit_beta05_mm_vec(v_flat, W_rep * g_f[:, None], fl, max_iter=30, tol=1e-5)
                    Vrep_frz = fit_both["g_2b"][None, :] * (W_rep @ wrep_frz).reshape(6, 2 * N_B) + fl
                    d_bef = _eval_beta05_weighted_bands(v6, Vrep_frz, fl, u_coal.astype(np.float64))
                    d_aft = _eval_beta05_weighted_bands(v6, fit_both["V_hat"], fl, u_coal.astype(np.float64))
                    gains_u = np.maximum(d_bef - d_aft, 0.0)[u_coal]
                    zu = max(float(np.sum(np.sqrt((v6 + fl)[:, u_coal]))), 0.15 * fit_both["z_glob"] / math.sqrt(float(len(S_rep))), 1e-30)
                    df_untrimmed = float(np.sum(gains_u)) / zu
                    if h1_pass[kp] and (df_untrimmed >= tau_foc or dj_kp >= tau_card):
                        continue
                S = S_rep
                fit_S = fit_rep
                scores[kp - MIDI_LO] = -0.1
                for k_new in S_rep:
                    if scores[k_new - MIDI_LO] <= 1e-10:
                        scores[k_new - MIDI_LO] = 0.5
                changed = True
                break
            if changed:
                break

    # Step 4: Joint Leave-One-Out Backward Prune across all `|S| <= 8` under frozen joint `g_all^*`
    while len(S) > 1:
        g_f = np.tile(fit_S["g_2b"], 6)
        worst_k: Optional[int] = None
        worst_dj = 1e9
        sqrt_rest = math.sqrt(float(max(len(S) - 1, 1)))
        for km in S:
            rest = [x for x in S if x != km]
            W_rest = np.concatenate([_W(ka) for ka in rest], axis=1)
            l_rest, _ = _fit_beta05_mm_vec(v_flat, W_rest * g_f[:, None], fl, max_iter=30, tol=1e-5)
            dj_bwd = sqrt_rest * (l_rest / fit_S["z_glob"] - fit_S["L_data"])
            is_oct = any((km - ka) in (12, 24) for ka in rest)
            thr = (tau_r2 if is_oct else tau_card) * 0.75
            if dj_bwd < thr and dj_bwd < worst_dj:
                worst_dj = dj_bwd
                worst_k = km
        if worst_k is None:
            break
        S = [x for x in S if x != worst_k]
        scores[worst_k - MIDI_LO] = min(-1e-3, worst_dj - tau_card)
        W_S = np.concatenate([_W(ka) for ka in S], axis=1)
        fit_S = _fit_m1_cos6_frame(v6, W_S, fl, theta_init=fit_S["theta"], n_outer=4, mm_per_outer=14)

    # Extract each active key's ACTUAL fitted Mid spectral profile from fit_S (#199 #1 fix!)
    w_prof_by_k: Dict[int, np.ndarray] = {}
    if fit_S is not None and len(S) > 0:
        off = 0
        w_vec = fit_S["w"]
        for ka in S:
            Wk = _W(ka)
            nc = Wk.shape[1]
            if off + nc <= len(w_vec):
                prof = (Wk @ w_vec[off : off + nc]).reshape(6, 2 * N_B)[2]
                ps = float(np.sum(prof))
                if ps > 1e-30:
                    w_prof_by_k[ka] = prof / ps
            off += nc
        fit_S["w_prof_by_k"] = w_prof_by_k

    S = sorted(S)
    for j in range(N_KEYS):
        k = MIDI_LO + j
        if k in S and scores[j] <= 1e-10:
            scores[j] = 1e-3
        elif k not in S and scores[j] > 1e-10:
            scores[j] = -1e-3
    return S, scores, fit_S


# =============================================================================
# 5. RUNG `S1b` — CAUSAL AR-NMF STATE `H_k(t)` + `g_0(t)` + REST/TAIL GATE
# =============================================================================
def infer_track_s1b(
    wav: np.ndarray,
    bank: MultiResParsevalBank,
    cal: Dict[str, Any],
    keep_override: Optional[Dict[int, List[int]]] = None,
    max_poly: int = 8,
) -> Dict[str, Any]:
    """Causal 20 ms-hop AR-NMF state tracker (`G01-S1c`) preserving exact `0.5x/2.0x` invariance & confirmed events."""
    ex = bank.extract(wav)
    V_mr = ex["V_mr"]            # (T, 6, 2*N_B)
    E_s_db = ex["E_short_dbfs"]  # (T,)
    E_s_lin = ex["E_short_lin"]  # (T,)
    E_l_td = ex["E_long_td"]     # (T,) unit-matched 350 ms stereo TD power (#193 Bug #3!)
    IC_s = ex["IC_short"]        # (T,)
    P_raw = ex["P_raw_db"]       # (T, 49, 4)
    TB_raw = ex["TBCR_db"]       # (T, 49, 4)
    P_sh = ex["P_short_kh"]      # (T, 49, n_short_h)
    TB_sh = ex["TB_short_kh"]    # (T, 49, n_short_h)
    times = ex["time_s"]
    T = len(times)
    n_sh = bank.n_short_h
    idx_low = bank.res_idx["low"]

    W_spec = cal["W_spec"]
    bmask_harm = cal["bmask_harm"]

    def _W_mean(k: int) -> np.ndarray:
        W = W_spec[k][:, keep_override[k]] if (keep_override and k in keep_override) else W_spec[k]
        return np.mean(W, axis=1)  # (6*2*N_B,)

    W_proto = {k: _W_mean(k).reshape(6, 2 * N_B)[2] for k in ALL_PITCHES}  # fallback Mid template

    # 1. Exact 0.5x/2.0x-invariant Unit-Matched Pre-Echo & Silence Mask (Entry 031 E1: -115 dBFS numerical floor!)
    peak_e_all = float(np.max(E_s_db)) if T > 0 else -200.0
    abs_floor_db = max(-115.0, peak_e_all - 55.0)
    is_audio = (E_s_db > abs_floor_db) & (E_s_lin >= 1e-2 * np.maximum(E_l_td, 1e-30))

    # 2. Causal broadband & multi-harmonic onset triggers + next_onset_idx lookup (#199 #4 grace-note clamp!)
    dE = np.zeros(T, dtype=np.float64)
    if T > 1:
        dE[1:] = E_s_db[1:] - E_s_db[:-1]
    flux_pos = np.zeros(T, dtype=np.float64)
    if T > 1:
        dp = np.maximum(P_sh[1:] - P_sh[:-1], 0.0)
        tonal_m = (TB_sh[1:] >= 10.0) & (P_sh[1:] > max(abs_floor_db - 10.0, peak_e_all - 42.0))
        flux_pos[1:] = np.sum(dp * tonal_m, axis=(1, 2))

    is_onset_frame = np.zeros(T, dtype=bool)
    for t in range(T):
        if not is_audio[t]:
            continue
        if t == 0 or not is_audio[t - 1]:
            is_onset_frame[t] = True
        elif t >= 1 and is_onset_frame[t - 1]:
            # Refractory merge across 20 ms Hann attack ramp so 1 note onset = 1 trigger (never clamps t_eval to 0!)
            continue
        elif dE[t] >= 3.5:
            is_onset_frame[t] = True
        elif flux_pos[t] >= 45.0 and (t == 0 or flux_pos[t] >= flux_pos[t - 1]):
            is_onset_frame[t] = True

    next_onset_idx = np.full(T, T, dtype=np.int64)
    nxt = T
    for t in range(T - 1, -1, -1):
        next_onset_idx[t] = nxt
        if is_onset_frame[t]:
            nxt = t

    # 3. Causal State-Space Loop (`t = 0 .. T-1`)
    raw_scores_roll = np.full((T, N_KEYS), -1.0, dtype=np.float64)
    events: List[Dict[str, Any]] = []
    # active[k] = {"onset_t", "H", "H_peak", "P_sh_peak", "gamma", "miss", "w_prof", "from_restrike", "peak_sc"}
    active: Dict[int, Dict[str, Any]] = {}
    pending_low: Dict[int, int] = {}
    E_peak_rec = -200.0
    IC_peak_rec = 0.0
    # #200 #4 + #201 #2: 0.06 dB/20ms = 3.0 dB/s (tau ~ 2.8 s) so E_peak_rec never chases hall decay or Clavinet damper release!
    decay_per_step_db = 0.06
    last_full_solve_t = -10

    def _close_note(k: int, end_t: int) -> None:
        st = active.pop(k)
        dur_frames = max(0, end_t - st["onset_t"])
        # Entry 031 E2 + #199 #1: remove dead `or st["H_peak"] > 0.0`!
        # Keep >= 2 frames (>= 40 ms), OR 1-frame grace note cut directly by a subsequent onset frame!
        is_grace_cut = (dur_frames == 1) and (end_t < T) and bool(is_onset_frame[end_t])
        if dur_frames < 2 and not is_grace_cut:
            return
        on_t = int(st["onset_t"])
        off_t = int(max(on_t + 1, min(end_t, T)))
        on_s = round(float(times[on_t]), 4)
        off_s = round(float(min(len(wav) / bank.sr, times[min(off_t - 1, T - 1)] + HOP_S)), 4)
        # Coalesce < 80 ms accidental flicker gaps on same pitch if NOT from an explicit restrike (#199 #1!)
        if not st.get("from_restrike", False):
            for prev in reversed(events):
                if prev["pitch_midi"] == int(k):
                    if on_t - prev["_off_t"] <= 4:
                        prev["_off_t"] = max(prev["_off_t"], off_t)
                        prev["offset_s"] = max(prev["offset_s"], off_s)
                        prev["_peak_sc"] = max(prev["_peak_sc"], float(st.get("peak_sc", 0.5)))
                        return
                    break
        events.append({
            "pitch_midi": int(k),
            "onset_s": on_s,
            "offset_s": off_s,
            "_on_t": on_t,
            "_off_t": off_t,
            "_peak_sc": max(0.5, float(st.get("peak_sc", 0.5))),
        })

    for t in range(T):
        if not is_audio[t]:
            for k in list(active.keys()):
                _close_note(k, t)
            pending_low.clear()
            E_peak_rec = max(E_peak_rec - decay_per_step_db, -200.0)
            continue

        # Update recent direct-sound peak reference on rising energy (100% 0.5x/2.0x invariant!)
        if dE[t] > 1.5 or E_s_db[t] > E_peak_rec:
            E_peak_rec = max(E_peak_rec - decay_per_step_db, float(E_s_db[t]))
            IC_peak_rec = max(IC_peak_rec * 0.99, float(IC_s[t]))
        else:
            E_peak_rec = max(E_peak_rec - decay_per_step_db, -200.0)

        L_rel = float(E_s_db[t] - E_peak_rec)
        dIC = float(IC_s[t] - IC_peak_rec)

        # Smooth-only common-mode subtraction (#197 #4 + #201 #5):
        # Absorbs smooth 5 Hz +-3.5 dB tremolo & 110 ms kick-ducking (0% splits!) while letting impulsive restrikes break through!
        is_smooth_mod = (
            t >= 3
            and max(abs(dE[t] - dE[t - 1]), abs(dE[t - 1] - dE[t - 2])) < 2.2
            and dE[t] < 3.0
        )
        g0_pos_db = float(np.clip(E_s_db[t] - E_s_db[t - 2], 0.0, 4.5)) if (is_smooth_mod and t >= 2) else 0.0

        # Localized per-key positive multi-harmonic tonal innovation above smooth common-mode gain!
        innov_floor_db = max(abs_floor_db - 10.0, peak_e_all - 42.0)
        innov_keys: Set[int] = set()
        if t >= 2:
            for ki, k in enumerate(ALL_PITCHES):
                n_j = 0
                for hi in range(n_sh):
                    if P_sh[t, ki, hi] <= innov_floor_db:
                        continue
                    dp_h = float(P_sh[t, ki, hi] - P_sh[t - 2, ki, hi]) - g0_pos_db
                    if dp_h >= 5.0 and float(TB_sh[t, ki, hi]) >= 12.0:
                        n_j += 1
                if n_j >= 2:
                    innov_keys.add(k)

        # Decaying-tail & reverb-rest classification (#197 #1, #198 E5, #200 #4, #201 #2):
        # NEVER forcibly closes active notes (each closes vs OWN H_k_peak), and NEVER admits NEW pitches onto decaying tails!
        in_reverb_rest = (
            (dE[t] <= 0.4 and L_rel <= -18.0)
            or (dE[t] <= 0.1 and L_rel <= -14.0 and dIC <= -0.20)
        )
        is_decaying_tail = (dE[t] <= 0.4 and L_rel <= -8.0) or in_reverb_rest
        suppress_new_pitches = is_decaying_tail and (len(innov_keys) == 0) and (not is_onset_frame[t])

        v6 = V_mr[t]
        v_mid = v6[2]

        # Predict causal AR-NMF tail using each active note's actual fitted spectral profile!
        if active:
            tail_raw = np.zeros(2 * N_B, dtype=np.float64)
            for k, st in active.items():
                tail_raw += st["w_prof"] * (st["gamma"] * st["H"])
            act_mask = np.zeros(2 * N_B, dtype=bool)
            for k in active:
                act_mask |= bmask_harm[k]
            num_g = float(np.sum(v_mid[act_mask]))
            den_g = max(float(np.sum(tail_raw[act_mask])), 1e-30)
            g_0 = float(np.clip(num_g / den_g, 10.0 ** (-0.30), 10.0 ** 0.25))
            V_tail_mid = g_0 * tail_raw
            resid_pos = np.maximum(v_mid[:N_B] - V_tail_mid[:N_B], 0.0)
            resid_frac = float(np.sum(resid_pos)) / max(float(np.sum(v_mid[:N_B])), 1e-30)
        else:
            g_0 = 1.0
            V_tail_mid = np.zeros(2 * N_B, dtype=np.float64)
            resid_frac = 1.0

        # Pure decaying/reverb tail with zero active notes & zero innovation -> silence (`0/13` Plate/Hall rest FPs!)
        if suppress_new_pitches and not active:
            pending_low.clear()
            continue

        # Decide whether to run full `S1a` active-set update at frame `t` (Entry 031 E5: skip redundant decaying-tail solves
        # and NEVER run a mid-phrase steady-state solve 20 ms BEFORE an imminent onset phase-discontinuity edge!)
        imminent_onset = bool(active) and (not is_onset_frame[t]) and (
            (t + 1 < T and bool(is_onset_frame[t + 1])) or (t + 2 < T and bool(is_onset_frame[t + 2]))
        )
        new_innov_keys = innov_keys - set(active.keys())
        need_solve = (not suppress_new_pitches) and (not imminent_onset) and (
            (not active)
            or is_onset_frame[t]
            or (len(new_innov_keys) > 0)
            or ((not is_decaying_tail) and resid_frac >= 0.26 and (t - last_full_solve_t) >= 3)
            or ((not is_decaying_tail) and (t - last_full_solve_t) >= 10)
        )

        if need_solve:
            # Post-transient attack eval (+40 ms = 2 frames clear of 0..35 ms hammer/step transient),
            # clamped cleanly before next onset so 30-35 ms staggers/grace notes are NEVER stepped past (#199 #4)!
            t_eval = t
            if is_onset_frame[t]:
                t_cand = min(t + 2, int(next_onset_idx[t]) - 1, T - 1)
                if t_cand > t and is_audio[t_cand]:
                    t_eval = t_cand
            S_pred, sc_pred, fit_pred = infer_frame_s1a(
                V_mr[t_eval], P_raw[t_eval], TB_raw[t_eval], cal, keep_override=keep_override, max_poly=max_poly
            )

            # Causal L_mid + L_short Pre-Onset Differential Check (ONLY when NOT a same-pitch restrike of an active key!)
            is_active_restrike = any(ka in innov_keys for ka in active) or (
                t >= 2
                and any(
                    sum(
                        1 for hi in range(n_sh)
                        if P_sh[t_eval, ka - MIDI_LO, hi] > innov_floor_db
                        and (P_sh[t_eval, ka - MIDI_LO, hi] - P_sh[t - 2, ka - MIDI_LO, hi] - g0_pos_db) >= 4.5
                    ) >= 2
                    for ka in active
                )
            )
            if active and (not is_active_restrike) and (is_onset_frame[t] or len(new_innov_keys) > 0) and t >= 2 and is_audio[t - 2]:
                v_diff = np.maximum(V_mr[t_eval] - 0.92 * V_mr[t - 2], 0.0)
                youngest_dt = min(t - st["onset_t"] for st in active.values())
                if youngest_dt < 15:  # < 300 ms: zero out centered 350 ms low bands to avoid self-cancellation!
                    v_diff[:, idx_low] = 0.0
                    v_diff[:, N_B + idx_low] = 0.0
                if float(np.sum(v_diff[2, :N_B])) >= 0.015 * float(np.sum(V_mr[t_eval][2, :N_B])):
                    S_diff, sc_diff, _ = infer_frame_s1a(
                        v_diff, P_raw[t_eval], TB_raw[t_eval], cal, keep_override=keep_override, max_poly=4
                    )
                    for kd in S_diff:
                        if kd not in S_pred and len(S_pred) < max_poly:
                            ki_d = kd - MIDI_LO
                            jumps = sum(
                                1 for hi in range(n_sh)
                                if P_sh[t_eval, ki_d, hi] > innov_floor_db
                                and (P_sh[t_eval, ki_d, hi] - P_sh[t - 2, ki_d, hi] - g0_pos_db) >= 4.5
                                and TB_sh[t_eval, ki_d, hi] >= 11.0
                            )
                            if jumps >= 2:
                                S_pred = sorted(S_pred + [kd])
                                sc_pred[ki_d] = max(sc_pred[ki_d], float(sc_diff[ki_d]), 0.5)

            raw_scores_roll[t] = sc_pred
            last_full_solve_t = t

            w_profs_fit = (fit_pred or {}).get("w_prof_by_k", {})
            had_active = len(active) > 0
            for k in S_pred:
                if k not in active:
                    # Tail admission guard (#197 #1): NEVER admit new pitch onto decaying tail without own tonal innovation!
                    if is_decaying_tail and (not is_onset_frame[t]) and (k not in innov_keys):
                        continue
                    ki = k - MIDI_LO
                    if had_active and k <= 59 and (not is_onset_frame[t]) and (k not in innov_keys):
                        has_short = any(
                            TB_sh[t, ki, hi] >= 8.0 and P_sh[t, ki, hi] > innov_floor_db
                            for hi in range(n_sh)
                        )
                        if not has_short:
                            pending_low[k] = pending_low.get(k, 0) + 1
                            if pending_low[k] < 6:
                                continue
                    pending_low.pop(k, None)
                    w_p = w_profs_fit.get(k, W_proto[k])
                    hm = bmask_harm[k]
                    h_est = float(np.sum(V_mr[t_eval, 2, hm])) / max(float(np.sum(w_p[hm])), 1e-30)
                    p_sh_pk = float(np.max(P_sh[t_eval, ki]))
                    active[k] = {
                        "onset_t": t,
                        "H": h_est,
                        "H_peak": h_est,
                        "P_sh_peak": p_sh_pk,
                        "gamma": 0.96,
                        "miss": 0,
                        "w_prof": w_p,
                        "from_restrike": False,
                        "peak_sc": float(sc_pred[ki]),
                    }
                else:
                    active[k]["peak_sc"] = max(active[k]["peak_sc"], float(sc_pred[k - MIDI_LO]))

            for kp in list(pending_low.keys()):
                if kp not in S_pred:
                    pending_low.pop(kp, None)

            # State-conditioned sustained retention (#199 #1, #202 #3):
            # Never prematurely close a still-strong sustained note on a single S1a omission!
            for k in list(active.keys()):
                st = active[k]
                if k not in S_pred:
                    hm = bmask_harm[k]
                    h_chk = float(np.sum(v_mid[hm])) / max(float(np.sum(st["w_prof"][hm])), 1e-30)
                    is_overtone_of_kept = any((k - ka) in (12, 19, 24, 28) for ka in S_pred)
                    st["miss"] += 1
                    miss_lim = 4 if ((not is_overtone_of_kept) and h_chk >= 0.08 * st["H_peak"] and (t - st["onset_t"]) >= 2) else 2
                    if st["miss"] >= miss_lim:
                        _close_note(k, t)
                else:
                    st["miss"] = 0
        else:
            for k, st in active.items():
                raw_scores_roll[t, k - MIDI_LO] = max(0.5, raw_scores_roll[max(0, t - 1), k - MIDI_LO])

        # 4. Protected Coherent Same-Pitch Re-Articulation Check (`A4_07/08` vs `T-A4-2` tremolo & `A5_07/08` reverb tails!)
        if t >= 2:
            for k in list(active.keys()):
                st = active[k]
                if (t - st["onset_t"]) < 5:  # >= 100 ms min IOI
                    continue
                if k not in innov_keys:
                    continue
                ki = k - MIDI_LO
                hm = bmask_harm[k]
                h_cur = float(np.sum(v_mid[hm])) / max(float(np.sum(st["w_prof"][hm])), 1e-30)
                p_sh_cur = float(np.max(P_sh[t, ki]))
                # Block reverb-tail comb-beating false resets (#197 #3, #201 #2, #202 #3)!
                direct_ok = (dE[t] >= 2.0) or (h_cur >= 0.06 * st["H_peak"] and dIC > -0.15)
                level_ok = p_sh_cur >= (st["P_sh_peak"] - 20.0)
                if direct_ok and level_ok:
                    w_prev = st["w_prof"]
                    _close_note(k, t)
                    active[k] = {
                        "onset_t": t,
                        "H": h_cur,
                        "H_peak": h_cur,
                        "P_sh_peak": p_sh_cur,
                        "gamma": 0.96,
                        "miss": 0,
                        "w_prof": w_prev,
                        "from_restrike": True,
                        "peak_sc": 1.0,
                    }

        # 5. Per-Note Envelope Tracking `H_k(t)` & Natural Offset Detection (strictly vs k's OWN H_k_peak!)
        for k in list(active.keys()):
            st = active[k]
            ki = k - MIDI_LO
            hm = bmask_harm[k]
            h_now = float(np.sum(v_mid[hm])) / max(float(np.sum(st["w_prof"][hm])), 1e-30)
            if (t - st["onset_t"]) <= 4:
                st["H_peak"] = max(st["H_peak"], h_now)
                st["P_sh_peak"] = max(st["P_sh_peak"], float(np.max(P_sh[t, ki])))
            else:
                st["gamma"] = float(np.clip(h_now / max(st["H"], 1e-30), 0.85, 0.995))
            st["H"] = h_now
            own_tail_done = (h_now < 0.015 * st["H_peak"]) or (
                dIC <= -0.20 and dE[t] <= 0.1 and h_now < 0.04 * st["H_peak"]
            )
            if own_tail_done and (t - st["onset_t"]) >= 3:
                st["miss"] += 1
                if st["miss"] >= 2:
                    _close_note(k, t)

    # Close remaining active notes at track end
    for k in list(active.keys()):
        _close_note(k, T)

    # Build confirmed-event `scores_roll` (Entry 031 E2: zero transient/tail leakage, raw preserved in `raw_scores_roll`!)
    scores_roll = np.full((T, N_KEYS), -1.0, dtype=np.float64)
    clean_events: List[Dict[str, Any]] = []
    for ev in events:
        on_t = int(ev["_on_t"])
        off_t = int(ev["_off_t"])
        ki = int(ev["pitch_midi"]) - MIDI_LO
        scores_roll[on_t:off_t, ki] = np.maximum(scores_roll[on_t:off_t, ki], float(ev["_peak_sc"]))
        clean_events.append({
            "pitch_midi": int(ev["pitch_midi"]),
            "onset_s": ev["onset_s"],
            "offset_s": ev["offset_s"],
        })

    clean_events.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
    return {
        "events": clean_events,
        "scores_roll": scores_roll,
        "raw_scores_roll": raw_scores_roll,
        "times_s": times,
        "hop_s": HOP_S,
        "n_frames": T,
    }


# =============================================================================
# 6. MANDATORY 8 `--selftest` UNIT INVARIANTS (ENTRY 031 — ZERO REAL DATA TOUCHED!)
# =============================================================================
def run_selftest() -> None:
    install_blind_guard()
    # Invariant #4: Audit hook blind guard
    for bad in [
        ROOT / "agent-sound-search" / "gt_benchmark" / "external_eval" / "foo.txt",
        ROOT / "agent-sound-search" / "gt_benchmark" / "build_external_eval.py",
        BRANCH_ROOT / "custodian_private" / "G01" / "tier_b_blind_seal.json",
    ]:
        blocked = False
        try:
            open(bad, "rb")
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = False
        assert blocked, f"Blind guard FAILED on {bad}"
    print("[selftest] #4 sys.addaudithook blind guard PASS.", flush=True)

    # Invariant #1: Cross-Resolution & Cross-sr Parseval EXACTNESS (0.500000 +- 1e-4) + Equal-Hz Noise PSD!
    rng = np.random.default_rng(20261216)
    noise_band_vals: List[float] = []
    S0_target = 1e-4
    for sr in (48000, 44100):
        bank = MultiResParsevalBank(sr)
        t = np.arange(sr, dtype=np.float64) / float(sr)
        c_mid = np.array([sr // 2], dtype=np.int64)
        for freq, rname in ((110.0, "low"), (440.0, "mid"), (1760.0, "short")):
            s = np.cos(2.0 * math.pi * freq * t)
            wav = np.column_stack([s, s])
            ZL, ZR, _ = bank._frame_stft_batch(wav, c_mid, rname)
            P6 = _bloch6_from_z(ZL, ZR, bank.scales[rname])
            L_r, _ = bank.specs[rname]
            df_r = bank.dfs[rname]
            lobe_hw = 3.0 * float(sr) / float(L_r)
            lo = max(1, int(math.floor((freq - lobe_hw) / df_r)))
            hi = min(bank.nbins[rname] - 1, int(math.ceil((freq + lobe_hw) / df_r)))
            val_L = float(np.sum(P6[0, 0, lo : hi + 1]))
            val_M = float(np.sum(P6[2, 0, lo : hi + 1]))
            assert abs(val_L - 0.5) < 1e-4, f"Parseval L mismatch sr={sr} f={freq} ({rname}): got {val_L:.7f}"
            assert abs(val_M - 1.0) < 2e-4, f"Parseval Mid mismatch sr={sr} f={freq} ({rname}): got {val_M:.7f}"

        sigma = math.sqrt(S0_target * (float(sr) / 2.0))
        wn = rng.normal(0.0, sigma, size=(3 * sr, 2))
        c_wn = np.linspace(sr // 2, int(2.5 * sr), 60, dtype=np.int64)
        for f_lo, f_hi, rname in ((120.0, 170.0, "low"), (420.0, 470.0, "mid"), (1420.0, 1470.0, "short")):
            ZL, ZR, _ = bank._frame_stft_batch(wn, c_wn, rname)
            P6 = _bloch6_from_z(ZL, ZR, bank.scales[rname])
            df_r = bank.dfs[rname]
            lo = int(round(f_lo / df_r))
            hi = int(round(f_hi / df_r))
            span_hz = float(hi - lo) * df_r
            psd_est = float(np.mean(np.sum(P6[0, :, lo:hi], axis=1))) / span_hz
            err_db = abs(10.0 * math.log10(psd_est / S0_target))
            assert err_db < 0.8, f"Equal-Hz noise PSD step sr={sr} {rname}: est={psd_est:.3e} vs {S0_target:.3e} ({err_db:.2f} dB)"
            noise_band_vals.append(psd_est)
    spread_db = 10.0 * math.log10(max(noise_band_vals) / min(noise_band_vals))
    assert spread_db < 1.0, f"Cross-res/cross-sr white noise PSD spread too high: {spread_db:.2f} dB"
    print(f"[selftest] #1 Cross-Res & Cross-sr Parseval (0.500000 +- 1e-4) + Equal-Hz Noise PSD PASS (spread={spread_db:.2f} dB).", flush=True)

    # Build tiny synthetic 49-key calibration (0 AB-Lab files touched!)
    bank48 = MultiResParsevalBank(48000)
    W_spec = {}
    bmask_harm = {}
    bmask_guard = {}
    bmask_w2 = {}
    floor_h1 = {}
    t_s = np.arange(48000, dtype=np.float64) / 48000.0
    c_cal = np.array([24000], dtype=np.int64)
    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        cols_k = []
        for p_exp in (1.0, 0.55):  # dark & bright synthetic velocity columns (matches multi-velocity enrollment span)
            sig = sum((1.0 / (h ** p_exp)) * np.sin(2.0 * math.pi * h * f0 * t_s) for h in range(1, 9) if h * f0 < 4800.0)
            w = np.column_stack([sig, sig]) * (FS_REF * 0.1)
            v6 = bank48.extract(w, centers_samp=c_cal)["V_mr"][0].reshape(-1)
            cols_k.append(v6 / max(float(np.sum(v6)), 1e-30))
        W_spec[k] = np.stack(cols_k, axis=1)
        hm = np.zeros(2 * N_B, dtype=bool)
        gm = np.zeros(2 * N_B, dtype=bool)
        w2m = np.zeros(2 * N_B, dtype=bool)
        for h in range(1, 13):
            fh = h * f0
            if fh <= 4800.0:
                tol_hz = max(2.5, fh * 0.018)
                j = int(np.argmin(np.abs(R1_CENTERS - fh)))
                if abs(R1_CENTERS[j] - fh) <= tol_hz:
                    hm[j] = True
                    if h in (1, 3, 5):
                        w2m[j] = True
                hits = np.flatnonzero(np.abs(R1_CENTERS - fh) <= tol_hz)
                if hits.size > 0:
                    gm[hits] = True
        bmask_harm[k] = hm
        bmask_guard[k] = gm
        bmask_w2[k] = w2m
        floor_h1[k] = -33.0
    cal_syn = {
        "W_spec": W_spec, "W_base": W_spec, "bmask_harm": bmask_harm, "bmask_guard": bmask_guard, "bmask_w2": bmask_w2, "floor_h1": floor_h1,
        "tau_card": 0.20, "tau_foc_soft": 0.18, "tau_trim_soft": 0.045, "tau_r2_s1": 0.25, "tau_r2_w2": 0.18,
    }

    # Invariant #2 & #3: Exact 0.5x/2.0x invariance + Zero Pre-Echo on C3=48 AND 65.4 Hz C2 Dark Bass!
    wav_pre = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    t_tone = np.arange(int(0.6 * 48000), dtype=np.float64) / 48000.0
    f0 = midi_to_hz(48)
    s_tone = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f0 * t_tone) for h in range(1, 9))
    wav_pre[int(0.5 * 48000) : int(1.1 * 48000), 0] = s_tone * (FS_REF * 0.05)
    wav_pre[int(0.5 * 48000) : int(1.1 * 48000), 1] = s_tone * (FS_REF * 0.05)

    r1 = infer_track_s1b(wav_pre, bank48, cal_syn)
    r_half = infer_track_s1b(wav_pre * 0.5, bank48, cal_syn)
    r_dbl = infer_track_s1b(wav_pre * 2.0, bank48, cal_syn)
    assert not np.any(r1["scores_roll"][r1["times_s"] <= 0.460] > 1e-10), f"Pre-echo violation on C3! events={r1['events']}"
    assert r1["events"] == r_half["events"] == r_dbl["events"], f"0.5x/2.0x invariance fail: {r1['events']} vs {r_half['events']} vs {r_dbl['events']}"
    assert len(r1["events"]) == 1 and r1["events"][0]["pitch_midi"] == 48 and abs(r1["events"][0]["onset_s"] - 0.50) <= 0.025, f"Unexpected C3 event: {r1['events']}"

    wav_c2 = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    f_c2 = midi_to_hz(36)
    s_c2 = np.sin(2.0 * math.pi * f_c2 * t_tone)
    wav_c2[int(0.5 * 48000) : int(1.1 * 48000), 0] = s_c2 * (FS_REF * 0.05)
    wav_c2[int(0.5 * 48000) : int(1.1 * 48000), 1] = s_c2 * (FS_REF * 0.05)
    r_c2 = infer_track_s1b(wav_c2, bank48, cal_syn)
    assert not np.any(r_c2["scores_roll"][r_c2["times_s"] <= 0.460] > 1e-10), f"Pre-echo violation on C2! events={r_c2['events']}"
    assert len(r_c2["events"]) == 1 and r_c2["events"][0]["pitch_midi"] == 36 and abs(r_c2["events"][0]["onset_s"] - 0.50) <= 0.030, f"C2 dark-bass dropout: {r_c2['events']}"
    print(f"[selftest] #2 Exact 0.5x/2.0x Invariance & #3 Zero Pre-Echo + 65.4 Hz C2 Dark-Bass PASS (C3={r1['events']}, C2={r_c2['events']}).", flush=True)

    # Invariant #5: Zero-h5/7/11 B3 drawbar single k=40 MUST predict [40] (zero {52,59} or {52} split!)
    f40 = midi_to_hz(40)
    s_b3 = (
        1.00 * np.sin(2.0 * math.pi * 1.0 * f40 * t_s)
        + 0.95 * np.sin(2.0 * math.pi * 2.0 * f40 * t_s)
        + 0.60 * np.sin(2.0 * math.pi * 3.0 * f40 * t_s)
        + 0.30 * np.sin(2.0 * math.pi * 4.0 * f40 * t_s)
    )
    wav_b3 = np.column_stack([s_b3, s_b3]) * (FS_REF * 0.05)
    ex_b3 = bank48.extract(wav_b3, centers_samp=c_cal)
    S_b3, _, _ = infer_frame_s1a(ex_b3["V_mr"][0], ex_b3["P_raw_db"][0], ex_b3["TBCR_db"][0], cal_syn, max_poly=8)
    assert S_b3 == [40], f"Invariant #5 FAILED: B3 drawbar single k=40 split into {S_b3}!"
    print(f"[selftest] #5 Single-Note Zero-h5/7/11 B3 Drawbar Over-Split Guard PASS (pred={S_b3}).", flush=True)

    # Invariant #6 (Entry 031 E1 + #197 #1): Decaying -45 -> -95 dBFS release/reverb tail -> 0 tail FP & exact 0.5x/2.0x invariance!
    t_tail = np.arange(int(2.2 * 48000), dtype=np.float64) / 48000.0
    env_tail = np.where(t_tail < 0.60, 1.0, np.exp(-(t_tail - 0.60) / 0.25))
    # Add faint comb-beating detuned release tail at -22 dB after 0.60 s (mimics Plate/Hall + Clavinet damper release!)
    s_main = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f40 * t_tail) for h in range(1, 9))
    comb_tail = np.where(t_tail >= 0.60, 0.08 * np.exp(-(t_tail - 0.60) / 0.35) * np.sin(2.0 * math.pi * (f40 * 0.84) * t_tail), 0.0)
    # Peak amplitude ~ -45 dBFS (identical to A6a_01!)
    amp_m45 = FS_REF * (10.0 ** (-45.0 / 20.0))
    wav_tail = np.column_stack([s_main * env_tail + comb_tail, s_main * env_tail - 0.5 * comb_tail]) * amp_m45
    rt1 = infer_track_s1b(wav_tail, bank48, cal_syn)
    rt_h = infer_track_s1b(wav_tail * 0.5, bank48, cal_syn)
    rt_d = infer_track_s1b(wav_tail * 2.0, bank48, cal_syn)
    assert rt1["events"] == rt_h["events"] == rt_d["events"], f"Invariant #6 0.5x/2.0x tail invariance FAILED: {rt1['events']} vs {rt_h['events']} vs {rt_d['events']}"
    assert len(rt1["events"]) == 1 and rt1["events"][0]["pitch_midi"] == 40, f"Invariant #6 tail phantom FP FAILED: {rt1['events']}"
    print(f"[selftest] #6 Decaying -45->-95 dBFS Tail 0-FP & Exact 0.5x/2.0x Invariance PASS (ev={rt1['events']}).", flush=True)

    # Invariant #7 (Entry 031 + #201 #5): 5 Hz +-3.5 dB tremolo 1/1 (0 splits!) vs 250 ms same-pitch restrike 3/3!
    t_tr = np.arange(int(1.4 * 48000), dtype=np.float64) / 48000.0
    s48_tr = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(48) * t_tr) for h in range(1, 9))
    env_trem = (10.0 ** ((3.5 * np.sin(2.0 * math.pi * 5.0 * t_tr)) / 20.0)) * np.where((t_tr >= 0.10) & (t_tr <= 1.20), 1.0, 0.0)
    wav_trem = np.column_stack([s48_tr * env_trem, s48_tr * env_trem]) * (FS_REF * 0.05)
    r_trem = infer_track_s1b(wav_trem, bank48, cal_syn)
    assert len(r_trem["events"]) == 1 and r_trem["events"][0]["pitch_midi"] == 48, f"Invariant #7 tremolo split FAILED: {r_trem['events']}"

    wav_rst = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    for ton in (0.10, 0.35, 0.60):
        i0 = int(ton * 48000)
        ln = int(0.40 * 48000)
        tt = np.arange(ln, dtype=np.float64) / 48000.0
        seg = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(48) * tt) for h in range(1, 9)) * np.exp(-tt / 0.14)
        wav_rst[i0 : i0 + ln, 0] += seg * (FS_REF * 0.05)
        wav_rst[i0 : i0 + ln, 1] += seg * (FS_REF * 0.05)
    r_rst = infer_track_s1b(wav_rst, bank48, cal_syn)
    onsets_rst = [ev["onset_s"] for ev in r_rst["events"] if ev["pitch_midi"] == 48]
    assert len(r_rst["events"]) == 3 and len(onsets_rst) == 3 and all(abs(o - g) <= 0.050 for o, g in zip(onsets_rst, (0.10, 0.35, 0.60))), f"Invariant #7 restrike 3/3 FAILED: {r_rst['events']}"
    print(f"[selftest] #7 5 Hz Tremolo 1/1 (0 splits) vs 250 ms Restrike 3/3 PASS (trem={len(r_trem['events'])}, rst={onsets_rst}).", flush=True)

    # Invariant #8 (Entry 031): Synthetic ~5%-THD tube fifth [52, 59] -> [52, 59] with ZERO [40] ghost!
    f52, f59 = midi_to_hz(52), midi_to_hz(59)
    s52 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f52 * t_s) for h in range(1, 9) if h * f52 < 4800.0)
    s59 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f59 * t_s) for h in range(1, 9) if h * f59 < 4800.0)
    raw5 = (s52 + s59) / max(float(np.max(np.abs(s52 + s59))), 1e-12)
    # Asymmetric ~5%-THD tube soft-clip creates even-order difference tone at f59 - f52 = 82.128 Hz (~k=40!)
    tube5 = np.tanh(0.60 * raw5 + 0.03 * (raw5 * raw5))
    wav_t5 = np.column_stack([tube5, tube5]) * (FS_REF * 0.05)
    ex_t5 = bank48.extract(wav_t5, centers_samp=c_cal)
    assert float(ex_t5["TBCR_db"][0, 40 - MIDI_LO, 0]) >= 20.0, "Invariant #8 setup: expected real 82.13 Hz IMD peak >= 20 dB TBCR!"
    S_t5, _, _ = infer_frame_s1a(ex_t5["V_mr"][0], ex_t5["P_raw_db"][0], ex_t5["TBCR_db"][0], cal_syn, max_poly=8)
    assert S_t5 == [52, 59], f"Invariant #8 FAILED: 5%-tube fifth [52,59] predicted {S_t5}!"
    print(f"[selftest] #8 Synthetic 5%-Tube Fifth [52, 59] (82.13 Hz IMD TBCR={ex_t5['TBCR_db'][0, 4, 0]:.1f} dB) Zero [40] Ghost PASS (pred={S_t5}). ALL 8/8 SELFTESTS PASS.", flush=True)


# =============================================================================
# 7. `G01-S1c` DEV FACTORIAL RUNNER (`S1a` & `S1b` ON `Tier A dev` + COMPLETE-GT `Tier B dev`)
# =============================================================================
def _load_scoring_helpers():
    spec = importlib.util.spec_from_file_location("g01_adapter", str(BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_dev_factorial(tier_a_dev: Path, out_dir: Path) -> None:
    t_all = time.perf_counter()
    install_blind_guard()
    out_dir.mkdir(parents=True, exist_ok=True)
    helpers = _load_scoring_helpers()

    # Load public AB-Lab enrollment panels ONLY via custodian.stream(..., "enrollment")
    sys.path.insert(0, str(HANDOFF_ROOT))
    import custodian  # type: ignore

    bank48 = MultiResParsevalBank(48000)
    bank441 = MultiResParsevalBank(44100)

    cals: Dict[str, Dict[str, Any]] = {}
    for panel in ("old", "new"):
        segs: List[np.ndarray] = []
        labels: List[List[float]] = []
        for full, lbl in custodian.stream(ROOT / "AB-Lab", panel, "enrollment"):
            segs.append(np.array(full[498000:582000], dtype=np.float64, copy=True))
            row = [0.0] * N_KEYS
            for k in lbl:
                row[int(k) - MIDI_LO] = 1.0
            labels.append(row)
            del full
        book = np.asarray(labels, dtype=np.float64)
        gc.collect()
        cals[panel] = calibrate_s1_panel(segs, book, bank48)
        del segs
        gc.collect()
        print(
            f"[g01_s1c] calibrated panel={panel} in {cals[panel]['cal_wall_s']}s | "
            f"flat_h1={cals[panel]['flat_floor_h1']} dB | "
            f"tau_card={cals[panel]['tau_card']} tau_foc={cals[panel]['tau_foc_soft']} "
            f"tau_trim={cals[panel]['tau_trim_soft']} tau_r2={cals[panel]['tau_r2_s1']} tau_r2_w2={cals[panel]['tau_r2_w2']}",
            flush=True,
        )

    man = json.loads((tier_a_dev / "manifest.json").read_text(encoding="utf-8"))
    recs = man["records"]
    s1a_results: List[Dict[str, Any]] = []
    s1b_results: List[Dict[str, Any]] = []
    scores_npz: Dict[str, np.ndarray] = {}
    sync_centers = np.array([int(t * 48000) for t in (0.12, 0.24, 0.36, 0.48, 0.60)], dtype=np.int64)

    print(f"[g01_s1c] Evaluating S1a & S1b on {len(recs)} Tier A dev excerpts...", flush=True)
    for idx, r in enumerate(recs):
        eid = r["excerpt_id"]
        wav = np.load(tier_a_dev / r["audio_path"], allow_pickle=False)
        cal = cals[r["enroll_bank"]]
        ko = cal["keep_override"][r["enroll_mode"]]
        is_sync = (r["num_frames"] == 84000) and (r["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a")) and (len({round(n["onset_s"], 3) for n in r["notes"]}) == 1)

        base_meta = {
            "excerpt_id": eid,
            "tier": r["tier"],
            "axis_level": r["axis_level"],
            "register_group": r["register_group"],
            "is_control": r["is_control"],
            "control_tag": r["control_tag"],
            "mode": "sync_1.75s" if is_sync else "continuous",
        }

        if is_sync:
            ex = bank48.extract(wav, centers_samp=sync_centers)
            v6 = np.mean(ex["V_mr"], axis=0)
            pr = np.median(ex["P_raw_db"], axis=0)
            tb = np.median(ex["TBCR_db"], axis=0)
            _, sc_a, _ = infer_frame_s1a(v6, pr, tb, cal, keep_override=ko, max_poly=8)
            scores_npz[f"s1a_sync_{eid}"] = np.asarray(sc_a, dtype=np.float64)
            gt_set = {int(n["pitch_midi"]) for n in r["notes"]}
            m_a = helpers.scores_to_pitches_and_margins(sc_a, gt_set)
            s1a_results.append({**base_meta, "sync_metrics": m_a})
            r_b = infer_track_s1b(wav, bank48, cal, keep_override=ko, max_poly=8)
            # Entry 031 E2: score confirmed S1b events across full track (and preserve raw_scores_roll separately!)
            sc_b_conf = np.max(r_b["scores_roll"], axis=0)
            scores_npz[f"s1b_sync_{eid}"] = np.asarray(sc_b_conf, dtype=np.float64)
            scores_npz[f"s1b_raw_sync_{eid}"] = np.asarray(np.max(r_b["raw_scores_roll"], axis=0), dtype=np.float64)
            m_b = helpers.scores_to_pitches_and_margins(sc_b_conf, gt_set)
            m_b["s1b_n_events"] = len(r_b["events"])
            s1b_results.append({**base_meta, "sync_metrics": m_b})
        else:
            gt_notes = r["notes"]
            sil_rest = r["processing_graph"].get("silence_rest_s")
            onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
            clusters: List[float] = []
            for on in onsets:
                if not clusters or (on - clusters[-1]) > 0.008:
                    clusters.append(on)
            o_tp = o_fp = o_fn = o_ex = 0
            for ci, tc in enumerate(clusters):
                t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else (len(wav) / 48000.0)
                t_hi = min(tc + 0.30, t_nxt - 0.01) if (t_nxt - tc) > 0.06 else (tc + 0.04)
                c_pts = np.unique(np.clip(np.linspace(tc + 0.02, max(tc + 0.02, t_hi), 3), 0.0, len(wav) / 48000.0 - 0.01) * 48000).astype(np.int64)
                ex_c = bank48.extract(wav, centers_samp=c_pts)
                _, sc_a, _ = infer_frame_s1a(np.mean(ex_c["V_mr"], axis=0), np.median(ex_c["P_raw_db"], axis=0), np.median(ex_c["TBCR_db"], axis=0), cal, keep_override=ko, max_poly=8)
                gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
                ma = helpers.scores_to_pitches_and_margins(sc_a, gt_act)
                o_tp += ma["tp"]; o_fp += ma["fp"]; o_fn += ma["fn"]
                o_ex += int(ma["exact_match"])
            op = o_tp / max(o_tp + o_fp, 1) if (o_tp + o_fp) > 0 else 0.0
            or_ = o_tp / max(o_tp + o_fn, 1) if (o_tp + o_fn) > 0 else 0.0
            of1 = (2 * op * or_ / (op + or_)) if (op + or_) > 0 else 0.0
            s1a_results.append({**base_meta, "cont_oracle": {"exact_rate": round(o_ex / max(len(clusters), 1), 4), "prec": round(op, 4), "rec": round(or_, 4), "f1": round(of1, 4)}})

            r_b = infer_track_s1b(wav, bank48, cal, keep_override=ko, max_poly=8)
            evs = r_b["events"]
            ev50 = helpers.match_mirex_events(gt_notes, evs, onset_tol_s=0.050, check_offset=False)
            ev25 = helpers.match_mirex_events(gt_notes, evs, onset_tol_s=0.025, check_offset=False)
            ev50_off = helpers.match_mirex_events(gt_notes, evs, onset_tol_s=0.050, check_offset=True)
            sc_roll = r_b["scores_roll"]
            scores_npz[f"s1b_roll_{eid}"] = np.asarray(sc_roll, dtype=np.float64)
            scores_npz[f"s1b_raw_{eid}"] = np.asarray(r_b["raw_scores_roll"], dtype=np.float64)
            times_b = r_b["times_s"]
            f_tp = f_fp = f_fn = 0
            rest_fp = rest_tot = 0
            for t_idx in range(0, len(times_b), 5):  # every 100 ms (5 x 20 ms)
                t_cur = float(times_b[t_idx])
                gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= t_cur + 0.05 and float(n["offset_s"]) > t_cur + 0.05}
                m = helpers.scores_to_pitches_and_margins(sc_roll[t_idx], gt_act)
                f_tp += m["tp"]; f_fp += m["fp"]; f_fn += m["fn"]
                if sil_rest is not None and sil_rest[0] <= t_cur <= sil_rest[1]:
                    rest_tot += 1
                    if len(m["pred_pitches"]) > 0:
                        rest_fp += 1
            fp_p = f_tp / max(f_tp + f_fp, 1) if (f_tp + f_fp) > 0 else 0.0
            fp_r = f_tp / max(f_tp + f_fn, 1) if (f_tp + f_fn) > 0 else 0.0
            fp_f1 = (2 * fp_p * fp_r / (fp_p + fp_r)) if (fp_p + fp_r) > 0 else 0.0
            bo_tp = bo_fp = bo_fn = bo_ex = 0
            for tc in clusters:
                ti = int(np.argmin(np.abs(times_b - (tc + 0.02))))
                gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
                m = helpers.scores_to_pitches_and_margins(sc_roll[ti], gt_act)
                bo_tp += m["tp"]; bo_fp += m["fp"]; bo_fn += m["fn"]; bo_ex += int(m["exact_match"])
            bop = bo_tp / max(bo_tp + bo_fp, 1) if (bo_tp + bo_fp) > 0 else 0.0
            bor = bo_tp / max(bo_tp + bo_fn, 1) if (bo_tp + bo_fn) > 0 else 0.0
            bof1 = (2 * bop * bor / (bop + bor)) if (bop + bor) > 0 else 0.0
            s1b_results.append({
                **base_meta,
                "cont_s1b": {
                    "n_gt_notes": len(gt_notes),
                    "n_pred_events": len(evs),
                    "oracle_f1": round(bof1, 4),
                    "oracle_exact": round(bo_ex / max(len(clusters), 1), 4),
                    "frame100_f1": round(fp_f1, 4),
                    "frame100_prec": round(fp_p, 4),
                    "frame100_rec": round(fp_r, 4),
                    "mirex_50ms": ev50,
                    "mirex_25ms": ev25,
                    "mirex_50ms_off": ev50_off,
                    "rest_fp": rest_fp,
                    "rest_tot": rest_tot,
                    "pred_events_sample": evs[:12],
                },
            })
        if (idx + 1) % 20 == 0 or (idx + 1) == len(recs):
            print(f"[g01_s1c] Tier A progress: {idx+1}/{len(recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # Evaluate Complete-GT `Tier B dev` (`4/12`: gt_01, gt_02, gt_06, gt_11) NATIVE 44.1 kHz (ZERO resampling!)
    tier_b_s1b: List[Dict[str, Any]] = []
    cal_b = cals["old"]
    print(f"[g01_s1c] Evaluating S1b on {len(COMPLETE_GT_TIER_B)} Complete-GT Tier B dev mixes at NATIVE 44.1 kHz (ZERO resampling!)...", flush=True)
    for slug in COMPLETE_GT_TIER_B:
        tg = time.perf_counter()
        gdir = TIER_B_DEV_ROOT / slug
        pg = json.loads((gdir / "production_graph.json").read_text(encoding="utf-8"))
        x441, sr_in = sf.read(str(gdir / "mix.wav"), dtype="float64", always_2d=True)
        assert sr_in == 44100
        x441_fs = x441 * FS_REF
        gt_notes: List[Dict[str, Any]] = []
        for tname, tinfo in pg["tracks"].items():
            gt_notes.extend(helpers.parse_midi_notes(gdir / tinfo["midi"], tname))
        gt_notes.sort(key=lambda d: (d["onset_s"], d["pitch_midi"]))
        r_b = infer_track_s1b(x441_fs, bank441, cal_b, keep_override=None, max_poly=8)
        evs = r_b["events"]
        ev50 = helpers.match_mirex_events(gt_notes, evs, onset_tol_s=0.050, check_offset=False)
        ev25 = helpers.match_mirex_events(gt_notes, evs, onset_tol_s=0.025, check_offset=False)
        sc_roll = r_b["scores_roll"]
        scores_npz[f"s1b_tierb_{slug}"] = np.asarray(sc_roll, dtype=np.float64)
        scores_npz[f"s1b_raw_tierb_{slug}"] = np.asarray(r_b["raw_scores_roll"], dtype=np.float64)
        times_b = r_b["times_s"]
        f_tp = f_fp = f_fn = 0
        for t_idx in range(0, len(times_b), 5):
            t_cur = float(times_b[t_idx])
            gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= t_cur + 0.05 and float(n["offset_s"]) > t_cur + 0.05}
            m = helpers.scores_to_pitches_and_margins(sc_roll[t_idx], gt_act)
            f_tp += m["tp"]; f_fp += m["fp"]; f_fn += m["fn"]
        fp_p = f_tp / max(f_tp + f_fp, 1) if (f_tp + f_fp) > 0 else 0.0
        fp_r = f_tp / max(f_tp + f_fn, 1) if (f_tp + f_fn) > 0 else 0.0
        fp_f1 = (2 * fp_p * fp_r / (fp_p + fp_r)) if (fp_p + fp_r) > 0 else 0.0
        row_b = {
            "slug": slug,
            "native_sr": sr_in,
            "resampled": False,
            "n_gt_notes": len(gt_notes),
            "n_pred_events": len(evs),
            "frame100_f1": round(fp_f1, 4),
            "frame100_prec": round(fp_p, 4),
            "frame100_rec": round(fp_r, 4),
            "mirex_50ms": ev50,
            "mirex_25ms": ev25,
            "wall_s": round(time.perf_counter() - tg, 2),
        }
        tier_b_s1b.append(row_b)
        print(f"[g01_s1c] Tier B {slug}: frame100_F1={fp_f1:.3f} | MIREX50_F1={ev50['f1']:.3f} (P={ev50['prec']:.3f}, R={ev50['rec']:.3f}) | ev={len(evs)}/{len(gt_notes)} ({row_b['wall_s']}s)", flush=True)

    # Save full continuous float64 scores NPZ (`EVIDENCE_PRESERVATION.md` + Entry 031)
    for k_arr, arr in scores_npz.items():
        assert np.all(np.isfinite(arr)), f"Non-finite score array in {k_arr}"
    npz_p = out_dir / "g01_s1_scores.npz"
    np.savez_compressed(npz_p, **scores_npz)

    watch_ids = ("A4_07", "A4_08", "A4_06", "A4_10", "A5_07", "A5_08", "A5_13", "A5_14", "A5_18", "A3_16", "A3_17", "A3_18", "A6a_01", "A6a_02", "A6a_12", "A6a_13")
    restrike_echo_block: Dict[str, Any] = {}
    for item in s1b_results:
        eid = item["excerpt_id"]
        if any(eid.startswith(p) for p in watch_ids):
            restrike_echo_block[eid] = item.get("cont_s1b") or item.get("sync_metrics")

    def _agg(res_list: List[Dict[str, Any]], is_b: bool) -> List[Dict[str, Any]]:
        rows = []
        for tname in ("A1", "A2.0", "A2.1a", "A2.1b", "A3", "A4", "A5", "A6a", "A6b"):
            sub = [e for e in res_list if e["tier"] == tname]
            sy = [e for e in sub if e["mode"] == "sync_1.75s"]
            co = [e for e in sub if e["mode"] == "continuous"]
            row: Dict[str, Any] = {"tier": tname, "n": len(sub)}
            if sy:
                st = [e for e in sy if not e["is_control"]]
                ct = [e for e in sy if e["is_control"]]
                if st:
                    row["sync_stress_exact"] = round(float(np.mean([e["sync_metrics"]["exact_match"] for e in st])), 4)
                    row["sync_stress_f1"] = round(float(np.mean([e["sync_metrics"]["f1"] for e in st])), 4)
                    row["sync_stress_rec"] = round(float(np.mean([e["sync_metrics"]["rec"] for e in st])), 4)
                    row["sync_stress_prec"] = round(float(np.mean([e["sync_metrics"]["prec"] for e in st])), 4)
                if ct:
                    row["sync_ctrl_exact"] = round(float(np.mean([e["sync_metrics"]["exact_match"] for e in ct])), 4)
                    row["sync_ctrl_fp_rate"] = round(float(np.mean([e["sync_metrics"]["fp"] > 0 for e in ct])), 4)
            if co:
                if not is_b:
                    row["cont_oracle_f1"] = round(float(np.mean([e["cont_oracle"]["f1"] for e in co])), 4)
                    row["cont_oracle_exact"] = round(float(np.mean([e["cont_oracle"]["exact_rate"] for e in co])), 4)
                else:
                    row["cont_oracle_f1"] = round(float(np.mean([e["cont_s1b"]["oracle_f1"] for e in co])), 4)
                    row["cont_frame100_f1"] = round(float(np.mean([e["cont_s1b"]["frame100_f1"] for e in co])), 4)
                    row["cont_mirex50_f1"] = round(float(np.mean([e["cont_s1b"]["mirex_50ms"]["f1"] for e in co])), 4)
                    row["cont_mirex25_f1"] = round(float(np.mean([e["cont_s1b"]["mirex_25ms"]["f1"] for e in co])), 4)
                    row["cont_mirex50_off_f1"] = round(float(np.mean([e["cont_s1b"]["mirex_50ms_off"]["f1"] for e in co])), 4)
            rows.append(row)
        return rows

    summary = {
        "schema": "g01_s1c_factorial_dev_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_sha256": sha256_file(Path(__file__)),
        "scores_npz_sha256": sha256_file(npz_p),
        "scores_npz_n_arrays": len(scores_npz),
        "blind_test_queries_touched": 0,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "calibration": {
            p: {k: cals[p][k] for k in ("flat_floor_h1", "tau_card", "tau_foc_soft", "tau_trim_soft", "tau_r2_s1", "tau_r2_w2", "cal_wall_s")}
            for p in ("old", "new")
        },
        "s1a_summary": _agg(s1a_results, False),
        "s1b_summary": _agg(s1b_results, True),
        "restrike_vs_echo_transparency": restrike_echo_block,
        "tier_b_complete_gt_s1b": tier_b_s1b,
        "tier_b_complete_gt_mean": {
            "frame100_f1": round(float(np.mean([r["frame100_f1"] for r in tier_b_s1b])), 4),
            "mirex50_f1": round(float(np.mean([r["mirex_50ms"]["f1"] for r in tier_b_s1b])), 4),
            "mirex25_f1": round(float(np.mean([r["mirex_25ms"]["f1"] for r in tier_b_s1b])), 4),
        },
        "s1a_results": s1a_results,
        "s1b_results": s1b_results,
    }
    res_p = out_dir / "g01_s1_dev_results.json"
    res_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[g01_s1c] DONE in {summary['wall_s']}s -> {res_p} + {npz_p} ({len(scores_npz)} arrays)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tier-a-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev")
    ap.add_argument("--out-dir", type=Path, default=BRANCH_ROOT / "studies" / "G01_S1_temporal_activeset" / "dev_run")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    run_dev_factorial(args.tier_a_dev, args.out_dir)


if __name__ == "__main__":
    main()
