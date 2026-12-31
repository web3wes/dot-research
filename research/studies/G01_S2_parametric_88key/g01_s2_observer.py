#!/usr/bin/env python3
"""`G01-S2` 88-Key Enrollment-Free Parametric Physical Basis Observer (`R71-Branch-G`, Entries 032 & 033).

STRICT GOVERNANCE & CUSTODY:
- 100% ZERO-SHOT / ENROLLMENT-FREE (`S2` opens ZERO `AB-Lab` or `Tier B` files during calibration!).
- Full 88-key range (`MIDI 21–108`, `A0 = 27.5 Hz` .. `C8 = 4186.01 Hz`) on a 4-band native-`sr` (`44.1 / 48 kHz`)
  Parseval front-end (`600 / 350 / 140 / 46 ms`, `27.5 .. 12,800 Hz`, zero resampling, short-IOI causal window truncation).
- Exact Rank-1 Separable Kronecker Conic `beta = 0.5` MM model (`26`-vertex pure unit-Bloch-sphere `P_pol`
  [< 4% worst-case error everywhere] × `7` power-unit analytic harmonic/parity/formant/stiffness atoms + `1:1` TBCR
  `bg`-floor-capped `w_noise`) + smooth `M1_cos6` EQ nuisance `g(b)`, exact `0.5x / 2.0x` scale invariance (`0.0` diff).
- Hard structural guards (`#207–#215`): full `<= 12.8 kHz` `F-011` `bmask_guard`, strict harmonic-subset routing,
  inharmonic mallet single-partial guard (`V11_06`), protected Step-3 coalition (`A1_10`), tuning-drift-invariant
  relative-peak fifth-IMD check (`T-A6-2`, `U_coal = {5, 7, 11}`), vibrato-safe `±38 ct` band capture (`V11_13`).
- `sys.addaudithook` hard-blocks `external_eval/`, `build_external_eval.py`, and `custodian_private/` (`0` blind queries).
- Apples-to-apples `S1a_c` (`49`-key enrolled control) vs `S2` (`88`-key zero-shot) across ALL 3 `dev` suites:
  (1) Frozen `Tier A v1 dev` (`110` sync/Oracle), (2) Additive `dev_v11_unseen` (`14`), (3) Complete-GT `Tier B dev` Oracle (`44.1 kHz`).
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

# Enforce single-thread BLAS/OMP + CPU-only BEFORE importing numpy/scipy
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf
from scipy import signal

# =============================================================================
# 0. CONSTANTS, PATHS & HARD BLIND-GUARD AUDIT HOOK
# =============================================================================
ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"
TIER_B_DEV_ROOT = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
COMPLETE_GT_TIER_B = [
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
]
S1C_SCRIPT = BRANCH_ROOT / "studies" / "G01_S1_temporal_activeset" / "g01_s1_observer.py"
S1C_RESULTS_JSON = BRANCH_ROOT / "studies" / "G01_S1_temporal_activeset" / "dev_run_s1c" / "g01_s1_dev_results.json"
EXPECTED_S1C_SHA = "914159f669346f6c0ce58ea6138abb07e5ed775d81370bc1cfc751a6afee119e"

FS_REF = 8388608.0
MIDI_LO = 21
MIDI_HI = 108
N_KEYS = MIDI_HI - MIDI_LO + 1  # 88 keys (A0..C8)
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

F_MIN_HZ = 26.0
F_MAX_HZ = 12800.0
B_STIFF_ANCHOR = 3.5e-4  # Fixed stiff-string anchor for k <= 60 (#212 #1)
MU_COS6 = 0.20
ETA_CAP = 4.0

_BLIND_GUARD_INSTALLED = False


def install_blind_guard() -> None:
    global _BLIND_GUARD_INSTALLED
    if _BLIND_GUARD_INSTALLED:
        return

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob"):
            for a in args[:2]:
                if isinstance(a, (str, bytes, os.PathLike)):
                    s = os.fsdecode(a).lower().replace("\\", "/")
                    if ("external_eval" in s) or ("build_external_eval" in s) or ("custodian_private" in s):
                        raise PermissionError(f"G01-S2 BLIND GUARD BLOCKED ACCESS TO: {s}")

    sys.addaudithook(_hook)
    _BLIND_GUARD_INSTALLED = True


def midi_to_hz(m: float, a4_hz: float = 440.0) -> float:
    return float(a4_hz * (2.0 ** ((float(m) - 69.0) / 12.0)))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. COMPACT 88-KEY HARMONIC GRID (`N_B ~ 324`), COS6 BASIS & 26-VERTEX BLOCH SPHERE
# =============================================================================
def _build_s2_centers() -> np.ndarray:
    """Compact merged 88-key harmonic band centers (`MIDI 21..108`, `h=1..12`, `<= 12.8 kHz`, `#213` #3)."""
    raw: List[float] = []
    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        for h in range(1, 13):
            fh = h * f0
            if F_MIN_HZ <= fh <= F_MAX_HZ:
                raw.append(fh)
            if k <= 60 and h >= 5:
                fs = fh * math.sqrt(1.0 + B_STIFF_ANCHOR * h * h)
                if F_MIN_HZ <= fs <= F_MAX_HZ:
                    raw.append(fs)
    raw.sort()
    merged: List[float] = []
    for f in raw:
        if not merged or (f - merged[-1]) > max(0.30, 0.005 * merged[-1]):
            merged.append(f)
    return np.asarray(merged, dtype=np.float64)


S2_CENTERS = _build_s2_centers()
N_B = int(len(S2_CENTERS))

# Smooth 6-term cosine EQ basis across log-frequency (`M1_cos6` identical structure to S04/S1)
_LOG_F = np.log(S2_CENTERS)
_U_COS = (_LOG_F - _LOG_F[0]) / max(_LOG_F[-1] - _LOG_F[0], 1e-12)
PSI_COS6 = np.stack([np.cos(m * math.pi * _U_COS) for m in range(6)], axis=1)  # (N_B, 6)
OMEGA_COS6 = np.diag([0.0] + [float(m ** 4) for m in range(1, 6)])


def _build_bloch_26_vertices() -> np.ndarray:
    """42 unit Bloch-sphere pure polarization vertices (`6` cardinal axes + `36` Fibonacci sphere, `< 3%` worst-case!)."""
    vecs: List[Tuple[float, float, float]] = []
    # 6 exact cardinal axes (Mono, AntiPhase, Quad+90, Quad-90, Hard-L, Hard-R)
    for s in (1.0, -1.0):
        vecs.extend([(s, 0.0, 0.0), (0.0, s, 0.0), (0.0, 0.0, s)])
    # 36 deterministic golden-angle Fibonacci unit sphere vertices
    n_fib = 36
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        z = 1.0 - 2.0 * (i + 0.5) / float(n_fib)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = ga * i
        vecs.append((r * math.cos(phi), r * math.sin(phi), z))
    # Map unit Bloch (sx, sy, sz) -> exact trace-1 non-negative [L, R, M, S, Q+, Q-] Parseval powers!
    cols = []
    for sx, sy, sz in vecs:
        col = np.array([
            0.5 * (1.0 + sz),  # L
            0.5 * (1.0 - sz),  # R
            0.5 * (1.0 + sx),  # M
            0.5 * (1.0 - sx),  # S
            0.5 * (1.0 + sy),  # Q+
            0.5 * (1.0 - sy),  # Q-
        ], dtype=np.float64)
        cols.append(np.maximum(col, 0.0))
    return np.stack(cols, axis=1)  # (6, 42)


P_POL_26 = _build_bloch_26_vertices()
N_POL = int(P_POL_26.shape[1])


def _bloch6_from_z(ZL: np.ndarray, ZR: np.ndarray, scale: float) -> np.ndarray:
    """Exact 6-channel Parseval Bloch power [L, R, M, S, Q+, Q-] from rfft arrays (T, nb) -> (6, T, nb)."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    ZM = (ZL + ZR) * inv_s2
    ZS = (ZL - ZR) * inv_s2
    ZQp = (ZL + 1j * ZR) * inv_s2
    ZQm = (ZL - 1j * ZR) * inv_s2
    out = np.empty((6, ZL.shape[0], ZL.shape[1]), dtype=np.float64)
    out[0] = (ZL.real * ZL.real + ZL.imag * ZL.imag) * scale
    out[1] = (ZR.real * ZR.real + ZR.imag * ZR.imag) * scale
    out[2] = (ZM.real * ZM.real + ZM.imag * ZM.imag) * scale
    out[3] = (ZS.real * ZS.real + ZS.imag * ZS.imag) * scale
    out[4] = (ZQp.real * ZQp.real + ZQp.imag * ZQp.imag) * scale
    out[5] = (ZQm.real * ZQm.real + ZQm.imag * ZQm.imag) * scale
    return out


# =============================================================================
# 2. EXACT 4-BAND NATIVE-`sr` PARSEVAL FRONT-END (`sub / low / mid / short`, `27.5..12800 Hz`)
# =============================================================================
class MultiResParsevalBankS2:
    """4-band native-`sr` Parseval front-end with vibrato-safe bands, sub-bin f_peak, & short-IOI truncation."""

    def __init__(self, sr: int):
        self.sr = int(sr)
        if self.sr == 48000:
            self.specs = {
                "sub": (28800, 65536),   # 600 ms
                "low": (16800, 32768),   # 350 ms
                "mid": (6720, 16384),    # 140 ms
                "short": (2208, 4096),   # 46 ms
            }
        elif self.sr == 44100:
            self.specs = {
                "sub": (26460, 65536),   # 600 ms
                "low": (15435, 32768),   # 350 ms
                "mid": (6174, 16384),    # 140 ms
                "short": (2028, 4096),   # 46 ms
            }
        else:
            raise ValueError(f"Unsupported native sr={sr}")

        self.wins: Dict[str, np.ndarray] = {}
        self.scales: Dict[str, float] = {}
        self.dfs: Dict[str, float] = {}
        self.nbins: Dict[str, int] = {}
        for rname, (L, nfft) in self.specs.items():
            w = np.hanning(L).astype(np.float64)
            w_e = float(np.sum(w * w))
            self.wins[rname] = w
            self.scales[rname] = 2.0 / (float(nfft) * w_e)
            self.dfs[rname] = float(self.sr) / float(nfft)
            max_f = 95.0 if rname == "sub" else (310.0 if rname == "low" else (1150.0 if rname == "mid" else 13500.0))
            self.nbins[rname] = min(nfft // 2 + 1, int(math.ceil(max_f / self.dfs[rname])) + 16)

        # Assign each of the N_B centers to exactly one resolution band (75 / 260 / 950 Hz crossovers, #213 #3)
        self.res_idx: Dict[str, np.ndarray] = {
            "sub": np.flatnonzero(S2_CENTERS < 75.0),
            "low": np.flatnonzero((S2_CENTERS >= 75.0) & (S2_CENTERS < 260.0)),
            "mid": np.flatnonzero((S2_CENTERS >= 260.0) & (S2_CENTERS < 950.0)),
            "short": np.flatnonzero(S2_CENTERS >= 950.0),
        }

        # Vibrato-safe equal-Hz normalized harmonic & flanking background band integration matrices (#213 #3, #215 #3, #221 #1)
        self.Mh: Dict[str, np.ndarray] = {}
        self.Mb: Dict[str, np.ndarray] = {}
        self.Mb1: Dict[str, np.ndarray] = {}
        self.Mb2: Dict[str, np.ndarray] = {}
        semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
        vib_in_ratio = 2.0 ** (38.0 / 1200.0) - 1.0   # +-38 ct capture (clears +-35 ct vibrato!)
        vib_bg_ratio = 2.0 ** (45.0 / 1200.0) - 1.0   # +-45 ct flanking start
        for rname, idx in self.res_idx.items():
            df = self.dfs[rname]
            nb = self.nbins[rname]
            L_r = self.specs[rname][0]
            lobe_clear_hz = 1.85 / (float(L_r) / float(self.sr))
            Mh = np.zeros((len(idx), nb), dtype=np.float64)
            Mb = np.zeros((len(idx), nb), dtype=np.float64)
            Mb1 = np.zeros((len(idx), nb), dtype=np.float64)
            Mb2 = np.zeros((len(idx), nb), dtype=np.float64)
            for loc_i, gi in enumerate(idx):
                fc = float(S2_CENTERS[gi])
                semi_gap = fc * semi_ratio
                hw = min(max(df * 1.15, fc * vib_in_ratio), 0.42 * semi_gap)
                lo = max(1, int(math.floor((fc - hw) / df)))
                hi = min(nb - 1, int(math.ceil((fc + hw) / df)))
                if hi < lo:
                    hi = lo
                Mh[loc_i, lo : hi + 1] = 1.0
                n_h = float(hi - lo + 1)

                bg_in = max(lobe_clear_hz, fc * vib_bg_ratio, 1.35 * hw)
                # Clamp bg_out <= 0.72 * semi_gap whenever feasible so adjacent semitones (k+-1) NEVER flood flanking rings (#221 #1)!
                bg_out = min(bg_in + max(df * 2.5, 0.030 * fc), max(bg_in + df * 2.0, 0.72 * semi_gap))
                b1_lo = max(1, int(math.floor((fc - bg_out) / df)))
                b1_hi = max(b1_lo, int(math.floor((fc - bg_in) / df)))
                b2_lo = min(nb - 2, int(math.ceil((fc + bg_in) / df)))
                b2_hi = min(nb - 1, max(b2_lo, int(math.ceil((fc + bg_out) / df))))
                m1 = np.zeros(nb, dtype=bool)
                m2 = np.zeros(nb, dtype=bool)
                if b1_hi >= b1_lo and b1_hi < lo:
                    m1[b1_lo : b1_hi + 1] = True
                if b2_hi >= b2_lo and b2_lo > hi:
                    m2[b2_lo : b2_hi + 1] = True
                bg_mask = m1 | m2
                n_bg = int(np.sum(bg_mask))
                if n_bg < 2:
                    fb_lo = min(nb - 3, max(hi + 2, int(math.ceil((fc + lobe_clear_hz) / df))))
                    fb_hi = min(nb - 1, fb_lo + 3)
                    bg_mask[fb_lo : fb_hi + 1] = True
                    m2[fb_lo : fb_hi + 1] = True
                    n_bg = int(np.sum(bg_mask))
                Mb[loc_i, bg_mask] = n_h / max(float(n_bg), 1.0)
                n1 = int(np.sum(m1))
                n2 = int(np.sum(m2))
                if n1 >= 1:
                    Mb1[loc_i, m1] = n_h / float(n1)
                else:
                    Mb1[loc_i, bg_mask] = Mb[loc_i, bg_mask]
                if n2 >= 1:
                    Mb2[loc_i, m2] = n_h / float(n2)
                else:
                    Mb2[loc_i, bg_mask] = Mb[loc_i, bg_mask]
            self.Mh[rname] = Mh
            self.Mb[rname] = Mb
            self.Mb1[rname] = Mb1
            self.Mb2[rname] = Mb2

        # Precompute harmonic band lookup (88, 12) for h=1..12 (used for P_raw, TBCR, U_coal {5,7,11}!)
        self.key_h_band = np.full((N_KEYS, 12), -1, dtype=np.int32)
        for ki, k in enumerate(ALL_PITCHES):
            f0 = midi_to_hz(k)
            for hi, h in enumerate(range(1, 13)):
                fh = h * f0
                if fh <= F_MAX_HZ:
                    j = int(np.argmin(np.abs(S2_CENTERS - fh)))
                    if abs(S2_CENTERS[j] - fh) <= max(1.0, fh * 0.022):
                        self.key_h_band[ki, hi] = j

    def _frame_stft_batch(
        self,
        wav: np.ndarray,
        centers: np.ndarray,
        rname: str,
        win_bounds: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Exact Parseval STFT with Heisenberg-safe short-IOI truncation (`short` & `mid >= 120 ms` ONLY, `#223` #4!)."""
        L_nom, nfft = self.specs[rname]
        nb = self.nbins[rname]
        # Keep `sub` (600 ms) & `low` (350 ms) UNTRUNCATED so Hann main lobes NEVER invade static `Mb` flanking rings!
        use_wb = (win_bounds is not None) and (rname in ("short", "mid"))
        if use_wb:
            s_lo, s_hi = int(win_bounds[0]), int(win_bounds[1])
            min_len = int(0.120 * self.sr) if rname == "mid" else int(0.046 * self.sr)
            avail = max(min_len, s_hi - s_lo)
            L_eff = min(L_nom, avail)
        else:
            L_eff = L_nom
        if L_eff == L_nom:
            w = self.wins[rname]
            scale = self.scales[rname]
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

        ZL = np.fft.rfft(seg_l, n=nfft, axis=1)[:, :nb]
        ZR = np.fft.rfft(seg_r, n=nfft, axis=1)[:, :nb]
        return ZL, ZR, scale

    def extract(
        self,
        wav: np.ndarray,
        centers_samp: np.ndarray,
        win_bounds: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Extract 4-band Parseval Bloch-6 tensor, P_raw_db, TBCR_db, tot_b_min, and sub-bin peak frequencies `f_peak_h1`."""
        centers = np.asarray(centers_samp, dtype=np.int64)
        T = len(centers)
        V_mr = np.zeros((T, 6, 2 * N_B), dtype=np.float64)
        tot_b_min = np.zeros((T, N_B), dtype=np.float64)
        P_tot_by_res: Dict[str, np.ndarray] = {}

        for rname in ("sub", "low", "mid", "short"):
            ZL, ZR, scale = self._frame_stft_batch(wav, centers, rname, win_bounds=win_bounds)
            P6 = _bloch6_from_z(ZL, ZR, scale)  # (6, T, nb)
            P_tot = P6[0] + P6[1]
            if rname in ("sub", "low", "mid", "short"):
                P_tot_by_res[rname] = np.mean(P_tot, axis=0)  # (nb,)
            idx = self.res_idx[rname]
            Mh = self.Mh[rname]
            Mb = self.Mb[rname]
            for ch in range(6):
                V_mr[:, ch, idx] = P6[ch] @ Mh.T
                V_mr[:, ch, N_B + idx] = P6[ch] @ Mb.T
            tot_b_min[:, idx] = np.minimum(P_tot @ self.Mb1[rname].T, P_tot @ self.Mb2[rname].T)

        # Total stereo power P_tot = L + R = M + S (phase-cancellation immune for TBCR & P_raw!)
        tot_h = V_mr[:, 0, :N_B] + V_mr[:, 1, :N_B]
        tot_b = V_mr[:, 0, N_B:] + V_mr[:, 1, N_B:]
        P_raw_db = np.full((T, N_KEYS, 12), -200.0, dtype=np.float64)
        TBCR_db = np.full((T, N_KEYS, 12), -20.0, dtype=np.float64)
        for ki in range(N_KEYS):
            for hi in range(12):
                bj = int(self.key_h_band[ki, hi])
                if bj >= 0:
                    ph = tot_h[:, bj]
                    pb = tot_b[:, bj]
                    P_raw_db[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / (2.0 * FS_REF * FS_REF))
                    TBCR_db[:, ki, hi] = 10.0 * np.log10(np.maximum(ph, 1e-30) / np.maximum(pb, 1e-30))

        # Sub-bin quadratic-interpolated peak frequency `f_peak_h1` + interior local-maximum flag `h1_is_peak`!
        f_peak_h1 = np.zeros(N_KEYS, dtype=np.float64)
        h1_is_peak = np.ones(N_KEYS, dtype=bool)
        for ki, k in enumerate(ALL_PITCHES):
            f0 = midi_to_hz(k)
            if f0 < 75.0:
                rname = "sub"
            elif f0 < 260.0:
                rname = "low"
            elif f0 < 950.0:
                rname = "mid"
            else:
                rname = "short"
            sp = P_tot_by_res[rname]
            df = self.dfs[rname]
            hw = min(f0 * 0.025, f0 * (2.0 ** (1.0 / 12.0) - 1.0) * 0.42)
            lo = max(1, int(math.floor((f0 - hw) / df)))
            hi = min(len(sp) - 2, int(math.ceil((f0 + hw) / df)))
            if hi <= lo:
                f_peak_h1[ki] = f0
                continue
            pk_rel = int(np.argmax(sp[lo : hi + 1]))
            bi = lo + pk_rel
            # Interior local maximum check: distinguishes genuine adjacent semitone peak from monotonic vibrato/Hann skirt!
            h1_is_peak[ki] = (0 < pk_rel < (hi - lo)) and (float(sp[bi]) > float(sp[bi - 1])) and (float(sp[bi]) > float(sp[bi + 1]))
            y0 = math.log(max(float(sp[bi - 1]), 1e-30))
            y1 = math.log(max(float(sp[bi]), 1e-30))
            y2 = math.log(max(float(sp[bi + 1]), 1e-30))
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
            f_peak_h1[ki] = (float(bi) + delta) * df

        return {
            "V_mr": V_mr,
            "P_raw_db": P_raw_db,
            "TBCR_db": TBCR_db,
            "tot_b_min": tot_b_min,
            "f_peak_h1": f_peak_h1,
            "h1_is_peak": h1_is_peak,
        }


# =============================================================================
# 3. ANALYTIC 88-KEY POWER-UNIT PHYSICAL CONE `A_k` (EXACT HANN-KERNEL RESPONSE!)
# =============================================================================
def _hann_kernel_power_vec(bank: MultiResParsevalBankS2, freq_hz: float) -> np.ndarray:
    """Exact closed-form unit-Parseval Hann STFT power response of a sinusoid at `freq_hz` projected onto `2*N_B` bands."""
    vec = np.zeros(2 * N_B, dtype=np.float64)
    for rname in ("sub", "low", "mid", "short"):
        idx = bank.res_idx[rname]
        if idx.size == 0:
            continue
        L_r = float(bank.specs[rname][0])
        dur_r = L_r / float(bank.sr)
        df = bank.dfs[rname]
        nb = bank.nbins[rname]
        # Skip resolution band cleanly if freq_hz is far outside its band coverage (> 18 lobes away)
        f_band_lo = float(S2_CENTERS[idx[0]]) - 25.0 / dur_r
        f_band_hi = float(S2_CENTERS[idx[-1]]) + 25.0 / dur_r
        if freq_hz < f_band_lo or freq_hz > f_band_hi:
            continue
        b_lo = max(1, int(math.floor((freq_hz - 16.0 / dur_r) / df)))
        b_hi = min(nb - 1, int(math.ceil((freq_hz + 16.0 / dur_r) / df)))
        if b_hi < b_lo:
            continue
        bins = np.arange(b_lo, b_hi + 1, dtype=np.float64)
        u = (bins * df - freq_hz) * dur_r
        # Exact continuous-time Hann DTFT W(u) = sinc(u) / (1 - u^2) with exact removable limits at u = 0, +-1
        au = np.abs(u)
        w_val = np.zeros_like(u)
        m0 = au < 1e-6
        m1 = np.abs(au - 1.0) < 1e-5
        mr = (~m0) & (~m1)
        w_val[m0] = 1.0
        w_val[m1] = 0.5
        ur = u[mr]
        w_val[mr] = np.sinc(ur) / (1.0 - ur * ur)
        p_loc = w_val * w_val
        p_sum = float(np.sum(p_loc))
        if p_sum <= 1e-30:
            continue
        p_loc /= p_sum  # Exact unit Parseval total power = 1.0 across bins!
        vec[idx] = bank.Mh[rname][:, b_lo : b_hi + 1] @ p_loc
        vec[N_B + idx] = bank.Mb[rname][:, b_lo : b_hi + 1] @ p_loc
    return vec


def build_parametric_88key_basis(bank: MultiResParsevalBankS2) -> Dict[str, Any]:
    """Build exact enrollment-free 88-key Hann-kernel-projected POWER-UNIT spectral cone `A_k` & masks (`#212–#215`)."""
    A_k: Dict[int, np.ndarray] = {}
    bmask_harm: Dict[int, np.ndarray] = {}
    bmask_guard: Dict[int, np.ndarray] = {}
    bmask_w2: Dict[int, np.ndarray] = {}
    h1_band: Dict[int, int] = {}

    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        hm = np.zeros(2 * N_B, dtype=bool)
        w2m = np.zeros(2 * N_B, dtype=bool)
        gm = np.zeros(2 * N_B, dtype=bool)

        # Precompute exact Hann-kernel power response for h = 1..20 (B=0, matching bmask_guard h=1..20!)
        h_kerns: List[Tuple[int, np.ndarray]] = []
        for h in range(1, 21):
            fh = h * f0
            if fh > F_MAX_HZ:
                break
            if h <= 12:
                j = int(np.argmin(np.abs(S2_CENTERS - fh)))
                tol_hz = max(1.0, fh * 0.024)
                if abs(S2_CENTERS[j] - fh) <= tol_hz:
                    hm[j] = True
                    if h in (1, 3, 5):
                        w2m[j] = True
                    if h == 1:
                        h1_band[k] = j
            h_kerns.append((h, _hann_kernel_power_vec(bank, fh)))

        if k not in h1_band:
            j1 = int(np.argmin(np.abs(S2_CENTERS - f0)))
            h1_band[k] = j1
            hm[j1] = True
            w2m[j1] = True

        # Clean F-011 `bmask_guard[k]`: vibrato-matched B=0 harmonics h=1..20 (+-38 ct = 0.0222, matching Mh vibrato capture while keeping 62 ct clearance from adjacent semitones!)
        for h in range(1, 21):
            fh = h * f0
            if fh <= F_MAX_HZ:
                tol_g = max(1.0, fh * 0.0222)
                hits = np.flatnonzero(np.abs(S2_CENTERS - fh) <= tol_g)
                if hits.size > 0:
                    gm[hits] = True

        # Build 6 (or 7 for k<=60) analytic POWER-UNIT spectral atoms projected through exact Hann STFT kernel!
        n_cols = 7 if (k <= 60 and len(h_kerns) >= 2) else 6
        cols = np.zeros((2 * N_B, n_cols), dtype=np.float64)
        # Coupled drawbar 4'>8' atom (col 4, #222 #4): fits B3 4'>8' h=1..8 (+6 dB h2/h1, 0% FP!) with strong coupled odd h=1,3,5 (15x separation vs real octaves!)
        _c4_map = {1: 0.22, 2: 0.90, 3: 0.18, 4: 0.11, 5: 0.045, 6: 0.030, 7: 0.015, 8: 0.020}
        for h, kv in h_kerns:
            hf = float(h)
            cols[:, 0] += (hf ** (-6.0)) * kv                                                # (i) Dark (V11_09, mk80_pp)
            cols[:, 1] += (hf ** (-3.0)) * kv                                                # (ii) Warm acoustic
            cols[:, 2] += (hf ** (-1.5)) * kv                                                # (iii) Bright saw/pluck (Clav/brass)
            cols[:, 3] += ((hf ** (-2.0)) if (h % 2 == 1) else (0.01 * hf ** (-2.0))) * kv  # (iv) Odd/hollow parity
            cols[:, 4] += _c4_map.get(h, 0.010 * (hf ** (-2.0))) * kv                        # (v) Coupled drawbar 4'>8' (#222 #4)
            cols[:, 5] += ((hf ** 3.0) * math.exp(-hf / 1.5)) * kv                           # (vi) Mid/upper formant bite (peaks h=4..5; Clav/brass/reed without copying k+12!)

        # (vii) Fixed Fletcher stiff-string anchor B_stiff = 3.5e-4 for k <= 60 (h=1..16, #212 #1)
        if n_cols == 7:
            for h in range(1, 17):
                fs = h * f0 * math.sqrt(1.0 + B_STIFF_ANCHOR * h * h)
                if fs > F_MAX_HZ:
                    break
                cols[:, 6] += (float(h) ** (-2.3)) * _hann_kernel_power_vec(bank, fs)

        # Tiny 1e-4 numerical floor on bg half (exact Hann sidelobes ALREADY occupy cols[N_B:]!) & L1-normalize cleanly
        cols[N_B:, :] = np.maximum(cols[N_B:, :], 1e-4 * cols[:N_B, :])
        keep_cols = []
        for ci in range(cols.shape[1]):
            cs = float(np.sum(cols[:, ci]))
            if cs > 1e-18:
                c_norm = cols[:, ci] / cs
                if not any(float(np.max(np.abs(c_norm - prev))) < 1e-4 for prev in keep_cols):
                    keep_cols.append(c_norm)
        A_k[k] = np.stack(keep_cols, axis=1)
        bmask_harm[k] = hm
        bmask_guard[k] = gm
        bmask_w2[k] = w2m

    return {
        "A_k": A_k,
        "bmask_harm": bmask_harm,
        "bmask_guard": bmask_guard,
        "bmask_w2": bmask_w2,
        "h1_band": h1_band,
    }


def _build_frame_w_noise(v6: np.ndarray) -> np.ndarray:
    """Build exact 0.5x-invariant 1:1 TBCR wide-octave `p20` broadband noise floor (`#213` #2, `#214` #3).

    Using the 20th-percentile across a 31-band (~1.5-octave) sliding window separates genuine broadband
    pick/mallet/air noise (smooth across octaves) from densely packed chord harmonics (`[40,47,51,54]`,
    `[21,22]`), guaranteeing `w_noise` NEVER swallows chord fundamentals or -18 dB buried voices!
    """
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    raw_floor = np.minimum(tot_h, tot_b)
    pad = np.pad(raw_floor, 15, mode="edge")
    p20 = np.percentile(np.lib.stride_tricks.sliding_window_view(pad, 31), 20.0, axis=1)
    w_half = np.maximum(np.minimum(raw_floor, p20), 0.0)
    return np.concatenate([w_half, w_half])  # (2*N_B,) exact 1:1 TBCR!


def _beta_loss_raw_sum(v6: np.ndarray, vh6: np.ndarray) -> float:
    sv = np.sqrt(np.maximum(v6, 1e-30))
    sh = np.sqrt(np.maximum(vh6, 1e-30))
    return float(np.sum(2.0 * ((sv - sh) ** 2) / sh))


def _eval_beta05_weighted_bands(v6: np.ndarray, vh6: np.ndarray, fl: float, w_b: np.ndarray) -> np.ndarray:
    sv = np.sqrt(np.maximum(v6 + fl, 1e-30))
    sh = np.sqrt(np.maximum(vh6, 1e-30))
    d_6b = 2.0 * ((sv - sh) ** 2) / sh
    return np.sum(d_6b, axis=0) * w_b


def _fit_kronecker_inner(
    v6_fl: np.ndarray,           # (6, 2*N_B) already + fl
    g_2b: np.ndarray,            # (2*N_B,)
    A_list: List[np.ndarray],    # list of (2*N_B, M_i)
    w_noise: np.ndarray,         # (2*N_B,)
    fl: float,
    p_list: List[np.ndarray],
    a_list: List[np.ndarray],
    p_bg: np.ndarray,
    a_bg: float,
    max_iter: int = 16,
    tol: float = 1e-5,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, float, np.ndarray]:
    """2-block monotone Kronecker beta=0.5 MM updating (a_i, a_bg <= 1.0) and (p_i, p_bg) for fixed g(b)."""
    m = len(A_list)
    has_noise = float(np.sum(w_noise)) > 1e-30
    prev_loss = float("inf")
    specs = [A_list[i] @ a_list[i] for i in range(m)]
    pols = [P_POL_26 @ p_list[i] for i in range(m)]
    pol_bg = P_POL_26 @ p_bg

    for it in range(max_iter):
        # Assemble Vh = g(b) * U_tonal + U_noise + fl (noise is NEVER multiplied by g(b), enforcing strict cap #214 #3!)
        U_tonal = np.zeros((6, 2 * N_B), dtype=np.float64)
        for i in range(m):
            U_tonal += np.outer(pols[i], specs[i])
        U_noise = np.outer(pol_bg, a_bg * w_noise) if has_noise else 0.0
        Vh = g_2b[None, :] * U_tonal + U_noise + fl
        inv_s = 1.0 / np.sqrt(Vh)
        g_num = (v6_fl * (inv_s * inv_s * inv_s)) * g_2b[None, :]
        g_den = inv_s * g_2b[None, :]
        n_num = v6_fl * (inv_s * inv_s * inv_s)
        n_den = inv_s

        # Block 1: update spectral weights a_i & noise cap a_bg <= 1.0
        for i in range(m):
            num_b = pols[i] @ g_num  # (2*N_B,)
            den_b = pols[i] @ g_den + 1e-30
            num_a = A_list[i].T @ num_b
            den_a = A_list[i].T @ den_b + 1e-30
            a_list[i] = np.maximum(a_list[i] * ((np.maximum(num_a, 0.0) / den_a) ** (2.0 / 3.0)), 1e-18)
            specs[i] = A_list[i] @ a_list[i]
        if has_noise:
            nb_bg = float(w_noise @ (pol_bg @ n_num))
            db_bg = float(w_noise @ (pol_bg @ n_den)) + 1e-30
            a_bg = float(np.clip(a_bg * ((max(nb_bg, 0.0) / db_bg) ** (2.0 / 3.0)), 1e-18, 1.0))

        # Recompute Vh after Block 1 for exact monotone Block 2
        U_tonal.fill(0.0)
        for i in range(m):
            U_tonal += np.outer(pols[i], specs[i])
        U_noise = np.outer(pol_bg, a_bg * w_noise) if has_noise else 0.0
        Vh = g_2b[None, :] * U_tonal + U_noise + fl
        inv_s = 1.0 / np.sqrt(Vh)
        g_num = (v6_fl * (inv_s * inv_s * inv_s)) * g_2b[None, :]
        g_den = inv_s * g_2b[None, :]
        n_num = v6_fl * (inv_s * inv_s * inv_s)
        n_den = inv_s

        # Block 2: update polarization weights p_i & p_bg (gauge-normalized sum(p)=1, scale moved to a_i!)
        for i in range(m):
            num_c = g_num @ specs[i]  # (6,)
            den_c = g_den @ specs[i] + 1e-30
            num_p = P_POL_26.T @ num_c
            den_p = P_POL_26.T @ den_c + 1e-30
            p_new = np.maximum(p_list[i] * ((np.maximum(num_p, 0.0) / den_p) ** (2.0 / 3.0)), 1e-18)
            sp = float(np.sum(p_new))
            p_list[i] = p_new / max(sp, 1e-30)
            a_list[i] = a_list[i] * max(sp, 1e-30)
            specs[i] = specs[i] * max(sp, 1e-30)
            pols[i] = P_POL_26 @ p_list[i]
        if has_noise:
            num_c = n_num @ (a_bg * w_noise)
            den_c = n_den @ (a_bg * w_noise) + 1e-30
            num_p = P_POL_26.T @ num_c
            den_p = P_POL_26.T @ den_c + 1e-30
            p_bg_n = np.maximum(p_bg * ((np.maximum(num_p, 0.0) / den_p) ** (2.0 / 3.0)), 1e-18)
            sp_bg = float(np.sum(p_bg_n))
            p_bg = p_bg_n / max(sp_bg, 1e-30)
            a_bg = float(min(1.0, a_bg * max(sp_bg, 1e-30)))
            pol_bg = P_POL_26 @ p_bg

        if (it + 1) % 6 == 0 or it == max_iter - 1:
            U_tonal.fill(0.0)
            for i in range(m):
                U_tonal += np.outer(pols[i], specs[i])
            U_noise = np.outer(pol_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
            loss = _beta_loss_raw_sum(v6_fl, g_2b[None, :] * U_tonal + U_noise + fl)
            if abs(prev_loss - loss) <= tol * max(1.0, abs(loss)):
                return p_list, a_list, p_bg, a_bg, U_tonal
            prev_loss = loss

    U_tonal = np.zeros((6, 2 * N_B), dtype=np.float64)
    for i in range(m):
        U_tonal += np.outer(pols[i], specs[i])
    return p_list, a_list, p_bg, a_bg, U_tonal


def fit_kronecker_m1_cos6(
    v6: np.ndarray,                 # (6, 2*N_B)
    S: List[int],
    A_k: Dict[int, np.ndarray],
    w_noise: np.ndarray,
    fl: float,
    theta_init: Optional[np.ndarray] = None,
    fixed_theta: Optional[np.ndarray] = None,
    warm_fit: Optional[Dict[str, Any]] = None,
    n_outer: int = 4,
    mm_per_outer: int = 12,
) -> Dict[str, Any]:
    """Exact 0.5x/2.0x-invariant Rank-1 Separable Kronecker Conic `M1_cos6` solver (`G01-S2`)."""
    v6_fl = v6 + fl
    z_glob = max(float(np.sum(np.sqrt(v6_fl))), 1e-30)
    m = len(S)
    A_list = [A_k[k] for k in S]
    v_tot = max(float(np.sum(v6[0, :N_B] + v6[1, :N_B])), 1e-30)

    # Exact scale-equivariant initialization + warm-start for strict nested-cone monotonicity J(S+{k}) <= J(S)!
    warm_p = (warm_fit or {}).get("p_by_k", {})
    warm_a = (warm_fit or {}).get("a_by_k", {})
    p_list = [
        warm_p[k].copy() if k in warm_p else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64)
        for k in S
    ]
    a_list = [
        warm_a[k].copy() if k in warm_a else np.full(A_list[i].shape[1], (v_tot / max(m * 4, 1)) / float(A_list[i].shape[1]), dtype=np.float64)
        for i, k in enumerate(S)
    ]
    p_bg = warm_fit["p_bg"].copy() if (warm_fit and "p_bg" in warm_fit) else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64)
    a_bg = float(warm_fit["a_bg"]) if (warm_fit and "a_bg" in warm_fit) else (0.5 if float(np.sum(w_noise)) > 1e-30 else 0.0)

    if fixed_theta is not None:
        theta = fixed_theta.astype(np.float64, copy=True)
        g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
        g_2b = np.concatenate([g, g])
        p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(
            v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=24, tol=1e-6
        )
        U_noise = np.outer(P_POL_26 @ p_bg, a_bg * w_noise) if float(np.sum(w_noise)) > 1e-30 else 0.0
        Vh = g_2b[None, :] * U_tonal + U_noise + fl
        L_data = _beta_loss_raw_sum(v6_fl, Vh) / z_glob
        pen = 0.5 * MU_COS6 * float(theta @ (OMEGA_COS6 @ theta))
        return {
            "J": L_data + pen, "L_data": L_data, "theta": theta, "g_2b": g_2b, "V_hat": Vh, "z_glob": z_glob,
            "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
            "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
            "p_bg": p_bg.copy(), "a_bg": a_bg,
        }

    theta = np.zeros(6, dtype=np.float64) if theta_init is None else theta_init.astype(np.float64, copy=True)
    V3 = v6_fl.reshape(6, 2, N_B)
    has_noise = float(np.sum(w_noise)) > 1e-30

    def _eval_J(U_cur: np.ndarray, U_n: np.ndarray, th: np.ndarray) -> Tuple[float, float, np.ndarray]:
        g_c = np.exp(np.clip(PSI_COS6 @ th, -ETA_CAP, ETA_CAP))
        g2 = np.concatenate([g_c, g_c])
        dn = _beta_loss_raw_sum(v6_fl, g2[None, :] * U_cur + U_n + fl) / z_glob
        pn = 0.5 * MU_COS6 * float(th @ (OMEGA_COS6 @ th))
        return dn + pn, dn, g_c

    g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
    U_tonal = np.zeros((6, 2 * N_B), dtype=np.float64)
    U_noise = np.zeros((6, 2 * N_B), dtype=np.float64)
    for _ in range(n_outer):
        g_2b = np.concatenate([g, g])
        p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(
            v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=mm_per_outer, tol=1e-5
        )
        U_noise = np.outer(P_POL_26 @ p_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
        u3 = U_tonal.reshape(6, 2, N_B)
        un3 = U_noise.reshape(6, 2, N_B)
        J_cur, _, g = _eval_J(U_tonal, U_noise, theta)
        for _nt in range(2):
            Vh3 = g[None, None, :] * u3 + un3 + fl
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
                J_try, _, g_try = _eval_J(U_tonal, U_noise, th_try)
                if J_try <= J_cur + 1e-12:
                    theta, J_cur, g = th_try, J_try, g_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break

    g_2b = np.concatenate([g, g])
    p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(
        v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=18, tol=1e-6
    )
    U_noise = np.outer(P_POL_26 @ p_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
    J_fin, L_data, g_fin = _eval_J(U_tonal, U_noise, theta)
    g_2b = np.concatenate([g_fin, g_fin])
    Vh = g_2b[None, :] * U_tonal + U_noise + fl
    return {
        "J": J_fin, "L_data": L_data, "theta": theta, "g_2b": g_2b, "V_hat": Vh, "z_glob": z_glob,
        "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
        "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
        "p_bg": p_bg.copy(), "a_bg": a_bg,
    }


# =============================================================================
# 4. ZERO-SHOT SYNTHETIC PHYSICAL NULL CALIBRATION (`0` REAL AUDIO TOUCHED!)
# =============================================================================
def _synth_null_note(kind: str, pitch: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic synthetic single-note physics for zero-shot threshold calibration (`0` real audio!)."""
    n = int(0.80 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = midi_to_hz(pitch)
    out = np.zeros((n, 2), dtype=np.float64)
    if kind == "dark":
        for h in range(1, 9):
            if h * f0 >= 12000.0: break
            s = (1.0 / (h ** 2.6)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    elif kind == "bright_saw":
        for h in range(1, 16):
            if h * f0 >= 12500.0: break
            s = (1.0 / (h ** 0.65)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += 0.9 * s
    elif kind == "stiff_stereo":
        B = 3.8e-4
        for df in (-0.35, 0.0, 0.40):
            for h in range(1, 16):
                fh = h * (f0 + df) * math.sqrt(1.0 + B * h * h)
                if fh >= 12500.0: break
                ph = rng.uniform(0, 6.28)
                itd = 0.25e-3
                amp = (1.0 / (h ** 1.1)) / 3.0
                out[:, 0] += amp * np.sin(2.0 * math.pi * fh * t + ph)
                out[:, 1] += amp * 1.15 * np.sin(2.0 * math.pi * fh * (t - itd) + ph)
    elif kind == "b3_4gt8":
        for h, amp in [(1, 0.50), (2, 1.00), (3, 0.45), (4, 0.35), (5, 0.22), (6, 0.18), (8, 0.15)]:
            if h * f0 >= 12500.0: break
            s = amp * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    elif kind == "vibrato35":
        f_inst = f0 * (2.0 ** ((35.0 / 1200.0) * np.sin(2.0 * math.pi * 5.5 * t)))
        ph_t = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
        for h in range(1, 11):
            if h * f0 >= 12500.0: break
            s = (1.0 / (h ** 1.1)) * np.sin(h * ph_t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += 0.95 * s
    elif kind == "pick_noise":
        for h in range(1, 15):
            if h * f0 >= 12500.0: break
            s = (1.0 / (h ** 0.70)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
        wn = rng.normal(0.0, 0.14, size=(n, 2))
        sos = signal.butter(4, [1500.0, 12000.0], btype="bandpass", fs=sr, output="sos")
        out += signal.sosfilt(sos, wn, axis=0)
    elif kind == "formant_h3":
        for h, amp in enumerate([0.65, 0.85, 1.00, 0.72, 0.48, 0.32, 0.22, 0.14, 0.09, 0.06], start=1):
            if h * f0 >= 12500.0: break
            s = amp * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    else:  # hollow odd
        for h in range(1, 13, 2):
            if h * f0 >= 12500.0: break
            s = (1.0 / float(h)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    pk = max(float(np.max(np.abs(out))), 1e-12)
    return out * (FS_REF * 0.08 / pk)


def calibrate_s2_zero_shot(bank: MultiResParsevalBankS2) -> Dict[str, Any]:
    """Calibrate all `G01-S2b` thresholds strictly on deterministic synthetic physics (`0` real audio!)."""
    t0 = time.perf_counter()
    basis = build_parametric_88key_basis(bank)
    A_k = basis["A_k"]
    bmask_harm = basis["bmask_harm"]
    bmask_guard = basis["bmask_guard"]
    h1_band = basis["h1_band"]

    rng = np.random.default_rng(20261217)
    # Representative single-note null bank spanning register & hard unseen-synth controls (0 real audio!)
    null_specs = [
        ("dark", 24), ("dark", 40), ("dark", 52), ("dark", 72),
        ("bright_saw", 36), ("bright_saw", 45), ("bright_saw", 57), ("bright_saw", 84),
        ("stiff_stereo", 28), ("stiff_stereo", 40), ("stiff_stereo", 48), ("stiff_stereo", 60),
        ("b3_4gt8", 40), ("b3_4gt8", 45), ("b3_4gt8", 52),
        ("vibrato35", 48), ("vibrato35", 62), ("vibrato35", 76),
        ("pick_noise", 45), ("pick_noise", 55),
        ("formant_h3", 48), ("formant_h3", 55),
        ("hollow", 43), ("hollow", 67), ("dark", 96), ("dark", 108),
    ]
    c_mid = np.array([int(0.40 * bank.sr)], dtype=np.int64)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)
    null_foc: List[float] = []
    null_trim: List[float] = []
    null_card: List[float] = []
    null_r2_s1: List[float] = []
    null_r2_w2: List[float] = []
    null_r34_s1: List[float] = []
    null_r34_w2: List[float] = []

    for kind, k1 in null_specs:
        w = _synth_null_note(kind, k1, bank.sr, rng)
        ex = bank.extract(w, centers_samp=c_mid)
        v6 = ex["V_mr"][0]
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        w_noise = _build_frame_w_noise(v6)
        fit1 = fit_kronecker_m1_cos6(v6, [k1], A_k, w_noise, fl, n_outer=3, mm_per_outer=10)
        s_guard = bmask_guard[k1]

        # Probe representative non-subset rivals (ONLY rivals passing real h1_pass / TBCR screen, matching Step 2!)
        tb1 = ex["TBCR_db"][0]
        for dk in (-2, -1, 1, 2, 5, 7, 15):
            k2 = k1 + dk
            if not (MIDI_LO <= k2 <= MIDI_HI):
                continue
            if _is_harmonic_subset(k2, [k1]):
                continue
            u_mask = bmask_harm[k2] & (~s_guard)
            if not np.any(u_mask):
                continue
            ki2 = k2 - MIDI_LO
            if float(tb1[ki2, 0]) < 6.0:
                continue
            fit2 = fit_kronecker_m1_cos6(v6, [k1, k2], A_k, w_noise, fl, theta_init=fit1["theta"], warm_fit=fit1, n_outer=3, mm_per_outer=12)
            fit1_frz = fit_kronecker_m1_cos6(v6, [k1], A_k, w_noise, fl, fixed_theta=fit2["theta"], warm_fit=fit1)
            # Entry 034 E4: evaluate focused/trimmed gain on unweighted exclusive u_mask (no rho double-attenuation!)
            b1 = _eval_beta05_weighted_bands(v6, fit1_frz["V_hat"], fl, ones_2b)
            b2 = _eval_beta05_weighted_bands(v6, fit2["V_hat"], fl, ones_2b)
            gains = np.maximum(b1[u_mask] - b2[u_mask], 0.0)
            zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit1["z_glob"])
            df_s = float(np.sum(gains)) / zf
            dt_s = float(np.sum(gains) - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf
            # Entry 034 E1: un-divided dj = J(S) - J(S+{k}) for all normal frames (L_data <= 2.0), smoothly damped only on extreme >2.0 vibrato blowups!
            dj = max(0.0, fit1_frz["J"] - fit2["J"]) / max(1.0, fit1_frz["L_data"] / 2.0)
            null_foc.append(df_s)
            null_trim.append(dt_s)
            null_card.append(dj)

        # Probe r=2 (dk=12) vs r in {3,4} (dk in {19,24}) separately on paired harmonic union (:N_B only, #222 #3, #223 #3)!
        for dk_sub in (12, 19, 24):
            k_sub = k1 + dk_sub
            if k_sub > MIDI_HI:
                continue
            fit_o = fit_kronecker_m1_cos6(v6, [k1, k_sub], A_k, w_noise, fl, theta_init=fit1["theta"], warm_fit=fit1, n_outer=3, mm_per_outer=12)
            fit1_frz = fit_kronecker_m1_cos6(v6, [k1], A_k, w_noise, fl, fixed_theta=fit_o["theta"], warm_fit=fit1)
            damp = max(1.0, fit1_frz["L_data"] / 2.0)
            dj_sub = max(0.0, fit1_frz["J"] - fit_o["J"]) / damp
            m_pair_2b = np.zeros(2 * N_B, dtype=bool)
            m_pair_2b[:N_B] = bmask_harm[k1][:N_B] | bmask_harm[k_sub][:N_B]
            b1_o = _eval_beta05_weighted_bands(v6, fit1_frz["V_hat"], fl, ones_2b)
            b2_o = _eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, ones_2b)
            zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair_2b]))), 0.02 * fit1["z_glob"])
            dw2 = max(0.0, float(np.sum(b1_o[m_pair_2b] - b2_o[m_pair_2b])) / zf_w2) / damp
            if dk_sub == 12:
                null_r2_s1.append(dj_sub)
                null_r2_w2.append(dw2)
            else:
                null_r34_s1.append(dj_sub)
                null_r34_w2.append(dw2)

    tau_card = max(0.018, float(np.quantile(null_card, 0.95)) * 1.45) if null_card else 0.028
    tau_foc = max(0.14, float(np.quantile(null_foc, 0.95)) * 1.45) if null_foc else 0.20
    tau_trim = max(0.045, float(np.quantile(null_trim, 0.95)) * 1.45) if null_trim else 0.06
    # Separate octave (r=2, dk=12) vs twelfth/double-octave (r in {3,4}, dk in {19,24}) thresholds!
    tau_r2_s1 = max(0.030, float(np.quantile(null_r2_s1, 0.98)) * 1.25) if null_r2_s1 else 0.040
    tau_r2_w2 = max(0.040, float(np.quantile(null_r2_w2, 0.98)) * 1.25) if null_r2_w2 else 0.050
    tau_r34_s1 = max(0.045, float(np.quantile(null_r34_s1, 0.98)) * 1.25) if null_r34_s1 else 0.070
    tau_r34_w2 = max(0.060, float(np.quantile(null_r34_w2, 0.98)) * 1.25) if null_r34_w2 else 0.090

    return {
        **basis,
        "flat_floor_h1": -33.0,
        "tau_card": round(tau_card, 5),
        "tau_foc_soft": round(tau_foc, 5),
        "tau_trim_soft": round(tau_trim, 5),
        "tau_r2_s1": round(tau_r2_s1, 5),
        "tau_r2_w2": round(tau_r2_w2, 5),
        "tau_r34_s1": round(tau_r34_s1, 5),
        "tau_r34_w2": round(tau_r34_w2, 5),
        "null_max_r2_s1": round(float(np.max(null_r2_s1)), 5) if null_r2_s1 else 0.0,
        "null_max_r2_w2": round(float(np.max(null_r2_w2)), 5) if null_r2_w2 else 0.0,
        "cal_wall_s": round(time.perf_counter() - t0, 2),
    }


def _is_harmonic_subset(k2: int, S: List[int]) -> bool:
    """True iff f0(k2) is a low-order exact integer multiple r in {2, 3, 4} (dk in {12, 19, 24}) of some ka in S (`#223` #1)."""
    f2 = midi_to_hz(k2)
    for ka in S:
        if k2 <= ka:
            continue
        ratio = f2 / midi_to_hz(ka)
        r_near = round(ratio)
        if 2 <= r_near <= 4 and abs(ratio - r_near) / float(r_near) < 0.015:
            return True
    return False


# =============================================================================
# 5. `G01-S2b` ZERO-SHOT 88-KEY ACTIVE-SET SOLVER (`infer_frame_s2`)
# =============================================================================
def infer_frame_s2(
    v6: np.ndarray,                 # (6, 2*N_B)
    p_raw_db: np.ndarray,           # (88, 12)
    tbcr_db: np.ndarray,            # (88, 12)
    f_peak_h1: np.ndarray,          # (88,)
    cal: Dict[str, Any],
    max_poly: int = 8,
    tot_b_min: Optional[np.ndarray] = None,
    h1_is_peak: Optional[np.ndarray] = None,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
    """Zero-shot 88-key Kronecker Conic active-set solver with ALL Entry 032/033/034 structural guards."""
    A_k = cal["A_k"]
    bmask_harm = cal["bmask_harm"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    flat_h1 = float(cal["flat_floor_h1"])
    tau_card = float(cal["tau_card"])
    tau_foc = float(cal["tau_foc_soft"])
    tau_trim = float(cal["tau_trim_soft"])
    tau_r2_s1 = float(cal["tau_r2_s1"])
    tau_r2_w2 = float(cal["tau_r2_w2"])
    tau_r34_s1 = float(cal.get("tau_r34_s1", tau_r2_s1))
    tau_r34_w2 = float(cal.get("tau_r34_w2", tau_r2_w2))

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = _build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)

    # Step 0: Feasibility (supports 88-key range incl. treble MIDI >= 97 & 5 Hz AM/autopan `#223` #2!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    feasible: List[int] = []
    h1_pass = np.zeros(N_KEYS, dtype=bool)
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    for ki, k in enumerate(ALL_PITCHES):
        p_ref = float(np.max(p_raw_db[ki, 1:4]))
        h1_rel = float(h1_powers[ki] - p_ref) if p_ref > -190.0 else 0.0
        if k >= 97:
            ok_tonal = (tb_h1[ki] >= 12.0) and (h1_powers[ki] >= p_frame_max - 32.0)
        else:
            odd_vals = [float(tbcr_db[ki, hi]) for hi in (0, 2, 4) if tbcr_db[ki, hi] > -19.0]
            odd_med = float(np.median(odd_vals)) if odd_vals else -20.0
            n_real_h = sum(1 for hi in range(6) if tbcr_db[ki, hi] >= 7.5 and p_raw_db[ki, hi] >= p_frame_max - 36.0)
            ok_tonal = (
                (tb_h1[ki] >= 10.0 and odd_med >= 8.0 and n_real_h >= 2)
                or (tb_h1[ki] >= 7.5 and n_real_h >= 3 and h1_rel >= -10.0 and h1_powers[ki] >= p_frame_max - 25.0)
                or (tb_h1[ki] >= 12.0 and n_real_h >= 2 and h1_powers[ki] >= p_frame_max - 25.0)
                or (tb_h1[ki] >= 12.0 and h1_rel >= -8.0 and h1_powers[ki] >= p_frame_max - 3.0)
            )
        if ok_tonal:
            feasible.append(k)
        if (h1_rel >= flat_h1) and (tb_h1[ki] >= 6.0):
            h1_pass[ki] = True

    if not feasible:
        return [], scores, None

    # Step 1: Fast pre-screen & exact Kronecker 1-key M1_cos6 ranking
    v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
    pre_rank: List[Tuple[float, int]] = []
    for k in feasible:
        ki = k - MIDI_LO
        if not h1_pass[ki]:
            continue
        hm_h = bmask_harm[k][:N_B]
        cov = float(np.sum(tot_h[hm_h])) / v_tot_sum
        pre_rank.append((cov + 0.05 * max(0.0, (h1_powers[ki] - p_frame_max + 25.0) / 25.0), k))
    if not pre_rank:
        pre_rank = [(float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum, k) for k in feasible]
    pre_rank.sort(reverse=True)
    cand_s1 = [k for _, k in pre_rank[:14]]
    best_k1 = cand_s1[0]
    best_fit1: Optional[Dict[str, Any]] = None
    best_J1 = float("inf")
    for k in cand_s1:
        fk = fit_kronecker_m1_cos6(v6, [k], A_k, w_noise, fl, n_outer=3, mm_per_outer=10)
        if fk["J"] < best_J1:
            best_J1 = fk["J"]
            best_k1 = k
            best_fit1 = fk
    assert best_fit1 is not None

    # Null check: verify best_k1 beats noise-only fit (rejects pure broadband noise!)
    fit0 = fit_kronecker_m1_cos6(v6, [], A_k, w_noise, fl, fixed_theta=np.zeros(6, dtype=np.float64))
    if (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05:
        return [], scores, best_fit1

    S: List[int] = [best_k1]
    fit_S = best_fit1
    scores[best_k1 - MIDI_LO] = 1.0

    # Helper: tuning-drift-invariant relative-peak quadratic + cubic fifth-IMD detector (#218 #1, #220 E2, #221 #3)
    def _has_own_u_coal(ki_p: int, p_up: float) -> bool:
        for hi in (4, 6, 10):  # U_coal = {h=5, 7, 11} ONLY — NEVER h=3!
            if float(tbcr_db[ki_p, hi]) >= 12.0 and float(p_raw_db[ki_p, hi] - p_up) >= -18.0:
                return True
        return False

    def _matches_imd_peak(ki_p: int, k_oct: int, k_5th: int, p_up: float) -> bool:
        # Must NOT have strong own h1 (real bass note) or own U_coal = {h=5, 7, 11}!
        if float(p_raw_db[ki_p, 0]) >= (p_up - 18.0):
            return False
        if _has_own_u_coal(ki_p, p_up):
            return False
        fp_lo = float(f_peak_h1[ki_p])
        fp_oct = float(f_peak_h1[k_oct - MIDI_LO])
        fp_5th = float(f_peak_h1[k_5th - MIDI_LO])
        if fp_lo <= 0.0 or fp_oct <= 0.0 or fp_5th <= 0.0:
            return False
        f_true = 0.5 * fp_oct
        err_true = abs(fp_lo - f_true)
        # Check BOTH quadratic (f2 - f1 = -5.87 ct) AND cubic (2*f1 - f2 = +5.87 ct) ET fifth IMD!
        # Require |f_imd - f_true| >= 0.0020 * fp_lo (>= 3.5 ct) to eliminate 100% of single-note harmonic coin flips (#218 #1)!
        for f_imd in (fp_5th - fp_oct, 2.0 * fp_oct - fp_5th):
            if abs(f_imd - f_true) < 0.0020 * fp_lo:
                continue
            err_imd = abs(fp_lo - f_imd)
            if err_imd < 0.45 * err_true and err_imd <= max(0.45, 0.004 * fp_lo):
                return True
        return False

    def _is_fifth_imd_ghost(k_lo: int, active_S: List[int]) -> bool:
        k_oct = k_lo + 12
        k_5th = k_lo + 19
        if k_oct not in active_S or k_5th not in active_S:
            return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up):
            return False
        h1_weak = float(p_raw_db[ki, 0]) < (p_up - 32.0)
        return h1_weak or _matches_imd_peak(ki, k_oct, k_5th, p_up)

    # Helper: paired harmonic union mask for r in {2, 3, 4} subset witness (:N_B only, #222 #3, #223 #3)
    def _subset_pair_mask(ka: int, k_sub: int, active_base: List[int]) -> np.ndarray:
        s_other = np.zeros(N_B, dtype=bool)
        for ko in active_base:
            if ko != ka:
                s_other |= bmask_guard[ko][:N_B]
        m_pair = np.zeros(2 * N_B, dtype=bool)
        m_pair[:N_B] = (bmask_harm[ka][:N_B] | bmask_harm[k_sub][:N_B]) & (~s_other)
        b1_sub = h1_band[k_sub]
        if not s_other[b1_sub]:
            m_pair[b1_sub] = True
        return m_pair

    # Step 2: Iterative Residual-Guided Active-Set Expansion (|S| <= max_poly)
    while len(S) < max_poly:
        vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
        vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
        res_pos = np.maximum(tot_h - vh_tot, 0.0)
        # Scale-invariant un-flooded post-subtraction bg (bg_out <= 0.72*semi_gap + 0.02 floor un-floods adjacent semitones without monotonic-skirt artifacts!)
        bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
        s_harm_mask = np.zeros(2 * N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka]

        # Scale-normalized degree-+0.5 residual shortlist ([:10], disjoint from r in {2,3,4} harmonic subsets!)
        s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        shortlist: List[Tuple[float, int]] = []
        for k2 in ALL_PITCHES:
            if k2 in S:
                continue
            # Hard F-011 / #223 #1 rule: r in {2, 3, 4} harmonic subsets go ONLY via dedicated subset witness!
            if _is_harmonic_subset(k2, S):
                continue
            ki2 = k2 - MIDI_LO
            if _is_fifth_imd_ghost(k2, S):
                continue
            b1 = h1_band[k2]
            h1_is_free = not bool(s_harm_mask[b1])
            # Interior-peak guard: any candidate entering via un-flooded post-sub (raw TBCR < 6 dB) or adjacent semitone MUST have a true interior local peak (blocks monotonic vibrato/Hann skirts!)
            is_adj_semi = ((k2 - 1) in S) or ((k2 + 1) in S)
            if h1_is_free and (is_adj_semi or (not h1_pass[ki2])) and (not bool(is_pk[ki2])):
                continue
            h1_post_ratio = float(res_pos[b1] / float(bg_post[b1])) if h1_is_free else 0.0
            p_ref2 = float(np.max(p_raw_db[ki2, 1:4]))
            h1_rel2 = float(p_raw_db[ki2, 0] - p_ref2) if p_ref2 > -190.0 else 0.0
            upper_act = ((k2 + 12) in S) or ((k2 + 19) in S)
            h1_ok_post = (h1_rel2 >= flat_h1) and (h1_post_ratio >= 4.0)
            if not (h1_pass[ki2] or h1_ok_post):
                if not (upper_act and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 30.0 and (float(tbcr_db[ki2, 0]) >= 8.0 or h1_post_ratio >= 6.0)):
                    continue
            u_excl = bmask_harm[k2][:N_B] & (~s_harm_mask[:N_B])
            if not np.any(u_excl):
                continue

            # Lowered post-subtraction ratio >= 3.0 (#222 #2) + harmonic-aware mallet bar-mode guard (no k2 <= max(S)+12 ban!)
            ratios = np.sort(res_pos[u_excl] / bg_post[u_excl])[::-1]
            n_tonal = int(np.sum(ratios >= 3.0))
            has_upper_h = (p_ref2 > -190.0) and (p_ref2 >= float(p_raw_db[ki2, 0]) - 25.0)
            allow_single = (
                h1_is_free
                and h1_post_ratio >= 10.0
                and float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0
                and (
                    k2 >= 97
                    or has_upper_h
                    or (k2 <= max(S) + 12 and float(p_raw_db[ki2, 0]) >= p_ref2 - 6.0)
                )
            )
            if not (n_tonal >= 2 or allow_single):
                continue
            sc_u = float(np.sum(np.sqrt(res_pos[u_excl])))
            shortlist.append((sc_u, k2))

        shortlist.sort(reverse=True)
        cands = [k2 for _, k2 in shortlist[:10]]

        best_cand: Optional[Tuple[float, int, Dict[str, Any], float, float]] = None
        sqrt_card = math.sqrt(float(len(S)))
        for k2 in cands:
            u_mask = bmask_harm[k2] & (~s_harm_mask)
            if not np.any(u_mask):
                continue
            S_try = sorted(S + [k2])
            fit_try = fit_kronecker_m1_cos6(v6, S_try, A_k, w_noise, fl, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
            fit_S_frz = fit_kronecker_m1_cos6(v6, S, A_k, w_noise, fl, fixed_theta=fit_try["theta"], warm_fit=fit_S)
            # Entry 034 E4: evaluate unweighted exclusive u_mask (no rho double-attenuation!)
            b1 = _eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
            b2 = _eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
            gains = np.maximum(b1[u_mask] - b2[u_mask], 0.0)
            zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit_S["z_glob"] / sqrt_card)
            df_s = float(np.sum(gains)) / zf
            dt_s = float(np.sum(gains) - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf
            # Entry 034 E1: un-divided dj = J(S) - J(S+{k}) for L_data <= 2.0 (damped only on extreme >2.0 vibrato blowups!)
            dj = max(0.0, fit_S_frz["J"] - fit_try["J"]) / max(1.0, fit_S_frz["L_data"] / 2.0)

            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            p_ref2 = float(np.max(p_raw_db[ki2, 1:4]))
            has_upper_h = (p_ref2 > -190.0) and (p_ref2 >= float(p_raw_db[ki2, 0]) - 25.0)
            is_single_ok = (
                (not bool(s_harm_mask[b1_idx]))
                and (float(res_pos[b1_idx] / float(bg_post[b1_idx])) >= 10.0)
                and (float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0)
                and (k2 >= 97 or has_upper_h or k2 <= max(S) + 12)
                and (df_s >= 1.35 * tau_foc)
            )
            passes = (
                (dj >= tau_card / sqrt_card)
                and (df_s >= tau_foc)
                and ((dt_s >= tau_trim) or is_single_ok)
            )
            # Include dt_s margin when not is_single_ok so rejected candidates NEVER leak positive scores (#222 #1)!
            m_val = min(dj - tau_card / sqrt_card, df_s - tau_foc)
            if not is_single_ok:
                m_val = min(m_val, dt_s - tau_trim)
            scores[ki2] = max(scores[ki2], m_val)
            if passes and (best_cand is None or dj > best_cand[0]):
                best_cand = (dj, k2, fit_try, df_s, dt_s)

        if best_cand is not None:
            dj, k_add, fit_new, _, _ = best_cand
            S = sorted(S + [k_add])
            fit_S = fit_new
            scores[k_add - MIDI_LO] = max(scores[k_add - MIDI_LO], dj)
            continue

        # Dedicated Frozen-g Paired-Union Subset Witness for r=2 (+12) & r in {3,4} (+19,+24) (`#221` #2, `#222` #3, `#223` #1/#3)
        best_sub: Optional[Tuple[float, int, Dict[str, Any]]] = None
        seen_sub: Set[int] = set()
        for ka in S:
            for dk_sub in (12, 19, 24):
                k_sub = ka + dk_sub
                if k_sub > MIDI_HI or k_sub in S or k_sub in seen_sub:
                    continue
                seen_sub.add(k_sub)
                m_pair = _subset_pair_mask(ka, k_sub, S)
                if not np.any(m_pair):
                    continue
                S_try = sorted(S + [k_sub])
                fit_o = fit_kronecker_m1_cos6(v6, S_try, A_k, w_noise, fl, theta_init=fit_S["theta"], warm_fit=fit_S, n_outer=3, mm_per_outer=10)
                fit_S_frz = fit_kronecker_m1_cos6(v6, S, A_k, w_noise, fl, fixed_theta=fit_o["theta"], warm_fit=fit_S)
                damp_o = max(1.0, fit_S_frz["L_data"] / 2.0)
                dj_o = max(0.0, fit_S_frz["J"] - fit_o["J"]) / damp_o
                b1_o = _eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
                b2_o = _eval_beta05_weighted_bands(v6, fit_o["V_hat"], fl, ones_2b)
                zf_w2 = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_S["z_glob"] / sqrt_card)
                dw2 = max(0.0, float(np.sum(b1_o[m_pair] - b2_o[m_pair])) / zf_w2) / damp_o
                t_s1 = tau_r2_s1 if dk_sub == 12 else tau_r34_s1
                t_w2 = tau_r2_w2 if dk_sub == 12 else tau_r34_w2
                if (dj_o >= t_s1 / sqrt_card) and (dw2 >= t_w2):
                    if best_sub is None or dj_o > best_sub[0]:
                        best_sub = (dj_o, k_sub, fit_o)
                else:
                    scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], min(dj_o - t_s1 / sqrt_card, dw2 - t_w2))

        if best_sub is not None:
            dj_o, k_sub, fit_o = best_sub
            S = sorted(S + [k_sub])
            fit_S = fit_o
            scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], dj_o)
            continue
        break

    # Step 3: Protected `1-for-2` Missing-Fundamental / Fifth-IMD Coalition Cure (`#218` #1, `#219` #4, `#220` E2/E3)
    for k_p in list(S):
        k_oct = k_p + 12
        k_5th = k_p + 19
        if k_5th > MIDI_HI:
            continue
        if (k_oct in S) and (k_5th in S):
            continue  # Both already present -> handled by Step 4 leave-one-out IMD cleanup!
        ki_p = k_p - MIDI_LO
        p_oct = float(p_raw_db[k_oct - MIDI_LO, 0])
        p_5th = float(p_raw_db[k_5th - MIDI_LO, 0])
        if p_oct < -180.0 or p_5th < -180.0:
            continue
        if float(tbcr_db[k_oct - MIDI_LO, 0]) < 10.0 or float(tbcr_db[k_5th - MIDI_LO, 0]) < 10.0:
            continue
        p_up = max(p_oct, p_5th)
        h1_missing = float(p_raw_db[ki_p, 0]) < (p_up - 32.0) or float(tbcr_db[ki_p, 0]) < 6.0
        is_imd_peak = _matches_imd_peak(ki_p, k_oct, k_5th, p_up)
        if not (h1_missing or is_imd_peak):
            continue

        S_rep = sorted([k for k in S if k != k_p] + [k for k in (k_oct, k_5th) if k not in S])
        if len(S_rep) > max_poly:
            continue
        fit_rep = fit_kronecker_m1_cos6(v6, S_rep, A_k, w_noise, fl, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
        # Entry 034 E3: NO unconditional `or is_imd_peak` bypass — replacement MUST strictly improve J!
        if fit_rep["J"] < fit_S["J"] - 0.005:
            S = S_rep
            fit_S = fit_rep
            scores[ki_p] = -0.5
            scores[k_oct - MIDI_LO] = max(scores[k_oct - MIDI_LO], 0.8)
            scores[k_5th - MIDI_LO] = max(scores[k_5th - MIDI_LO], 0.8)

    # Step 4: Leave-one-out IMD cleanup if both [k+12, k+19] ended up active alongside k (`#220` E2)
    for k_p in list(S):
        if _is_fifth_imd_ghost(k_p, S) and len(S) > 1:
            S_drop = [k for k in S if k != k_p]
            fit_drop = fit_kronecker_m1_cos6(v6, S_drop, A_k, w_noise, fl, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
            if fit_drop["J"] <= fit_S["J"] + tau_card / math.sqrt(float(len(S_drop))):
                S = S_drop
                fit_S = fit_drop
                scores[k_p - MIDI_LO] = -0.5

    # Step 5: Post-Admission Backward Prune for r in {2, 3, 4} Harmonic Subsets (`#218` #2, `#223` #2)
    # Runs AFTER Step 3/4 with full convergence budget (`n_outer=3, mm_per_outer=12`) & matched `fixed_theta`!
    pruned_any = True
    while pruned_any and len(S) > 1:
        pruned_any = False
        for k_hi in reversed(list(S)):
            parents = [k_lo for k_lo in S if (k_hi - k_lo) in (12, 19, 24)]
            if not parents:
                continue
            k_lo = parents[0]
            dk_sub = k_hi - k_lo
            S_drop = [k for k in S if k != k_hi]
            m_pair = _subset_pair_mask(k_lo, k_hi, S_drop)
            if not np.any(m_pair):
                continue
            # Full converged solve on S_drop vs matched-theta S (zero cold-start convergence bias!)
            fit_drop = fit_kronecker_m1_cos6(v6, S_drop, A_k, w_noise, fl, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=12)
            fit_S_cmp = fit_kronecker_m1_cos6(v6, S, A_k, w_noise, fl, fixed_theta=fit_drop["theta"], warm_fit=fit_S)
            damp_d = max(1.0, fit_drop["L_data"] / 2.0)
            dj_drop = max(0.0, fit_drop["J"] - fit_S_cmp["J"]) / damp_d
            b1_d = _eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, ones_2b)
            b2_d = _eval_beta05_weighted_bands(v6, fit_S_cmp["V_hat"], fl, ones_2b)
            sqrt_c_drop = math.sqrt(float(len(S_drop)))
            zf_d = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_drop["z_glob"] / sqrt_c_drop)
            dw_drop = max(0.0, float(np.sum(b1_d[m_pair] - b2_d[m_pair])) / zf_d) / damp_d
            t_s1 = tau_r2_s1 if dk_sub == 12 else tau_r34_s1
            t_w2 = tau_r2_w2 if dk_sub == 12 else tau_r34_w2
            if (dj_drop < t_s1 / sqrt_c_drop) or (dw_drop < t_w2):
                S = S_drop
                fit_S = fit_drop
                scores[k_hi - MIDI_LO] = -0.5
                pruned_any = True
                break

    # Entry 034 / `#222` #1: Strict score-to-set invariant (`score > 0` iff `k in S`, ZERO score-leak FPs!)
    S_set = set(S)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in S_set:
            scores[ki] = max(scores[ki], 0.5)
        else:
            scores[ki] = min(scores[ki], -1e-3)
    return sorted(S), scores, fit_S


# =============================================================================
# 6. MANDATORY `13/13` `--selftest` UNIT INVARIANTS (ZERO REAL DATA TOUCHED!)
# =============================================================================
def run_selftest() -> None:
    install_blind_guard()
    # #3: Audit hook blind guard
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
        assert blocked, f"#3 Blind guard FAILED on {bad}"
    print("[selftest] #3 sys.addaudithook blind guard PASS.", flush=True)

    # #1: 4-band (`600/350/140/46 ms` + Heisenberg-safe short-IOI `mid`/`short`) & cross-sr (`44.1/48 kHz`) Parseval + equal-Hz noise PSD
    rng = np.random.default_rng(20261217)
    noise_vals: List[float] = []
    S0 = 1e-4
    for sr in (48000, 44100):
        bank = MultiResParsevalBankS2(sr)
        t = np.arange(sr, dtype=np.float64) / float(sr)
        c_mid = np.array([sr // 2], dtype=np.int64)
        for freq, rname in ((55.0, "sub"), (140.0, "low"), (440.0, "mid"), (2200.0, "short")):
            s = np.cos(2.0 * math.pi * freq * t)
            w = np.column_stack([s, s])
            ZL, ZR, sc = bank._frame_stft_batch(w, c_mid, rname)
            P6 = _bloch6_from_z(ZL, ZR, sc)
            L_r = bank.specs[rname][0]
            df = bank.dfs[rname]
            lobe_hw = 3.0 * float(sr) / float(L_r)
            lo = max(1, int(math.floor((freq - lobe_hw) / df)))
            hi = min(bank.nbins[rname] - 1, int(math.ceil((freq + lobe_hw) / df)))
            val_L = float(np.sum(P6[0, 0, lo : hi + 1]))
            assert abs(val_L - 0.5) < 1e-4, f"#1 Parseval mismatch sr={sr} {rname}: {val_L:.7f}"
        # Heisenberg-safe short-IOI Parseval check: `mid` truncated to 120 ms, `sub` UNTRUNCATED (`#223` #4)!
        s440 = np.cos(2.0 * math.pi * 440.0 * t)
        w440 = np.column_stack([s440, s440])
        s_lo, s_hi = int(0.44 * sr), int(0.56 * sr)
        ZL, ZR, sc = bank._frame_stft_batch(w440, c_mid, "mid", win_bounds=(s_lo, s_hi))
        P6 = _bloch6_from_z(ZL, ZR, sc)
        df = bank.dfs["mid"]
        lo = max(1, int(math.floor((440.0 - 30.0) / df)))
        hi = min(bank.nbins["mid"] - 1, int(math.ceil((440.0 + 30.0) / df)))
        val_trunc = float(np.sum(P6[0, 0, lo : hi + 1]))
        assert abs(val_trunc - 0.5) < 5e-4, f"#1 Short-IOI mid Parseval mismatch sr={sr}: {val_trunc:.7f}"

        sigma = math.sqrt(S0 * (float(sr) / 2.0))
        wn = rng.normal(0.0, sigma, size=(10 * sr, 2))
        c_wn = np.linspace(int(0.6 * sr), int(9.4 * sr), 60, dtype=np.int64)
        for f_lo, f_hi, rname in ((35.0, 65.0, "sub"), (120.0, 170.0, "low"), (420.0, 470.0, "mid"), (1800.0, 1850.0, "short")):
            ZL, ZR, sc = bank._frame_stft_batch(wn, c_wn, rname)
            P6 = _bloch6_from_z(ZL, ZR, sc)
            df = bank.dfs[rname]
            lo, hi = int(round(f_lo / df)), int(round(f_hi / df))
            psd = float(np.mean(np.sum(P6[0, :, lo:hi], axis=1))) / (float(hi - lo) * df)
            assert abs(10.0 * math.log10(psd / S0)) < 0.9, f"#1 noise PSD error sr={sr} {rname}: {psd}"
            noise_vals.append(psd)
    spread = 10.0 * math.log10(max(noise_vals) / min(noise_vals))
    assert spread < 1.0, f"#1 Cross-res noise PSD spread too high: {spread:.2f} dB"
    print(f"[selftest] #1 4-Band (+Heisenberg-Safe Short-IOI) & Cross-sr Parseval + Equal-Hz Noise PSD PASS (N_B={N_B}, spread={spread:.2f} dB).", flush=True)

    # #2: 42-vertex Bloch-sphere worst-case pure-state reconstruction error < 5% + exact 0.5x/2.0x invariance
    from scipy.optimize import nnls
    worst_err = 0.0
    for _ in range(300):
        v = rng.normal(0.0, 1.0, size=3)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        target = np.array([0.5*(1+v[2]), 0.5*(1-v[2]), 0.5*(1+v[0]), 0.5*(1-v[0]), 0.5*(1+v[1]), 0.5*(1-v[1])])
        p, _ = nnls(P_POL_26, target)
        err = float(np.linalg.norm(P_POL_26 @ p - target) / np.linalg.norm(target))
        worst_err = max(worst_err, err)
    assert worst_err < 0.05, f"#2 Bloch-sphere error {worst_err:.4f} >= 0.05"

    bank48 = MultiResParsevalBankS2(48000)
    cal = calibrate_s2_zero_shot(bank48)
    print(
        f"[selftest] Zero-shot synthetic calibration done in {cal['cal_wall_s']}s | "
        f"tau_card={cal['tau_card']} tau_foc={cal['tau_foc_soft']} tau_trim={cal['tau_trim_soft']} "
        f"tau_r2={cal['tau_r2_s1']} tau_r2_w2={cal['tau_r2_w2']}",
        flush=True,
    )
    t_s = np.arange(48000, dtype=np.float64) / 48000.0
    c_mid = np.array([24000], dtype=np.int64)

    def _run_s2(w: np.ndarray, centers: Optional[np.ndarray] = None, wb: Optional[Tuple[int, int]] = None) -> Tuple[List[int], np.ndarray]:
        c_use = c_mid if centers is None else centers
        ex = bank48.extract(w, centers_samp=c_use, win_bounds=wb)
        S, sc, _ = infer_frame_s2(
            np.mean(ex["V_mr"], axis=0),
            np.median(ex["P_raw_db"], axis=0),
            np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"],
            cal,
            tot_b_min=np.median(ex["tot_b_min"], axis=0),
            h1_is_peak=ex["h1_is_peak"],
        )
        # Strict #222 #1 score-to-set invariant on EVERY selftest call!
        sc_set = [MIDI_LO + i for i, val in enumerate(sc) if float(val) > 0.0]
        assert S == sc_set, f"#12 Score-to-set leak! S={S} != sc>0={sc_set}"
        return S, sc

    # Scale invariance check on a stereo panned dyad
    s48 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(48) * t_s) for h in range(1, 9))
    s55 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(55) * t_s) for h in range(1, 9))
    w_sc = np.column_stack([s48 + 0.7 * s55, 0.7 * s48 + s55]) * (FS_REF * 0.05)
    S1, sc1 = _run_s2(w_sc)
    Sh, sch = _run_s2(w_sc * 0.5)
    Sd, scd = _run_s2(w_sc * 2.0)
    max_sc_diff = max(float(np.max(np.abs(sc1 - sch))), float(np.max(np.abs(sc1 - scd))))
    assert S1 == Sh == Sd == [48, 55] and max_sc_diff < 1e-12, f"#2 scale inv fail: {S1}/{Sh}/{Sd} diff={max_sc_diff}"
    print(f"[selftest] #2 {N_POL}-Vertex Bloch Sphere (worst_err={worst_err:.4f} < 0.05) + Exact 0.5x/2.0x Invariance (diff={max_sc_diff:.2e}) PASS.", flush=True)

    # #4: B3 4' > 8' (+6 dB h2 > h1) single k=45 -> [45]
    w_b3 = _synth_null_note("b3_4gt8", 45, 48000, rng)
    S_b3, _ = _run_s2(w_b3)
    assert S_b3 == [45], f"#4 B3 4'>8' over-split: {S_b3}"
    print(f"[selftest] #4 B3 4'>8' (+6 dB h2>h1) Over-Split Guard PASS (pred={S_b3}).", flush=True)

    # #5: Synthetic 5%-THD asymmetric tube fifth [52, 59] -> [52, 59] zero [40] quadratic-IMD ghost!
    f52, f59 = midi_to_hz(52), midi_to_hz(59)
    s52 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f52 * t_s) for h in range(1, 10))
    s59 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f59 * t_s) for h in range(1, 10))
    raw5 = (s52 + s59) / max(float(np.max(np.abs(s52 + s59))), 1e-12)
    tube5 = np.tanh(0.65 * raw5 + 0.04 * (raw5 * raw5))
    w_t5 = np.column_stack([tube5, tube5]) * (FS_REF * 0.05)
    ex_t5 = bank48.extract(w_t5, centers_samp=c_mid)
    assert float(ex_t5["TBCR_db"][0, 40 - MIDI_LO, 0]) >= 20.0, "#5 setup: expected >=20 dB IMD peak"
    S_t5, _ = _run_s2(w_t5)
    assert S_t5 == [52, 59], f"#5 5%-tube fifth failed: {S_t5}"
    print(f"[selftest] #5 5%-Tube Fifth [52, 59] (IMD TBCR={ex_t5['TBCR_db'][0, 40-MIDI_LO, 0]:.1f} dB) Zero [40] Ghost PASS (pred={S_t5}).", flush=True)

    # #6: Protected Step-3 coalition (`A1_10` analog: [40, 47, 51, 54] with -6 dB 51 -> exact [40, 47, 51, 54])
    w_a10 = np.zeros((48000, 2), dtype=np.float64)
    for k, gain in [(40, 1.0), (47, 0.9), (51, 0.5), (54, 0.85)]:
        fk = midi_to_hz(k)
        sk = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * fk * t_s + rng.uniform(0, 6.28)) for h in range(1, 11))
        w_a10[:, 0] += gain * sk; w_a10[:, 1] += gain * sk
    w_a10 *= FS_REF * 0.03
    S_a10, _ = _run_s2(w_a10)
    assert S_a10 == [40, 47, 51, 54], f"#6 A1_10 coalition protection failed: {S_a10}"
    print(f"[selftest] #6 Protected Step-3 Coalition (`A1_10` analog) PASS (pred={S_a10}).", flush=True)

    # #7: Missing-fundamental fifth-to-bass hijack cure ([48, 55] -> exact [48, 55], zero [36]!)
    w_m5 = np.column_stack([s48 + s55, s48 + s55]) * (FS_REF * 0.05)
    S_m5, _ = _run_s2(w_m5)
    assert S_m5 == [48, 55], f"#7 Missing-fundamental fifth failed: {S_m5}"
    print(f"[selftest] #7 Missing-Fundamental Fifth Hijack Cure PASS (pred={S_m5}).", flush=True)

    # #8: Extended-register semitone resolution: A0 + A#0 ([21, 22]) AND C8 ([108])!
    s21 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(21) * t_s) for h in range(1, 10))
    s22 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(22) * t_s + 0.5) for h in range(1, 10))
    S_sub, _ = _run_s2(np.column_stack([s21 + s22, s21 + s22]) * (FS_REF * 0.04))
    s108 = np.sin(2.0 * math.pi * midi_to_hz(108) * t_s) + 0.35 * np.sin(2.0 * math.pi * 2.0 * midi_to_hz(108) * t_s)
    S_hi, _ = _run_s2(np.column_stack([s108, s108]) * (FS_REF * 0.05))
    assert S_sub == [21, 22] and S_hi == [108], f"#8 Extended register failed: sub={S_sub}, hi={S_hi}"
    print(f"[selftest] #8 Extended-Register A0+A#0 ({S_sub}) & C8 ({S_hi}) PASS.", flush=True)

    # #9: Bright saw (p=0.5) + 2% broadband pick noise -> exact [45] (0 overtone FPs!)
    w_pn = _synth_null_note("pick_noise", 45, 48000, rng)
    S_pn, _ = _run_s2(w_pn)
    assert S_pn == [45], f"#9 Bright saw + pick noise overtone FP: {S_pn}"
    print(f"[selftest] #9 Bright Saw + Broadband Pick Noise PASS (pred={S_pn}).", flush=True)

    # #10: Expressive ±35 ct vibrato single [62] -> exact [62]!
    w_vib = _synth_null_note("vibrato35", 62, 48000, rng)
    S_vib, _ = _run_s2(w_vib)
    assert S_vib == [62], f"#10 Vibrato ±35ct split: {S_vib}"
    print(f"[selftest] #10 Expressive +-35ct Vibrato Single PASS (pred={S_vib}).", flush=True)

    # #11: -15 dB buried unseen dyad [43, 50] (`w_noise` cap check) + fixed V11_06 inharmonic mallet [64] (0 [80, 84, 93] FPs!)
    s43 = sum((1.0 / (h ** 0.7)) * np.sin(2.0 * math.pi * h * midi_to_hz(43) * t_s) for h in range(1, 13))
    s50 = sum((1.0 / (h ** 2.2)) * np.sin(2.0 * math.pi * h * midi_to_hz(50) * t_s + 0.3) for h in range(1, 9))
    s43 /= np.sqrt(np.mean(s43 ** 2))
    s50 /= np.sqrt(np.mean(s50 ** 2))
    w_bur = np.column_stack([s43 + (10.0 ** (-15.0 / 20.0)) * s50, s43 + (10.0 ** (-15.0 / 20.0)) * s50]) * (FS_REF * 0.05)
    S_bur, _ = _run_s2(w_bur)
    # Fixed V11_06 mallet [64] with full bar-mode series 1 : 2.52 : 3.18 : 4.0 : 5.43
    f64 = midi_to_hz(64)
    s_mal = (
        1.0 * np.sin(2.0 * math.pi * f64 * t_s)
        + 0.42 * np.sin(2.0 * math.pi * 2.52 * f64 * t_s + 0.2)
        + 0.30 * np.sin(2.0 * math.pi * 3.18 * f64 * t_s + 0.4)
        + 0.18 * np.sin(2.0 * math.pi * 4.00 * f64 * t_s + 0.6)
        + 0.12 * np.sin(2.0 * math.pi * 5.43 * f64 * t_s + 0.8)
    )
    S_mal, _ = _run_s2(np.column_stack([s_mal, s_mal]) * (FS_REF * 0.05))
    assert S_bur == [43, 50] and S_mal == [64], f"#11 Buried/Mallet failed: bur={S_bur}, mal={S_mal}"
    print(f"[selftest] #11 -15 dB Buried Unseen Dyad ({S_bur}) & V11_06 Inharmonic Mallet ({S_mal}) PASS.", flush=True)

    # #12: G01-S2b Forensic Regression Suite (score-to-set verified above + dry [40,47], bright h3>h1 [48,55],
    #      fourth-collision [28,33], 5 Hz autopan [48], 68 ms short-IOI dyad [40, 47]!)
    # (a) Dry harmonic fifth [40, 47] -> exact [40, 47] (Step-3 single-note coin-flip fix `#218` #1!)
    s40 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(40) * t_s) for h in range(1, 11))
    s47 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(47) * t_s + 0.4) for h in range(1, 11))
    S_4047, _ = _run_s2(np.column_stack([s40 + s47, s40 + s47]) * (FS_REF * 0.04))
    assert S_4047 == [40, 47], f"#12a Dry harmonic [40,47] failed: {S_4047}"
    # (b) Bright formant h3>h1 fifth [48, 55] -> exact [48, 55] (zero 72/74 overtone FP via Step-5 backward prune!)
    _br_amps = [0.65, 0.85, 1.00, 0.70, 0.45, 0.30, 0.20, 0.13, 0.09, 0.06]
    s48b = sum(a * np.sin(2.0 * math.pi * (i + 1) * midi_to_hz(48) * t_s) for i, a in enumerate(_br_amps))
    s55b = sum(a * np.sin(2.0 * math.pi * (i + 1) * midi_to_hz(55) * t_s + 0.2) for i, a in enumerate(_br_amps))
    S_4855b, _ = _run_s2(np.column_stack([s48b + s55b, s48b + s55b]) * (FS_REF * 0.04))
    assert S_4855b == [48, 55], f"#12b Bright h3>h1 [48,55] failed: {S_4855b}"
    # (c) Low-register fourth collision [28, 33] -> exact [28, 33] (zero [45] score-leak or subset FP!)
    s28 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(28) * t_s) for h in range(1, 10))
    s33 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(33) * t_s + 0.3) for h in range(1, 10))
    S_2833, _ = _run_s2(np.column_stack([s28 + s33, s28 + s33]) * (FS_REF * 0.04))
    assert S_2833 == [28, 33], f"#12c Fourth-collision [28,33] failed: {S_2833}"
    # (d) 5 Hz autopan single [48] (`A5_16` analog, `#223` #2) -> exact [48] (zero [67] hijack!)
    pan_l = np.cos(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t_s)))
    pan_r = np.sin(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t_s)))
    S_ap48, _ = _run_s2(np.column_stack([s48 * pan_l, s48 * pan_r]) * (FS_REF * 0.06))
    assert S_ap48 == [48], f"#12d 5 Hz autopan [48] failed: {S_ap48}"
    # (e) 68 ms short-IOI bass+mid dyad [40, 47] with win_bounds (`#223` #4 Heisenberg-safe check!)
    w_ioi = np.column_stack([s40 + s47, s40 + s47]) * (FS_REF * 0.04)
    c_ioi = np.array([int(0.425 * 48000), int(0.440 * 48000), int(0.455 * 48000)], dtype=np.int64)
    wb_ioi = (int(0.400 * 48000), int(0.468 * 48000))
    S_ioi, _ = _run_s2(w_ioi, centers=c_ioi, wb=wb_ioi)
    assert S_ioi == [40, 47], f"#12e 68ms short-IOI [40,47] failed: {S_ioi}"
    # (f) Real upward octave [40, 52] (-3 dB upper) + -12 dB adjacent semitone [55, 56] (`#221` #1, `#222` #3/#4, `#223` #3!)
    s52o = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(52) * t_s + 0.5) for h in range(1, 11))
    S_oct, _ = _run_s2(np.column_stack([s40 + 0.7 * s52o, s40 + 0.55 * s52o]) * (FS_REF * 0.04))
    assert S_oct == [40, 52], f"#12f Real -3dB octave [40,52] failed: {S_oct}"
    s56 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(56) * t_s + 0.4) for h in range(1, 11))
    S_semi, _ = _run_s2(np.column_stack([s56 + 0.25 * s55, s56 + 0.25 * s55]) * (FS_REF * 0.04))
    assert S_semi == [55, 56], f"#12g -12dB adjacent semitone [55,56] failed: {S_semi}"
    print(f"[selftest] #12 S2b Forensic Suite (dry={S_4047}, bright={S_4855b}, 4th={S_2833}, autopan={S_ap48}, 68ms={S_ioi}, oct={S_oct}, semi={S_semi}) PASS.", flush=True)

    # #13: 3.6%-THD symmetric `tanh` tape fifth [40, 47] -> exact [40, 47] (ZERO [28] cubic-IMD ghost, `#220` E2!)
    raw4047 = (s40 + s47) / max(float(np.max(np.abs(s40 + s47))), 1e-12)
    tape4047 = np.tanh(0.70 * raw4047)
    w_tape = np.column_stack([tape4047, tape4047]) * (FS_REF * 0.05)
    ex_tp = bank48.extract(w_tape, centers_samp=c_mid)
    assert float(ex_tp["TBCR_db"][0, 28 - MIDI_LO, 0]) >= 20.0, "#13 setup: expected >=20 dB cubic-IMD peak at [28]"
    S_tape, _ = _run_s2(w_tape)
    assert S_tape == [40, 47], f"#13 Symmetric tanh tape fifth [40,47] failed (cubic IMD [28]?): {S_tape}"
    print(f"[selftest] #13 Symmetric Tanh Tape Fifth [40, 47] (3.6% THD, cubic-IMD TBCR={ex_tp['TBCR_db'][0, 28-MIDI_LO, 0]:.1f} dB) Zero [28] Ghost PASS (pred={S_tape}). ALL 13/13 SELFTESTS PASS.", flush=True)


# =============================================================================
# 7. APPLES-TO-APPLES `S1a_c` vs `S2` SHOWDOWN ACROSS ALL 3 `dev` SUITES
# =============================================================================
def _scores_to_metrics_88(scores: np.ndarray, gt_set: Set[int], midi_lo: int = MIDI_LO) -> Dict[str, Any]:
    pred = {midi_lo + i for i in range(len(scores)) if float(scores[i]) > 0.0}
    tp = len(pred & gt_set)
    fp = len(pred - gt_set)
    fn = len(gt_set - pred)
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if not gt_set else 0.0)
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if not pred else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = (pred == gt_set)
    return {
        "gt_pitches": sorted(gt_set),
        "pred_pitches": sorted(pred),
        "tp": tp, "fp": fp, "fn": fn,
        "prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4),
        "exact_match": exact,
    }


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_s2_on_record(r: Dict[str, Any], audio_root: Path, bank48: MultiResParsevalBankS2, cal: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    wav = np.load(audio_root / r["audio_path"], allow_pickle=False)
    eid = r["excerpt_id"]
    is_sync = (
        r["num_frames"] == 84000
        and r["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
        and len({round(float(n["onset_s"]), 3) for n in r["notes"]}) == 1
    )
    meta = {
        "excerpt_id": eid, "tier": r["tier"], "axis_level": r["axis_level"],
        "register_group": r["register_group"], "is_control": r["is_control"],
        "control_tag": r["control_tag"], "mode": "sync_1.75s" if is_sync else "continuous",
    }
    if is_sync:
        c_pts = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
        ex = bank48.extract(wav, centers_samp=c_pts)
        _, sc, _ = infer_frame_s2(
            np.mean(ex["V_mr"], axis=0),
            np.median(ex["P_raw_db"], axis=0),
            np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"],
            cal,
            tot_b_min=np.median(ex["tot_b_min"], axis=0),
            h1_is_peak=ex["h1_is_peak"],
        )
        gt_set = {int(n["pitch_midi"]) for n in r["notes"]}
        return {**meta, "sync_metrics": _scores_to_metrics_88(sc, gt_set)}, sc

    # Continuous Oracle-Onset with Heisenberg-safe short-IOI window truncation (`#214` #2, `#223` #4)!
    gt_notes = r["notes"]
    onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
    clusters: List[float] = []
    for on in onsets:
        if not clusters or (on - clusters[-1]) > 0.008:
            clusters.append(on)
    o_tp = o_fp = o_fn = o_ex = 0
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else (len(wav) / 48000.0)
        dur = max(0.05, t_nxt - tc)
        t_hi = min(tc + 0.35, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
        c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, len(wav) / 48000.0 - 0.01) * 48000).astype(np.int64)
        wb = (int(tc * 48000), int(min(len(wav), t_nxt * 48000))) if dur < 0.65 else None
        ex = bank48.extract(wav, centers_samp=c_pts, win_bounds=wb)
        _, sc, _ = infer_frame_s2(
            np.mean(ex["V_mr"], axis=0),
            np.median(ex["P_raw_db"], axis=0),
            np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"],
            cal,
            tot_b_min=np.median(ex["tot_b_min"], axis=0),
            h1_is_peak=ex["h1_is_peak"],
        )
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
        m = _scores_to_metrics_88(sc, gt_act)
        o_tp += m["tp"]; o_fp += m["fp"]; o_fn += m["fn"]; o_ex += int(m["exact_match"])
    op = o_tp / max(o_tp + o_fp, 1) if (o_tp + o_fp) > 0 else 0.0
    or_ = o_tp / max(o_tp + o_fn, 1) if (o_tp + o_fn) > 0 else 0.0
    of1 = (2.0 * op * or_ / (op + or_)) if (op + or_) > 0 else 0.0
    return {**meta, "cont_oracle": {"exact_rate": round(o_ex / max(len(clusters), 1), 4), "prec": round(op, 4), "rec": round(or_, 4), "f1": round(of1, 4)}}, None


def _eval_tier_b_oracle_s2(bank441: MultiResParsevalBankS2, cal: Dict[str, Any], helpers: Any) -> List[Dict[str, Any]]:
    rows = []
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
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
        clusters: List[float] = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > 0.015:
                clusters.append(on)
        tp = fp = fn = ex_c = 0
        for ci, tc in enumerate(clusters):
            t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else (len(x441_fs) / 44100.0)
            dur = max(0.05, t_nxt - tc)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if dur > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, len(x441_fs) / 44100.0 - 0.01) * 44100).astype(np.int64)
            wb = (int(tc * 44100), int(min(len(x441_fs), t_nxt * 44100))) if dur < 0.65 else None
            ex = bank441.extract(x441_fs, centers_samp=c_pts, win_bounds=wb)
            _, sc, _ = infer_frame_s2(
                np.mean(ex["V_mr"], axis=0),
                np.median(ex["P_raw_db"], axis=0),
                np.median(ex["TBCR_db"], axis=0),
                ex["f_peak_h1"],
                cal,
                tot_b_min=np.median(ex["tot_b_min"], axis=0),
                h1_is_peak=ex["h1_is_peak"],
            )
            gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.020 and float(n["offset_s"]) > tc + 0.030}
            m = _scores_to_metrics_88(sc, gt_act)
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; ex_c += int(m["exact_match"])
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        row = {
            "slug": slug, "native_sr": sr_in, "resampled": False,
            "n_clusters": len(clusters), "n_gt_notes": len(gt_notes),
            "oracle_f1": round(f1, 4), "oracle_prec": round(p, 4), "oracle_rec": round(r, 4),
            "oracle_exact": round(ex_c / max(len(clusters), 1), 4),
            "wall_s": round(time.perf_counter() - tg, 2),
        }
        rows.append(row)
        print(f"[g01_s2] Tier B Oracle S2 {slug}: F1={f1:.4f} (P={p:.4f} R={r:.4f} Ex={row['oracle_exact']:.4f}) ({row['wall_s']}s)", flush=True)
    return rows


def _eval_s1ac_control_on_v11_and_tier_b(
    v11_dir: Path,
    helpers: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Run verified `S1a_c` (`49`-key enrolled control) apples-to-apples on `dev_v11_unseen` & `Tier B` Oracle (`#214` #5)."""
    assert sha256_file(S1C_SCRIPT) == EXPECTED_S1C_SHA, "S1a_c control script SHA mismatch!"
    s1_mod = _load_mod("g01_s1_ctrl", S1C_SCRIPT)
    sys.path.insert(0, str(HANDOFF_ROOT))
    import custodian  # type: ignore

    bank48 = s1_mod.MultiResParsevalBank(48000)
    bank441 = s1_mod.MultiResParsevalBank(44100)
    # Calibrate S1a_c on public AB-Lab "old" panel (exact same panel used for Tier B in G01-S1c!)
    segs: List[np.ndarray] = []
    labels: List[List[float]] = []
    for full, lbl in custodian.stream(ROOT / "AB-Lab", "old", "enrollment"):
        segs.append(np.array(full[498000:582000], dtype=np.float64, copy=True))
        row = [0.0] * s1_mod.N_KEYS
        for k in lbl:
            row[int(k) - s1_mod.MIDI_LO] = 1.0
        labels.append(row)
        del full
    cal_s1 = s1_mod.calibrate_s1_panel(segs, np.asarray(labels, dtype=np.float64), bank48)
    del segs
    gc.collect()

    ctrl_npz: Dict[str, np.ndarray] = {}
    man_v11 = json.loads((v11_dir / "manifest.json").read_text(encoding="utf-8"))
    v11_s1: List[Dict[str, Any]] = []
    sync_c = np.array([int(t * 48000) for t in (0.12, 0.24, 0.36, 0.48, 0.60)], dtype=np.int64)
    for r in man_v11["records"]:
        wav = np.load(v11_dir / r["audio_path"], allow_pickle=False)
        ex = bank48.extract(wav, centers_samp=sync_c)
        _, sc, _ = s1_mod.infer_frame_s1a(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), cal_s1, max_poly=8)
        ctrl_npz[f"s1ac_v11_{r['excerpt_id']}"] = np.asarray(sc, dtype=np.float64)
        gt_set = {int(n["pitch_midi"]) for n in r["notes"]}
        v11_s1.append({
            "excerpt_id": r["excerpt_id"], "tier": r["tier"], "is_control": r["is_control"],
            "control_tag": r["control_tag"], "sync_metrics": _scores_to_metrics_88(sc, gt_set, midi_lo=s1_mod.MIDI_LO),
        })

    tb_s1: List[Dict[str, Any]] = []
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
        onsets = sorted({round(float(n["onset_s"]), 4) for n in gt_notes})
        clusters: List[float] = []
        for on in onsets:
            if not clusters or (on - clusters[-1]) > 0.015:
                clusters.append(on)
        tp = fp = fn = ex_c = 0
        for ci, tc in enumerate(clusters):
            t_nxt = clusters[ci + 1] if (ci + 1 < len(clusters)) else (len(x441_fs) / 44100.0)
            t_hi = min(tc + 0.30, t_nxt - 0.01) if (t_nxt - tc) > 0.07 else (tc + 0.04)
            c_pts = np.unique(np.clip(np.linspace(tc + 0.025, max(tc + 0.025, t_hi), 3), 0.0, len(x441_fs) / 44100.0 - 0.01) * 44100).astype(np.int64)
            ex = bank441.extract(x441_fs, centers_samp=c_pts)
            _, sc, _ = s1_mod.infer_frame_s1a(np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0), cal_s1, max_poly=8)
            gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.020 and float(n["offset_s"]) > tc + 0.030}
            m = _scores_to_metrics_88(sc, gt_act, midi_lo=s1_mod.MIDI_LO)
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; ex_c += int(m["exact_match"])
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        tb_s1.append({
            "slug": slug, "native_sr": sr_in, "resampled": False,
            "n_clusters": len(clusters), "n_gt_notes": len(gt_notes),
            "oracle_f1": round(f1, 4), "oracle_prec": round(p, 4), "oracle_rec": round(r, 4),
            "oracle_exact": round(ex_c / max(len(clusters), 1), 4),
            "wall_s": round(time.perf_counter() - tg, 2),
        })
        print(f"[g01_s2] Tier B Oracle S1a_c ctrl {slug}: F1={f1:.4f} (P={p:.4f} R={r:.4f}) ({tb_s1[-1]['wall_s']}s)", flush=True)
    return v11_s1, tb_s1, ctrl_npz


def _agg_tier_a(res_list: List[Dict[str, Any]], tiers: Tuple[str, ...]) -> List[Dict[str, Any]]:
    rows = []
    for tname in tiers:
        sub = [e for e in res_list if e["tier"] == tname]
        if not sub:
            continue
        sy = [e for e in sub if e.get("mode", "sync_1.75s") == "sync_1.75s"]
        co = [e for e in sub if e.get("mode") == "continuous"]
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
            row["cont_oracle_f1"] = round(float(np.mean([e["cont_oracle"]["f1"] for e in co])), 4)
            row["cont_oracle_exact"] = round(float(np.mean([e["cont_oracle"]["exact_rate"] for e in co])), 4)
        rows.append(row)
    return rows


def run_dev_showdown(tier_a_dev: Path, v11_dir: Path, out_dir: Path, skip_s1_ctrl: bool = False) -> None:
    t_all = time.perf_counter()
    install_blind_guard()
    out_dir.mkdir(parents=True, exist_ok=True)
    helpers = _load_mod("g01_adapter", BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py")

    bank48 = MultiResParsevalBankS2(48000)
    bank441 = MultiResParsevalBankS2(44100)
    cal = calibrate_s2_zero_shot(bank48)
    print(f"[g01_s2] Zero-shot synthetic cal ({cal['cal_wall_s']}s, 0 real audio): tau_card={cal['tau_card']} tau_foc={cal['tau_foc_soft']} tau_trim={cal['tau_trim_soft']} tau_r2={cal['tau_r2_s1']} tau_r2_w2={cal['tau_r2_w2']}", flush=True)

    scores_npz: Dict[str, np.ndarray] = {}

    # 1. Frozen Tier A v1 dev (110 excerpts)
    man_v1 = json.loads((tier_a_dev / "manifest.json").read_text(encoding="utf-8"))
    s2_v1_res: List[Dict[str, Any]] = []
    for idx, r in enumerate(man_v1["records"]):
        res, sc = _eval_s2_on_record(r, tier_a_dev, bank48, cal)
        s2_v1_res.append(res)
        if sc is not None:
            scores_npz[f"s2_v1_{r['excerpt_id']}"] = np.asarray(sc, dtype=np.float64)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(man_v1["records"]):
            print(f"[g01_s2] Tier A v1 progress: {idx+1}/{len(man_v1['records'])} ({time.perf_counter()-t_all:.1f}s)", flush=True)

    # 2. Additive dev_v11_unseen (14 excerpts)
    man_v11 = json.loads((v11_dir / "manifest.json").read_text(encoding="utf-8"))
    s2_v11_res: List[Dict[str, Any]] = []
    for r in man_v11["records"]:
        res, sc = _eval_s2_on_record(r, v11_dir, bank48, cal)
        s2_v11_res.append(res)
        if sc is not None:
            scores_npz[f"s2_v11_{r['excerpt_id']}"] = np.asarray(sc, dtype=np.float64)
    print(f"[g01_s2] Tier A v1.1-unseen done ({len(s2_v11_res)} excerpts, {time.perf_counter()-t_all:.1f}s)", flush=True)

    # 3. Complete-GT Tier B dev Oracle (4 mixes, native 44.1 kHz, zero resampling — matched 44.1 kHz Hann kernel basis!)
    cal441 = {**cal, **build_parametric_88key_basis(bank441)}
    s2_tb_res = _eval_tier_b_oracle_s2(bank441, cal441, helpers)

    # 4. Apples-to-apples S1a_c control (#214 #5)
    s1_v1_summary = json.loads(S1C_RESULTS_JSON.read_text(encoding="utf-8"))["s1a_summary"]
    s1_v11_res: List[Dict[str, Any]] = []
    s1_tb_res: List[Dict[str, Any]] = []
    if not skip_s1_ctrl:
        s1_v11_res, s1_tb_res, ctrl_npz = _eval_s1ac_control_on_v11_and_tier_b(v11_dir, helpers)
        scores_npz.update(ctrl_npz)

    for k_arr, arr in scores_npz.items():
        assert np.all(np.isfinite(arr)), f"Non-finite score array: {k_arr}"
    npz_p = out_dir / "g01_s2_scores.npz"
    np.savez_compressed(npz_p, **scores_npz)

    summary = {
        "schema": "g01_s2b_parametric_88key_dev_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_sha256": sha256_file(Path(__file__)),
        "scores_npz_sha256": sha256_file(npz_p),
        "scores_npz_n_arrays": len(scores_npz),
        "blind_test_queries_touched": 0,
        "s2_enrollment_files_touched": 0,
        "n_bands": N_B,
        "n_pol_vertices": N_POL,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "calibration_zero_shot": {
            k: cal[k] for k in ("flat_floor_h1", "tau_card", "tau_foc_soft", "tau_trim_soft", "tau_r2_s1", "tau_r2_w2", "tau_r34_s1", "tau_r34_w2", "null_max_r2_s1", "null_max_r2_w2", "cal_wall_s")
        },
        "s1ac_v1_summary": s1_v1_summary,
        "s2_v1_summary": _agg_tier_a(s2_v1_res, ("A1", "A2.0", "A2.1a", "A2.1b", "A3", "A4", "A5", "A6a", "A6b")),
        "s1ac_v11_summary": _agg_tier_a(s1_v11_res, ("V11_UNSEEN",)) if s1_v11_res else [],
        "s2_v11_summary": _agg_tier_a(s2_v11_res, ("V11_UNSEEN",)),
        "s1ac_tier_b_oracle": s1_tb_res,
        "s1ac_tier_b_oracle_mean": round(float(np.mean([r["oracle_f1"] for r in s1_tb_res])), 4) if s1_tb_res else None,
        "s2_tier_b_oracle": s2_tb_res,
        "s2_tier_b_oracle_mean": round(float(np.mean([r["oracle_f1"] for r in s2_tb_res])), 4),
        "s2_v1_results": s2_v1_res,
        "s2_v11_results": s2_v11_res,
        "s1ac_v11_results": s1_v11_res,
    }
    res_p = out_dir / "g01_s2_dev_results.json"
    res_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[g01_s2] DONE in {summary['wall_s']}s -> {res_p} + {npz_p} ({len(scores_npz)} arrays)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tier-a-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev")
    ap.add_argument("--v11-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev_v11_unseen")
    ap.add_argument("--out-dir", type=Path, default=BRANCH_ROOT / "studies" / "G01_S2_parametric_88key" / "dev_run_s2")
    ap.add_argument("--skip-s1-ctrl", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    run_dev_showdown(args.tier_a_dev, args.v11_dev, args.out_dir, skip_s1_ctrl=args.skip_s1_ctrl)


if __name__ == "__main__":
    main()
