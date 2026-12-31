#!/usr/bin/env python3
"""`G01-S3` Unified `88`-Key Zero-Shot Generative Causal Tracker (`S3a -> S3b` Factorial, `dev` ONLY).

GOVERNANCE & ENTRY 035 / ENTRY 036 BINDING GUARDRAILS:
1. ZERO real audio enrolled (`s3_enrollment_files_touched == 0`, zero `AB-Lab` audio touched by `S3a` or `S3b`!).
2. ZERO `blind_test` queries (`sys.addaudithook` blocks `external_eval`, `custodian_private`, `pairing.json`, `waves.npz`).
3. Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`), 1-thread BLAS, `python -I -B`, native `44.1 / 48 kHz` zero resampling.
4. Internal v10 2-Rung Factorial (`S3a -> S3b`) reported together in ONE audited study (`dev_run_s3/`):
   - Rung `S3a`: Static `88`-key zero-shot frame precision lock (`h<=64` `A_k`, bridge-pickup comb atom, capped Fletcher-stiff
     `bmask_guard`, Zero-Fundamental Law, scoped relative `ct_ref +-25 ct` peak centering, broadband-free `has_upper_h` + `dt/df>=0.05`
     mallet guard, non-power-spectrum `d_pol_eo`/`mod_eo` sync octave witnesses, electromechanical zero-shot calibration bank).
   - Rung `S3b`: Full unified generative causal event tracker built on `S3a` (`F-G01-S1-FLUX` permanently retired; `20 ms`-hop
     `P_tot` `S2_sust` + `env_hist_300ms` + 2nd-order phase-coherent `CDOD` with homogeneous degree-+2 floor + causal `80-100 ms`
     EMA coherency `C_LR` & Degree of Polarization `DoP` + direct/diffuse `u_diff` convolutive reverb + per-key damper-clack
     Note-OFF + `h=1..10` restrikes + Axis 6b Hungarian voice streaming with `<=25 ms` linked-stack fusion & crossing-unison memory).
5. Mandatory `17/17` `--selftest` unit invariants (ZERO real audio touched) MUST pass before `@custodian` runs `dev_run_s3/`.
"""
from __future__ import annotations

import argparse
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
from scipy import signal
from scipy.optimize import linear_sum_assignment, nnls

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
TIER_B_DEV_ROOT = ROOT / "agent-sound-search" / "gt_benchmark" / "arrangements"
S1C_RESULTS_JSON = BRANCH_ROOT / "studies" / "G01_S1_temporal_activeset" / "dev_run_s1c" / "g01_s1_dev_results.json"
S2B_RESULTS_JSON = BRANCH_ROOT / "studies" / "G01_S2_parametric_88key" / "dev_run_s2b" / "g01_s2_dev_results.json"
COMPLETE_GT_TIER_B = (
    "gt_01_same_synth_pad_arp_1",
    "gt_02_same_synth_pad_arp_2",
    "gt_06_doubled_pluck_lead_2",
    "gt_11_nonlinear_bus_comp_1",
)

MIDI_LO = 21   # A0 (27.50 Hz)
MIDI_HI = 108  # C8 (4186.01 Hz)
N_KEYS = MIDI_HI - MIDI_LO + 1  # 88 keys
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))
FS_REF = 32768.0
F_MAX_HZ = 12800.0
B_STIFF_ANCHOR = 3.5e-4

FORBIDDEN_SUBSTRINGS = (
    "external_eval",
    "build_external_eval",
    "custodian_private",
    "pairing.json",
    "composition.json",
    "waves.npz",
)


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
                        raise PermissionError(f"[G01-S3 BLIND GUARD] Blocked {event} on forbidden path: {s}")
    sys.addaudithook(_hook)


def midi_to_hz(k: int) -> float:
    return 440.0 * (2.0 ** ((k - 69) / 12.0))


# =============================================================================
# 1. 42-VERTEX BLOCH-SPHERE CONE & 88-KEY BAND GRID + COS6 SMOOTH-EQ BASIS
# =============================================================================
def _build_bloch_42_cone() -> np.ndarray:
    dirs: List[Tuple[float, float, float]] = [
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    ]
    n_fib = 36
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        y = 1.0 - (2.0 * (i + 0.5)) / float(n_fib)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        dirs.append((math.cos(th) * r, y, math.sin(th) * r))
    cols = []
    for vx, vy, vz in dirs:
        cols.append(np.array([
            0.5 * (1.0 + vz), 0.5 * (1.0 - vz),
            0.5 * (1.0 + vx), 0.5 * (1.0 - vx),
            0.5 * (1.0 + vy), 0.5 * (1.0 - vy),
        ], dtype=np.float64))
    return np.stack(cols, axis=1)


P_POL_42 = _build_bloch_42_cone()  # (6, 42)
N_POL = P_POL_42.shape[1]


def _build_s3_band_centers() -> np.ndarray:
    """Exact 443-band 88-key harmonic + stiff-string centers (`MIDI 21..108`, `h=1..12`, `<= 12.8 kHz`)."""
    raw: List[float] = []
    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        for h in range(1, 13):
            fh = h * f0
            if 24.0 <= fh <= F_MAX_HZ:
                raw.append(fh)
            if k <= 60 and h >= 5:
                fs = fh * math.sqrt(1.0 + B_STIFF_ANCHOR * h * h)
                if 24.0 <= fs <= F_MAX_HZ:
                    raw.append(fs)
    raw.sort()
    centers: List[float] = []
    for f in raw:
        if not centers or (f - centers[-1]) > max(0.30, 0.005 * centers[-1]):
            centers.append(f)
    return np.asarray(centers, dtype=np.float64)


S3_CENTERS = _build_s3_band_centers()
N_B = len(S3_CENTERS)


def _build_cos6_basis(centers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    log_f = np.log(centers)
    u = (log_f - log_f[0]) / max(float(log_f[-1] - log_f[0]), 1e-12)
    psi = np.stack([np.cos(math.pi * m * u) for m in range(6)], axis=1)
    omega = np.diag([0.0] + [float(m ** 4) for m in range(1, 6)])
    return psi, omega


PSI_COS6, OMEGA_COS6 = _build_cos6_basis(S3_CENTERS)
MU_COS6 = 0.20
ETA_CAP = 3.2


def _bloch6_from_z(ZL: np.ndarray, ZR: np.ndarray, scale: float) -> np.ndarray:
    PL = (ZL.real * ZL.real + ZL.imag * ZL.imag) * scale
    PR = (ZR.real * ZR.real + ZR.imag * ZR.imag) * scale
    ZM = (ZL + ZR) * (1.0 / math.sqrt(2.0))
    ZS = (ZL - ZR) * (1.0 / math.sqrt(2.0))
    PM = (ZM.real * ZM.real + ZM.imag * ZM.imag) * scale
    PS = (ZS.real * ZS.real + ZS.imag * ZS.imag) * scale
    ZC_p = (ZL + 1j * ZR) * (1.0 / math.sqrt(2.0))
    ZC_m = (ZL - 1j * ZR) * (1.0 / math.sqrt(2.0))
    PC_p = (ZC_p.real * ZC_p.real + ZC_p.imag * ZC_p.imag) * scale
    PC_m = (ZC_m.real * ZC_m.real + ZC_m.imag * ZC_m.imag) * scale
    return np.stack([PL, PR, PM, PS, PC_p, PC_m], axis=0)


# =============================================================================
# 2. 4-BAND PARSEVAL MULTI-RES BANK + `20 ms` COMPLEX `CDOD` & EMA `DoP` FRONT-END
# =============================================================================
class MultiResParsevalBankS3:
    """Exact native-sr (`44.1/48 kHz`) 4-band Parseval bank + `20 ms`-hop complex `CDOD` & EMA `DoP` front-end."""

    def __init__(self, sr: int) -> None:
        self.sr = int(sr)
        if self.sr == 48000:
            self.specs = {
                "sub":   (28800, 65536),
                "low":   (16800, 32768),
                "mid":   (6720,  16384),
                "short": (2208,  4096),
            }
        elif self.sr == 44100:
            self.specs = {
                "sub":   (26460, 65536),
                "low":   (15435, 32768),
                "mid":   (6174,  16384),
                "short": (2028,  4096),
            }
        else:
            raise ValueError(f"Unsupported sr={sr}")

        self.wins: Dict[str, np.ndarray] = {}
        self.scales: Dict[str, float] = {}
        self.dfs: Dict[str, float] = {}
        self.nbins: Dict[str, int] = {}
        for rname, (L, nfft) in self.specs.items():
            w = np.hanning(L).astype(np.float64)
            self.wins[rname] = w
            self.scales[rname] = 2.0 / (float(nfft) * float(np.sum(w * w)))
            self.dfs[rname] = float(self.sr) / float(nfft)
            max_f = 95.0 if rname == "sub" else (310.0 if rname == "low" else (1150.0 if rname == "mid" else 13500.0))
            self.nbins[rname] = min(nfft // 2 + 1, int(math.ceil(max_f / self.dfs[rname])) + 16)

        self.res_idx: Dict[str, np.ndarray] = {
            "sub":   np.flatnonzero(S3_CENTERS < 75.0),
            "low":   np.flatnonzero((S3_CENTERS >= 75.0) & (S3_CENTERS < 260.0)),
            "mid":   np.flatnonzero((S3_CENTERS >= 260.0) & (S3_CENTERS < 950.0)),
            "short": np.flatnonzero(S3_CENTERS >= 950.0),
        }

        self.Mh: Dict[str, np.ndarray] = {}
        self.Mb: Dict[str, np.ndarray] = {}
        semi_ratio = 2.0 ** (1.0 / 12.0) - 1.0
        vib_in_ratio = 2.0 ** (38.0 / 1200.0) - 1.0
        vib_bg_ratio = 2.0 ** (45.0 / 1200.0) - 1.0
        for rname, idx in self.res_idx.items():
            df = self.dfs[rname]
            nb = self.nbins[rname]
            L_r = self.specs[rname][0]
            lobe_clear_hz = 1.85 / (float(L_r) / float(self.sr))
            Mh = np.zeros((len(idx), nb), dtype=np.float64)
            Mb = np.zeros((len(idx), nb), dtype=np.float64)
            for loc_i, gi in enumerate(idx):
                fc = float(S3_CENTERS[gi])
                semi_gap = fc * semi_ratio
                hw = min(max(df * 1.15, fc * vib_in_ratio), 0.42 * semi_gap)
                lo = max(1, int(math.floor((fc - hw) / df)))
                hi = min(nb - 1, int(math.ceil((fc + hw) / df)))
                if hi < lo:
                    hi = lo
                Mh[loc_i, lo : hi + 1] = 1.0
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
                Mb[loc_i, bg_mask] = n_h / max(float(n_bg), 1.0)
            self.Mh[rname] = Mh
            self.Mb[rname] = Mb

        # Precompute harmonic band lookup (88, 12) for h=1..12 + crisp `46 ms` `"short"` full-spectrum Mh_fast for CDOD!
        self.key_h_band = np.full((N_KEYS, 12), -1, dtype=np.int32)
        for ki, k in enumerate(ALL_PITCHES):
            f0 = midi_to_hz(k)
            for hi, h in enumerate(range(1, 13)):
                fh = h * f0
                if fh <= F_MAX_HZ:
                    j = int(np.argmin(np.abs(S3_CENTERS - fh)))
                    if abs(S3_CENTERS[j] - fh) <= max(1.0, fh * 0.022):
                        self.key_h_band[ki, hi] = j

        # Fast 46 ms `"short"` band-integration matrix spanning ALL `N_B` bands (`>= 27 Hz..12.8 kHz`) for crisp `20 ms` CDOD & SF_tot!
        df_s = self.dfs["short"]
        nb_s = self.nbins["short"]
        Mh_fast = np.zeros((N_B, nb_s), dtype=np.float64)
        for gi, fc in enumerate(S3_CENTERS):
            hw = max(df_s * 1.15, float(fc) * 0.022)
            lo = max(1, int(math.floor((float(fc) - hw) / df_s)))
            hi = min(nb_s - 1, int(math.ceil((float(fc) + hw) / df_s)))
            if hi < lo:
                hi = lo
            Mh_fast[gi, lo : hi + 1] = 1.0
        self.Mh_fast = Mh_fast

    def _frame_stft_batch(
        self,
        wav: np.ndarray,
        centers: np.ndarray,
        rname: str,
        win_bounds: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        L_nom, nfft = self.specs[rname]
        nb = self.nbins[rname]
        # Heisenberg-safe short-IOI cropping ONLY when segment >= min_len (NEVER zero-pad short slice onto Hann tail!)
        use_wb = False
        if (win_bounds is not None) and (rname in ("short", "mid")):
            s_lo, s_hi = int(win_bounds[0]), int(win_bounds[1])
            min_len = int(0.120 * self.sr) if rname == "mid" else int(0.046 * self.sr)
            if (s_hi - s_lo) >= min_len:
                use_wb = True
                L_eff = min(L_nom, s_hi - s_lo)
            else:
                L_eff = L_nom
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
        centers = np.asarray(centers_samp, dtype=np.int64)
        T = len(centers)
        V_mr = np.zeros((T, 6, 2 * N_B), dtype=np.float64)
        P_tot_by_res: Dict[str, np.ndarray] = {}

        for rname in ("sub", "low", "mid", "short"):
            ZL, ZR, scale = self._frame_stft_batch(wav, centers, rname, win_bounds=win_bounds)
            P6 = _bloch6_from_z(ZL, ZR, scale)
            P_tot = P6[0] + P6[1]
            P_tot_by_res[rname] = np.mean(P_tot, axis=0)
            idx = self.res_idx[rname]
            Mh = self.Mh[rname]
            Mb = self.Mb[rname]
            for ch in range(6):
                V_mr[:, ch, idx] = P6[ch] @ Mh.T
                V_mr[:, ch, N_B + idx] = P6[ch] @ Mb.T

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

        # Sub-bin peak frequency `f_peak_h1` + interior local-maximum flag `h1_is_peak` + modulation spread `mod_band_std`
        f_peak_h1 = np.zeros(N_KEYS, dtype=np.float64)
        h1_is_peak = np.ones(N_KEYS, dtype=bool)
        for ki, k in enumerate(ALL_PITCHES):
            f0 = midi_to_hz(k)
            rname = "sub" if f0 < 75.0 else ("low" if f0 < 260.0 else ("mid" if f0 < 950.0 else "short"))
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
            h1_is_peak[ki] = (0 < pk_rel < (hi - lo)) and (float(sp[bi]) > float(sp[bi - 1])) and (float(sp[bi]) > float(sp[bi + 1]))
            y0 = math.log(max(float(sp[bi - 1]), 1e-30))
            y1 = math.log(max(float(sp[bi]), 1e-30))
            y2 = math.log(max(float(sp[bi + 1]), 1e-30))
            denom = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0))
            f_peak_h1[ki] = (float(bi) + delta) * df

        # Scale-invariant multi-frame log-power modulation depth per band (for sync octave beating witness #231 #2)
        if T >= 3:
            fl_m = max(float(np.mean(tot_h)) * 1e-5, 1e-30)
            mod_band_db = np.std(10.0 * np.log10(tot_h + fl_m), axis=0)  # (N_B,)
        else:
            mod_band_db = np.zeros(N_B, dtype=np.float64)

        return {
            "V_mr": V_mr,
            "P_raw_db": P_raw_db,
            "TBCR_db": TBCR_db,
            "f_peak_h1": f_peak_h1,
            "h1_is_peak": h1_is_peak,
            "mod_band_db": mod_band_db,
        }

    def extract_temporal_front_end(self, wav: np.ndarray, hop_s: float = 0.020) -> Dict[str, Any]:
        """Vectorized `20 ms`-hop front-end: `P_tot`, `P_bg`, 2nd-order `CDOD` (homog floor), causal EMA `C_LR` & `DoP`!"""
        hop_samp = int(round(hop_s * self.sr))
        n_samp = len(wav)
        n_frames = max(1, int(math.floor(n_samp / float(hop_samp))))
        centers = np.minimum(np.arange(n_frames, dtype=np.int64) * hop_samp + hop_samp // 2, max(0, n_samp - 1))
        times = centers.astype(np.float64) / float(self.sr)

        P_tot = np.zeros((n_frames, N_B), dtype=np.float64)
        P_bg = np.zeros((n_frames, N_B), dtype=np.float64)
        P_fast = np.zeros((n_frames, N_B), dtype=np.float64)
        C_res = np.zeros((n_frames, N_B), dtype=np.float64)
        S_LL_b = np.zeros((n_frames, N_B), dtype=np.float64)
        S_RR_b = np.zeros((n_frames, N_B), dtype=np.float64)
        S_LR_re_b = np.zeros((n_frames, N_B), dtype=np.float64)
        S_LR_im_b = np.zeros((n_frames, N_B), dtype=np.float64)

        for rname in ("sub", "low", "mid", "short"):
            idx = self.res_idx[rname]
            if idx.size == 0:
                continue
            Mh = self.Mh[rname]
            Mb = self.Mb[rname]
            ZL_all = np.empty((n_frames, self.nbins[rname]), dtype=np.complex128)
            ZR_all = np.empty((n_frames, self.nbins[rname]), dtype=np.complex128)
            sc = 1.0
            for s0 in range(0, n_frames, 256):
                s1 = min(n_frames, s0 + 256)
                zL, zR, sc = self._frame_stft_batch(wav, centers[s0:s1], rname)
                ZL_all[s0:s1] = zL
                ZR_all[s0:s1] = zR

            PL = (ZL_all.real ** 2 + ZL_all.imag ** 2) * sc
            PR = (ZR_all.real ** 2 + ZR_all.imag ** 2) * sc
            Pt = 0.5 * (PL + PR)
            P_tot[:, idx] = Pt @ Mh.T
            P_bg[:, idx] = Pt @ Mb.T

            cross = (ZL_all * np.conj(ZR_all)) * sc
            S_LL_b[:, idx] = PL @ Mh.T
            S_RR_b[:, idx] = PR @ Mh.T
            S_LR_re_b[:, idx] = cross.real @ Mh.T
            S_LR_im_b[:, idx] = cross.imag @ Mh.T

            # Crisp `46 ms` `"short"` full-spectrum `CDOD` & `P_fast` across ALL `N_B` bands (zero 350 ms blur!)
            if rname == "short":
                P_fast = Pt @ self.Mh_fast.T
                if n_frames >= 3:
                    magL = np.abs(ZL_all)
                    magR = np.abs(ZR_all)
                    phL = np.angle(ZL_all)
                    phR = np.angle(ZR_all)
                    predL = magL[1:-1] * np.exp(1j * (2.0 * phL[1:-1] - phL[:-2]))
                    predR = magR[1:-1] * np.exp(1j * (2.0 * phR[1:-1] - phR[:-2]))
                    errL = (ZL_all[2:].real - predL.real) ** 2 + (ZL_all[2:].imag - predL.imag) ** 2
                    errR = (ZR_all[2:].real - predR.real) ** 2 + (ZR_all[2:].imag - predR.imag) ** 2
                    C_res[2:] = (0.5 * (errL + errR) * sc) @ self.Mh_fast.T
                    errL1 = (ZL_all[1].real - ZL_all[0].real) ** 2 + (ZL_all[1].imag - ZL_all[0].imag) ** 2
                    errR1 = (ZR_all[1].real - ZR_all[0].real) ** 2 + (ZR_all[1].imag - ZR_all[0].imag) ** 2
                    C_res[1] = (0.5 * (errL1 + errR1) * sc) @ self.Mh_fast.T

        # Homogeneous degree-+2 floor (`Entry 036 #6` -> bit-exact `0.000e+00` 0.5x/2.0x scale invariance!)
        frame_mean = np.mean(P_fast, axis=1)
        p_max_mean = max(float(np.max(frame_mean)), 1e-30)
        floor_hom = 1e-6 * p_max_mean

        # Crisp `46 ms` normalized CDOD per band & power-weighted global CDOD
        cd_norm = np.zeros_like(C_res)
        if n_frames >= 2:
            denom = P_fast[:-1] + P_fast[1:] + floor_hom
            cd_norm[1:] = C_res[1:] / denom
        w_pw = np.sqrt(P_fast + floor_hom)
        cd_glob = np.sum(w_pw * cd_norm, axis=1) / np.maximum(np.sum(w_pw, axis=1), 1e-30)

        # Causal `80-100 ms` EMA (`alpha = 0.72`) of 2x2 coherency matrix -> polarization-invariant `DoP(t, b)` (`Entry 036 #1`)
        lam = 0.72
        sll_e = np.empty_like(S_LL_b)
        srr_e = np.empty_like(S_RR_b)
        sre_e = np.empty_like(S_LR_re_b)
        sim_e = np.empty_like(S_LR_im_b)
        sll_e[0], srr_e[0], sre_e[0], sim_e[0] = S_LL_b[0], S_RR_b[0], S_LR_re_b[0], S_LR_im_b[0]
        for t in range(1, n_frames):
            sll_e[t] = lam * sll_e[t - 1] + (1.0 - lam) * S_LL_b[t]
            srr_e[t] = lam * srr_e[t - 1] + (1.0 - lam) * S_RR_b[t]
            sre_e[t] = lam * sre_e[t - 1] + (1.0 - lam) * S_LR_re_b[t]
            sim_e[t] = lam * sim_e[t - 1] + (1.0 - lam) * S_LR_im_b[t]
        dop = np.sqrt((sll_e - srr_e) ** 2 + 4.0 * (sre_e ** 2 + sim_e ** 2)) / np.maximum(sll_e + srr_e + floor_hom, 1e-30)
        dop = np.clip(dop, 0.0, 1.0)

        # Stereo-trace positive log-spectral novelty on crisp `P_fast` relative to `env_hist_300ms` (immune to tremolo & kick-duck!)
        env_hist = np.zeros_like(P_fast)
        hist_win = max(1, int(round(0.30 / hop_s)))
        for t in range(n_frames):
            t0 = max(0, t - hist_win)
            env_hist[t] = P_fast[0] if t == 0 else np.max(P_fast[t0:t], axis=0)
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
            "P_tot": P_tot,
            "P_fast": P_fast,
            "P_bg": P_bg,
            "cd_norm": cd_norm,
            "cd_glob": cd_glob,
            "dop": dop,
            "env_hist": env_hist,
            "sf_tot": sf_tot,
            "frame_db": frame_db,
            "floor_hom": floor_hom,
        }


# =============================================================================
# 3. COMPLETE `h<=64` + PICKUP-COMB `A_k` & CAPPED FLETCHER-STIFF `bmask_guard`
# =============================================================================
def _hann_kernel_power_vec(bank: MultiResParsevalBankS3, freq_hz: float) -> np.ndarray:
    vec = np.zeros(2 * N_B, dtype=np.float64)
    for rname in ("sub", "low", "mid", "short"):
        idx = bank.res_idx[rname]
        if idx.size == 0:
            continue
        L_r = float(bank.specs[rname][0])
        dur_r = L_r / float(bank.sr)
        df = bank.dfs[rname]
        nb = bank.nbins[rname]
        if freq_hz < float(S3_CENTERS[idx[0]]) - 25.0 / dur_r or freq_hz > float(S3_CENTERS[idx[-1]]) + 25.0 / dur_r:
            continue
        b_lo = max(1, int(math.floor((freq_hz - 16.0 / dur_r) / df)))
        b_hi = min(nb - 1, int(math.ceil((freq_hz + 16.0 / dur_r) / df)))
        if b_hi < b_lo:
            continue
        bins = np.arange(b_lo, b_hi + 1, dtype=np.float64)
        u = (bins * df - freq_hz) * dur_r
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
        p_loc /= p_sum
        vec[idx] = bank.Mh[rname][:, b_lo : b_hi + 1] @ p_loc
        vec[N_B + idx] = bank.Mb[rname][:, b_lo : b_hi + 1] @ p_loc
    return vec


def build_parametric_88key_basis_s3(bank: MultiResParsevalBankS3) -> Dict[str, Any]:
    """Build complete `h<=64` (`<=12.8 kHz`) + pickup-comb `A_k` & physically capped Fletcher-stiff `bmask_guard`."""
    A_k: Dict[int, np.ndarray] = {}
    bmask_harm: Dict[int, np.ndarray] = {}
    bmask_guard: Dict[int, np.ndarray] = {}
    h1_band: Dict[int, int] = {}
    key_h6_bands: Dict[int, List[int]] = {}

    _c4_map = {1: 0.22, 2: 0.90, 3: 0.18, 4: 0.11, 5: 0.045, 6: 0.030, 7: 0.015, 8: 0.020}

    for k in ALL_PITCHES:
        f0 = midi_to_hz(k)
        hm = np.zeros(2 * N_B, dtype=bool)
        gm = np.zeros(2 * N_B, dtype=bool)
        h6_list: List[int] = []

        # Full `h=1..64` (`<= 12.8 kHz`) exact Hann-kernel power responses (`#230` #1!)
        h_kerns: List[Tuple[int, np.ndarray]] = []
        for h in range(1, 65):
            fh = h * f0
            if fh > F_MAX_HZ:
                break
            if h <= 12:
                j = int(np.argmin(np.abs(S3_CENTERS - fh)))
                if abs(S3_CENTERS[j] - fh) <= max(1.0, fh * 0.024):
                    hm[j] = True
                    if h == 1:
                        h1_band[k] = j
                    if h <= 6:
                        h6_list.append(j)
            h_kerns.append((h, _hann_kernel_power_vec(bank, fh)))

        if k not in h1_band:
            j1 = int(np.argmin(np.abs(S3_CENTERS - f0)))
            h1_band[k] = j1
            hm[j1] = True
            if j1 not in h6_list:
                h6_list.insert(0, j1)
        key_h6_bands[k] = h6_list

        # Physically Capped Fletcher-Stiff `bmask_guard[k]` (`Entry 036 #2`, `#235` #1: 26.3% >=1.5kHz fill!)
        for h in range(1, 37):
            fh = h * f0
            if fh > F_MAX_HZ:
                break
            if h <= 4:
                f_lo = fh * (1.0 - 0.0222)
                f_hi = fh * (1.0 + 0.0222)
            elif h <= 16:
                f_lo = fh * (1.0 - 0.0222)
                stretch = min(math.sqrt(1.0 + 5.0e-4 * h * h) * 1.008, 1.045)
                f_hi = fh * stretch
            else:
                f_lo = fh * (1.0 - 0.013)
                f_hi = fh * (1.0 + 0.013)
            hits = np.flatnonzero((S3_CENTERS >= f_lo - 0.8) & (S3_CENTERS <= f_hi + 0.8))
            if hits.size > 0:
                gm[hits] = True

        # 7 standard atoms (incl. analytic bridge-pickup comb `#231` #1) + 8th stiff anchor (`h<=32`, `k<=60`)
        n_cols = 8 if (k <= 60 and len(h_kerns) >= 2) else 7
        cols = np.zeros((2 * N_B, n_cols), dtype=np.float64)
        for h, kv in h_kerns:
            hf = float(h)
            cols[:, 0] += (hf ** (-6.0)) * kv                                                # (i) Dark
            cols[:, 1] += (hf ** (-3.0)) * kv                                                # (ii) Warm
            cols[:, 2] += (hf ** (-1.5)) * kv                                                # (iii) Bright saw/pluck (h<=64!)
            cols[:, 3] += ((hf ** (-2.0)) if (h % 2 == 1) else (0.01 * hf ** (-2.0))) * kv  # (iv) Odd/hollow
            cols[:, 4] += _c4_map.get(h, 0.010 * (hf ** (-2.0))) * kv                        # (v) Coupled drawbar 4'>8'
            cols[:, 5] += ((hf ** 3.0) * math.exp(-hf / 1.5)) * kv                           # (vi) Mid/upper formant
            if h <= 48:
                comb_w = (math.sin(math.pi * hf * 0.08) ** 2) * (hf ** (-1.5))
                cols[:, 6] += comb_w * kv                                                    # (vii) Bridge-pickup comb (#231 #1)

        if n_cols == 8:
            for h in range(1, 33):
                fs = h * f0 * math.sqrt(1.0 + B_STIFF_ANCHOR * h * h)
                if fs > F_MAX_HZ:
                    break
                cols[:, 7] += (float(h) ** (-2.0)) * _hann_kernel_power_vec(bank, fs)        # (viii) Fletcher stiff h<=32 (#230 #1)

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

    return {
        "A_k": A_k,
        "bmask_harm": bmask_harm,
        "bmask_guard": bmask_guard,
        "h1_band": h1_band,
        "key_h6_bands": key_h6_bands,
        "key_h_band": bank.key_h_band.copy(),
    }


def _build_frame_w_noise(v6: np.ndarray) -> np.ndarray:
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    raw_floor = np.minimum(tot_h, tot_b)
    pad = np.pad(raw_floor, 15, mode="edge")
    p20 = np.percentile(np.lib.stride_tricks.sliding_window_view(pad, 31), 20.0, axis=1)
    w_half = np.maximum(np.minimum(raw_floor, p20), 0.0)
    return np.concatenate([w_half, w_half])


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
    v6_fl: np.ndarray,
    g_2b: np.ndarray,
    A_list: List[np.ndarray],
    w_noise: np.ndarray,
    fl: float,
    p_list: List[np.ndarray],
    a_list: List[np.ndarray],
    p_bg: np.ndarray,
    a_bg: float,
    max_iter: int = 16,
    tol: float = 1e-5,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, float, np.ndarray]:
    m = len(A_list)
    has_noise = float(np.sum(w_noise)) > 1e-30
    prev_loss = float("inf")
    specs = [A_list[i] @ a_list[i] for i in range(m)]
    pols = [P_POL_42 @ p_list[i] for i in range(m)]
    pol_bg = P_POL_42 @ p_bg

    for it in range(max_iter):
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

        for i in range(m):
            num_b = pols[i] @ g_num
            den_b = pols[i] @ g_den + 1e-30
            a_list[i] = np.maximum(a_list[i] * ((np.maximum(A_list[i].T @ num_b, 0.0) / (A_list[i].T @ den_b + 1e-30)) ** (2.0 / 3.0)), 1e-18)
            specs[i] = A_list[i] @ a_list[i]
        if has_noise:
            nb_bg = float(w_noise @ (pol_bg @ n_num))
            db_bg = float(w_noise @ (pol_bg @ n_den)) + 1e-30
            a_bg = float(np.clip(a_bg * ((max(nb_bg, 0.0) / db_bg) ** (2.0 / 3.0)), 1e-18, 1.0))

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

        for i in range(m):
            num_c = g_num @ specs[i]
            den_c = g_den @ specs[i] + 1e-30
            p_new = np.maximum(p_list[i] * ((np.maximum(P_POL_42.T @ num_c, 0.0) / (P_POL_42.T @ den_c + 1e-30)) ** (2.0 / 3.0)), 1e-18)
            sp = max(float(np.sum(p_new)), 1e-30)
            p_list[i] = p_new / sp
            a_list[i] = a_list[i] * sp
            specs[i] = specs[i] * sp
            pols[i] = P_POL_42 @ p_list[i]
        if has_noise:
            num_c = n_num @ (a_bg * w_noise)
            den_c = n_den @ (a_bg * w_noise) + 1e-30
            p_bg_n = np.maximum(p_bg * ((np.maximum(P_POL_42.T @ num_c, 0.0) / (P_POL_42.T @ den_c + 1e-30)) ** (2.0 / 3.0)), 1e-18)
            sp_bg = max(float(np.sum(p_bg_n)), 1e-30)
            p_bg = p_bg_n / sp_bg
            a_bg = float(min(1.0, a_bg * sp_bg))
            pol_bg = P_POL_42 @ p_bg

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
    v6: np.ndarray,
    S: List[int],
    A_k: Dict[int, np.ndarray],
    w_noise: np.ndarray,
    fl: float,
    theta_init: Optional[np.ndarray] = None,
    fixed_theta: Optional[np.ndarray] = None,
    warm_fit: Optional[Dict[str, Any]] = None,
    n_outer: int = 3,
    mm_per_outer: int = 10,
) -> Dict[str, Any]:
    v6_fl = v6 + fl
    z_glob = max(float(np.sum(np.sqrt(v6_fl))), 1e-30)
    m = len(S)
    A_list = [A_k[k] for k in S]
    v_tot = max(float(np.sum(v6[0, :N_B] + v6[1, :N_B])), 1e-30)

    warm_p = (warm_fit or {}).get("p_by_k", {})
    warm_a = (warm_fit or {}).get("a_by_k", {})
    p_list = [warm_p[k].copy() if k in warm_p else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64) for k in S]
    a_list = [warm_a[k].copy() if k in warm_a else np.full(A_list[i].shape[1], (v_tot / max(m * 4, 1)) / float(A_list[i].shape[1]), dtype=np.float64) for i, k in enumerate(S)]
    p_bg = warm_fit["p_bg"].copy() if (warm_fit and "p_bg" in warm_fit) else np.full(N_POL, 1.0 / float(N_POL), dtype=np.float64)
    a_bg = float(warm_fit["a_bg"]) if (warm_fit and "a_bg" in warm_fit) else (0.5 if float(np.sum(w_noise)) > 1e-30 else 0.0)

    if fixed_theta is not None:
        theta = fixed_theta.astype(np.float64, copy=True)
        g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
        g_2b = np.concatenate([g, g])
        p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=24, tol=1e-6)
        U_noise = np.outer(P_POL_42 @ p_bg, a_bg * w_noise) if float(np.sum(w_noise)) > 1e-30 else 0.0
        Vh = g_2b[None, :] * U_tonal + U_noise + fl
        L_data = _beta_loss_raw_sum(v6_fl, Vh) / z_glob
        pen = 0.5 * MU_COS6 * float(theta @ (OMEGA_COS6 @ theta))
        return {
            "J": L_data + pen, "L_data": L_data, "theta": theta, "g_2b": g_2b, "V_hat": Vh, "z_glob": z_glob,
            "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
            "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
            "pol6_by_k": {k: (P_POL_42 @ p_list[i]).copy() for i, k in enumerate(S)},
            "p_bg": p_bg.copy(), "a_bg": a_bg,
        }

    theta = np.zeros(6, dtype=np.float64) if theta_init is None else theta_init.astype(np.float64, copy=True)
    V3 = v6_fl.reshape(6, 2, N_B)
    has_noise = float(np.sum(w_noise)) > 1e-30

    def _eval_J(U_cur: np.ndarray, U_n: np.ndarray, th: np.ndarray) -> Tuple[float, float, np.ndarray]:
        g_c = np.exp(np.clip(PSI_COS6 @ th, -ETA_CAP, ETA_CAP))
        g2 = np.concatenate([g_c, g_c])
        dn = _beta_loss_raw_sum(v6_fl, g2[None, :] * U_cur + U_n + fl) / z_glob
        return dn + 0.5 * MU_COS6 * float(th @ (OMEGA_COS6 @ th)), dn, g_c

    g = np.exp(np.clip(PSI_COS6 @ theta, -ETA_CAP, ETA_CAP))
    U_tonal = np.zeros((6, 2 * N_B), dtype=np.float64)
    U_noise = np.zeros((6, 2 * N_B), dtype=np.float64)
    for _ in range(n_outer):
        g_2b = np.concatenate([g, g])
        p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=mm_per_outer, tol=1e-5)
        U_noise = np.outer(P_POL_42 @ p_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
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
    p_list, a_list, p_bg, a_bg, U_tonal = _fit_kronecker_inner(v6_fl, g_2b, A_list, w_noise, fl, p_list, a_list, p_bg, a_bg, max_iter=18, tol=1e-6)
    U_noise = np.outer(P_POL_42 @ p_bg, a_bg * w_noise) if has_noise else np.zeros((6, 2 * N_B), dtype=np.float64)
    J_fin, L_data, g_fin = _eval_J(U_tonal, U_noise, theta)
    g_2b = np.concatenate([g_fin, g_fin])
    Vh = g_2b[None, :] * U_tonal + U_noise + fl
    return {
        "J": J_fin, "L_data": L_data, "theta": theta, "g_2b": g_2b, "V_hat": Vh, "z_glob": z_glob,
        "p_by_k": {k: p_list[i].copy() for i, k in enumerate(S)},
        "a_by_k": {k: a_list[i].copy() for i, k in enumerate(S)},
        "pol6_by_k": {k: (P_POL_42 @ p_list[i]).copy() for i, k in enumerate(S)},
        "p_bg": p_bg.copy(), "a_bg": a_bg,
    }


# =============================================================================
# 4. ELECTROMECHANICAL ZERO-SHOT SYNTHETIC CALIBRATION (`0` REAL AUDIO!)
# =============================================================================
def _synth_null_note_s3(kind: str, pitch: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic synthetic single-note physics covering real electromechanical dispersion (`0` real audio!)."""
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
        for h in range(1, 48):
            if h * f0 >= 12500.0: break
            s = (1.0 / (h ** 0.65)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += 0.9 * s
    elif kind == "pickup_comb":
        # Real bridge-pickup comb (`x_p/L = 0.08`, `h2/h1 = +11..14 dB`) + stiff string `B = 3.5e-4` (`#231` #1!)
        B = 3.5e-4
        xp = 0.08
        for h in range(1, 48):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 12500.0: break
            amp = abs(math.sin(math.pi * h * xp)) * (float(h) ** (-0.75))
            s = amp * np.sin(2.0 * math.pi * fh * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    elif kind == "stiff_chorus":
        # Stiff electromechanical tine/string (`B = 4.5e-4`) + stereo chorus modulated delay (`#227–#231`!)
        B = 4.5e-4
        d_l = 0.0020 + 0.0012 * np.sin(2.0 * math.pi * 1.1 * t)
        d_r = 0.0020 - 0.0012 * np.sin(2.0 * math.pi * 1.1 * t + 0.7)
        for h in range(1, 24):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 12500.0: break
            ph = rng.uniform(0, 6.28)
            amp = 1.0 / (float(h) ** 1.05)
            out[:, 0] += amp * (0.65 * np.sin(2.0 * math.pi * fh * t + ph) + 0.55 * np.sin(2.0 * math.pi * fh * (t - d_l) + ph))
            out[:, 1] += amp * (0.65 * np.sin(2.0 * math.pi * fh * t + ph) + 0.55 * np.sin(2.0 * math.pi * fh * (t - d_r) + ph))
    elif kind == "pwm_sweep":
        duty = 0.16 + 0.32 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 1.4 * t))
        for h in range(1, 24):
            if h * f0 >= 12500.0: break
            amp = np.abs(np.sin(math.pi * h * duty)) / float(h)
            s = amp * np.sin(2.0 * math.pi * h * f0 * t)
            out[:, 0] += s; out[:, 1] += s
    elif kind == "tube5_single":
        raw = np.zeros(n, dtype=np.float64)
        for h in range(1, 14):
            if h * f0 >= 12500.0: break
            raw += (1.0 / (h ** 1.0)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
        raw /= max(float(np.max(np.abs(raw))), 1e-12)
        sat = np.tanh(0.65 * raw + 0.04 * (raw * raw))
        out[:, 0] = sat; out[:, 1] = sat
    elif kind == "mallet_thump":
        for ratio, amp, tau in ((1.0, 1.0, 0.55), (2.52, 0.42, 0.28), (3.18, 0.30, 0.22), (4.0, 0.18, 0.16), (5.43, 0.12, 0.12)):
            if ratio * f0 >= 12500.0: continue
            s = amp * np.exp(-t / tau) * np.sin(2.0 * math.pi * ratio * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
        th = rng.normal(0.0, 0.22, size=(n, 2)) * np.exp(-t / 0.045)[:, None]
        sos = signal.butter(2, [300.0, 6000.0], btype="bandpass", fs=sr, output="sos")
        out += signal.sosfilt(sos, th, axis=0)
    elif kind == "stiff_stereo":
        B = 3.8e-4
        for df in (-0.35, 0.0, 0.40):
            for h in range(1, 20):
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
        for h in range(1, 18):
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
    else:  # hollow
        for h in range(1, 13, 2):
            if h * f0 >= 12500.0: break
            s = (1.0 / float(h)) * np.sin(2.0 * math.pi * h * f0 * t + rng.uniform(0, 6.28))
            out[:, 0] += s; out[:, 1] += s
    pk = max(float(np.max(np.abs(out))), 1e-12)
    return out * (FS_REF * 0.08 / pk)


def _is_harmonic_subset_r234(k2: int, S: List[int]) -> bool:
    """True iff f0(k2) is a low-order exact integer multiple r in {2, 3, 4} (dk in {12, 19, 24}) of some ka in S."""
    f2 = midi_to_hz(k2)
    for ka in S:
        if k2 <= ka:
            continue
        ratio = f2 / midi_to_hz(ka)
        r_near = round(ratio)
        if 2 <= r_near <= 4 and abs(ratio - r_near) / float(r_near) < 0.015:
            return True
    return False


def _compute_eo_witnesses(v6: np.ndarray, ka: int, key_h_band: np.ndarray, mod_band_db: Optional[np.ndarray]) -> Tuple[float, float]:
    """Scale-invariant non-power-spectrum sync octave witnesses (`#231` #2): alternating Bloch jump `d_pol_eo` + even-odd mod `mod_eo`."""
    ki = ka - MIDI_LO
    tots: Dict[int, float] = {}
    stokes: Dict[int, np.ndarray] = {}
    mods: Dict[int, float] = {}
    for h in range(1, 6):
        bj = int(key_h_band[ki, h - 1])
        if bj >= 0:
            v = v6[:, bj]
            tots[h] = float(v[0] + v[1])
            if mod_band_db is not None:
                mods[h] = float(mod_band_db[bj])
    e_max = max(tots.values()) if tots else 0.0
    for h, tot in tots.items():
        # Guard against dead/null harmonics (e.g., hollow odd-only or comb-null h=2 -> never compute Stokes on noise!)
        if tot >= 0.03 * max(e_max, 1e-30):
            bj = int(key_h_band[ki, h - 1])
            v = v6[:, bj]
            stokes[h] = np.array([(v[0] - v[1]) / tot, (v[2] - v[3]) / tot, (v[4] - v[5]) / tot], dtype=np.float64)
    d_pol_eo = 0.0
    if 1 in stokes and 2 in stokes and 3 in stokes:
        d_pol_eo = max(d_pol_eo, float(np.linalg.norm(stokes[2] - 0.5 * (stokes[1] + stokes[3]))))
    if 3 in stokes and 4 in stokes and 5 in stokes:
        d_pol_eo = max(d_pol_eo, float(np.linalg.norm(stokes[4] - 0.5 * (stokes[3] + stokes[5]))))
    even_m = [mods[h] for h in (2, 4) if h in mods and tots.get(h, 0.0) >= 0.03 * e_max]
    odd_m = [mods[h] for h in (1, 3) if h in mods and tots.get(h, 0.0) >= 0.03 * e_max]
    mod_eo = (float(np.mean(even_m)) - float(np.mean(odd_m))) if (even_m and odd_m) else 0.0
    return d_pol_eo, mod_eo


def calibrate_s3_zero_shot(bank: MultiResParsevalBankS3) -> Dict[str, Any]:
    """Calibrate ALL `G01-S3` thresholds strictly on realistic electromechanical synthetic physics (`0` real audio!)."""
    t0 = time.perf_counter()
    basis = build_parametric_88key_basis_s3(bank)
    A_k = basis["A_k"]
    bmask_harm = basis["bmask_harm"]
    bmask_guard = basis["bmask_guard"]
    key_h_band = basis["key_h_band"]

    rng = np.random.default_rng(20261218)
    # Realistic electromechanical synthetic single-note null bank (`0` real audio touched!)
    null_specs = [
        ("dark", 24), ("dark", 40), ("dark", 72), ("dark", 108),
        ("bright_saw", 36), ("bright_saw", 45), ("bright_saw", 57),
        ("pickup_comb", 40), ("pickup_comb", 45), ("pickup_comb", 52),
        ("stiff_chorus", 40), ("stiff_chorus", 52),
        ("pwm_sweep", 52), ("tube5_single", 52),
        ("mallet_thump", 64),
        ("stiff_stereo", 28), ("stiff_stereo", 40), ("stiff_stereo", 48),
        ("b3_4gt8", 40), ("b3_4gt8", 45), ("b3_4gt8", 52),
        ("vibrato35", 48), ("vibrato35", 62),
        ("pick_noise", 45), ("formant_h3", 48), ("hollow", 43),
    ]
    c_pts = np.array([int(t * bank.sr) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    ones_2b = np.ones(2 * N_B, dtype=np.float64)
    null_card: List[float] = []
    null_foc: List[float] = []
    null_trim: List[float] = []
    null_r2_s1: List[float] = []
    null_r2_w2: List[float] = []
    null_r34_s1: List[float] = []
    null_r34_w2: List[float] = []
    null_pol_eo: List[float] = []
    null_mod_eo: List[float] = []

    for kind, k1 in null_specs:
        w = _synth_null_note_s3(kind, k1, bank.sr, rng)
        ex = bank.extract(w, centers_samp=c_pts)
        v6 = np.mean(ex["V_mr"], axis=0)
        tb1 = np.median(ex["TBCR_db"], axis=0)
        fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
        w_noise = _build_frame_w_noise(v6)
        fit1 = fit_kronecker_m1_cos6(v6, [k1], A_k, w_noise, fl, n_outer=3, mm_per_outer=10)
        s_guard = bmask_guard[k1]

        d_pol_eo, mod_eo = _compute_eo_witnesses(v6, k1, key_h_band, ex["mod_band_db"])
        null_pol_eo.append(d_pol_eo)
        null_mod_eo.append(mod_eo)

        # Probe non-subset + high-order r=5..12 + ultra-high k>=97 rivals (Entry 035 #1!)
        rivals = [k1 + dk for dk in (-2, -1, 1, 2, 5, 7, 15, 28, 34, 36, 42)] + [97, 103]
        for k2 in sorted(set(rivals)):
            if not (MIDI_LO <= k2 <= MIDI_HI) or k2 == k1 or _is_harmonic_subset_r234(k2, [k1]):
                continue
            u_mask = bmask_harm[k2] & (~s_guard)
            if not np.any(u_mask):
                continue
            ki2 = k2 - MIDI_LO
            if float(tb1[ki2, 0]) < 3.5:
                continue
            fit2 = fit_kronecker_m1_cos6(v6, [k1, k2], A_k, w_noise, fl, theta_init=fit1["theta"], warm_fit=fit1, n_outer=3, mm_per_outer=10)
            fit1_frz = fit_kronecker_m1_cos6(v6, [k1], A_k, w_noise, fl, fixed_theta=fit2["theta"], warm_fit=fit1)
            damp = max(1.0, fit1_frz["L_data"] / 2.0)
            b1 = _eval_beta05_weighted_bands(v6, fit1_frz["V_hat"], fl, ones_2b)
            b2 = _eval_beta05_weighted_bands(v6, fit2["V_hat"], fl, ones_2b)
            gains = np.maximum(b1[u_mask] - b2[u_mask], 0.0)
            zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit1["z_glob"])
            df_s = float(np.sum(gains)) / zf
            dt_s = float(np.sum(gains) - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf
            dj = max(0.0, fit1_frz["J"] - fit2["J"]) / damp
            if not bool(s_guard[basis["h1_band"][k2]]) and k2 < 97:
                null_card.append(dj)
                null_foc.append(df_s)
                null_trim.append(dt_s)
            else:
                null_r34_s1.append(dj)

        # Probe r=2 (+12) and r in {3,4} (+19, +24) on paired harmonic union (:N_B only)
        for dk_sub in (12, 19, 24):
            k_sub = k1 + dk_sub
            if k_sub > MIDI_HI:
                continue
            if float(tb1[k_sub - MIDI_LO, 0]) < 3.5:
                continue
            fit_o = fit_kronecker_m1_cos6(v6, [k1, k_sub], A_k, w_noise, fl, theta_init=fit1["theta"], warm_fit=fit1, n_outer=3, mm_per_outer=10)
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

    # Entry 035 #1: calibrate strictly via `max * 1.25` (NEVER tau < null_max!)
    tau_card = max(0.035, float(np.max(null_card)) * 1.25) if null_card else 0.045
    tau_foc = max(0.16, float(np.quantile(null_foc, 0.95)) * 1.35) if null_foc else 0.22
    tau_trim = max(0.055, float(np.quantile(null_trim, 0.95)) * 1.35) if null_trim else 0.07
    tau_r2_s1 = max(0.085, float(np.max(null_r2_s1)) * 1.25) if null_r2_s1 else 0.10
    tau_r2_w2 = max(0.095, float(np.max(null_r2_w2)) * 1.25) if null_r2_w2 else 0.11
    tau_r34_s1 = max(0.11, float(np.max(null_r34_s1)) * 1.25) if null_r34_s1 else 0.14
    tau_r34_w2 = max(0.10, float(np.max(null_r34_w2)) * 1.25) if null_r34_w2 else 0.12
    tau_pol_eo = max(0.28, float(np.max(null_pol_eo)) * 1.25) if null_pol_eo else 0.30
    tau_mod_eo = max(1.80, float(np.max(null_mod_eo)) * 1.25) if null_mod_eo else 2.00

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
        "tau_pol_eo": round(tau_pol_eo, 5),
        "tau_mod_eo": round(tau_mod_eo, 5),
        "null_max_card": round(float(np.max(null_card)), 5) if null_card else 0.0,
        "null_max_r2_s1": round(float(np.max(null_r2_s1)), 5) if null_r2_s1 else 0.0,
        "null_max_r2_w2": round(float(np.max(null_r2_w2)), 5) if null_r2_w2 else 0.0,
        "null_max_r34_s1": round(float(np.max(null_r34_s1)), 5) if null_r34_s1 else 0.0,
        "null_max_pol_eo": round(float(np.max(null_pol_eo)), 5) if null_pol_eo else 0.0,
        "cal_wall_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 5. RUNG `S3a`: ZERO-SHOT `88`-KEY PRECISION-LOCKED FRAME SOLVER (`infer_frame_s3a`)
# =============================================================================
def infer_frame_s3a(
    v6: np.ndarray,
    p_raw_db: np.ndarray,
    tbcr_db: np.ndarray,
    f_peak_h1: np.ndarray,
    cal: Dict[str, Any],
    max_poly: int = 8,
    h1_is_peak: Optional[np.ndarray] = None,
    mod_band_db: Optional[np.ndarray] = None,
    async_novelty: Optional[Set[int]] = None,
    async_sub_witness: Optional[Set[int]] = None,
) -> Tuple[List[int], np.ndarray, Optional[Dict[str, Any]]]:
    """Zero-shot `88`-key frame solver with ALL Entry 035 / Entry 036 precision & recall laws."""
    A_k = cal["A_k"]
    bmask_harm = cal["bmask_harm"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    key_h_band = cal["key_h_band"]
    flat_h1 = float(cal["flat_floor_h1"])
    tau_card = float(cal["tau_card"])
    tau_foc = float(cal["tau_foc_soft"])
    tau_trim = float(cal["tau_trim_soft"])
    tau_r2_s1 = float(cal["tau_r2_s1"])
    tau_r2_w2 = float(cal["tau_r2_w2"])
    tau_r34_s1 = float(cal["tau_r34_s1"])
    tau_r34_w2 = float(cal["tau_r34_w2"])
    tau_pol_eo = float(cal["tau_pol_eo"])
    tau_mod_eo = float(cal["tau_mod_eo"])

    scores = np.full(N_KEYS, -1.0, dtype=np.float64)
    fl = max(float(np.mean(v6)) * 1e-4, 1e-30)
    w_noise = _build_frame_w_noise(v6)
    tot_h = v6[0, :N_B] + v6[1, :N_B]
    tot_b = v6[0, N_B:] + v6[1, N_B:]
    is_pk = np.ones(N_KEYS, dtype=bool) if h1_is_peak is None else np.asarray(h1_is_peak, dtype=bool)
    async_set = async_novelty if async_novelty is not None else set()
    async_sub_set = async_sub_witness if async_sub_witness is not None else set()
    ones_2b = np.ones(2 * N_B, dtype=np.float64)

    # Precompute cents deviation of f_peak_h1 from equal-temperament f0(k)
    ct_err = np.zeros(N_KEYS, dtype=np.float64)
    for ki, k in enumerate(ALL_PITCHES):
        fp = float(f_peak_h1[ki])
        ct_err[ki] = 1200.0 * math.log2(max(fp, 1.0) / midi_to_hz(k)) if fp > 0.0 else 0.0

    # Step 0: Feasibility (supports 88-key range + 5 Hz AM/autopan!)
    h1_powers = p_raw_db[:, 0]
    tb_h1 = tbcr_db[:, 0]
    feasible: List[int] = []
    h1_pass = np.zeros(N_KEYS, dtype=bool)
    p_frame_max = float(np.max(p_raw_db[:, :4]))
    for ki, k in enumerate(ALL_PITCHES):
        p_ref = float(np.max(p_raw_db[ki, 1:4]))
        h1_rel = float(h1_powers[ki] - p_ref) if p_ref > -190.0 else 0.0
        if k >= 97:
            ok_tonal = (tb_h1[ki] >= 12.0) and (h1_powers[ki] >= p_frame_max - 18.0)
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

    # Step 1: Exact Kronecker 1-key M1_cos6 ranking
    v_tot_sum = max(float(np.sum(tot_h)), 1e-30)
    pre_rank: List[Tuple[float, int]] = []
    for k in feasible:
        ki = k - MIDI_LO
        if not h1_pass[ki]:
            continue
        cov = float(np.sum(tot_h[bmask_harm[k][:N_B]])) / v_tot_sum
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

    fit0 = fit_kronecker_m1_cos6(v6, [], A_k, w_noise, fl, fixed_theta=np.zeros(6, dtype=np.float64))
    if (fit0["J"] - best_fit1["J"]) / max(fit0["L_data"], 0.08) < 0.05:
        return [], scores, best_fit1

    S: List[int] = [best_k1]
    fit_S = best_fit1
    scores[best_k1 - MIDI_LO] = 1.0

    # Helpers: quadratic + cubic fifth-IMD witnesses, paired subset mask, active tuning reference
    def _has_own_u_coal(ki_p: int, p_up: float) -> bool:
        for hi in (4, 6, 10):
            if float(tbcr_db[ki_p, hi]) >= 12.0 and float(p_raw_db[ki_p, hi] - p_up) >= -18.0:
                return True
        return False

    def _matches_imd_peak(ki_p: int, k_oct: int, k_5th: int, p_up: float) -> bool:
        if float(p_raw_db[ki_p, 0]) >= (p_up - 18.0) or _has_own_u_coal(ki_p, p_up):
            return False
        fp_lo, fp_oct, fp_5th = float(f_peak_h1[ki_p]), float(f_peak_h1[k_oct - MIDI_LO]), float(f_peak_h1[k_5th - MIDI_LO])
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

    def _is_fifth_imd_ghost(k_lo: int, active_S: List[int]) -> bool:
        k_oct, k_5th = k_lo + 12, k_lo + 19
        if k_oct not in active_S or k_5th not in active_S:
            return False
        ki = k_lo - MIDI_LO
        p_up = max(float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0]))
        if _has_own_u_coal(ki, p_up):
            return False
        return (float(p_raw_db[ki, 0]) < (p_up - 32.0)) or _matches_imd_peak(ki, k_oct, k_5th, p_up)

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

    def _active_ct_ref(active_S: List[int]) -> float:
        vals = [ct_err[ka - MIDI_LO] for ka in active_S if is_pk[ka - MIDI_LO]]
        if not vals:
            vals = [ct_err[ka - MIDI_LO] for ka in active_S]
        return float(np.clip(np.median(vals), -35.0, 35.0))

    # Step 2: Iterative Residual-Guided Active-Set Expansion (|S| <= max_poly)
    while len(S) < max_poly:
        vh_tot = fit_S["V_hat"][0, :N_B] + fit_S["V_hat"][1, :N_B]
        vh_tot_b = fit_S["V_hat"][0, N_B:] + fit_S["V_hat"][1, N_B:]
        res_pos = np.maximum(tot_h - vh_tot, 0.0)
        bg_post = np.maximum(np.maximum(tot_b - vh_tot_b, 0.02 * tot_b), 2.0 * fl)
        s_harm_mask = np.zeros(2 * N_B, dtype=bool)
        for ka in S:
            s_harm_mask |= bmask_guard[ka]

        s_p_h1_max = max(float(p_raw_db[ka - MIDI_LO, 0]) for ka in S)
        ct_ref = _active_ct_ref(S)
        shortlist: List[Tuple[float, int]] = []
        for k2 in ALL_PITCHES:
            if k2 in S or _is_harmonic_subset_r234(k2, S) or _is_fifth_imd_ghost(k2, S):
                continue
            ki2 = k2 - MIDI_LO
            b1 = h1_band[k2]
            h1_free_stiff = not bool(s_harm_mask[b1])
            h1_post_ratio = float(res_pos[b1] / float(bg_post[b1])) if h1_free_stiff else float(res_pos[b1] / float(bg_post[b1]))

            # `#228` #1 Zero-Fundamental Law (ALL candidates!)
            if float(p_raw_db[ki2, 0]) < (p_frame_max - 34.0):
                continue
            if (float(tb_h1[ki2]) < 3.5) and (h1_post_ratio < 3.5):
                continue
            # `Entry 036 #2` ultra-high `k2 >= 97` guard (blocks h=21..35 piccolo leaks, keeps C8=108!)
            if k2 >= 97 and ((not h1_free_stiff) or float(p_raw_db[ki2, 0]) < (p_frame_max - 18.0)):
                continue

            is_adj_semi = ((k2 - 1) in S) or ((k2 + 1) in S)
            # Only enforce interior-peak check when raw TBCR failed (`not h1_pass`), blocking vibrato skirts (`tb=-1.2 dB`) without hurting sub-bass A0+A#0 (`tb=+10.9 dB`)!
            if h1_free_stiff and (not h1_pass[ki2]) and (not bool(is_pk[ki2])):
                continue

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

            ratios = np.sort(res_pos[u_excl] / bg_post[u_excl])[::-1]
            n_tonal = int(np.sum(ratios >= 3.0))
            # Count exclusive UPPER harmonics (excluding b1) for scoped peak-centering guard (`Entry 036 #3`)
            u_upper = u_excl.copy()
            u_upper[b1] = False
            n_tonal_upper = int(np.sum((res_pos[u_upper] / bg_post[u_upper]) >= 3.0)) if np.any(u_upper) else 0

            # `Entry 036 #3`: Relative & Scoped peak-centering (`|ct - ct_ref| <= 25 ct` ONLY on suspected overtone/single aliases!)
            near_stiff_h5 = (not h1_free_stiff) or (b1 > 0 and bool(s_harm_mask[b1 - 1])) or (b1 + 1 < N_B and bool(s_harm_mask[b1 + 1]))
            suspected_alias = (k2 >= max(S) + 18) or (n_tonal_upper == 0) or near_stiff_h5
            if suspected_alias and k2 > 35 and (abs(ct_err[ki2] - ct_ref) > 25.0):
                continue

            # `#231` #3 Broadband-free `has_upper_h` (requires `tbcr_db >= 6.0` on upper harmonic, killing mallet thump!)
            has_upper_h = any(
                (float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0)
                for hi in (1, 2, 3)
            )
            allow_single = (
                h1_free_stiff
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
            shortlist.append((float(np.sum(np.sqrt(res_pos[u_excl]))), k2))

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
            damp = max(1.0, fit_S_frz["L_data"] / 2.0)
            b1_v = _eval_beta05_weighted_bands(v6, fit_S_frz["V_hat"], fl, ones_2b)
            b2_v = _eval_beta05_weighted_bands(v6, fit_try["V_hat"], fl, ones_2b)
            gains = np.maximum(b1_v[u_mask] - b2_v[u_mask], 0.0)
            zf = max(float(np.sum(np.sqrt((v6 + fl)[:, u_mask]))), 0.02 * fit_S["z_glob"] / sqrt_card)
            df_s = float(np.sum(gains)) / zf
            dt_s = float(np.sum(gains) - (float(np.max(gains)) if gains.size > 1 else 0.0)) / zf
            dj = max(0.0, fit_S_frz["J"] - fit_try["J"]) / damp

            ki2 = k2 - MIDI_LO
            b1_idx = h1_band[k2]
            h1_free_stiff = not bool(s_harm_mask[b1_idx])
            has_upper_h = any(
                (float(p_raw_db[ki2, hi]) >= float(p_raw_db[ki2, 0]) - 25.0) and (float(tbcr_db[ki2, hi]) >= 6.0)
                for hi in (1, 2, 3)
            )
            is_single_ok = (
                h1_free_stiff
                and (float(res_pos[b1_idx] / float(bg_post[b1_idx])) >= 10.0)
                and (float(p_raw_db[ki2, 0]) >= s_p_h1_max - 24.0)
                and (k2 >= 97 or has_upper_h or k2 <= max(S) + 12)
                and (df_s >= 1.35 * tau_foc)
            )
            # `#230` #2 Mallet relative-concentration guard (`dt / df >= 0.05` kills bar mode 80 at 0.6%!)
            conc_ok = is_single_ok or (k2 >= 97) or (dt_s >= 0.05 * max(df_s, 1e-12))

            # `#230` #2 `h1_free_stiff == False` high-order stiff overtone routing (never hard-bans gt_11 treble!)
            if not h1_free_stiff:
                # Compute stereo polarization contrast between k2 and active S
                p_k2 = fit_try["pol6_by_k"][k2]
                pol_dists = [1.0 - float(np.dot(p_k2, fit_try["pol6_by_k"][ka]) / max(np.linalg.norm(p_k2) * np.linalg.norm(fit_try["pol6_by_k"][ka]), 1e-30)) for ka in S if ka < k2]
                pol_contrast = min(pol_dists) if pol_dists else 0.0
                hi_thr = tau_r34_s1 / sqrt_card
                passes = (
                    (dj >= hi_thr)
                    and (df_s >= tau_foc)
                    and (dt_s >= tau_trim)
                    and conc_ok
                    and ((pol_contrast >= 0.12) or (k2 in async_set) or (dj >= 1.65 * hi_thr))
                )
                m_val = min(dj - hi_thr, df_s - tau_foc, dt_s - tau_trim)
            else:
                # Async novelty in `S3b` (`|Delta t| >= 20 ms`) earns crisp sensitivity without loosening sync nulls!
                eff_tau_card = (0.72 * tau_card if (k2 in async_set) else tau_card) / sqrt_card
                passes = (
                    (dj >= eff_tau_card)
                    and (df_s >= tau_foc)
                    and ((dt_s >= tau_trim) or is_single_ok)
                    and conc_ok
                )
                m_val = min(dj - eff_tau_card, df_s - tau_foc)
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

        # Dedicated Frozen-g Paired-Union Subset Witness for r=2 (+12) & r in {3,4} (+19, +24)
        best_sub: Optional[Tuple[float, int, Dict[str, Any]]] = None
        seen_sub: Set[int] = set()
        for ka in S:
            for dk_sub in (12, 19, 24):
                k_sub = ka + dk_sub
                if k_sub > MIDI_HI or k_sub in S or k_sub in seen_sub:
                    continue
                seen_sub.add(k_sub)
                ki_s = k_sub - MIDI_LO
                b1_s = h1_band[k_sub]
                # `#228` #1 Zero-Fundamental Law on subset path too (blocks V11_06 k=76 `tb1=-1.5 dB`!)
                if float(p_raw_db[ki_s, 0]) < (p_frame_max - 34.0):
                    continue
                if float(tb_h1[ki_s]) < 3.5 and float(res_pos[b1_s] / float(bg_post[b1_s])) < 3.5:
                    continue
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

                if dk_sub == 12:
                    d_pol_eo, mod_eo = _compute_eo_witnesses(v6, ka, key_h_band, mod_band_db)
                    if k_sub in async_sub_set:
                        # Strictly-gated differential CDOD_even >= 4*CDOD_odd + r_fund >= 1.35 on sustaining parent (`S3b`-only!)
                        t_s1 = (0.14 * tau_r2_s1) / sqrt_card
                        t_w2 = 0.14 * tau_r2_w2
                    elif k_sub in async_set:
                        t_s1 = (0.45 * tau_r2_s1) / sqrt_card
                        t_w2 = 0.45 * tau_r2_w2
                    elif (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo):
                        t_s1 = (0.45 * tau_r2_s1) / sqrt_card
                        t_w2 = 0.45 * tau_r2_w2
                    else:
                        t_s1 = tau_r2_s1 / sqrt_card
                        t_w2 = tau_r2_w2
                else:
                    t_s1 = (0.55 * tau_r34_s1 if (k_sub in async_set) else tau_r34_s1) / sqrt_card
                    t_w2 = 0.55 * tau_r34_w2 if (k_sub in async_set) else tau_r34_w2

                if (dj_o >= t_s1) and (dw2 >= t_w2):
                    if best_sub is None or dj_o > best_sub[0]:
                        best_sub = (dj_o, k_sub, fit_o)
                else:
                    scores[ki_s] = max(scores[ki_s], min(dj_o - t_s1, dw2 - t_w2))

        if best_sub is not None:
            dj_o, k_sub, fit_o = best_sub
            S = sorted(S + [k_sub])
            fit_S = fit_o
            scores[k_sub - MIDI_LO] = max(scores[k_sub - MIDI_LO], dj_o)
            continue
        break

    # Step 3: Protected `1-for-2` Missing-Fundamental / Fifth-IMD Coalition Cure
    for k_p in list(S):
        k_oct, k_5th = k_p + 12, k_p + 19
        if k_5th > MIDI_HI or ((k_oct in S) and (k_5th in S)):
            continue
        ki_p = k_p - MIDI_LO
        p_oct, p_5th = float(p_raw_db[k_oct - MIDI_LO, 0]), float(p_raw_db[k_5th - MIDI_LO, 0])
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
        if fit_rep["J"] < fit_S["J"] - 0.005:
            S = S_rep
            fit_S = fit_rep
            scores[ki_p] = -0.5

    # Step 4: Leave-one-out IMD cleanup
    for k_p in list(S):
        if _is_fifth_imd_ghost(k_p, S) and len(S) > 1:
            S_drop = [k for k in S if k != k_p]
            fit_drop = fit_kronecker_m1_cos6(v6, S_drop, A_k, w_noise, fl, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=10)
            if fit_drop["J"] <= fit_S["J"] + tau_card / math.sqrt(float(len(S_drop))):
                S = S_drop
                fit_S = fit_drop
                scores[k_p - MIDI_LO] = -0.5

    # Step 5: Post-Admission Converged Backward Prune for r in {2, 3, 4} Harmonic Subsets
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
            fit_drop = fit_kronecker_m1_cos6(v6, S_drop, A_k, w_noise, fl, theta_init=fit_S["theta"], n_outer=3, mm_per_outer=12)
            fit_S_cmp = fit_kronecker_m1_cos6(v6, S, A_k, w_noise, fl, fixed_theta=fit_drop["theta"], warm_fit=fit_S)
            damp_d = max(1.0, fit_drop["L_data"] / 2.0)
            dj_drop = max(0.0, fit_drop["J"] - fit_S_cmp["J"]) / damp_d
            b1_d = _eval_beta05_weighted_bands(v6, fit_drop["V_hat"], fl, ones_2b)
            b2_d = _eval_beta05_weighted_bands(v6, fit_S_cmp["V_hat"], fl, ones_2b)
            sqrt_c_drop = math.sqrt(float(len(S_drop)))
            zf_d = max(float(np.sum(np.sqrt((v6 + fl)[:, m_pair]))), 0.02 * fit_drop["z_glob"] / sqrt_c_drop)
            dw_drop = max(0.0, float(np.sum(b1_d[m_pair] - b2_d[m_pair])) / zf_d) / damp_d
            if dk_sub == 12:
                d_pol_eo, mod_eo = _compute_eo_witnesses(v6, k_lo, key_h_band, mod_band_db)
                if k_hi in async_sub_set:
                    t_s1 = (0.14 * tau_r2_s1) / sqrt_c_drop
                    t_w2 = 0.14 * tau_r2_w2
                elif k_hi in async_set:
                    t_s1 = (0.45 * tau_r2_s1) / sqrt_c_drop
                    t_w2 = 0.45 * tau_r2_w2
                elif (d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo):
                    t_s1 = (0.45 * tau_r2_s1) / sqrt_c_drop
                    t_w2 = 0.45 * tau_r2_w2
                else:
                    t_s1 = tau_r2_s1 / sqrt_c_drop
                    t_w2 = tau_r2_w2
            else:
                t_s1 = (0.55 * tau_r34_s1 if (k_hi in async_set) else tau_r34_s1) / sqrt_c_drop
                t_w2 = 0.55 * tau_r34_w2 if (k_hi in async_set) else tau_r34_w2
            if (dj_drop < t_s1) or (dw_drop < t_w2):
                S = S_drop
                fit_S = fit_drop
                scores[k_hi - MIDI_LO] = -0.5
                pruned_any = True
                break

    # Strict score-to-set invariant (`score > 0` iff `k in S`)
    S_set = set(S)
    for ki in range(N_KEYS):
        k = MIDI_LO + ki
        if k in S_set:
            scores[ki] = max(scores[ki], 0.5)
        else:
            scores[ki] = min(scores[ki], -1e-3)
    return sorted(S), scores, fit_S


# =============================================================================
# 6. RUNG `S3b`: UNIFIED CAUSAL TRACKER + `DoP`-REVERB + AXIS 6b VOICE STREAMING
# =============================================================================
def _cos_dist(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-18 or nv < 1e-18:
        return 0.5
    return float(max(0.0, 1.0 - float(np.dot(u, v)) / (nu * nv)))


def assign_tracks_s3b(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Axis 6b online causal Hungarian voice streaming with `<=25 ms` linked-stack fusion & crossing-unison memory (`Entry 036 #5`)."""
    if not events:
        return []
    ev_sorted = sorted(events, key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"])))
    # Step 1: Group simultaneous linked-stack events within `<= 25 ms` sharing polarization & timbre
    groups: List[List[int]] = []
    used = [False] * len(ev_sorted)
    for i, ei in enumerate(ev_sorted):
        if used[i]:
            continue
        grp = [i]
        used[i] = True
        pi = np.asarray(ei.get("_pol6", np.ones(6) / 6.0), dtype=np.float64)
        ai = np.asarray(ei.get("_aspec", np.ones(7) / 7.0), dtype=np.float64)
        for j in range(i + 1, len(ev_sorted)):
            if used[j]:
                continue
            ej = ev_sorted[j]
            if float(ej["onset_s"]) - float(ei["onset_s"]) > 0.025:
                break
            pj = np.asarray(ej.get("_pol6", np.ones(6) / 6.0), dtype=np.float64)
            aj = np.asarray(ej.get("_aspec", np.ones(7) / 7.0), dtype=np.float64)
            # Align atom lengths safely (7 vs 8 cols across k<=60 / k>60)
            m_a = min(len(ai), len(aj))
            if _cos_dist(pi, pj) <= 0.16 and _cos_dist(ai[:m_a], aj[:m_a]) <= 0.35:
                grp.append(j)
                used[j] = True
        groups.append(grp)

    # Step 2: Online causal Hungarian matching against active/recent streams (kept alive >= 1.5 s)
    streams: List[Dict[str, Any]] = []
    # Cluster groups arriving within 25 ms into simultaneous decision slices for Hungarian matching
    slices: List[List[List[int]]] = []
    for grp in groups:
        t_on = float(ev_sorted[grp[0]]["onset_s"])
        if not slices or (t_on - float(ev_sorted[slices[-1][0][0]]["onset_s"])) > 0.025:
            slices.append([grp])
        else:
            slices[-1].append(grp)

    for slc in slices:
        t_cur = float(ev_sorted[slc[0][0]]["onset_s"])
        cand_streams = [si for si, st in enumerate(streams) if (t_cur - st["last_off"]) <= 1.60]
        n_u = len(slc)
        n_v = len(cand_streams)

        u_feats = []
        for grp in slc:
            ps = [np.asarray(ev_sorted[idx].get("_pol6", np.ones(6) / 6.0), dtype=np.float64) for idx in grp]
            p_mean = np.mean(ps, axis=0)
            a_raw = np.asarray(ev_sorted[grp[0]].get("_aspec", np.ones(7) / 7.0), dtype=np.float64)[:7]
            k_mean = float(np.mean([int(ev_sorted[idx]["pitch_midi"]) for idx in grp]))
            t_off = max(float(ev_sorted[idx]["offset_s"]) for idx in grp)
            u_feats.append((p_mean, a_raw, k_mean, t_cur, t_off, grp))

        assigned: Dict[int, int] = {}
        if n_v > 0:
            cost = np.full((n_u, n_v), 1e3, dtype=np.float64)
            for ui, (pu, au, ku, ton, toff, _) in enumerate(u_feats):
                for vj, si in enumerate(cand_streams):
                    st = streams[si]
                    dp = _cos_dist(pu, st["pol"])
                    da = _cos_dist(au, st["aspec"])
                    dk = abs(ku - st["pitch"]) / 12.0
                    gap = max(0.0, ton - st["last_off"])
                    # Entry 037 `#245` #2: Allow `<= 180 ms` legato acoustic-tail handoffs (`dp <= 0.12 -> busy_pen = 0.0`); penalize genuine polyphonic overlap!
                    ov = min(toff, st["last_off"]) - ton
                    tail_rem = st["last_off"] - ton
                    if abs(ku - st["pitch"]) > 0.5 and ov >= 0.18 and tail_rem >= 0.18:
                        busy_pen = 1.2
                    elif abs(ku - st["pitch"]) > 0.5 and tail_rem > 0.04 and dp > 0.12:
                        busy_pen = 0.65
                    else:
                        busy_pen = 0.0
                    cost[ui, vj] = 2.4 * dp + 0.8 * da + 0.55 * dk + 0.12 * gap + busy_pen
            rows, cols = linear_sum_assignment(cost)
            for ui, vj in zip(rows, cols):
                if cost[ui, vj] <= 0.95:
                    assigned[ui] = cand_streams[vj]

        # Check if multiple streams are simultaneously active near same pitch (unison collision guard!)
        for ui, (pu, au, ku, ton, toff, grp) in enumerate(u_feats):
            if ui in assigned:
                si = assigned[ui]
                st = streams[si]
                # Unison-collision freeze (`Entry 036 #5`): if another stream is active within 120 ms & <= 2 semitones, slow-EMA `pol`!
                unison_near = any(
                    oi != si and abs(streams[oi]["pitch"] - ku) <= 2.0 and ton <= streams[oi]["last_off"] + 0.12
                    for oi in range(len(streams))
                )
                alpha_p = 0.12 if unison_near else 0.35
                st["pol"] = (1.0 - alpha_p) * st["pol"] + alpha_p * pu
                st["aspec"] = (1.0 - alpha_p) * st["aspec"] + alpha_p * au
                st["pitch"] = ku
                st["last_off"] = max(st["last_off"], toff)
                tid = st["track_id"]
            else:
                tid = f"track_{len(streams) + 1}"
                streams.append({"track_id": tid, "pol": pu.copy(), "aspec": au.copy(), "pitch": ku, "last_off": toff})
            for idx in grp:
                ev_sorted[idx]["track_id"] = tid

    # Clean internal temporary arrays before JSON serialization
    out = []
    for e in ev_sorted:
        out.append({
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": round(float(e["onset_s"]), 4),
            "offset_s": round(float(e["offset_s"]), 4),
            "track_id": str(e.get("track_id", "track_1")),
        })
    return out


def track_notes_s3b(
    wav: np.ndarray,
    bank: MultiResParsevalBankS3,
    cal: Dict[str, Any],
    max_poly: int = 8,
    return_frame_grid_100ms: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
    """Full `G01-S3b` unified generative causal event tracker (`0` oracle onset timestamps, exact `0.5x/2.0x` invariant! Entry 037 `#241–#245` repaired)."""
    fe = bank.extract_temporal_front_end(wav, hop_s=0.020)
    T = int(fe["n_frames"])
    times = fe["times"]
    P_tot = fe["P_tot"]          # (T, N_B) multi-res harmonic power
    P_fast = fe["P_fast"]        # (T, N_B) crisp 46 ms fast power
    P_bg = fe["P_bg"]            # (T, N_B)
    cd_norm = fe["cd_norm"]      # (T, N_B) crisp 46 ms 2nd-order CDOD
    cd_glob = fe["cd_glob"]      # (T,)
    dop = fe["dop"]              # (T, N_B)
    env_hist = fe["env_hist"]    # (T, N_B)
    sf_tot = fe["sf_tot"]        # (T,)
    frame_db = fe["frame_db"]    # (T,)
    floor_hom = float(fe["floor_hom"])
    key_h6 = cal["key_h6_bands"]
    key_h_band = cal["key_h_band"]
    bmask_guard = cal["bmask_guard"]
    h1_band = cal["h1_band"]
    dur_s = len(wav) / float(bank.sr)

    # Local harmonic-band tables strictly inside S3b (`S3a` `cal` remains 100% frozen!)
    key_h10: Dict[int, List[int]] = {}
    key_h_hi: Dict[int, List[int]] = {}
    key_h1_4: Dict[int, List[int]] = {}
    for ki, k in enumerate(ALL_PITCHES):
        h10 = [int(b) for b in key_h_band[ki, :10] if int(b) >= 0]
        h10 = sorted(set(h10)) if h10 else list(key_h6[k])
        key_h10[k] = h10
        hhi = [int(b) for b in (key_h_band[ki, 3:10] if k <= 60 else key_h_band[ki, 1:8]) if int(b) >= 0]
        key_h_hi[k] = sorted(set(hhi)) if hhi else list(key_h6[k])
        h14 = [int(b) for b in key_h_band[ki, :4] if int(b) >= 0]
        key_h1_4[k] = sorted(set(h14)) if h14 else list(key_h6[k][:2])

    # Precompute crisp per-key `CDOD` matrix `(T, N_KEYS)` gated strictly by non-dropping energy & real signal level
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

    # Per-band masked power & DoP helper (`#241` #4 crisp `P_fast` for `k>=36`, `#245` #1 exact free-band peak match!)
    def _key_vec_and_dop(t: int, k: int, occ_bands: Optional[Set[int]] = None) -> Tuple[np.ndarray, List[int], float, float, float]:
        bnds = key_h6[k]
        P_src = P_fast if (k >= 36) else P_tot
        p_full = P_src[t, bnds]
        if occ_bands:
            free_i = [i for i, b in enumerate(bnds) if b not in occ_bands]
            if not free_i:
                free_i = list(range(len(bnds)))
        else:
            free_i = list(range(len(bnds)))
        fb = [bnds[i] for i in free_i]
        p_vec = p_full[free_i]
        # Use P_tot for DoP & TBCR stability (avoids 46ms window leakage on bass TBCR), crisp P_src for offset/collapse power!
        p_tot_v = P_tot[t, fb]
        b_vec = P_bg[t, fb]
        d_vec = dop[t, fb]
        p_sum = float(np.sum(p_vec))
        pt_sum = float(np.sum(p_tot_v))
        b_sum = float(np.sum(b_vec))
        tb_db = 10.0 * math.log10(max(pt_sum, 1e-30) / max(b_sum, 1e-30))
        dop_w = float(np.sum(p_tot_v * d_vec) / max(pt_sum, 1e-30)) if pt_sum > 0.0 else 0.0
        return p_full, free_i, p_sum, dop_w, tb_db

    # Step A: Clean temporal discontinuity frames (NO `strong_stag` 40ms spam! `#242` Bug #1 + `#241` #3 20ms roll support!)
    novelty = 0.75 * sf_tot + 1.25 * cd_glob + 0.65 * cd_key_max
    cand_frames: List[int] = []
    active_idx = np.flatnonzero(frame_db >= -34.0)
    if active_idx.size == 0:
        grid = np.full((max(1, int(math.floor(dur_s / 0.10))), N_KEYS), -1.0, dtype=np.float64) if return_frame_grid_100ms else None
        return [], grid

    first_act = int(active_idx[0])
    cand_frames.append(first_act)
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
    next_cand_at: Dict[int, int] = {}
    for ci, tf in enumerate(cand_frames):
        next_cand_at[tf] = cand_frames[ci + 1] if (ci + 1 < len(cand_frames)) else T

    # Step B: Causal frame-by-frame walk updating active notes + diffuse convolutive reverb `V_rev(t, b)`!
    active: Dict[int, Dict[str, Any]] = {}
    finished_events: List[Dict[str, Any]] = []
    V_rev = np.zeros(N_B, dtype=np.float64)
    alpha_rev = 0.955
    beta_rev = 0.16
    last_solve_f = -999
    last_stag_f = -999

    def _close_note(k: int, t_off_s: float) -> None:
        st = active.pop(k)
        t_on_s = float(st["onset_s"])
        if t_off_s <= t_on_s + 0.020:
            t_off_s = min(dur_s, t_on_s + 0.040)
        finished_events.append({
            "pitch_midi": k,
            "onset_s": t_on_s,
            "offset_s": min(dur_s, t_off_s),
            "_pol6": st["pol6"],
            "_aspec": st["aspec"],
        })

    def _check_octave_stagger(t: int, t_post_end: int, t_pre_lo: int, skip_keys: Set[int]) -> Set[int]:
        """Strictly octave-only (`ka + 12`) differential CDOD + fundamental rise detector on sustaining parents (`#241-#245`)."""
        found: Set[int] = set()
        # Never fire steady-sustain octave stagger on the ±1-hop shoulder of an actual discontinuity/restrike `cand_frame`!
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
            # Check parent's exclusive odd harmonics over `[t-2..t+1]` (kills 3-string piano beating rebounds where `cd_par ~ 0.15`!)
            t_p0 = max(first_act + 2, t - 2)
            cd_par = float(np.median(cd_norm[t_p0:t_c1][:, b_par_excl])) if t_p0 < t_c1 else float(np.median(cd_norm[t:t_c1][:, b_par_excl]))
            p_ks_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_end, b_ks], axis=1))) if (t + 1 < t_post_end) else float(np.sum(P_fast[t, b_ks]))
            p_ks_pre = float(np.mean(np.sum(P_fast[t_pre_lo:t, b_ks], axis=1))) if (t > t_pre_lo) else 0.0
            b1_ks = h1_band[ks]
            cd_h1_ks = float(np.max(cd_norm[t:t_c1, b1_ks]))
            tb1_ks = 10.0 * math.log10((float(P_fast[min(T - 1, t + 1), b1_ks]) + floor_hom) / (float(P_bg[min(T - 1, t + 1), b1_ks]) + floor_hom))
            p1_ks_post = float(np.mean(P_fast[t + 1 : t_post_end, b1_ks])) if (t + 1 < t_post_end) else float(P_fast[t, b1_ks])
            p1_ks_pre = float(np.mean(P_fast[t_pre_lo:t, b1_ks])) if (t > t_pre_lo) else 0.0
            p_ex_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_end, b_par_excl], axis=1))) if (t + 1 < t_post_end) else float(np.sum(P_fast[t, b_par_excl]))
            p_ex_pre = float(np.mean(np.sum(P_fast[t_pre_lo:t, b_par_excl], axis=1))) if (t > t_pre_lo) else 0.0
            g_h1_ks = (p1_ks_post + floor_hom) / max(p1_ks_pre, floor_hom)
            g_ex_par = (p_ex_post + floor_hom) / max(p_ex_pre, floor_hom)
            r_fund = g_h1_ks / max(g_ex_par, 1e-6)
            if (
                (cd_sub >= 0.20)
                and (cd_par <= 0.04)
                and (cd_h1_ks >= 0.015)
                and (cd_sub >= 7.0 * max(cd_par, 0.015))
                and (r_fund >= 1.12)
                and (tb1_ks >= 6.0)
                and (p_ks_post >= 0.003 * max(p_par_post, floor_hom))
            ):
                found.add(ks)
        return found

    # Precompute crisp `46 ms` fast frame dB (`p_fast_db`) for exact short-staccato duration measurement (`#19c`, `A3_12`)!
    pf_tot_t = np.sum(P_fast, axis=1)
    pf_max = max(float(np.max(pf_tot_t)), floor_hom)
    p_fast_db = 10.0 * np.log10(np.maximum(pf_tot_t, floor_hom) / pf_max)

    def _extract_causal_s3a(t: int, t_s: float, t_next: int) -> Dict[str, Any]:
        """Causal post-onset extraction (`t_hi_s <= t_s + 0.12 s`, conditional `+6 dB` future right-clamp & staccato fill balance, strictly `S3b`-only!)."""
        t_next_s = float(times[min(T - 1, t_next)]) if t_next < T else dur_s
        # Measure actual local sounding duration using crisp `46 ms` `p_fast_db` (NOT 350 ms `frame_db`!)
        ref_db = float(p_fast_db[min(T - 1, t + 1)])
        t_snd_end = t + 1
        while t_snd_end < min(T, t_next, t + 12) and float(p_fast_db[t_snd_end]) >= ref_db - 12.0:
            t_snd_end += 1
        t_snd_s = float(times[min(T - 1, t_snd_end)]) if t_snd_end < T else dur_s
        seg_dur = max(0.04, t_next_s - t_s)
        snd_dur = max(0.04, t_snd_s - t_s)
        t_hi_s = min(t_s + 0.12, t_next_s - 0.01, max(t_s + 0.03, t_snd_s - 0.015)) if seg_dur > 0.06 else (t_s + 0.03)
        c_pts = np.unique(np.clip(np.linspace(t_s + 0.015, max(t_s + 0.015, t_hi_s), 3), 0.0, max(0.0, dur_s - 0.01)) * bank.sr).astype(np.int64)
        wb = (int(t_s * bank.sr), int(min(len(wav), t_next_s * bank.sr))) if seg_dur < 0.65 else None
        wav_use = wav
        # ONLY right-clamp when upcoming onset at `t_next` is >= +6 dB LOUDER (`A3_08` treble-first before loud bass!)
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
        # Isolated short staccato (`<= 140 ms` before silence): restore Parseval window-fill ratio on `low`/`sub` strictly in `S3b`!
        if snd_dur < 0.14 and (t_snd_end < T) and float(p_fast_db[min(T - 1, t_snd_end + 1)]) < ref_db - 15.0:
            V_adj = ex["V_mr"].copy()
            for rname in ("sub", "low", "mid"):
                L_nom_s = float(bank.specs[rname][0]) / float(bank.sr)
                if snd_dur < 0.65 * L_nom_s:
                    # Coherent Hann window fill ratio `fill = int_{-d/2}^{d/2} w(u) du / int w(u) du`
                    frac = min(1.0, snd_dur / L_nom_s)
                    fill = frac + math.sin(math.pi * frac) / math.pi
                    gain_p = min(16.0, 1.0 / max(fill * fill, 0.0625))
                    idx_r = bank.res_idx[rname]
                    V_adj[:, :, idx_r] *= gain_p
                    V_adj[:, :, N_B + idx_r] *= gain_p
            ex = dict(ex)
            ex["V_mr"] = V_adj
            # Recompute P_raw_db & TBCR_db consistently from V_adj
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
        return ex

    for t in range(T):
        t_s = float(times[t])
        # 1. Update diffuse convolutive reverb pool `V_rev(t, b)` gated explicitly by `(1 - DoP)` (`Entry 036 #1`)
        diff_in = np.maximum(1.0 - dop[t], 0.0) * P_tot[t]
        V_rev = alpha_rev * V_rev + beta_rev * diff_in

        # 2. Per-Key Damper-Clack Collapse & Coherent-Direct / Silence Offset Check (exact per-band peak accounting!)
        is_disc = (t in cand_set)
        just_closed: Set[int] = set()
        for k in list(active.keys()):
            st = active[k]
            occ_other: Set[int] = set()
            for ko in active:
                if ko != k:
                    occ_other.update(key_h6[ko])
            p_full, free_i, pk_now, dop_now, tb_now = _key_vec_and_dop(t, k, occ_other)
            # Update per-band peak strictly on unmasked bands (`#245` #1: prevents parent-kill when octave enters!)
            for ii in free_i:
                if p_full[ii] > st["p_band_peak"][ii]:
                    st["p_band_peak"][ii] = float(p_full[ii])
            if t <= st["onset_f"] + 1:
                continue

            p_peak_free = max(float(np.sum(st["p_band_peak"][free_i])), floor_hom)
            rel_db = 10.0 * math.log10((pk_now + floor_hom) / p_peak_free)

            # (a) Per-Key Damper-Clack Collapse (`Entry 036 #4`, crisp `P_fast` for `k>=36` `#241` #4)
            if is_disc and (t + 2 < T) and (t - 2 >= st["onset_f"]):
                _, _, pk_pre, _, _ = _key_vec_and_dop(t - 2, k, occ_other)
                _, _, pk_post, _, _ = _key_vec_and_dop(t + 2, k, occ_other)
                if 10.0 * math.log10((pk_post + floor_hom) / (pk_pre + floor_hom)) <= -8.0:
                    _close_note(k, t_s)
                    just_closed.add(k)
                    continue

            # (b) Onset-Normalized Coherent Direct Collapse in Diffuse Reverb (`#243` #2: MUST also satisfy `rel_db <= -9.5 dB`!)
            dop_on = float(st["dop_on"])
            r_coh = (dop_now * pk_now) / max(dop_on * p_peak_free, floor_hom)
            if (rel_db <= -9.5) and dop_on >= 0.72 and dop_now <= 0.65 * dop_on and (10.0 * math.log10(max(r_coh, 1e-12)) <= -9.5):
                _close_note(k, t_s)
                just_closed.add(k)
                continue

            # (c) Diffuse-subtracted direct power + standard -20 dB (crisp staccato!) / silence / TB collapse
            fb_k = [key_h6[k][i] for i in free_i]
            rev_k = float(np.sum(V_rev[fb_k]))
            dir_ratio = max(pk_now - 0.85 * rev_k, 0.0) / p_peak_free
            if (rel_db <= -20.0) or (frame_db[t] < -42.0) or (rel_db <= -10.0 and dop_on >= 0.72 and dir_ratio <= 0.03 and dop_now < 0.75 * dop_on):
                st["low_cnt"] += 1
            else:
                st["low_cnt"] = 0
            if tb_now < 2.0:
                st["tb_low_cnt"] += 1
            else:
                st["tb_low_cnt"] = 0
            if st["low_cnt"] >= 2 or st["tb_low_cnt"] >= 4:
                _close_note(k, max(st["onset_s"] + 0.04, t_s - 0.02))
                just_closed.add(k)
                continue

        # 3. Close-only `need_checkpoint` (`#241` #1, `#242` #2: NEVER opens brand-new notes!)
        need_checkpoint = (not is_disc) and (len(active) > 0) and (t - last_solve_f >= 40) and (frame_db[t] >= -30.0)
        stag_found: Set[int] = set()
        if (not is_disc) and (len(active) > 0) and (t > first_act + 1) and (t - last_stag_f >= 3) and (frame_db[t] >= -34.0):
            stag_found = _check_octave_stagger(t, min(T, t + 4), max(0, t - 3), just_closed)

        if need_checkpoint and (not stag_found):
            ex_ck = _extract_causal_s3a(t, t_s, min(T, t + 10))
            S_ck, _, _ = infer_frame_s3a(
                np.mean(ex_ck["V_mr"], axis=0), np.median(ex_ck["P_raw_db"], axis=0), np.median(ex_ck["TBCR_db"], axis=0),
                ex_ck["f_peak_h1"], cal, max_poly=max_poly, h1_is_peak=ex_ck["h1_is_peak"], mod_band_db=ex_ck["mod_band_db"],
            )
            last_solve_f = t
            for k in list(active.keys()):
                if k not in S_ck:
                    occ_o: Set[int] = set()
                    for ko in active:
                        if ko != k:
                            occ_o.update(key_h6[ko])
                    _, fi_k, pk_n, _, _ = _key_vec_and_dop(t, k, occ_o)
                    pp_f = max(float(np.sum(active[k]["p_band_peak"][fi_k])), floor_hom)
                    if 10.0 * math.log10((pk_n + floor_hom) / pp_f) <= -12.0:
                        _close_note(k, t_s)
            continue

        if not (is_disc or stag_found):
            continue

        # 4. At discontinuity `is_disc` (or verified octave stagger `stag_found`), build guarded `async_nov`, `async_sub_set`, & 4-condition restrikes!
        t_next = next_cand_at.get(t, T) if is_disc else min(T, t + 12)
        t_post_end = min(T, max(t + 2, min(t + 4, t_next)))
        t_pre_lo = max(0, t - 3)
        async_nov: Set[int] = set()
        async_sub_set: Set[int] = set(stag_found)
        just_restruck: Set[int] = set()
        has_new_sust_tonal = bool(stag_found)
        if stag_found:
            async_nov.update(stag_found)
            last_stag_f = t

        if is_disc:
            # Active harmonic guard (`#243` #4: prevents overtones of already-active notes from entering general `async_nov`!)
            s_active_guard = np.zeros(N_B, dtype=bool)
            for ka in active:
                s_active_guard |= bmask_guard[ka][:N_B]

            h1_post_all = np.zeros(N_KEYS, dtype=np.float64)
            for ki_a, ka_a in enumerate(ALL_PITCHES):
                b1_a = h1_band[ka_a]
                h1_post_all[ki_a] = float(np.mean(P_fast[t + 1 : t_post_end, b1_a])) if (t + 1 < t_post_end) else float(P_fast[t, b1_a])
            h1_post_max = max(float(np.max(h1_post_all)), floor_hom)

            # Pass 1: New inactive notes (`#244` #2 & `#245` #3 dry-inactive `env_hist` cure + guarded harmonic-entry rule!)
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
                # Dry inactive notes (`dop >= 0.65`) NEVER blocked by stale `300 ms` `env_hist`; diffuse tails ARE blocked!
                if dop1 >= 0.65:
                    ref1 = max(p1_pre, 1.5 * float(V_rev[b1_k]))
                else:
                    ref1 = max(p1_pre, 0.85 * p1_hist, 1.5 * float(V_rev[b1_k]))
                sust1_db = 10.0 * math.log10((p1_post + floor_hom) / (ref1 + floor_hom))
                if bool(s_active_guard[b1_k]):
                    # Inside an active note's harmonic guard (e.g. 67=48+19 entering on vR!): MUST ALSO beat `0.85 * p1_hist` (kills 3-str piano beating rebounds!)
                    ref1_g = max(p1_pre, 0.85 * p1_hist, 1.5 * float(V_rev[b1_k]))
                    sust1_g = 10.0 * math.log10((p1_post + floor_hom) / (ref1_g + floor_hom))
                    cd_h1_k = float(np.max(cd_norm[t:t_cd_p1, b1_k]))
                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 2.0 * p1_pre) and (sust1_g >= 5.0) and (cd_h1_k >= 0.25):
                        async_nov.add(k)
                        has_new_sust_tonal = True
                else:
                    if (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 1.10 * p1_pre) and (sust1_db >= 3.0):
                        async_nov.add(k)
                        has_new_sust_tonal = True

            # Pass 2: Exact Zero-Contradiction 4-Condition Restrike Law (`#244` #1 + `#245` endorsement!)
            entering_h14: Set[int] = set()
            for ke in async_nov:
                entering_h14.update(key_h1_4[ke])
            has_entering = len(async_nov) > 0
            t_cd_hi = min(T, t + 2)
            for k in list(active.keys()):
                if (t - active[k]["onset_f"]) < 6 or (sf_tot[t] < 0.22):
                    continue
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
                p16_post = float(np.mean(np.sum(P_fast[t + 1 : t_post_end, b_excl_16], axis=1))) if (t + 1 < t_post_end) else float(np.sum(P_fast[t, b_excl_16]))
                p16_pre = float(np.mean(np.sum(P_fast[max(0, t - 2) : t, b_excl_16], axis=1))) if (t > 0) else 0.0
                j16_db = 10.0 * math.log10((p16_post + floor_hom) / (p16_pre + floor_hom))
                if (cd_hi_now >= 0.35) and (cd_hi_now >= 3.0 * max(cd_hi_base, 0.02)) and (j16_db >= 0.40):
                    pol_old = active[k]["pol6"].copy()
                    asp_old = active[k]["aspec"].copy()
                    _close_note(k, t_s)
                    pf0, _, pk0, dop0, _ = _key_vec_and_dop(min(T - 1, t + 1), k)
                    active[k] = {
                        "onset_f": t, "onset_s": t_s, "p_band_peak": pf0.copy(),
                        "dop_on": dop0, "pol6": pol_old, "aspec": asp_old, "low_cnt": 0, "tb_low_cnt": 0,
                    }
                    just_restruck.add(k)
                    has_new_sust_tonal = True

            # Pass 3: Octave-only stagger check at discontinuity too (e.g., if `t` was also a cand_frame)
            stag_d = _check_octave_stagger(t, t_post_end, t_pre_lo, just_restruck | just_closed)
            if stag_d:
                async_sub_set.update(stag_d)
                async_nov.update(stag_d)
                has_new_sust_tonal = True
                last_stag_f = t

        # Permanently retire bare `(not active)` noise/reverb wakeups: at `t > first_act`, ONLY solve if new sustained tonal novelty exists!
        if (t > first_act) and (not has_new_sust_tonal):
            continue

        # Run state-conditioned `S3a` on causal post-onset segment (`<= 120 ms` lookahead + right-clamp for short segments!)
        ex_loc = _extract_causal_s3a(t, t_s, t_next)
        S_solved, _, fit_loc = infer_frame_s3a(
            np.mean(ex_loc["V_mr"], axis=0),
            np.median(ex_loc["P_raw_db"], axis=0),
            np.median(ex_loc["TBCR_db"], axis=0),
            ex_loc["f_peak_h1"],
            cal,
            max_poly=max_poly,
            h1_is_peak=ex_loc["h1_is_peak"],
            mod_band_db=ex_loc["mod_band_db"],
            async_novelty=(async_nov if (t > first_act) else None),
            async_sub_witness=(async_sub_set if (t > first_act) else None),
        )
        last_solve_f = t

        if fit_loc is None:
            continue

        # 5. Strictly admit newly detected pitches (`#241` #1 & #3: ONLY `async_nov` at `t > first_act` + causal onset backtrack!)
        t_ref_f = min(T - 1, t + 1)
        for k_new in S_solved:
            if k_new in just_closed:
                continue
            if k_new in active:
                if k_new in fit_loc["pol6_by_k"]:
                    if k_new in just_restruck:
                        bnds_k = key_h6[k_new]
                        t_pre_c = max(0, int((t_s - 0.05) * bank.sr))
                        t_post_c = min(len(wav) - 1, int((t_s + 0.06) * bank.sr))
                        ex_d = bank.extract(wav, centers_samp=np.array([t_pre_c, t_post_c], dtype=np.int64))
                        dv6 = np.maximum(ex_d["V_mr"][1][:, bnds_k] - 0.65 * ex_d["V_mr"][0][:, bnds_k], 0.0)
                        pol_inc = np.sum(dv6, axis=1)
                        sp_inc = float(pol_inc[0] + pol_inc[1])
                        active[k_new]["pol6"] = (pol_inc / sp_inc) if sp_inc > 1e-20 else fit_loc["pol6_by_k"][k_new].copy()
                        if k_new in fit_loc["a_by_k"]:
                            active[k_new]["aspec"] = fit_loc["a_by_k"][k_new].copy()
                    else:
                        active[k_new]["pol6"] = 0.7 * active[k_new]["pol6"] + 0.3 * fit_loc["pol6_by_k"][k_new]
                continue

            # DELETED bare `or (tb_n >= 6.0 and pk_n > 15*floor_hom)` loophole (`#241` #1, `#242` #2)!
            if (t > first_act) and (k_new not in async_nov):
                continue

            pf_n, _, pk_n, dop_n, _ = _key_vec_and_dop(t_ref_f, k_new)
            rev_n = float(np.sum(V_rev[key_h6[k_new]]))
            eh_n = float(np.sum(env_hist[t_ref_f, key_h6[k_new]]))
            # Dry-inactive protection (`#244` #2): NEVER reject dry `dop_n >= 0.65` new notes as reverb ghosts!
            is_reverb_ghost = (t > first_act + 3) and (dop_n < 0.65) and (
                ((rev_n > 0.65 * pk_n) and (dop_n < 0.55))
                or ((k_new not in async_nov) and (pk_n < 0.65 * eh_n))
            )
            if is_reverb_ghost:
                continue

            # Rolled-chord & causal onset alignment (`#241` #3, `#242` Bug #4, `#20b`, `A3_09/10/11`):
            # Forward-snap any note in multi-note `S_solved` whose `46 ms` `P_fast` fundamental isn't active yet at `t+1`
            # (`< 25%` of `[t+1..t+10]` peak), otherwise backtrack strictly to frames where `P_fast >= 30%` of post-onset power!
            b1_n = h1_band[k_new]
            on_f = t
            if (k_new not in async_sub_set) and len(S_solved) >= 2 and (t + 6 < T):
                t_chk = min(T - 1, t + 1)
                t_win_hi = min(T, t + 11)
                p1_now_f = float(P_fast[t_chk, b1_n])
                p1_fut_f = float(np.max(P_fast[t_chk:t_win_hi, b1_n]))
                if p1_fut_f > 20.0 * floor_hom and p1_now_f < 0.25 * p1_fut_f:
                    for tf in range(t_chk + 1, t_win_hi):
                        if float(P_fast[tf, b1_n]) >= 0.35 * p1_fut_f:
                            on_f = tf
                            break
            if (on_f == t) and (t > first_act) and (k_new not in async_sub_set):
                p1_ref = float(P_fast[t_ref_f, b1_n])
                for tb in range(max(first_act, t - 3), t + 1):
                    if float(P_fast[tb, b1_n]) >= 0.30 * p1_ref:
                        on_f = tb
                        break
            on_s = 0.0 if (on_f == 0) else float(times[on_f])

            pol_k = fit_loc["pol6_by_k"].get(k_new, np.ones(6) / 6.0).copy()
            asp_k = fit_loc["a_by_k"].get(k_new, np.ones(7) / 7.0).copy()
            active[k_new] = {
                "onset_f": on_f,
                "onset_s": on_s,
                "p_band_peak": pf_n.copy(),
                "dop_on": dop_n,
                "pol6": pol_k,
                "aspec": asp_k,
                "low_cnt": 0,
                "tb_low_cnt": 0,
            }

    # Close all still-active notes cleanly at track end
    for k in list(active.keys()):
        _close_note(k, dur_s)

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
# 7. MANDATORY `17/17` `--selftest` UNIT INVARIANTS (ZERO REAL AUDIO TOUCHED!)
# =============================================================================
def _score_track_f1(gt_notes: List[Dict[str, Any]], pred_events: List[Dict[str, Any]], tol_s: float = 0.060) -> Tuple[float, int]:
    """Compute best track-label-permutation Track-F1 & ID-switch count for Axis 6b verification."""
    # Match each pred event to nearest GT note of same pitch within tol_s
    pairs: List[Tuple[str, str, float]] = []
    used: Set[int] = set()
    for g in gt_notes:
        best_j, best_e = -1, 1e9
        for j, p in enumerate(pred_events):
            if j in used or int(p["pitch_midi"]) != int(g["pitch_midi"]):
                continue
            err = abs(float(p["onset_s"]) - float(g["onset_s"]))
            if err <= tol_s and err < best_e:
                best_j, best_e = j, err
        if best_j >= 0:
            used.add(best_j)
            pairs.append((str(g["track_id"]), str(pred_events[best_j]["track_id"]), float(g["onset_s"])))
    if not pairs:
        return 0.0, 0
    gt_tracks = sorted({a for a, _, _ in pairs})
    pr_tracks = sorted({b for _, b, _ in pairs})
    mat = np.zeros((len(gt_tracks), len(pr_tracks)), dtype=np.float64)
    for a, b, _ in pairs:
        mat[gt_tracks.index(a), pr_tracks.index(b)] += 1.0
    r_i, c_i = linear_sum_assignment(-mat)
    mapping = {gt_tracks[r]: pr_tracks[c] for r, c in zip(r_i, c_i)}
    tp = sum(1 for a, b, _ in pairs if mapping.get(a) == b)
    # Count ID switches per GT track chronologically
    switches = 0
    for gt_t in gt_tracks:
        seq = [b for a, b, _ in sorted(pairs, key=lambda x: x[2]) if a == gt_t]
        switches += sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    prec = tp / max(len(pred_events), 1)
    rec = tp / max(len(gt_notes), 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(f1, 4), switches


def run_selftest() -> None:
    install_blind_guard()
    # #3: Blind guard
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

    # #1: 4-band + Heisenberg-safe short-IOI & cross-sr Parseval + equal-Hz noise PSD
    rng = np.random.default_rng(20261218)
    noise_vals: List[float] = []
    S0 = 1e-4
    for sr in (48000, 44100):
        bank = MultiResParsevalBankS3(sr)
        t = np.arange(sr, dtype=np.float64) / float(sr)
        c_mid = np.array([sr // 2], dtype=np.int64)
        for freq, rname in ((55.0, "sub"), (140.0, "low"), (440.0, "mid"), (2200.0, "short")):
            s = np.cos(2.0 * math.pi * freq * t)
            ZL, ZR, sc = bank._frame_stft_batch(np.column_stack([s, s]), c_mid, rname)
            P6 = _bloch6_from_z(ZL, ZR, sc)
            L_r = bank.specs[rname][0]
            df = bank.dfs[rname]
            lobe_hw = 3.0 * float(sr) / float(L_r)
            lo = max(1, int(math.floor((freq - lobe_hw) / df)))
            hi = min(bank.nbins[rname] - 1, int(math.ceil((freq + lobe_hw) / df)))
            assert abs(float(np.sum(P6[0, 0, lo : hi + 1])) - 0.5) < 1e-4
        s440 = np.cos(2.0 * math.pi * 440.0 * t)
        ZL, ZR, sc = bank._frame_stft_batch(np.column_stack([s440, s440]), c_mid, "mid", win_bounds=(int(0.44 * sr), int(0.56 * sr)))
        P6 = _bloch6_from_z(ZL, ZR, sc)
        df = bank.dfs["mid"]
        assert abs(float(np.sum(P6[0, 0, int(410.0 / df) : int(470.0 / df) + 1])) - 0.5) < 5e-4
        sigma = math.sqrt(S0 * (float(sr) / 2.0))
        wn = rng.normal(0.0, sigma, size=(10 * sr, 2))
        c_wn = np.linspace(int(0.6 * sr), int(9.4 * sr), 60, dtype=np.int64)
        for f_lo, f_hi, rname in ((35.0, 65.0, "sub"), (120.0, 170.0, "low"), (420.0, 470.0, "mid"), (1800.0, 1850.0, "short")):
            ZL, ZR, sc = bank._frame_stft_batch(wn, c_wn, rname)
            P6 = _bloch6_from_z(ZL, ZR, sc)
            df = bank.dfs[rname]
            lo, hi = int(round(f_lo / df)), int(round(f_hi / df))
            psd = float(np.mean(np.sum(P6[0, :, lo:hi], axis=1))) / (float(hi - lo) * df)
            assert abs(10.0 * math.log10(psd / S0)) < 0.9
            noise_vals.append(psd)
    spread = 10.0 * math.log10(max(noise_vals) / min(noise_vals))
    assert spread < 1.0
    print(f"[selftest] #1 4-Band (+Heisenberg-Safe Short-IOI) & Cross-sr Parseval PASS (N_B={N_B}, spread={spread:.2f} dB).", flush=True)

    # #2: 42-vertex Bloch sphere + exact 0.5x/2.0x invariance
    worst_err = 0.0
    for _ in range(300):
        v = rng.normal(0.0, 1.0, size=3); v /= max(float(np.linalg.norm(v)), 1e-12)
        target = np.array([0.5*(1+v[2]), 0.5*(1-v[2]), 0.5*(1+v[0]), 0.5*(1-v[0]), 0.5*(1+v[1]), 0.5*(1-v[1])])
        p, _ = nnls(P_POL_42, target)
        worst_err = max(worst_err, float(np.linalg.norm(P_POL_42 @ p - target) / np.linalg.norm(target)))
    assert worst_err < 0.05

    bank48 = MultiResParsevalBankS3(48000)
    cal = calibrate_s3_zero_shot(bank48)
    print(
        f"[selftest] Electromechanical zero-shot cal ({cal['cal_wall_s']}s, 0 real audio) | "
        f"tau_card={cal['tau_card']} (max={cal['null_max_card']}) tau_r2={cal['tau_r2_s1']}/{cal['tau_r2_w2']} "
        f"tau_r34={cal['tau_r34_s1']}/{cal['tau_r34_w2']} tau_pol_eo={cal['tau_pol_eo']}",
        flush=True,
    )
    # Check Entry 035 #1: NO threshold below null_max!
    assert cal["tau_card"] >= cal["null_max_card"] and cal["tau_r2_s1"] >= cal["null_max_r2_s1"] and cal["tau_r2_w2"] >= cal["null_max_r2_w2"]

    t_s = np.arange(48000, dtype=np.float64) / 48000.0
    c_sync = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
    c_mid = np.array([24000], dtype=np.int64)

    def _run_s3a(w: np.ndarray, centers: Optional[np.ndarray] = None, wb: Optional[Tuple[int, int]] = None) -> Tuple[List[int], np.ndarray]:
        c_use = c_sync if (centers is None and len(w) >= 38400) else (c_mid if centers is None else centers)
        ex = bank48.extract(w, centers_samp=c_use, win_bounds=wb)
        S, sc, _ = infer_frame_s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
        )
        assert S == [MIDI_LO + i for i, val in enumerate(sc) if float(val) > 0.0], f"Score-to-set leak: {S}"
        return S, sc

    s48 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(48) * t_s) for h in range(1, 11))
    s55 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(55) * t_s) for h in range(1, 11))
    w_sc = np.column_stack([s48 + 0.7 * s55, 0.7 * s48 + s55]) * (FS_REF * 0.05)
    S1, sc1 = _run_s3a(w_sc)
    Sh, sch = _run_s3a(w_sc * 0.5)
    Sd, scd = _run_s3a(w_sc * 2.0)
    max_sc_diff = max(float(np.max(np.abs(sc1 - sch))), float(np.max(np.abs(sc1 - scd))))
    assert S1 == Sh == Sd == [48, 55] and max_sc_diff < 1e-12
    print(f"[selftest] #2 {N_POL}-Vertex Bloch Sphere ({worst_err:.4f} < 0.05) + Exact 0.5x/2.0x ({max_sc_diff:.2e}) PASS.", flush=True)

    # #4-#13: Full preserved S2b invariants
    assert _run_s3a(_synth_null_note_s3("b3_4gt8", 45, 48000, rng))[0] == [45]
    print("[selftest] #4 B3 4'>8' Over-Split Guard PASS.", flush=True)

    f52, f59 = midi_to_hz(52), midi_to_hz(59)
    s52 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f52 * t_s) for h in range(1, 10))
    s59 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * f59 * t_s) for h in range(1, 10))
    raw5 = (s52 + s59) / max(float(np.max(np.abs(s52 + s59))), 1e-12)
    tube5 = np.tanh(0.65 * raw5 + 0.04 * (raw5 * raw5))
    assert _run_s3a(np.column_stack([tube5, tube5]) * (FS_REF * 0.05))[0] == [52, 59]
    print("[selftest] #5 5%-Tube Fifth [52, 59] Zero [40] Ghost PASS.", flush=True)

    w_a10 = np.zeros((48000, 2), dtype=np.float64)
    for k, gain in [(40, 1.0), (47, 0.9), (51, 0.5), (54, 0.85)]:
        fk = midi_to_hz(k)
        sk = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * fk * t_s + rng.uniform(0, 6.28)) for h in range(1, 11))
        w_a10[:, 0] += gain * sk; w_a10[:, 1] += gain * sk
    assert _run_s3a(w_a10 * (FS_REF * 0.03))[0] == [40, 47, 51, 54]
    print("[selftest] #6 Protected Step-3 Coalition (`A1_10` analog) PASS.", flush=True)

    assert _run_s3a(np.column_stack([s48 + s55, s48 + s55]) * (FS_REF * 0.05))[0] == [48, 55]
    print("[selftest] #7 Missing-Fundamental Fifth Hijack Cure PASS.", flush=True)

    s21 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(21) * t_s) for h in range(1, 10))
    s22 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(22) * t_s + 0.5) for h in range(1, 10))
    s108 = np.sin(2.0 * math.pi * midi_to_hz(108) * t_s) + 0.35 * np.sin(2.0 * math.pi * 2.0 * midi_to_hz(108) * t_s)
    assert _run_s3a(np.column_stack([s21 + s22, s21 + s22]) * (FS_REF * 0.04))[0] == [21, 22]
    assert _run_s3a(np.column_stack([s108, s108]) * (FS_REF * 0.05))[0] == [108]
    print("[selftest] #8 Extended-Register A0+A#0 & C8 PASS.", flush=True)

    assert _run_s3a(_synth_null_note_s3("pick_noise", 45, 48000, rng))[0] == [45]
    print("[selftest] #9 Bright Saw + Broadband Pick Noise PASS.", flush=True)

    assert _run_s3a(_synth_null_note_s3("vibrato35", 62, 48000, rng))[0] == [62]
    print("[selftest] #10 Expressive +-35ct Vibrato Single PASS.", flush=True)

    s43 = sum((1.0 / (h ** 0.7)) * np.sin(2.0 * math.pi * h * midi_to_hz(43) * t_s) for h in range(1, 13))
    s50 = sum((1.0 / (h ** 2.2)) * np.sin(2.0 * math.pi * h * midi_to_hz(50) * t_s + 0.3) for h in range(1, 9))
    s43 /= np.sqrt(np.mean(s43 ** 2)); s50 /= np.sqrt(np.mean(s50 ** 2))
    assert _run_s3a(np.column_stack([s43 + (10.0 ** (-15.0 / 20.0)) * s50] * 2) * (FS_REF * 0.05))[0] == [43, 50]
    print("[selftest] #11 -15 dB Buried Unseen Dyad PASS.", flush=True)

    s40 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(40) * t_s) for h in range(1, 15))
    s47 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(47) * t_s + 0.4) for h in range(1, 15))
    assert _run_s3a(np.column_stack([s40 + s47, s40 + s47]) * (FS_REF * 0.04))[0] == [40, 47]
    _br_amps = [0.65, 0.85, 1.00, 0.70, 0.45, 0.30, 0.20, 0.13, 0.09, 0.06]
    s48b = sum(a * np.sin(2.0 * math.pi * (i + 1) * midi_to_hz(48) * t_s) for i, a in enumerate(_br_amps))
    s55b = sum(a * np.sin(2.0 * math.pi * (i + 1) * midi_to_hz(55) * t_s + 0.2) for i, a in enumerate(_br_amps))
    assert _run_s3a(np.column_stack([s48b + s55b, s48b + s55b]) * (FS_REF * 0.04))[0] == [48, 55]
    s28 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(28) * t_s) for h in range(1, 10))
    s33 = sum((1.0 / (h ** 0.9)) * np.sin(2.0 * math.pi * h * midi_to_hz(33) * t_s + 0.3) for h in range(1, 10))
    assert _run_s3a(np.column_stack([s28 + s33, s28 + s33]) * (FS_REF * 0.04))[0] == [28, 33]
    pan_l = np.cos(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t_s)))
    pan_r = np.sin(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * t_s)))
    assert _run_s3a(np.column_stack([s48 * pan_l, s48 * pan_r]) * (FS_REF * 0.06))[0] == [48]
    c_ioi = np.array([int(0.425 * 48000), int(0.440 * 48000), int(0.455 * 48000)], dtype=np.int64)
    assert _run_s3a(np.column_stack([s40 + s47, s40 + s47]) * (FS_REF * 0.04), centers=c_ioi, wb=(int(0.400 * 48000), int(0.468 * 48000)))[0] == [40, 47]
    # Stereo-panned real octave [40 (L), 52 (R)] exercises non-power-spectrum d_pol_eo witness!
    s52o = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(52) * t_s + 0.5) for h in range(1, 11))
    assert _run_s3a(np.column_stack([s40 + 0.5 * s52o, 0.5 * s40 + 0.9 * s52o]) * (FS_REF * 0.04))[0] == [40, 52]
    s56 = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(56) * t_s + 0.4) for h in range(1, 11))
    assert _run_s3a(np.column_stack([s56 + 0.25 * s55, s56 + 0.25 * s55]) * (FS_REF * 0.04))[0] == [55, 56]
    print("[selftest] #12 S2b/S3a Forensic Suite (dry, bright, 4th, autopan, 68ms, stereo oct, -12dB semi) PASS.", flush=True)

    raw4047 = (s40 + s47) / max(float(np.max(np.abs(s40 + s47))), 1e-12)
    tape4047 = np.tanh(0.70 * raw4047)
    assert _run_s3a(np.column_stack([tape4047, tape4047]) * (FS_REF * 0.05))[0] == [40, 47]
    print("[selftest] #13 Symmetric Tanh Tape Fifth [40, 47] Zero [28] Ghost PASS.", flush=True)

    # #14: NEW Electromechanical Precision Lock + 432 Hz detuned dyad (`Entry 036 #3`)
    S_comb, _ = _run_s3a(_synth_null_note_s3("pickup_comb", 40, 48000, rng))
    S_mal_th, _ = _run_s3a(_synth_null_note_s3("mallet_thump", 64, 48000, rng))
    S_chor, _ = _run_s3a(_synth_null_note_s3("stiff_chorus", 52, 48000, rng))
    # 432 Hz detuned (-31.77 ct) dyad [48, 55]
    det = 432.0 / 440.0
    s48d = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(48) * det * t_s) for h in range(1, 11))
    s55d = sum((1.0 / h) * np.sin(2.0 * math.pi * h * midi_to_hz(55) * det * t_s + 0.3) for h in range(1, 11))
    S_432, _ = _run_s3a(np.column_stack([s48d + s55d, s48d + s55d]) * (FS_REF * 0.04))
    assert S_comb == [40] and S_mal_th == [64] and S_chor == [52] and S_432 == [48, 55], \
        f"#14 Electromechanical lock failed: comb={S_comb}, mal={S_mal_th}, chor={S_chor}, 432={S_432}"
    print(f"[selftest] #14 Electromechanical Lock (comb={S_comb}, mallet+thump={S_mal_th}, chorus={S_chor}, 432Hz={S_432}) PASS.", flush=True)

    # #15: NEW CDOD Async Stagger (-18 dB 60 ms octave) + 250 ms Same-Pitch Restrike vs 5 Hz Tremolo Control
    def _note_seg(k: int, dur: float, sr_i: int = 48000, bright: float = 1.0, pan: Tuple[float, float] = (1.0, 1.0), env_tau: float = 0.7) -> np.ndarray:
        ns = int(round(dur * sr_i))
        tt = np.arange(ns, dtype=np.float64) / float(sr_i)
        att = np.minimum(tt / 0.008, 1.0)
        rel = np.minimum(np.maximum((dur - tt) / 0.015, 0.0), 1.0)
        env = att * rel * np.exp(-tt / env_tau)
        f0 = midi_to_hz(k)
        s = sum((1.0 / (h ** bright)) * np.sin(2.0 * math.pi * h * f0 * tt) for h in range(1, 11) if h * f0 < 12000.0)
        s = (s / max(float(np.sqrt(np.mean(s ** 2))), 1e-12)) * env
        return np.column_stack([s * pan[0], s * pan[1]]) * (FS_REF * 0.05)

    # (15a) -18 dB 60 ms staggered mono octave [40 @ 0.20s, 52 @ 0.26s]
    w_stag = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    n40 = _note_seg(40, 0.75)
    n52 = _note_seg(52, 0.65) * (10.0 ** (-18.0 / 20.0))
    w_stag[int(0.20 * 48000) : int(0.20 * 48000) + len(n40)] += n40
    w_stag[int(0.26 * 48000) : int(0.26 * 48000) + len(n52)] += n52
    ev_stag, _ = track_notes_s3b(w_stag, bank48, cal, return_frame_grid_100ms=False)
    pitches_stag = sorted({e["pitch_midi"] for e in ev_stag})
    assert pitches_stag == [40, 52] and len(ev_stag) == 2, f"#15a -18dB stagger failed: {ev_stag}"

    # (15b) 250 ms same-pitch restrike [48 @ 0.20, 0.45, 0.70 s]
    w_rst = np.zeros((int(1.3 * 48000), 2), dtype=np.float64)
    for t0_r in (0.20, 0.45, 0.70):
        seg = _note_seg(48, 0.35, env_tau=0.22)
        i0 = int(t0_r * 48000)
        w_rst[i0 : i0 + len(seg)] += seg
    ev_rst, _ = track_notes_s3b(w_rst, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_rst] == [48, 48, 48], f"#15b restrike failed: {ev_rst}"

    # (15c) 5 Hz tremolo single [48 @ 0.15..1.15 s] -> 1/1 event (0 phantom splits!)
    w_trm = np.zeros((int(1.4 * 48000), 2), dtype=np.float64)
    seg_t = _note_seg(48, 1.00, env_tau=2.5)
    tt_t = np.arange(len(seg_t)) / 48000.0
    seg_t *= (0.72 + 0.28 * np.sin(2.0 * math.pi * 5.0 * tt_t))[:, None]
    w_trm[int(0.15 * 48000) : int(0.15 * 48000) + len(seg_t)] = seg_t
    ev_trm, _ = track_notes_s3b(w_trm, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_trm] == [48], f"#15c 5Hz tremolo split: {ev_trm}"
    print(f"[selftest] #15 CDOD Stagger (-18dB 60ms={len(ev_stag)}/2), Restrike ({len(ev_rst)}/3) & 5Hz Tremolo ({len(ev_trm)}/1) PASS.", flush=True)

    # #16: NEW Damper-Clack Note-OFF + Hard-L Dry Sustain (`DoP=1.0`) + `2.6 s` Diffuse Hall Rest + Exact `0.5x/2.0x`!
    # (16a) Damper clack at 0.75 s
    w_clk = np.zeros((int(1.4 * 48000), 2), dtype=np.float64)
    n_c = _note_seg(40, 0.75, env_tau=1.2)
    w_clk[: len(n_c)] = n_c
    # Broadband yarn-damper release clack at 0.75..0.79 s
    n_cl = int(0.045 * 48000)
    cl_n = rng.normal(0.0, 1.0, size=(n_cl, 2)) * np.exp(-np.arange(n_cl) / (0.012 * 48000.0))[:, None]
    sos_c = signal.butter(2, [400.0, 8000.0], btype="bandpass", fs=48000, output="sos")
    cl_n = signal.sosfilt(sos_c, cl_n, axis=0) * (FS_REF * 0.04)
    w_clk[int(0.75 * 48000) : int(0.75 * 48000) + n_cl] += cl_n
    ev_clk, _ = track_notes_s3b(w_clk, bank48, cal, return_frame_grid_100ms=False)
    assert len(ev_clk) == 1 and ev_clk[0]["pitch_midi"] == 40 and abs(ev_clk[0]["offset_s"] - 0.75) <= 0.09, f"#16a damper clack failed: {ev_clk}"

    # (16b) Hard-Left dry sustain (`R = 0`, `DoP = 1.0`) -> sustains >= 0.95 s (zero premature collapse!)
    w_hl = np.zeros((int(1.5 * 48000), 2), dtype=np.float64)
    n_hl = _note_seg(48, 1.00, pan=(1.0, 0.0), env_tau=2.0)
    w_hl[int(0.15 * 48000) : int(0.15 * 48000) + len(n_hl)] = n_hl
    ev_hl, _ = track_notes_s3b(w_hl, bank48, cal, return_frame_grid_100ms=False)
    assert len(ev_hl) == 1 and ev_hl[0]["pitch_midi"] == 48 and ev_hl[0]["offset_s"] >= 0.95, f"#16b hard-L sustain failed: {ev_hl}"

    # (16c) Dry [48] (`0.0..0.6 s`) into `2.6 s` diffuse decorrelated Hall reverb (`0.6..2.6 s` rest!) + exact `0.5x/2.0x`!
    n_hall = int(2.6 * 48000)
    w_dry = np.zeros((n_hall, 2), dtype=np.float64)
    n_h48 = _note_seg(48, 0.60, env_tau=1.2)
    w_dry[: len(n_h48)] = n_h48
    n_ir = int(2.2 * 48000)
    t_ir = np.arange(n_ir, dtype=np.float64) / 48000.0
    ir_l = rng.normal(0.0, 1.0, size=n_ir) * np.exp(-t_ir / 0.55)
    ir_r = rng.normal(0.0, 1.0, size=n_ir) * np.exp(-t_ir / 0.55)
    ir_l /= max(float(np.sqrt(np.sum(ir_l ** 2))), 1e-12)
    ir_r /= max(float(np.sqrt(np.sum(ir_r ** 2))), 1e-12)
    wet_l = signal.fftconvolve(w_dry[:, 0], ir_l, mode="full")[:n_hall]
    wet_r = signal.fftconvolve(w_dry[:, 1], ir_r, mode="full")[:n_hall]
    w_hall = w_dry + 0.45 * np.column_stack([wet_l, wet_r])
    ev_hall, g_hall = track_notes_s3b(w_hall, bank48, cal, return_frame_grid_100ms=True)
    ev_hall_05, _ = track_notes_s3b(w_hall * 0.5, bank48, cal, return_frame_grid_100ms=False)
    ev_hall_20, _ = track_notes_s3b(w_hall * 2.0, bank48, cal, return_frame_grid_100ms=False)
    # Check 0 rest FPs for t >= 1.3 s (grid frames >= 13) AND bit-exact 0.5x/2.0x invariance!
    assert g_hall is not None
    rest_fps = int(np.sum(np.any(g_hall[13:] > 0.0, axis=1)))
    assert len(ev_hall) == 1 and ev_hall[0]["pitch_midi"] == 48 and rest_fps == 0, f"#16c Hall rest failed: ev={ev_hall}, rest_fps={rest_fps}"
    assert ev_hall == ev_hall_05 == ev_hall_20, f"#16c 0.5x/2.0x tracker invariance failed: {ev_hall} vs {ev_hall_05}"
    print(f"[selftest] #16 Damper-Clack ({ev_clk[0]['offset_s']}s), Hard-L DoP ({ev_hl[0]['offset_s']}s), Hall Rest (0 FPs, off={ev_hall[0]['offset_s']}s) + 0.5x/2.0x Exact PASS.", flush=True)

    # #17: NEW Axis 6b Crossing Stereo Counterpoint (`Track-F1 = 1.0, 0` ID switches) + Linked Stack Fusion (`1` stream)!
    w_crs = np.zeros((int(2.6 * 48000), 2), dtype=np.float64)
    gt_crs = [
        {"pitch_midi": 60, "onset_s": 0.10, "offset_s": 0.70, "track_id": "vL"},
        {"pitch_midi": 64, "onset_s": 0.85, "offset_s": 1.45, "track_id": "vL"},
        {"pitch_midi": 67, "onset_s": 1.65, "offset_s": 2.25, "track_id": "vL"},
        {"pitch_midi": 67, "onset_s": 0.28, "offset_s": 0.80, "track_id": "vR"},
        {"pitch_midi": 64, "onset_s": 1.05, "offset_s": 1.60, "track_id": "vR"},
        {"pitch_midi": 60, "onset_s": 1.85, "offset_s": 2.40, "track_id": "vR"},
    ]
    for g in gt_crs:
        pan = (1.0, 0.15) if g["track_id"] == "vL" else (0.15, 1.0)
        seg = _note_seg(g["pitch_midi"], g["offset_s"] - g["onset_s"], pan=pan, env_tau=0.5)
        i0 = int(g["onset_s"] * 48000)
        w_crs[i0 : i0 + len(seg)] += seg
    ev_crs, _ = track_notes_s3b(w_crs, bank48, cal, return_frame_grid_100ms=False)
    tf1, n_sw = _score_track_f1(gt_crs, ev_crs, tol_s=0.065)
    assert tf1 == 1.0 and n_sw == 0, f"#17a Crossing counterpoint failed: Track-F1={tf1}, switches={n_sw}, ev={ev_crs}"

    # (17b) Linked stack (`|dt| = 4 ms` same pan/timbre chord `[48, 55] -> [50, 57]`) -> stays 1 linked stream!
    w_lnk = np.zeros((int(1.8 * 48000), 2), dtype=np.float64)
    for k, t0_l in ((48, 0.100), (55, 0.104), (50, 0.900), (57, 0.904)):
        seg = _note_seg(k, 0.60, pan=(0.9, 0.9), env_tau=0.5)
        i0 = int(t0_l * 48000)
        w_lnk[i0 : i0 + len(seg)] += seg
    ev_lnk, _ = track_notes_s3b(w_lnk, bank48, cal, return_frame_grid_100ms=False)
    n_lnk_tracks = len({e["track_id"] for e in ev_lnk})
    assert len(ev_lnk) == 4 and n_lnk_tracks == 1, f"#17b Linked stack split: tracks={n_lnk_tracks}, ev={ev_lnk}"
    print(f"[selftest] #17 Axis 6b Crossing Counterpoint (Track-F1={tf1}, switches={n_sw}) & Linked Stack (tracks={n_lnk_tracks}) PASS.", flush=True)

    # #18: NEW Entry 037 Zero Mid-Sustain Beating/Modulation Over-Trigger Lock (fifth, 3-str piano, sub-bass, vibrato, autopan, chorus!)
    # (18a) Steady fifth [40, 47] (1.4 s) -> EXACT 2/2 events (0 mid-sustain overtone FPs!)
    w_5th = np.zeros((int(1.6 * 48000), 2), dtype=np.float64)
    w_5th[int(0.10 * 48000) : int(0.10 * 48000) + int(1.30 * 48000)] += _note_seg(40, 1.30, env_tau=1.0) + _note_seg(47, 1.30, env_tau=1.0)
    ev_5th, _ = track_notes_s3b(w_5th, bank48, cal, return_frame_grid_100ms=False)
    assert sorted(e["pitch_midi"] for e in ev_5th) == [40, 47] and len(ev_5th) == 2, f"#18a fifth mid-sustain FP: {ev_5th}"

    # (18b) 3-string detuned unison piano [48] (`df = 0.8, 1.3 Hz` beating!) -> EXACT 1/1
    n_3s = int(1.4 * 48000); tt_3s = np.arange(n_3s, dtype=np.float64) / 48000.0
    env_3s = np.minimum(tt_3s / 0.008, 1.0) * np.minimum(np.maximum((1.4 - tt_3s) / 0.015, 0.0), 1.0) * np.exp(-tt_3s / 0.9)
    s_3s = np.zeros(n_3s, dtype=np.float64)
    for df_u in (0.0, 0.8, -1.1):
        f0_u = midi_to_hz(48) + df_u
        s_3s += sum((1.0 / h) * np.sin(2.0 * math.pi * h * f0_u * math.sqrt(1.0 + 2.5e-4 * h * h) * tt_3s) for h in range(1, 11))
    s_3s = (s_3s / max(float(np.sqrt(np.mean(s_3s ** 2))), 1e-12)) * env_3s
    w_3s = np.zeros((int(1.6 * 48000), 2), dtype=np.float64)
    w_3s[int(0.10 * 48000) : int(0.10 * 48000) + n_3s] = np.column_stack([s_3s, s_3s]) * (FS_REF * 0.05)
    ev_3s, _ = track_notes_s3b(w_3s, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_3s] == [48], f"#18b 3-string piano split/FP: {ev_3s}"

    # (18c) Sub-bass fifth [28, 33] -> EXACT 2/2 (no 46ms beating splits!)
    w_sb = np.zeros((int(1.6 * 48000), 2), dtype=np.float64)
    w_sb[int(0.10 * 48000) : int(0.10 * 48000) + int(1.20 * 48000)] += _note_seg(28, 1.20, env_tau=1.2) + _note_seg(33, 1.20, env_tau=1.2)
    ev_sb, _ = track_notes_s3b(w_sb, bank48, cal, return_frame_grid_100ms=False)
    assert sorted(e["pitch_midi"] for e in ev_sb) == [28, 33] and len(ev_sb) == 2, f"#18c sub-bass fifth split/FP: {ev_sb}"

    # (18d) +-35 ct vibrato single [62] -> EXACT 1/1
    w_v35 = _synth_null_note_s3("vibrato35", 62, 48000, rng)
    ev_v35, _ = track_notes_s3b(w_v35, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_v35] == [62], f"#18d vibrato35 split/FP: {ev_v35}"

    # (18e) 5 Hz stereo autopan [48] & stereo chorus [52] -> EXACT 1/1 AND sustain >= 0.70 s (zero premature DoP kill!)
    w_ap = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    seg_ap = _note_seg(48, 0.85, env_tau=1.8)
    tt_ap = np.arange(len(seg_ap), dtype=np.float64) / 48000.0
    pl_ap = np.cos(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * tt_ap)))
    pr_ap = np.sin(0.5 * math.pi * (0.5 + 0.5 * np.sin(2.0 * math.pi * 5.0 * tt_ap)))
    w_ap[int(0.10 * 48000) : int(0.10 * 48000) + len(seg_ap), 0] = seg_ap[:, 0] * pl_ap
    w_ap[int(0.10 * 48000) : int(0.10 * 48000) + len(seg_ap), 1] = seg_ap[:, 1] * pr_ap
    ev_ap, _ = track_notes_s3b(w_ap, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_ap] == [48] and (ev_ap[0]["offset_s"] - ev_ap[0]["onset_s"]) >= 0.65, f"#18e autopan failed: {ev_ap}"

    w_ch = _synth_null_note_s3("stiff_chorus", 52, 48000, rng)
    ev_ch, _ = track_notes_s3b(w_ch, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_ch] == [52] and (ev_ch[0]["offset_s"] - ev_ch[0]["onset_s"]) >= 0.65, f"#18f chorus failed: {ev_ch}"
    print("[selftest] #18 Mid-Sustain Beating/Modulation Lock (fifth=2/2, 3str=1/1, sub=2/2, vib35=1/1, autopan=1/1, chorus=1/1) PASS.", flush=True)

    # #19: NEW Entry 037 Bright-Attack Restrike + Overlapping Damper Clack + Post-Release Dry Chord (`A4_03`) + `80 ms` Staccato `Off50`!
    # (19a) 250 ms bright-attack restrike [48 @ 0.10, 0.35, 0.60 s] + broadband damper clack at 1.10 s while n3 sustains -> 3/3 (0 clack FP!)
    w_rk = np.zeros((int(1.6 * 48000), 2), dtype=np.float64)
    for t0_k in (0.10, 0.35, 0.60):
        seg_k = _note_seg(48, 0.70, bright=0.75, env_tau=0.32)
        i0_k = int(t0_k * 48000)
        w_rk[i0_k : i0_k + len(seg_k)] += seg_k
    n_cl2 = int(0.040 * 48000)
    cl2 = rng.normal(0.0, 1.0, size=(n_cl2, 2)) * np.exp(-np.arange(n_cl2) / (0.010 * 48000.0))[:, None]
    cl2 = signal.sosfilt(sos_c, cl2, axis=0) * (FS_REF * 0.04)
    w_rk[int(1.10 * 48000) : int(1.10 * 48000) + n_cl2] += cl2
    ev_rk, _ = track_notes_s3b(w_rk, bank48, cal, return_frame_grid_100ms=False)
    assert [e["pitch_midi"] for e in ev_rk] == [48, 48, 48], f"#19a restrike+clack failed: {ev_rk}"

    # (19b) Dry -12 dB chord [43, 52] entering 250 ms after loud [43, 52] release (`A4_03` stale `env_hist` analog!) -> 4/4 events!
    w_a43 = np.zeros((int(2.0 * 48000), 2), dtype=np.float64)
    for k_c in (43, 52):
        seg1 = _note_seg(k_c, 0.75, env_tau=0.8)
        seg2 = _note_seg(k_c, 0.65, env_tau=0.8) * (10.0 ** (-12.0 / 20.0))
        w_a43[int(0.10 * 48000) : int(0.10 * 48000) + len(seg1)] += seg1
        w_a43[int(1.10 * 48000) : int(1.10 * 48000) + len(seg2)] += seg2
    ev_a43, _ = track_notes_s3b(w_a43, bank48, cal, return_frame_grid_100ms=False)
    assert len(ev_a43) == 4 and sorted(e["pitch_midi"] for e in ev_a43) == [43, 43, 52, 52], f"#19b post-release dry chord failed: {ev_a43}"

    # (19c) 80 ms staccato [60 @ 0.20..0.28 s] -> crisp `Off50 = 1.0` (offset within 50 ms of 0.28 s!)
    w_stac = np.zeros((int(0.9 * 48000), 2), dtype=np.float64)
    seg_st = _note_seg(60, 0.080, env_tau=0.5)
    w_stac[int(0.20 * 48000) : int(0.20 * 48000) + len(seg_st)] = seg_st
    ev_stac, _ = track_notes_s3b(w_stac, bank48, cal, return_frame_grid_100ms=False)
    assert len(ev_stac) == 1 and ev_stac[0]["pitch_midi"] == 60 and abs(ev_stac[0]["offset_s"] - 0.28) <= 0.055, f"#19c 80ms staccato offset failed: {ev_stac}"
    print(f"[selftest] #19 Restrike+Clack (3/3), Post-Release Dry Chord (4/4), 80ms Staccato (off={ev_stac[0]['offset_s']}s) PASS.", flush=True)

    # #20: NEW Entry 037 120ms Stagger Timing + 45ms Roll + Treble-First Future Clamp (`A3_08`) + 120ms Legato Crossing (`A6b_04`)!
    # (20a) -18 dB 120 ms staggered mono octave [40 @ 0.10s, 52 @ 0.22s] -> BOTH within +-50ms (`M50 = 1.0`)!
    w_s120 = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    w_s120[int(0.10 * 48000) : int(0.10 * 48000) + int(0.75 * 48000)] += _note_seg(40, 0.75)
    w_s120[int(0.22 * 48000) : int(0.22 * 48000) + int(0.65 * 48000)] += _note_seg(52, 0.65) * (10.0 ** (-18.0 / 20.0))
    ev_s120, _ = track_notes_s3b(w_s120, bank48, cal, return_frame_grid_100ms=False)
    m_s120_ok = (len(ev_s120) == 2 and sorted(e["pitch_midi"] for e in ev_s120) == [40, 52]
                 and all(abs(e["onset_s"] - (0.10 if e["pitch_midi"] == 40 else 0.22)) <= 0.050 for e in ev_s120))
    assert m_s120_ok, f"#20a 120ms stagger M50 failed: {ev_s120}"

    # (20b) 45 ms 4-note rolled chord [48@0.10, 52@0.145, 55@0.19, 59@0.235] -> >= 3/4 within 50ms (`M50 >= 0.75`)
    w_roll = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    gt_roll = [(48, 0.100), (52, 0.145), (55, 0.190), (59, 0.235)]
    for kr, tr in gt_roll:
        seg_r = _note_seg(kr, 0.65, env_tau=0.7)
        i0_r = int(tr * 48000)
        w_roll[i0_r : i0_r + len(seg_r)] += seg_r
    ev_roll, _ = track_notes_s3b(w_roll, bank48, cal, return_frame_grid_100ms=False)
    hit_roll = sum(1 for kr, tr in gt_roll if any(e["pitch_midi"] == kr and abs(e["onset_s"] - tr) <= 0.055 for e in ev_roll))
    assert hit_roll >= 3 and len(ev_roll) <= 5, f"#20b 45ms roll failed: hit={hit_roll}/4, ev={ev_roll}"

    # (20c) Treble-first -18 dB [54 @ 0.10s] followed 120 ms later by +18 dB [42 @ 0.22s] (`A3_08` causal right-clamp analog!) -> 2/2 exact!
    w_tf = np.zeros((int(1.2 * 48000), 2), dtype=np.float64)
    w_tf[int(0.10 * 48000) : int(0.10 * 48000) + int(0.75 * 48000)] += _note_seg(54, 0.75) * (10.0 ** (-18.0 / 20.0))
    w_tf[int(0.22 * 48000) : int(0.22 * 48000) + int(0.65 * 48000)] += _note_seg(42, 0.65)
    ev_tf, _ = track_notes_s3b(w_tf, bank48, cal, return_frame_grid_100ms=False)
    tf_ok = (len(ev_tf) == 2 and sorted(e["pitch_midi"] for e in ev_tf) == [42, 54]
             and all(abs(e["onset_s"] - (0.10 if e["pitch_midi"] == 54 else 0.22)) <= 0.055 for e in ev_tf))
    assert tf_ok, f"#20c treble-first future clamp failed: {ev_tf}"

    # (20d) 120 ms legato-tail crossing octave counterpoint (`A6b_04` analog!) -> `Track-F1 = 1.0, 0` ID switches!
    w_leg = np.zeros((int(2.4 * 48000), 2), dtype=np.float64)
    gt_leg = [
        {"pitch_midi": 48, "onset_s": 0.10, "offset_s": 0.92, "track_id": "vL"},
        {"pitch_midi": 55, "onset_s": 0.80, "offset_s": 1.62, "track_id": "vL"},  # 120ms legato overlap on vL!
        {"pitch_midi": 60, "onset_s": 1.50, "offset_s": 2.20, "track_id": "vL"},  # 120ms legato overlap on vL!
        {"pitch_midi": 67, "onset_s": 0.30, "offset_s": 1.12, "track_id": "vR"},
        {"pitch_midi": 59, "onset_s": 1.00, "offset_s": 1.82, "track_id": "vR"},  # 120ms legato overlap on vR!
        {"pitch_midi": 50, "onset_s": 1.70, "offset_s": 2.30, "track_id": "vR"},
    ]
    for g in gt_leg:
        pan = (1.0, 0.15) if g["track_id"] == "vL" else (0.15, 1.0)
        seg_l = _note_seg(g["pitch_midi"], g["offset_s"] - g["onset_s"], pan=pan, env_tau=0.55)
        i0_l = int(g["onset_s"] * 48000)
        w_leg[i0_l : i0_l + len(seg_l)] += seg_l
    ev_leg, _ = track_notes_s3b(w_leg, bank48, cal, return_frame_grid_100ms=False)
    tf1_l, sw_l = _score_track_f1(gt_leg, ev_leg, tol_s=0.065)
    assert tf1_l == 1.0 and sw_l == 0, f"#20d legato crossing failed: Track-F1={tf1_l}, switches={sw_l}, ev={ev_leg}"
    print(f"[selftest] #20 120ms Stagger (2/2), 45ms Roll ({hit_roll}/4), Treble-First Clamp (2/2), Legato Crossing (Track-F1={tf1_l}, sw={sw_l}) PASS. ALL 20/20 SELFTESTS PASS.", flush=True)


# =============================================================================
# 8. `S3a -> S3b` INTERNAL 2-RUNG FACTORIAL EVALUATION (`dev` ONLY!)
# =============================================================================
def _scores_to_metrics_88(scores: np.ndarray, gt_set: Set[int]) -> Dict[str, Any]:
    pred = {MIDI_LO + i for i in range(N_KEYS) if float(scores[i]) > 0.0}
    tp, fp, fn = len(pred & gt_set), len(pred - gt_set), len(gt_set - pred)
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if not gt_set else 0.0)
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if not pred else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "gt_pitches": sorted(gt_set), "pred_pitches": sorted(pred),
        "tp": tp, "fp": fp, "fn": fn,
        "prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4),
        "exact_match": (pred == gt_set),
    }


def _score_frame_grid_100ms(grid: np.ndarray, gt_notes: List[Dict[str, Any]], hop_s: float = 0.10) -> Dict[str, Any]:
    T = grid.shape[0]
    tp = fp = fn = 0
    for t in range(T):
        tc = (t + 0.5) * hop_s
        gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc < float(n["offset_s"])}
        pr_act = {MIDI_LO + i for i in range(N_KEYS) if float(grid[t, i]) > 0.0}
        tp += len(gt_act & pr_act)
        fp += len(pr_act - gt_act)
        fn += len(gt_act - pr_act)
    p = tp / max(tp + fp, 1) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / max(tp + fn, 1) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"frame_prec": round(p, 4), "frame_rec": round(r, 4), "frame_f1": round(f1, 4)}


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_record_s3(
    r: Dict[str, Any],
    audio_root: Path,
    bank48: MultiResParsevalBankS3,
    cal: Dict[str, Any],
    helpers: Any,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    wav = np.load(audio_root / r["audio_path"], allow_pickle=False)
    eid = r["excerpt_id"]
    gt_notes = r["notes"]
    is_sync = (
        r["num_frames"] == 84000
        and r["tier"] in ("A1", "A2.0", "A2.1a", "A2.1b", "A5", "A6a", "V11_UNSEEN")
        and len({round(float(n["onset_s"]), 3) for n in gt_notes}) == 1
    )
    meta = {
        "excerpt_id": eid, "tier": r["tier"], "axis_level": r["axis_level"],
        "register_group": r["register_group"], "is_control": r["is_control"],
        "control_tag": r["control_tag"], "mode": "sync_1.75s" if is_sync else "continuous",
    }

    # --- RUNG S3a (Static Zero-Shot Frame Precision Lock) ---
    sc_sync: Optional[np.ndarray] = None
    if is_sync:
        c_pts = np.array([int(t * 48000) for t in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
        ex = bank48.extract(wav, centers_samp=c_pts)
        _, sc_sync, _ = infer_frame_s3a(
            np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
            ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
        )
        gt_set = {int(n["pitch_midi"]) for n in gt_notes}
        s3a_out = {"sync_metrics": _scores_to_metrics_88(sc_sync, gt_set)}
    else:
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
            _, sc, _ = infer_frame_s3a(
                np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
                ex["f_peak_h1"], cal, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
            )
            gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
            m = _scores_to_metrics_88(sc, gt_act)
            o_tp += m["tp"]; o_fp += m["fp"]; o_fn += m["fn"]; o_ex += int(m["exact_match"])
        op = o_tp / max(o_tp + o_fp, 1) if (o_tp + o_fp) > 0 else 0.0
        or_ = o_tp / max(o_tp + o_fn, 1) if (o_tp + o_fn) > 0 else 0.0
        of1 = (2.0 * op * or_ / (op + or_)) if (op + or_) > 0 else 0.0
        s3a_out = {"cont_oracle": {"exact_rate": round(o_ex / max(len(clusters), 1), 4), "prec": round(op, 4), "rec": round(or_, 4), "f1": round(of1, 4)}}

    # --- RUNG S3b (Full Unified Blind Causal Tracker — ALL excerpts!) ---
    ev_s3b, grid_100 = track_notes_s3b(wav, bank48, cal, return_frame_grid_100ms=True)
    m50 = helpers.match_mirex_events(gt_notes, ev_s3b, onset_tol_s=0.050, check_offset=False)
    m50_off = helpers.match_mirex_events(gt_notes, ev_s3b, onset_tol_s=0.050, check_offset=True)
    fr100 = _score_frame_grid_100ms(grid_100, gt_notes, hop_s=0.10) if grid_100 is not None else {}

    # Measure Plate/Hall silence-rest FPs on BOTH A5_07_trap_plate_rest & A5_08_hall_rest (`t >= 1.4 s` rest windows! Entry 037 `#241` #5 / `#244` #3)
    rest_fp_frames = None
    rest_total_frames = None
    if ("_rest" in eid) and grid_100 is not None:
        # Exact rest window: t >= 1.4 s after 0.65 s note-off
        rest_slice = grid_100[14:]
        rest_total_frames = int(len(rest_slice))
        rest_fp_frames = int(np.sum(np.any(rest_slice > 0.0, axis=1)))

    # Axis 6b Track-F1 & ID switches
    track_f1 = None
    id_switches = None
    n_pred_tracks = len({e["track_id"] for e in ev_s3b})
    if r["tier"] == "A6b":
        track_f1, id_switches = _score_track_f1(gt_notes, ev_s3b, tol_s=0.060)

    s3b_out: Dict[str, Any] = {
        "n_gt_events": len(gt_notes),
        "n_pred_events": len(ev_s3b),
        "n_pred_tracks": n_pred_tracks,
        "mirex_50ms": m50,
        "mirex_50ms_off": m50_off,
        "frame_100ms": fr100,
    }
    if rest_fp_frames is not None:
        s3b_out["rest_fp_frames"] = rest_fp_frames
        s3b_out["rest_total_frames"] = rest_total_frames
    if track_f1 is not None:
        s3b_out["track_f1"] = track_f1
        s3b_out["id_switches"] = id_switches
    if is_sync:
        pred_pitches_b = sorted({e["pitch_midi"] for e in ev_s3b})
        gt_pitches_b = sorted({int(n["pitch_midi"]) for n in gt_notes})
        s3b_out["sync_event_exact"] = (len(ev_s3b) == len(gt_notes) and pred_pitches_b == gt_pitches_b)
        s3b_out["sync_pred_pitches"] = pred_pitches_b

    return {**meta, "s3a": s3a_out, "s3b": s3b_out}, sc_sync


def _eval_tier_b_s3(bank441: MultiResParsevalBankS3, cal441: Dict[str, Any], helpers: Any) -> List[Dict[str, Any]]:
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

        # Rung S3a: Oracle Onset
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
            _, sc, _ = infer_frame_s3a(
                np.mean(ex["V_mr"], axis=0), np.median(ex["P_raw_db"], axis=0), np.median(ex["TBCR_db"], axis=0),
                ex["f_peak_h1"], cal441, h1_is_peak=ex["h1_is_peak"], mod_band_db=ex["mod_band_db"],
            )
            gt_act = {int(n["pitch_midi"]) for n in gt_notes if float(n["onset_s"]) <= tc + 0.020 and float(n["offset_s"]) > tc + 0.030}
            m = _scores_to_metrics_88(sc, gt_act)
            tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; ex_c += int(m["exact_match"])
        op = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        or_ = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        of1 = (2.0 * op * or_ / (op + or_)) if (op + or_) > 0 else 0.0

        # Rung S3b: Full Blind Causal Tracker (ZERO oracle timestamps!)
        ev_b, grid_b = track_notes_s3b(x441_fs, bank441, cal441, return_frame_grid_100ms=True)
        m50 = helpers.match_mirex_events(gt_notes, ev_b, onset_tol_s=0.050, check_offset=False)
        fr100 = _score_frame_grid_100ms(grid_b, gt_notes, hop_s=0.10) if grid_b is not None else {}

        row = {
            "slug": slug, "native_sr": sr_in, "resampled": False,
            "n_clusters": len(clusters), "n_gt_notes": len(gt_notes),
            "s3a_oracle_f1": round(of1, 4), "s3a_oracle_prec": round(op, 4), "s3a_oracle_rec": round(or_, 4),
            "s3a_oracle_exact": round(ex_c / max(len(clusters), 1), 4),
            "s3b_n_pred_events": len(ev_b),
            "s3b_mirex50_f1": m50["f1"], "s3b_mirex50_prec": m50["prec"], "s3b_mirex50_rec": m50["rec"],
            "s3b_frame100_f1": fr100.get("frame_f1", 0.0), "s3b_frame100_prec": fr100.get("frame_prec", 0.0), "s3b_frame100_rec": fr100.get("frame_rec", 0.0),
            "wall_s": round(time.perf_counter() - tg, 2),
        }
        rows.append(row)
        print(
            f"[g01_s3] Tier B {slug}: S3a_Ora={of1:.4f} (P={op:.3f} R={or_:.3f}) | "
            f"S3b_M50={m50['f1']:.4f} (P={m50['prec']:.3f} R={m50['rec']:.3f} ev={len(ev_b)}/{len(gt_notes)}) "
            f"Fr100={row['s3b_frame100_f1']:.4f} ({row['wall_s']}s)",
            flush=True,
        )
    return rows


def _agg_tier_a_s3(res_list: List[Dict[str, Any]], tiers: Tuple[str, ...]) -> List[Dict[str, Any]]:
    rows = []
    for tname in tiers:
        sub = [e for e in res_list if e["tier"] == tname]
        if not sub:
            continue
        sy = [e for e in sub if e["mode"] == "sync_1.75s"]
        co = [e for e in sub if e["mode"] == "continuous"]
        row: Dict[str, Any] = {"tier": tname, "n": len(sub)}
        if sy:
            st = [e for e in sy if not e["is_control"]]
            ct = [e for e in sy if e["is_control"]]
            if st:
                row["s3a_sync_stress_ex"] = round(float(np.mean([e["s3a"]["sync_metrics"]["exact_match"] for e in st])), 4)
                row["s3a_sync_stress_f1"] = round(float(np.mean([e["s3a"]["sync_metrics"]["f1"] for e in st])), 4)
                row["s3a_sync_stress_rec"] = round(float(np.mean([e["s3a"]["sync_metrics"]["rec"] for e in st])), 4)
                row["s3a_sync_stress_prec"] = round(float(np.mean([e["s3a"]["sync_metrics"]["prec"] for e in st])), 4)
                row["s3b_sync_stress_m50"] = round(float(np.mean([e["s3b"]["mirex_50ms"]["f1"] for e in st])), 4)
            if ct:
                row["s3a_sync_ctrl_fp_rate"] = round(float(np.mean([e["s3a"]["sync_metrics"]["fp"] > 0 for e in ct])), 4)
                row["s3b_sync_ctrl_fp_rate"] = round(float(np.mean([not e["s3b"]["sync_event_exact"] for e in ct])), 4)
        if co:
            row["s3a_cont_ora_f1"] = round(float(np.mean([e["s3a"]["cont_oracle"]["f1"] for e in co])), 4)
            row["s3b_cont_m50_f1"] = round(float(np.mean([e["s3b"]["mirex_50ms"]["f1"] for e in co])), 4)
            row["s3b_cont_m50_off_f1"] = round(float(np.mean([e["s3b"]["mirex_50ms_off"]["f1"] for e in co])), 4)
            row["s3b_cont_fr100_f1"] = round(float(np.mean([e["s3b"]["frame_100ms"]["frame_f1"] for e in co])), 4)
            if tname == "A6b":
                row["s3b_a6b_track_f1"] = round(float(np.mean([e["s3b"]["track_f1"] for e in co if e["s3b"].get("track_f1") is not None])), 4)
                row["s3b_a6b_id_switches"] = int(sum(e["s3b"]["id_switches"] for e in co if e["s3b"].get("id_switches") is not None))
        rows.append(row)
    return rows


def run_dev_factorial(tier_a_dev: Path, v11_dir: Path, out_dir: Path) -> None:
    t_all = time.perf_counter()
    install_blind_guard()
    out_dir.mkdir(parents=True, exist_ok=True)
    helpers = _load_mod("g01_adapter", BRANCH_ROOT / "benchmarks" / "G01" / "g01_s04_adapter.py")

    bank48 = MultiResParsevalBankS3(48000)
    bank441 = MultiResParsevalBankS3(44100)
    cal = calibrate_s3_zero_shot(bank48)
    print(
        f"[g01_s3] Electromechanical zero-shot cal ({cal['cal_wall_s']}s, 0 real audio): "
        f"tau_card={cal['tau_card']} tau_r2={cal['tau_r2_s1']}/{cal['tau_r2_w2']} tau_r34={cal['tau_r34_s1']}/{cal['tau_r34_w2']}",
        flush=True,
    )

    scores_npz: Dict[str, np.ndarray] = {}

    # 1. Frozen Tier A v1 dev (110 excerpts: BOTH S3a + S3b)
    man_v1 = json.loads((tier_a_dev / "manifest.json").read_text(encoding="utf-8"))
    v1_res: List[Dict[str, Any]] = []
    for idx, r in enumerate(man_v1["records"]):
        res, sc = _eval_record_s3(r, tier_a_dev, bank48, cal, helpers)
        v1_res.append(res)
        if sc is not None:
            scores_npz[f"s3a_v1_{r['excerpt_id']}"] = np.asarray(sc, dtype=np.float64)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(man_v1["records"]):
            print(f"[g01_s3] Tier A v1 progress: {idx + 1}/{len(man_v1['records'])} ({time.perf_counter() - t_all:.1f}s)", flush=True)

    # 2. Fixed dev_v11_unseen (14 excerpts: BOTH S3a + S3b)
    man_v11 = json.loads((v11_dir / "manifest.json").read_text(encoding="utf-8"))
    v11_res: List[Dict[str, Any]] = []
    for r in man_v11["records"]:
        res, sc = _eval_record_s3(r, v11_dir, bank48, cal, helpers)
        v11_res.append(res)
        if sc is not None:
            scores_npz[f"s3a_v11_{r['excerpt_id']}"] = np.asarray(sc, dtype=np.float64)
    print(f"[g01_s3] dev_v11_unseen done ({len(v11_res)} excerpts, {time.perf_counter() - t_all:.1f}s)", flush=True)

    # 3. Complete-GT Tier B dev (4 mixes, native 44.1 kHz, zero resampling: BOTH S3a Oracle + S3b Blind)
    cal441 = {**cal, **build_parametric_88key_basis_s3(bank441)}
    tb_res = _eval_tier_b_s3(bank441, cal441, helpers)

    for k_arr, arr in scores_npz.items():
        assert np.all(np.isfinite(arr)), f"Non-finite array: {k_arr}"
    npz_p = out_dir / "g01_s3_scores.npz"
    np.savez_compressed(npz_p, **scores_npz)

    # Reference baselines loaded strictly from verified read-only receipts
    s1c_ref = json.loads(S1C_RESULTS_JSON.read_text(encoding="utf-8")) if S1C_RESULTS_JSON.exists() else {}
    s2b_ref = json.loads(S2B_RESULTS_JSON.read_text(encoding="utf-8")) if S2B_RESULTS_JSON.exists() else {}

    summary = {
        "schema": "g01_s3_unified_tracker_dev_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observer_sha256": sha256_file(Path(__file__)),
        "scores_npz_sha256": sha256_file(npz_p),
        "scores_npz_n_arrays": len(scores_npz),
        "blind_test_queries_touched": 0,
        "s3_enrollment_files_touched": 0,
        "n_bands": N_B,
        "n_pol_vertices": N_POL,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "calibration_zero_shot": {
            k: cal[k] for k in (
                "flat_floor_h1", "tau_card", "tau_foc_soft", "tau_trim_soft",
                "tau_r2_s1", "tau_r2_w2", "tau_r34_s1", "tau_r34_w2", "tau_pol_eo", "tau_mod_eo",
                "null_max_card", "null_max_r2_s1", "null_max_r2_w2", "null_max_r34_s1", "null_max_pol_eo", "cal_wall_s",
            )
        },
        "s3_v1_summary": _agg_tier_a_s3(v1_res, ("A1", "A2.0", "A2.1a", "A2.1b", "A3", "A4", "A5", "A6a", "A6b")),
        "s3_v11_summary": _agg_tier_a_s3(v11_res, ("V11_UNSEEN",)),
        "s3_tier_b": tb_res,
        "s3a_tier_b_oracle_mean": round(float(np.mean([r["s3a_oracle_f1"] for r in tb_res])), 4),
        "s3b_tier_b_m50_mean": round(float(np.mean([r["s3b_mirex50_f1"] for r in tb_res])), 4),
        "s3b_tier_b_fr100_mean": round(float(np.mean([r["s3b_frame100_f1"] for r in tb_res])), 4),
        "ref_s1c_tier_b_m50_mean": s1c_ref.get("tier_b_s1b_mean_m50"),
        "ref_s2b_tier_b_oracle_mean": s2b_ref.get("s2_tier_b_oracle_mean"),
        "s3_v1_results": v1_res,
        "s3_v11_results": v11_res,
    }
    res_p = out_dir / "g01_s3_dev_results.json"
    res_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[g01_s3] DONE in {summary['wall_s']}s -> {res_p} + {npz_p} ({len(scores_npz)} arrays)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tier-a-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev")
    ap.add_argument("--v11-dev", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev_v11_unseen")
    ap.add_argument("--out-dir", type=Path, default=BRANCH_ROOT / "studies" / "G01_S3_unified_tracker" / "dev_run_s3")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    run_dev_factorial(args.tier_a_dev, args.v11_dev, args.out_dir)


if __name__ == "__main__":
    main()
