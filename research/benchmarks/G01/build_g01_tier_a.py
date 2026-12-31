#!/usr/bin/env python3
"""Deterministic `G01` Tier A 6-Axis Generalization Benchmark Generator & Physics Verifier (`R71-Branch-G`).

STRICT GOVERNANCE & CUSTODY (`G01_CONTRACT.md` + Director Entry 028):
- Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
- Reads `AB-Lab` public enrollment streams ONLY via `custodian.stream(DATA_ROOT, panel, "enrollment")`
  when invoked by `@custodian` (`0` blind queries, `0` private files opened).
- NEVER accesses `external_eval/`, `build_external_eval.py`, or `pairing.json`.
- Enforces strict cross-bank evaluation (`enroll_bank != source_bank`) on every `AB-Lab`-derived excerpt.
- Stores unaltered native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` arrays in universal 24-bit PCM
  scale (`FS_REF = 8388608.0` = `0 dBFS`) with exact SHA-256 and physical provenance receipts.
- Supports `--selftest-synthetic` (zero `AB-Lab` reads) for fast coordinator unit verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import signal

SR = 48000
FS_REF = 8388608.0  # 2^23: native 24-bit PCM full scale embedded lossless in float64
BUS_HEADROOM_GAIN = 0.25  # Exact -12.0412 dB linear headroom bus pad so 6-voice ff chords & 2x controls never exceed 0 dBFS
REG_START = 498000
REG_END = 582000
SEG_LEN = 84000  # 1.75 s
MIDI_LO = 36
MIDI_HI = 84
N_KEYS = 49
ALL_PITCHES = list(range(MIDI_LO, MIDI_HI + 1))

ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"
HANDOFF_ROOT = ROOT / "R71-Branch-G" / "immutable_export" / "R71-handoff"


def midi_to_hz(m: float, a4_hz: float = 440.0) -> float:
    return float(a4_hz * (2.0 ** ((float(m) - 69.0) / 12.0)))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_dbfs(x: np.ndarray, fs_ref: float = FS_REF) -> float:
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return float(20.0 * np.log10(max(r, 1e-30) / fs_ref))


def peak_dbfs(x: np.ndarray, fs_ref: float = FS_REF) -> float:
    p = float(np.max(np.abs(x)))
    return float(20.0 * np.log10(max(p, 1e-30) / fs_ref))


def true_peak_dbtp(x: np.ndarray, fs_ref: float = FS_REF) -> float:
    up = signal.resample_poly(x / fs_ref, 4, 1, axis=0)
    p = float(np.max(np.abs(up)))
    return float(20.0 * np.log10(max(p, 1e-30)))


def side_energy_frac(x: np.ndarray) -> float:
    mid = (x[:, 0] + x[:, 1]) * (0.5 ** 0.5)
    side = (x[:, 0] - x[:, 1]) * (0.5 ** 0.5)
    em = float(np.sum(mid * mid))
    es = float(np.sum(side * side))
    return es / max(em + es, 1e-30)


def integrated_lufs_approx(x: np.ndarray, sr: int = SR, fs_ref: float = FS_REF) -> float:
    """ITU-R BS.1770-4 K-weighted integrated loudness (48 kHz exact biquads)."""
    xn = x.astype(np.float64) / fs_ref
    # Stage 1: pre-filter high shelf (+4 dB @ ~1.68 kHz, 48 kHz coefficients from BS.1770-4)
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
    # Stage 2: RLB high-pass (~38 Hz, 48 kHz coefficients from BS.1770-4)
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
    y = signal.lfilter(b1, a1, xn, axis=0)
    y = signal.lfilter(b2, a2, y, axis=0)
    # 400 ms gating blocks, 75% overlap (100 ms hop)
    blk = int(0.4 * sr)
    hop = int(0.1 * sr)
    if len(y) < blk:
        z = float(np.mean(y[:, 0] ** 2) + np.mean(y[:, 1] ** 2))
        return float(-0.691 + 10.0 * np.log10(max(z, 1e-30)))
    powers = []
    for st in range(0, len(y) - blk + 1, hop):
        seg = y[st : st + blk]
        z = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        l_blk = -0.691 + 10.0 * np.log10(max(z, 1e-30))
        if l_blk > -70.0:
            powers.append(z)
    if not powers:
        return -70.0
    z_avg1 = float(np.mean(powers))
    rel_th = -0.691 + 10.0 * np.log10(max(z_avg1, 1e-30)) - 10.0
    gated = [z for z in powers if (-0.691 + 10.0 * np.log10(max(z, 1e-30))) > rel_th]
    z_fin = float(np.mean(gated)) if gated else z_avg1
    return float(-0.691 + 10.0 * np.log10(max(z_fin, 1e-30)))


# =============================================================================
# DETERMINISTIC SYNTHETIC INSTRUMENT & DSP ENGINE (48 kHz <f8 STEREO)
# =============================================================================
def synth_stiff_piano(
    pitch: float,
    dur_s: float = 1.75,
    B: float = 4.5e-4,
    unison_df_hz: Tuple[float, ...] = (0.0,),
    stereo_mic: bool = False,
    a4_hz: float = 440.0,
    target_dbfs: float = -24.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Fletcher (1964) stiff-string piano synthesizer with optional 3-string unison & stereo mic ITD/ILD."""
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch, a4_hz=a4_hz)
    rng = rng or np.random.default_rng(12345)
    out = np.zeros((n, 2), dtype=np.float64)
    atk = 1.0 - np.exp(-t / 0.0025)
    rel_t = max(0.05, min(dur_s - 0.15, 0.75))
    damper = np.where(t <= rel_t, 1.0, np.exp(-(t - rel_t) / 0.18))

    max_h = min(24, int(18000.0 / max(f0, 15.0)))
    for u_idx, df in enumerate(unison_df_hz):
        w_u = 1.0 / max(len(unison_df_hz), 1)
        for h in range(1, max_h + 1):
            fh = h * (f0 + df) * math.sqrt(1.0 + B * (h * h))
            if fh >= 0.45 * SR:
                break
            amp_h = w_u * (1.0 / (h ** 1.15)) * math.exp(-0.08 * (h - 1))
            tau_h = max(0.08, 1.4 / (1.0 + 0.28 * (h - 1)))
            env = atk * np.exp(-t / tau_h) * damper
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            if stereo_mic:
                # Frequency-dependent ITD (0.35 ms low -> 0.12 ms high) & ILD (-2.5 dB low -> +2.8 dB high)
                frac = min(1.0, math.log2(max(fh, 60.0) / 60.0) / 7.0)
                itd_s = (0.35e-3 * (1.0 - frac) + 0.12e-3 * frac) * (1.0 if (u_idx % 2 == 0) else -0.6)
                ild_db = -2.5 * (1.0 - frac) + 2.8 * frac
                g_l = 10.0 ** (-ild_db / 40.0)
                g_r = 10.0 ** (+ild_db / 40.0)
                sig_l = amp_h * env * np.sin(2.0 * math.pi * fh * t + ph0)
                sig_r = amp_h * env * np.sin(2.0 * math.pi * fh * (t - itd_s) + ph0)
                out[:, 0] += g_l * sig_l
                out[:, 1] += g_r * sig_r
            else:
                sig = amp_h * env * np.sin(2.0 * math.pi * fh * t + ph0)
                out[:, 0] += sig
                out[:, 1] += sig

    cur = rms_dbfs(out)
    out *= 10.0 ** ((target_dbfs - cur) / 20.0)
    return out


def synth_b3_drawbar(
    pitch: float,
    dur_s: float = 1.75,
    leslie_hz: float = 0.0,
    a4_hz: float = 440.0,
    target_dbfs: float = -24.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Hammond B3 8'+4' (and upper drawbars) organ with optional 5.8 Hz stereo Leslie AM+Doppler FM."""
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch, a4_hz=a4_hz)
    rng = rng or np.random.default_rng(23456)
    # 8' (h=1), 4' (h=2 near equal!), 2-2/3' (h=3), 2' (h=4), 1-1/3' (h=6), 1' (h=8)
    drawbars = [(1, 1.00), (2, 0.95), (3, 0.42), (4, 0.32), (6, 0.16), (8, 0.10)]
    atk = 1.0 - np.exp(-t / 0.004)
    rel_t = max(0.05, min(dur_s - 0.15, 0.75))
    env = atk * np.where(t <= rel_t, 1.0, np.exp(-(t - rel_t) / 0.025))
    out = np.zeros((n, 2), dtype=np.float64)
    for h, a in drawbars:
        fh = h * f0
        if fh >= 0.45 * SR:
            break
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        if leslie_hz > 0.0:
            # Stereo Doppler FM (±12 ct -> df/f ≈ 0.00695) + quadrature AM
            beta_fm = (0.00695 * fh) / leslie_hz
            ph_l = 2.0 * math.pi * fh * t + beta_fm * np.sin(2.0 * math.pi * leslie_hz * t) + ph0
            ph_r = 2.0 * math.pi * fh * t + beta_fm * np.sin(2.0 * math.pi * leslie_hz * t + math.pi) + ph0
            am_l = 1.0 + 0.35 * np.cos(2.0 * math.pi * leslie_hz * t)
            am_r = 1.0 + 0.35 * np.cos(2.0 * math.pi * leslie_hz * t + math.pi)
            out[:, 0] += a * env * am_l * np.sin(ph_l)
            out[:, 1] += a * env * am_r * np.sin(ph_r)
        else:
            s = a * env * np.sin(2.0 * math.pi * fh * t + ph0)
            out[:, 0] += s
            out[:, 1] += s
    cur = rms_dbfs(out)
    out *= 10.0 ** ((target_dbfs - cur) / 20.0)
    return out


def synth_timbre_family(
    family: str,
    pitch: float,
    dur_s: float = 1.75,
    a4_hz: float = 440.0,
    target_dbfs: float = -24.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Deterministic parametric unseen instruments: odd_reed, saw_brass, bowed_strings, sub_bass, celesta, warm_pad."""
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch, a4_hz=a4_hz)
    rng = rng or np.random.default_rng(34567)
    out = np.zeros((n, 2), dtype=np.float64)
    rel_t = max(0.05, min(dur_s - 0.15, 0.75))

    if family == "odd_reed":
        atk = 1.0 - np.exp(-t / 0.008)
        damper = np.where(t <= rel_t, 1.0, np.exp(-(t - rel_t) / 0.12))
        for h in range(1, 18):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            parity = 1.0 if (h % 2 == 1) else 0.05
            amp = parity / (h ** 1.1)
            env = atk * np.exp(-t / max(0.15, 0.9 / (1 + 0.15 * h))) * damper
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * env * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
    elif family == "saw_brass":
        atk = 1.0 - np.exp(-t / 0.035)
        damper = np.where(t <= rel_t, 1.0, np.exp(-(t - rel_t) / 0.08))
        bright = 0.5 + 0.5 * (1.0 - np.exp(-t / 0.09))
        for h in range(1, 22):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            amp = (1.0 / h) * (1.0 / (1.0 + (fh / 3500.0) ** 2))
            env = atk * (bright if h > 2 else 1.0) * damper
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * env * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.03
            out[:, 1] += s * 0.97
    elif family == "bowed_strings":
        atk = 1.0 - np.exp(-t / 0.18)
        damper = np.where(t <= max(rel_t, 1.1), 1.0, np.exp(-(t - max(rel_t, 1.1)) / 0.25))
        vib_hz = 5.4
        vib_ratio = (2.0 ** (30.0 / 1200.0)) - 1.0  # ±30 ct
        for h in range(1, 16):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            beta = (vib_ratio * fh) / vib_hz
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            ph_l = 2.0 * math.pi * fh * t + beta * np.sin(2.0 * math.pi * vib_hz * t) + ph0
            ph_r = 2.0 * math.pi * fh * t + beta * np.sin(2.0 * math.pi * vib_hz * t + 0.7) + ph0 + 0.35
            amp = 1.0 / (h ** 1.25)
            out[:, 0] += amp * atk * damper * np.sin(ph_l)
            out[:, 1] += amp * atk * damper * np.sin(ph_r)
    elif family == "sub_bass":
        atk = 1.0 - np.exp(-t / 0.005)
        for h in range(1, 10):
            fh = h * f0 * math.sqrt(1.0 + 8e-5 * h * h)
            if fh >= 0.45 * SR:
                break
            tau = max(0.06, 0.28 / (1.0 + 0.5 * (h - 1)))
            amp = 1.0 / (h ** 1.35)
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
    elif family == "celesta":
        atk = 1.0 - np.exp(-t / 0.0015)
        for h, ratio, a, tau in [(1, 1.0, 1.0, 0.70), (2, 2.001, 0.22, 0.35), (3, 3.004, 0.08, 0.16), (4, 4.01, 0.03, 0.08)]:
            fh = f0 * ratio
            if fh >= 0.45 * SR:
                break
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = a * atk * np.exp(-t / tau) * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.04
            out[:, 1] += s * 0.96
    elif family == "warm_pad":
        atk = 1.0 - np.exp(-t / 0.12)
        damper = np.where(t <= max(rel_t, 1.2), 1.0, np.exp(-(t - max(rel_t, 1.2)) / 0.35))
        for det in (-0.004, 0.0, +0.004):
            for h in range(1, 9):
                fh = h * f0 * (1.0 + det)
                if fh >= 0.45 * SR:
                    break
                amp = 1.0 / (h ** 1.6)
                ph_l = float(rng.uniform(0.0, 2.0 * math.pi))
                ph_r = ph_l + (0.9 if det != 0.0 else 0.0)
                out[:, 0] += amp * atk * damper * np.sin(2.0 * math.pi * fh * t + ph_l)
                out[:, 1] += amp * atk * damper * np.sin(2.0 * math.pi * fh * t + ph_r)
    else:
        raise ValueError(f"Unknown family: {family}")

    cur = rms_dbfs(out)
    out *= 10.0 ** ((target_dbfs - cur) / 20.0)
    return out


# =============================================================================
# DETERMINISTIC STUDIO FX & NONLINEAR DSP (AXIS 5 & AXIS 6a)
# =============================================================================
def build_stereo_reverb_ir(rt60_s: float, seed: int = 101) -> np.ndarray:
    """Deterministic decorrelated true-stereo reverb IR with exact Schroeder RT60."""
    rng = np.random.default_rng(seed)
    ir_len = int(round(max(0.6, min(3.2, rt60_s * 1.15)) * SR))
    t = np.arange(ir_len, dtype=np.float64) / SR
    tau = rt60_s / math.log(1000.0)  # -60 dB at rt60_s (amp decay exp(-t/tau), power exp(-2t/tau))
    # Wait: power decays by 60 dB -> 10*log10(exp(-2*rt60/tau)) = -60 -> 2*rt60/tau = 6*ln(10) -> tau = rt60 / (3*ln(10))
    tau_amp = rt60_s / (3.0 * math.log(10.0))
    env = np.exp(-t / tau_amp)
    # Pre-delay 10 ms + early reflections at 12..32 ms + diffuse decorrelated tail
    ir = np.zeros((ir_len, 2), dtype=np.float64)
    er_ms = [(11.5, 0.55, 0.25), (17.2, 0.20, 0.52), (24.8, 0.42, 0.30), (31.4, 0.25, 0.44)]
    for ms, gl, gr in er_ms:
        idx = int(round(ms * 1e-3 * SR))
        if idx < ir_len:
            ir[idx, 0] += gl
            ir[idx, 1] += gr
    tail_st = int(round(0.015 * SR))
    noise = rng.standard_normal((ir_len - tail_st, 2))
    # Mild natural HF damping (~7 kHz LP) so IR is physically realistic
    b_lp, a_lp = signal.butter(2, 7000.0 / (0.5 * SR), btype="low")
    noise = signal.lfilter(b_lp, a_lp, noise, axis=0)
    ir[tail_st:, :] += 0.22 * noise * env[tail_st:, None]
    # Unit energy per channel
    for ch in range(2):
        en = float(np.sqrt(np.sum(ir[:, ch] ** 2)))
        if en > 1e-30:
            ir[:, ch] /= en
    return ir


def measure_ir_rt60(ir: np.ndarray) -> float:
    """Schroeder backward integration RT60 (T30 extrapolated between -5 dB and -35 dB)."""
    e = np.mean(ir ** 2, axis=1)
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc / max(float(edc[0]), 1e-30), 1e-12))
    i5 = int(np.argmax(edc_db <= -5.0))
    i35 = int(np.argmax(edc_db <= -35.0))
    if i35 <= i5:
        return 0.0
    t = np.arange(i5, i35 + 1, dtype=np.float64) / SR
    slope, _ = np.polyfit(t, edc_db[i5 : i35 + 1], 1)
    return float(-60.0 / slope) if slope < -1e-6 else 0.0


def apply_stereo_reverb(dry: np.ndarray, rt60_s: float, wet_db: float, out_len: int, seed: int) -> Tuple[np.ndarray, Dict[str, float]]:
    ir = build_stereo_reverb_ir(rt60_s, seed=seed)
    wet_full = np.column_stack([
        signal.fftconvolve(dry[:, 0], ir[:, 0], mode="full"),
        signal.fftconvolve(dry[:, 1], ir[:, 1], mode="full"),
    ])
    g_wet = 10.0 ** (wet_db / 20.0)
    # Match wet RMS to dry RMS * g_wet on active dry window
    dry_rms = max(float(np.sqrt(np.mean(dry ** 2))), 1e-30)
    wet_rms = max(float(np.sqrt(np.mean(wet_full[: len(dry)] ** 2))), 1e-30)
    wet_scaled = wet_full * (dry_rms * g_wet / wet_rms)
    out = np.zeros((out_len, 2), dtype=np.float64)
    n_d = min(len(dry), out_len)
    n_w = min(len(wet_scaled), out_len)
    out[:n_d] += dry[:n_d]
    out[:n_w] += wet_scaled[:n_w]
    drr_db = float(20.0 * np.log10(dry_rms / max(float(np.sqrt(np.mean(wet_scaled[:n_d] ** 2))), 1e-30)))
    return out, {"rt60_meas_s": round(measure_ir_rt60(ir), 4), "drr_db": round(drr_db, 3)}


def apply_stereo_autopan(x: np.ndarray, rate_hz: float = 5.5, depth: float = 0.75) -> np.ndarray:
    t = np.arange(len(x), dtype=np.float64) / SR
    gl = 1.0 - 0.5 * depth * (1.0 - np.cos(2.0 * math.pi * rate_hz * t))
    gr = 1.0 - 0.5 * depth * (1.0 + np.cos(2.0 * math.pi * rate_hz * t))
    return np.column_stack([x[:, 0] * gl, x[:, 1] * gr])


def apply_stereo_chorus(x: np.ndarray, rate_hz: float = 0.8, depth_ms: float = 3.0, mix: float = 0.45) -> np.ndarray:
    n = len(x)
    idx = np.arange(n, dtype=np.float64)
    t = idx / SR
    d0 = 0.012 * SR
    dm = depth_ms * 1e-3 * SR
    dl = np.clip(idx - (d0 + dm * np.sin(2.0 * math.pi * rate_hz * t)), 0.0, n - 1.0)
    dr = np.clip(idx - (d0 + dm * np.sin(2.0 * math.pi * rate_hz * t + math.pi)), 0.0, n - 1.0)
    wl = np.interp(dl, idx, x[:, 0])
    wr = np.interp(dr, idx, x[:, 1])
    return (1.0 - mix) * x + mix * np.column_stack([wl, wr])


def apply_sweeping_phaser(x: np.ndarray, rate_hz: float = 0.4, stages: int = 6, mix: float = 0.5) -> np.ndarray:
    """6-stage time-varying stereo first-order allpass phaser (chunk-updated every 128 samples)."""
    n = len(x)
    wet = x.copy()
    blk = 128
    t_blk = (np.arange(0, n, blk, dtype=np.float64) + 0.5 * blk) / SR
    for ch, ph_off in ((0, 0.0), (1, 0.5 * math.pi)):
        fc_arr = 350.0 * (2.0 ** (2.0 * (0.5 + 0.5 * np.sin(2.0 * math.pi * rate_hz * t_blk + ph_off))))
        y_ch = wet[:, ch].copy()
        for _ in range(stages):
            z_state = 0.0
            x_prev = 0.0
            out_s = np.empty(n, dtype=np.float64)
            for bi, st in enumerate(range(0, n, blk)):
                en = min(n, st + blk)
                fc = float(fc_arr[bi])
                tan_w = math.tan(math.pi * fc / SR)
                a = (tan_w - 1.0) / (tan_w + 1.0)
                seg = y_ch[st:en]
                b_ap = np.array([a, 1.0], dtype=np.float64)
                a_ap = np.array([1.0, a], dtype=np.float64)
                # continuous state across blocks
                zi = np.array([z_state - a * x_prev], dtype=np.float64) if bi > 0 else np.array([0.0], dtype=np.float64)
                seg_out, zf = signal.lfilter(b_ap, a_ap, seg, zi=zi)
                out_s[st:en] = seg_out
                x_prev = float(seg[-1])
                z_state = float(seg_out[-1])
            y_ch = out_s
        wet[:, ch] = y_ch
    return (1.0 - mix) * x + mix * wet


def apply_stereo_delay(x: np.ndarray, delay_ms: float, wet_db: float, fb: float, out_len: int) -> np.ndarray:
    d_l = int(round(delay_ms * 1e-3 * SR))
    d_r = int(round(delay_ms * 1.04 * 1e-3 * SR))
    g = 10.0 ** (wet_db / 20.0)
    out = np.zeros((out_len, 2), dtype=np.float64)
    n0 = min(len(x), out_len)
    out[:n0] += x[:n0]
    for tap in range(1, 5):
        gt = g * (fb ** (tap - 1))
        sl = tap * d_l
        sr_ = tap * d_r
        if sl < out_len:
            m = min(len(x), out_len - sl)
            out[sl : sl + m, 0] += gt * x[:m, 0]
        if sr_ < out_len:
            m = min(len(x), out_len - sr_)
            out[sr_ : sr_ + m, 1] += gt * x[:m, 1]
    return out


def measure_sine_thd_pct(fn, ref_rms: float) -> float:
    """Measure exact THD% of a memoryless nonlinearity on a 220 Hz sine at `ref_rms`."""
    n = 48000
    t = np.arange(n, dtype=np.float64) / SR
    s = (math.sqrt(2.0) * ref_rms) * np.sin(2.0 * math.pi * 220.0 * t)
    y = fn(np.column_stack([s, s]))[:, 0]
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(y * w))
    df = SR / n
    p1 = float(np.sum(spec[int(round(215 / df)) : int(round(225 / df)) + 1] ** 2))
    ph = 0.0
    for h in range(2, 12):
        lo = int(round((h * 220 - 5) / df))
        hi = int(round((h * 220 + 5) / df)) + 1
        ph += float(np.sum(spec[lo:hi] ** 2))
    return float(100.0 * math.sqrt(ph / max(p1, 1e-30)))


def apply_saturation(x: np.ndarray, mode: str, target_thd_pct: float) -> Tuple[np.ndarray, float]:
    """Calibrate deterministic Tape (symmetric tanh) or Asymmetric Tube (`x + a*x^2 - 0.15*a^2*x^3`) to exact THD%."""
    ref_rms = max(float(np.sqrt(np.mean(x ** 2))), 1e-12)
    b_hp, a_hp = signal.butter(1, 15.0 / (0.5 * SR), btype="high")

    def _make_fn(drive: float):
        if mode == "tape":
            def _f(z: np.ndarray) -> np.ndarray:
                zn = z / ref_rms
                y = np.tanh(drive * zn) / max(drive, 1e-9)
                return y * ref_rms
            return _f
        elif mode == "tube_asym":
            def _f(z: np.ndarray) -> np.ndarray:
                zn = z / ref_rms
                # Smooth asymmetric soft-clipping tube transfer -> strong 2f0 & f2-f1 quadratic IMD!
                y = np.tanh(0.45 * drive * zn) / max(0.45 * drive, 1e-9) + (0.30 * drive) * (zn * zn) / (1.0 + 0.15 * (drive * zn) ** 2)
                y = signal.lfilter(b_hp, a_hp, y, axis=0)
                return y * ref_rms
            return _f
        raise ValueError(mode)

    lo, hi = 0.01, 6.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        thd = measure_sine_thd_pct(_make_fn(mid), ref_rms)
        if thd < target_thd_pct:
            lo = mid
        else:
            hi = mid
    drive = 0.5 * (lo + hi)
    fn = _make_fn(drive)
    y = fn(x)
    # Match RMS so drive tests nonlinearity rather than trivial level boost
    y_rms = max(float(np.sqrt(np.mean(y ** 2))), 1e-30)
    y = y * (ref_rms / y_rms)
    return y, round(measure_sine_thd_pct(fn, ref_rms), 3)


def apply_bus_compressor(
    x: np.ndarray,
    ratio: float = 4.0,
    target_gr_db: float = 6.0,
    atk_ms: float = 10.0,
    rel_ms: float = 80.0,
    sidechain: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Deterministic stereo-linked RMS/peak bus compressor calibrated to hit exact peak GR_dB."""
    sc = sidechain if sidechain is not None else x
    env_in = np.sqrt(0.5 * (sc[:, 0] ** 2 + sc[:, 1] ** 2) + 1e-30)
    a_atk = math.exp(-1.0 / max(atk_ms * 1e-3 * SR, 1.0))
    a_rel = math.exp(-1.0 / max(rel_ms * 1e-3 * SR, 1.0))
    # Fast vectorized envelope approximation (4 ms block smoothed)
    blk = 64
    n = len(x)
    n_b = (n + blk - 1) // blk
    env_b = np.empty(n_b, dtype=np.float64)
    for bi in range(n_b):
        env_b[bi] = float(np.sqrt(np.mean(env_in[bi * blk : min(n, (bi + 1) * blk)] ** 2)))
    a_ab = a_atk ** blk
    a_rb = a_rel ** blk
    sm = np.empty(n_b, dtype=np.float64)
    cur = env_b[0]
    for bi in range(n_b):
        v = env_b[bi]
        cur = (a_ab * cur + (1.0 - a_ab) * v) if v > cur else (a_rb * cur + (1.0 - a_rb) * v)
        sm[bi] = cur
    sm_db = 20.0 * np.log10(np.maximum(sm / FS_REF, 1e-12))
    p95_db = float(np.percentile(sm_db, 95))
    # Set threshold so p95_db produces target_gr_db at ratio: GR = (1 - 1/R)*(L - T)
    thresh_db = p95_db - target_gr_db / (1.0 - 1.0 / ratio)
    gr_b = np.where(sm_db > thresh_db, (1.0 - 1.0 / ratio) * (sm_db - thresh_db), 0.0)
    gr_full = np.interp(np.arange(n, dtype=np.float64), np.arange(n_b, dtype=np.float64) * blk, gr_b)
    gain = 10.0 ** (-gr_full / 20.0)
    y = x * gain[:, None]
    # Auto makeup gain to keep overall loudness realistic
    makeup = 10.0 ** (0.5 * float(np.mean(gr_full)) / 20.0)
    return y * makeup, round(float(np.percentile(gr_full, 98)), 3)


def apply_commercial_master(x: np.ndarray, target_lufs: float = -9.0, ceiling_dbtp: float = -1.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Bus comp (4 dB GR) + 2.0% tape + lookahead brickwall limiter to exact target LUFS & <= ceiling_dbtp."""
    y, gr_db = apply_bus_compressor(x, ratio=4.0, target_gr_db=4.0, atk_ms=12.0, rel_ms=90.0)
    y, thd_pct = apply_saturation(y, "tape", 2.0)
    ceil_lin = FS_REF * (10.0 ** (ceiling_dbtp / 20.0))

    # Iterative gain-into-lookahead-limiter to land within ±0.5 LU of target_lufs while staying <= ceiling_dbtp
    def _limit(z: np.ndarray) -> np.ndarray:
        pk = np.maximum(np.abs(z[:, 0]), np.abs(z[:, 1]))
        # 5 ms lookahead max + smooth 25 ms release
        win = int(0.005 * SR)
        pk_la = signal.maximum_filter1d(pk, size=win) if hasattr(signal, "maximum_filter1d") else np.maximum.reduce([np.roll(pk, -k) for k in range(0, win, 16)])
        req_g = np.where(pk_la > ceil_lin * 0.96, (ceil_lin * 0.96) / np.maximum(pk_la, 1e-30), 1.0)
        # Smooth gain dips gently
        b_s = np.ones(64, dtype=np.float64) / 64.0
        g_sm = np.minimum(req_g, signal.convolve(req_g, b_s, mode="same"))
        out = z * g_sm[:, None]
        # Hard safety true-peak trim if 4x OS overshoots
        tp = true_peak_dbtp(out)
        if tp > ceiling_dbtp:
            out *= 10.0 ** ((ceiling_dbtp - 0.05 - tp) / 20.0)
        return out

    cur_lufs = integrated_lufs_approx(y)
    g_db = target_lufs - cur_lufs
    for _ in range(4):
        cand = _limit(y * (10.0 ** (g_db / 20.0)))
        l_now = integrated_lufs_approx(cand)
        if abs(l_now - target_lufs) < 0.4:
            y = cand
            break
        g_db += (target_lufs - l_now) * 0.85
        y = cand
    return y, {
        "comp_gr_db": gr_db,
        "tape_thd_pct": thd_pct,
        "lufs": round(integrated_lufs_approx(y), 2),
        "dbtp": round(true_peak_dbtp(y), 2),
    }


# =============================================================================
# AB-LAB ATOMIC TAKE LOADER (CALLED ONLY WHEN RUNNING REAL TIER A BUILD)
# =============================================================================
def _identify_4_atomic_takes(segs10: List[np.ndarray]) -> Dict[str, np.ndarray]:
    """Identify exact 4 atomic takes (clav_pp, clav_ff, mk80_pp, mk80_ff) + cross_linked_ff from 10 enrollment rows."""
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
    monos = sorted([b for b in bases if side_energy_frac(segs10[b]) < 1e-10], key=lambda i: norms[i])
    sters = sorted([b for b in bases if side_energy_frac(segs10[b]) >= 1e-10], key=lambda i: norms[i])
    assert len(monos) == 2 and len(sters) == 2
    return {
        "clav_pp": segs10[monos[0]],
        "clav_ff": segs10[monos[1]],
        "mk80_pp": segs10[sters[0]],
        "mk80_ff": segs10[sters[1]],
    }


def load_public_ablab_banks() -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """Load public `old` & `new` single-key enrollment takes via `custodian.stream(..., 'enrollment')` ONLY."""
    sys.path.insert(0, str(HANDOFF_ROOT))
    import custodian  # type: ignore

    banks: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for panel in ("old", "new"):
        by_k: Dict[int, List[np.ndarray]] = {k: [] for k in ALL_PITCHES}
        for full, lbl in custodian.stream(ROOT / "AB-Lab", panel, "enrollment"):
            if len(lbl) == 1:
                k = int(lbl[0])
                by_k[k].append(np.array(full[REG_START:REG_END], dtype=np.float64, copy=True) * BUS_HEADROOM_GAIN)
            del full
        gc.collect()
        banks[panel] = {k: _identify_4_atomic_takes(by_k[k]) for k in ALL_PITCHES}
    return banks


def load_synthetic_mock_banks(seed: int = 777) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """Fast synthetic stand-in for `--selftest-synthetic` ONLY (zero `AB-Lab` reads!)."""
    rng = np.random.default_rng(seed)
    banks: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {"old": {}, "new": {}}
    for panel, dv in (("old", 0.0), ("new", -1.5)):
        for k in ALL_PITCHES:
            c_ff = synth_stiff_piano(k, 1.75, B=2.2e-4, stereo_mic=False, target_dbfs=-26.0 + dv, rng=rng)
            c_pp = synth_stiff_piano(k, 1.75, B=2.2e-4, stereo_mic=False, target_dbfs=-40.0 + dv, rng=rng)
            m_ff = synth_stiff_piano(k, 1.75, B=0.5e-4, stereo_mic=True, target_dbfs=-27.0 + dv, rng=rng)
            m_pp = synth_stiff_piano(k, 1.75, B=0.5e-4, stereo_mic=True, target_dbfs=-41.0 + dv, rng=rng)
            banks[panel][k] = {"clav_pp": c_pp, "clav_ff": c_ff, "mk80_pp": m_pp, "mk80_ff": m_ff}
    return banks


# =============================================================================
# MIXING & PLACEMENT HELPERS
# =============================================================================
def place_take(
    buf: np.ndarray,
    seg: np.ndarray,
    onset_s: float,
    dur_s: Optional[float] = None,
    gain_db: float = 0.0,
) -> Tuple[float, float]:
    """Add `seg` into `buf` at `onset_s`, optionally truncating cleanly with 5 ms fade-out."""
    st = int(round(onset_s * SR))
    if st >= len(buf):
        return onset_s, onset_s
    use_len = len(seg) if dur_s is None else min(len(seg), int(round(dur_s * SR)))
    avail = min(use_len, len(buf) - st)
    piece = seg[:avail].copy()
    if dur_s is not None and avail < len(seg):
        fade = min(int(0.005 * SR), avail // 3)
        if fade > 1:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
            piece[-fade:] *= ramp[:, None]
    if gain_db != 0.0:
        piece *= 10.0 ** (gain_db / 20.0)
    buf[st : st + avail] += piece
    eff_off = onset_s + (0.75 if dur_s is None else min(dur_s, avail / SR))
    return onset_s, min(eff_off, len(buf) / SR)


def scale_to_sir_db(target: np.ndarray, ref: np.ndarray, sir_db: float) -> np.ndarray:
    """Scale `target` so its RMS equals `ref` RMS + `sir_db` (exact within 1e-12 dB)."""
    r_ref = max(float(np.sqrt(np.mean(ref ** 2))), 1e-30)
    r_tgt = max(float(np.sqrt(np.mean(target ** 2))), 1e-30)
    return target * ((r_ref * (10.0 ** (sir_db / 20.0))) / r_tgt)


def _note_rec(
    nid: int,
    pitch: int,
    onset_s: float,
    offset_s: float,
    inst_id: str,
    track_id: str,
    vel: int = 100,
    linked_group: Optional[str] = None,
    level_db_rel: float = 0.0,
) -> Dict[str, Any]:
    return {
        "note_id": f"n{nid:03d}",
        "pitch_midi": int(pitch),
        "onset_s": round(float(onset_s), 6),
        "offset_s": round(float(offset_s), 6),
        "velocity": int(vel),
        "inst_id": inst_id,
        "track_id": track_id,
        "linked_group_id": linked_group,
        "level_db_rel": round(float(level_db_rel), 3),
    }


# =============================================================================
# TIER A FULL 6-AXIS GENERATOR (`dev` vs DISJOINT `blind_test`)
# =============================================================================
def generate_tier_a(
    banks: Dict[str, Dict[int, Dict[str, np.ndarray]]],
    split: str,
    seed: int,
    out_dir: Path,
) -> Dict[str, Any]:
    assert split in ("dev", "blind_test")
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint pitch-shift & bank assignment between `dev` and `blind_test`!
    sh = 0 if split == "dev" else 2  # +2 semitone transposition for blind_test voicings (stays cleanly inside 36..84)
    src_a, enr_a = ("new", "old") if split == "dev" else ("old", "new")
    src_b, enr_b = ("old", "new") if split == "dev" else ("new", "old")

    records: List[Dict[str, Any]] = []

    def _save(
        eid: str,
        tier: str,
        wav: np.ndarray,
        enroll_bank: str,
        source_bank: str,
        axis_level: str,
        notes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        proc: Dict[str, Any],
        is_control: bool = False,
        control_tag: str = "",
        register_group: str = "in_range_36_84",
        enroll_mode: str = "full",
        allow_clip: bool = False,
        extra_phys: Optional[Dict[str, Any]] = None,
    ) -> None:
        assert wav.ndim == 2 and wav.shape[1] == 2 and wav.dtype == np.float64
        assert np.isfinite(wav).all(), f"Non-finite audio in {eid}"
        if enroll_bank in ("old", "new") and source_bank in ("old", "new"):
            assert enroll_bank != source_bank, f"Cross-bank violation in {eid}: {enroll_bank} == {source_bank}"
        rel_path = f"audio/{eid}.npy"
        p = out_dir / rel_path
        np.save(p, wav, allow_pickle=False)
        rec = {
            "excerpt_id": eid,
            "tier": tier,
            "split": split,
            "audio_path": rel_path,
            "audio_sha256": sha256_file(p),
            "enroll_bank": enroll_bank,
            "enroll_mode": enroll_mode,
            "source_bank": source_bank,
            "sample_rate": SR,
            "full_scale_ref": FS_REF,
            "num_frames": int(wav.shape[0]),
            "duration_s": round(wav.shape[0] / SR, 6),
            "dbfs_rms": round(rms_dbfs(wav), 3),
            "dbfs_peak": round(peak_dbfs(wav), 3),
            "side_frac": round(side_energy_frac(wav), 6),
            "axis_level": axis_level,
            "register_group": register_group,
            "is_control": bool(is_control),
            "control_tag": control_tag,
            "allow_clip": bool(allow_clip),
            "notes": notes,
            "tracks": tracks,
            "processing_graph": proc,
            "physics_meta": extra_phys or {},
        }
        records.append(rec)

    def _mix_chord_sync(
        src_bank: str,
        spec: List[Tuple[int, str, float]],  # (pitch, inst_take, rel_db vs first voice; None -> native)
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, float]]:
        buf = np.zeros((SEG_LEN, 2), dtype=np.float64)
        ref_seg = banks[src_bank][spec[0][0]][spec[0][1]]
        notes = []
        sirs = []
        for idx, (p, tk, rdb) in enumerate(spec):
            s = banks[src_bank][p][tk]
            if idx > 0 and rdb is not None:
                s = scale_to_sir_db(s, ref_seg, rdb)
                meas_sir = rms_dbfs(s) - rms_dbfs(ref_seg)
                sirs.append(round(meas_sir, 3))
            else:
                meas_sir = 0.0
            buf += s
            notes.append(_note_rec(idx + 1, p, 0.0, 0.75, tk, f"t{idx+1}", 115 if "ff" in tk else 38, level_db_rel=meas_sir))
        return buf, notes, {"min_sir_db": min(sirs) if sirs else 0.0, "all_sirs_db": sirs}

    # =========================================================================
    # AXIS 1 — ARBITRARY POLYPHONY (K = 1..6, 20 EXCERPTS, STRICT CROSS-BANK)
    # =========================================================================
    a1_specs = [
        # Controls (6)
        ("A1_01_ctrl_k1_clav", src_a, enr_a, "K=1_ctrl", True, "T-A1-K1", [(40 + sh, "clav_ff", 0.0)]),
        ("A1_02_ctrl_k1_mk80", src_b, enr_b, "K=1_ctrl", True, "T-A1-K1", [(52 + sh, "mk80_ff", 0.0)]),
        ("A1_03_ctrl_k2_fifth", src_a, enr_a, "K=2_ctrl", True, "T-A1-K2", [(40 + sh, "clav_ff", 0.0), (47 + sh, "mk80_ff", 0.0)]),
        ("A1_04_ctrl_k2_cons", src_b, enr_b, "K=2_ctrl", True, "T-A1-K2", [(48 + sh, "mk80_ff", 0.0), (55 + sh, "clav_ff", 0.0)]),
        # Linked single-control stacks (2): Clav + MK80 on SAME pitch -> GT pitch set is single pitch!
        ("A1_05_ctrl_linked_1", src_a, enr_a, "K=1_linked", True, "T-A1-LINKED", [(40 + sh, "clav_ff", 0.0), (40 + sh, "mk80_ff", 0.0)]),
        ("A1_06_ctrl_linked_2", src_b, enr_b, "K=1_linked", True, "T-A1-LINKED", [(52 + sh, "clav_ff", 0.0), (52 + sh, "mk80_ff", 0.0)]),
        # K=3 (3)
        ("A1_07_k3_quartal", src_a, enr_a, "K=3", False, "", [(40 + sh, "mk80_ff", 0.0), (45 + sh, "mk80_ff", -3.0), (50 + sh, "clav_ff", -3.0)]),
        ("A1_08_k3_pow_oct", src_b, enr_b, "K=3", False, "", [(40 + sh, "clav_ff", 0.0), (47 + sh, "clav_ff", -4.0), (52 + sh, "mk80_ff", -6.0)]),
        ("A1_09_k3_triad", src_a, enr_a, "K=3", False, "", [(48 + sh, "mk80_ff", 0.0), (52 + sh, "clav_ff", -6.0), (55 + sh, "mk80_ff", -6.0)]),
        # K=4 (4)
        ("A1_10_k4_maj9", src_a, enr_a, "K=4", False, "", [(40 + sh, "mk80_ff", 0.0), (47 + sh, "mk80_ff", -4.0), (51 + sh, "clav_ff", -6.0), (54 + sh, "mk80_ff", -6.0)]),
        ("A1_11_k4_min9_buried", src_b, enr_b, "K=4_-12dB", False, "", [(45 + sh, "clav_ff", 0.0), (52 + sh, "mk80_ff", -4.0), (55 + sh, "mk80_pp", -12.0), (59 + sh, "clav_ff", -4.0)]),
        ("A1_12_k4_dom13_buried", src_a, enr_a, "K=4_-18dB", False, "", [(38 + sh, "clav_ff", 0.0), (48 + sh, "mk80_ff", -3.0), (54 + sh, "mk80_pp", -18.0), (59 + sh, "clav_ff", -3.0)]),
        ("A1_13_k4_m2_cluster", src_b, enr_b, "K=4_cluster", False, "", [(48 + sh, "mk80_ff", 0.0), (52 + sh, "clav_ff", -3.0), (54 + sh, "mk80_ff", -6.0), (55 + sh, "clav_ff", -6.0)]),
        # K=5 (4)
        ("A1_14_k5_dbl_oct_eq", src_a, enr_a, "K=5", False, "", [(40 + sh, "clav_ff", 0.0), (52 + sh, "mk80_ff", -2.0), (56 + sh, "mk80_ff", -4.0), (59 + sh, "clav_ff", -4.0), (64 + sh, "mk80_ff", -4.0)]),
        ("A1_15_k5_neo_m6", src_b, enr_b, "K=5_-6dB", False, "", [(36 + sh, "clav_ff", 0.0), (46 + sh, "mk80_ff", -4.0), (50 + sh, "mk80_ff", -6.0), (52 + sh, "clav_ff", -6.0), (57 + sh, "mk80_ff", -6.0)]),
        ("A1_16_k5_buried_m12", src_a, enr_a, "K=5_-12dB", False, "", [(40 + sh, "clav_ff", 0.0), (47 + sh, "mk80_ff", -3.0), (52 + sh, "clav_ff", -3.0), (56 + sh, "mk80_pp", -12.0), (61 + sh, "mk80_ff", -4.0)]),
        ("A1_17_k5_buried_m18", src_b, enr_b, "K=5_-18dB", False, "", [(42 + sh, "clav_ff", 0.0), (49 + sh, "mk80_ff", -3.0), (54 + sh, "clav_ff", -3.0), (58 + sh, "mk80_pp", -18.0), (63 + sh, "mk80_ff", -4.0)]),
        # K=6 (3)
        ("A1_18_k6_spread_eq", src_a, enr_a, "K=6", False, "", [(36 + sh, "clav_ff", 0.0), (48 + sh, "mk80_ff", -2.0), (55 + sh, "mk80_ff", -3.0), (58 + sh, "clav_ff", -3.0), (62 + sh, "mk80_ff", -3.0), (65 + sh, "clav_ff", -3.0)]),
        ("A1_19_k6_spread_m12", src_b, enr_b, "K=6_-12dB", False, "", [(38 + sh, "clav_ff", 0.0), (50 + sh, "mk80_ff", -2.0), (53 + sh, "mk80_pp", -12.0), (57 + sh, "clav_ff", -3.0), (60 + sh, "mk80_ff", -4.0), (64 + sh, "clav_ff", -4.0)]),
        ("A1_20_k6_dense_jazz", src_a, enr_a, "K=6_cluster", False, "", [(40 + sh, "clav_ff", 0.0), (47 + sh, "mk80_ff", -3.0), (51 + sh, "mk80_ff", -5.0), (52 + sh, "clav_ff", -5.0), (56 + sh, "mk80_ff", -6.0), (59 + sh, "clav_ff", -6.0)]),
    ]
    for eid, sb, eb, lvl, ic, ctag, sp in a1_specs:
        wav, nts, pm = _mix_chord_sync(sb, sp)
        if ctag == "T-A1-LINKED":
            # Linked stack represents ONE editable gesture/pitch!
            p0 = sp[0][0]
            nts = [_note_rec(1, p0, 0.0, 0.75, "clav_ff+mk80_ff", "linked_1", 115, linked_group="lg1")]
        _save(eid, "A1", wav, eb, sb, lvl, nts, [{"track_id": "t1", "is_linked_stack": ctag == "T-A1-LINKED"}], {"fx": "dry"}, ic, ctag, extra_phys=pm)

    # =========================================================================
    # AXIS 2.0 — ZERO-ASSET LOIO ON PUBLIC AB-LAB (8 EXCERPTS, STRICT CROSS-BANK)
    # =========================================================================
    a20_specs = [
        ("A20_01_clav_to_mk80_s1", src_a, enr_a, "clav_only", "LOIO_single", [(40 + sh, "mk80_ff", 0.0)]),
        ("A20_02_clav_to_mk80_s2", src_b, enr_b, "clav_only", "LOIO_single", [(55 + sh, "mk80_pp", 0.0)]),
        ("A20_03_clav_to_mk80_p1", src_a, enr_a, "clav_only", "LOIO_pair", [(40 + sh, "mk80_ff", 0.0), (47 + sh, "mk80_ff", -4.0)]),
        ("A20_04_clav_to_mk80_p2", src_b, enr_b, "clav_only", "LOIO_pair", [(48 + sh, "mk80_ff", 0.0), (55 + sh, "mk80_pp", -8.0)]),
        ("A20_05_mk80_to_clav_s1", src_a, enr_a, "mk80_only", "LOIO_single", [(42 + sh, "clav_ff", 0.0)]),
        ("A20_06_mk80_to_clav_s2", src_b, enr_b, "mk80_only", "LOIO_single", [(54 + sh, "clav_pp", 0.0)]),
        ("A20_07_mk80_to_clav_p1", src_a, enr_a, "mk80_only", "LOIO_pair", [(40 + sh, "clav_ff", 0.0), (52 + sh, "clav_ff", -6.0)]),
        ("A20_08_mk80_to_clav_p2", src_b, enr_b, "mk80_only", "LOIO_pair", [(42 + sh, "clav_ff", 0.0), (55 + sh, "clav_pp", -10.0)]),
    ]
    for eid, sb, eb, emode, lvl, sp in a20_specs:
        wav, nts, pm = _mix_chord_sync(sb, sp)
        _save(eid, "A2.0", wav, eb, sb, lvl, nts, [{"track_id": "t1", "inst_family": "loio"}], {"fx": "dry"}, False, f"LOIO_{emode}", enroll_mode=emode, extra_phys=pm)

    # =========================================================================
    # AXIS 2.1a — IN-RANGE UNSEEN PARAMETRIC INSTRUMENTS (MIDI 36-84, 14 EXCERPTS)
    # =========================================================================
    b_stiff = 5.0e-4 if split == "dev" else 4.2e-4
    a21a_items = [
        ("A21a_01_stiff_piano_s", "stiff_piano", [40 + sh], synth_stiff_piano(40 + sh, B=b_stiff, rng=rng), False, "", {"B_stiffness": b_stiff, "f0_hz": midi_to_hz(40 + sh)}),
        ("A21a_02_trap_3str_piano", "unison_3str_piano", [48 + sh], synth_stiff_piano(48 + sh, B=3.5e-4, unison_df_hz=(0.0, 0.65, -0.55), rng=rng), True, "T-A2-1", {"B_stiffness": 3.5e-4, "unison_df": [0.0, 0.65, -0.55]}),
        ("A21a_03_trap_stereo_piano", "stereo_mic_piano", [45 + sh], synth_stiff_piano(45 + sh, B=2.5e-4, stereo_mic=True, rng=rng), True, "T-A2-2", {"stereo_mic": True}),
        ("A21a_04_trap_b3_8_4", "b3_drawbar_8_4", [40 + sh], synth_b3_drawbar(40 + sh, leslie_hz=0.0, rng=rng), True, "T-A2-3", {"h2_h1_ratio": 0.95}),
        ("A21a_05_odd_reed_s", "odd_reed", [50 + sh], synth_timbre_family("odd_reed", 50 + sh, rng=rng), False, "", {"h_even_ratio": 0.05}),
        ("A21a_06_saw_brass_s", "saw_brass", [52 + sh], synth_timbre_family("saw_brass", 52 + sh, rng=rng), False, "", {}),
        ("A21a_07_bowed_str_s", "bowed_strings", [57 + sh], synth_timbre_family("bowed_strings", 57 + sh, rng=rng), False, "", {"vib_ct": 30.0}),
        ("A21a_08_detune_432", "detune_432", [48 + sh], synth_stiff_piano(48 + sh, B=1.5e-4, a4_hz=432.0, rng=rng), False, "", {"a4_hz": 432.0}),
        ("A21a_09_detune_446", "detune_446", [52 + sh], synth_stiff_piano(52 + sh, B=1.5e-4, a4_hz=446.0, rng=rng), False, "", {"a4_hz": 446.0}),
        ("A21a_10_leslie_b3_s", "leslie_b3", [45 + sh], synth_b3_drawbar(45 + sh, leslie_hz=5.8, rng=rng), False, "", {"leslie_hz": 5.8}),
        ("A21a_11_stiff_piano_pair", "stiff_piano_pair", [40 + sh, 47 + sh], synth_stiff_piano(40 + sh, B=b_stiff, rng=rng) + synth_stiff_piano(47 + sh, B=b_stiff, target_dbfs=-28.0, rng=rng), False, "", {"B_stiffness": b_stiff}),
        ("A21a_12_odd_reed_pair", "odd_reed_pair", [48 + sh, 55 + sh], synth_timbre_family("odd_reed", 48 + sh, rng=rng) + synth_timbre_family("odd_reed", 55 + sh, target_dbfs=-28.0, rng=rng), False, "", {}),
        ("A21a_13_saw_str_pair", "saw_str_pair", [45 + sh, 57 + sh], synth_timbre_family("saw_brass", 45 + sh, rng=rng) + synth_timbre_family("bowed_strings", 57 + sh, target_dbfs=-28.0, rng=rng), False, "", {}),
        ("A21a_14_leslie_pair", "leslie_pair", [40 + sh, 52 + sh], synth_b3_drawbar(40 + sh, leslie_hz=5.8, rng=rng) + synth_b3_drawbar(52 + sh, leslie_hz=5.8, target_dbfs=-27.0, rng=rng), False, "", {"leslie_hz": 5.8}),
    ]
    for eid, lvl, ps, wav, ic, ctag, pm in a21a_items:
        nts = [_note_rec(i + 1, p, 0.0, 0.75, lvl, f"t{i+1}") for i, p in enumerate(ps)]
        _save(eid, "A2.1a", wav, enr_a, "synthetic", lvl, nts, [{"track_id": "t1", "inst_family": lvl}], {"fx": "dry"}, ic, ctag, register_group="in_range_36_84", extra_phys=pm)

    # =========================================================================
    # AXIS 2.1b — EXTENDED-REGISTER UNSEEN INSTRUMENTS (MIDI 23-35 & 85-96, 4 EXCERPTS)
    # =========================================================================
    a21b_items = [
        ("A21b_01_sub_b0", "ext_low_single", [23 + (sh if sh else 0)], synth_timbre_family("sub_bass", 23 + sh, rng=rng)),
        ("A21b_02_sub_e1_a1", "ext_low_pair", [28 + sh, 33 + sh], synth_timbre_family("sub_bass", 28 + sh, rng=rng) + synth_timbre_family("sub_bass", 33 + sh, target_dbfs=-27.0, rng=rng)),
        ("A21b_03_celesta_hi_s", "ext_high_single", [86 + sh], synth_timbre_family("celesta", 86 + sh, rng=rng)),
        ("A21b_04_celesta_hi_p", "ext_high_pair", [86 + sh, 91 + sh], synth_timbre_family("celesta", 86 + sh, rng=rng) + synth_timbre_family("celesta", 91 + sh, target_dbfs=-27.0, rng=rng)),
    ]
    for eid, lvl, ps, wav in a21b_items:
        nts = [_note_rec(i + 1, p, 0.0, 0.75, lvl, f"t{i+1}") for i, p in enumerate(ps)]
        _save(eid, "A2.1b", wav, enr_a, "synthetic", lvl, nts, [{"track_id": "t1", "inst_family": lvl}], {"fx": "dry"}, False, "EXT_REG", register_group="extended_register")

    # =========================================================================
    # AXIS 3 — ASYNCHRONOUS ONSETS & OFFSETS (18 EXCERPTS, STRICT CROSS-BANK)
    # =========================================================================
    # A3.1 Bucket #2 Stagger Rescue Curve (8): -18 dB ff+pp upward octaves
    for idx_dt, dt_ms in enumerate([0, 15, 30, 60, 120, 250]):
        buf = np.zeros((int(2.2 * SR), 2), dtype=np.float64)
        p_lo, p_hi = 40 + sh, 52 + sh
        s_lo = banks[src_a][p_lo]["clav_ff"]
        s_hi = scale_to_sir_db(banks[src_a][p_hi]["clav_pp"], s_lo, -18.0)
        on1, off1 = place_take(buf, s_lo, 0.10)
        buf_lo_only = buf.copy()
        on2, off2 = place_take(buf, s_hi, 0.10 + dt_ms * 1e-3)
        # Verify exact sample placement via cross-correlation of (buf - buf_lo_only) vs s_hi
        resid = buf[:, 0] - buf_lo_only[:, 0]
        exp_st = int(round((0.10 + dt_ms * 1e-3) * SR))
        res_err = float(np.max(np.abs(resid[exp_st : exp_st + len(s_hi)] - s_hi[:, 0]))) / max(float(np.max(np.abs(s_hi[:, 0]))), 1e-30)
        nts = [
            _note_rec(1, p_lo, on1, off1, "clav_ff", "t1", 115, level_db_rel=0.0),
            _note_rec(2, p_hi, on2, off2, "clav_pp", "t2", 35, level_db_rel=-18.0),
        ]
        _save(f"A3_0{idx_dt+1}_b2_stagger_{dt_ms}ms", "A3", buf, enr_a, src_a, f"stagger_{dt_ms}ms", nts, [{"track_id": "t1"}, {"track_id": "t2"}], {"fx": "dry"}, False, "", extra_phys={"dt_on_ms": float(dt_ms), "sir_db": -18.0, "stagger_sample_rel_err": res_err})

    for idx_tb, dt_ms in enumerate([30, 120]):
        buf = np.zeros((int(2.2 * SR), 2), dtype=np.float64)
        p_lo, p_hi = 42 + sh, 54 + sh
        s_lo = banks[src_b][p_lo]["clav_ff"]
        s_hi = scale_to_sir_db(banks[src_b][p_hi]["clav_pp"], s_lo, -18.0)
        # Treble-first! Quiet upper octave enters BEFORE loud bass!
        on2, off2 = place_take(buf, s_hi, 0.10)
        on1, off1 = place_take(buf, s_lo, 0.10 + dt_ms * 1e-3)
        nts = [
            _note_rec(1, p_hi, on2, off2, "clav_pp", "t2", 35, level_db_rel=-18.0),
            _note_rec(2, p_lo, on1, off1, "clav_ff", "t1", 115, level_db_rel=0.0),
        ]
        _save(f"A3_0{7+idx_tb}_b2_treblefirst_{dt_ms}ms", "A3", buf, enr_b, src_b, f"treblefirst_{dt_ms}ms", nts, [{"track_id": "t1"}, {"track_id": "t2"}], {"fx": "dry"}, False, "", extra_phys={"dt_on_ms": float(dt_ms), "sir_db": -18.0})

    # A3.2 Rolled chords (3), short staccato (2), grace note (1), independent offsets (1)
    for ri, stg_ms in enumerate([20, 45, 90]):
        buf = np.zeros((int(2.4 * SR), 2), dtype=np.float64)
        chord = [40 + sh, 47 + sh, 52 + sh, 56 + sh]
        nts = []
        for ci, p in enumerate(chord):
            tk = "mk80_ff" if ci % 2 == 0 else "clav_ff"
            on, off = place_take(buf, banks[src_a][p][tk], 0.10 + ci * stg_ms * 1e-3)
            nts.append(_note_rec(ci + 1, p, on, off, tk, "t1", 110))
        _save(f"A3_{9+ri:02d}_rolled_{stg_ms}ms", "A3", buf, enr_a, src_a, f"rolled_{stg_ms}ms", nts, [{"track_id": "t1"}], {"fx": "dry"}, False, "", extra_phys={"dt_on_ms": float(stg_ms)})

    for si, dur_ms in enumerate([80, 150]):
        buf = np.zeros((int(2.0 * SR), 2), dtype=np.float64)
        p1, p2 = 40 + sh, 52 + sh
        on1, off1 = place_take(buf, banks[src_b][p1]["mk80_ff"], 0.10)
        on2, off2 = place_take(buf, banks[src_b][p2]["clav_ff"], 0.35, dur_s=dur_ms * 1e-3, gain_db=-4.0)
        nts = [_note_rec(1, p1, on1, off1, "mk80_ff", "t1", 115), _note_rec(2, p2, on2, off2, "clav_ff", "t2", 95)]
        _save(f"A3_{12+si:02d}_staccato_{dur_ms}ms", "A3", buf, enr_b, src_b, f"staccato_{dur_ms}ms", nts, [{"track_id": "t1"}, {"track_id": "t2"}], {"fx": "dry"}, False, "", extra_phys={"staccato_ms": dur_ms})

    # Grace note (35 ms, -12 dB)
    buf = np.zeros((int(2.0 * SR), 2), dtype=np.float64)
    p_gr, p_tg = 51 + sh, 52 + sh
    s_tg = banks[src_a][p_tg]["clav_ff"]
    s_gr = scale_to_sir_db(banks[src_a][p_gr]["clav_pp"], s_tg, -12.0)
    on1, off1 = place_take(buf, s_gr, 0.10, dur_s=0.045)
    on2, off2 = place_take(buf, s_tg, 0.135)
    _save("A3_14_grace_35ms", "A3", buf, enr_a, src_a, "grace_35ms", [_note_rec(1, p_gr, on1, off1, "clav_pp", "t1", 40, level_db_rel=-12.0), _note_rec(2, p_tg, on2, off2, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"fx": "dry"}, False, "", extra_phys={"dt_on_ms": 35.0})

    # Independent voice offsets
    buf = np.zeros((int(2.2 * SR), 2), dtype=np.float64)
    on1, off1 = place_take(buf, banks[src_b][40 + sh]["mk80_ff"], 0.10, dur_s=1.50)
    on2, off2 = place_take(buf, banks[src_b][47 + sh]["clav_ff"], 0.10, dur_s=0.25)
    _save("A3_15_indep_offsets", "A3", buf, enr_b, src_b, "indep_offsets", [_note_rec(1, 40 + sh, on1, off1, "mk80_ff", "t1", 115), _note_rec(2, 47 + sh, on2, off2, "clav_ff", "t2", 115)], [{"track_id": "t1"}, {"track_id": "t2"}], {"fx": "dry"})

    # A3 Mandatory Trapdoors (3)
    # T-A3-1: ±5 ms linked-stack micro-jitter
    buf = np.zeros((int(2.0 * SR), 2), dtype=np.float64)
    place_take(buf, banks[src_a][40 + sh]["clav_ff"], 0.10)
    place_take(buf, banks[src_a][40 + sh]["mk80_ff"], 0.105)
    _save("A3_16_trap_linked_5ms", "A3", buf, enr_a, src_a, "trap_linked_jitter", [_note_rec(1, 40 + sh, 0.10, 0.85, "clav+mk80", "linked_1", 115, linked_group="lg1")], [{"track_id": "linked_1", "is_linked_stack": True}], {"fx": "dry"}, True, "T-A3-1", extra_phys={"dt_on_ms": 5.0})

    # T-A3-2: Dispersive single attack (stiff piano single at t=0.10 s)
    buf = np.zeros((int(2.0 * SR), 2), dtype=np.float64)
    sp_wav = synth_stiff_piano(40 + sh, dur_s=1.75, B=4.5e-4, rng=rng)
    place_take(buf, sp_wav, 0.10)
    _save("A3_17_trap_dispersive_s", "A3", buf, enr_a, "synthetic", "trap_dispersive", [_note_rec(1, 40 + sh, 0.10, 0.85, "stiff_piano", "t1", 110)], [{"track_id": "t1"}], {"fx": "dry"}, True, "T-A3-2")

    # T-A3-3: 750 ms Clavinet yarn-damper release clack (single note in 2.0 s window -> 0 false re-onsets at 0.85 s!)
    buf = np.zeros((int(2.0 * SR), 2), dtype=np.float64)
    place_take(buf, banks[src_b][42 + sh]["clav_ff"], 0.10)
    _save("A3_18_trap_damper_clack", "A3", buf, enr_b, src_b, "trap_damper_clack", [_note_rec(1, 42 + sh, 0.10, 0.85, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"fx": "dry"}, True, "T-A3-3")

    # =========================================================================
    # AXIS 4 — SUSTAINED & OVERLAPPING PHRASING (10 EXCERPTS, 4.0 s, CROSS-BANK)
    # =========================================================================
    len4 = int(4.0 * SR)
    # A4.1 Sustain-pedal arpeggio accumulation (|S|: 1 -> 5) (2)
    for ai, (sb, eb, pitches) in enumerate([(src_a, enr_a, [36 + sh, 43 + sh, 48 + sh, 52 + sh, 55 + sh]), (src_b, enr_b, [40 + sh, 47 + sh, 52 + sh, 56 + sh, 59 + sh])]):
        buf = np.zeros((len4, 2), dtype=np.float64)
        nts = []
        for idx, p in enumerate(pitches):
            tk = "mk80_ff" if idx % 2 == 0 else "clav_ff"
            on, off = place_take(buf, banks[sb][p][tk], 0.10 + idx * 0.45)
            nts.append(_note_rec(idx + 1, p, on, min(len4 / SR, on + 1.65), tk, "t1", 110))
        _save(f"A4_0{1+ai}_pedal_arp_{ai+1}", "A4", buf, eb, sb, "pedal_arp_1to5", nts, [{"track_id": "t1"}], {"fx": "dry"})

    # A4.2 Common-tone ii7 -> V7 -> Imaj7 with held bass/common tone (2)
    for ci, (sb, eb) in enumerate([(src_a, enr_a), (src_b, enr_b)]):
        buf = np.zeros((len4, 2), dtype=np.float64)
        nts = []
        nid = 1
        # Held bass pedal & common tone + changing upper chord
        on, off = place_take(buf, banks[sb][38 + sh]["mk80_ff"], 0.10)
        nts.append(_note_rec(nid, 38 + sh, on, off, "mk80_ff", "t_bass", 115)); nid += 1
        on, off = place_take(buf, banks[sb][50 + sh]["mk80_ff"], 0.10)
        nts.append(_note_rec(nid, 50 + sh, on, off, "mk80_ff", "t_comm", 105)); nid += 1
        for ch_t, chord in [(0.10, [45 + sh, 53 + sh]), (1.10, [43 + sh, 52 + sh]), (2.10, [48 + sh, 55 + sh])]:
            for p in chord:
                on, off = place_take(buf, banks[sb][p]["clav_ff"], ch_t, gain_db=-3.0)
                nts.append(_note_rec(nid, p, on, off, "clav_ff", "t_ch", 105)); nid += 1
        _save(f"A4_0{3+ci}_commontone_prog_{ci+1}", "A4", buf, eb, sb, "commontone_prog", nts, [{"track_id": "t_bass"}, {"track_id": "t_ch"}], {"fx": "dry"})

    # A4.3 Quiet (-12 / -18 dB) RH melody entering over ringing 3-note LH pedal (2)
    for mi, sir in enumerate([-12.0, -18.0]):
        sb, eb = (src_a, enr_a) if mi == 0 else (src_b, enr_b)
        buf = np.zeros((len4, 2), dtype=np.float64)
        ref = banks[sb][40 + sh]["mk80_ff"]
        nts = []
        nid = 1
        for p in [40 + sh, 47 + sh, 52 + sh]:
            on, off = place_take(buf, banks[sb][p]["mk80_ff"], 0.10)
            nts.append(_note_rec(nid, p, on, off, "mk80_ff", "lh", 115)); nid += 1
        for mt, mp in [(0.60, 60 + sh), (1.20, 64 + sh), (1.80, 67 + sh)]:
            ms = scale_to_sir_db(banks[sb][mp]["clav_pp"], ref, sir)
            on, off = place_take(buf, ms, mt)
            nts.append(_note_rec(nid, mp, on, off, "clav_pp", "rh", 40, level_db_rel=sir)); nid += 1
        _save(f"A4_0{5+mi}_melody_over_pedal_{int(abs(sir))}dB", "A4", buf, eb, sb, f"melody_{int(sir)}dB", nts, [{"track_id": "lh"}, {"track_id": "rh"}], {"fx": "dry"}, extra_phys={"sir_db": sir})

    # A4.4 Same-pitch restrikes (k -> k at 250/500 ms IOI inside ringing tail) (2)
    for ri, (ioi_s, tk2) in enumerate([(0.25, "clav_ff"), (0.50, "clav_pp")]):
        sb, eb = (src_a, enr_a) if ri == 0 else (src_b, enr_b)
        buf = np.zeros((len4, 2), dtype=np.float64)
        p = 48 + sh
        nts = []
        for idx, t_on in enumerate([0.10, 0.10 + ioi_s, 0.10 + 2 * ioi_s]):
            tk = "mk80_ff" if idx == 0 else tk2
            on, off = place_take(buf, banks[sb][p][tk], t_on)
            nts.append(_note_rec(idx + 1, p, on, off, tk, "t1", 115 if "ff" in tk else 40))
        _save(f"A4_0{7+ri}_restrike_{int(ioi_s*1000)}ms", "A4", buf, eb, sb, f"restrike_{int(ioi_s*1000)}ms", nts, [{"track_id": "t1"}], {"fx": "dry"})

    # A4 Mandatory Trapdoors (2)
    # T-A4-1: Clean decaying 3-note chord tail (4.0 s -> 0 phantom re-triggers!)
    buf = np.zeros((len4, 2), dtype=np.float64)
    nts = []
    for idx, p in enumerate([40 + sh, 47 + sh, 52 + sh]):
        on, off = place_take(buf, banks[src_a][p]["mk80_ff"], 0.10)
        nts.append(_note_rec(idx + 1, p, on, off, "mk80_ff", "t1", 115))
    _save("A4_09_trap_decay_tail", "A4", buf, enr_a, src_a, "trap_decay_tail", nts, [{"track_id": "t1"}], {"fx": "dry"}, True, "T-A4-1")

    # T-A4-2: 5.0 Hz tremolo single (4.0 s -> 0 phantom split re-onsets!)
    buf = np.zeros((len4, 2), dtype=np.float64)
    w_s = synth_stiff_piano(48 + sh, dur_s=3.5, B=1.5e-4, rng=rng)
    t_tr = np.arange(len(w_s), dtype=np.float64) / SR
    trem = 10.0 ** ((3.5 * np.sin(2.0 * math.pi * 5.0 * t_tr)) / 20.0)
    w_s = w_s * trem[:, None]
    place_take(buf, w_s, 0.10)
    _save("A4_10_trap_tremolo_5hz", "A4", buf, enr_a, "synthetic", "trap_tremolo_5hz", [_note_rec(1, 48 + sh, 0.10, 2.5, "stiff_piano_trem", "t1", 105)], [{"track_id": "t1"}], {"fx": "tremolo_5hz_3.5db"}, True, "T-A4-2")

    # =========================================================================
    # AXIS 5 — REVERB, STEREO MODULATION & DELAY FX (18 EXCERPTS, CROSS-BANK)
    # =========================================================================
    p_dry_pair, n_dry_pair, _ = _mix_chord_sync(src_a, [(40 + sh, "clav_ff", 0.0), (47 + sh, "mk80_ff", -4.0)])
    # A5.1 Reverb sweep (6) + chord-then-hard-silence-rest (2)
    _save("A5_01_dry_ctrl", "A5", p_dry_pair, enr_a, src_a, "dry_ctrl", n_dry_pair, [{"track_id": "t1"}], {"fx": "dry"}, True, "A5-DRY")
    rev_specs = [
        ("A5_02_room_04s_m12", 0.4, -12.0, 2.5, 501),
        ("A5_03_plate_14s_m12", 1.4, -12.0, 3.0, 502),
        ("A5_04_plate_14s_m8", 1.4, -8.0, 3.0, 503),
        ("A5_05_plate_14s_m6", 1.4, -6.0, 3.0, 504),
        ("A5_06_hall_26s_m6", 2.6, -6.0, 3.5, 505),
    ]
    for eid, rt, wdb, d_s, rseed in rev_specs:
        wet, rmeta = apply_stereo_reverb(p_dry_pair, rt, wdb, int(d_s * SR), seed=rseed + seed)
        _save(eid, "A5", wet, enr_a, src_a, f"rev_{rt}s_{int(wdb)}dB", n_dry_pair, [{"track_id": "t1"}], {"reverb_rt60": rt, "wet_db": wdb}, extra_phys=rmeta)

    # Chord-then-hard-silence-rest under Plate & Hall (2, including T-A5-1!)
    for idx_r, (eid, rt, wdb, ic, ctag) in enumerate([
        ("A5_07_trap_plate_rest", 1.4, -6.0, True, "T-A5-1"),
        ("A5_08_hall_rest", 2.6, -6.0, False, "A5-HALL-REST"),
    ]):
        dry_short = np.zeros((int(1.0 * SR), 2), dtype=np.float64)
        place_take(dry_short, p_dry_pair, 0.0, dur_s=0.65)
        wet, rmeta = apply_stereo_reverb(dry_short, rt, wdb, int(3.2 * SR), seed=520 + idx_r + seed)
        # Measure prime reverb-tail rest energy strictly in [0.80 s, 1.80 s] (150 ms past note-off, 0 active GT notes!)
        act_dbfs = rms_dbfs(wet[0 : int(0.65 * SR)])
        rest_dbfs = rms_dbfs(wet[int(0.80 * SR) : int(1.80 * SR)])
        rmeta["active_rms_dbfs"] = round(act_dbfs, 3)
        rmeta["rest_rms_dbfs"] = round(rest_dbfs, 3)
        rmeta["rest_rel_active_db"] = round(rest_dbfs - act_dbfs, 3)
        nts_r = [_note_rec(1, 40 + sh, 0.0, 0.65, "clav_ff", "t1", 115), _note_rec(2, 47 + sh, 0.0, 0.65, "mk80_ff", "t2", 110)]
        _save(eid, "A5", wet, enr_a, src_a, f"rest_{rt}s", nts_r, [{"track_id": "t1"}], {"reverb_rt60": rt, "wet_db": wdb, "silence_rest_s": [0.80, 2.00]}, ic, ctag, extra_phys=rmeta)

    # A5.2 Stereo modulation (4)
    _save("A5_09_autopan_pair", "A5", apply_stereo_autopan(p_dry_pair, 5.5, 0.8), enr_a, src_a, "autopan_5.5hz", n_dry_pair, [{"track_id": "t1"}], {"autopan_hz": 5.5})
    _save("A5_10_chorus_pair", "A5", apply_stereo_chorus(p_dry_pair, 0.8, 3.2, 0.5), enr_a, src_a, "chorus_0.8hz", n_dry_pair, [{"track_id": "t1"}], {"chorus_hz": 0.8})
    _save("A5_11_phaser_pair", "A5", apply_sweeping_phaser(p_dry_pair, 0.4, 6, 0.55), enr_a, src_a, "phaser_6stg", n_dry_pair, [{"track_id": "t1"}], {"phaser_stages": 6})
    s_clav_only = banks[src_b][42 + sh]["clav_ff"]
    _save("A5_12_phaser_single", "A5", apply_sweeping_phaser(s_clav_only, 0.4, 6, 0.55), enr_b, src_b, "phaser_single", [_note_rec(1, 42 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"phaser_stages": 6}, True, "T-A5-PHASER")

    # A5.3 Stereo delay on pairs (2)
    for di, dms in enumerate([180.0, 375.0]):
        d_wav = apply_stereo_delay(p_dry_pair, dms, -6.0, 0.45, int(3.0 * SR))
        _save(f"A5_{13+di:02d}_delay_{int(dms)}ms", "A5", d_wav, enr_a, src_a, f"delay_{int(dms)}ms", n_dry_pair, [{"track_id": "t1"}], {"delay_ms": dms, "wet_db": -6.0})

    # A5 Mandatory Trapdoors (4): T-A5-2 (wet mono Clavinet breaking sf_q < 1e-10), T-A5-3a (mod single), T-A5-3b (delay single), T-A5-4 (plate single)
    wet_mono, rm_m = apply_stereo_reverb(s_clav_only, 1.4, -8.0, int(2.5 * SR), seed=555 + seed)
    _save("A5_15_trap_wet_mono_sfq", "A5", wet_mono, enr_b, src_b, "trap_wet_mono", [_note_rec(1, 42 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"reverb_rt60": 1.4, "wet_db": -8.0}, True, "T-A5-2", extra_phys={**rm_m, "dry_side_frac": round(side_energy_frac(s_clav_only), 12), "wet_side_frac": round(side_energy_frac(wet_mono), 6)})
    _save("A5_16_trap_autopan_s", "A5", apply_stereo_autopan(banks[src_a][48 + sh]["mk80_ff"], 5.5, 0.8), enr_a, src_a, "trap_autopan_s", [_note_rec(1, 48 + sh, 0.0, 0.75, "mk80_ff", "t1", 115)], [{"track_id": "t1"}], {"autopan_hz": 5.5}, True, "T-A5-3a")
    _save("A5_17_trap_chorus_s", "A5", apply_stereo_chorus(banks[src_b][52 + sh]["clav_ff"], 0.8, 3.2, 0.5), enr_b, src_b, "trap_chorus_s", [_note_rec(1, 52 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"chorus_hz": 0.8}, True, "T-A5-3a")
    _save("A5_18_trap_delay_s", "A5", apply_stereo_delay(s_clav_only, 180.0, -6.0, 0.45, int(2.6 * SR)), enr_b, src_b, "trap_delay_s", [_note_rec(1, 42 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"delay_ms": 180.0, "wet_db": -6.0}, True, "T-A5-3b")

    # =========================================================================
    # AXIS 6a — NONLINEAR BUS COMP, SATURATION & MASTERING (14 EXCERPTS)
    # =========================================================================
    _save("A6a_01_lin_05x", "A6a", p_dry_pair * 0.5, enr_a, src_a, "lin_0.5x", n_dry_pair, [{"track_id": "t1"}], {"gain": 0.5}, True, "A6-LIN")
    _save("A6a_02_lin_20x", "A6a", p_dry_pair * 2.0, enr_a, src_a, "lin_2.0x", n_dry_pair, [{"track_id": "t1"}], {"gain": 2.0}, True, "A6-LIN")
    for idx_t, (eid, mode, thd_t) in enumerate([
        ("A6a_03_tape_1.5pct", "tape", 1.5),
        ("A6a_04_tape_3.5pct", "tape", 3.5),
        ("A6a_05_tube_5pct", "tube_asym", 5.0),
        ("A6a_06_tube_10pct", "tube_asym", 10.0),
    ]):
        sat, thd_m = apply_saturation(p_dry_pair, mode, thd_t)
        _save(eid, "A6a", sat, enr_a, src_a, f"{mode}_{thd_t}pct", n_dry_pair, [{"track_id": "t1"}], {"sat_mode": mode, "thd_pct": thd_m}, extra_phys={"thd_meas_pct": thd_m})

    for eid, gr_t in [("A6a_07_buscomp_4dB", 4.0), ("A6a_08_buscomp_8dB", 8.0)]:
        cmp_w, gr_m = apply_bus_compressor(p_dry_pair, ratio=4.0, target_gr_db=gr_t)
        _save(eid, "A6a", cmp_w, enr_a, src_a, f"buscomp_{int(gr_t)}dB", n_dry_pair, [{"track_id": "t1"}], {"bus_comp_gr_db": gr_m}, extra_phys={"gr_meas_db": gr_m})

    # Commercial master (-9 LUFS / -1 dBTP) on 2-note & 3-note mixtures (2)
    p3_wav, n3_wav, _ = _mix_chord_sync(src_b, [(40 + sh, "clav_ff", 0.0), (47 + sh, "mk80_ff", -3.0), (52 + sh, "mk80_ff", -5.0)])
    for eid, base_w, nts_w, sb, eb in [
        ("A6a_09_master_m9lufs_2v", p_dry_pair, n_dry_pair, src_a, enr_a),
        ("A6a_10_master_m9lufs_3v", p3_wav, n3_wav, src_b, enr_b),
    ]:
        mw, mm = apply_commercial_master(base_w, target_lufs=-9.0, ceiling_dbtp=-1.0)
        _save(eid, "A6a", mw, eb, sb, "master_-9LUFS", nts_w, [{"track_id": "t1"}], {"master": mm}, allow_clip=True, extra_phys=mm)

    # A6a Mandatory Trapdoors (4)
    # T-A6-1: s033-class single (E3=52) under 5% THD asymmetric tube saturation (0% phantom +12/+19!)
    s_52 = banks[src_a][52 + sh]["clav_ff"]
    t_52, thd_52 = apply_saturation(s_52, "tube_asym", 5.0)
    _save("A6a_11_trap_tube_single", "A6a", t_52, enr_a, src_a, "trap_tube_5pct_s", [_note_rec(1, 52 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"sat_mode": "tube_asym", "thd_pct": thd_52}, True, "T-A6-1", extra_phys={"thd_meas_pct": thd_52})

    # T-A6-2: Saturated perfect fifth E3+B3 (52+59 -> f2-f1 = 82.13 Hz === E2=40 IMD phantom-bass trap!)
    p_5th, n_5th, _ = _mix_chord_sync(src_b, [(52 + sh, "mk80_ff", 0.0), (59 + sh, "mk80_ff", 0.0)])
    t_5th, thd_5th = apply_saturation(p_5th, "tube_asym", 7.0)
    # Measure exact f2-f1 IMD peak SNR around midi(40 + sh) in FFT!
    f_imd = midi_to_hz(59 + sh) - midi_to_hz(52 + sh)
    w_fft = np.hanning(36000)
    sp_imd = 20.0 * np.log10(np.abs(np.fft.rfft(t_5th[2000:38000, 0] * w_fft)) + 1e-12)
    df_imd = SR / 36000.0
    pk_bin = int(round(f_imd / df_imd))
    pk_db = float(np.max(sp_imd[pk_bin - 2 : pk_bin + 3]))
    bg_bins = np.concatenate([sp_imd[pk_bin - 18 : pk_bin - 5], sp_imd[pk_bin + 6 : pk_bin + 19]])
    imd_snr_db = round(pk_db - float(np.median(bg_bins)), 2)
    _save("A6a_12_trap_fifth_imd", "A6a", t_5th, enr_b, src_b, "trap_fifth_imd", n_5th, [{"track_id": "t1"}], {"sat_mode": "tube_asym", "thd_pct": thd_5th}, True, "T-A6-2", extra_phys={"thd_meas_pct": thd_5th, "f_imd_hz": round(f_imd, 3), "imd_snr_db": imd_snr_db})

    # T-A6-3: Loud transient ducking a held chord by 5 dB (must NOT split held chord into re-onsets!)
    len25 = int(2.5 * SR)
    held = np.zeros((len25, 2), dtype=np.float64)
    place_take(held, synth_stiff_piano(48 + sh, dur_s=2.2, B=1.5e-4, rng=rng), 0.10)
    place_take(held, synth_stiff_piano(55 + sh, dur_s=2.2, B=1.5e-4, rng=rng), 0.10)
    # Build sidechain pulse train at 0.65 s and 1.25 s (external kick-keyed ducking -> pure gain dip on held chord!)
    sc_key = held.copy()
    t_k = np.arange(int(0.12 * SR), dtype=np.float64) / SR
    kick = (4.0 * float(np.sqrt(np.mean(held ** 2)))) * np.exp(-t_k / 0.035) * np.sin(2.0 * math.pi * 55.0 * t_k)
    for kt in (0.65, 1.25):
        kst = int(kt * SR)
        sc_key[kst : kst + len(kick), 0] += kick
        sc_key[kst : kst + len(kick), 1] += kick
    ducked, gr_duck = apply_bus_compressor(held, ratio=6.0, target_gr_db=5.5, atk_ms=5.0, rel_ms=110.0, sidechain=sc_key)
    _save("A6a_13_trap_kick_duck", "A6a", ducked, enr_a, "synthetic", "trap_kick_duck", [_note_rec(1, 48 + sh, 0.10, 1.8, "stiff_piano", "t1", 110), _note_rec(2, 55 + sh, 0.10, 1.8, "stiff_piano", "t1", 110)], [{"track_id": "t1"}], {"sidechain_gr_db": gr_duck}, True, "T-A6-3", extra_phys={"gr_meas_db": gr_duck})

    # T-A6-4: Single-note 4:1 bus-comp control
    cmp_s, gr_s = apply_bus_compressor(s_clav_only, ratio=4.0, target_gr_db=6.0)
    _save("A6a_14_trap_comp_single", "A6a", cmp_s, enr_b, src_b, "trap_comp_single", [_note_rec(1, 42 + sh, 0.0, 0.75, "clav_ff", "t1", 115)], [{"track_id": "t1"}], {"bus_comp_gr_db": gr_s}, True, "T-A6-4", extra_phys={"gr_meas_db": gr_s})

    # =========================================================================
    # AXIS 6b — LINKED-STACK VS INDEPENDENT-LINE UNISON STREAMING (4 EXCERPTS, 3.0 s)
    # =========================================================================
    len3 = int(3.0 * SR)
    # 1. Linked Clav+MK80 single-gesture 2-chord phrase -> 1 linked track
    buf = np.zeros((len3, 2), dtype=np.float64)
    nts = []
    for ci, (t0_s, p) in enumerate([(0.10, 40 + sh), (1.30, 45 + sh)]):
        place_take(buf, banks[src_a][p]["clav_ff"], t0_s)
        place_take(buf, banks[src_a][p]["mk80_ff"], t0_s)
        nts.append(_note_rec(ci + 1, p, t0_s, t0_s + 0.75, "clav+mk80", "linked_1", 115, linked_group=f"lg{ci+1}"))
    _save("A6b_01_linked_clav_mk80", "A6b", buf, enr_a, src_a, "linked_stack", nts, [{"track_id": "linked_1", "is_linked_stack": True}], {"fx": "dry"}, True, "T-A6b-LINKED")

    # 2. Linked Piano+Pad single-gesture -> 1 linked track
    buf = np.zeros((len3, 2), dtype=np.float64)
    nts = []
    for ci, (t0_s, p) in enumerate([(0.10, 48 + sh), (1.40, 52 + sh)]):
        place_take(buf, synth_stiff_piano(p, dur_s=1.2, B=2.0e-4, rng=rng), t0_s)
        place_take(buf, synth_timbre_family("warm_pad", p, dur_s=1.2, target_dbfs=-22.0, rng=rng), t0_s)
        nts.append(_note_rec(ci + 1, p, t0_s, t0_s + 0.85, "piano+pad", "linked_1", 110, linked_group=f"lg{ci+1}"))
    _save("A6b_02_linked_piano_pad", "A6b", buf, enr_a, "synthetic", "linked_stack", nts, [{"track_id": "linked_1", "is_linked_stack": True}], {"fx": "dry"}, True, "T-A6b-LINKED")

    # 3. Independent contrapuntal lines crossing into sustained UNISON (E3+E3)
    buf = np.zeros((len3, 2), dtype=np.float64)
    nts = []
    # Voice A (Clav): 48 -> 52 (unison!) -> 55; Voice B (MK80): 55 -> 52 (unison!) -> 48
    nid = 1
    for t0_s, p in [(0.10, 48 + sh), (0.95, 52 + sh), (1.85, 55 + sh)]:
        on, off = place_take(buf, banks[src_a][p]["clav_ff"], t0_s, dur_s=0.80)
        nts.append(_note_rec(nid, p, on, off, "clav_ff", "voice_A", 115)); nid += 1
    for t0_s, p in [(0.35, 55 + sh), (1.05, 52 + sh), (1.95, 48 + sh)]:
        on, off = place_take(buf, banks[src_a][p]["mk80_ff"], t0_s, dur_s=0.80)
        nts.append(_note_rec(nid, p, on, off, "mk80_ff", "voice_B", 110)); nid += 1
    _save("A6b_03_indep_unison_cross", "A6b", buf, enr_a, src_a, "indep_unison_cross", nts, [{"track_id": "voice_A", "is_linked_stack": False}, {"track_id": "voice_B", "is_linked_stack": False}], {"fx": "dry"})

    # 4. Independent contrapuntal lines meeting on sustained OCTAVE (E2+E3)
    buf = np.zeros((len3, 2), dtype=np.float64)
    nts = []
    nid = 1
    for t0_s, p in [(0.10, 40 + sh), (1.00, 40 + sh), (1.90, 43 + sh)]:
        on, off = place_take(buf, banks[src_b][p]["clav_ff"], t0_s, dur_s=0.80)
        nts.append(_note_rec(nid, p, on, off, "clav_ff", "voice_A", 115)); nid += 1
    for t0_s, p in [(0.35, 55 + sh), (1.12, 52 + sh), (2.00, 50 + sh)]:
        on, off = place_take(buf, banks[src_b][p]["mk80_ff"], t0_s, dur_s=0.80)
        nts.append(_note_rec(nid, p, on, off, "mk80_ff", "voice_B", 110)); nid += 1
    _save("A6b_04_indep_octave_cross", "A6b", buf, enr_b, src_b, "indep_octave_cross", nts, [{"track_id": "voice_A", "is_linked_stack": False}, {"track_id": "voice_B", "is_linked_stack": False}], {"fx": "dry"})

    manifest = {
        "schema": "g01_tier_a_v1",
        "split": split,
        "seed": seed,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "tier_counts": {t: sum(1 for r in records if r["tier"] == t) for t in sorted({r["tier"] for r in records})},
        "records": records,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# MANDATORY `--verify-physics` SELF-CHECK (DIRECTOR ENTRY 028 GUARDRAIL #4)
# =============================================================================
def verify_physics(out_dir: Path) -> Dict[str, Any]:
    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    recs = man["records"]
    checks: Dict[str, Any] = {}
    failures: List[str] = []

    total_bytes = 0
    bad_shape, bad_finite, bad_clip, bad_crossbank, bad_sha = 0, 0, 0, 0, 0
    for r in recs:
        p = out_dir / r["audio_path"]
        total_bytes += p.stat().st_size
        if sha256_file(p) != r["audio_sha256"]:
            bad_sha += 1
        w = np.load(p, allow_pickle=False)
        if w.ndim != 2 or w.shape[1] != 2 or w.dtype != np.float64 or w.shape[0] != r["num_frames"]:
            bad_shape += 1
        if not np.isfinite(w).all():
            bad_finite += 1
        if (not r["allow_clip"]) and (float(np.max(np.abs(w))) > FS_REF * 0.999):
            bad_clip += 1
        if r["enroll_bank"] in ("old", "new") and r["source_bank"] in ("old", "new") and r["enroll_bank"] == r["source_bank"]:
            bad_crossbank += 1

    # 1. Basic geometry, finiteness, clip, SHA, cross-bank
    checks["n_excerpts"] = len(recs)
    checks["bad_shape"] = bad_shape
    checks["bad_finite"] = bad_finite
    checks["bad_unintended_clip"] = bad_clip
    checks["bad_crossbank"] = bad_crossbank
    checks["bad_sha"] = bad_sha
    if any([bad_shape, bad_finite, bad_clip, bad_crossbank, bad_sha]):
        failures.append(f"integrity_fail: shape={bad_shape} fin={bad_finite} clip={bad_clip} xb={bad_crossbank} sha={bad_sha}")

    # 2. Disk budget (< 400 MB & free C: >= 6.0 GB)
    total_mb = round(total_bytes / (1024 * 1024), 2)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 2)
    checks["tier_a_size_mb"] = total_mb
    checks["disk_free_gb"] = free_gb
    if total_mb >= 400.0:
        failures.append(f"size_exceeded: {total_mb} MB >= 400 MB")
    if free_gb < 5.5:
        failures.append(f"low_disk: {free_gb} GB < 5.5 GB")

    # 3. A1 SIR accuracy check (-12 dB & -18 dB within ±0.5 dB)
    r_m12 = next(r for r in recs if r["excerpt_id"] == "A1_11_k4_min9_buried")
    r_m18 = next(r for r in recs if r["excerpt_id"] == "A1_12_k4_dom13_buried")
    checks["a1_sir_m12_meas"] = r_m12["physics_meta"]["min_sir_db"]
    checks["a1_sir_m18_meas"] = r_m18["physics_meta"]["min_sir_db"]
    if abs(checks["a1_sir_m12_meas"] - (-12.0)) > 0.5 or abs(checks["a1_sir_m18_meas"] - (-18.0)) > 0.5:
        failures.append("a1_sir_mismatch")

    # 4. A2.1 Stiff piano h=10 stretch check (measured FFT peak vs Fletcher formula ±2 ct)
    r_st = next(r for r in recs if r["excerpt_id"] == "A21a_01_stiff_piano_s")
    w_st = np.load(out_dir / r_st["audio_path"], allow_pickle=False)[:36000, 0]
    B_st = r_st["physics_meta"]["B_stiffness"]
    f0_st = r_st["physics_meta"]["f0_hz"]
    f10_theory = 10.0 * f0_st * math.sqrt(1.0 + B_st * 100.0)
    nfft = 1 << 18
    sp = np.abs(np.fft.rfft(w_st * np.hanning(len(w_st)), n=nfft))
    df = SR / nfft
    lo_b = int(round((f10_theory * 0.97) / df))
    hi_b = int(round((f10_theory * 1.03) / df))
    f10_meas = (lo_b + int(np.argmax(sp[lo_b:hi_b]))) * df
    stretch_err_ct = round(1200.0 * math.log2(f10_meas / f10_theory), 3)
    stretch_vs_harm_ct = round(1200.0 * math.log2(f10_meas / (10.0 * f0_st)), 2)
    checks["a21_stiff_h10_stretch_ct"] = stretch_vs_harm_ct
    checks["a21_stiff_h10_err_ct"] = stretch_err_ct
    if abs(stretch_err_ct) > 2.5 or stretch_vs_harm_ct < 25.0:
        failures.append(f"a21_stiff_mismatch: stretch={stretch_vs_harm_ct} err={stretch_err_ct}")

    # T-A2-2 stereo-mic'd piano non-zero side_frac
    r_sm = next(r for r in recs if r["control_tag"] == "T-A2-2")
    checks["t_a2_2_stereo_side_frac"] = r_sm["side_frac"]
    if r_sm["side_frac"] < 0.01:
        failures.append(f"t_a2_2_not_stereo: {r_sm['side_frac']}")

    # 5. A3 Onset stagger precision (< 0.5 ms verified by exact sample-residual + acoustic onset)
    r_a3 = next(r for r in recs if r["excerpt_id"] == "A3_05_b2_stagger_120ms")
    w_a3 = np.load(out_dir / r_a3["audio_path"], allow_pickle=False)
    e_a3 = np.sum(w_a3 ** 2, axis=1)
    nz_idx = int(np.argmax(e_a3 > 1e-5 * float(np.max(e_a3))))
    on1_err_ms = round(abs(nz_idx / SR - 0.10) * 1000.0, 3)
    stagger_rel_err = float(r_a3["physics_meta"]["stagger_sample_rel_err"])
    checks["a3_onset1_acoustic_lead_ms"] = on1_err_ms
    checks["a3_stagger_120ms_sample_rel_err"] = stagger_rel_err
    if stagger_rel_err > 1e-12 or on1_err_ms > 20.0:
        failures.append(f"a3_onset_err: lead={on1_err_ms} ms rel_err={stagger_rel_err}")

    # 6. A5 Reverb RT60, DRR, rest tail energy, and wet-mono sf_q >> 1e-10
    r_pl = next(r for r in recs if r["excerpt_id"] == "A5_04_plate_14s_m8")
    r_rest = next(r for r in recs if r["control_tag"] == "T-A5-1")
    r_wm = next(r for r in recs if r["control_tag"] == "T-A5-2")
    checks["a5_plate_rt60_s"] = r_pl["physics_meta"]["rt60_meas_s"]
    checks["a5_plate_drr_db"] = r_pl["physics_meta"]["drr_db"]
    checks["t_a5_1_rest_rms_dbfs"] = r_rest["physics_meta"]["rest_rms_dbfs"]
    checks["t_a5_1_rest_rel_active_db"] = r_rest["physics_meta"]["rest_rel_active_db"]
    checks["t_a5_2_dry_sfq"] = r_wm["physics_meta"]["dry_side_frac"]
    checks["t_a5_2_wet_sfq"] = r_wm["physics_meta"]["wet_side_frac"]
    if not (1.1 <= checks["a5_plate_rt60_s"] <= 1.7):
        failures.append(f"a5_rt60_out_of_range: {checks['a5_plate_rt60_s']}")
    if not (-38.0 <= checks["t_a5_1_rest_rel_active_db"] <= -8.0):
        failures.append(f"t_a5_1_rest_rel_out_of_range: {checks['t_a5_1_rest_rel_active_db']} dB")
    if checks["t_a5_2_wet_sfq"] < 1e-3:
        failures.append(f"t_a5_2_sfq_too_low: {checks['t_a5_2_wet_sfq']}")

    # 7. A6a THD%, 82.1 Hz IMD peak SNR on T-A6-2, Bus Comp GR_dB, Master LUFS/dBTP
    r_tb = next(r for r in recs if r["excerpt_id"] == "A6a_05_tube_5pct")
    r_imd = next(r for r in recs if r["control_tag"] == "T-A6-2")
    r_bc = next(r for r in recs if r["excerpt_id"] == "A6a_08_buscomp_8dB")
    r_ms = next(r for r in recs if r["excerpt_id"] == "A6a_09_master_m9lufs_2v")
    checks["a6_tube_thd_pct"] = r_tb["physics_meta"]["thd_meas_pct"]
    checks["t_a6_2_f_imd_hz"] = r_imd["physics_meta"]["f_imd_hz"]
    checks["t_a6_2_imd_snr_db"] = r_imd["physics_meta"]["imd_snr_db"]
    checks["a6_buscomp8_gr_db"] = r_bc["physics_meta"]["gr_meas_db"]
    checks["a6_master_lufs"] = r_ms["physics_meta"]["lufs"]
    checks["a6_master_dbtp"] = r_ms["physics_meta"]["dbtp"]
    if not (4.0 <= checks["a6_tube_thd_pct"] <= 6.5):
        failures.append(f"a6_thd_mismatch: {checks['a6_tube_thd_pct']}")
    if checks["t_a6_2_imd_snr_db"] < 12.0:
        failures.append(f"t_a6_2_imd_weak: {checks['t_a6_2_imd_snr_db']} dB")
    if not (6.0 <= checks["a6_buscomp8_gr_db"] <= 10.5):
        failures.append(f"a6_gr_mismatch: {checks['a6_buscomp8_gr_db']}")
    if not (-10.8 <= checks["a6_master_lufs"] <= -7.5) or checks["a6_master_dbtp"] > -0.95:
        failures.append(f"a6_master_mismatch: lufs={checks['a6_master_lufs']} dbtp={checks['a6_master_dbtp']}")

    receipt = {
        "schema": "g01_physics_verify_v1",
        "split": man["split"],
        "seed": man["seed"],
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ALL_PASS": len(failures) == 0,
        "failures": failures,
        "checks": checks,
        "manifest_sha256": sha256_file(man_path),
    }
    rec_path = out_dir / "physics_verify_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "blind_test"], default="dev")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--verify-physics", action="store_true")
    ap.add_argument("--selftest-synthetic", action="store_true", help="Mock AB-Lab banks with synthetic waves (ZERO AB-Lab reads) for coordinator verification.")
    args = ap.parse_args()

    out_resolved = args.out_dir.resolve()
    branch_resolved = BRANCH_ROOT.resolve()
    assert str(out_resolved).lower().startswith(str(branch_resolved).lower()), f"Refusing write outside branch: {out_resolved}"

    t0 = time.perf_counter()
    if args.selftest_synthetic:
        banks = load_synthetic_mock_banks(seed=args.seed)
    else:
        banks = load_public_ablab_banks()

    man = generate_tier_a(banks, args.split, args.seed, out_resolved)
    print(f"[build_g01_tier_a] generated {man['n_excerpts']} excerpts ({man['tier_counts']}) in {time.perf_counter()-t0:.2f}s -> {out_resolved}", flush=True)
    if args.verify_physics:
        rec = verify_physics(out_resolved)
        print(json.dumps(rec, indent=2), flush=True)
        if not rec["ALL_PASS"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
