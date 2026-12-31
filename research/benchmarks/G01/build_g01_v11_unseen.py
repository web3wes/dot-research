#!/usr/bin/env python3
"""Additive `dev`-only `Tier A v1.1-unseen-synth` Generator & Physics Verifier (`R71-Branch-G`, Entry 032).

STRICT GOVERNANCE & ISOLATION:
- Writes ONLY inside `R71-Branch-G/branch/benchmarks/G01/dev_v11_unseen/` (< 30 MB).
- NEVER modifies frozen `Tier A v1 dev` (`benchmarks/G01/dev/`) or sealed `Tier A/B blind_test`.
- 100% deterministic synthetic physical instruments (ZERO `AB-Lab` reads, ZERO private/blind access).
- Native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` in universal 24-bit PCM scale (`FS_REF = 8388608.0`).
- Verifies every physical property via `--verify-physics` (`physics_verify_receipt.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

SR = 48000
FS_REF = 8388608.0
DUR_S = 1.75
N_SAMP = int(round(DUR_S * SR))
ROOT = Path(r"<DOT_WORKSPACE>")
BRANCH_ROOT = ROOT / "R71-Branch-G" / "branch"


def midi_to_hz(m: float, a4_hz: float = 440.0) -> float:
    return float(a4_hz * (2.0 ** ((float(m) - 69.0) / 12.0)))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_dbfs(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return float(20.0 * np.log10(max(r, 1e-30) / FS_REF))


def peak_dbfs(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x)))
    return float(20.0 * np.log10(max(p, 1e-30) / FS_REF))


def side_energy_frac(x: np.ndarray) -> float:
    mid = (x[:, 0] + x[:, 1]) * (0.5 ** 0.5)
    side = (x[:, 0] - x[:, 1]) * (0.5 ** 0.5)
    em = float(np.sum(mid * mid))
    es = float(np.sum(side * side))
    return es / max(em + es, 1e-30)


def scale_to_dbfs(x: np.ndarray, target_dbfs: float, ref_slice: Optional[slice] = None) -> np.ndarray:
    seg = x[ref_slice] if ref_slice is not None else x
    cur = rms_dbfs(seg)
    gain = 10.0 ** ((target_dbfs - cur) / 20.0)
    return x * gain


def spectral_flatness_and_hf(x: np.ndarray, sl: slice = slice(int(0.05 * SR), int(0.65 * SR))) -> Tuple[float, float]:
    m = 0.5 * (x[sl, 0] + x[sl, 1])
    w = np.hanning(len(m))
    sp = np.abs(np.fft.rfft(m * w)) ** 2
    freqs = np.fft.rfftfreq(len(m), 1.0 / SR)
    band = (freqs >= 80.0) & (freqs <= 16000.0)
    p = np.maximum(sp[band], 1e-30)
    sfm = float(np.exp(np.mean(np.log(p))) / max(float(np.mean(p)), 1e-30))
    hf_share = float(np.sum(sp[freqs >= 5000.0]) / max(float(np.sum(sp[band])), 1e-30))
    return sfm, hf_share


def synth_stiff_string(
    pitch: float,
    B: float,
    unison_df: Tuple[float, ...] = (0.0,),
    stereo_mic: bool = False,
    p_exp: float = 1.05,
    pan: float = 0.0,
    target_dbfs: float = -24.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng(1)
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch)
    out = np.zeros((N_SAMP, 2), dtype=np.float64)
    atk = 1.0 - np.exp(-t / 0.003)
    damper = np.where(t <= 0.78, 1.0, np.exp(-(t - 0.78) / 0.22))
    max_h = min(28, int(19000.0 / max(f0, 15.0)))
    gl_pan = math.cos(0.25 * math.pi * (pan + 1.0))
    gr_pan = math.sin(0.25 * math.pi * (pan + 1.0))
    for u_idx, df in enumerate(unison_df):
        wu = 1.0 / len(unison_df)
        for h in range(1, max_h + 1):
            fh = h * (f0 + df) * math.sqrt(1.0 + B * h * h)
            if fh >= 0.45 * SR:
                break
            amp = wu * (1.0 / (h ** p_exp)) * math.exp(-0.045 * (h - 1))
            tau = max(0.09, 1.6 / (1.0 + 0.20 * (h - 1)))
            env = atk * np.exp(-t / tau) * damper
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            if stereo_mic:
                frac = min(1.0, math.log2(max(fh, 30.0) / 30.0) / 8.0)
                itd = (0.38e-3 * (1.0 - frac) + 0.10e-3 * frac) * (1.0 if u_idx % 2 == 0 else -0.6)
                ild = -2.2 * (1.0 - frac) + 2.4 * frac
                gl = 10.0 ** (-ild / 40.0)
                gr = 10.0 ** (+ild / 40.0)
                out[:, 0] += amp * gl * env * np.sin(2.0 * math.pi * fh * t + ph0)
                out[:, 1] += amp * gr * env * np.sin(2.0 * math.pi * fh * (t - itd) + ph0)
            else:
                s = amp * env * np.sin(2.0 * math.pi * fh * t + ph0)
                out[:, 0] += gl_pan * s
                out[:, 1] += gr_pan * s
    return scale_to_dbfs(out, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def synth_pick_pluck_with_noise(pitch: float, target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Bright plucked string with sustained broadband pick/air/scrape noise (SFM > 0.01, HF > 1%)."""
    base = synth_stiff_string(pitch, B=1.2e-4, p_exp=0.65, stereo_mic=True, target_dbfs=target_dbfs, rng=rng)
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    # Continuous bright pick/body/air floor + sharp attack scrape so sustained [0.05..0.65s] has SFM > 0.01 & HF > 1%
    wn = rng.normal(0.0, 1.0, size=(N_SAMP, 2))
    sos = signal.butter(4, [1800.0, 14500.0], btype="bandpass", fs=SR, output="sos")
    bn = signal.sosfilt(sos, wn, axis=0)
    env_n = (1.0 * np.exp(-t / 0.035) + 0.38 * np.exp(-t / 0.55)) * np.where(t <= 0.85, 1.0, np.exp(-(t - 0.85) / 0.15))
    bn = scale_to_dbfs(bn * env_n[:, None], target_dbfs - 8.5, slice(int(0.05 * SR), int(0.65 * SR)))
    return scale_to_dbfs(base + bn, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def synth_inharmonic_mallet(pitch: float, target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Percussive bar mallet with strong inharmonic overtone modes (1 : 2.52 : 3.18 : 5.43) + mallet thump (gt_06 analog)."""
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch)
    modes = [(1.0, 1.00, 0.55), (2.52, 0.42, 0.24), (3.18, 0.30, 0.18), (4.0, 0.18, 0.20), (5.43, 0.16, 0.12)]
    atk = 1.0 - np.exp(-t / 0.0012)
    out = np.zeros((N_SAMP, 2), dtype=np.float64)
    for ratio, amp, tau in modes:
        f = f0 * ratio
        if f >= 0.45 * SR:
            continue
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        itd = 0.18e-3 * (ratio / 3.0)
        env = atk * np.exp(-t / tau)
        out[:, 0] += amp * env * np.sin(2.0 * math.pi * f * t + ph)
        out[:, 1] += amp * env * np.sin(2.0 * math.pi * f * (t - itd) + ph)
    out = scale_to_dbfs(out, target_dbfs, slice(int(0.05 * SR), int(0.55 * SR)))
    wn = rng.normal(0.0, 1.0, size=(N_SAMP, 2))
    sos = signal.butter(4, [900.0, 9000.0], btype="bandpass", fs=SR, output="sos")
    thump = signal.sosfilt(sos, wn, axis=0) * (np.exp(-t / 0.025) + 0.18 * np.exp(-t / 0.30))[:, None]
    thump = scale_to_dbfs(thump, target_dbfs - 11.0, slice(int(0.05 * SR), int(0.65 * SR)))
    return scale_to_dbfs(out + thump, target_dbfs, slice(int(0.05 * SR), int(0.60 * SR)))


def synth_chip_pwm_sweep(pitches: List[int], target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Band-limited GameBoy/chip pulse wave with continuous PWM duty cycle sweep 12% -> 50% (gt_06 analog)."""
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    duty = 0.12 + 0.38 * (0.5 - 0.5 * np.cos(2.0 * math.pi * 1.1 * t))
    atk = 1.0 - np.exp(-t / 0.002)
    damper = np.where(t <= 0.80, 1.0, np.exp(-(t - 0.80) / 0.12))
    out = np.zeros((N_SAMP, 2), dtype=np.float64)
    for idx, p in enumerate(pitches):
        f0 = midi_to_hz(p)
        pan = -0.35 if idx == 0 else 0.35
        gl, gr = math.cos(0.25 * math.pi * (pan + 1.0)), math.sin(0.25 * math.pi * (pan + 1.0))
        max_h = min(24, int(17000.0 / f0))
        sig = np.zeros(N_SAMP, dtype=np.float64)
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        for h in range(1, max_h + 1):
            amp_h = (2.0 / (math.pi * h)) * np.sin(math.pi * h * duty)
            sig += amp_h * np.cos(2.0 * math.pi * h * f0 * t + ph0)
        sig *= atk * damper
        out[:, 0] += gl * sig
        out[:, 1] += gr * sig
    return scale_to_dbfs(out, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def synth_vcf_resonant_saw(pitches: List[int], target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Polyphonic band-limited saw triad swept through a time-varying resonant Q=5 low-pass VCF (400->3600 Hz)."""
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    atk = 1.0 - np.exp(-t / 0.005)
    damper = np.where(t <= 0.85, 1.0, np.exp(-(t - 0.85) / 0.18))
    fc_t = 400.0 * (9.0 ** np.clip(t / 0.70, 0.0, 1.0))  # 400 -> 3600 Hz sweep across sustain
    Q = 5.0
    out = np.zeros((N_SAMP, 2), dtype=np.float64)
    for idx, p in enumerate(pitches):
        f0 = midi_to_hz(p)
        pan = (idx - 1) * 0.3
        gl, gr = math.cos(0.25 * math.pi * (pan + 1.0)), math.sin(0.25 * math.pi * (pan + 1.0))
        max_h = min(30, int(17000.0 / f0))
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        sig = np.zeros(N_SAMP, dtype=np.float64)
        for h in range(1, max_h + 1):
            fh = h * f0
            # Exact analytical 2nd-order resonant LP magnitude response |H(fh; fc(t), Q)|
            r = fh / fc_t
            mag = 1.0 / np.sqrt((1.0 - r * r) ** 2 + (r / Q) ** 2)
            sig += (1.0 / h) * mag * np.sin(2.0 * math.pi * fh * t + ph0)
        sig *= atk * damper
        out[:, 0] += gl * sig
        out[:, 1] += gr * sig
    return scale_to_dbfs(out, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def synth_b3_4ft_gt_8ft(pitch: int, target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Single Hammond B3 tonewheel key where 4' (h=2) is +6 dB louder than 8' (h=1) — octave over-split trapdoor."""
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch)
    atk = 1.0 - np.exp(-t / 0.004)
    damper = np.where(t <= 0.80, 1.0, np.exp(-(t - 0.80) / 0.05))
    # Drawbar registration: 8'=0.50, 4'=1.00 (+6 dB!), 2-2/3'=0.45 (h=3), 2'=0.35 (h=4), 1-3/5'=0.22 (h=5), 1-1/3'=0.18 (h=6), 1'=0.15 (h=8)
    partials = [(1, 0.50), (2, 1.00), (3, 0.45), (4, 0.35), (5, 0.22), (6, 0.18), (8, 0.15)]
    sig = np.zeros(N_SAMP, dtype=np.float64)
    for h, amp in partials:
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += amp * np.sin(2.0 * math.pi * h * f0 * t + ph)
    sig *= atk * damper
    out = np.column_stack([sig, sig])
    return scale_to_dbfs(out, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def synth_vibrato_lead(pitch: int, vib_cents: float, target_dbfs: float, rng: np.random.Generator) -> np.ndarray:
    """Expressive bowed/synth solo lead with ±35 ct 5.5 Hz pitch vibrato (single-note semitone split trapdoor)."""
    t = np.arange(N_SAMP, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch)
    atk = 1.0 - np.exp(-t / 0.035)
    damper = np.where(t <= 0.85, 1.0, np.exp(-(t - 0.85) / 0.18))
    # Integrated instantaneous phase of f(t) = f0 * 2^((vib_cents/1200) * sin(2*pi*5.5*t))
    f_inst = f0 * (2.0 ** ((vib_cents / 1200.0) * np.sin(2.0 * math.pi * 5.5 * t)))
    phase = 2.0 * math.pi * np.cumsum(f_inst) / SR
    sig = np.zeros(N_SAMP, dtype=np.float64)
    for h in range(1, 13):
        if h * f0 >= 14000.0:
            break
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += (1.0 / (h ** 1.1)) * np.sin(h * phase + ph0)
    sig *= atk * damper
    out = np.column_stack([sig, sig * 0.96])
    return scale_to_dbfs(out, target_dbfs, slice(int(0.08 * SR), int(0.68 * SR)))


def apply_plate_hall(x: np.ndarray, rt60_s: float, wet_rel_db: float, rng: np.random.Generator) -> np.ndarray:
    ir_len = int(round(min(rt60_s * 1.1, 2.0) * SR))
    t = np.arange(ir_len, dtype=np.float64) / SR
    tau = rt60_s / math.log(1000.0)
    ir = np.zeros((ir_len, 2), dtype=np.float64)
    for ch in range(2):
        wn = rng.normal(0.0, 1.0, size=ir_len)
        sos = signal.butter(2, [180.0, 6500.0], btype="bandpass", fs=SR, output="sos")
        ir[:, ch] = signal.sosfilt(sos, wn) * np.exp(-t / tau)
    ir /= max(float(np.sqrt(np.mean(np.sum(ir ** 2, axis=0)))), 1e-12)
    wet = np.zeros_like(x)
    for ch in range(2):
        wet[:, ch] = signal.fftconvolve(x[:, ch], ir[:, ch], mode="full")[: len(x)]
    wet = scale_to_dbfs(wet, rms_dbfs(x) + wet_rel_db)
    return x + wet


def build_v11_unseen(out_dir: Path, seed: int = 20261217) -> Dict[str, Any]:
    out_resolved = out_dir.resolve()
    assert str(out_resolved).lower().startswith(str(BRANCH_ROOT.resolve()).lower()), f"Outside branch: {out_resolved}"
    audio_dir = out_resolved / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records: List[Dict[str, Any]] = []

    def _add(
        eid: str,
        pitches: List[int],
        wav: np.ndarray,
        axis_level: str,
        reg_group: str,
        is_ctrl: bool,
        ctrl_tag: Optional[str],
        physics_meta: Dict[str, Any],
    ) -> None:
        wav = np.asarray(wav, dtype=np.float64)
        assert wav.shape == (N_SAMP, 2) and np.all(np.isfinite(wav))
        # Ensure generous headroom (never clip!)
        pk = float(np.max(np.abs(wav)))
        if pk > FS_REF * 0.85:
            wav = wav * (FS_REF * 0.80 / pk)
        rel_p = f"audio/{eid}.npy"
        p_out = out_resolved / rel_p
        np.save(p_out, wav)
        sfm, hf = spectral_flatness_and_hf(wav)
        physics_meta = {**physics_meta, "sfm_sustain": round(sfm, 6), "hf_5k_share": round(hf, 6)}
        notes = [{"pitch_midi": int(k), "onset_s": 0.0, "offset_s": 0.78, "track": "unseen"} for k in sorted(pitches)]
        records.append({
            "excerpt_id": eid,
            "tier": "V11_UNSEEN",
            "axis_level": axis_level,
            "register_group": reg_group,
            "is_control": is_ctrl,
            "control_tag": ctrl_tag,
            "enroll_bank": "none",
            "source_bank": "synthetic_v11",
            "enroll_mode": "zero_shot",
            "sample_rate": SR,
            "num_frames": N_SAMP,
            "audio_path": rel_p,
            "audio_sha256": sha256_file(p_out),
            "rms_dbfs": round(rms_dbfs(wav), 3),
            "peak_dbfs": round(peak_dbfs(wav), 3),
            "side_frac": round(side_energy_frac(wav), 6),
            "allow_clip": False,
            "notes": notes,
            "processing_graph": {"type": axis_level},
            "physics_meta": physics_meta,
        })

    # 1. Sub-bass A0 (27.5 Hz)
    _add("V11_01_sub_a0_bass", [21], synth_stiff_string(21, B=1.8e-4, p_exp=0.85, stereo_mic=True, target_dbfs=-22.0, rng=rng),
         "reg_sub_a0", "extended_low", False, None, {"f0_hz": round(midi_to_hz(21), 3), "B_stiffness": 1.8e-4})

    # 2. Sub-bass fifth [24, 31] (C1 + G1)
    w2a = synth_stiff_string(24, B=1.5e-4, p_exp=0.90, pan=-0.2, target_dbfs=-24.0, rng=rng)
    w2b = synth_stiff_string(31, B=1.8e-4, p_exp=0.90, pan=0.2, target_dbfs=-25.0, rng=rng)
    _add("V11_02_sub_c1_g1_dyad", [24, 31], w2a + w2b,
         "reg_sub_dyad", "extended_low", False, None, {"f0_pair_hz": [round(midi_to_hz(24), 3), round(midi_to_hz(31), 3)]})

    # 3. Treble C8 (4186.01 Hz)
    _add("V11_03_treble_c8_bell", [108], synth_stiff_string(108, B=5.0e-5, p_exp=1.3, stereo_mic=True, target_dbfs=-22.0, rng=rng),
         "reg_treble_c8", "extended_high", False, None, {"f0_hz": round(midi_to_hz(108), 3)})

    # 4. Treble dyad [86, 93] (D6 + A6)
    w4a = synth_stiff_string(86, B=1.0e-4, p_exp=1.1, pan=-0.25, target_dbfs=-24.0, rng=rng)
    w4b = synth_stiff_string(93, B=1.0e-4, p_exp=1.1, pan=0.25, target_dbfs=-25.0, rng=rng)
    _add("V11_04_treble_d6_a6_dyad", [86, 93], w4a + w4b,
         "reg_treble_dyad", "extended_high", False, None, {"f0_pair_hz": [round(midi_to_hz(86), 3), round(midi_to_hz(93), 3)]})

    # 5. Bright plucked string with broadband pick/scrape noise (SFM > 0.01, HF > 1%)
    _add("V11_05_pick_pluck_noise", [45], synth_pick_pluck_with_noise(45, target_dbfs=-22.0, rng=rng),
         "broadband_pick_noise", "mid", False, None, {"instrument": "bright_pluck_with_noise"})

    # 6. Percussive inharmonic mallet bar (1 : 2.52 : 3.18) + thump (gt_06 analog)
    _add("V11_06_mallet_inharmonic", [64], synth_inharmonic_mallet(64, target_dbfs=-22.0, rng=rng),
         "inharmonic_mallet", "mid_high", False, None, {"mode_ratios": [1.0, 2.52, 3.18, 4.0, 5.43]})

    # 7. GameBoy/Chip PWM duty sweep dyad [52, 59] (gt_06 analog)
    _add("V11_07_chip_pwm_sweep", [52, 59], synth_chip_pwm_sweep([52, 59], target_dbfs=-22.0, rng=rng),
         "chip_pwm_sweep", "mid", False, None, {"duty_range": [0.12, 0.50]})

    # 8. Resonant Q=5 VCF low-pass sweep saw triad [48, 55, 60]
    _add("V11_08_vcf_resonant_sweep", [48, 55, 60], synth_vcf_resonant_saw([48, 55, 60], target_dbfs=-22.0, rng=rng),
         "vcf_resonant_sweep", "mid", False, None, {"fc_range_hz": [400.0, 3600.0], "Q": 5.0})

    # 9. Buried -15 dB dark unseen dyad under bright saw [43, 50]
    w9a = synth_stiff_string(43, B=1.0e-4, p_exp=0.65, pan=-0.15, target_dbfs=-20.0, rng=rng)
    w9b = synth_stiff_string(50, B=5.0e-5, p_exp=2.20, pan=0.25, target_dbfs=-35.0, rng=rng)
    _add("V11_09_buried_m15_unseen_dyad", [43, 50], w9a + w9b,
         "buried_m15_dyad", "mid", False, None, {"sir_db": -15.0})

    # 10. Buried -15 dB stereo unseen octave over bright mono saw [40, 52]
    w10a = synth_stiff_string(40, B=1.0e-4, p_exp=0.70, pan=0.0, target_dbfs=-20.0, rng=rng)
    w10b = synth_stiff_string(52, B=8.0e-5, p_exp=1.60, stereo_mic=True, target_dbfs=-35.0, rng=rng)
    _add("V11_10_buried_m15_unseen_oct", [40, 52], w10a + w10b,
         "buried_m15_octave", "low_mid", False, None, {"sir_db": -15.0})

    # 11. K=4 unseen stiff-string 3-string stereo grand piano chord [40, 47, 52, 56]
    w11 = sum(
        synth_stiff_string(k, B=3.5e-4, unison_df=(-0.35, 0.0, 0.42), stereo_mic=True, p_exp=1.1, target_dbfs=-26.0 - 1.5 * i, rng=rng)
        for i, k in enumerate([40, 47, 52, 56])
    )
    _add("V11_11_stiff_piano_k4_chord", [40, 47, 52, 56], w11,
         "stiff_piano_k4", "mid", False, None, {"B_stiffness": 3.5e-4, "n_strings_per_key": 3})

    # 12. CONTROL TRAPDOOR: B3 single where 4' (h=2) is +6 dB > 8' (h=1) [45]
    _add("V11_12_trap_b3_4ft_gt_8ft", [45], synth_b3_4ft_gt_8ft(45, target_dbfs=-22.0, rng=rng),
         "trap_b3_4ft_gt_8ft", "mid", True, "T-V11-B3-4GT8", {"h2_minus_h1_db": 6.02})

    # 13. CONTROL TRAPDOOR: Expressive ±35 ct 5.5 Hz vibrato single [62]
    _add("V11_13_trap_vibrato_35ct", [62], synth_vibrato_lead(62, vib_cents=35.0, target_dbfs=-22.0, rng=rng),
         "trap_vibrato_35ct", "mid_high", True, "T-V11-VIB35", {"vib_cents": 35.0, "vib_hz": 5.5})

    # 14. Wet Plate/Hall unseen octave pair [45, 57]
    w14_dry = (
        synth_stiff_string(45, B=1.2e-4, p_exp=0.95, pan=-0.2, target_dbfs=-24.0, rng=rng)
        + synth_stiff_string(57, B=1.2e-4, p_exp=1.05, pan=0.2, target_dbfs=-26.0, rng=rng)
    )
    w14 = apply_plate_hall(w14_dry, rt60_s=1.6, wet_rel_db=-8.0, rng=rng)
    _add("V11_14_wet_hall_oct_unseen", [45, 57], w14,
         "wet_oct_unseen", "mid", False, None, {"rt60_s": 1.6, "wet_rel_db": -8.0})

    man = {
        "schema": "g01_tier_a_v11_unseen_dev_v1",
        "split": "dev_v11_unseen",
        "seed": seed,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "records": records,
    }
    (out_resolved / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def verify_physics_v11(out_dir: Path) -> Dict[str, Any]:
    man_p = out_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    recs = man["records"]
    failures: List[str] = []
    total_bytes = 0
    bad_shape = bad_fin = bad_clip = bad_sha = 0
    for r in recs:
        p = out_dir / r["audio_path"]
        total_bytes += p.stat().st_size
        if sha256_file(p) != r["audio_sha256"]:
            bad_sha += 1
        w = np.load(p, allow_pickle=False)
        if w.shape != (N_SAMP, 2) or w.dtype != np.float64:
            bad_shape += 1
        if not np.all(np.isfinite(w)):
            bad_fin += 1
        if float(np.max(np.abs(w))) > FS_REF * 0.999:
            bad_clip += 1

    size_mb = round(total_bytes / (1024 * 1024), 2)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 2)
    if any([bad_shape, bad_fin, bad_clip, bad_sha]):
        failures.append(f"integrity_fail:{bad_shape},{bad_fin},{bad_clip},{bad_sha}")
    if size_mb >= 30.0:
        failures.append(f"size_exceeded:{size_mb}MB")
    if free_gb < 5.0:
        failures.append(f"low_disk:{free_gb}GB")

    r_pick = next(r for r in recs if r["excerpt_id"] == "V11_05_pick_pluck_noise")
    if r_pick["physics_meta"]["sfm_sustain"] < 0.01 or r_pick["physics_meta"]["hf_5k_share"] < 0.01:
        failures.append(f"pick_noise_too_clean:{r_pick['physics_meta']}")

    # Verify A0=27.5 Hz & C8=4186 Hz exact spectral peaks
    for eid, f_exp in (("V11_01_sub_a0_bass", midi_to_hz(21)), ("V11_03_treble_c8_bell", midi_to_hz(108))):
        r = next(x for x in recs if x["excerpt_id"] == eid)
        w = np.load(out_dir / r["audio_path"], allow_pickle=False)[:36000, 0]
        nfft = 1 << 18
        sp = np.abs(np.fft.rfft(w * np.hanning(len(w)), n=nfft))
        df = SR / nfft
        lo = max(1, int(round(f_exp * 0.95 / df)))
        hi = int(round(f_exp * 1.05 / df))
        f_meas = (lo + int(np.argmax(sp[lo:hi]))) * df
        if abs(1200.0 * math.log2(f_meas / f_exp)) > 5.0:
            failures.append(f"freq_mismatch_{eid}:{f_meas:.2f}vs{f_exp:.2f}")

    # Verify B3 4' > 8' by >= +4 dB
    r_b3 = next(x for x in recs if x["excerpt_id"] == "V11_12_trap_b3_4ft_gt_8ft")
    w_b3 = np.load(out_dir / r_b3["audio_path"], allow_pickle=False)[4000:32000, 0]
    nfft = 1 << 16
    sp = np.abs(np.fft.rfft(w_b3 * np.hanning(len(w_b3)), n=nfft)) ** 2
    df = SR / nfft
    f1, f2 = midi_to_hz(45), 2.0 * midi_to_hz(45)
    p1 = float(np.max(sp[int((f1 - 5) / df) : int((f1 + 5) / df) + 1]))
    p2 = float(np.max(sp[int((f2 - 5) / df) : int((f2 + 5) / df) + 1]))
    b3_diff_db = round(10.0 * math.log10(p2 / max(p1, 1e-30)), 2)
    if b3_diff_db < 4.5:
        failures.append(f"b3_h2_not_louder:{b3_diff_db}")

    # Verify V11_06 mallet f0=329.6 Hz peak SNR >= +15 dB above flanking noise (Entry 034 Bug #4 guard!)
    r_mal = next(r for r in recs if r["excerpt_id"] == "V11_06_mallet_inharmonic")
    w_mal = np.load(out_dir / r_mal["audio_path"], allow_pickle=False)[2400:26400, 0]
    nfft_m = 1 << 16
    sp_m = np.abs(np.fft.rfft(w_mal * np.hanning(len(w_mal)), n=nfft_m)) ** 2
    df_m = SR / nfft_m
    f64 = midi_to_hz(64)
    p_sig = float(np.max(sp_m[int((f64 - 8) / df_m) : int((f64 + 8) / df_m) + 1]))
    p_flk = float(np.median(np.concatenate([
        sp_m[int((f64 - 45) / df_m) : int((f64 - 20) / df_m)],
        sp_m[int((f64 + 20) / df_m) : int((f64 + 45) / df_m)],
    ])))
    mal_f0_snr_db = round(10.0 * math.log10(p_sig / max(p_flk, 1e-30)), 2)
    if mal_f0_snr_db < 15.0:
        failures.append(f"mallet_f0_snr_too_low:{mal_f0_snr_db}")

    receipt = {
        "schema": "g01_v11_unseen_physics_verify_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ALL_PASS": len(failures) == 0,
        "failures": failures,
        "checks": {
            "n_excerpts": len(recs),
            "size_mb": size_mb,
            "disk_free_gb": free_gb,
            "pick_sfm_sustain": r_pick["physics_meta"]["sfm_sustain"],
            "pick_hf_5k_share": r_pick["physics_meta"]["hf_5k_share"],
            "mallet_f0_snr_db": mal_f0_snr_db,
            "b3_h2_minus_h1_db": b3_diff_db,
            "v11_14_wet_side_frac": next(x for x in recs if x["excerpt_id"] == "V11_14_wet_hall_oct_unseen")["side_frac"],
        },
        "manifest_sha256": sha256_file(man_p),
    }
    (out_dir / "physics_verify_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=BRANCH_ROOT / "benchmarks" / "G01" / "dev_v11_unseen")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()
    man = build_v11_unseen(args.out_dir, seed=args.seed)
    print(f"[build_g01_v11_unseen] generated {man['n_excerpts']} excerpts -> {args.out_dir}", flush=True)
    if args.verify_physics:
        rec = verify_physics_v11(args.out_dir)
        print(json.dumps(rec, indent=2), flush=True)
        if not rec["ALL_PASS"]:
            sys.exit(2)


if __name__ == "__main__":
    main()
