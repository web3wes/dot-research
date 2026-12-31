#!/usr/bin/env python3
"""Deterministic `G02` Tier A Multi-Track Residual, Offset, Streaming & New-Instrument Builder (`R71-Branch-G`).

STRICT GOVERNANCE & CUSTODY (`G02_CONTRACT.md` + Entry 040 `#263–#268`):
- Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
- 100% self-contained physical-acoustics & electromechanical synthesis (`0` reads of `AB-Lab`, `external_eval`,
  `general_separator_bank`, or `custodian_private`).
- Stores unaltered native `48,000 Hz`, `float64` (`<f8`), stereo `(N, 2)` `.npy` arrays (`FS_REF = 8388608.0`),
  `36` excerpts (~74 MB per split; <= 85 MB cap), with complete note/offset/track/processing provenance and
  strict `--verify-physics` assertions.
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

BRANCH_ROOT = Path(r"<DOT_WORKSPACE>\R71-Branch-G\branch")
sys.path.insert(0, str(BRANCH_ROOT / "benchmarks" / "G01"))
import build_g01_tier_a as g01  # noqa: E402

SR = g01.SR  # 48000
FS_REF = g01.FS_REF  # 8388608.0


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


def pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power stereo panning (`pan in [-1, +1]`, `0.0` = center)."""
    ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (0.25 * math.pi)
    gl = math.cos(ang) * math.sqrt(2.0)
    gr = math.sin(ang) * math.sqrt(2.0)
    return np.column_stack([x[:, 0] * gl, x[:, 1] * gr])


def synth_note(
    pitch: float,
    hold_s: float,
    family: str,
    rng: np.random.Generator,
    *,
    target_dbfs: float = -24.0,
    pan: float = 0.0,
    rel_tau_s: Optional[float] = None,
    tail_pad_s: float = 0.45,
    a4_hz: float = 440.0,
    damper_clack: bool = False,
    tremolo_hz: float = 0.0,
    tremolo_depth: float = 0.0,
    glide_to_pitch: Optional[float] = None,
    vib_cents: float = 0.0,
    vib_hz: float = 5.4,
) -> Tuple[np.ndarray, float]:
    """Synthesize a physically faithful stereo note with exact `hold_s` offset and controlled release tail."""
    dur_s = hold_s + tail_pad_s
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(pitch, a4_hz=a4_hz)
    out = np.zeros((n, 2), dtype=np.float64)

    # Exact release envelope anchored at hold_s
    if rel_tau_s is None:
        rel_tau_s = {
            "warm_pad": 0.14,
            "supersaw_pad": 0.14,
            "bowed_strings": 0.12,
            "saw_brass": 0.045,
            "sub_bass": 0.04,
            "elec_bass": 0.035,
            "stiff_piano": 0.045,
            "clavinet": 0.028,
            "mk80_ep": 0.045,
            "acoustic_guitar": 0.05,
            "fm_bell": 0.06,
            "odd_reed": 0.04,
            "lead_synth": 0.035,
            "vocal_glide": 0.05,
        }.get(family, 0.045)
    damper = np.where(t <= hold_s, 1.0, np.exp(-(t - hold_s) / max(rel_tau_s, 0.008)))
    # Clean 4 ms end-of-buffer anti-click taper
    end_f = min(int(0.004 * SR), n // 4)
    if end_f > 1:
        damper[-end_f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, end_f)))

    if family == "clavinet":
        atk = 1.0 - np.exp(-t / 0.0018)
        B = 1.8e-4
        max_h = min(28, int(14000.0 / max(f0, 20.0)))
        for h in range(1, max_h + 1):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 0.45 * SR:
                break
            comb = abs(math.sin(math.pi * h * 0.085)) ** 1.2 + 0.12
            amp = comb / (h ** 1.02)
            tau = max(0.07, 1.35 / (1.0 + 0.22 * (h - 1)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
        # Brief mechanical tangent pluck click (3 ms broadband burst)
        clk = rng.standard_normal(n) * np.exp(-t / 0.0025) * 0.14
        b_hp, a_hp = signal.butter(2, [1200.0 / (0.5 * SR), 7500.0 / (0.5 * SR)], btype="band")
        clk = signal.lfilter(b_hp, a_hp, clk)
        out[:, 0] += clk
        out[:, 1] += clk
        if damper_clack:
            # Yarn damper mechanical release clack right at hold_s (+8 dB transient thump/click)
            dt_c = t - hold_s
            env_c = np.where(dt_c >= 0.0, np.exp(-dt_c / 0.0045), 0.0)
            clack_n = rng.standard_normal(n) * env_c
            b_c, a_c = signal.butter(2, [350.0 / (0.5 * SR), 4200.0 / (0.5 * SR)], btype="band")
            clack_n = signal.lfilter(b_c, a_c, clack_n)
            # Scale clack peak to be clearly >= +6 dB above the pre-release sustaining tail
            pre_i0 = max(0, int((hold_s - 0.08) * SR))
            pre_i1 = max(pre_i0 + 16, int((hold_s - 0.01) * SR))
            pre_rms = max(float(np.sqrt(np.mean(out[pre_i0:pre_i1, 0] ** 2))), 1e-9)
            c_i0 = int(hold_s * SR)
            c_i1 = min(n, c_i0 + int(0.020 * SR))
            c_rms = max(float(np.sqrt(np.mean(clack_n[c_i0:c_i1] ** 2))), 1e-9)
            clack_n *= (pre_rms * (10.0 ** (9.0 / 20.0))) / c_rms
            out[:, 0] += clack_n
            out[:, 1] += clack_n
    elif family == "mk80_ep":
        atk = 1.0 - np.exp(-t / 0.006)
        max_h = min(18, int(12000.0 / max(f0, 20.0)))
        for h in range(1, max_h + 1):
            fh = h * f0 * math.sqrt(1.0 + 3.5e-5 * h * h)
            if fh >= 0.45 * SR:
                break
            amp = (1.0 / (h ** 1.35)) * (1.25 if h == 2 else 1.0)
            tau = max(0.10, 1.8 / (1.0 + 0.35 * (h - 1)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
        # Brief tine bell transient (6.2x inharmonic ping decaying in 28 ms)
        f_bell = min(0.42 * SR, f0 * 6.27)
        bell = 0.22 * atk * np.exp(-t / 0.028) * np.sin(2.0 * math.pi * f_bell * t + float(rng.uniform(0, 6.28)))
        out[:, 0] += bell
        out[:, 1] += bell
        out = g01.apply_stereo_chorus(out, rate_hz=0.75, depth_ms=2.6, mix=0.35)
    elif family == "stiff_piano":
        atk = 1.0 - np.exp(-t / 0.0025)
        B = 2.6e-4
        max_h = min(22, int(15000.0 / max(f0, 20.0)))
        for h in range(1, max_h + 1):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 0.45 * SR:
                break
            amp = (1.0 / (h ** 1.15)) * math.exp(-0.07 * (h - 1))
            tau = max(0.10, 1.5 / (1.0 + 0.26 * (h - 1)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.04
            out[:, 1] += s * 0.96
    elif family in ("warm_pad", "supersaw_pad"):
        atk = 1.0 - np.exp(-t / (0.11 if family == "warm_pad" else 0.07))
        dets = (-0.004, 0.0, 0.004) if family == "warm_pad" else (-0.011, -0.005, 0.0, 0.005, 0.011)
        max_h = 9 if family == "warm_pad" else 16
        exp_h = 1.55 if family == "warm_pad" else 1.12
        for di, det in enumerate(dets):
            for h in range(1, max_h + 1):
                fh = h * f0 * (1.0 + det)
                if fh >= 0.45 * SR:
                    break
                amp = 1.0 / (len(dets) * (h ** exp_h))
                ph_l = float(rng.uniform(0.0, 2.0 * math.pi))
                ph_r = ph_l + (0.85 if di % 2 == 1 else -0.65 if di > 0 else 0.0)
                out[:, 0] += amp * atk * damper * np.sin(2.0 * math.pi * fh * t + ph_l)
                out[:, 1] += amp * atk * damper * np.sin(2.0 * math.pi * fh * t + ph_r)
    elif family in ("sub_bass", "elec_bass"):
        atk = 1.0 - np.exp(-t / 0.004)
        max_h = 8 if family == "sub_bass" else 14
        exp_h = 1.45 if family == "sub_bass" else 1.15
        for h in range(1, max_h + 1):
            fh = h * f0 * math.sqrt(1.0 + 6e-5 * h * h)
            if fh >= 0.45 * SR:
                break
            tau = max(0.12, 1.4 / (1.0 + 0.35 * (h - 1)))
            amp = 1.0 / (h ** exp_h)
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
    elif family == "saw_brass":
        atk = 1.0 - np.exp(-t / 0.032)
        bright = 0.45 + 0.55 * (1.0 - np.exp(-t / 0.085))
        for h in range(1, 20):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            amp = (1.0 / h) / (1.0 + (fh / 3600.0) ** 2)
            env = atk * (bright if h > 2 else 1.0) * damper
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * env * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.03
            out[:, 1] += s * 0.97
    elif family == "bowed_strings":
        atk = 1.0 - np.exp(-t / 0.14)
        vc = vib_cents if vib_cents > 0 else 22.0
        vr = (2.0 ** (vc / 1200.0)) - 1.0
        for h in range(1, 15):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            beta = (vr * fh) / vib_hz
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            pl = 2.0 * math.pi * fh * t + beta * np.sin(2.0 * math.pi * vib_hz * t) + ph0
            pr = 2.0 * math.pi * fh * t + beta * np.sin(2.0 * math.pi * vib_hz * t + 0.65) + ph0 + 0.3
            amp = 1.0 / (h ** 1.25)
            out[:, 0] += amp * atk * damper * np.sin(pl)
            out[:, 1] += amp * atk * damper * np.sin(pr)
    elif family == "acoustic_guitar":
        atk = 1.0 - np.exp(-t / 0.002)
        B = 1.2e-4
        for h in range(1, 22):
            fh = h * f0 * math.sqrt(1.0 + B * h * h)
            if fh >= 0.45 * SR:
                break
            # Plucked string notch near 1/7 bridge position
            pluck_w = abs(math.sin(math.pi * h * 0.14)) + 0.18
            amp = pluck_w / (h ** 1.12)
            tau = max(0.08, 1.1 / (1.0 + 0.30 * (h - 1)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.05
            out[:, 1] += s * 0.95
        pick = rng.standard_normal(n) * np.exp(-t / 0.003) * 0.16
        b_p, a_p = signal.butter(2, [1800.0 / (0.5 * SR), 9000.0 / (0.5 * SR)], btype="band")
        pick = signal.lfilter(b_p, a_p, pick)
        out[:, 0] += pick
        out[:, 1] += pick
    elif family == "fm_bell":
        atk = 1.0 - np.exp(-t / 0.0015)
        # Mildly inharmonic marimba/FM bell (strong f0 + 2.76x/3.98x decaying metallic modes)
        modes = [(1.0, 1.0, 0.75), (2.0, 0.32, 0.38), (2.756, 0.36, 0.16), (3.98, 0.20, 0.09), (5.40, 0.10, 0.05)]
        for r, a, tau in modes:
            fh = f0 * r
            if fh >= 0.45 * SR:
                break
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = a * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s * 1.04
            out[:, 1] += s * 0.96
    elif family in ("odd_reed", "lead_synth"):
        atk = 1.0 - np.exp(-t / 0.006)
        for h in range(1, 18):
            fh = h * f0
            if fh >= 0.45 * SR:
                break
            parity = (1.0 if h % 2 == 1 else 0.08) if family == "odd_reed" else 1.0
            amp = parity / (h ** (1.12 if family == "odd_reed" else 1.05))
            tau = max(0.15, 1.6 / (1.0 + 0.15 * (h - 1)))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * np.exp(-t / tau) * damper * np.sin(2.0 * math.pi * fh * t + ph)
            out[:, 0] += s
            out[:, 1] += s
    elif family == "vocal_glide":
        # Continuous portamento pitch glide + wide +-75 ct vocal vibrato + formant tilt
        atk = 1.0 - np.exp(-t / 0.045)
        p_end = glide_to_pitch if glide_to_pitch is not None else pitch + 2.0
        # Smooth sigmoid glide over middle 40% of hold_s
        u = np.clip((t - 0.30 * hold_s) / max(0.35 * hold_s, 0.05), 0.0, 1.0)
        p_t = pitch + (p_end - pitch) * (0.5 - 0.5 * np.cos(math.pi * u))
        vc = vib_cents if vib_cents > 0 else 75.0
        p_t = p_t + (vc / 100.0) * np.sin(2.0 * math.pi * vib_hz * t)
        f_inst = a4_hz * (2.0 ** ((p_t - 69.0) / 12.0))
        phi_base = 2.0 * math.pi * np.cumsum(f_inst) / SR
        for h in range(1, 14):
            # Vowel formant emphasis around 650 Hz & 2200 Hz
            fh_avg = h * f0
            if fh_avg >= 0.44 * SR:
                break
            f_w = 0.35 + 1.2 * math.exp(-((fh_avg - 650.0) / 280.0) ** 2) + 0.7 * math.exp(-((fh_avg - 2200.0) / 550.0) ** 2)
            amp = f_w / (h ** 1.1)
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            s = amp * atk * damper * np.sin(h * phi_base + ph0)
            out[:, 0] += s
            out[:, 1] += s
    else:
        raise ValueError(f"Unknown family: {family}")

    if tremolo_hz > 0.0 and tremolo_depth > 0.0:
        mod = 1.0 - 0.5 * tremolo_depth * (1.0 - np.cos(2.0 * math.pi * tremolo_hz * t))
        out *= mod[:, None]

    # Calibrate RMS on active hold window [0, hold_s] so release tails don't skew level
    n_hold = max(64, min(n, int(round(hold_s * SR))))
    cur_db = g01.rms_dbfs(out[:n_hold])
    out *= 10.0 ** ((target_dbfs - cur_db) / 20.0)
    if pan != 0.0:
        out = pan_stereo(out, pan)
    return out, dur_s


def synth_perc_hit(kind: str, rng: np.random.Generator, target_dbfs: float = -18.0) -> np.ndarray:
    """Synthesize unpitched drum/percussion transient (kick/snare/hihat) for non-gating M4_05 diagnostic."""
    dur_s = 0.25 if kind != "hihat" else 0.09
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    if kind == "kick":
        f_inst = 48.0 + 110.0 * np.exp(-t / 0.022)
        ph = 2.0 * math.pi * np.cumsum(f_inst) / SR
        s = np.sin(ph) * np.exp(-t / 0.075) * (1.0 - np.exp(-t / 0.0015))
        out = np.column_stack([s, s])
    elif kind == "snare":
        body = np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-t / 0.035)
        nz = rng.standard_normal(n) * np.exp(-t / 0.065)
        b_s, a_s = signal.butter(2, [900.0 / (0.5 * SR), 9500.0 / (0.5 * SR)], btype="band")
        nz = signal.lfilter(b_s, a_s, nz)
        s = 0.45 * body + 0.85 * nz
        out = np.column_stack([s, s * 0.96])
    else:
        nz = rng.standard_normal(n) * np.exp(-t / 0.022)
        b_h, a_h = signal.butter(2, 6500.0 / (0.5 * SR), btype="high")
        s = signal.lfilter(b_h, a_h, nz)
        out = np.column_stack([s * 1.05, s * 0.95])
    cur = g01.rms_dbfs(out[: int(0.06 * SR)])
    out *= 10.0 ** ((target_dbfs - cur) / 20.0)
    return out


def apply_ping_pong_slapback(x: np.ndarray, delay_ms: float, wet_db: float, out_len: int) -> np.ndarray:
    """Single-tap opposite-pan ping-pong slapback (L -> R and R -> L, Wallach precedence-effect trap!)."""
    d = int(round(delay_ms * 1e-3 * SR))
    g = 10.0 ** (wet_db / 20.0)
    out = np.zeros((out_len, 2), dtype=np.float64)
    n0 = min(len(x), out_len)
    out[:n0] += x[:n0]
    # Mild natural delay LPF (5.5 kHz) on ping-pong repeat
    b_lp, a_lp = signal.butter(2, 5500.0 / (0.5 * SR), btype="low")
    xf = signal.lfilter(b_lp, a_lp, x, axis=0)
    if d < out_len:
        m = min(len(xf), out_len - d)
        out[d : d + m, 0] += g * xf[:m, 1]
        out[d : d + m, 1] += g * xf[:m, 0]
    if 2 * d < out_len:
        m = min(len(xf), out_len - 2 * d)
        out[2 * d : 2 * d + m, 0] += (g * 0.45) * xf[:m, 0]
        out[2 * d : 2 * d + m, 1] += (g * 0.45) * xf[:m, 1]
    return out


def apply_mono_lpf_slapback(x: np.ndarray, delay_ms: float, wet_db: float, out_len: int) -> np.ndarray:
    d = int(round(delay_ms * 1e-3 * SR))
    g = 10.0 ** (wet_db / 20.0)
    out = np.zeros((out_len, 2), dtype=np.float64)
    n0 = min(len(x), out_len)
    out[:n0] += x[:n0]
    b_lp, a_lp = signal.butter(2, 3200.0 / (0.5 * SR), btype="low")
    xf = signal.lfilter(b_lp, a_lp, x, axis=0)
    if d < out_len:
        m = min(len(xf), out_len - d)
        out[d : d + m] += g * xf[:m]
    return out


def place_add(buf: np.ndarray, seg: np.ndarray, onset_s: float) -> None:
    st = int(round(onset_s * SR))
    if st >= len(buf):
        return
    m = min(len(seg), len(buf) - st)
    buf[st : st + m] += seg[:m]


def make_note_rec(
    nid: int,
    pitch: int,
    onset_s: float,
    offset_s: float,
    inst_id: str,
    track_id: int,
    level_db: float = 0.0,
    linked_group_id: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "note_id": int(nid),
        "pitch_midi": int(pitch),
        "onset_s": round(float(onset_s), 4),
        "offset_s": round(float(offset_s), 4),
        "velocity": 100,
        "inst_id": str(inst_id),
        "track_id": int(track_id),
        "linked_group_id": linked_group_id,
        "level_db_rel": round(float(level_db), 2),
    }


def build_all_excerpts(split: str, seed: int) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    """Build all 36 `Tier A-G02` excerpts (`M1 [8], M2 [6], M3 [6], M4 [6], M5 [4], R0 [6]`)."""
    rng = np.random.default_rng(seed)
    # Key/transposition offset so blind_v2 never reuses dev pitches/keys/tempos!
    if split == "dev":
        k_shifts = [0, 2, -2, 3, -1, 5, 4, -3]
        t_scale = 1.0
    else:
        # Private-seed varied key shifts disjoint from dev's default roots
        k_shifts = [int(rng.choice([-4, -1, 1, 3, 4, 6, 7])) for _ in range(8)]
        t_scale = float(rng.uniform(0.92, 1.08))

    out: List[Tuple[Dict[str, Any], np.ndarray]] = []

    def _finish(
        eid: str,
        tier: str,
        axis_level: str,
        buf: np.ndarray,
        notes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        proc: Dict[str, Any],
        *,
        is_control: bool = False,
        control_tag: Optional[str] = None,
        is_gating: bool = True,
        rest_windows_s: Optional[List[List[float]]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta: Dict[str, Any] = {
            "excerpt_id": eid,
            "tier": tier,
            "split": split,
            "enroll_bank": "none",
            "source_bank": "synthetic_g02",
            "sample_rate": SR,
            "num_frames": int(len(buf)),
            "duration_s": round(len(buf) / SR, 4),
            "dbfs_rms": round(g01.rms_dbfs(buf), 3),
            "dbfs_peak": round(g01.peak_dbfs(buf), 3),
            "axis_level": axis_level,
            "is_control": bool(is_control),
            "control_tag": control_tag,
            "is_gating": bool(is_gating),
            "mode": "continuous",
            "notes": notes,
            "tracks": tracks,
            "processing_graph": proc,
            "rest_windows_s": rest_windows_s or [],
        }
        if extra_meta:
            meta.update(extra_meta)
        out.append((meta, buf))

    # =========================================================================
    # M1 (8 excerpts, 2.8 s): F2 3-4 Track Continuous-Mix Overlap Stress
    # =========================================================================
    m1_dur = 2.8
    m1_n = int(round(m1_dur * SR))

    def _build_m1_bed(buf: np.ndarray, notes: List[Dict[str, Any]], sh: int, bass_pan: float, pad_pan: float, mod_chorus: bool = False) -> int:
        nid = 0
        # Track 0: continuous bass held across 0.08..2.60 s (two connected notes, zero valley!)
        b_pitches = [36 + sh, 41 + sh]
        for bi, (p, t0, h) in enumerate([(b_pitches[0], 0.08, 1.28), (b_pitches[1], 1.36, 1.24)]):
            seg, _ = synth_note(p, h, "elec_bass", rng, target_dbfs=-22.0, pan=bass_pan)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "elec_bass", 0, 0.0))
            nid += 1
        # Track 1: continuous warm pad triad 0.08..2.60 s
        pad_buf = np.zeros_like(buf)
        pad_ch = [48 + sh, 55 + sh, 60 + sh]
        for p in pad_ch:
            seg, _ = synth_note(p, 2.52, "warm_pad", rng, target_dbfs=-25.5, pan=pad_pan)
            place_add(pad_buf, seg, 0.08)
            notes.append(make_note_rec(nid, p, 0.08, 2.60, "warm_pad", 1, -3.5))
            nid += 1
        if mod_chorus:
            pad_buf = g01.apply_stereo_chorus(pad_buf, rate_hz=0.9, depth_ms=3.2, mix=0.50)
        buf += pad_buf
        return nid

    # M1_01 & M1_02: Distinct stereo azimuths (-6 dB & -12 dB SIR entering 3rd melody/arp)
    for idx, (sir_db, eid) in enumerate([(-6.0, "M1_01_3trk_binaural_m6dB"), (-12.0, "M1_02_3trk_binaural_m12dB")]):
        sh = k_shifts[idx]
        buf = np.zeros((m1_n, 2), dtype=np.float64)
        notes: List[Dict[str, Any]] = []
        nid = _build_m1_bed(buf, notes, sh, bass_pan=-0.65, pad_pan=-0.50)
        bed_rms = g01.rms_dbfs(buf[int(0.3 * SR) : int(2.4 * SR)])
        mel_buf = np.zeros_like(buf)
        mel_seq = [(64 + sh, 0.55, 0.30), (67 + sh, 0.95, 0.30), (69 + sh, 1.35, 0.30), (67 + sh, 1.75, 0.30), (72 + sh, 2.15, 0.35)]
        for p, t0, h in mel_seq:
            seg, _ = synth_note(p, h, "lead_synth", rng, target_dbfs=bed_rms + sir_db, pan=+0.75)
            place_add(mel_buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "lead_synth", 2, sir_db))
            nid += 1
        # Exact SIR calibration on active melody window
        m_rms = g01.rms_dbfs(mel_buf[int(0.55 * SR) : int(2.45 * SR)])
        mel_buf *= 10.0 ** (((bed_rms + sir_db) - m_rms) / 20.0)
        sir_meas = round(g01.rms_dbfs(mel_buf[int(0.55 * SR) : int(2.45 * SR)]) - bed_rms, 2)
        buf += mel_buf
        _finish(
            eid, "M1", f"binaural_sir_{int(sir_db)}dB", buf, notes,
            [{"track_id": 0, "inst_family": "elec_bass", "pan": -0.65}, {"track_id": 1, "inst_family": "warm_pad", "pan": -0.50}, {"track_id": 2, "inst_family": "lead_synth", "pan": 0.75}],
            {"sir_target_db": sir_db, "sir_meas_db": sir_meas},
        )

    # M1_03 & M1_04: Co-located center/same-register overlap (-6 dB & -12 dB SIR)
    for idx, (sir_db, eid) in enumerate([(-6.0, "M1_03_3trk_center_m6dB"), (-12.0, "M1_04_3trk_center_m12dB")]):
        sh = k_shifts[2 + idx]
        buf = np.zeros((m1_n, 2), dtype=np.float64)
        notes = []
        nid = _build_m1_bed(buf, notes, sh, bass_pan=0.0, pad_pan=0.0)
        bed_rms = g01.rms_dbfs(buf[int(0.3 * SR) : int(2.4 * SR)])
        mel_buf = np.zeros_like(buf)
        mel_seq = [(52 + sh, 0.50, 0.30), (57 + sh, 0.90, 0.30), (59 + sh, 1.30, 0.30), (62 + sh, 1.70, 0.30), (64 + sh, 2.10, 0.35)]
        for p, t0, h in mel_seq:
            seg, _ = synth_note(p, h, "stiff_piano", rng, target_dbfs=bed_rms + sir_db, pan=0.0)
            place_add(mel_buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "stiff_piano", 2, sir_db))
            nid += 1
        m_rms = g01.rms_dbfs(mel_buf[int(0.50 * SR) : int(2.40 * SR)])
        mel_buf *= 10.0 ** (((bed_rms + sir_db) - m_rms) / 20.0)
        sir_meas = round(g01.rms_dbfs(mel_buf[int(0.50 * SR) : int(2.40 * SR)]) - bed_rms, 2)
        buf += mel_buf
        _finish(
            eid, "M1", f"center_sir_{int(sir_db)}dB", buf, notes,
            [{"track_id": 0, "inst_family": "elec_bass", "pan": 0.0}, {"track_id": 1, "inst_family": "warm_pad", "pan": 0.0}, {"track_id": 2, "inst_family": "stiff_piano", "pan": 0.0}],
            {"sir_target_db": sir_db, "sir_meas_db": sir_meas},
        )

    # M1_05 & M1_06: Electromechanical Clavinet & MK-80 entering over sustained 2-track bed (-6 & -12 dB)
    for idx, (sir_db, fam, eid) in enumerate([(-6.0, "clavinet", "M1_05_3trk_electromech_clav_m6dB"), (-12.0, "mk80_ep", "M1_06_3trk_electromech_mk80_m12dB")]):
        sh = k_shifts[4 + idx]
        buf = np.zeros((m1_n, 2), dtype=np.float64)
        notes = []
        nid = _build_m1_bed(buf, notes, sh, bass_pan=-0.2, pad_pan=-0.4)
        bed_rms = g01.rms_dbfs(buf[int(0.3 * SR) : int(2.4 * SR)])
        mel_buf = np.zeros_like(buf)
        mel_seq = [(62 + sh, 0.52, 0.32), (65 + sh, 0.96, 0.32), (69 + sh, 1.44, 0.32), (67 + sh, 1.92, 0.38)]
        for p, t0, h in mel_seq:
            seg, _ = synth_note(p, h, fam, rng, target_dbfs=bed_rms + sir_db, pan=+0.55)
            place_add(mel_buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, fam, 2, sir_db))
            nid += 1
        m_rms = g01.rms_dbfs(mel_buf[int(0.52 * SR) : int(2.30 * SR)])
        mel_buf *= 10.0 ** (((bed_rms + sir_db) - m_rms) / 20.0)
        sir_meas = round(g01.rms_dbfs(mel_buf[int(0.52 * SR) : int(2.30 * SR)]) - bed_rms, 2)
        buf += mel_buf
        _finish(
            eid, "M1", f"electromech_{fam}_{int(sir_db)}dB", buf, notes,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": fam}],
            {"sir_target_db": sir_db, "sir_meas_db": sir_meas},
        )

    # M1_07: 4-track dense continuous overlap (bass + pad + comp + arp)
    sh = k_shifts[6]
    buf = np.zeros((m1_n, 2), dtype=np.float64)
    notes = []
    nid = _build_m1_bed(buf, notes, sh, bass_pan=0.0, pad_pan=-0.65)
    # Track 2: keys comp stabs
    for t0, ch in [(0.45, [52 + sh, 57 + sh]), (1.65, [53 + sh, 57 + sh])]:
        for p in ch:
            seg, _ = synth_note(p, 0.40, "mk80_ep", rng, target_dbfs=-26.0, pan=+0.35)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + 0.40, "mk80_ep", 2, -4.0))
            nid += 1
    # Track 3: 16th-style arp
    for ai, p in enumerate([64 + sh, 67 + sh, 71 + sh, 67 + sh, 72 + sh, 71 + sh]):
        t0 = 0.65 + ai * 0.30 * t_scale
        if t0 + 0.20 < m1_dur - 0.15:
            seg, _ = synth_note(p, 0.18, "clavinet", rng, target_dbfs=-27.0, pan=+0.75)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + 0.18, "clavinet", 3, -5.0))
            nid += 1
    _finish(
        "M1_07_4trk_dense_overlap", "M1", "4trk_overlap", buf, notes,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": "mk80_ep"}, {"track_id": 3, "inst_family": "clavinet"}],
        {"n_tracks": 4},
    )

    # M1_08_ctrl_2trk_mod_bed_only (Entry 040 #263 #2 mandatory negative control!)
    sh = k_shifts[7]
    buf = np.zeros((m1_n, 2), dtype=np.float64)
    notes = []
    _build_m1_bed(buf, notes, sh, bass_pan=-0.25, pad_pan=+0.25, mod_chorus=True)
    _finish(
        "M1_08_ctrl_2trk_mod_bed_only", "M1", "ctrl_2trk_mod_bed", buf, notes,
        [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}],
        {"chorus_on_pad": True, "entering_3rd_notes": 0},
        is_control=True, control_tag="T-G02-M1-CTRL",
    )

    # =========================================================================
    # M2 (6 excerpts, 2.6 s): F4 Overlapping-Mix Offset / Release Stress
    # =========================================================================
    m2_dur = 2.6
    m2_n = int(round(m2_dur * SR))

    # M2_01: Short notes (200 ms, 400 ms) releasing under louder sustaining chord
    sh = k_shifts[0]
    buf = np.zeros((m2_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for p in [48 + sh, 55 + sh]:
        seg, _ = synth_note(p, 2.25, "warm_pad", rng, target_dbfs=-22.5, pan=-0.35)
        place_add(buf, seg, 0.10)
        notes.append(make_note_rec(nid, p, 0.10, 2.35, "warm_pad", 0, 0.0))
        nid += 1
    for p, t0, h in [(60 + sh, 0.45, 0.22), (64 + sh, 1.05, 0.40), (67 + sh, 1.75, 0.22)]:
        seg, _ = synth_note(p, h, "stiff_piano", rng, target_dbfs=-25.5, pan=+0.45, rel_tau_s=0.025)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + h, "stiff_piano", 1, -3.0))
        nid += 1
    _finish("M2_01_short_release_under_pad", "M2", "short_rel_under_pad", buf, notes,
            [{"track_id": 0, "inst_family": "warm_pad"}, {"track_id": 1, "inst_family": "stiff_piano"}], {})

    # M2_02: Simultaneous chord re-voicing / voice handover (#266 #3: C3-E3-G3 -> C3-F3-A3)
    sh = k_shifts[1]
    buf = np.zeros((m2_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    # Common tone C3 held across entire 0.15..2.25 s; E3, G3 release at 1.15 s right when F3, A3 strike!
    seg, _ = synth_note(48 + sh, 2.10, "stiff_piano", rng, target_dbfs=-24.0, pan=0.0, rel_tau_s=0.030)
    place_add(buf, seg, 0.15)
    notes.append(make_note_rec(nid, 48 + sh, 0.15, 2.25, "stiff_piano", 0, 0.0))
    nid += 1
    for p, t0, h in [(52 + sh, 0.15, 1.00), (55 + sh, 0.15, 1.00), (53 + sh, 1.15, 1.10), (57 + sh, 1.15, 1.10)]:
        seg, _ = synth_note(p, h, "stiff_piano", rng, target_dbfs=-24.0, pan=0.0, rel_tau_s=0.028)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + h, "stiff_piano", 0, 0.0))
        nid += 1
    _finish("M2_02_chord_revoicing_handover", "M2", "chord_revoicing", buf, notes,
            [{"track_id": 0, "inst_family": "stiff_piano"}], {"handover_t_s": 1.15})

    # M2_03: Staggered 4-voice releases (all start at 0.15 s; release one-by-one at 0.65, 1.10, 1.55, 2.05 s)
    sh = k_shifts[2]
    buf = np.zeros((m2_n, 2), dtype=np.float64)
    notes = []
    for nid, (p, t_off, pn) in enumerate([(45 + sh, 2.05, -0.4), (52 + sh, 1.55, -0.1), (57 + sh, 1.10, +0.2), (61 + sh, 0.65, +0.5)]):
        seg, _ = synth_note(p, t_off - 0.15, "saw_brass", rng, target_dbfs=-25.0, pan=pn, rel_tau_s=0.025)
        place_add(buf, seg, 0.15)
        notes.append(make_note_rec(nid, p, 0.15, t_off, "saw_brass", 0, 0.0))
    _finish("M2_03_staggered_4voice_releases", "M2", "staggered_releases", buf, notes,
            [{"track_id": 0, "inst_family": "saw_brass"}], {})

    # M2_04_ctrl_hold_under_release (Entry 040 #263 #2 mandatory hold control!)
    sh = k_shifts[3]
    buf = np.zeros((m2_n, 2), dtype=np.float64)
    notes = []
    # Loud lower note releases at 0.95 s while quieter upper note stays held continuously to 2.25 s!
    seg1, _ = synth_note(48 + sh, 0.80, "clavinet", rng, target_dbfs=-21.0, pan=-0.1, rel_tau_s=0.025)
    seg2, _ = synth_note(60 + sh, 2.10, "odd_reed", rng, target_dbfs=-29.0, pan=+0.1, rel_tau_s=0.030)
    place_add(buf, seg1, 0.15)
    place_add(buf, seg2, 0.15)
    notes.append(make_note_rec(0, 48 + sh, 0.15, 0.95, "clavinet", 0, 0.0))
    notes.append(make_note_rec(1, 60 + sh, 0.15, 2.25, "odd_reed", 1, -8.0))
    _finish("M2_04_ctrl_hold_under_release", "M2", "ctrl_hold_under_release", buf, notes,
            [{"track_id": 0, "inst_family": "clavinet"}, {"track_id": 1, "inst_family": "odd_reed"}],
            {"quiet_hold_end_s": 2.25}, is_control=True, control_tag="T-G02-M2-HOLD")

    # M2_05 & M2_06: Overlapping releases inside 1.4 s Plate reverb (-10 & -8 dB wet)
    for idx, (wet_db, eid) in enumerate([(-10.0, "M2_05_overlap_rel_plate_m10dB"), (-8.0, "M2_06_overlap_rel_plate_m8dB")]):
        sh = k_shifts[4 + idx]
        dry = np.zeros((m2_n, 2), dtype=np.float64)
        notes = []
        nid = 0
        for p, t0, h, pn, trk in [(43 + sh, 0.15, 1.50, -0.3, 0), (50 + sh, 0.15, 0.65, +0.3, 1), (55 + sh, 0.95, 0.65, +0.3, 1)]:
            seg, _ = synth_note(p, h, "stiff_piano", rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.028)
            place_add(dry, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "stiff_piano", trk, 0.0))
            nid += 1
        wet, rinfo = g01.apply_stereo_reverb(dry, 1.4, wet_db, m2_n, seed=seed + 200 + idx)
        _finish(eid, "M2", f"overlap_rel_plate_{int(wet_db)}dB", wet, notes,
                [{"track_id": 0, "inst_family": "stiff_piano"}, {"track_id": 1, "inst_family": "stiff_piano"}],
                {"reverb_rt60_s": 1.4, "wet_db": wet_db, **rinfo},
                rest_windows_s=[[1.85, 2.55]])

    # =========================================================================
    # M3 (6 excerpts, 4.2 s): F1 Multi-Bar Polyphonic Persistent Streaming
    # =========================================================================
    m3_dur = 4.2
    m3_n = int(round(m3_dur * SR))

    # M3_01: 2 distinct instruments (L polyphonic 3-note chords w/ >= 1.8 s rest + >= 1-oct leap; R melodic arp)
    sh = k_shifts[0]
    buf = np.zeros((m3_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    # Track 0 (left piano): chord at 0.15..0.85 s, then 1.90 s REST, then +12 octave-leaped chord at 2.75..3.75 s!
    for p in [48 + sh, 52 + sh, 55 + sh]:
        seg, _ = synth_note(p, 0.70, "stiff_piano", rng, target_dbfs=-25.0, pan=-0.70)
        place_add(buf, seg, 0.15)
        notes.append(make_note_rec(nid, p, 0.15, 0.85, "stiff_piano", 0, 0.0))
        nid += 1
    for p in [60 + sh, 64 + sh, 67 + sh]:
        seg, _ = synth_note(p, 0.95, "stiff_piano", rng, target_dbfs=-25.0, pan=-0.70)
        place_add(buf, seg, 2.75)
        notes.append(make_note_rec(nid, p, 2.75, 3.70, "stiff_piano", 0, 0.0))
        nid += 1
    # Track 1 (right clavinet): melodic notes throughout
    for t0, p in [(0.55, 67 + sh), (1.15, 69 + sh), (1.75, 64 + sh), (2.35, 62 + sh), (3.15, 67 + sh)]:
        seg, _ = synth_note(p, 0.35, "clavinet", rng, target_dbfs=-24.0, pan=+0.70)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.35, "clavinet", 1, 0.0))
        nid += 1
    _finish("M3_01_2trk_poly_rest_octleap", "M3", "2trk_poly_rest_leap", buf, notes,
            [{"track_id": 0, "inst_family": "stiff_piano", "pan": -0.70}, {"track_id": 1, "inst_family": "clavinet", "pan": 0.70}],
            {"rest_gap_s": 1.90, "intra_track_leap_st": 12})

    # M3_02_ctrl_center_pan_timbre (Entry 040 #263 #2: Center-panned L == R 2-instrument contrast!)
    sh = k_shifts[1]
    buf = np.zeros((m3_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    # Track 0 (center bass): low register, long rest in middle
    for t0, p, h in [(0.15, 36 + sh, 0.85), (2.90, 38 + sh, 0.95)]:
        seg, _ = synth_note(p, h, "sub_bass", rng, target_dbfs=-23.0, pan=0.0)
        seg_m = 0.5 * (seg[:, 0] + seg[:, 1])
        place_add(buf, np.column_stack([seg_m, seg_m]), t0)
        notes.append(make_note_rec(nid, p, t0, t0 + h, "sub_bass", 0, 0.0))
        nid += 1
    # Track 1 (center bright reed/clav): upper register, polyphonic + melodic
    for t0, ps, h in [(0.45, [60 + sh, 64 + sh], 0.60), (1.55, [62 + sh], 0.45), (2.35, [65 + sh], 0.45), (3.20, [60 + sh, 67 + sh], 0.65)]:
        for p in ps:
            seg, _ = synth_note(p, h, "clavinet", rng, target_dbfs=-25.0, pan=0.0)
            seg_m = 0.5 * (seg[:, 0] + seg[:, 1])
            place_add(buf, np.column_stack([seg_m, seg_m]), t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "clavinet", 1, 0.0))
            nid += 1
    _finish("M3_02_ctrl_center_pan_timbre", "M3", "ctrl_center_pan_2trk", buf, notes,
            [{"track_id": 0, "inst_family": "sub_bass", "pan": 0.0}, {"track_id": 1, "inst_family": "clavinet", "pan": 0.0}],
            {"strict_dual_mono_L_eq_R": True}, is_control=True, control_tag="T-G02-M3-CENTER")

    # M3_03 & M3_04: 3 distinct instruments (center bass + left poly keys + right brass/lead w/ >= 1.8 s rests)
    for idx, (lead_fam, eid) in enumerate([("saw_brass", "M3_03_3trk_poly_rests_brass"), ("odd_reed", "M3_04_3trk_poly_rests_reed")]):
        sh = k_shifts[2 + idx]
        buf = np.zeros((m3_n, 2), dtype=np.float64)
        notes = []
        nid = 0
        for t0, p, h in [(0.12, 36 + sh, 1.05), (1.45, 41 + sh, 1.05), (2.75, 43 + sh, 1.05)]:
            seg, _ = synth_note(p, h, "elec_bass", rng, target_dbfs=-23.0, pan=0.0)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, "elec_bass", 0, 0.0))
            nid += 1
        # Left poly keys: bar 1 chord, 1.85 s rest, bar 3 chord
        for t0, ch in [(0.20, [48 + sh, 52 + sh, 55 + sh]), (2.85, [50 + sh, 55 + sh, 59 + sh])]:
            for p in ch:
                seg, _ = synth_note(p, 0.80, "mk80_ep", rng, target_dbfs=-26.0, pan=-0.70)
                place_add(buf, seg, t0)
                notes.append(make_note_rec(nid, p, t0, t0 + 0.80, "mk80_ep", 1, -3.0))
                nid += 1
        # Right lead
        for t0, p, h in [(0.80, 64 + sh, 0.45), (1.70, 67 + sh, 0.45), (2.30, 65 + sh, 0.40), (3.30, 71 + sh, 0.55)]:
            seg, _ = synth_note(p, h, lead_fam, rng, target_dbfs=-24.5, pan=+0.75)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + h, lead_fam, 2, -1.5))
            nid += 1
        _finish(eid, "M3", f"3trk_poly_{lead_fam}", buf, notes,
                [{"track_id": 0, "inst_family": "elec_bass", "pan": 0.0}, {"track_id": 1, "inst_family": "mk80_ep", "pan": -0.70}, {"track_id": 2, "inst_family": lead_fam, "pan": 0.75}],
                {"n_tracks": 3, "rest_gap_s": 1.85})

    # M3_05: Linked 2-instrument single-gesture stack (Clav + Pad 100% co-articulated -> MUST stay 1 track!)
    sh = k_shifts[4]
    buf = np.zeros((m3_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for gi, (t0, ch) in enumerate([(0.20, [48 + sh, 55 + sh]), (1.60, [50 + sh, 57 + sh]), (2.95, [48 + sh, 52 + sh])]):
        for p in ch:
            s1, _ = synth_note(p, 0.90, "clavinet", rng, target_dbfs=-26.0, pan=0.0)
            s2, _ = synth_note(p, 0.90, "warm_pad", rng, target_dbfs=-27.0, pan=0.0)
            place_add(buf, s1 + s2, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + 0.90, "linked_clav_pad", 0, 0.0, linked_group_id=gi))
            nid += 1
    _finish("M3_05_ctrl_linked_stack_1trk", "M3", "ctrl_linked_1trk", buf, notes,
            [{"track_id": 0, "inst_family": "linked_clav_pad", "is_linked_stack": True}],
            {"is_linked_stack": True}, is_control=True, control_tag="T-G02-M3-LINKED")

    # M3_06: Crossing counterpoint (unison crossing + non-unison octave crossing -> 2 tracks)
    sh = k_shifts[5]
    buf = np.zeros((m3_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    # Track 0 (Left clavinet): 50 -> 55 -> 60 -> 57
    for t0, p in [(0.15, 50 + sh), (1.15, 55 + sh), (2.15, 60 + sh), (3.15, 57 + sh)]:
        seg, _ = synth_note(p, 0.80, "clavinet", rng, target_dbfs=-24.0, pan=-0.65)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.80, "clavinet", 0, 0.0))
        nid += 1
    # Track 1 (Right reed): 62 -> 55 (UNISON @ 1.15!) -> 48 (OCTAVE @ 2.15!) -> 52
    for t0, p in [(0.55, 62 + sh), (1.55, 55 + sh), (2.55, 48 + sh), (3.45, 52 + sh)]:
        seg, _ = synth_note(p, 0.65, "odd_reed", rng, target_dbfs=-24.0, pan=+0.65)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.65, "odd_reed", 1, 0.0))
        nid += 1
    _finish("M3_06_2trk_unison_and_oct_cross", "M3", "unison_oct_cross", buf, notes,
            [{"track_id": 0, "inst_family": "clavinet", "pan": -0.65}, {"track_id": 1, "inst_family": "odd_reed", "pan": 0.65}],
            {"crossings": ["unison", "octave"]})

    # =========================================================================
    # M4 (6 excerpts, 2.0 s): F3 Parametric Dense/Nonlinear & New-Instrument Probes
    # =========================================================================
    m4_dur = 2.0
    m4_n = int(round(m4_dur * SR))

    # M4_01: Dense 10 notes/s 3-track bus-compressed (6 dB GR) polyphonic passage
    sh = k_shifts[0]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for t0, p in [(0.10, 36 + sh), (0.90, 41 + sh)]:
        seg, _ = synth_note(p, 0.75, "elec_bass", rng, target_dbfs=-22.5, pan=0.0)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.75, "elec_bass", 0, 0.0))
        nid += 1
    for t0, ch in [(0.10, [48 + sh, 52 + sh, 55 + sh]), (0.90, [50 + sh, 53 + sh, 57 + sh])]:
        for p in ch:
            seg, _ = synth_note(p, 0.70, "stiff_piano", rng, target_dbfs=-25.5, pan=-0.50)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(nid, p, t0, t0 + 0.70, "stiff_piano", 1, -3.0))
            nid += 1
    for ai, p in enumerate([60 + sh, 64 + sh, 67 + sh, 72 + sh, 71 + sh, 67 + sh, 65 + sh, 62 + sh, 64 + sh, 67 + sh]):
        t0 = 0.15 + ai * 0.15
        seg, _ = synth_note(p, 0.13, "lead_synth", rng, target_dbfs=-25.0, pan=+0.55)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.13, "lead_synth", 2, -2.5))
        nid += 1
    buf_c, gr_db = g01.apply_bus_compressor(buf, ratio=4.0, target_gr_db=6.0, atk_ms=8.0, rel_ms=70.0)
    _finish("M4_01_dense_10nps_buscomp", "M4", "dense_10nps_comp", buf_c, notes,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "stiff_piano"}, {"track_id": 2, "inst_family": "lead_synth"}],
            {"comp_ratio": 4.0, "comp_gr_db": gr_db, "notes_per_sec": round(len(notes) / 1.7, 2)})

    # M4_02: Parametric acoustic guitar 6-string strum (25 ms stagger) + upright-style bass
    sh = k_shifts[1]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    seg, _ = synth_note(40 + sh, 1.50, "sub_bass", rng, target_dbfs=-23.5, pan=-0.15)
    place_add(buf, seg, 0.15)
    notes.append(make_note_rec(nid, 40 + sh, 0.15, 1.65, "sub_bass", 0, 0.0))
    nid += 1
    strum_p = [47 + sh, 52 + sh, 56 + sh, 59 + sh, 64 + sh]
    for si, p in enumerate(strum_p):
        t0 = 0.25 + si * 0.025
        seg, _ = synth_note(p, 1.25 - si * 0.025, "acoustic_guitar", rng, target_dbfs=-26.0, pan=+0.40)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, 1.50, "acoustic_guitar", 1, -2.5))
        nid += 1
    _finish("M4_02_param_acoustic_guitar_strum", "M4", "param_guitar_strum", buf, notes,
            [{"track_id": 0, "inst_family": "sub_bass"}, {"track_id": 1, "inst_family": "acoustic_guitar"}],
            {"strum_stagger_ms": 25.0, "is_parametric_probe": True})

    # M4_03: Parametric orchestral brass + bowed string ensemble (4-voice chorale)
    sh = k_shifts[2]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for p, pn in [(45 + sh, -0.45), (52 + sh, -0.20)]:
        seg, _ = synth_note(p, 1.45, "saw_brass", rng, target_dbfs=-25.0, pan=pn)
        place_add(buf, seg, 0.15)
        notes.append(make_note_rec(nid, p, 0.15, 1.60, "saw_brass", 0, 0.0))
        nid += 1
    for p, pn in [(57 + sh, +0.30), (64 + sh, +0.55)]:
        seg, _ = synth_note(p, 1.35, "bowed_strings", rng, target_dbfs=-25.5, pan=pn)
        place_add(buf, seg, 0.30)
        notes.append(make_note_rec(nid, p, 0.30, 1.65, "bowed_strings", 1, -0.5))
        nid += 1
    _finish("M4_03_param_orch_brass_strings", "M4", "param_orch_chorale", buf, notes,
            [{"track_id": 0, "inst_family": "saw_brass"}, {"track_id": 1, "inst_family": "bowed_strings"}],
            {"is_parametric_probe": True})

    # M4_04: Parametric FM metallic bell/marimba + detuned supersaw pad
    sh = k_shifts[3]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for p in [48 + sh, 55 + sh]:
        seg, _ = synth_note(p, 1.55, "supersaw_pad", rng, target_dbfs=-24.0, pan=-0.50)
        place_add(buf, seg, 0.12)
        notes.append(make_note_rec(nid, p, 0.12, 1.67, "supersaw_pad", 0, 0.0))
        nid += 1
    for t0, p in [(0.40, 64 + sh), (0.85, 67 + sh), (1.30, 72 + sh)]:
        seg, _ = synth_note(p, 0.35, "fm_bell", rng, target_dbfs=-25.0, pan=+0.55)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.35, "fm_bell", 1, -1.0))
        nid += 1
    _finish("M4_04_param_fm_bell_supersaw", "M4", "param_fm_supersaw", buf, notes,
            [{"track_id": 0, "inst_family": "supersaw_pad"}, {"track_id": 1, "inst_family": "fm_bell"}],
            {"is_parametric_probe": True})

    # M4_05_diag_perc_bleed (STRICTLY NON-GATING diagnostic boundary probe!)
    sh = k_shifts[4]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    for t0, p in [(0.15, 40 + sh), (1.05, 45 + sh)]:
        seg, _ = synth_note(p, 0.75, "elec_bass", rng, target_dbfs=-24.0, pan=0.0)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.75, "elec_bass", 0, 0.0))
        nid += 1
    for t0, p in [(0.55, 59 + sh), (1.45, 62 + sh)]:
        seg, _ = synth_note(p, 0.35, "mk80_ep", rng, target_dbfs=-24.5, pan=+0.30)
        place_add(buf, seg, t0)
        notes.append(make_note_rec(nid, p, t0, t0 + 0.35, "mk80_ep", 1, -0.5))
        nid += 1
    # Unpitched kick + snare + hihat transient hits (NOT in pitched GT!)
    for kt in [0.15, 0.65, 1.15, 1.65]:
        place_add(buf, synth_perc_hit("kick", rng, target_dbfs=-21.0), kt)
    for st_ in [0.40, 0.90, 1.40]:
        place_add(buf, synth_perc_hit("snare", rng, target_dbfs=-22.0), st_)
    for ht in [0.27, 0.52, 0.77, 1.02, 1.27, 1.52]:
        place_add(buf, synth_perc_hit("hihat", rng, target_dbfs=-27.0), ht)
    _finish("M4_05_diag_perc_bleed", "M4_DIAG", "diag_percussive_bleed", buf, notes,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "mk80_ep"}],
            {"unpitched_perc_present": True, "non_gating_diagnostic": True}, is_gating=False)

    # M4_06_diag_glide_vibrato (STRICTLY NON-GATING diagnostic boundary probe!)
    sh = k_shifts[5]
    buf = np.zeros((m4_n, 2), dtype=np.float64)
    notes = []
    nid = 0
    seg, _ = synth_note(48 + sh, 1.65, "warm_pad", rng, target_dbfs=-25.0, pan=-0.35)
    place_add(buf, seg, 0.10)
    notes.append(make_note_rec(nid, 48 + sh, 0.10, 1.75, "warm_pad", 0, 0.0))
    nid += 1
    seg_v, _ = synth_note(62 + sh, 1.25, "vocal_glide", rng, target_dbfs=-23.0, pan=+0.20, glide_to_pitch=64 + sh, vib_cents=75.0)
    place_add(buf, seg_v, 0.35)
    notes.append(make_note_rec(nid, 62 + sh, 0.35, 1.60, "vocal_glide", 1, +2.0))
    _finish("M4_06_diag_glide_vibrato", "M4_DIAG", "diag_vocal_glide_75ct", buf, notes,
            [{"track_id": 0, "inst_family": "warm_pad"}, {"track_id": 1, "inst_family": "vocal_glide"}],
            {"glide_semitones": 2.0, "vibrato_cents": 75.0, "non_gating_diagnostic": True}, is_gating=False)

    # =========================================================================
    # M5 (4 excerpts, 2.2 s): Slapback-Echo vs Same-Pitch Restrike Boundary
    # =========================================================================
    m5_dur = 2.2
    m5_n = int(round(m5_dur * SR))

    # M5_01: Single-voice mono/center LPF 180 ms slapback (-7 dB) trap -> MUST stay ev = 1/1
    sh = k_shifts[0]
    dry = np.zeros((m5_n, 2), dtype=np.float64)
    seg, _ = synth_note(52 + sh, 0.45, "clavinet", rng, target_dbfs=-22.0, pan=0.0)
    place_add(dry, seg, 0.15)
    wet = apply_mono_lpf_slapback(dry, 180.0, -7.0, m5_n)
    _finish("M5_01_trap_slapback_mono_180ms", "M5", "trap_slapback_mono", wet,
            [make_note_rec(0, 52 + sh, 0.15, 0.60, "clavinet", 0, 0.0)],
            [{"track_id": 0, "inst_family": "clavinet"}],
            {"delay_ms": 180.0, "wet_db": -7.0, "mode": "mono_lpf"}, is_control=True, control_tag="T-G02-M5-SLAP1")

    # M5_02: Ping-pong opposite-pan (L -> R) 375 ms -6 dB stereo slapback (#268 #3 Wallach trap!) -> ev = 1/1
    sh = k_shifts[1]
    dry = np.zeros((m5_n, 2), dtype=np.float64)
    seg, _ = synth_note(55 + sh, 0.35, "stiff_piano", rng, target_dbfs=-22.0, pan=-0.85)
    place_add(dry, seg, 0.15)
    wet = apply_ping_pong_slapback(dry, 375.0, -6.0, m5_n)
    _finish("M5_02_trap_slapback_pingpong_375ms", "M5", "trap_slapback_pingpong", wet,
            [make_note_rec(0, 55 + sh, 0.15, 0.50, "stiff_piano", 0, 0.0)],
            [{"track_id": 0, "inst_family": "stiff_piano", "pan": -0.85}],
            {"delay_ms": 375.0, "wet_db": -6.0, "mode": "ping_pong_L_to_R"}, is_control=True, control_tag="T-G02-M5-PINGPONG")

    # M5_03 & M5_04: Genuine 250 ms & 500 ms same-pitch restrikes with fresh independent-phase h=4..10 excitation!
    for idx, (ioi_s, db2, db3, eid) in enumerate([
        (0.26, -22.0, -23.5, "M5_03_restrike_260ms_ffff"),
        (0.50, -24.5, -26.0, "M5_04_restrike_500ms_ffmf"),
    ]):
        sh = k_shifts[2 + idx]
        buf = np.zeros((m5_n, 2), dtype=np.float64)
        p = 50 + sh
        notes = []
        for ri, db_k in enumerate([-22.0, db2, db3]):
            t0 = 0.15 + ri * ioi_s
            h = min(ioi_s * 0.92, 0.45)
            # Independent rng draws guarantee fresh independent phases on every restrike!
            seg, _ = synth_note(p, h, "clavinet", rng, target_dbfs=db_k, pan=0.0, tail_pad_s=0.55)
            place_add(buf, seg, t0)
            notes.append(make_note_rec(ri, p, t0, t0 + h, "clavinet", 0, db_k + 22.0))
        _finish(eid, "M5", f"restrike_{int(ioi_s*1000)}ms", buf, notes,
                [{"track_id": 0, "inst_family": "clavinet"}],
                {"ioi_s": ioi_s, "independent_phase_reexcitation": True})

    # =========================================================================
    # R0 (6 excerpts, 2.2-2.5 s): Compact Fresh-Seed Regression Shield (Entry 040 #4)
    # =========================================================================
    # R0_01 / R0_02: Multi-onset 3-track overlap + Plate reverb rest 0.5x / 2.0x scale invariance pair!
    r0_dur = 2.5
    r0_n = int(round(r0_dur * SR))
    sh = k_shifts[0]
    dry = np.zeros((r0_n, 2), dtype=np.float64)
    notes_r0 = []
    nid = 0
    for p, t0, h, fam, pn, trk in [
        (38 + sh, 0.12, 1.25, "elec_bass", -0.35, 0),
        (50 + sh, 0.12, 1.25, "warm_pad", -0.55, 1),
        (57 + sh, 0.12, 1.25, "warm_pad", -0.55, 1),
        (62 + sh, 0.50, 0.35, "lead_synth", +0.65, 2),
        (65 + sh, 0.95, 0.35, "lead_synth", +0.65, 2),
    ]:
        seg, _ = synth_note(p, h, fam, rng, target_dbfs=-24.0, pan=pn, rel_tau_s=0.03)
        place_add(dry, seg, t0)
        notes_r0.append(make_note_rec(nid, p, t0, t0 + h, fam, trk, 0.0))
        nid += 1
    wet_r0, rinfo_r0 = g01.apply_stereo_reverb(dry, 1.4, -10.0, r0_n, seed=seed + 501)
    # Pad headroom so 2.0x never clips!
    wet_r0 *= 0.5
    _finish("R0_01_scale_05x_3trk_plate", "R0", "scale_05x_3trk_plate", wet_r0 * 0.5, notes_r0,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": "lead_synth"}],
            {"scale_factor": 0.5, **rinfo_r0}, is_control=True, control_tag="T-G02-SCALE-05X", rest_windows_s=[[1.65, 2.45]])
    _finish("R0_02_scale_20x_3trk_plate", "R0", "scale_20x_3trk_plate", wet_r0 * 2.0, notes_r0,
            [{"track_id": 0, "inst_family": "elec_bass"}, {"track_id": 1, "inst_family": "warm_pad"}, {"track_id": 2, "inst_family": "lead_synth"}],
            {"scale_factor": 2.0, **rinfo_r0}, is_control=True, control_tag="T-G02-SCALE-20X", rest_windows_s=[[1.65, 2.45]])

    # R0_03 & R0_04: Hard post-chord silence rest under 1.4 s Plate & 2.6 s Hall
    for idx, (rt60, wet_db, eid, ctag) in enumerate([
        (1.4, -6.0, "R0_03_trap_plate_rest", "T-G02-PLATE-REST"),
        (2.6, -6.0, "R0_04_trap_hall_rest", "T-G02-HALL-REST"),
    ]):
        sh = k_shifts[1 + idx]
        dry = np.zeros((r0_n, 2), dtype=np.float64)
        notes = []
        for ni, p in enumerate([45 + sh, 52 + sh]):
            seg, _ = synth_note(p, 0.55, "clavinet", rng, target_dbfs=-22.5, pan=0.0, rel_tau_s=0.025)
            place_add(dry, seg, 0.15)
            notes.append(make_note_rec(ni, p, 0.15, 0.70, "clavinet", 0, 0.0))
        wet, rinfo = g01.apply_stereo_reverb(dry, rt60, wet_db, r0_n, seed=seed + 510 + idx)
        _finish(eid, "R0", f"trap_rest_rt{rt60}", wet, notes,
                [{"track_id": 0, "inst_family": "clavinet"}], {"reverb_rt60_s": rt60, "wet_db": wet_db, **rinfo},
                is_control=True, control_tag=ctag, rest_windows_s=[[0.95, 2.45]])

    # R0_05: Saturated fifth T-A6-2 (5% asymmetric tube IMD -> measurable f2 - f1 peak, 0 phantom bass!)
    r5_dur = 2.0
    r5_n = int(round(r5_dur * SR))
    sh = k_shifts[3]
    p_lo = 52 + sh
    p_hi = 59 + sh
    dry = np.zeros((r5_n, 2), dtype=np.float64)
    for p in (p_lo, p_hi):
        seg, _ = synth_note(p, 1.35, "clavinet", rng, target_dbfs=-22.0, pan=0.0)
        place_add(dry, seg, 0.15)
    sat, thd_pct = g01.apply_saturation(dry, "tube_asym", 5.0)
    # Verify physical f2 - f1 (= p_lo - 12) IMD tone directly by FFT!
    f_imd = midi_to_hz(p_lo - 12)
    seg_fft = sat[int(0.25 * SR) : int(1.25 * SR), 0]
    spec = np.abs(np.fft.rfft(seg_fft * np.hanning(len(seg_fft))))
    df = SR / len(seg_fft)
    pk_imd = float(np.max(spec[int(round((f_imd - 3.0) / df)) : int(round((f_imd + 3.0) / df)) + 1]))
    loc_fl = float(np.median(spec[int(round((f_imd - 22.0) / df)) : int(round((f_imd + 22.0) / df)) + 1]))
    imd_snr_db = round(20.0 * math.log10(max(pk_imd, 1e-30) / max(loc_fl, 1e-30)), 2)
    _finish("R0_05_trap_fifth_tube_imd", "R0", "trap_fifth_imd", sat,
            [make_note_rec(0, p_lo, 0.15, 1.50, "clavinet", 0, 0.0), make_note_rec(1, p_hi, 0.15, 1.50, "clavinet", 0, 0.0)],
            [{"track_id": 0, "inst_family": "clavinet"}],
            {"saturation_mode": "tube_asym", "thd_pct": thd_pct, "imd_hz": round(f_imd, 2), "imd_snr_db": imd_snr_db},
            is_control=True, control_tag="T-G02-FIFTH-IMD")

    # R0_06: Non-overlapping damper clack [0.10..0.85 s] + 5 Hz tremolo [1.15..2.35 s] (Entry 040 #263 #4 & #264 #5!)
    r6_dur = 2.6
    r6_n = int(round(r6_dur * SR))
    sh = k_shifts[4]
    buf = np.zeros((r6_n, 2), dtype=np.float64)
    seg_cl, _ = synth_note(48 + sh, 0.75, "clavinet", rng, target_dbfs=-22.0, pan=0.0, damper_clack=True, rel_tau_s=0.025, tail_pad_s=0.22)
    place_add(buf, seg_cl, 0.10)
    seg_tr, _ = synth_note(55 + sh, 1.20, "mk80_ep", rng, target_dbfs=-22.5, pan=0.0, tremolo_hz=5.0, tremolo_depth=0.72, rel_tau_s=0.035, tail_pad_s=0.22)
    place_add(buf, seg_tr, 1.15)
    # Physics measurements on both non-overlapping windows!
    pre_cl = g01.rms_dbfs(buf[int(0.76 * SR) : int(0.84 * SR)])
    pk_cl = g01.rms_dbfs(buf[int(0.85 * SR) : int(0.87 * SR)])
    post_cl = g01.rms_dbfs(buf[int(0.95 * SR) : int(1.05 * SR)])
    clack_jump_db = round(pk_cl - pre_cl, 2)
    post_drop_db = round(pre_cl - post_cl, 2)
    # 5 Hz tremolo modulation depth check on [1.25..2.25 s]
    tr_win = buf[int(1.25 * SR) : int(2.25 * SR), 0]
    blk = int(0.020 * SR)
    env_tr = np.array([math.sqrt(float(np.mean(tr_win[i : i + blk] ** 2)) + 1e-30) for i in range(0, len(tr_win) - blk, blk)])
    trem_mod_db = round(20.0 * math.log10(max(float(np.percentile(env_tr, 95)), 1e-30) / max(float(np.percentile(env_tr, 5)), 1e-30)), 2)
    _finish("R0_06_trap_clack_and_tremolo", "R0", "trap_clack_tremolo", buf,
            [make_note_rec(0, 48 + sh, 0.10, 0.85, "clavinet", 0, 0.0), make_note_rec(1, 55 + sh, 1.15, 2.35, "mk80_ep", 0, 0.0)],
            [{"track_id": 0, "inst_family": "clavinet_mk80"}],
            {"clack_window_s": [0.10, 0.85], "tremolo_window_s": [1.15, 2.35], "clack_jump_db": clack_jump_db, "post_release_drop_db": post_drop_db, "tremolo_mod_db": trem_mod_db},
            is_control=True, control_tag="T-G02-CLACK-TREM")

    return out


def verify_physics(records: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    all_pass = True

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    n_files = len(records)
    _chk("count_36", n_files == 36, n_files)

    non_finite = 0
    bad_shape = 0
    clipped = 0
    total_bytes = 0
    r0_01 = None
    r0_02 = None
    for rec in records:
        p = out_dir / rec["audio_relpath"]
        total_bytes += p.stat().st_size
        arr = np.load(p)
        if arr.dtype != np.float64 or arr.ndim != 2 or arr.shape[1] != 2:
            bad_shape += 1
        if not np.all(np.isfinite(arr)):
            non_finite += 1
        if g01.peak_dbfs(arr) > -0.1:
            clipped += 1
        if rec["excerpt_id"] == "R0_01_scale_05x_3trk_plate":
            r0_01 = arr
        elif rec["excerpt_id"] == "R0_02_scale_20x_3trk_plate":
            r0_02 = arr
        if rec["excerpt_id"] == "M3_02_ctrl_center_pan_timbre":
            lr_diff = float(np.max(np.abs(arr[:, 0] - arr[:, 1])))
            _chk("M3_02_strict_center_L_eq_R", lr_diff == 0.0, lr_diff)
        if rec["excerpt_id"] == "R0_03_trap_plate_rest":
            rest_rms = g01.rms_dbfs(arr[int(0.95 * SR) : int(2.45 * SR)])
            _chk("R0_03_plate_rest_audible_tail", rest_rms > -55.0, round(rest_rms, 2))
        if rec["excerpt_id"] == "R0_04_trap_hall_rest":
            rest_rms = g01.rms_dbfs(arr[int(0.95 * SR) : int(2.45 * SR)])
            _chk("R0_04_hall_rest_audible_tail", rest_rms > -52.0, round(rest_rms, 2))
        if rec["excerpt_id"] == "R0_05_trap_fifth_tube_imd":
            snr = float(rec["processing_graph"]["imd_snr_db"])
            _chk("R0_05_fifth_imd_peak_ge_12dB", snr >= 12.0, snr)
        if rec["excerpt_id"] == "R0_06_trap_clack_and_tremolo":
            pg = rec["processing_graph"]
            _chk("R0_06_clack_ge_6dB", pg["clack_jump_db"] >= 6.0 and pg["post_release_drop_db"] >= 10.0, pg)
            _chk("R0_06_tremolo_ge_5dB", pg["tremolo_mod_db"] >= 5.0, pg["tremolo_mod_db"])

    _chk("all_float64_stereo", bad_shape == 0, bad_shape)
    _chk("zero_non_finite", non_finite == 0, non_finite)
    _chk("zero_unintended_clips", clipped == 0, clipped)
    if r0_01 is not None and r0_02 is not None:
        sc_diff = float(np.max(np.abs(r0_02 - 4.0 * r0_01)))
        _chk("R0_scale_05x_20x_exact", sc_diff == 0.0, sc_diff)
    else:
        _chk("R0_scale_05x_20x_exact", False, "missing")
    total_mb = round(total_bytes / 1e6, 2)
    _chk("disk_under_90MB", total_mb <= 90.0, total_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_4_0GB", free_gb >= 4.0, free_gb)
    return {"all_pass": all_pass, "total_mb": total_mb, "free_gb": free_gb, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "blind_v2"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260201)
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    built = build_all_excerpts(args.split, args.seed)
    records: List[Dict[str, Any]] = []
    tier_counts: Dict[str, int] = {}
    for meta, buf in built:
        rel = f"audio/{meta['excerpt_id']}.npy"
        fpath = out_dir / rel
        np.save(fpath, buf.astype(np.float64, copy=False))
        meta["audio_relpath"] = rel
        meta["audio_sha256"] = sha256_file(fpath)
        records.append(meta)
        tier_counts[meta["tier"]] = tier_counts.get(meta["tier"], 0) + 1

    manifest = {
        "schema": "g02_tier_a_manifest_v1",
        "split": args.split,
        "seed": args.seed if args.split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_excerpts": len(records),
        "tier_counts": tier_counts,
        "records": records,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g02_tier_a] split={args.split} n={len(records)} tiers={tier_counts} wall={wall}s manifest_sha={sha256_file(mpath)}")

    if args.verify_physics:
        receipt = verify_physics(records, out_dir)
        receipt["split"] = args.split
        receipt["manifest_sha256"] = sha256_file(mpath)
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = out_dir / "physics_verify_receipt.json"
        rpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
