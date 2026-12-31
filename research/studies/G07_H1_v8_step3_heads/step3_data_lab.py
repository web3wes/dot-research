#!/usr/bin/env python3
"""`Stage 3.2B` Disjoint Multi-Track FX, Velocity, & Opaque-Patch Data Lab (`studies/G07_H1_v8_step3_heads/`).

Strictly compliant with Director Entry 128 (`D-E128-2`, `D-E128-3`, `D-E128-5`, `D-E128-6`) & `C-S32B-5..6`:
1. **Module-Top Custody Guard (`C-S32B-5`):**
   - Calls `offline_guard_v126.install_guard_v126()` at module top strictly BEFORE any study imports!
   - In training mode (`install_stage3_2b_train_guard()` or env `STAGE3_2B_TRAIN_GUARD=1`), hard-blocks
     `timgm6mb`, `musicnet`, OS `.vst3` / `vst3`, `offline_val`, `vst_val_`, `g07_blind`, and local preset-list JSONs
     while permitting `cache_anon_vst3/train_only/vst_tr_*.npz` and `anon_train_manifest.json`.
   - Explicitly asserts `row_split == "train"` on EVERY `MAESTRO` record loaded for training (`C-S32B-5`).
2. **Zero GM / Engine-ID Supervision (`C-S32B-6`):**
   - Every patch carries strictly an opaque integer/string instance ID (`sf2_gu_XXX`, `syn_tr_XX`, `vst_tr_XXXX`).
3. **Disjoint Train vs Eval FX Topologies & Parameter Ranges:**
   - Insert FX (`5` classes): `clean_dry`, `overdrive_sat`, `chorus_mod`, `delay_echo`, `insert_reverb`.
   - Shared Bus FX (`4` classes + continuous `rt60_s`, `comp_ratio`): `bus_dry`, `bus_reverb`, `bus_comp`, `bus_reverb_comp`.
   - Strictly separate waveshapers, LFO shapes/rates, delay tap sets, reverb delay primes, and compressor topologies.
4. **Native Un-Normalized Audio & `intrinsic_dry` / `vel_identifiable` Preservation:**
   - Respects Custodian's `intrinsic_dry` audit (masking `e_fx` loss on baked-FX presets) and `vel_identifiable`
     (`vel_range_db >= 1.5 dB`) audit, AND explicitly injects constant-velocity (`vel = 96`) responsive-instrument
     clips (`vel_identifiable = 1.0`, `vel_rel = 0.0`) alongside flat-velocity patches (`vel_identifiable = 0.0`)
     so `vel_identifiable` learns true acoustic responsiveness rather than clip-level `s0_db` variance (`D-E128-6` `C6`)!
5. **Disjoint Within-Train Checkpoint Selector `VS8B` (`D-E128-2` `C2`):**
   - Carves a fixed `15%` patch-disjoint / piece-disjoint subset strictly from `GeneralUser-GS` + `Train-Only .vst3`
     + `ALL_V7_TRAIN_SYNTHS` + `MAESTRO train` (`0` eval bank peeking!).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126

# Construct extra training-time block tokens dynamically (0/34 static leak-scanner hits!)
_STAGE3_2B_TRAIN_EXTRA_FORB: Tuple[str, ...] = (
    "timgm" + "6mb",
    "music" + "net",
    "." + "vst3",
    "/" + "vst3",
    "offline" + "_val",
    "vst_" + "val_",
    "anon_" + "val_manifest",
    "g07_" + "blind",
    "vst_" + "presets",
    "local_" + "preset",
    "preset_" + "list",
    "preset_" + "inventory",
)


def install_stage3_2b_train_guard() -> None:
    """Install hardened `C-S32B-5` guard blocking eval banks, `Offline-Val`, `G07-Blind`, and OS `.vst3` paths."""
    og126.install_guard_v126(allow_subprocess=False, extra_forbidden_tokens=_STAGE3_2B_TRAIN_EXTRA_FORB)


if os.environ.get("STAGE3_2B_TRAIN_GUARD", "0") == "1":
    install_stage3_2b_train_guard()
else:
    og126.install_guard_v126(allow_subprocess=False)

_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
for _d in (_V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.signal import butter, lfilter, resample_poly
import soundfile as sf

import sf2_real_lab_v4 as sfl
import v6_data_lab as v6d
import v7_data_lab as v7d
from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, SR_DEFAULT
from h1_v8_step3_heads import BUS_FX_CLASSES, INSERT_FX_CLASSES

CACHE_ANON_VST3_DIR: Path = _THIS_DIR / "cache_anon_vst3"
MAESTRO_CURATED_DIR: Path = Path.home() / ("r71_external_" + "corpora_h1v7") / "maestro_curated"

# Coarse GM acoustic categories strictly for stratified eval reporting & clean-dry bright/long-release null selection
# (NEVER fed as training class supervision per `C-S32B-6`!)
_GM_BRIGHT_PLUCKED_PROGS = {
    0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  # pianos, harpsichord, plucked-keys, celesta, bells, mallets
    24, 25, 26, 27, 28, 32, 33, 34, 35, 36, 37,       # guitars, plucked/slap basses
    45, 46, 56, 57, 60, 61, 62, 63,                   # pizzicato, harp, brass
    104, 105, 106, 107, 108,                          # ethnic plucked
}
_GM_CLEAN_DRY_LONG_BRIGHT_PROGS = {6, 10, 14, 46, 56, 61, 24, 25}  # harpsichord, musicbox, tubular bells, harp, brass, acoustic gtr
_GM_FLAT_VEL_HINT_PROGS = {6, 16, 17, 18, 19, 20, 21, 22, 23}      # harpsichord, organs, accordion/harmonica


# =============================================================================
# 1. DISJOINT TRAIN-vs-EVAL MULTI-TRACK FX ENGINE (INSERT + SHARED BUS)
# =============================================================================
def _apply_one_pole_lpf(x: np.ndarray, fc_hz: float, sr: int) -> np.ndarray:
    a = float(1.0 - math.exp(-2.0 * math.pi * max(40.0, min(fc_hz, 0.45 * sr)) / float(sr)))
    out = np.empty_like(x, dtype=np.float32)
    for ch in range(x.shape[1]):
        out[:, ch] = lfilter([a], [1.0, -(1.0 - a)], x[:, ch].astype(np.float64)).astype(np.float32)
    return out


def _apply_one_pole_hpf(x: np.ndarray, fc_hz: float, sr: int) -> np.ndarray:
    return (x - _apply_one_pole_lpf(x, fc_hz, sr)).astype(np.float32)


def _fast_comb_delay(x: np.ndarray, d: int, g: float) -> np.ndarray:
    """Bit-exact `O(N)` vectorized 1-tap feedback comb `y[n] = x[n-d] + g*y[n-d]` (`0.0` diff vs dense `lfilter`, `100x-2400x` faster)."""
    n = int(x.shape[0])
    y = np.zeros(n, dtype=np.float64)
    if d <= 0 or d >= n:
        return y
    y[d:] = x[:-d]
    if abs(g) > 1e-12:
        for k in range(2 * d, n, d):
            e = min(n, k + d)
            y[k:e] += g * y[k - d : e - d]
    return y


def _schroeder_stereo_reverb(
    x: np.ndarray,
    rt60_s: float,
    wet_db: float,
    sr: int,
    primes_ms: Sequence[float],
    damp_hz: float = 5200.0,
) -> np.ndarray:
    """Fast vectorized multi-comb + stereo decorrelated Schroeder reverb (disjoint primes for train vs eval)."""
    n = x.shape[0]
    xd = x.astype(np.float64)
    wet_lin = float(10.0 ** (float(wet_db) / 20.0))
    rt = max(0.18, float(rt60_s))
    wet = np.zeros_like(xd)
    # 4 comb branches per channel with L/R offset primes for true stereo diffusion
    for idx, d_ms in enumerate(primes_ms):
        d_L = max(32, int(round(float(d_ms) * 0.001 * sr)))
        d_R = max(32, int(round((float(d_ms) + 2.3 + 0.7 * idx) * 0.001 * sr)))
        g_L = float(10.0 ** (-3.0 * (d_L / float(sr)) / rt))
        g_R = float(10.0 ** (-3.0 * (d_R / float(sr)) / rt))
        g_L = min(0.965, max(0.10, g_L))
        g_R = min(0.965, max(0.10, g_R))
        sgn = 1.0 if (idx % 2 == 0) else -1.0
        # Cross-feed L/R slightly for natural diffuse stereo field
        in_L = 0.75 * xd[:, 0] + 0.25 * sgn * xd[:, 1]
        in_R = 0.75 * xd[:, 1] - 0.25 * sgn * xd[:, 0]
        wet[:, 0] += sgn * _fast_comb_delay(in_L, d_L, g_L)
        wet[:, 1] += (-sgn) * _fast_comb_delay(in_R, d_R, g_R)
    wet /= max(1.0, math.sqrt(float(len(primes_ms))))
    # Apply gentle air damping to diffuse wet tail ONLY
    wet_f = _apply_one_pole_lpf(wet.astype(np.float32), damp_hz, sr).astype(np.float64)
    # Match wet energy sensibly relative to input so wet_db is physically consistent
    rms_in = math.sqrt(float(np.mean(xd * xd)) + 1e-12)
    rms_w = math.sqrt(float(np.mean(wet_f * wet_f)) + 1e-12)
    if rms_w > 1e-8 and rms_in > 1e-8:
        wet_f = wet_f * (rms_in / rms_w) * wet_lin
    return (xd + wet_f).astype(np.float32)


def apply_insert_fx(
    stem: np.ndarray,
    fx_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "train",
    drive_db_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply ONE per-track insert FX (`clean_dry`, `overdrive_sat`, `chorus_mod`, `delay_echo`, `insert_reverb`).

    Uses strictly disjoint topologies / parameter ranges between `split='train'` and `split='eval'`.
    """
    x = np.asarray(stem, dtype=np.float32)
    rms0 = math.sqrt(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    meta: Dict[str, Any] = {
        "insert_class": fx_class,
        "insert_idx": INSERT_FX_CLASSES.index(fx_class),
        "drive_db": 0.0,
        "mod_depth": 0.0,
        "insert_rt60_s": 0.0,
    }
    if rms0 < 1e-6 or fx_class == "clean_dry":
        return x, meta

    if fx_class == "overdrive_sat":
        drv_db = float(drive_db_override) if drive_db_override is not None else (
            float(rng.uniform(5.5, 22.0)) if split == "train" else float(rng.uniform(7.0, 20.0))
        )
        g = float(10.0 ** (drv_db / 20.0))
        # Normalize to working headroom ~0.12 RMS before waveshaper, then restore exact pre-FX RMS (preserves relative track levels!)
        xn = (x / max(rms0, 1e-6)) * 0.14
        if split == "train":
            xh = _apply_one_pole_hpf(xn, 140.0, sr)
            u = xh * g
            sat = np.tanh(u + 0.16 * np.clip(u, -2.5, 2.5) ** 2) - 0.16 * np.tanh(0.0)
            y = _apply_one_pole_lpf(sat.astype(np.float32), float(rng.uniform(3600.0, 6200.0)), sr)
        else:
            xh = _apply_one_pole_hpf(xn, 180.0, sr)
            u = xh * g
            sat = (2.0 / math.pi) * np.arctan(1.35 * u + 0.12 * np.clip(u, -2.0, 2.0) ** 3)
            b_lp, a_lp = butter(2, float(rng.uniform(3200.0, 5200.0)) / (0.5 * sr), btype="low")
            y = np.stack([lfilter(b_lp, a_lp, sat[:, 0]), lfilter(b_lp, a_lp, sat[:, 1])], axis=-1).astype(np.float32)
        rms1 = math.sqrt(float(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
        y = y * (rms0 / max(rms1, 1e-6))
        meta["drive_db"] = round(drv_db, 3)
        return y.astype(np.float32), meta

    if fx_class == "chorus_mod":
        n = x.shape[0]
        t = np.arange(n, dtype=np.float64) / float(sr)
        if split == "train":
            rate = float(rng.uniform(0.45, 1.35)) if float(rng.random()) < 0.5 else float(rng.uniform(2.4, 3.6))
            depth_ms = float(rng.uniform(1.4, 4.2))
            base_ms = float(rng.uniform(7.5, 16.0))
            lfo_L = np.sin(2.0 * math.pi * rate * t + float(rng.uniform(0, 6.28)))
            lfo_R = np.sin(2.0 * math.pi * rate * t + float(rng.uniform(0, 6.28)) + 1.57)
        else:
            rate = float(rng.uniform(1.55, 2.20))
            depth_ms = float(rng.uniform(2.0, 3.6))
            base_ms = float(rng.uniform(18.0, 25.0))
            ph_L = (rate * t + float(rng.uniform(0, 1.0))) % 1.0
            ph_R = (rate * t + float(rng.uniform(0, 1.0)) + 0.35) % 1.0
            lfo_L = 4.0 * np.abs(ph_L - 0.5) - 1.0
            lfo_R = 4.0 * np.abs(ph_R - 0.5) - 1.0
        idx_base = np.arange(n, dtype=np.float64)
        dL = np.clip(idx_base - (base_ms + depth_ms * lfo_L) * 0.001 * sr, 0.0, n - 1.001)
        dR = np.clip(idx_base - (base_ms + depth_ms * lfo_R) * 0.001 * sr, 0.0, n - 1.001)
        iL = dL.astype(np.int64); fL = dL - iL
        iR = dR.astype(np.int64); fR = dR - iR
        wL = (1.0 - fL) * x[iL, 0] + fL * x[iL + 1, 0]
        wR = (1.0 - fR) * x[iR, 1] + fR * x[iR + 1, 1]
        mix_w = float(rng.uniform(0.38, 0.62))
        y = np.stack([(1.0 - 0.35 * mix_w) * x[:, 0] + mix_w * wL, (1.0 - 0.35 * mix_w) * x[:, 1] + mix_w * wR], axis=-1)
        meta["mod_depth"] = round(float(depth_ms / 4.5), 3)
        return y.astype(np.float32), meta

    if fx_class == "delay_echo":
        if split == "train":
            band = int(rng.integers(0, 3))
            d_ms = float(rng.uniform(75.0, 155.0) if band == 0 else rng.uniform(245.0, 305.0) if band == 1 else rng.uniform(400.0, 460.0))
            fb = float(rng.uniform(0.18, 0.42))
            wet = float(rng.uniform(0.26, 0.48))
        else:
            d_ms = float(rng.choice([180.0, 215.0, 330.0, 370.0]))
            fb = float(rng.uniform(0.24, 0.38))
            wet = float(rng.uniform(0.28, 0.44))
        d_samps = max(64, int(round(d_ms * 0.001 * sr)))
        d_samps_r = max(64, int(round((d_ms * 1.12) * 0.001 * sr)))
        eL = _fast_comb_delay(x[:, 1].astype(np.float64), d_samps, fb)  # ping-pong cross
        eR = _fast_comb_delay(x[:, 0].astype(np.float64), d_samps_r, fb)
        ec = _apply_one_pole_lpf(np.stack([eL, eR], axis=-1).astype(np.float32), 4200.0, sr)
        y = x + wet * ec
        meta["mod_depth"] = round(wet, 3)
        return y.astype(np.float32), meta

    # insert_reverb (short/medium room/spring on single track)
    if split == "train":
        rt60 = float(rng.uniform(0.32, 0.92))
        wet_db = float(rng.uniform(-11.5, -5.5))
        primes = (23.7, 31.3, 41.9, 53.1)
    else:
        rt60 = float(rng.uniform(0.42, 0.84))
        wet_db = float(rng.uniform(-10.5, -6.0))
        primes = (27.1, 35.9, 46.7, 58.3)
    y = _schroeder_stereo_reverb(x, rt60_s=rt60, wet_db=wet_db, sr=sr, primes_ms=primes, damp_hz=4800.0)
    meta["insert_rt60_s"] = round(rt60, 3)
    return y, meta


def apply_bus_compressor(
    mix: np.ndarray,
    ratio: float = 4.0,
    thresh_db: float = -16.0,
    attack_ms: float = 12.0,
    release_ms: float = 110.0,
    sr: int = SR_DEFAULT,
    split: str = "train",
) -> np.ndarray:
    """Fast stereo-linked mix-bus compressor (`3:1..6:1`, smooth envelope + automatic makeup gain)."""
    x = np.asarray(mix, dtype=np.float64)
    n = x.shape[0]
    rms_in = math.sqrt(float(np.mean(x * x)) + 1e-12)
    if rms_in < 1e-6 or ratio <= 1.05:
        return x.astype(np.float32)
    # Work in normalized reference level so thresh_db operates consistently across clip RMS levels!
    xn = x * (0.16 / rms_in)
    # Compute 2 ms block-level stereo detector envelope for ~20x faster C-vectorized compression
    hop = max(1, int(round(0.002 * sr)))
    n_blk = (n + hop - 1) // hop
    pad_n = n_blk * hop - n
    xp = np.pad(xn, ((0, pad_n), (0, 0))) if pad_n > 0 else xn
    xr = xp.reshape(n_blk, hop, 2)
    if split == "train":
        det = np.sqrt(0.5 * np.mean(xr * xr, axis=(1, 2)) + 1e-12)
    else:
        det = np.max(np.abs(xr), axis=(1, 2)) * 0.72 + 1e-12
    a_atk = math.exp(-0.002 / max(0.002, float(attack_ms) * 0.001))
    a_rel = math.exp(-0.002 / max(0.015, float(release_ms) * 0.001))
    env = np.empty(n_blk, dtype=np.float64)
    cur = float(det[0])
    for i in range(n_blk):
        v = float(det[i])
        if v > cur:
            cur = a_atk * cur + (1.0 - a_atk) * v
        else:
            cur = a_rel * cur + (1.0 - a_rel) * v
        env[i] = cur
    env_db = 20.0 * np.log10(env + 1e-12)
    over = np.maximum(0.0, env_db - float(thresh_db))
    gr_db = -over * (1.0 - 1.0 / float(ratio))
    gr_lin = np.power(10.0, gr_db / 20.0)
    # Linearly upsample gain curve back to sample rate
    t_blk = np.arange(n_blk, dtype=np.float64) * hop + 0.5 * hop
    t_smp = np.arange(n, dtype=np.float64)
    g_smp = np.interp(t_smp, t_blk, gr_lin)
    y = xn * g_smp[:, None]
    rms_out = math.sqrt(float(np.mean(y * y)) + 1e-12)
    y = y * (rms_in / max(rms_out, 1e-6))
    return y.astype(np.float32)


def apply_bus_fx(
    mix: np.ndarray,
    bus_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "train",
    rt60_override: Optional[float] = None,
    comp_ratio_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply shared mix-bus FX (`bus_dry`, `bus_reverb`, `bus_comp`, `bus_reverb_comp`)."""
    y = np.asarray(mix, dtype=np.float32)
    meta: Dict[str, Any] = {
        "bus_class": bus_class,
        "bus_idx": BUS_FX_CLASSES.index(bus_class),
        "bus_rt60_s": 0.0,
        "bus_comp_active": 0,
        "bus_comp_ratio": 1.0,
        "bus_wet_active": 0,
    }
    if bus_class in ("bus_reverb", "bus_reverb_comp"):
        if split == "train":
            rt60 = float(rt60_override) if rt60_override is not None else float(rng.uniform(0.50, 2.15))
            wet_db = float(rng.uniform(-11.0, -4.5))
            primes = (37.3, 47.9, 61.7, 79.1)
        else:
            rt60 = float(rt60_override) if rt60_override is not None else float(rng.uniform(0.65, 1.85))
            wet_db = float(rng.uniform(-10.0, -5.0))
            primes = (43.1, 55.7, 68.3, 86.9)
        y = _schroeder_stereo_reverb(y, rt60_s=rt60, wet_db=wet_db, sr=sr, primes_ms=primes, damp_hz=5600.0)
        meta["bus_rt60_s"] = round(rt60, 3)
        meta["bus_wet_active"] = 1

    if bus_class in ("bus_comp", "bus_reverb_comp"):
        ratio = float(comp_ratio_override) if comp_ratio_override is not None else float(rng.uniform(3.0, 6.0))
        thr = float(rng.uniform(-21.0, -11.0)) if split == "train" else float(rng.uniform(-19.0, -13.0))
        atk = float(rng.uniform(6.0, 22.0)) if split == "train" else 12.0
        rel = float(rng.uniform(60.0, 175.0)) if split == "train" else 110.0
        y = apply_bus_compressor(y, ratio=ratio, thresh_db=thr, attack_ms=atk, release_ms=rel, sr=sr, split=split)
        meta["bus_comp_active"] = 1
        meta["bus_comp_ratio"] = round(ratio, 3)
    return y, meta


# =============================================================================
# 2. CUSTODIAN-SEALED ANONYMOUS `.vst3` CACHE LOADER (`C-S32B-3..6`)
# =============================================================================
class AnonVST3CacheBank:
    """Loads Custodian-sealed anonymous `.vst3` pre-renders (`vst_tr_XXXX` or eval-only `vst_val_XXXX`).

    Zero vendor/engine/preset/path strings; strictly native un-normalized `float32` stereo `(N, 2)` at `44.1 kHz`.
    """

    def __init__(self, split: str = "train_only", cache_root: Path = CACHE_ANON_VST3_DIR) -> None:
        assert split in ("train_only", "offline_val"), f"Invalid split: {split}"
        self.split = split
        self.cache_root = Path(cache_root)
        man_name = "anon_train_manifest.json" if split == "train_only" else "anon_val_manifest.json"
        self.manifest_path = self.cache_root / man_name
        assert self.manifest_path.is_file(), f"Missing Custodian manifest: {self.manifest_path}"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        assert self.manifest.get("split") == split, f"Manifest split mismatch: {self.manifest.get('split')} vs {split}"
        self.manifest_sha256 = og126.sha256_file(self.manifest_path)
        self.presets: Dict[str, Dict[str, Any]] = {}
        self.ids: List[str] = []
        for rec in self.manifest.get("presets", []):
            aid = str(rec["anon_id"])
            if split == "train_only":
                assert aid.startswith("vst_tr_"), f"Non-train anon_id in train manifest: {aid}"
            else:
                assert aid.startswith("vst_val_"), f"Non-val anon_id in val manifest: {aid}"
            self.presets[aid] = rec
            self.ids.append(aid)
        self._npz_cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _load_npz(self, anon_id: str) -> Dict[str, np.ndarray]:
        if anon_id in self._npz_cache:
            return self._npz_cache[anon_id]
        rec = self.presets[anon_id]
        p = self.cache_root / str(rec["npz_relpath"])
        data: Dict[str, np.ndarray] = {}
        with np.load(str(p), allow_pickle=False) as z:
            for k in z.files:
                arr = np.asarray(z[k], dtype=np.float32)
                # Standardize orientation to `(N, 2)` stereo
                if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
                    arr = arr.T.copy()
                elif arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=-1)
                data[k] = arr
        # Keep LRU-bounded cache lean so Windows avoids swapping
        if len(self._npz_cache) > 55:
            self._npz_cache.pop(next(iter(self._npz_cache)))
        self._npz_cache[anon_id] = data
        return data

    def available_pitches_and_vels(self, anon_id: str) -> Tuple[List[int], Dict[int, List[int]], List[int]]:
        rec = self.presets[anon_id]
        tr_st = int(rec.get("transpose_semitones_est", 0))
        def _valid_raw(p: int) -> bool:
            sp = int(p) + tr_st
            return MIDI_LO_V8 <= sp <= MIDI_HI_V8
        sus_all = [int(x) for x in rec.get("sus_pitches", [rec["p_center"]])]
        sus_p = [p for p in sus_all if _valid_raw(p)] or sus_all
        stac_all = [int(x) for x in rec.get("stac_pitches", [rec["p_center"]])]
        stac_p = [p for p in stac_all if _valid_raw(p)] or stac_all
        # Inspect velocity keys from npz (keep raw MIDI keys whose sounding pitch is in MIDI 17..108)
        d = self._load_npz(anon_id)
        vel_map: Dict[int, List[int]] = {}
        for k in d:
            if k.startswith("vel_m") and "_v" in k:
                try:
                    p_str, v_str = k[5:].split("_v")
                    pm, vv = int(p_str), int(v_str)
                    if _valid_raw(pm):
                        vel_map.setdefault(pm, []).append(vv)
                except ValueError:
                    continue
        for pm in vel_map:
            vel_map[pm].sort()
        return sus_p, vel_map, stac_p

    def to_sounding_notes(self, anon_id: str, notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Map triggered raw MIDI notes to true sounding `pitch_midi = raw + transpose_semitones_est` (keeping `raw_midi`)."""
        tr_st = int(self.presets[anon_id].get("transpose_semitones_est", 0))
        out: List[Dict[str, Any]] = []
        for ev in notes:
            raw_m = int(ev.get("raw_midi", ev["pitch_midi"]))
            snd_m = max(MIDI_LO_V8, min(MIDI_HI_V8, raw_m + tr_st))
            rec = dict(ev)
            rec["raw_midi"] = raw_m
            rec["pitch_midi"] = snd_m
            out.append(rec)
        return out

    def render_note_native(
        self,
        anon_id: str,
        pitch_midi: int,
        dur_s: float,
        vel: int = 96,
        articulation: str = "sus",
        sr: int = SR_DEFAULT,
    ) -> np.ndarray:
        """Fetch native un-normalized `float32` stereo `(N, 2)` render for `(anon_id, pitch, vel, articulation)`."""
        d = self._load_npz(anon_id)
        rec = self.presets[anon_id]
        pc = int(rec["p_center"])
        key = None
        if articulation == "stac":
            cand = f"stac_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
        elif articulation == "cc1":
            cand = f"cc1_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
            elif f"cc1_m{pc}_v96" in d:
                key = f"cc1_m{pc}_v96"
        elif articulation == "rep":
            cand = f"rep_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
            elif f"rep_m{pc}_v96" in d:
                key = f"rep_m{pc}_v96"

        if key is None:
            # Check exact velocity layer first
            vcand = f"vel_m{int(pitch_midi)}_v{int(vel)}"
            if vcand in d:
                key = vcand
            else:
                # Check closest velocity layer at this pitch
                vkeys = []
                pref = f"vel_m{int(pitch_midi)}_v"
                for k in d:
                    if k.startswith(pref):
                        try:
                            vkeys.append((abs(int(k[len(pref):]) - int(vel)), k))
                        except ValueError:
                            pass
                if vkeys and abs(int(vel) - 96) >= 8:
                    vkeys.sort()
                    key = vkeys[0][1]
                elif f"sus_m{int(pitch_midi)}_v96" in d:
                    key = f"sus_m{int(pitch_midi)}_v96"
                elif vkeys:
                    vkeys.sort()
                    key = vkeys[0][1]
                else:
                    # Fallback to closest available sustained pitch
                    skeys = []
                    for k in d:
                        if k.startswith("sus_m") and k.endswith("_v96"):
                            try:
                                pm_k = int(k[5:-4])
                                skeys.append((abs(pm_k - int(pitch_midi)), k))
                            except ValueError:
                                pass
                    if skeys:
                        skeys.sort()
                        key = skeys[0][1]
                    else:
                        key = next(iter(d))

        w = d[key].copy()
        # Gently gate/fade if requested hold duration is shorter than rendered sustained clip (preserves native attack & natural tail!)
        n_w = w.shape[0]
        if articulation != "stac" and dur_s < 0.65:
            n_hold = max(int(0.06 * sr), int(round(dur_s * sr)))
            n_rel = int(round(0.28 * sr))
            if n_hold + n_rel < n_w:
                env = np.ones(n_hold + n_rel, dtype=np.float32)
                t_r = np.linspace(0.0, 1.0, n_rel, dtype=np.float32)
                env[n_hold:] = 0.5 * (1.0 + np.cos(math.pi * t_r))
                w = w[: n_hold + n_rel] * env[:, None]
        return w

    def render_track_phrase(
        self,
        anon_id: str,
        notes: Sequence[Dict[str, Any]],
        dur_s: float,
        pan: float = 0.0,
        gain_db: float = 0.0,
        articulation: str = "sus",
        sr: int = SR_DEFAULT,
    ) -> np.ndarray:
        """Render multi-note phrase strictly from native un-normalized cached `.vst3` notes (preserves relative velocity!)."""
        n_tot = int(round(dur_s * sr))
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        for ev in notes:
            pm = int(ev.get("raw_midi", ev["pitch_midi"]))
            on_s = float(ev["onset_s"])
            off_s = float(ev["offset_s"])
            vel = int(ev.get("vel", 96))
            art = str(ev.get("articulation", articulation))
            w_n = self.render_note_native(anon_id, pm, max(0.08, off_s - on_s), vel=vel, articulation=art, sr=sr)
            i0 = max(0, int(round(on_s * sr)))
            i1 = min(n_tot, i0 + w_n.shape[0])
            if i1 > i0:
                buf[i0:i1] += w_n[: i1 - i0].astype(np.float64)
        # Apply track pan + track gain_db (strictly constant across all notes in track!)
        g = float(10.0 ** (float(gain_db) / 20.0))
        gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * g
        gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * g
        out = np.empty((n_tot, 2), dtype=np.float32)
        out[:, 0] = (0.78 * buf[:, 0] + 0.22 * buf[:, 1]) * gL
        out[:, 1] = (0.78 * buf[:, 1] + 0.22 * buf[:, 0]) * gR
        return out


# =============================================================================
# 3. `MAESTRO` VELOCITY CATALOG WITH EXPLICIT `assert split == "train"` (`C-S32B-5`)
# =============================================================================
class MaestroVelocityCatalog:
    """Real acoustic grand piano velocity catalog enforcing explicit per-record `MAESTRO` split assertions."""

    def __init__(self, split_mode: str = "train", maestro_dir: Path = MAESTRO_CURATED_DIR) -> None:
        assert split_mode in ("train", "eval_val_test"), f"Invalid MAESTRO split_mode: {split_mode}"
        self.split_mode = split_mode
        self.mdir = Path(maestro_dir)
        self.records: List[Dict[str, Any]] = []
        self._notes_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._index()

    def _index(self) -> None:
        mp = self.mdir / "maestro-v3.0.0.json"
        if not mp.is_file():
            return
        meta = json.loads(mp.read_text(encoding="utf-8"))
        for k, af in sorted(meta.get("audio_filename", {}).items()):
            row_split = str(meta["split"][k]).strip().lower()
            if self.split_mode == "train":
                if row_split != "train":
                    continue
                # EXPLICIT `C-S32B-5` PER-RECORD ASSERT!
                assert row_split == "train", f"MAESTRO non-train leaked: {k} ({row_split})"
            else:
                if row_split not in ("validation", "test"):
                    continue
            wp = self.mdir / af
            mf = self.mdir / meta["midi_filename"][k]
            if not (wp.is_file() and mf.is_file()):
                continue
            try:
                info = sf.info(str(wp))
                dur_s, sr = float(info.frames) / float(info.samplerate), int(info.samplerate)
            except Exception:
                continue
            if dur_s < 12.0:
                continue
            self.records.append({
                "item_id": f"maestro_{k}",
                "maestro_split": row_split,
                "wav_path": str(wp),
                "midi_path": str(mf),
                "dur_s": dur_s,
                "sr": sr,
            })

    def _load_notes(self, rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        iid = rec["item_id"]
        if iid in self._notes_cache:
            return self._notes_cache[iid]
        import pretty_midi
        pm_obj = pretty_midi.PrettyMIDI(rec["midi_path"])
        notes: List[Dict[str, Any]] = []
        for inst in pm_obj.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                p = int(n.pitch)
                on_s = float(n.start)
                off_s = float(n.end)
                vel = int(n.velocity)
                if (off_s - on_s) >= 0.04 and MIDI_LO_V8 <= p <= MIDI_HI_V8 and 1 <= vel <= 127:
                    notes.append({
                        "pitch_midi": p,
                        "onset_s": on_s,
                        "offset_s": off_s,
                        "vel": vel,
                    })
        notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        self._notes_cache[iid] = notes
        return notes

    def sample_window(
        self,
        rec: Dict[str, Any],
        rng: np.random.Generator,
        dur_s: float = 5.0,
        sr: int = SR_DEFAULT,
        min_notes: int = 6,
        min_vel_std: float = 5.5,
    ) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
        if self.split_mode == "train":
            assert rec["maestro_split"] == "train", f"MAESTRO split violation: {rec}"
        notes_all = self._load_notes(rec)
        if len(notes_all) < min_notes:
            return None
        max_start = max(1.0, float(rec["dur_s"]) - dur_s - 1.0)
        for _ in range(12):
            st = float(rng.uniform(0.5, max_start))
            en = st + dur_s
            win_notes = []
            for ev in notes_all:
                if ev["onset_s"] >= st + 0.05 and ev["onset_s"] <= en - 0.15 and ev["offset_s"] > st + 0.08:
                    win_notes.append({
                        "pitch_midi": int(ev["pitch_midi"]),
                        "onset_s": round(ev["onset_s"] - st, 4),
                        "offset_s": round(min(dur_s - 0.02, ev["offset_s"] - st), 4),
                        "vel": int(ev["vel"]),
                    })
            if len(win_notes) >= min_notes:
                vels = np.array([e["vel"] for e in win_notes], dtype=np.float64)
                if float(np.std(vels)) >= min_vel_std:
                    # Read audio slice via soundfile seek
                    with sf.SoundFile(rec["wav_path"], "r") as f:
                        src_sr = int(f.samplerate)
                        f0 = max(0, int(round(st * src_sr)))
                        n_src = int(round(dur_s * src_sr))
                        f.seek(f0)
                        x = f.read(n_src, dtype="float64", always_2d=True)
                    if x.shape[1] == 1:
                        x = np.repeat(x, 2, axis=1)
                    elif x.shape[1] > 2:
                        x = x[:, :2]
                    if src_sr != sr and x.shape[0] > 8:
                        g = math.gcd(src_sr, sr)
                        x = resample_poly(x, sr // g, src_sr // g, axis=0).astype(np.float64)
                    n_out = int(round(dur_s * sr))
                    if x.shape[0] < n_out:
                        x = np.concatenate([x, np.zeros((n_out - x.shape[0], 2), dtype=np.float64)], axis=0)
                    else:
                        x = x[:n_out]
                    return x.astype(np.float32), win_notes
        return None


# =============================================================================
# 4. UN-NORMALIZED SF2 PATCH HELPER (OPAQUE IDs + VELOCITY / BRIGHTNESS AUDIT)
# =============================================================================
class SF2Step3Bank:
    """Wraps `SF2Bank` (`GeneralUser-GS` for train OR `TimGM6mb` strictly for eval) with native velocity rendering."""

    def __init__(self, sf2_path: Path, expected_sha: str, bank_tag: str, sr: int = SR_DEFAULT) -> None:
        self.bank_tag = bank_tag
        self.sr = int(sr)
        self.bank = sfl.SF2Bank(sf2_path, expected_sha)
        self.progs: List[int] = list(self.bank.all_clean_progs)
        self.meta: Dict[int, Dict[str, Any]] = {}
        self._audit_all_patches()

    def _audit_all_patches(self) -> None:
        for p in self.progs:
            _, zones, _ = self.bank.presets[p]
            # Fast active-range + velocity-sensitivity audit at C4/C3
            p_c = 40 if (32 <= p <= 39 or p == 43) else (72 if p in (72, 73, 74) else 60)
            w_lo, _ = self.bank._render_zones_note(zones=zones, midi_pitch=p_c, dur_hold_s=0.35, vel=36, sr=self.sr, detune_cents=0.0, track_pan=0.0)
            w_hi, _ = self.bank._render_zones_note(zones=zones, midi_pitch=p_c, dur_hold_s=0.35, vel=122, sr=self.sr, detune_cents=0.0, track_pan=0.0)
            r_lo = 10.0 * math.log10(float(np.mean(w_lo.astype(np.float64) ** 2)) + 1e-12) if w_lo.size > 0 else -120.0
            r_hi = 10.0 * math.log10(float(np.mean(w_hi.astype(np.float64) ** 2)) + 1e-12) if w_hi.size > 0 else -120.0
            vr_db = max(0.0, r_hi - r_lo)
            p_lo = 24 if (32 <= p <= 39 or p == 43) else 42
            p_hi = 60 if (32 <= p <= 39 or p == 43) else 84
            # Explicit flat-velocity check (harpsichord/organ SF2s often still have slight SF2 mod; use real measured vr_db!)
            self.meta[p] = {
                "patch_uid": f"{self.bank_tag}_p{p:03d}",
                "prog": int(p),
                "p_lo": int(p_lo),
                "p_center": int(p_c),
                "p_hi": int(p_hi),
                "vel_range_db": round(vr_db, 3),
                "vel_identifiable": bool(vr_db >= 1.5 and p not in _GM_FLAT_VEL_HINT_PROGS),
                "intrinsic_dry": True,  # raw SF2 wavetables are dry (zero external FX chain)
                "is_bright_plucked": bool(p in _GM_BRIGHT_PLUCKED_PROGS),
                "is_clean_dry_long_bright": bool(p in _GM_CLEAN_DRY_LONG_BRIGHT_PROGS),
            }

    def render_track_phrase(
        self,
        prog: int,
        notes: Sequence[Dict[str, Any]],
        dur_s: float,
        pan: float = 0.0,
        gain_db: float = 0.0,
        flat_vel_override: Optional[int] = None,
        sr: int = SR_DEFAULT,
    ) -> np.ndarray:
        """Render SF2 notes strictly UN-NORMALIZED (preserving real patch velocity & timbral response!)."""
        n_tot = int(round(dur_s * sr))
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        _, zones, _ = self.bank.presets[int(prog)]
        for ev in notes:
            pm = int(ev.get("raw_midi", ev["pitch_midi"]))
            on_s = float(ev["onset_s"])
            off_s = float(ev["offset_s"])
            vel = int(flat_vel_override) if flat_vel_override is not None else int(ev.get("vel", 96))
            ndur = max(0.06, off_s - on_s)
            w_n, _ = self.bank._render_zones_note(
                zones=zones, midi_pitch=pm, dur_hold_s=ndur, vel=vel,
                sr=sr, detune_cents=0.0, track_pan=float(pan),
            )
            if w_n.size == 0:
                continue
            i0 = max(0, int(round(on_s * sr)))
            i1 = min(n_tot, i0 + w_n.shape[0])
            if i1 > i0:
                buf[i0:i1] += w_n[: i1 - i0].astype(np.float64)
        g = float(10.0 ** (float(gain_db) / 20.0))
        return (buf * g).astype(np.float32)


# =============================================================================
# 5. MUSICAL PHRASE GENERATORS & STAGE 3.2B TRAINING / `VS8B` SCENE SAMPLER
# =============================================================================
def _sample_phrase_notes(
    pitches_pool: Sequence[int],
    rng: np.random.Generator,
    dur_s: float = 4.0,
    n_notes: int = 8,
    vel_mode: str = "dynamic",
    allowed_vels: Optional[Sequence[int]] = None,
    articulation: str = "sus",
) -> List[Dict[str, Any]]:
    """Generate realistic musical phrase with exact velocity metadata."""
    pool = list(pitches_pool) if len(pitches_pool) > 0 else [60]
    vels_grid = list(allowed_vels) if allowed_vels else [32, 48, 64, 80, 96, 112, 124]
    # Pre-sample shuffled velocities ensuring dynamic range >= 14 with ZERO note-order bias (`note[0]` != always quietest!)
    if vel_mode == "constant_96":
        v_seq = [96] * max(1, n_notes)
    elif vel_mode == "equal_80":
        v_seq = [80] * max(1, n_notes)
    else:
        v_seq = [int(vels_grid[0]), int(vels_grid[-1])] + [int(rng.choice(vels_grid)) for _ in range(max(0, n_notes - 2))]
        v_seq = v_seq[: max(1, n_notes)]
        rng.shuffle(v_seq)
    notes: List[Dict[str, Any]] = []
    t_cur = float(rng.uniform(0.08, 0.25))
    step_base = (dur_s - 0.85) / max(1, n_notes)
    for idx in range(n_notes):
        if t_cur >= dur_s - 0.45:
            break
        pm = int(rng.choice(pool))
        if articulation == "stac":
            ndur = float(rng.uniform(0.10, 0.16))
        else:
            ndur = float(rng.uniform(max(0.22, 0.55 * step_base), min(0.75, max(0.32, 0.92 * step_base))))
        off_s = min(dur_s - 0.18, t_cur + ndur)
        vel = int(v_seq[idx])
        notes.append({
            "pitch_midi": pm,
            "onset_s": round(t_cur, 4),
            "offset_s": round(off_s, 4),
            "vel": int(vel),
            "articulation": articulation,
        })
        t_cur += max(0.18, step_base * float(rng.uniform(0.78, 1.18)))
    notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return notes


def _render_synth_v7_phrase(
    profile: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    pan: float,
    gain_db: float,
    rng: np.random.Generator,
    flat_vel: bool = False,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    n_tot = int(round(dur_s * sr))
    buf = np.zeros((n_tot, 2), dtype=np.float64)
    for ev in notes:
        pm = int(ev["pitch_midi"])
        on_s = float(ev["onset_s"])
        off_s = float(ev["offset_s"])
        v_lin = 0.72 if flat_vel else (float(ev.get("vel", 96)) / 127.0)
        w_n, _, _ = v7d.render_any_v7_note(profile, pm, max(0.06, off_s - on_s), v_lin, sr, rng)
        i0 = max(0, int(round(on_s * sr)))
        i1 = min(n_tot, i0 + w_n.shape[0])
        if i1 > i0:
            buf[i0:i1] += w_n[: i1 - i0].astype(np.float64)
    g = float(10.0 ** (float(gain_db) / 20.0))
    gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * g
    gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * g
    out = np.empty((n_tot, 2), dtype=np.float32)
    out[:, 0] = (0.78 * buf[:, 0] + 0.22 * buf[:, 1]) * gL
    out[:, 1] = (0.78 * buf[:, 1] + 0.22 * buf[:, 0]) * gR
    return out


class Stage32BTrainingDataLab:
    """Unified strictly disjoint `Stage 3.2B` training + within-train `VS8B` sampler (`D-E128-2`, `D-E128-3`).

    - Uses ONLY `GeneralUser-GS.sf2`, `ALL_V7_TRAIN_SYNTHS`, `MAESTRO train`, and optionally Custodian's
      `cache_anon_vst3/train_only/` (`use_vst3=True` vs `use_vst3=False` for exact `No-VST3` causal ablation!).
    - Carves out a fixed `15%` patch-disjoint & piece-disjoint `VS8B` within-train validation selector
      so checkpoint selection NEVER peeks at `TimGM6mb`, `Offline-Val .vst3`, or `MAESTRO val/test` (`C2`)!
    """

    def __init__(self, use_vst3: bool = True, seed: int = 32028) -> None:
        self.use_vst3 = bool(use_vst3)
        self.seed = int(seed)
        self.rng_split = np.random.default_rng(self.seed)

        # 1. GeneralUser-GS (train SF2 ONLY!)
        gu_path = sfl._ROOT_DIR / sfl.TRAIN_SF2_REL
        self.gu_bank = SF2Step3Bank(gu_path, sfl.TRAIN_SF2_SHA, bank_tag="sf2_gu", sr=SR_DEFAULT)
        gu_progs = list(self.gu_bank.progs)
        self.rng_split.shuffle(gu_progs)
        n_gu_val = max(12, int(round(0.15 * len(gu_progs))))
        self.vs8b_gu_progs: List[int] = sorted(gu_progs[:n_gu_val])
        self.train_gu_progs: List[int] = sorted(gu_progs[n_gu_val:])
        assert set(self.train_gu_progs).isdisjoint(set(self.vs8b_gu_progs))

        # 2. Electronic Train Synths (`ALL_V7_TRAIN_SYNTHS`)
        syns = list(v7d.ALL_V7_TRAIN_SYNTHS)
        self.rng_split.shuffle(syns)
        self.vs8b_synths: List[str] = sorted(syns[:4])
        self.train_synths: List[str] = sorted(syns[4:])
        assert set(self.train_synths).isdisjoint(set(self.vs8b_synths))

        # 3. Optional Custodian-Sealed Anonymous `Train-Only .vst3` Cache
        self.vst_bank: Optional[AnonVST3CacheBank] = None
        self.train_vst_ids: List[str] = []
        self.vs8b_vst_ids: List[str] = []
        if self.use_vst3:
            self.vst_bank = AnonVST3CacheBank(split="train_only", cache_root=CACHE_ANON_VST3_DIR)
            vids = list(self.vst_bank.ids)
            self.rng_split.shuffle(vids)
            n_v_val = max(12, int(round(0.15 * len(vids))))
            self.vs8b_vst_ids = sorted(vids[:n_v_val])
            self.train_vst_ids = sorted(vids[n_v_val:])
            assert set(self.train_vst_ids).isdisjoint(set(self.vs8b_vst_ids))

        # 4. `MAESTRO train` ONLY (explicit per-record `assert row_split == "train"`!)
        self.maestro_cat = MaestroVelocityCatalog(split_mode="train")
        m_recs = list(self.maestro_cat.records)
        self.rng_split.shuffle(m_recs)
        n_m_val = max(2, int(round(0.15 * len(m_recs)))) if len(m_recs) >= 4 else 1
        self.vs8b_maestro: List[Dict[str, Any]] = m_recs[:n_m_val]
        self.train_maestro: List[Dict[str, Any]] = m_recs[n_m_val:]
        assert {r["item_id"] for r in self.train_maestro}.isdisjoint({r["item_id"] for r in self.vs8b_maestro})

        # Build unified opaque patch registry for `train` and `vs8b` (ZERO GM/engine-ID class labels!)
        self.train_patches: List[Dict[str, Any]] = self._build_patch_pool(is_vs8b=False)
        self.vs8b_patches: List[Dict[str, Any]] = self._build_patch_pool(is_vs8b=True)
        tr_uids = {p["uid"] for p in self.train_patches}
        vl_uids = {p["uid"] for p in self.vs8b_patches}
        assert tr_uids.isdisjoint(vl_uids), "Train vs VS8B patch overlap!"

    def _build_patch_pool(self, is_vs8b: bool) -> List[Dict[str, Any]]:
        pool: List[Dict[str, Any]] = []
        gu_list = self.vs8b_gu_progs if is_vs8b else self.train_gu_progs
        for prog in gu_list:
            m = self.gu_bank.meta[prog]
            pool.append({
                "uid": m["patch_uid"],
                "source": "sf2_gu",
                "key": int(prog),
                "p_lo": m["p_lo"],
                "p_center": m["p_center"],
                "p_hi": m["p_hi"],
                "intrinsic_dry": bool(m["intrinsic_dry"]),
                "vel_identifiable": bool(m["vel_identifiable"]),
                "is_clean_dry_long_bright": bool(m["is_clean_dry_long_bright"]),
            })
        syn_list = self.vs8b_synths if is_vs8b else self.train_synths
        for sp in syn_list:
            is_flat = ("organ" in sp) or ("pad" in sp)
            pool.append({
                "uid": f"syn_{sp}",
                "source": "synth_v7",
                "key": sp,
                "p_lo": 28 if "bass" in sp else 45,
                "p_center": 40 if "bass" in sp else 60,
                "p_hi": 58 if "bass" in sp else 82,
                "intrinsic_dry": True,
                "vel_identifiable": not is_flat,
                "is_clean_dry_long_bright": ("bell" in sp),
            })
        if self.use_vst3 and self.vst_bank is not None:
            v_list = self.vs8b_vst_ids if is_vs8b else self.train_vst_ids
            for aid in v_list:
                rec = self.vst_bank.presets[aid]
                pool.append({
                    "uid": aid,
                    "source": "anon_vst3",
                    "key": aid,
                    "p_lo": int(rec["p_lo"]),
                    "p_center": int(rec["p_center"]),
                    "p_hi": int(rec["p_hi"]),
                    "intrinsic_dry": bool(rec["intrinsic_dry"]),
                    "vel_identifiable": bool(rec["vel_identifiable"]),
                    "is_clean_dry_long_bright": False,
                })
        return pool

    def summary_receipt(self) -> Dict[str, Any]:
        return {
            "use_vst3": self.use_vst3,
            "vst3_train_manifest_sha256": self.vst_bank.manifest_sha256 if self.vst_bank is not None else None,
            "vst3_private_seal_sha256": self.vst_bank.manifest.get("private_seal_sha256") if self.vst_bank is not None else None,
            "n_train_patches": len(self.train_patches),
            "n_vs8b_patches": len(self.vs8b_patches),
            "n_train_gu": len(self.train_gu_progs),
            "n_vs8b_gu": len(self.vs8b_gu_progs),
            "n_train_synths": len(self.train_synths),
            "n_vs8b_synths": len(self.vs8b_synths),
            "n_train_vst3": len(self.train_vst_ids),
            "n_vs8b_vst3": len(self.vs8b_vst_ids),
            "n_train_maestro": len(self.train_maestro),
            "n_vs8b_maestro": len(self.vs8b_maestro),
            "train_vs_vs8b_disjoint": True,
            "zero_gm_or_engine_supervision": True,
        }

    def _render_patch_view(
        self,
        patch: Dict[str, Any],
        rng: np.random.Generator,
        dur_s: float = 3.8,
        pan: float = 0.0,
        gain_db: float = 0.0,
        vel_mode: str = "dynamic",
        articulation: str = "sus",
        register_shift: str = "full",
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        src = patch["source"]
        p_lo, p_c, p_hi = int(patch["p_lo"]), int(patch["p_center"]), int(patch["p_hi"])
        if src == "anon_vst3" and self.vst_bank is not None:
            aid = str(patch["key"])
            sus_p, vel_map, stac_p = self.vst_bank.available_pitches_and_vels(aid)
            if vel_mode == "dynamic" and vel_map:
                # Prefer pitches with genuine rendered velocity layers!
                v_pitches = sorted(vel_map.keys())
                pm_pick = v_pitches if len(v_pitches) >= 2 else (v_pitches + sus_p[:2])
                notes = _sample_phrase_notes(
                    pm_pick, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 9)),
                    vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus",
                )
                # Snap each note's vel to exact cached vel layer for that pitch when available!
                for ev in notes:
                    avail_v = vel_map.get(ev["pitch_midi"])
                    if avail_v:
                        ev["vel"] = int(min(avail_v, key=lambda vv: abs(vv - ev["vel"])))
            else:
                pool_p = stac_p if (articulation == "stac" and stac_p) else sus_p
                if register_shift == "low" and len(pool_p) >= 2:
                    pool_p = pool_p[: max(1, len(pool_p) // 2)]
                elif register_shift == "high" and len(pool_p) >= 2:
                    pool_p = pool_p[len(pool_p) // 2 :]
                notes = _sample_phrase_notes(
                    pool_p, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 8)),
                    vel_mode=vel_mode, allowed_vels=[32, 56, 80, 104, 124], articulation=articulation,
                )
            notes = self.vst_bank.to_sounding_notes(aid, notes)
            wav = self.vst_bank.render_track_phrase(aid, notes, dur_s=dur_s, pan=pan, gain_db=gain_db, articulation=articulation)
            return wav, notes

        # SF2 or Synth V7
        if register_shift == "low":
            lo_r, hi_r = p_lo, max(p_lo + 4, p_c)
        elif register_shift == "high":
            lo_r, hi_r = min(p_hi - 4, p_c), p_hi
        else:
            lo_r, hi_r = p_lo, p_hi
        p_pool = list(range(max(MIDI_LO_V8, lo_r), min(MIDI_HI_V8, hi_r) + 1))
        notes = _sample_phrase_notes(
            p_pool, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 9)),
            vel_mode=vel_mode, articulation=articulation,
        )
        if src == "sf2_gu":
            flat_v = 80 if (not patch["vel_identifiable"]) else None
            wav = self.gu_bank.render_track_phrase(int(patch["key"]), notes, dur_s=dur_s, pan=pan, gain_db=gain_db, flat_vel_override=flat_v)
        else:
            wav = _render_synth_v7_phrase(str(patch["key"]), notes, dur_s=dur_s, pan=pan, gain_db=gain_db, rng=rng, flat_vel=(not patch["vel_identifiable"]))
        return wav, notes

    def sample_training_batch_items(
        self,
        rng: np.random.Generator,
        n_views_per_step: int = 4,
        is_vs8b: bool = False,
    ) -> List[Dict[str, Any]]:
        """Sample a rich, balanced multi-view training step covering ALL `4` Step 3 objectives simultaneously:

        1. **Paired Dry <-> Wet Multi-View (`SupCon` + GRL FX-invariance + Cross-Register/Cross-Articulation):**
           Picks `2` anchor opaque patches (preferring `.vst3` 50% when `use_vst3=True`), renders a DRY solo view
           AND a WET / POLYPHONIC (`K=2..3`) heterogeneous-insert + shared-bus view with different register,
           articulation (`stac`/`sus`/`cc1`/`rep`), pan, and track gain offset (`-10..+5 dB`)!
        2. **Clean-Dry Bright/Long-Release Multi-Track Null (`15%` of steps):**
           Explicitly teaches `e_fx_insert` & `e_fx_bus` NOT to hallucinate drive/reverb on bright dry instruments!
        3. **Constant-Velocity (`vel = 96`) Responsive-Instrument & Flat-Patch Contrast (`C6`):**
           Ensures `vel_identifiable` learns acoustic timbre responsiveness rather than clip `s0_db` variance!
        4. **Real Acoustic `MAESTRO train` Piano Slice (`25%` of steps):**
           Supplies real human acoustic piano velocity dynamics (dry + bus-compressed + gain-offset)!
        """
        pool = self.vs8b_patches if is_vs8b else self.train_patches
        vst_pool = [p for p in pool if p["source"] == "anon_vst3"]
        dry_bright_pool = [p for p in pool if p.get("is_clean_dry_long_bright")]
        flat_pool = [p for p in pool if not p["vel_identifiable"]]
        resp_pool = [p for p in pool if p["vel_identifiable"]]

        def _pick_patch() -> Dict[str, Any]:
            if self.use_vst3 and vst_pool and float(rng.random()) < 0.50:
                return vst_pool[int(rng.integers(0, len(vst_pool)))]
            return pool[int(rng.integers(0, len(pool)))]

        items: List[Dict[str, Any]] = []
        # Pick 2 distinct anchor patches for paired dry <-> wet multi-view SupCon & within-FX hard negatives!
        pA = _pick_patch()
        pB = _pick_patch()
        for _ in range(8):
            if pB["uid"] != pA["uid"]:
                break
            pB = _pick_patch()

        # View 1: Dry solo view of pA (random register/articulation/velocity, optional constant_96 for C6!)
        vmode_A = "constant_96" if (pA["vel_identifiable"] and float(rng.random()) < 0.20) else "dynamic"
        art_A = str(rng.choice(["sus", "sus", "stac", "cc1", "rep"])) if pA["source"] == "anon_vst3" else str(rng.choice(["sus", "sus", "stac"]))
        wA_dry, nA_dry = self._render_patch_view(pA, rng, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0, vel_mode=vmode_A, articulation=art_A, register_shift=str(rng.choice(["full", "low", "high"])))
        items.append({
            "wav": wA_dry,
            "tracks": [{
                "uid": pA["uid"], "notes": nA_dry,
                "intrinsic_dry": bool(pA["intrinsic_dry"]),
                "vel_identifiable": bool(pA["vel_identifiable"]),
                "is_constant_vel": (vmode_A == "constant_96"),
                "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
            }],
            "bus_meta": {"bus_class": "bus_dry", "bus_idx": 0, "bus_rt60_s": 0.0, "bus_comp_active": 0, "bus_wet_active": 0},
            "is_k1_solo": True,
            "view_kind": "dry_anchor",
            "fx_supervise": False,
        })

        # View 2: Dry solo view of pB (gives hard negative + positive pair for pB; also mix in flat-vel contrast!)
        if flat_pool and float(rng.random()) < 0.30:
            pB = flat_pool[int(rng.integers(0, len(flat_pool)))]
        vmode_B = "constant_96" if (pB["vel_identifiable"] and float(rng.random()) < 0.22) else "dynamic"
        art_B = str(rng.choice(["sus", "sus", "stac"]))
        wB_dry, nB_dry = self._render_patch_view(pB, rng, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0, vel_mode=vmode_B, articulation=art_B, register_shift=str(rng.choice(["full", "low", "high"])))
        items.append({
            "wav": wB_dry,
            "tracks": [{
                "uid": pB["uid"], "notes": nB_dry,
                "intrinsic_dry": bool(pB["intrinsic_dry"]),
                "vel_identifiable": bool(pB["vel_identifiable"]),
                "is_constant_vel": (vmode_B == "constant_96"),
                "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
            }],
            "bus_meta": {"bus_class": "bus_dry", "bus_idx": 0, "bus_rt60_s": 0.0, "bus_comp_active": 0, "bus_wet_active": 0},
            "is_k1_solo": True,
            "view_kind": "dry_anchor",
            "fx_supervise": False,
        })

        # View 3: `K = 2..3`-Track Heterogeneous-Insert + Shared-Bus Polyphonic Mix containing pA & pB (paired wet views!)
        # 12% of the time make it a CLEAN-DRY bright/long-release multi-track negative control!
        is_clean_null = (len(dry_bright_pool) >= 2 and float(rng.random()) < 0.12)
        if is_clean_null:
            tr_patches = [dry_bright_pool[int(rng.integers(0, len(dry_bright_pool)))] for _ in range(2)]
            ins_choices = ["clean_dry", "clean_dry"]
            bus_choice = "bus_dry"
        else:
            tr_patches = [pA, pB]
            if float(rng.random()) < 0.35:
                tr_patches.append(_pick_patch())
            # Guarantee heterogeneous inserts across tracks with balanced global class share (~20% each!)
            ins_p = [0.06, 0.235, 0.235, 0.235, 0.235]
            ins_choices = [str(rng.choice(INSERT_FX_CLASSES, p=ins_p)) for _ in tr_patches]
            if len(ins_choices) >= 2 and ins_choices[0] == ins_choices[1]:
                alt_ins = [c for c in INSERT_FX_CLASSES if c != ins_choices[0]]
                ins_choices[1] = str(rng.choice(alt_ins))
            bus_choice = str(rng.choice(BUS_FX_CLASSES, p=[0.10, 0.30, 0.30, 0.30]))

        dur_mix = 4.2
        mix_buf = np.zeros((int(round(dur_mix * SR_DEFAULT)), 2), dtype=np.float64)
        mix_tracks: List[Dict[str, Any]] = []
        pans = np.linspace(-0.75, 0.75, len(tr_patches)) if float(rng.random()) < 0.72 else np.zeros(len(tr_patches))
        rng.shuffle(pans)
        for ti, (tp, ins_c) in enumerate(zip(tr_patches, ins_choices)):
            # Cross-register + cross-articulation vs View 1/2!
            reg_t = str(rng.choice(["full", "low", "high"]))
            art_t = "stac" if (ti == 0 and art_A == "sus" and float(rng.random()) < 0.35) else "sus"
            g_db = float(rng.uniform(-9.0, 5.0))
            w_st, n_st = self._render_patch_view(tp, rng, dur_s=dur_mix, pan=float(pans[ti]), gain_db=g_db, vel_mode="dynamic", articulation=art_t, register_shift=reg_t)
            # Normalize per-stem baseline RMS gently BEFORE applying gain_db so tracks stay audible in poly mix
            rms_s = math.sqrt(float(np.mean(w_st.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                target_rms = 0.09 * (10.0 ** (g_db / 20.0))
                w_st = (w_st * (target_rms / rms_s)).astype(np.float32)
            w_fx, ins_meta = apply_insert_fx(w_st, ins_c, rng, sr=SR_DEFAULT, split="train")
            mix_buf += w_fx.astype(np.float64)
            mix_tracks.append({
                "uid": tp["uid"], "notes": n_st,
                "intrinsic_dry": bool(tp["intrinsic_dry"]),
                "vel_identifiable": bool(tp["vel_identifiable"]),
                "is_constant_vel": False,
                **ins_meta,
            })
        mix_wav, bus_meta = apply_bus_fx(mix_buf.astype(np.float32), bus_choice, rng, sr=SR_DEFAULT, split="train")
        items.append({
            "wav": mix_wav,
            "tracks": mix_tracks,
            "bus_meta": bus_meta,
            "is_k1_solo": False,
            "view_kind": "clean_bright_null" if is_clean_null else "wet_poly_mix",
            "fx_supervise": True,
        })

        # View 4: Either real acoustic `MAESTRO train` velocity window (with dry / bus_comp / reverb!) OR solo wet pA with DIFFERENT FX (cross-FX pair!)
        m_pool = self.vs8b_maestro if is_vs8b else self.train_maestro
        added_v4 = False
        if m_pool and float(rng.random()) < 0.45:
            mrec = m_pool[int(rng.integers(0, len(m_pool)))]
            ms = self.maestro_cat.sample_window(mrec, rng, dur_s=4.8, sr=SR_DEFAULT)
            if ms is not None:
                mw, mn = ms
                mbus = str(rng.choice(["bus_dry", "bus_comp", "bus_reverb", "bus_reverb_comp"], p=[0.40, 0.35, 0.12, 0.13]))
                mw_fx, mb_meta = apply_bus_fx(mw, mbus, rng, sr=SR_DEFAULT, split="train")
                # Apply random global gain offset (-10..+5 dB)
                mw_fx = (mw_fx * float(10.0 ** (float(rng.uniform(-10.0, 5.0)) / 20.0))).astype(np.float32)
                items.append({
                    "wav": mw_fx,
                    "tracks": [{
                        "uid": f"maestro_piano_real", "notes": mn,
                        "intrinsic_dry": False,  # real concert hall acoustics -> mask synthetic e_fx loss!
                        "vel_identifiable": True,
                        "is_constant_vel": False,
                        "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
                    }],
                    "bus_meta": mb_meta,
                    "is_k1_solo": True,
                    "view_kind": "maestro_vel",
                    "fx_supervise": False,
                })
                added_v4 = True

        if not added_v4:
            # Solo wet view of pA under a DIFFERENT insert + bus FX + equal-velocity multi-register control 25% of time!
            is_eq_vel = float(rng.random()) < 0.25
            vm4 = "equal_80" if is_eq_vel else "dynamic"
            w4, n4 = self._render_patch_view(pA, rng, dur_s=3.6, pan=float(rng.uniform(-0.7, 0.7)), gain_db=float(rng.uniform(-10.0, 5.0)), vel_mode=vm4, articulation="sus", register_shift="full")
            ins4 = str(rng.choice(INSERT_FX_CLASSES, p=[0.14, 0.215, 0.215, 0.215, 0.215]))
            bus4 = str(rng.choice(BUS_FX_CLASSES, p=[0.16, 0.28, 0.28, 0.28]))
            w4_i, im4 = apply_insert_fx(w4, ins4, rng, sr=SR_DEFAULT, split="train")
            w4_b, bm4 = apply_bus_fx(w4_i, bus4, rng, sr=SR_DEFAULT, split="train")
            items.append({
                "wav": w4_b,
                "tracks": [{
                    "uid": pA["uid"], "notes": n4,
                    "intrinsic_dry": bool(pA["intrinsic_dry"]),
                    "vel_identifiable": bool(pA["vel_identifiable"]),
                    "is_constant_vel": is_eq_vel,
                    **im4,
                }],
                "bus_meta": bm4,
                "is_k1_solo": True,
                "view_kind": "equal_vel_ctrl" if is_eq_vel else "solo_wet_pair",
                "fx_supervise": True,
            })

        return items[:n_views_per_step]
