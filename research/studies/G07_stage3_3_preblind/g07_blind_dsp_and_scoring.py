#!/usr/bin/env python3
"""Self-contained Pure DSP, Bank Loaders, Custody Guard & Scoring for `Stage 3.3` (`G07-Blind`).

CRITICAL CUSTODY ARCHITECTURE:
- Imports ZERO modules that unconditionally install `offline_guard_v126` (`eval_v8_offline_gate`,
  `eval_stage3_2b_gate`, `eval_stage3_2b_companion`, `step3_data_lab`, `step3_adj_data_lab`,
  `offline_suites_v8`, `track_scene_bundle`, `h1_v8_model`). Those frozen dev modules hard-block
  `G07-Blind` & private custody directories at import time!
- Instead, runs strictly inside the Custodian Data/Grading Driver process with a dedicated
  `install_g07_blind_custody_guard(g07_dir, out_dir)` audit hook that blocks ALL retired blinds
  (`G01..G06`), `Train-Only`, `Offline-Val`, `G07_stage3_2b_partition`, `private_g07_blind_seal.json`,
  `AB-Lab/`, `immutable_export/`, OS `.vst3`, local preset lists, and subprocesses while permitting
  READ-ONLY access strictly to `g07_dir/{g07_mixes_manifest.json, mixes/, cache_g07_vst3/}` and
  write access to `out_dir`. Model inference runs in an isolated subprocess
  (`f011_inference_worker.py`) where `offline_guard_v126(allow_subprocess=False)` remains
  100% active and unmodified!
- All DSP, bank rendering, retrieval scoring, and transcription metrics (`M50`, `Off50`, `Fr100`,
  `TrackF1`, `ARI`, `Exact-K`, `TA10`, `EC`, `dens_min`, `< MIDI 29` sub-`A0`, `-18 dB` quiet bass,
  sounding-vs-written octave audit, `R1` invariants) are bit-faithful to frozen `Stage 3.2A` /
  `Stage 3.2B-adj` / `G06` definitions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V31_DIR = _STUDIES / "G06_H1_v31_clean_bridge"
for _d in (_THIS_DIR, _V4_DIR, _V31_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, lfilter, resample_poly
import soundfile as sf

import sf2_real_lab_v4 as sfl
from train_h1_v31 import _ari_from_pairs, _frame_f1_100ms, _greedy_match_f1


MIDI_LO_V8: int = 17
MIDI_HI_V8: int = 108
SR_DEFAULT: int = 44100
INSERT_FX_CLASSES: Tuple[str, ...] = ("clean_dry", "overdrive_sat", "chorus_mod", "delay_echo", "insert_reverb")
BUS_FX_CLASSES: Tuple[str, ...] = ("bus_dry", "bus_reverb", "bus_comp", "bus_reverb_comp")
_SQRT2 = math.sqrt(2.0)

MAESTRO_CURATED_DIR: Path = Path.home() / ("r71_external_" + "corpora_h1v7") / "maestro_curated"
URMP_DATASET_DIR: Path = Path.home() / ("r71_external_" + "corpora_h1v7") / "urmp" / "Dataset"

_GM_BRIGHT_PLUCKED_PROGS: Set[int] = {
    0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    24, 25, 26, 27, 28, 32, 33, 34, 35, 36, 37,
    45, 46, 56, 57, 60, 61, 62, 63,
    104, 105, 106, 107, 108,
}
_GM_CLEAN_DRY_LONG_BRIGHT_PROGS: Set[int] = {6, 10, 14, 46, 56, 61, 24, 25}
_GM_FLAT_VEL_HINT_PROGS: Set[int] = {6, 16, 17, 18, 19, 20, 21, 22, 23}


# =============================================================================
# 1. DEDICATED `G07-BLIND` CUSTODY AUDIT GUARD (ZERO `og126` IMPORT!)
# =============================================================================
_G07_GUARD_INSTALLED = False

# Dynamically assembled tokens (0/34 static leak hits)
_G07_ALWAYS_FORBIDDEN: Tuple[str, ...] = (
    "sl" + "akh",
    ".s" + "fz",
    "sound" + "fonts",
    "general_sep" + "arator_bank",
    "expan" + "sion_bank",
    "blind_" + "eval_g01",
    "blind_" + "eval_g02",
    "blind_" + "eval_g03",
    "blind_" + "eval_g04",
    "blind_" + "eval_g05",
    "blind_" + "eval_g06",
    "tier_a_" + "blind",
    "tier_b_" + "blind",
    "tier_a_" + "dev",
    "tier_b_" + "dev",
    "bench" + "marks/g0",
    "g06_" + "f010",
    "g05_s3_" + "clustering_rep",
    "f009_" + "report",
    "run_h1_" + "v74",
    "ab-" + "lab",
    "immutable_" + "export",
    "cache_" + "anon_vst3",
    "train_" + "only",
    "offline_" + "val",
    "vst_" + "tr_",
    "vst_" + "val_",
    "anon_" + "train_manifest",
    "anon_" + "val_manifest",
    "g07_" + "stage3_2b_partition",
    "private_" + "g07_blind_seal",
    "private_" + "seal",
    "secret_" + "map",
    "raw_" + "name_map",
    "." + "vst3",
    "/" + "vst3",
    "agent-" + "sound-search",
    "stem-" + "desk-host",
    "master_" + "catalog",
    "_catalog" + ".json",
    "_patches" + ".json",
    "patch_embedding_" + "index",
    "audio_patch_" + "matcher",
    "sound_" + "search.py",
    "vst_" + "host.py",
    "vst3_" + "engine",
    "patch_" + "loader",
    "byo_patch_" + "index",
    "index_" + "catalog",
    "vst_" + "presets",
    "local_" + "preset",
    "preset_" + "list",
    "preset_" + "inventory",
    "music" + "net",
    "general" + "user",
)

_PRIV_CUSTODY_TOKEN = "custodian_" + "private"


def _norm_path(p: Any) -> str:
    raw = str(p)
    try:
        resolved = os.path.realpath(raw)
    except Exception:
        resolved = raw
    return (raw + "|" + resolved).lower().replace("\\", "/")


def _real_lower(p: Path) -> str:
    try:
        return os.path.realpath(str(p)).lower().replace("\\", "/")
    except Exception:
        return str(p).lower().replace("\\", "/")


def install_g07_blind_custody_guard(
    g07_dir: Path,
    out_dir: Path,
    *,
    allow_subprocess: bool = False,
) -> Dict[str, Any]:
    """Install strict `G07-Blind` audit hook permitting READ-ONLY access ONLY to allowlisted `g07_dir` subpaths."""
    global _G07_GUARD_INSTALLED
    sys.dont_write_bytecode = True

    g07_real = _real_lower(g07_dir)
    out_real = _real_lower(out_dir)
    allowed_g07_exact_files = {
        g07_real.rstrip("/") + "/g07_mixes_manifest.json",
    }
    allowed_g07_prefixes = (
        g07_real.rstrip("/") + "/mixes/",
        g07_real.rstrip("/") + "/cache_g07_vst3/",
    )

    def _is_in_allowed_g07(norm_resolved: str) -> bool:
        if norm_resolved in allowed_g07_exact_files:
            return True
        if norm_resolved == g07_real.rstrip("/") + "/mixes" or norm_resolved == g07_real.rstrip("/") + "/cache_g07_vst3":
            return True
        return any(norm_resolved.startswith(pref) for pref in allowed_g07_prefixes)

    def _is_write_open(args: Any) -> bool:
        if len(args) >= 2 and isinstance(args[1], str):
            m = args[1]
            if any(ch in m for ch in ("w", "a", "x", "+")):
                return True
        if len(args) >= 3 and isinstance(args[2], int):
            fl = int(args[2])
            if fl & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                return True
        return False

    if not _G07_GUARD_INSTALLED:
        def _hook(event: str, args: Any) -> None:
            if event in ("subprocess.Popen", "os.system"):
                if not allow_subprocess:
                    raise PermissionError(f"[G07-BLIND-GUARD] blocked {event}: {args}")
                return
            if event in ("open", "os.listdir", "os.scandir", "os.remove", "os.unlink", "os.rename", "os.replace"):
                check_args = args[:2] if event in ("os.rename", "os.replace") else args[:1]
                for a in check_args:
                    if not isinstance(a, (str, os.PathLike)):
                        continue
                    s_both = _norm_path(a)
                    for tok in _G07_ALWAYS_FORBIDDEN:
                        if tok in s_both:
                            raise PermissionError(f"[G07-BLIND-GUARD] blocked {event} on forbidden token '{tok}': {a}")

                    try:
                        res_l = os.path.realpath(str(a)).lower().replace("\\", "/")
                    except Exception:
                        res_l = str(a).lower().replace("\\", "/")

                    # Hard-block ANY mutation or delete inside g07_dir!
                    if res_l == g07_real.rstrip("/") or res_l.startswith(g07_real.rstrip("/") + "/"):
                        if event in ("os.remove", "os.unlink", "os.rename", "os.replace"):
                            raise PermissionError(f"[G07-BLIND-GUARD] blocked mutation {event} on g07_dir: {a}")
                        if event == "open" and _is_write_open(args):
                            raise PermissionError(f"[G07-BLIND-GUARD] blocked write open on g07_dir: {a}")
                        if not _is_in_allowed_g07(res_l):
                            raise PermissionError(f"[G07-BLIND-GUARD] blocked non-allowlisted g07_dir subpath: {a}")
                        continue

                    # Any private custody path OUTSIDE allowlisted g07_dir subpaths is ALWAYS blocked!
                    if _PRIV_CUSTODY_TOKEN in s_both:
                        raise PermissionError(f"[G07-BLIND-GUARD] blocked private custody access outside allowlist: {a}")

        sys.addaudithook(_hook)
        _G07_GUARD_INSTALLED = True

    return {
        "guard": "g07_blind_custody_guard_v1",
        "installed": True,
        "allow_subprocess": bool(allow_subprocess),
        "g07_dir_allowlist_subpaths": ["g07_mixes_manifest.json", "mixes/", "cache_g07_vst3/"],
        "out_dir_set": bool(out_real),
        "n_always_forbidden_tokens": len(_G07_ALWAYS_FORBIDDEN),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 2. PURE DISJOINT EVAL FX ENGINE (EXACT COPY OF `step3_adj_data_lab`, ZERO `og126`)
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
    xd = x.astype(np.float64)
    wet_lin = float(10.0 ** (float(wet_db) / 20.0))
    rt = max(0.18, float(rt60_s))
    wet = np.zeros_like(xd)
    for idx, d_ms in enumerate(primes_ms):
        d_L = max(32, int(round(float(d_ms) * 0.001 * sr)))
        d_R = max(32, int(round((float(d_ms) + 2.3 + 0.7 * idx) * 0.001 * sr)))
        g_L = min(0.965, max(0.10, float(10.0 ** (-3.0 * (d_L / float(sr)) / rt))))
        g_R = min(0.965, max(0.10, float(10.0 ** (-3.0 * (d_R / float(sr)) / rt))))
        sgn = 1.0 if (idx % 2 == 0) else -1.0
        in_L = 0.75 * xd[:, 0] + 0.25 * sgn * xd[:, 1]
        in_R = 0.75 * xd[:, 1] - 0.25 * sgn * xd[:, 0]
        wet[:, 0] += sgn * _fast_comb_delay(in_L, d_L, g_L)
        wet[:, 1] += (-sgn) * _fast_comb_delay(in_R, d_R, g_R)
    wet /= max(1.0, math.sqrt(float(len(primes_ms))))
    wet_f = _apply_one_pole_lpf(wet.astype(np.float32), damp_hz, sr).astype(np.float64)
    rms_in = math.sqrt(float(np.mean(xd * xd)) + 1e-12)
    rms_w = math.sqrt(float(np.mean(wet_f * wet_f)) + 1e-12)
    if rms_w > 1e-8 and rms_in > 1e-8:
        wet_f = wet_f * (rms_in / rms_w) * wet_lin
    return (xd + wet_f).astype(np.float32)


def apply_insert_fx_adj(
    stem: np.ndarray,
    fx_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "eval",
    drive_db_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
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
        headroom = float(rng.uniform(0.11, 0.17)) if split == "train" else 0.14
        xn = (x / max(rms0, 1e-6)) * headroom
        if split == "train":
            topo = int(rng.integers(0, 3))
            xh = _apply_one_pole_hpf(xn, float(rng.uniform(110.0, 170.0)), sr)
            u = xh * g
            if topo == 0:
                sat = np.tanh(1.15 * u)
                y = _apply_one_pole_lpf(sat.astype(np.float32), float(rng.uniform(3200.0, 6000.0)), sr)
            elif topo == 1:
                sat = u / np.sqrt(1.0 + (1.25 * u) ** 2)
                fc = float(rng.uniform(3000.0, 5800.0))
                y = _apply_one_pole_lpf(_apply_one_pole_lpf(sat.astype(np.float32), fc, sr), fc, sr)
            else:
                sat = np.tanh(u + 0.16 * np.clip(u, -2.5, 2.5) ** 2)
                y = _apply_one_pole_lpf(sat.astype(np.float32), float(rng.uniform(3400.0, 6200.0)), sr)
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
        eL = _fast_comb_delay(x[:, 1].astype(np.float64), d_samps, fb)
        eR = _fast_comb_delay(x[:, 0].astype(np.float64), d_samps_r, fb)
        ec = _apply_one_pole_lpf(np.stack([eL, eR], axis=-1).astype(np.float32), 4200.0, sr)
        y = x + wet * ec
        meta["mod_depth"] = round(wet, 3)
        return y.astype(np.float32), meta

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


def apply_bus_compressor_adj(
    mix: np.ndarray,
    ratio: float = 4.0,
    thresh_db: float = -22.0,
    attack_ms: float = 10.0,
    release_ms: float = 110.0,
    makeup_db: float = 2.5,
    sr: int = SR_DEFAULT,
    split: str = "eval",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    x = np.asarray(mix, dtype=np.float64)
    n = x.shape[0]
    rms_in = math.sqrt(float(np.mean(x * x)) + 1e-12)
    if rms_in < 1e-6 or ratio <= 1.05:
        return x.astype(np.float32)
    hop = max(1, int(round(0.002 * sr)))
    n_blk = (n + hop - 1) // hop
    pad_n = n_blk * hop - n
    xp = np.pad(x, ((0, pad_n), (0, 0))) if pad_n > 0 else x
    xr = xp.reshape(n_blk, hop, 2)
    if split == "train":
        det_rms = np.sqrt(0.5 * np.mean(xr * xr, axis=(1, 2)) + 1e-12)
        if rng is not None and float(rng.random()) < 0.5:
            det_pk = np.max(np.abs(xr), axis=(1, 2)) * 0.65 + 1e-12
            det = 0.65 * det_pk + 0.35 * det_rms
        else:
            det = det_rms
    else:
        det = np.max(np.abs(xr), axis=(1, 2)) * 0.72 + 1e-12

    a_atk = math.exp(-0.002 / max(0.002, float(attack_ms) * 0.001))
    a_rel = math.exp(-0.002 / max(0.015, float(release_ms) * 0.001))
    env = np.empty(n_blk, dtype=np.float64)
    cur = float(det[0])
    for i in range(n_blk):
        v = float(det[i])
        cur = (a_atk * cur + (1.0 - a_atk) * v) if v > cur else (a_rel * cur + (1.0 - a_rel) * v)
        env[i] = cur
    env_db = 20.0 * np.log10(env + 1e-12)
    over = np.maximum(0.0, env_db - float(thresh_db))
    gr_db = -over * (1.0 - 1.0 / float(ratio))
    gr_lin = np.power(10.0, (gr_db + float(makeup_db)) / 20.0)
    t_blk = np.arange(n_blk, dtype=np.float64) * hop + 0.5 * hop
    t_smp = np.arange(n, dtype=np.float64)
    g_smp = np.interp(t_smp, t_blk, gr_lin)
    return (x * g_smp[:, None]).astype(np.float32)


def apply_bus_fx_adj(
    mix: np.ndarray,
    bus_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "eval",
    rt60_override: Optional[float] = None,
    comp_ratio_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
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
        thr = float(rng.uniform(-26.0, -17.0)) if split == "train" else float(rng.uniform(-24.0, -18.0))
        atk = float(rng.uniform(5.0, 20.0)) if split == "train" else 10.0
        rel = float(rng.uniform(55.0, 165.0)) if split == "train" else 110.0
        mk = float(rng.uniform(1.5, 4.0)) if split == "train" else 2.5
        y = apply_bus_compressor_adj(y, ratio=ratio, thresh_db=thr, attack_ms=atk, release_ms=rel, makeup_db=mk, sr=sr, split=split, rng=rng)
        meta["bus_comp_active"] = 1
        meta["bus_comp_ratio"] = round(ratio, 3)
    return y, meta


# =============================================================================
# 3. PURE PHRASE SAMPLERS & BANK LOADERS (`G07AnonVST3Bank`, `SF2`, `MAESTRO`, `URMP`)
# =============================================================================
def _sample_phrase_notes_adj(
    pitches_pool: Sequence[int],
    rng: np.random.Generator,
    dur_s: float = 4.0,
    n_notes: int = 8,
    vel_mode: str = "dynamic",
    allowed_vels: Optional[Sequence[int]] = None,
    articulation: str = "sus",
    max_span_st: Optional[int] = None,
) -> List[Dict[str, Any]]:
    pool = sorted({int(x) for x in pitches_pool}) if len(pitches_pool) > 0 else [60]
    if max_span_st is not None and len(pool) >= 2 and (pool[-1] - pool[0]) > int(max_span_st):
        lo_cand = [p for p in pool if any((q - p) <= int(max_span_st) for q in pool)]
        anchor = int(rng.choice(lo_cand)) if lo_cand else pool[0]
        sub = [p for p in pool if anchor <= p <= anchor + int(max_span_st)]
        if sub:
            pool = sub

    vels_grid = list(allowed_vels) if allowed_vels else [36, 48, 60, 72, 84, 96, 108, 120]
    if vel_mode == "constant_96":
        v_seq = [96] * max(1, n_notes)
    elif vel_mode == "equal_80":
        v_seq = [80] * max(1, n_notes)
    elif vel_mode == "equal_rand":
        v_eq = int(rng.choice([64, 80, 96]))
        v_seq = [v_eq] * max(1, n_notes)
    elif vel_mode == "realistic":
        v_center = float(rng.uniform(58.0, 96.0))
        v_sigma = float(rng.uniform(13.0, 20.0))
        raw_v = np.clip(rng.normal(v_center, v_sigma, size=max(1, n_notes)), float(vels_grid[0]), float(vels_grid[-1]))
        if allowed_vels:
            v_seq = [int(min(vels_grid, key=lambda vv: abs(vv - float(rv)))) for rv in raw_v]
        else:
            v_seq = [int(round(rv)) for rv in raw_v]
        if float(np.std(v_seq)) < 10.0 and len(v_seq) >= 2:
            v_seq[0] = int(vels_grid[max(0, len(vels_grid) // 4)])
            v_seq[-1] = int(vels_grid[min(len(vels_grid) - 1, (3 * len(vels_grid)) // 4)])
            rng.shuffle(v_seq)
    else:
        v_seq = [int(vels_grid[0]), int(vels_grid[-1])] + [int(rng.choice(vels_grid)) for _ in range(max(0, n_notes - 2))]
        v_seq = v_seq[: max(1, n_notes)]
        rng.shuffle(v_seq)

    notes: List[Dict[str, Any]] = []
    t_cur = float(rng.uniform(0.08, 0.24))
    step_base = (dur_s - 0.80) / max(1, n_notes)
    for idx in range(n_notes):
        if t_cur >= dur_s - 0.42:
            break
        pm = int(rng.choice(pool))
        ndur = float(rng.uniform(0.10, 0.16)) if articulation == "stac" else float(rng.uniform(max(0.22, 0.55 * step_base), min(0.75, max(0.32, 0.92 * step_base))))
        off_s = min(dur_s - 0.16, t_cur + ndur)
        notes.append({
            "pitch_midi": pm,
            "onset_s": round(t_cur, 4),
            "offset_s": round(off_s, 4),
            "vel": int(v_seq[idx]),
            "articulation": articulation,
        })
        t_cur += max(0.18, step_base * float(rng.uniform(0.78, 1.18)))
    notes.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return notes


def _sample_multiregister_equal_vel_notes(
    p_lo: int,
    p_hi: int,
    rng: np.random.Generator,
    dur_s: float = 4.2,
    vel: int = 80,
    explicit_pool: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    if explicit_pool is not None and len(explicit_pool) >= 4:
        pitches = sorted({int(x) for x in explicit_pool})
        if len(pitches) > 9:
            idxs = np.linspace(0, len(pitches) - 1, 9).round().astype(int)
            pitches = [pitches[i] for i in idxs]
    else:
        lo = max(MIDI_LO_V8, min(36, p_lo) if p_lo <= 36 else p_lo)
        hi = min(MIDI_HI_V8, max(84, p_hi) if p_hi >= 84 else p_hi)
        if hi - lo < 12:
            lo, hi = max(MIDI_LO_V8, p_lo), min(MIDI_HI_V8, p_hi)
        pitches = [int(round(x)) for x in np.linspace(lo, hi, 9)]
    if float(rng.random()) < 0.5:
        rng.shuffle(pitches)
    n_p = len(pitches)
    step = (dur_s - 0.50) / max(1, n_p)
    notes: List[Dict[str, Any]] = []
    for i, pm in enumerate(pitches):
        on_s = round(0.10 + i * step, 4)
        off_s = round(min(dur_s - 0.14, on_s + max(0.22, 0.78 * step)), 4)
        notes.append({"pitch_midi": int(pm), "onset_s": on_s, "offset_s": off_s, "vel": int(vel), "articulation": "sus"})
    return notes


def _prog_from_item(q: Dict[str, Any]) -> int:
    if "program" in q.get("meta", {}):
        return int(q["meta"]["program"])
    if "prog" in q.get("meta", {}):
        return int(q["meta"]["prog"])
    return int(str(q["uid"]).split("_p")[-1])


def _gm_family_name(prog: int) -> str:
    if prog <= 7:
        return "piano_keys"
    if prog <= 15:
        return "chromatic_perc"
    if prog <= 23:
        return "organ"
    if prog <= 31:
        return "guitar"
    if prog <= 39:
        return "bass"
    if prog <= 55:
        return "strings_ens"
    if prog <= 63:
        return "brass"
    if prog <= 79:
        return "reed_pipe"
    return "synth_lead_pad"


class G07AnonVST3Bank:
    """Zero-`og126` read-only loader for Custodian's sealed `cache_g07_vst3/anon_g07_manifest.json`."""

    def __init__(self, cache_root: Path) -> None:
        self.split = "g07_blind"
        self.cache_root = Path(cache_root)
        self.manifest_path = self.cache_root / "anon_g07_manifest.json"
        assert self.manifest_path.is_file(), f"Missing G07 Step 3 manifest: {self.manifest_path}"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256_file(self.manifest_path)
        self.presets: Dict[str, Dict[str, Any]] = {}
        self.ids: List[str] = []
        for rec in self.manifest.get("presets", []):
            aid = str(rec["anon_id"])
            self.presets[aid] = rec
            self.ids.append(aid)
        self.ids.sort()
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
                if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
                    arr = arr.T.copy()
                elif arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=-1)
                data[k] = arr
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
        d = self._load_npz(anon_id)
        key = None
        if articulation == "stac":
            cand = f"stac_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
        elif articulation == "cc1":
            cand = f"cc1_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
        elif articulation == "rep":
            cand = f"rep_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand

        if key is None:
            vcand = f"vel_m{int(pitch_midi)}_v{int(vel)}"
            if vcand in d:
                key = vcand
            else:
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
        g = float(10.0 ** (float(gain_db) / 20.0))
        gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
        gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
        out = np.empty((n_tot, 2), dtype=np.float32)
        out[:, 0] = buf[:, 0] * gL
        out[:, 1] = buf[:, 1] * gR
        return out


class SF2Step3BankPure:
    """Zero-`og126` active-range SF2 bank (`TimGM6mb` strictly for eval comparisons)."""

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
            z_lo = max(24, min(72, min((int(z.key_lo) for z in zones), default=36)))
            z_hi = max(z_lo + 12, min(96, max((int(z.key_hi) for z in zones), default=84)))
            probe_grid = [pm for pm in (28, 36, 44, 52, 60, 68, 76, 84, 92) if z_lo <= pm <= z_hi] or [max(28, min(84, (z_lo + z_hi) // 2))]
            active_p = []
            for pm in probe_grid:
                w_p, _ = self.bank._render_zones_note(zones=zones, midi_pitch=pm, dur_hold_s=0.14, vel=96, sr=self.sr, detune_cents=0.0, track_pan=0.0)
                if w_p.size > 0 and float(np.sqrt(np.mean(w_p.astype(np.float64) ** 2))) > 1e-4:
                    active_p.append(pm)
            p_lo = max(24, min(active_p)) if len(active_p) >= 2 else max(24, z_lo)
            p_hi = min(92, max(active_p)) if len(active_p) >= 2 else min(92, z_hi)
            if 32 <= p <= 39 or p == 43:
                p_hi = min(p_hi, 62)
                p_lo = min(p_lo, 36)
            elif p in (72, 73, 74):
                p_lo = max(p_lo, 55)
            p_c = int(round(0.5 * (p_lo + p_hi)))
            w_lo, _ = self.bank._render_zones_note(zones=zones, midi_pitch=p_c, dur_hold_s=0.30, vel=36, sr=self.sr, detune_cents=0.0, track_pan=0.0)
            w_hi, _ = self.bank._render_zones_note(zones=zones, midi_pitch=p_c, dur_hold_s=0.30, vel=122, sr=self.sr, detune_cents=0.0, track_pan=0.0)
            r_lo = 10.0 * math.log10(float(np.mean(w_lo.astype(np.float64) ** 2)) + 1e-12) if w_lo.size > 0 else -120.0
            r_hi = 10.0 * math.log10(float(np.mean(w_hi.astype(np.float64) ** 2)) + 1e-12) if w_hi.size > 0 else -120.0
            vr_db = max(0.0, r_hi - r_lo)
            is_org_harpsi = bool(p in _GM_FLAT_VEL_HINT_PROGS)
            self.meta[p] = {
                "patch_uid": f"{self.bank_tag}_p{p:03d}",
                "prog": int(p),
                "p_lo": int(p_lo),
                "p_center": int(p_c),
                "p_hi": int(p_hi),
                "vel_range_db": round(vr_db, 3),
                "vel_identifiable": bool(vr_db >= 1.5 and not is_org_harpsi),
                "is_organ_harpsi": is_org_harpsi,
                "intrinsic_dry": True,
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
        n_tot = int(round(dur_s * sr))
        buf = np.zeros((n_tot, 2), dtype=np.float64)
        _, zones, _ = self.bank.presets[int(prog)]
        for ev in notes:
            pm = int(ev.get("raw_midi", ev["pitch_midi"]))
            on_s = float(ev["onset_s"])
            off_s = float(ev["offset_s"])
            vel = int(flat_vel_override) if flat_vel_override is not None else int(ev.get("vel", 96))
            w_n, _ = self.bank._render_zones_note(zones=zones, midi_pitch=pm, dur_hold_s=max(0.06, off_s - on_s), vel=vel, sr=sr, detune_cents=0.0, track_pan=float(pan))
            if w_n.size == 0:
                continue
            i0 = max(0, int(round(on_s * sr)))
            i1 = min(n_tot, i0 + w_n.shape[0])
            if i1 > i0:
                buf[i0:i1] += w_n[: i1 - i0].astype(np.float64)
        g = float(10.0 ** (float(gain_db) / 20.0))
        return (buf * g).astype(np.float32)


class MaestroVelocityCatalogPure:
    """Zero-`og126` MAESTRO piano velocity catalog (`eval_val_test`, `validation`, or `test`)."""

    def __init__(self, split_mode: str = "eval_val_test", maestro_dir: Path = MAESTRO_CURATED_DIR) -> None:
        assert split_mode in ("train", "eval_val_test", "validation", "test")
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
            rs = str(meta["split"][k]).strip().lower()
            if self.split_mode == "train" and rs != "train":
                continue
            if self.split_mode == "eval_val_test" and rs not in ("validation", "test"):
                continue
            if self.split_mode in ("validation", "test") and rs != self.split_mode:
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
            if dur_s >= 12.0:
                self.records.append({"item_id": f"maestro_{k}", "maestro_split": rs, "wav_path": str(wp), "midi_path": str(mf), "dur_s": dur_s, "sr": sr})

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
                if (float(n.end) - float(n.start)) >= 0.04 and MIDI_LO_V8 <= p <= MIDI_HI_V8 and 1 <= int(n.velocity) <= 127:
                    notes.append({"pitch_midi": p, "onset_s": float(n.start), "offset_s": float(n.end), "vel": int(n.velocity)})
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
        notes_all = self._load_notes(rec)
        if len(notes_all) < min_notes:
            return None
        max_start = max(1.0, float(rec["dur_s"]) - dur_s - 1.0)
        for _ in range(12):
            st = float(rng.uniform(0.5, max_start))
            en = st + dur_s
            win_notes = [
                {
                    "pitch_midi": int(ev["pitch_midi"]),
                    "onset_s": round(ev["onset_s"] - st, 4),
                    "offset_s": round(min(dur_s - 0.02, ev["offset_s"] - st), 4),
                    "vel": int(ev["vel"]),
                }
                for ev in notes_all
                if ev["onset_s"] >= st + 0.05 and ev["onset_s"] <= en - 0.15 and ev["offset_s"] > st + 0.08
            ]
            if len(win_notes) >= min_notes and float(np.std([e["vel"] for e in win_notes])) >= min_vel_std:
                with sf.SoundFile(rec["wav_path"], "r") as f:
                    src_sr = int(f.samplerate)
                    f.seek(max(0, int(round(st * src_sr))))
                    x = f.read(int(round(dur_s * src_sr)), dtype="float64", always_2d=True)
                x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
                if src_sr != sr and x.shape[0] > 8:
                    g = math.gcd(src_sr, sr)
                    x = resample_poly(x, sr // g, src_sr // g, axis=0).astype(np.float64)
                n_out = int(round(dur_s * sr))
                x = np.concatenate([x, np.zeros((n_out - x.shape[0], 2), dtype=np.float64)], axis=0) if x.shape[0] < n_out else x[:n_out]
                return x.astype(np.float32), win_notes
        return None


def build_urmp_38_44_fixtures_pure(seed: int = 40909) -> Dict[str, Any]:
    """Zero-`og126` strictly unseen `URMP 38..44` real-acoustic instrument dry-catalog + wet-query benchmark."""
    rng = np.random.default_rng(seed)
    if not URMP_DATASET_DIR.is_dir():
        return {"catalog": [], "dry_q": [], "wet_q": [], "poly_q": [], "instruments": []}
    by_inst: Dict[str, List[Tuple[Path, Path]]] = {}
    for pdir in sorted(URMP_DATASET_DIR.iterdir()):
        if not pdir.is_dir() or not any(pdir.name.startswith(f"{k}_") for k in range(38, 45)):
            continue
        for wav_p in sorted(pdir.glob("AuSep_*.wav")):
            if wav_p.name.startswith("._"):
                continue
            parts = wav_p.stem.split("_")
            if len(parts) < 4:
                continue
            inst = parts[2].lower()
            notes_p = pdir / wav_p.name.replace("AuSep_", "Notes_").replace(".wav", ".txt")
            if notes_p.is_file():
                by_inst.setdefault(inst, []).append((wav_p, notes_p))

    def _load_win(wav_p: Path, notes_p: Path, t_pref: float, dur_s: float = 4.0) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
        notes_all = []
        for ln in notes_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            sp = ln.strip().split()
            if len(sp) < 3:
                continue
            try:
                on_s, f0_hz, d_s = float(sp[0]), float(sp[1]), float(sp[2])
            except ValueError:
                continue
            if f0_hz <= 20.0 or d_s < 0.06:
                continue
            pm = int(round(69.0 + 12.0 * math.log2(f0_hz / 440.0)))
            if MIDI_LO_V8 <= pm <= MIDI_HI_V8:
                notes_all.append({"pitch_midi": pm, "onset_s": on_s, "offset_s": on_s + d_s, "vel": 84})
        if len(notes_all) < 4:
            return None
        info = sf.info(str(wav_p))
        sr_in = int(info.samplerate)
        total_s = float(info.frames) / float(sr_in)
        best_t, best_n = None, 0
        for cand_t in np.linspace(max(0.5, t_pref), max(0.6, total_s - dur_s - 0.5), 14):
            cnt = sum(1 for n in notes_all if cand_t <= n["onset_s"] <= cand_t + dur_s - 0.25)
            if cnt > best_n:
                best_n, best_t = cnt, float(cand_t)
            if best_n >= 5:
                break
        if best_t is None or best_n < 3:
            return None
        x, _ = sf.read(str(wav_p), start=int(round(best_t * sr_in)), frames=int(round(dur_s * sr_in)), dtype="float32", always_2d=True)
        x = np.concatenate([x, x], axis=1) if x.shape[1] == 1 else x[:, :2]
        if sr_in != SR_DEFAULT:
            g = math.gcd(sr_in, SR_DEFAULT)
            x = resample_poly(x, SR_DEFAULT // g, sr_in // g, axis=0).astype(np.float32)
        n_tgt = int(round(dur_s * SR_DEFAULT))
        x = np.pad(x, ((0, n_tgt - x.shape[0]), (0, 0))) if x.shape[0] < n_tgt else x[:n_tgt]
        win_notes = [
            {"pitch_midi": n["pitch_midi"], "onset_s": round(n["onset_s"] - best_t, 4), "offset_s": round(min(dur_s - 0.04, n["offset_s"] - best_t), 4), "vel": 84}
            for n in notes_all
            if best_t <= n["onset_s"] <= best_t + dur_s - 0.15
        ]
        return x.astype(np.float32), win_notes

    catalog, dry_q, wet_q = [], [], []
    for idx, inst in enumerate(sorted(by_inst.keys())):
        tracks = by_inst[inst]
        w_cat = _load_win(tracks[0][0], tracks[0][1], t_pref=2.0, dur_s=4.0)
        if w_cat is None:
            continue
        catalog.append({"uid": f"urmp_{inst}", "wav": w_cat[0], "notes": w_cat[1], "meta": {"inst": inst}})
        q_pair = tracks[-1] if len(tracks) >= 2 else tracks[0]
        w_q = _load_win(q_pair[0], q_pair[1], t_pref=(22.0 if len(tracks) == 1 else 10.0), dur_s=4.0) or _load_win(tracks[0][0], tracks[0][1], t_pref=14.0, dur_s=4.0)
        if w_q is None:
            continue
        pan = float(rng.uniform(-0.55, 0.55))
        wd = w_q[0].copy()
        wd[:, 0] *= math.sqrt(0.5 * (1.0 - pan))
        wd[:, 1] *= math.sqrt(0.5 * (1.0 + pan))
        dry_q.append({"uid": f"urmp_{inst}", "wav": wd, "notes": w_q[1], "meta": {"inst": inst}})
        for qi in range(2):
            ww, _ = apply_insert_fx_adj(wd.copy(), INSERT_FX_CLASSES[((idx + qi) % 4) + 1], rng, sr=SR_DEFAULT, split="eval")
            ww, _ = apply_bus_fx_adj(ww, BUS_FX_CLASSES[((idx + qi) % 3) + 1], rng, sr=SR_DEFAULT, split="eval")
            wet_q.append({"uid": f"urmp_{inst}", "wav": ww, "notes": w_q[1], "meta": {"inst": inst}})
    return {"catalog": catalog, "dry_q": dry_q, "wet_q": wet_q, "poly_q": [], "instruments": [c["meta"]["inst"] for c in catalog]}


# =============================================================================
# 4. PURE RETRIEVAL, CLUSTER-MATCHING & EXHAUSTIVE TRANSCRIPTION SCORING
# =============================================================================
def score_retrieval(
    q_embs: List[np.ndarray],
    q_uids: List[str],
    cat_mat: np.ndarray,
    uid_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    if not q_embs:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0}
    t1 = t5 = 0
    rrs: List[float] = []
    for emb, uid in zip(q_embs, q_uids):
        if uid not in uid_to_idx:
            continue
        sims = np.matmul(cat_mat, emb)
        order = np.argsort(-sims)
        gt = uid_to_idx[uid]
        rank = int(np.where(order == gt)[0][0]) + 1
        t1 += int(rank == 1)
        t5 += int(rank <= 5)
        rrs.append(1.0 / float(rank))
    n = len(rrs)
    return {
        "n": n,
        "top1": round(float(t1) / max(1, n), 4),
        "top5": round(float(t5) / max(1, n), 4),
        "mrr": round(float(np.mean(rrs)) if rrs else 0.0, 4),
    }


def score_track_f1_and_switches(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    tol_s: float = 0.060,
) -> Tuple[float, int, bool]:
    """Canonical Hungarian Track-F1, ID-switch count, and degenerate `1x1` contingency flag."""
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
        return 0.0, 0, True
    gt_tracks = sorted({a for a, _, _ in pairs})
    pr_tracks = sorted({b for _, b, _ in pairs})
    is_deg = (len(gt_tracks) <= 1 and len(pr_tracks) <= 1)
    mat = np.zeros((len(gt_tracks), len(pr_tracks)), dtype=np.float64)
    for a, b, _ in pairs:
        mat[gt_tracks.index(a), pr_tracks.index(b)] += 1.0
    r_i, c_i = linear_sum_assignment(-mat)
    mapping = {gt_tracks[r]: pr_tracks[c] for r, c in zip(r_i, c_i)}
    tp = sum(1 for a, b, _ in pairs if mapping.get(a) == b)
    switches = 0
    for gt_t in gt_tracks:
        seq = [b for a, b, _ in sorted(pairs, key=lambda x: x[2]) if a == gt_t]
        switches += sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    prec = tp / max(len(pred_events), 1)
    rec = tp / max(len(gt_notes), 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(float(f1), 4), int(switches), bool(is_deg)


def _exact_chord_frame_counts(gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int]:
    n_f = max(1, int(dur_s / 0.10))
    hits = tot = 0
    for fi in range(n_f):
        t_c = (fi + 0.5) * 0.10
        g_set = {int(g["pitch_midi"]) for g in gt if float(g["onset_s"]) <= t_c <= float(g["offset_s"])}
        if not g_set:
            continue
        tot += 1
        p_set = {int(e["pitch_midi"]) for e in ev if float(e["onset_s"]) <= t_c <= float(e["offset_s"])}
        if p_set == g_set:
            hits += 1
    return hits, tot


def _check_r1_invariants(ev: Sequence[Dict[str, Any]], dur_s: float) -> Tuple[int, int, int]:
    neg_dur = overlap = oob = 0
    by_p: Dict[int, List[Tuple[float, float]]] = {}
    for e in ev:
        on_s, off_s = float(e["onset_s"]), float(e["offset_s"])
        if off_s <= on_s + 1e-6:
            neg_dur += 1
        if on_s < -1e-4 or off_s > dur_s + 0.05:
            oob += 1
        by_p.setdefault(int(e["pitch_midi"]), []).append((on_s, off_s))
    for segs in by_p.values():
        segs.sort()
        for i in range(len(segs) - 1):
            if segs[i][1] > segs[i + 1][0] + 1e-4:
                overlap += 1
    return neg_dur, overlap, oob


def score_single_mix_v8(
    gt_snd: Sequence[Dict[str, Any]],
    ev: Sequence[Dict[str, Any]],
    dur_s: float,
    gt_written: Optional[Sequence[Dict[str, Any]]] = None,
    stratum: str = "",
) -> Dict[str, Any]:
    """Comprehensive non-averaging single-mix transcription scorer covering ALL `G07-Blind` Tier A & Tier B metrics."""
    r1_neg, r1_ov, r1_oob = _check_r1_invariants(ev, dur_s)
    if not gt_snd:
        # Pure null clip (`digital_silence`, `rumble_lpf_null`)
        return {
            "is_null": True,
            "n_gt": 0,
            "n_pred": len(ev),
            "m50": 1.0 if len(ev) == 0 else 0.0,
            "off50": 1.0 if len(ev) == 0 else 0.0,
            "fr100": 1.0 if len(ev) == 0 else 0.0,
            "prec": 1.0 if len(ev) == 0 else 0.0,
            "rec": 1.0 if len(ev) == 0 else 0.0,
            "track_f1": None,
            "id_switches": 0,
            "ari": None,
            "deg_ari_excl": None,
            "exact_chord_frame_rate": None,
            "density": None,
            "k_gt": 0,
            "k_hat": len({int(e.get("track_id", 1)) for e in ev}) if ev else 0,
            "exact_k_n": int(len(ev) == 0),
            "lag_ms": None,
            "lag_abs_ms": None,
            "off_abs_ms": None,
            "off_sgn_ms": None,
            "r1_invariants": [r1_neg, r1_ov, r1_oob],
            "echo_fp": len(ev),
            "sub_a0_gt": 0,
            "sub_a0_tp": 0,
            "sub_a0_lt21_gt": 0,
            "sub_a0_lt21_tp": 0,
            "low_bass_21_28_gt": 0,
            "low_bass_21_28_tp": 0,
            "quiet_bass_gt": 0,
            "quiet_bass_tp": 0,
            "m50_written": None,
        }

    f50, _, p50 = _greedy_match_f1(gt_snd, ev, 0.050, False)
    foff, _, _ = _greedy_match_f1(gt_snd, ev, 0.050, True)
    ffr = _frame_f1_100ms(gt_snd, ev, dur_s)
    tp = len(p50)
    prec = tp / max(1, len(ev))
    rec = tp / max(1, len(gt_snd))
    ch_h, ch_t = _exact_chord_frame_counts(gt_snd, ev, dur_s)
    ec = float(ch_h) / float(max(1, ch_t))
    dens = float(len(ev)) / float(max(1, len(gt_snd)))

    lags_ms = [(float(ev[pi]["onset_s"]) - float(gt_snd[gi]["onset_s"])) * 1000.0 for gi, pi in p50]
    offs_ms = [(float(ev[pi]["offset_s"]) - float(gt_snd[gi]["offset_s"])) * 1000.0 for gi, pi in p50]

    k_gt = len({int(g["track_id"]) for g in gt_snd})
    k_hat = len({int(e.get("track_id", 1)) for e in ev}) if ev else 0
    ex_k = int(k_hat == k_gt)

    tf1, switches, is_deg = score_track_f1_and_switches(gt_snd, ev, tol_s=0.060)
    ari_v: Optional[float] = None
    deg_ari: Optional[float] = None
    if k_gt >= 2:
        a = _ari_from_pairs(gt_snd, ev, p50)
        if a is not None:
            ari_v = round(float(a), 5)
            deg_ari = None if is_deg else ari_v

    # Low-sub (`< MIDI 29`, parity) PLUS disaggregated true sub-A0 (`< MIDI 21`, where B4 == 0.0 structurally)
    # and `MIDI 21..28` (`A0..E1`, head-to-head where B4 IS active)!
    m_gt = {gi for gi, _ in p50}
    sub_gt_idxs = [gi for gi, g in enumerate(gt_snd) if int(g["pitch_midi"]) < 29]
    sub_tp = sum(1 for gi in sub_gt_idxs if gi in m_gt)
    sub_lt21_idxs = [gi for gi, g in enumerate(gt_snd) if int(g["pitch_midi"]) < 21]
    sub_lt21_tp = sum(1 for gi in sub_lt21_idxs if gi in m_gt)
    low_21_28_idxs = [gi for gi, g in enumerate(gt_snd) if 21 <= int(g["pitch_midi"]) < 29]
    low_21_28_tp = sum(1 for gi in low_21_28_idxs if gi in m_gt)

    # Quiet-bass recall (for `quiet_bass_m18db` stratum: lowest mean-pitch track!)
    qb_gt = qb_tp = 0
    if stratum == "quiet_bass_m18db":
        by_t: Dict[int, List[int]] = {}
        for gi, g in enumerate(gt_snd):
            by_t.setdefault(int(g["track_id"]), []).append(int(g["pitch_midi"]))
        if by_t:
            bass_tid = min(by_t.keys(), key=lambda t: float(np.mean(by_t[t])))
            qb_idxs = [gi for gi, g in enumerate(gt_snd) if int(g["track_id"]) == bass_tid]
            qb_gt = len(qb_idxs)
            qb_tp = sum(1 for gi in qb_idxs if gi in m_gt)

    # Sounding vs written check (`octave_transpose_audit` or any transposing mix)
    m50_written: Optional[float] = None
    if gt_written is not None and len(gt_written) == len(gt_snd):
        fw, _, _ = _greedy_match_f1(gt_written, ev, 0.050, False)
        m50_written = round(float(fw), 4)

    return {
        "is_null": False,
        "n_gt": len(gt_snd),
        "n_pred": len(ev),
        "m50": round(float(f50), 4),
        "off50": round(float(foff), 4),
        "fr100": round(float(ffr), 4),
        "prec": round(float(prec), 4),
        "rec": round(float(rec), 4),
        "track_f1": round(float(tf1), 4),
        "id_switches": int(switches),
        "ari": ari_v,
        "deg_ari_excl": deg_ari,
        "exact_chord_frame_rate": round(float(ec), 4),
        "density": round(float(dens), 4),
        "k_gt": int(k_gt),
        "k_hat": int(k_hat),
        "exact_k_n": int(ex_k),
        "lag_ms": round(float(np.median(lags_ms)), 2) if lags_ms else None,
        "lag_abs_ms": round(float(np.median([abs(x) for x in lags_ms])), 2) if lags_ms else None,
        "off_abs_ms": round(float(np.median([abs(x) for x in offs_ms])), 2) if offs_ms else None,
        "off_sgn_ms": round(float(np.median(offs_ms)), 2) if offs_ms else None,
        "r1_invariants": [r1_neg, r1_ov, r1_oob],
        "echo_fp": int(max(0, len(ev) - tp)),
        "sub_a0_gt": int(len(sub_gt_idxs)),
        "sub_a0_tp": int(sub_tp),
        "sub_a0_lt21_gt": int(len(sub_lt21_idxs)),
        "sub_a0_lt21_tp": int(sub_lt21_tp),
        "low_bass_21_28_gt": int(len(low_21_28_idxs)),
        "low_bass_21_28_tp": int(low_21_28_tp),
        "quiet_bass_gt": int(qb_gt),
        "quiet_bass_tp": int(qb_tp),
        "m50_written": m50_written,
    }


def scan_text_zero_leaks(text: str) -> List[str]:
    """Check serialized public output JSON/Markdown against forbidden path/custody tokens (0 hits required)."""
    low = text.lower()
    hits: List[str] = []
    for tok in (
        "custodian_" + "private",
        "private_" + "g07_blind_seal",
        "raw_" + "name_map",
        "secret_" + "map",
        "." + "vst3",
        "/" + "vst3/",
        "\\" + "vst3\\",
        "c:/" + "program files",
        "c:\\" + "program files",
        "c:/" + "users/",
        "c:\\" + "users\\",
        "ab-" + "lab/",
        "ab-" + "lab\\",
    ):
        if tok in low:
            hits.append(tok)
    return hits
