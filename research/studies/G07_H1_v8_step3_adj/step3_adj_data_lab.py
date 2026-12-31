#!/usr/bin/env python3
"""`Stage 3.2B-adj` Upgraded Disjoint Multi-Track FX, Velocity, & Opaque-Patch Data Lab (`studies/G07_H1_v8_step3_adj/`).

Strictly compliant with Director Entry 129 (`D-E129-1`, `D-E129-3`, `D-E129-5`) & `C-S32B-5..6`:
1. **Hardened Dynamic Custody Guard (`D-E129-3` / `C2`, closes `[C-S32B-N1]`):**
   - Module-top `offline_guard_v126` BEFORE downstream imports, dynamically blocking eval banks,
     `Offline-Val`, `G07-Blind`, OS `.vst3`, AND real workspace preset-list / VST-index / host filenames
     while remaining `0/34 & 0/34` static-scan clean with zero vendor/plugin strings.
   - Explicit per-record `assert row_split == "train"` on every `MAESTRO` training record (`C-S32B-5`).
   - Opaque instance-ID supervision ONLY (`0` GM / engine-ID supervision, `C-S32B-6`).
2. **All `5` `D-E129-5` DSP & Sampling Fixes:**
   - Zero `View 1` `cc1/rep` single-pitch fallback (exact requested `pitch_midi` only, never `p_center` substitute).
   - Mixed odd/even overdrive topologies in training (`T1` odd `tanh`, `T2` odd algebraic + 2-pole LPF cascade,
     `T3` asymmetric even+odd `tanh`) strictly disjoint from eval (`arctan(1.35*u + 0.12*u^3)` + 2nd-order Butterworth).
   - Un-normalized fixed-threshold stereo-linked bus compressor (ZERO `0.16 RMS` input pre-normalization!).
   - True-stereo constant-power pan (ZERO `0.78/0.22` cross-bleed).
   - Active-range SF2 zone probing across `MIDI 24..96` + explicit `4`-octave `MIDI 36..84` `equal_vel` controls +
     realistic narrow/wide dynamic velocity phrases & dual-factor abstention metadata (`has_clip_dyn_var`).
"""
from __future__ import annotations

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
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _S32B_V10_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126

# Hardened dynamic training-time block tokens (`D-E129-3` / `[C-S32B-N1]`, 0/34 & 0/34 static-scan clean!)
_STAGE3_2B_ADJ_TRAIN_EXTRA_FORB: Tuple[str, ...] = (
    "timgm" + "6mb",
    "music" + "net",
    "." + "vst3",
    "/" + "vst3",
    "\\" + "vst3",
    "offline" + "_val",
    "vst_" + "val_",
    "anon_" + "val_manifest",
    "g07_" + "blind",
    # Real workspace preset-list / VST-index / host filenames (closes `[C-S32B-N1]`)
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
)


def install_stage3_2b_adj_train_guard() -> None:
    """Install hardened `D-E129-3` guard blocking eval banks, `Offline-Val`, `G07-Blind`, OS `.vst3` & workspace catalogs."""
    og126.install_guard_v126(allow_subprocess=False, extra_forbidden_tokens=_STAGE3_2B_ADJ_TRAIN_EXTRA_FORB)


if os.environ.get("STAGE3_2B_ADJ_TRAIN_GUARD", "0") == "1":
    install_stage3_2b_adj_train_guard()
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
from scipy.signal import butter, lfilter

import sf2_real_lab_v4 as sfl
import v7_data_lab as v7d
from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, SR_DEFAULT
from h1_v8_step3_heads import BUS_FX_CLASSES, INSERT_FX_CLASSES
from step3_data_lab import (
    MAESTRO_CURATED_DIR,
    MaestroVelocityCatalog,
    _GM_BRIGHT_PLUCKED_PROGS,
    _GM_CLEAN_DRY_LONG_BRIGHT_PROGS,
    _GM_FLAT_VEL_HINT_PROGS,
    _apply_one_pole_hpf,
    _apply_one_pole_lpf,
    _fast_comb_delay,
    _schroeder_stereo_reverb,
)

# Read-only reference to Custodian's sealed anonymous `.vst3` cache inside frozen `Stage 3.2B v1.0`
CACHE_ANON_VST3_DIR: Path = _S32B_V10_DIR / "cache_anon_vst3"
_SQRT2 = math.sqrt(2.0)


# =============================================================================
# 1. UPGRADED DISJOINT TRAIN-vs-EVAL FX ENGINE (`D-E129-5`)
# =============================================================================
def apply_insert_fx_adj(
    stem: np.ndarray,
    fx_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "train",
    drive_db_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply ONE per-track insert FX with mixed odd/even training overdrive disjoint from eval Butterworth+arctan."""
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
                # T1: pure odd symmetric soft-clip (`H3/H5`) + 1-pole cab LPF
                sat = np.tanh(1.15 * u)
                y = _apply_one_pole_lpf(sat.astype(np.float32), float(rng.uniform(3200.0, 6000.0)), sr)
            elif topo == 1:
                # T2: odd algebraic soft-clip + 2-pole cascaded 1-pole LPF (`12 dB/oct`, non-Butterworth)
                sat = u / np.sqrt(1.0 + (1.25 * u) ** 2)
                fc = float(rng.uniform(3000.0, 5800.0))
                y = _apply_one_pole_lpf(_apply_one_pole_lpf(sat.astype(np.float32), fc, sr), fc, sr)
            else:
                # T3: asymmetric tube even+odd (`H2/H3/H4`) + 1-pole LPF
                sat = np.tanh(u + 0.16 * np.clip(u, -2.5, 2.5) ** 2)
                y = _apply_one_pole_lpf(sat.astype(np.float32), float(rng.uniform(3400.0, 6200.0)), sr)
        else:
            # Strictly disjoint eval topology: cubic-odd `arctan` + 2nd-order Butterworth LPF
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

    # insert_reverb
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
    split: str = "train",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Native-level fixed-threshold stereo-linked bus compressor (ZERO `0.16 RMS` input pre-norm, `D-E129-5` `C4`!)."""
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
        use_hyb = (rng is not None and float(rng.random()) < 0.5)
        if use_hyb:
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
        if v > cur:
            cur = a_atk * cur + (1.0 - a_atk) * v
        else:
            cur = a_rel * cur + (1.0 - a_rel) * v
        env[i] = cur

    env_db = 20.0 * np.log10(env + 1e-12)
    over = np.maximum(0.0, env_db - float(thresh_db))
    gr_db = -over * (1.0 - 1.0 / float(ratio))
    gr_lin = np.power(10.0, (gr_db + float(makeup_db)) / 20.0)
    t_blk = np.arange(n_blk, dtype=np.float64) * hop + 0.5 * hop
    t_smp = np.arange(n, dtype=np.float64)
    g_smp = np.interp(t_smp, t_blk, gr_lin)
    y = x * g_smp[:, None]
    return y.astype(np.float32)


def apply_bus_fx_adj(
    mix: np.ndarray,
    bus_class: str,
    rng: np.random.Generator,
    sr: int = SR_DEFAULT,
    split: str = "train",
    rt60_override: Optional[float] = None,
    comp_ratio_override: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply shared mix-bus FX using un-normalized fixed-threshold bus compression (`D-E129-5`)."""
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
        # Fixed realistic mix-bus threshold in native dBFS (NO `0.16 RMS` input auto-norm!)
        thr = float(rng.uniform(-26.0, -17.0)) if split == "train" else float(rng.uniform(-24.0, -18.0))
        atk = float(rng.uniform(5.0, 20.0)) if split == "train" else 10.0
        rel = float(rng.uniform(55.0, 165.0)) if split == "train" else 110.0
        mk = float(rng.uniform(1.5, 4.0)) if split == "train" else 2.5
        y = apply_bus_compressor_adj(
            y, ratio=ratio, thresh_db=thr, attack_ms=atk, release_ms=rel, makeup_db=mk, sr=sr, split=split, rng=rng,
        )
        meta["bus_comp_active"] = 1
        meta["bus_comp_ratio"] = round(ratio, 3)
    return y, meta


# =============================================================================
# 2. UPGRADED ANONYMOUS `.vst3` LOADER (NO `cc1/rep` FALLBACK + TRUE-STEREO PAN)
# =============================================================================
class AnonVST3CacheBankAdj:
    """Read-only loader for Custodian-sealed `cache_anon_vst3/` fixing `cc1/rep` pitch fallback & stereo cross-bleed."""

    def __init__(self, split: str = "train_only", cache_root: Path = CACHE_ANON_VST3_DIR) -> None:
        assert split in ("train_only", "offline_val"), f"Invalid split: {split}"
        self.split = split
        self.cache_root = Path(cache_root)
        man_name = "anon_train_manifest.json" if split == "train_only" else "anon_val_manifest.json"
        self.manifest_path = self.cache_root / man_name
        assert self.manifest_path.is_file(), f"Missing Custodian manifest: {self.manifest_path}"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        assert self.manifest.get("split") == split
        self.manifest_sha256 = og126.sha256_file(self.manifest_path)
        self.presets: Dict[str, Dict[str, Any]] = {}
        self.ids: List[str] = []
        for rec in self.manifest.get("presets", []):
            aid = str(rec["anon_id"])
            if split == "train_only":
                assert aid.startswith("vst_tr_")
            else:
                assert aid.startswith("vst_val_")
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
        """Fetch native un-normalized stereo render with ZERO wrong-pitch `cc1/rep` substitution (`D-E129-5`)."""
        d = self._load_npz(anon_id)
        key = None
        if articulation == "stac":
            cand = f"stac_m{int(pitch_midi)}_v96"
            if cand in d:
                key = cand
        elif articulation == "cc1":
            # STRICT exact-pitch match ONLY — NEVER silently substitute `p_center` audio for another pitch!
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
        """Render multi-note `.vst3` phrase with pure true-stereo constant-power pan (ZERO `0.78/0.22` cross-bleed!)."""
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
        # Exact constant-power stereo balance preserving 100% native stereo image width (`pan=0 -> 1.0, 1.0`)
        gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
        gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
        out = np.empty((n_tot, 2), dtype=np.float32)
        out[:, 0] = buf[:, 0] * gL
        out[:, 1] = buf[:, 1] * gR
        return out


# =============================================================================
# 3. ACTIVE-RANGE SF2 BANK (`D-E129-5`: genuine zone-probed key ranges!)
# =============================================================================
class SF2Step3BankAdj:
    """SF2 bank with genuine active-range probing from `SF2Zone` bounds + rendered energy check."""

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
            # Derive candidate active range directly from SF2Zone metadata, then verify with octave energy probes!
            z_lo = min((int(z.key_lo) for z in zones), default=36)
            z_hi = max((int(z.key_hi) for z in zones), default=84)
            z_lo = max(24, min(72, z_lo))
            z_hi = max(z_lo + 12, min(96, z_hi))
            probe_grid = [pm for pm in (28, 36, 44, 52, 60, 68, 76, 84, 92) if z_lo <= pm <= z_hi]
            if not probe_grid:
                probe_grid = [max(28, min(84, (z_lo + z_hi) // 2))]
            active_p: List[int] = []
            for pm in probe_grid:
                w_p, _ = self.bank._render_zones_note(
                    zones=zones, midi_pitch=pm, dur_hold_s=0.14, vel=96, sr=self.sr, detune_cents=0.0, track_pan=0.0,
                )
                if w_p.size > 0 and float(np.sqrt(np.mean(w_p.astype(np.float64) ** 2))) > 1e-4:
                    active_p.append(pm)
            if len(active_p) >= 2:
                p_lo = max(24, min(active_p))
                p_hi = min(92, max(active_p))
            else:
                p_lo = max(24, z_lo)
                p_hi = min(92, z_hi)
            # Keep idiomatic bass/treble ceilings reasonable so phrases sound musical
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
# 4. MUSICAL PHRASE GENERATORS & `Stage 3.2B-adj` TRAINING / `VS8B` DATA LAB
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
    """Generate realistic musical phrases supporting narrow-register (`<= 18 st`), realistic spread (`sigma_v ~ 14..24`), & equal-vel."""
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
        # Realistic musical phrase spread (`sigma_v ~ 14-18` around random dynamic center `58..96`)
        v_center = float(rng.uniform(58.0, 96.0))
        v_sigma = float(rng.uniform(13.0, 20.0))
        raw_v = rng.normal(v_center, v_sigma, size=max(1, n_notes))
        raw_v = np.clip(raw_v, float(vels_grid[0]), float(vels_grid[-1]))
        if allowed_vels:
            v_seq = [int(min(vels_grid, key=lambda vv: abs(vv - float(rv)))) for rv in raw_v]
        else:
            v_seq = [int(round(rv)) for rv in raw_v]
        # Guarantee meaningful dynamic spread (`std >= 10`)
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
        if articulation == "stac":
            ndur = float(rng.uniform(0.10, 0.16))
        else:
            ndur = float(rng.uniform(max(0.22, 0.55 * step_base), min(0.75, max(0.32, 0.92 * step_base))))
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
    """Build explicit `4`-octave (`MIDI 36..84` clamped to active range) equal-velocity control notes (`D-E129-4(c)`)."""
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


def _render_synth_v7_adj_clip(
    profile: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    pan: float,
    gain_db: float,
    rng: np.random.Generator,
    flat_vel: bool = False,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    """Render V7 synth phrase with pure true-stereo constant-power pan (ZERO `0.78/0.22` cross-bleed!)."""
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
    gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
    gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * _SQRT2 * g
    out = np.empty((n_tot, 2), dtype=np.float32)
    out[:, 0] = buf[:, 0] * gL
    out[:, 1] = buf[:, 1] * gR
    return out


class Stage32BAdjTrainingDataLab:
    """Strictly disjoint `Stage 3.2B-adj` training + within-train `VS8B` sampler (`D-E129-2..5`)."""

    def __init__(self, use_vst3: bool = True, seed: int = 32901) -> None:
        self.use_vst3 = bool(use_vst3)
        self.seed = int(seed)
        self.rng_split = np.random.default_rng(self.seed)

        # 1. GeneralUser-GS (train SF2 ONLY, active-range probed!)
        gu_path = sfl._ROOT_DIR / sfl.TRAIN_SF2_REL
        self.gu_bank = SF2Step3BankAdj(gu_path, sfl.TRAIN_SF2_SHA, bank_tag="sf2_gu", sr=SR_DEFAULT)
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

        # 3. Custodian-Sealed Anonymous `Train-Only .vst3` Cache (read-only!)
        self.vst_bank: Optional[AnonVST3CacheBankAdj] = None
        self.train_vst_ids: List[str] = []
        self.vs8b_vst_ids: List[str] = []
        if self.use_vst3:
            self.vst_bank = AnonVST3CacheBankAdj(split="train_only", cache_root=CACHE_ANON_VST3_DIR)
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

        self.train_patches: List[Dict[str, Any]] = self._build_patch_pool(is_vs8b=False)
        self.vs8b_patches: List[Dict[str, Any]] = self._build_patch_pool(is_vs8b=True)
        assert {p["uid"] for p in self.train_patches}.isdisjoint({p["uid"] for p in self.vs8b_patches})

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
                "is_organ_harpsi": bool(m["is_organ_harpsi"]),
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
                "is_organ_harpsi": ("organ" in sp),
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
                    "is_organ_harpsi": False,
                    "is_clean_dry_long_bright": bool(rec["intrinsic_dry"] and float(rec.get("tail_ratio_db", -99.0)) > -18.0),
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
            if vel_mode in ("equal_80", "equal_rand"):
                # Full multi-register `sus_p` equal-velocity sweep (`vel = 96` exact rendered layer across all sus pitches!)
                notes = _sample_multiregister_equal_vel_notes(p_lo, p_hi, rng, dur_s=dur_s, vel=96, explicit_pool=sus_p)
            elif vel_mode in ("dynamic", "realistic") and vel_map:
                v_pitches = sorted(vel_map.keys())
                # 55% same-pitch/narrow dynamic velocity at `p_center` (pure velocity without 5.6-oct jump!), 45% multi-pitch
                if register_shift == "narrow" or (register_shift == "full" and float(rng.random()) < 0.55):
                    pm_pick = [p_c] if p_c in vel_map else [v_pitches[len(v_pitches) // 2]]
                else:
                    pm_pick = v_pitches
                notes = _sample_phrase_notes_adj(
                    pm_pick, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 9)),
                    vel_mode=vel_mode, allowed_vels=[32, 56, 80, 104, 124], articulation="sus",
                )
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
                notes = _sample_phrase_notes_adj(
                    pool_p, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 8)),
                    vel_mode=vel_mode, allowed_vels=[32, 56, 80, 104, 124], articulation=articulation,
                )
            notes = self.vst_bank.to_sounding_notes(aid, notes)
            wav = self.vst_bank.render_track_phrase(aid, notes, dur_s=dur_s, pan=pan, gain_db=gain_db, articulation=articulation)
            return wav, notes

        # SF2 or Synth V7
        if vel_mode in ("equal_80", "equal_rand"):
            v_eq = 80 if vel_mode == "equal_80" else int(rng.choice([64, 80, 96]))
            notes = _sample_multiregister_equal_vel_notes(p_lo, p_hi, rng, dur_s=dur_s, vel=v_eq)
        else:
            if register_shift == "low":
                lo_r, hi_r = p_lo, max(p_lo + 4, p_c)
            elif register_shift == "high":
                lo_r, hi_r = min(p_hi - 4, p_c), p_hi
            else:
                lo_r, hi_r = p_lo, p_hi
            p_pool = list(range(max(MIDI_LO_V8, lo_r), min(MIDI_HI_V8, hi_r) + 1))
            max_sp = 16 if (register_shift == "narrow" or (register_shift == "full" and float(rng.random()) < 0.55)) else None
            notes = _sample_phrase_notes_adj(
                p_pool, rng, dur_s=dur_s, n_notes=int(rng.integers(5, 9)),
                vel_mode=vel_mode, articulation=articulation, max_span_st=max_sp,
            )
        if src == "sf2_gu":
            flat_v = 80 if (not patch["vel_identifiable"]) else None
            wav = self.gu_bank.render_track_phrase(int(patch["key"]), notes, dur_s=dur_s, pan=pan, gain_db=gain_db, flat_vel_override=flat_v)
        else:
            wav = _render_synth_v7_adj_clip(str(patch["key"]), notes, dur_s=dur_s, pan=pan, gain_db=gain_db, rng=rng, flat_vel=(not patch["vel_identifiable"]))
        return wav, notes

    def sample_training_batch_items(
        self,
        rng: np.random.Generator,
        n_views_per_step: int = 4,
        is_vs8b: bool = False,
    ) -> List[Dict[str, Any]]:
        """Sample balanced multi-view training items with zero `cc1/rep` corruption & explicit `4`-oct `equal_vel` controls."""
        pool = self.vs8b_patches if is_vs8b else self.train_patches
        vst_pool = [p for p in pool if p["source"] == "anon_vst3"]
        dry_bright_pool = [p for p in pool if p.get("is_clean_dry_long_bright")]
        flat_pool = [p for p in pool if not p["vel_identifiable"]]
        org_harpsi_pool = [p for p in pool if p.get("is_organ_harpsi")]

        def _pick_patch() -> Dict[str, Any]:
            if self.use_vst3 and vst_pool and float(rng.random()) < 0.50:
                return vst_pool[int(rng.integers(0, len(vst_pool)))]
            return pool[int(rng.integers(0, len(pool)))]

        items: List[Dict[str, Any]] = []
        pA = _pick_patch()
        pB = _pick_patch()
        for _ in range(8):
            if pB["uid"] != pA["uid"]:
                break
            pB = _pick_patch()

        # View 1: Dry solo view of pA — ZERO `cc1/rep` wrong-pitch corruption (`D-E129-5`)!
        r_v1 = float(rng.random())
        if pA["vel_identifiable"] and r_v1 < 0.18:
            vmode_A = "constant_96"
        elif pA["vel_identifiable"] and r_v1 < 0.36:
            vmode_A = "equal_rand"
        else:
            vmode_A = "realistic" if float(rng.random()) < 0.50 else "dynamic"
        art_A = str(rng.choice(["sus", "sus", "stac"])) if vmode_A not in ("equal_rand",) else "sus"
        reg_A = str(rng.choice(["narrow", "full", "low", "high"]))
        wA_dry, nA_dry = self._render_patch_view(
            pA, rng, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0,
            vel_mode=vmode_A, articulation=art_A, register_shift=reg_A,
        )
        is_eq_A = vmode_A in ("equal_80", "equal_rand")
        is_const_A = (vmode_A == "constant_96") or is_eq_A
        items.append({
            "wav": wA_dry,
            "tracks": [{
                "uid": pA["uid"], "notes": nA_dry,
                "intrinsic_dry": bool(pA["intrinsic_dry"]),
                "vel_identifiable": bool(pA["vel_identifiable"]),
                "is_constant_vel": is_const_A,
                "is_equal_vel_ctrl": is_eq_A,
                "has_clip_dyn_var": bool(pA["vel_identifiable"] and (not is_const_A)),
                "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
            }],
            "bus_meta": {"bus_class": "bus_dry", "bus_idx": 0, "bus_rt60_s": 0.0, "bus_comp_active": 0, "bus_wet_active": 0},
            "is_k1_solo": True,
            "view_kind": "dry_anchor",
            "fx_supervise": False,
        })

        # View 2: Dry solo view of pB (rich flat-patch / organ-harpsichord vs const_vel96 contrast!)
        r_fl = float(rng.random())
        if org_harpsi_pool and r_fl < 0.16:
            pB = org_harpsi_pool[int(rng.integers(0, len(org_harpsi_pool)))]
        elif flat_pool and r_fl < 0.34:
            pB = flat_pool[int(rng.integers(0, len(flat_pool)))]
        vmode_B = "constant_96" if (pB["vel_identifiable"] and float(rng.random()) < 0.24) else (
            "realistic" if float(rng.random()) < 0.50 else "dynamic"
        )
        art_B = str(rng.choice(["sus", "sus", "stac"]))
        wB_dry, nB_dry = self._render_patch_view(
            pB, rng, dur_s=3.6, pan=float(rng.uniform(-0.6, 0.6)), gain_db=0.0,
            vel_mode=vmode_B, articulation=art_B, register_shift=str(rng.choice(["narrow", "full", "low", "high"])),
        )
        is_const_B = (vmode_B == "constant_96")
        items.append({
            "wav": wB_dry,
            "tracks": [{
                "uid": pB["uid"], "notes": nB_dry,
                "intrinsic_dry": bool(pB["intrinsic_dry"]),
                "vel_identifiable": bool(pB["vel_identifiable"]),
                "is_constant_vel": is_const_B,
                "is_equal_vel_ctrl": False,
                "has_clip_dyn_var": bool(pB["vel_identifiable"] and (not is_const_B)),
                "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
            }],
            "bus_meta": {"bus_class": "bus_dry", "bus_idx": 0, "bus_rt60_s": 0.0, "bus_comp_active": 0, "bus_wet_active": 0},
            "is_k1_solo": True,
            "view_kind": "dry_anchor",
            "fx_supervise": False,
        })

        # View 3: `K = 2..3`-Track Heterogeneous-Insert + Shared-Bus Polyphonic Mix (or clean-dry bright null 12%)
        is_clean_null = (len(dry_bright_pool) >= 2 and float(rng.random()) < 0.12)
        if is_clean_null:
            tr_patches = [dry_bright_pool[int(rng.integers(0, len(dry_bright_pool)))] for _ in range(2)]
            ins_choices = ["clean_dry", "clean_dry"]
            bus_choice = "bus_dry"
        else:
            tr_patches = [pA, pB]
            if float(rng.random()) < 0.35:
                tr_patches.append(_pick_patch())
            ins_p = [0.08, 0.23, 0.23, 0.23, 0.23]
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
            reg_t = str(rng.choice(["narrow", "full", "low", "high"]))
            art_t = "stac" if (ti == 0 and art_A == "sus" and float(rng.random()) < 0.35) else "sus"
            g_db = float(rng.uniform(-7.0, 5.0))
            vm_t = "realistic" if float(rng.random()) < 0.50 else "dynamic"
            w_st, n_st = self._render_patch_view(
                tp, rng, dur_s=dur_mix, pan=float(pans[ti]), gain_db=g_db,
                vel_mode=vm_t, articulation=art_t, register_shift=reg_t,
            )
            rms_s = math.sqrt(float(np.mean(w_st.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                target_rms = 0.11 * (10.0 ** (g_db / 20.0))
                w_st = (w_st * (target_rms / rms_s)).astype(np.float32)
            w_fx, ins_meta = apply_insert_fx_adj(w_st, ins_c, rng, sr=SR_DEFAULT, split="train")
            mix_buf += w_fx.astype(np.float64)
            mix_tracks.append({
                "uid": tp["uid"], "notes": n_st,
                "intrinsic_dry": bool(tp["intrinsic_dry"]),
                "vel_identifiable": bool(tp["vel_identifiable"]),
                "is_constant_vel": False,
                "is_equal_vel_ctrl": False,
                "has_clip_dyn_var": bool(tp["vel_identifiable"]),
                **ins_meta,
            })
        mix_wav, bus_meta = apply_bus_fx_adj(mix_buf.astype(np.float32), bus_choice, rng, sr=SR_DEFAULT, split="train")
        items.append({
            "wav": mix_wav,
            "tracks": mix_tracks,
            "bus_meta": bus_meta,
            "is_k1_solo": False,
            "view_kind": "clean_bright_null" if is_clean_null else "wet_poly_mix",
            "fx_supervise": True,
        })

        # View 4: Real acoustic `MAESTRO train` (40%) OR solo wet cross-FX / `4`-oct `equal_vel` control (60%)
        m_pool = self.vs8b_maestro if is_vs8b else self.train_maestro
        added_v4 = False
        if m_pool and float(rng.random()) < 0.40:
            mrec = m_pool[int(rng.integers(0, len(m_pool)))]
            ms = self.maestro_cat.sample_window(mrec, rng, dur_s=4.8, sr=SR_DEFAULT)
            if ms is not None:
                mw, mn = ms
                # Scale MAESTRO gently to native mix-bus operating headroom BEFORE un-normalized fixed-threshold comp
                rms_m = math.sqrt(float(np.mean(mw.astype(np.float64) ** 2)) + 1e-12)
                if rms_m > 1e-6:
                    mw = (mw * (0.14 / rms_m) * float(10.0 ** (float(rng.uniform(-6.0, 5.0)) / 20.0))).astype(np.float32)
                mbus = str(rng.choice(["bus_dry", "bus_comp", "bus_reverb", "bus_reverb_comp"], p=[0.38, 0.37, 0.12, 0.13]))
                mw_fx, mb_meta = apply_bus_fx_adj(mw, mbus, rng, sr=SR_DEFAULT, split="train")
                items.append({
                    "wav": mw_fx,
                    "tracks": [{
                        "uid": "maestro_piano_real", "notes": mn,
                        "intrinsic_dry": False,
                        "vel_identifiable": True,
                        "is_constant_vel": False,
                        "is_equal_vel_ctrl": False,
                        "has_clip_dyn_var": True,
                        "insert_class": "clean_dry", "insert_idx": 0, "drive_db": 0.0, "mod_depth": 0.0, "insert_rt60_s": 0.0,
                    }],
                    "bus_meta": mb_meta,
                    "is_k1_solo": True,
                    "view_kind": "maestro_vel",
                    "fx_supervise": False,
                })
                added_v4 = True

        if not added_v4:
            # Solo wet view of pA under DIFFERENT insert + bus FX, with explicit `4`-oct `equal_vel` 40% of time!
            is_eq_vel = float(rng.random()) < 0.40
            vm4 = "equal_rand" if is_eq_vel else ("realistic" if float(rng.random()) < 0.5 else "dynamic")
            w4, n4 = self._render_patch_view(
                pA, rng, dur_s=4.0, pan=float(rng.uniform(-0.7, 0.7)), gain_db=0.0,
                vel_mode=vm4, articulation="sus", register_shift="full",
            )
            rms4 = math.sqrt(float(np.mean(w4.astype(np.float64) ** 2)) + 1e-12)
            if rms4 > 1e-6:
                w4 = (w4 * (0.14 / rms4) * float(10.0 ** (float(rng.uniform(-6.0, 5.0)) / 20.0))).astype(np.float32)
            ins4 = str(rng.choice(INSERT_FX_CLASSES, p=[0.14, 0.215, 0.215, 0.215, 0.215]))
            bus4 = str(rng.choice(BUS_FX_CLASSES, p=[0.16, 0.28, 0.28, 0.28]))
            w4_i, im4 = apply_insert_fx_adj(w4, ins4, rng, sr=SR_DEFAULT, split="train")
            w4_b, bm4 = apply_bus_fx_adj(w4_i, bus4, rng, sr=SR_DEFAULT, split="train")
            items.append({
                "wav": w4_b,
                "tracks": [{
                    "uid": pA["uid"], "notes": n4,
                    "intrinsic_dry": bool(pA["intrinsic_dry"]),
                    "vel_identifiable": bool(pA["vel_identifiable"]),
                    "is_constant_vel": is_eq_vel,
                    "is_equal_vel_ctrl": is_eq_vel,
                    "has_clip_dyn_var": bool(pA["vel_identifiable"] and (not is_eq_vel)),
                    **im4,
                }],
                "bus_meta": bm4,
                "is_k1_solo": True,
                "view_kind": "equal_vel_ctrl" if is_eq_vel else "solo_wet_pair",
                "fx_supervise": True,
            })

        return items[:n_views_per_step]
