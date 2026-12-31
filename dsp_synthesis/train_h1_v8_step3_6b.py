#!/usr/bin/env python3
"""Zero-Leakage Stage 6B Arm 1 (`6B-1`) Dry Timbre Trainer -> `H1_V8_STEP3_6B`.

Strictly compliant with Director Entry 143 (`D-E143-1..D-E143-7`) and `D-E128-4` mathematical invariants:
1. **Strict OS-Level Zero-Leakage Custody Guard (`sys.addaudithook`):**
   - Installed strictly BEFORE loading any corpus or audio file.
   - Blocks ALL `6` locked `corpus_manifest.json` val slugs (`d_angelo_lady`, `imogen_heap_hide_seek`,
     `kendrick_lamar_count_me_out`, `mutt_leon_thomas`, `the_internet_girl_feat_kaytranada`,
     `toro_y_moi_still_sound`), ALL benchmark/protected slugs (`not_fair_real`, `ordinary_toro`,
     `the_internet_girl`, `rose_quartz`, `ordinary_pleasure`), `_quarantined`, `custodian_private`,
     `AB-Lab`, `immutable_export`, retired blinds `G01..G07`, `auditions_*`, `songs/recipes`, and `omnisphere`.
   - Programmatically asserts `val_train_overlap == []` and `57/57` frozen `R71-Branch-G` pins `PRE == POST = True`.
2. **Exact Non-Destructive Factorization (`0.0` FX-Head & Core Drift):**
   - Initializes from byte-frozen `H1_V8_STEP3_FACTORIZED` (`h1_v8_step3_full_best.pt`, `8e5db1fb...`).
   - Freezes `core` (`88ed40ae...`), `hf_enc`, `hf_gate_mlp`, and ALL insert/bus FX & velocity heads
     (`0.0` IEEE-754 drift on `e_fx_insert_16`, `e_fx_bus_16`, `RT60`, `DriveGuard`, `onset/frame/offset`).
   - Trains ONLY `note_core_proj` + `timbre_net` (`HEAD 1: e_timbre_dry_64`), with explicit absolute-pitch
     `p_pos` input columns `790:794` hard-zeroed after every step (`[M-S5-N5]`) + GRL pitch-register erasure
     adversary so same-stem low-vs-high octave windows remain tightly invariant!
3. **Three Disjoint Training Pillars (Cached Locally for Fast Reproducibility):**
   - Pillar A: All `32` Kontakt `Electri6ity` states (`8` guitars x `{DI SO, Amped SO, DI SMO Sustain, DI SMO Palm Mute}`)
     rendered over `4` musical phrases (`low funk`, `mid palm-mute chuck`, `neo-soul chords`, `high arp`) in OS-isolated
     `<= 2`-load Kontakt 8 subprocesses + `2` deterministic commercial studio-FX views per phrase (`384` clips).
   - Pillar B: `42` clean `corpus_manifest.json` `split == "train"` songs (`36` inner-train / `6` inner-dev),
     up to `6` pitch-stratified active `5.0 s` windows per `qa_supervised=True` `bass`, `guitar`, `piano`, `other` stem
     + studio-FX positive twins for inner-train stems.
   - Pillar C: All `897` cached dry `3.80 s` catalog probes across all `7` engines (`0` Omnisphere) from
     `data/step3_probe_audio_cache/` for `v1.0` relational geometry preservation, anti-hubness uniformity, and
     real-to-catalog family alignment (`guitar<->kontakt`, `piano<->keyscape`, `bass<->trilian`).
4. **Versioned Non-Overwriting Output:**
   - Writes ONLY to `agent-sound-search/models/h1_v8_step3_6b_best.pt` and
     `agent-sound-search/models/h1_v8_step3_6b_manifest.json`.
   - NEVER modifies any frozen `R71-Branch-G` file or checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
R71_STUDIES_DIR = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
CORPUS_MANIFEST_PATH = (
    DOT_ROOT / "soul-midi-pipeline" / "models" / "general_separator_bank" / "genre_corpus" / "corpus_manifest.json"
)
STEP3_V10_CKPT_PATH = R71_STUDIES_DIR / "G07_H1_v8_step3_heads" / "h1_v8_step3_full_best.pt"
STEP3_V10_CKPT_SHA_PREFIX = "8e5db1fbb7eed4d0"
STEP3_V1_INDEX_META = ASS_ROOT / "data" / "step3_timbre_index_v1_meta.json"
PROBE_AUDIO_CACHE_DIR = ASS_ROOT / "data" / "step3_probe_audio_cache"
ELECTRI6ITY_PHRASE_CACHE_DIR = ASS_ROOT / "data" / "step3_6b_electri6ity_phrases"
STAGED_CLIPS_DIR = ASS_ROOT / "data" / "step3_6b_train_clips"
STAGED_MANIFEST_PATH = STAGED_CLIPS_DIR / "staged_manifest.json"
FEATURE_CACHE_PATH = ASS_ROOT / "data" / "step3_6b_train_cache.pt"
OUT_CKPT_PATH = ASS_ROOT / "models" / "h1_v8_step3_6b_best.pt"
OUT_MANIFEST_PATH = ASS_ROOT / "models" / "h1_v8_step3_6b_manifest.json"

RATE = 44100
HOP_S = 0.01

LOCKED_VAL_SLUGS: Tuple[str, ...] = (
    "d_angelo_lady",
    "imogen_heap_hide_seek",
    "kendrick_lamar_count_me_out",
    "mutt_leon_thomas",
    "the_internet_girl_feat_kaytranada",
    "toro_y_moi_still_sound",
)
BENCHMARK_PROTECTED_SLUGS: Tuple[str, ...] = (
    "not_fair_real",
    "ordinary_toro",
    "toro_y_moi_ordinary_pleasure",
    "the_internet_girl",
    "rose_quartz",
    "ordinary_pleasure",
)
FORBIDDEN_AUDIT_TOKENS: Tuple[str, ...] = (
    *LOCKED_VAL_SLUGS,
    *BENCHMARK_PROTECTED_SLUGS,
    "_quarantined",
    "custodian_private",
    "ab-lab",
    "immutable_export",
    "blind_eval_g0",
    "g07_blind",
    "tier_a_blind",
    "tier_b_blind",
    "benchmarks/g0",
    "auditions_",
    "songs/recipes",
    "omnisphere",
)

_GUARD_INSTALLED = False


def install_stage6b_zero_leakage_guard() -> None:
    """Install OS-level `sys.addaudithook` preventing ANY read/write of locked val/benchmark/private paths."""
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return
    toks = tuple(t.lower().replace("\\", "/") for t in FORBIDDEN_AUDIT_TOKENS)
    watched_events = frozenset({
        "open",
        "os.listdir",
        "os.scandir",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.replace",
    })

    def _hook(event: str, args: Tuple[Any, ...]) -> None:
        if event not in watched_events or not args:
            return
        for a in args[:2]:
            if not isinstance(a, (str, bytes, os.PathLike)):
                continue
            try:
                raw = os.fsdecode(a)
            except Exception:
                continue
            if not raw:
                continue
            norm = raw.lower().replace("\\", "/")
            try:
                real_norm = os.path.realpath(raw).lower().replace("\\", "/")
            except Exception:
                real_norm = norm
            joined = norm + "|" + real_norm
            for tok in toks:
                if tok in joined:
                    raise PermissionError(
                        f"[Stage6B-ZeroLeakGuard] BLOCKED {event} on forbidden token {tok!r}: {raw}"
                    )

    sys.addaudithook(_hook)
    _GUARD_INSTALLED = True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 1. KONTAKT ELECTRI6ITY 4-PHRASE MUSICAL PROBE RENDERER (OS-ISOLATED <= 2/PROC)
# =============================================================================
ELECTRI6ITY_PHRASES: List[Tuple[str, float, List[Dict[str, Any]]]] = [
    (
        "p0_low_funk",
        4.0,
        [
            {"pitch": 40, "start": 0.10, "end": 0.42},
            {"pitch": 43, "start": 0.52, "end": 0.72},
            {"pitch": 45, "start": 0.82, "end": 1.24},
            {"pitch": 45, "start": 1.40, "end": 1.62},
            {"pitch": 47, "start": 1.72, "end": 2.08},
            {"pitch": 50, "start": 2.20, "end": 2.55},
            {"pitch": 48, "start": 2.68, "end": 3.12},
            {"pitch": 45, "start": 3.25, "end": 3.68},
        ],
    ),
    (
        "p1_mid_chuck",
        4.0,
        [
            {"pitch": 48, "start": 0.08, "end": 0.24},
            {"pitch": 55, "start": 0.34, "end": 0.50},
            {"pitch": 57, "start": 0.60, "end": 0.78},
            {"pitch": 60, "start": 0.60, "end": 0.78},
            {"pitch": 55, "start": 0.92, "end": 1.08},
            {"pitch": 52, "start": 1.22, "end": 1.44},
            {"pitch": 57, "start": 1.56, "end": 1.74},
            {"pitch": 62, "start": 1.56, "end": 1.74},
            {"pitch": 60, "start": 1.88, "end": 2.04},
            {"pitch": 57, "start": 2.18, "end": 2.38},
            {"pitch": 64, "start": 2.52, "end": 2.70},
            {"pitch": 60, "start": 2.86, "end": 3.04},
            {"pitch": 57, "start": 3.18, "end": 3.40},
            {"pitch": 55, "start": 3.50, "end": 3.70},
        ],
    ),
    (
        "p2_soul_chords",
        4.0,
        [
            {"pitch": 52, "start": 0.10, "end": 0.78},
            {"pitch": 59, "start": 0.10, "end": 0.78},
            {"pitch": 62, "start": 0.11, "end": 0.78},
            {"pitch": 66, "start": 0.12, "end": 0.78},
            {"pitch": 57, "start": 1.02, "end": 1.70},
            {"pitch": 60, "start": 1.02, "end": 1.70},
            {"pitch": 64, "start": 1.03, "end": 1.70},
            {"pitch": 71, "start": 1.04, "end": 1.70},
            {"pitch": 50, "start": 1.94, "end": 2.62},
            {"pitch": 57, "start": 1.94, "end": 2.62},
            {"pitch": 60, "start": 1.95, "end": 2.62},
            {"pitch": 64, "start": 1.96, "end": 2.62},
            {"pitch": 55, "start": 2.86, "end": 3.58},
            {"pitch": 59, "start": 2.86, "end": 3.58},
            {"pitch": 64, "start": 2.87, "end": 3.58},
            {"pitch": 69, "start": 2.88, "end": 3.58},
        ],
    ),
    (
        "p3_high_arp",
        4.0,
        [
            {"pitch": 64, "start": 0.10, "end": 0.48},
            {"pitch": 69, "start": 0.52, "end": 0.88},
            {"pitch": 72, "start": 0.94, "end": 1.32},
            {"pitch": 76, "start": 1.38, "end": 1.76},
            {"pitch": 79, "start": 1.82, "end": 2.22},
            {"pitch": 81, "start": 2.28, "end": 2.68},
            {"pitch": 76, "start": 2.74, "end": 3.16},
            {"pitch": 72, "start": 3.22, "end": 3.68},
        ],
    ),
]


def _phrase_cache_path(cache_dir: Path, patch_key: str, phrase_name: str) -> Path:
    h14 = hashlib.sha256(f"{patch_key}::{phrase_name}".encode("utf-8")).hexdigest()[:14]
    return cache_dir / f"k8_{h14}_{phrase_name}.flac"


def ensure_electri6ity_phrase_cache(
    kontakt_entries: Sequence[Dict[str, Any]],
    cache_dir: Path = ELECTRI6ITY_PHRASE_CACHE_DIR,
    batch_size: int = 2,
) -> Dict[Tuple[str, str], Path]:
    """Render all `32 x 4 = 128` dry Electri6ity musical phrases in OS-isolated `<= 2`-load Kontakt 8 subprocesses."""
    import numpy as np
    import soundfile as sf

    cache_dir.mkdir(parents=True, exist_ok=True)
    venv_py = ASS_ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        raise FileNotFoundError(f"Missing Kontakt Pedalboard venv: {venv_py}")

    out_map: Dict[Tuple[str, str], Path] = {}
    missing_by_entry: List[Tuple[Dict[str, Any], List[Tuple[str, float, List[Dict[str, Any]], Path]]]] = []

    for ent in kontakt_entries:
        p_key = str(ent["patch"])
        lyr = ent.get("layer") or {}
        st_rel = str(lyr.get("state") or p_key.split("#", 1)[0])
        st_p = Path(st_rel)
        if not st_p.is_absolute():
            st_p = ASS_ROOT / st_rel
        if not st_p.is_file():
            continue
        vr = lyr.get("vel_range")
        pv = lyr.get("probe_vel")
        if pv is not None:
            use_vel = max(1, min(127, int(pv)))
        elif isinstance(vr, (list, tuple)) and len(vr) == 2:
            use_vel = int(round(0.5 * (int(vr[0]) + int(vr[1]))))
        else:
            use_vel = 94

        miss_ph = []
        for ph_name, dur_s, raw_notes in ELECTRI6ITY_PHRASES:
            cp = _phrase_cache_path(cache_dir, p_key, ph_name)
            if cp.is_file() and cp.stat().st_size > 4096:
                out_map[(p_key, ph_name)] = cp
            else:
                notes_v = [{**n, "vel": use_vel} for n in raw_notes]
                miss_ph.append((ph_name, dur_s, notes_v, cp))
        if miss_ph:
            missing_by_entry.append((ent, miss_ph))

    if not missing_by_entry:
        print(f"[6B-Train] Electri6ity phrase cache COMPLETE: {len(out_map)} FLACs in {cache_dir}", flush=True)
        return out_map

    bsz = max(1, min(2, int(batch_size)))
    print(
        f"[6B-Train] Rendering missing Electri6ity musical phrases for {len(missing_by_entry)} states (batch={bsz})...",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="s6b_k8ph_") as td:
        td_p = Path(td)
        for b0 in range(0, len(missing_by_entry), bsz):
            batch = missing_by_entry[b0 : b0 + bsz]
            jobs = []
            for ent, miss_ph in batch:
                p_key = str(ent["patch"])
                lyr = ent.get("layer") or {}
                st_rel = str(lyr.get("state") or p_key.split("#", 1)[0])
                st_p = Path(st_rel) if Path(st_rel).is_absolute() else (ASS_ROOT / st_rel)
                ph_jobs = []
                for ph_name, dur_s, notes_v, cp in miss_ph:
                    ph_jobs.append({
                        "phrase_name": ph_name,
                        "dur_s": float(dur_s),
                        "notes": notes_v,
                        "out_flac": str(cp),
                    })
                jobs.append({
                    "patch_key": p_key,
                    "name": str(ent.get("name", p_key)),
                    "state": str(st_p.resolve()),
                    "phrases": ph_jobs,
                })
            spec_p = td_p / f"k8_spec_{b0:02d}.json"
            spec_p.write_text(json.dumps(jobs), encoding="utf-8")
            worker_code = (
                "import json, pathlib, sys\n"
                "import numpy as np\n"
                "import soundfile as sf\n"
                f"sys.path.insert(0, {str(ASS_ROOT)!r})\n"
                "import vst_host as vh\n"
                "from pedalboard import load_plugin\n"
                "jobs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "plg = load_plugin(str(vh.find_vst3('Kontakt 8.vst3')))\n"
                "for j in jobs:\n"
                "    plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
                "    vh._pump_host_events(2.0)\n"
                "    _ = plg([], duration=0.1, sample_rate=44100, reset=False, buffer_size=512)\n"
                "    vh._pump_host_events(1.5)\n"
                "    for ph in j['phrases']:\n"
                "        evs = []\n"
                "        for nt in ph['notes']:\n"
                "            p = max(0, min(127, int(nt['pitch']))); v = max(1, min(127, int(nt['vel'])))\n"
                "            evs.append((bytes((0x90, p, v)), float(nt['start'])))\n"
                "            evs.append((bytes((0x80, p, 0)), float(nt['end'])))\n"
                "        y = plg(evs, duration=float(ph['dur_s']), sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        if float(np.max(np.abs(y))) < 1e-3:\n"
                "            vh._pump_host_events(3.0)\n"
                "            y = plg(evs, duration=float(ph['dur_s']), sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        sf.write(ph['out_flac'], y, 44100, format='FLAC', subtype='PCM_24')\n"
            )
            print(
                f"  [6B-Train] Kontakt phrase batch {b0 // bsz + 1}/{(len(missing_by_entry) + bsz - 1) // bsz}: "
                f"{[j['name'] for j in jobs]}",
                flush=True,
            )
            subprocess.run(
                [str(venv_py), "-u", "-B", "-c", worker_code, str(spec_p)],
                check=True,
                timeout=300,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for j in jobs:
                for ph in j["phrases"]:
                    cp = Path(ph["out_flac"])
                    if cp.is_file():
                        arr_chk, _ = sf.read(str(cp), dtype="float32", always_2d=True)
                        # Non-silence existence check strictly on rendered phrase FLAC (full stereo preserved on disk)
                        if float(np.max(np.abs(arr_chk))) > 1e-4:
                            out_map[(j["patch_key"], ph["phrase_name"])] = cp
    print(f"[6B-Train] Electri6ity phrase cache ready: {len(out_map)} FLACs.", flush=True)
    return out_map


# =============================================================================
# 2. DETERMINISTIC STUDIO-FX AUGMENTATION (PURE NUMPY/SCIPY, STEREO 44.1 KHZ)
# =============================================================================
def apply_studio_fx_aug(
    wav_st: Any,
    *,
    mode: str,
    seed: int,
    sr: int = RATE,
) -> Any:
    """Apply realistic commercial mix/amp/room FX coloration preserving stereo channels & note timing cleanly."""
    import numpy as np
    from scipy.signal import butter, fftconvolve, sosfilt

    rng = np.random.default_rng(int(seed))
    x = np.asarray(wav_st, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2].copy()
    # REDUCTION_OK: axis=clip_rms_for_nonlinear_fx_headroom | risk=loses_local_gain | preserved=original_dry_view_kept_in_parallel_and_rms_restored
    rms_in = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms_in < 1e-6:
        return x

    y = x * (0.125 / rms_in)

    if mode == "fx_warm_amp":
        hp_hz = float(rng.uniform(75.0, 110.0))
        lp_hz = float(rng.uniform(4200.0, 6800.0))
        y = sosfilt(butter(2, hp_hz / (0.5 * sr), btype="highpass", output="sos"), y, axis=0)
        y = sosfilt(butter(3, lp_hz / (0.5 * sr), btype="lowpass", output="sos"), y, axis=0)
        drv = float(rng.uniform(1.6, 3.2))
        y = np.tanh(drv * y) / math.tanh(drv)
        bp = sosfilt(butter(2, [160.0 / (0.5 * sr), 420.0 / (0.5 * sr)], btype="bandpass", output="sos"), y, axis=0)
        y = y + float(rng.uniform(0.15, 0.40)) * bp
        rt60 = float(rng.uniform(0.35, 0.65))
        n_ir = int(min(sr * 1.0, max(int(0.25 * sr), int(rt60 * sr * 1.2))))
        t_ir = np.arange(n_ir, dtype=np.float32) / float(sr)
        env = np.exp(-6.9078 * t_ir / max(rt60, 0.08))
        ir_l = rng.standard_normal(n_ir).astype(np.float32) * env
        ir_r = rng.standard_normal(n_ir).astype(np.float32) * env
        ir_l = sosfilt(butter(2, 5500.0 / (0.5 * sr), btype="lowpass", output="sos"), ir_l)
        ir_r = sosfilt(butter(2, 5500.0 / (0.5 * sr), btype="lowpass", output="sos"), ir_r)
        ir_l /= float(np.sqrt(np.sum(ir_l ** 2) + 1e-12))
        ir_r /= float(np.sqrt(np.sum(ir_r ** 2) + 1e-12))
        wet_l = fftconvolve(y[:, 0], ir_l, mode="full")[: len(y)]
        wet_r = fftconvolve(y[:, 1], ir_r, mode="full")[: len(y)]
        wet_m = float(rng.uniform(0.12, 0.25))
        y = (1.0 - wet_m) * y + wet_m * np.column_stack([wet_l, wet_r])
    elif mode == "fx_clean_studio":
        lp_hz = float(rng.uniform(6200.0, 11500.0))
        y = sosfilt(butter(2, lp_hz / (0.5 * sr), btype="lowpass", output="sos"), y, axis=0)
        pres = sosfilt(butter(2, [1800.0 / (0.5 * sr), 4200.0 / (0.5 * sr)], btype="bandpass", output="sos"), y, axis=0)
        y = y + float(rng.uniform(-0.20, 0.35)) * pres
        abs_y = np.abs(y)
        thr = float(rng.uniform(0.12, 0.24))
        ratio = float(rng.uniform(2.0, 4.0))
        gain = np.where(abs_y > thr, (thr + (abs_y - thr) / ratio) / np.maximum(abs_y, 1e-8), 1.0)
        y = y * gain
        rt60 = float(rng.uniform(0.45, 1.05))
        n_ir = int(min(sr * 1.2, max(int(0.30 * sr), int(rt60 * sr))))
        t_ir = np.arange(n_ir, dtype=np.float32) / float(sr)
        env = np.exp(-6.9078 * t_ir / max(rt60, 0.1))
        ir_l = rng.standard_normal(n_ir).astype(np.float32) * env
        ir_r = rng.standard_normal(n_ir).astype(np.float32) * env
        ir_l /= float(np.sqrt(np.sum(ir_l ** 2) + 1e-12))
        ir_r /= float(np.sqrt(np.sum(ir_r ** 2) + 1e-12))
        wet_l = fftconvolve(y[:, 0], ir_l, mode="full")[: len(y)]
        wet_r = fftconvolve(y[:, 1], ir_r, mode="full")[: len(y)]
        wet_m = float(rng.uniform(0.10, 0.22))
        y = (1.0 - wet_m) * y + wet_m * np.column_stack([wet_l, wet_r])
    else:
        lp_hz = float(rng.uniform(4800.0, 13000.0))
        y = sosfilt(butter(2, lp_hz / (0.5 * sr), btype="lowpass", output="sos"), y, axis=0)
        if rng.random() < 0.55:
            drv = float(rng.uniform(1.15, 2.1))
            y = np.tanh(drv * y) / math.tanh(drv)
        if rng.random() < 0.65:
            rt60 = float(rng.uniform(0.30, 0.85))
            n_ir = int(min(sr * 0.9, int(rt60 * sr)))
            t_ir = np.arange(n_ir, dtype=np.float32) / float(sr)
            env = np.exp(-6.9078 * t_ir / max(rt60, 0.1))
            ir_l = rng.standard_normal(n_ir).astype(np.float32) * env
            ir_r = rng.standard_normal(n_ir).astype(np.float32) * env
            ir_l /= float(np.sqrt(np.sum(ir_l ** 2) + 1e-12))
            ir_r /= float(np.sqrt(np.sum(ir_r ** 2) + 1e-12))
            wet_l = fftconvolve(y[:, 0], ir_l, mode="full")[: len(y)]
            wet_r = fftconvolve(y[:, 1], ir_r, mode="full")[: len(y)]
            wet_m = float(rng.uniform(0.08, 0.18))
            y = (1.0 - wet_m) * y + wet_m * np.column_stack([wet_l, wet_r])
        m = 0.5 * (y[:, 0] + y[:, 1])
        s = 0.5 * (y[:, 0] - y[:, 1]) * float(rng.uniform(0.65, 1.35))
        y = np.column_stack([m + s, m - s])

    # REDUCTION_OK: axis=clip_rms_for_level_match | risk=loses_local_gain | preserved=original_dry_view_kept_in_parallel_and_c0_invariant_frontend
    rms_out = float(np.sqrt(np.mean(y * y) + 1e-12))
    if rms_out > 1e-7:
        y = y * (rms_in / rms_out)
    return np.ascontiguousarray(np.clip(y, -0.99, 0.99), dtype=np.float32)


# =============================================================================
# 3. PURE-CORE NOTE DECODER & EXACT FEATURE EXTRACTOR (1:1 PARITY WITH V1.0)
# =============================================================================
def decode_notes_from_core_bundle(bundle: Dict[str, Any], min_dur_frames: int = 4) -> List[Dict[str, Any]]:
    """Decode active notes directly from frozen `self.core` `onset_logit` & `frame_logit` (zero external models!)."""
    import torch

    p_on = torch.sigmoid(bundle["onset_logit"]).detach().cpu().numpy()   # (T, 92)
    p_fr = torch.sigmoid(bundle["frame_logit"]).detach().cpu().numpy()   # (T, 92)
    T, K = p_fr.shape
    notes: List[Dict[str, Any]] = []
    for ki in range(K):
        fr_k = p_fr[:, ki]
        on_k = p_on[:, ki]
        if float(fr_k.max()) < 0.34:
            continue
        t = 0
        while t < T:
            if fr_k[t] >= 0.36 or (on_k[t] >= 0.30 and fr_k[t] >= 0.25):
                t0 = t
                t += 1
                while t < T and fr_k[t] >= 0.22:
                    if t > t0 + 4 and on_k[t] >= 0.48 and on_k[t] >= on_k[t - 1] and (t + 1 >= T or on_k[t] >= on_k[t + 1]):
                        break
                    t += 1
                if (t - t0) >= min_dur_frames:
                    notes.append({
                        "pitch_midi": int(17 + ki),
                        "onset_s": round(float(t0 * HOP_S), 4),
                        "offset_s": round(float(t * HOP_S), 4),
                    })
            else:
                t += 1
    if not notes:
        # Fallback to top peak-active pitch spans when thresholded decoder yields 0 notes on very faint stems
        k_peak = p_fr.max(axis=0)
        top_ks = list(k_peak.argsort()[-4:][::-1])
        for ki in top_ks:
            if float(k_peak[ki]) < 0.12:
                continue
            act = (p_fr[:, ki] >= max(0.10, float(k_peak[ki]) * 0.45)).nonzero()[0]
            if len(act) >= 4:
                notes.append({
                    "pitch_midi": int(17 + ki),
                    "onset_s": round(float(int(act[0]) * HOP_S), 4),
                    "offset_s": round(float(int(act[-1] + 1) * HOP_S), 4),
                })
    return notes


def extract_exact_timbre_inputs(
    model: Any,
    wav_st: Any,
    device: Any,
    notes: Optional[List[Dict[str, Any]]] = None,
    verify_parity: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run frozen `core` + `hf_enc` via hooks on `model.forward_step3_on_tracks` for exact IEEE-754 `0.0` parity."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    x = np.asarray(wav_st, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = np.ascontiguousarray(x[:, :2], dtype=np.float32)
    if len(x) < int(0.6 * RATE):
        return None
    if float(np.max(np.abs(x))) < 1e-4:
        return None

    wt = torch.from_numpy(x).to(device)
    with torch.no_grad():
        bundle = model.extract_frozen_core_frame_bundle(wt)
        if notes is None:
            use_notes = decode_notes_from_core_bundle(bundle)
        else:
            use_notes = [
                {
                    "pitch_midi": int(round(float(n.get("pitch_midi", n.get("pitch", 60))))),
                    "onset_s": float(n.get("onset_s", n.get("start", 0.0))),
                    "offset_s": float(n.get("offset_s", n.get("end", 0.5))),
                }
                for n in notes
            ]
        valid_notes = [n for n in use_notes if 17 <= int(n["pitch_midi"]) <= 108 and n["offset_s"] > n["onset_s"] + 0.02]
        if not valid_notes:
            return None

        cap: Dict[str, torch.Tensor] = {}

        def _pre_ncp(_m: Any, inp: Tuple[torch.Tensor, ...]) -> None:
            cap["core_in"] = inp[0].detach().cpu().to(torch.float32)

        def _pre_tnet(_m: Any, inp: Tuple[torch.Tensor, ...]) -> None:
            cap["timbre_in"] = inp[0].detach().cpu().to(torch.float32)

        h1 = model.note_core_proj.register_forward_pre_hook(_pre_ncp)
        h2 = model.timbre_net.register_forward_pre_hook(_pre_tnet)
        try:
            s3_out = model.forward_step3_on_tracks(bundle, [valid_notes], grl_lambda=0.0)
        finally:
            h1.remove()
            h2.remove()

        if "core_in" not in cap or "timbre_in" not in cap or not s3_out.get("e_timbre_dry"):
            return None

        core_in = cap["core_in"]  # (N_n, 796)
        hf_trk = cap["timbre_in"][256:].clone()  # (128,)
        e_v10 = s3_out["e_timbre_dry"][0].detach().cpu().to(torch.float32)  # (64,)

        # Exact `w_trk` matching frozen `h1_v8_step3_heads.py:L886,1040-1041`
        p_fr = torch.sigmoid(bundle["frame_logit"])
        T = int(p_fr.shape[0])
        ws = []
        pitches = []
        durs = []
        for ev in valid_notes:
            pm = int(ev["pitch_midi"])
            ki = pm - 17
            t0 = max(0, min(T - 1, int(round(float(ev["onset_s"]) / HOP_S))))
            t1 = max(t0 + 1, min(T, int(round(float(ev["offset_s"]) / HOP_S))))
            t_atk_end = min(T, max(t0 + 2, min(t1, t0 + 8)))
            # REDUCTION_OK: axis=note_attack_pfr_weight | risk=collapses_attack_frames | preserved=exact_mirror_of_frozen_h1_v8_step3_heads_L886
            ws.append(torch.clamp(torch.mean(p_fr[t0:t_atk_end, ki]) + 0.15, 0.15, 1.15))
            pitches.append(float(pm))
            durs.append(max(0.03, float(ev["offset_s"]) - float(ev["onset_s"])))
        w_trk = torch.stack(ws, dim=0)
        w_trk = (w_trk / (torch.sum(w_trk) + 1e-6)).detach().cpu().to(torch.float32)

        if verify_parity:
            c_m = model.note_core_proj(core_in.to(device))
            c_t = torch.sum(w_trk.to(device).unsqueeze(-1) * c_m, dim=0)
            e_chk = F.normalize(model.timbre_net(torch.cat([c_t, hf_trk.to(device)], dim=0)), p=2.0, dim=-1, eps=1e-6)
            diff = float(torch.max(torch.abs(e_chk.cpu() - e_v10)).item())
            assert diff < 1e-5, f"Feature extraction parity FAILED: max_abs_diff={diff}"

        atk_drop = float(torch.sum(w_trk * core_in[:, 795]).item()) * 20.0
        # REDUCTION_OK: axis=window_note_duration_median | risk=hides_bimodal_durations | preserved=all_per_note_core_in_preserved_unaveraged
        med_dur = float(np.median(durs))
        # REDUCTION_OK: axis=window_pitch_register_median | risk=hides_wide_chord_span | preserved=per_note_pitches_preserved_and_low_high_windows_stratified
        med_pitch = float(np.median(pitches))

        return {
            "core_in": core_in.to(torch.float16),
            "w_trk": w_trk,
            "hf_trk": hf_trk,
            "e_v10": e_v10,
            "med_pitch": round(med_pitch, 2),
            "med_dur_s": round(med_dur, 4),
            "atk_drop_db": round(atk_drop, 2),
            "n_notes": int(len(valid_notes)),
        }


# =============================================================================
# 4. PITCH-STRATIFIED WINDOW SELECTION FOR THE 42 CLEAN TRAIN SONGS
# =============================================================================
def select_pitch_stratified_stem_windows(
    audio_path: Path,
    *,
    win_s: float = 5.0,
    max_windows: int = 6,
) -> List[Tuple[float, Any]]:
    """Select up to `max_windows` active `5.0 s` stereo windows spanning lowest-, mid-, and highest-pitch registers."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(audio_path))
    sr = int(info.samplerate)
    dur_tot = float(info.duration)
    if sr != RATE or dur_tot < win_s + 0.5:
        return []

    n_win = int(round(win_s * sr))
    max_cands = 48
    step_s = max(win_s, (dur_tot - win_s) / float(max_cands))
    starts = [round(i * step_s, 3) for i in range(max_cands) if (i * step_s + win_s) <= dur_tot]
    cands: List[Tuple[float, float, float, Any]] = []

    with sf.SoundFile(str(audio_path), mode="r") as fh:
        for st_s in starts:
            fh.seek(int(round(st_s * sr)))
            arr = fh.read(n_win, dtype="float32", always_2d=True)
            if len(arr) < n_win:
                continue
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 2, axis=1)
            arr = arr[:, :2]
            # REDUCTION_OK: axis=window_activity_rms | risk=loses_local_bursts | preserved=full_5s_stereo_waveform_kept_intact_for_model
            rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
            rms_db = 20.0 * math.log10(rms + 1e-12)
            if rms_db < -42.0:
                continue
            # Stereo-power spectral centroid proxy for pitch-register stratification (exact L<->R symmetric!)
            win_hann = np.hanning(len(arr[::4]))
            spec = 0.5 * (
                np.abs(np.fft.rfft(arr[::4, 0] * win_hann)) ** 2
                + np.abs(np.fft.rfft(arr[::4, 1] * win_hann)) ** 2
            )
            freqs = np.fft.rfftfreq(len(win_hann), d=4.0 / float(sr))
            m = (freqs >= 35.0) & (freqs <= 2800.0)
            p_m = spec[m]
            cent = float(np.sum(freqs[m] * p_m) / max(float(np.sum(p_m)), 1e-12))
            cands.append((cent, rms_db, st_s, np.ascontiguousarray(arr, dtype=np.float32)))

    if not cands:
        return []
    if len(cands) <= max_windows:
        return [(c[2], c[3]) for c in cands]

    cands.sort(key=lambda z: z[0])
    idxs = sorted({int(round(i * (len(cands) - 1) / float(max_windows - 1))) for i in range(max_windows)})
    return [(cands[i][2], cands[i][3]) for i in idxs]


def stage_zero_leakage_training_clips(*, rebuild_stage: bool = False) -> Dict[str, Any]:
    """Process A (`--phase stage`): strictly under `install_stage6b_zero_leakage_guard()` (NO neural import),
    render the `32 x 4 = 128` Electri6ity musical phrases in OS-isolated `<= 2`-load Kontakt 8 subprocesses AND
    slice up to `6` pitch-stratified `5.0 s` stereo windows per `qa_supervised=True` stem from the `42` clean
    train songs ONLY into `data/step3_6b_train_clips/` so Process B (`--phase train`) executes strictly under
    100% unmodified `offline_guard_v126(allow_subprocess=False)` with ZERO forbidden paths or subprocesses!
    """
    install_stage6b_zero_leakage_guard()
    import soundfile as sf

    t0 = time.perf_counter()
    if (not rebuild_stage) and STAGED_MANIFEST_PATH.is_file():
        sm = json.loads(STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
        _fb_toks = tuple(t.lower() for t in (*LOCKED_VAL_SLUGS, *BENCHMARK_PROTECTED_SLUGS))
        ov = sorted(
            s for s in (sm.get("train_slugs") or [])
            if any(tok in str(s).lower() for tok in _fb_toks)
        )
        assert not ov and len(sm.get("train_slugs") or []) >= 40, f"Invalid staged manifest: overlap={ov}"
        print(
            f"[6B-Stage] Reusing existing staged clips: {len(sm.get('real_clips') or [])} real windows + "
            f"{len(sm.get('electri6ity_phrases') or [])} Electri6ity phrases (overlap=0).",
            flush=True,
        )
        return sm

    cm = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    all_songs = cm.get("songs") or []
    manifest_val_slugs = sorted(str(s.get("slug", "")) for s in all_songs if str(s.get("split", "")).lower() != "train")
    _fb_toks = tuple(t.lower() for t in (*LOCKED_VAL_SLUGS, *BENCHMARK_PROTECTED_SLUGS, *manifest_val_slugs))
    train_songs = [
        s for s in all_songs
        if str(s.get("split", "")).lower() == "train"
        and not any(tok in str(s.get("slug", "")).lower() for tok in _fb_toks)
    ]
    train_slugs = sorted(str(s.get("slug", "")) for s in train_songs)

    forbidden_set = set(LOCKED_VAL_SLUGS) | set(BENCHMARK_PROTECTED_SLUGS) | set(manifest_val_slugs)
    overlap = sorted(
        s for s in train_slugs
        if (s in forbidden_set) or any(tok in s.lower() for tok in _fb_toks)
    )
    assert not overlap, f"FATAL TRAIN/VAL/BENCHMARK OVERLAP: {overlap}"
    assert len(train_slugs) == 41, f"Expected 41 clean non-benchmark train songs (42 train minus ordinary_pleasure), got {len(train_slugs)}"

    guitar_ok_slugs = sorted(
        s["slug"]
        for s in train_songs
        if (s.get("stems") or {}).get("guitar", {}).get("qa_supervised", False)
        and float((s.get("stems") or {}).get("guitar", {}).get("active_s", 0.0)) >= 15.0
    )
    piano_only_slugs = sorted(
        s["slug"]
        for s in train_songs
        if s["slug"] not in set(guitar_ok_slugs)
        and (s.get("stems") or {}).get("piano", {}).get("qa_supervised", False)
        and float((s.get("stems") or {}).get("piano", {}).get("active_s", 0.0)) >= 15.0
    )
    dev_g = [guitar_ok_slugs[i] for i in (2, 7, 11, 15) if i < len(guitar_ok_slugs)]
    dev_p = [piano_only_slugs[i] for i in (1, 5) if i < len(piano_only_slugs)]
    inner_dev_set = set((dev_g + dev_p)[:6])
    inner_train_slugs = sorted(s for s in train_slugs if s not in inner_dev_set)
    inner_dev_slugs = sorted(inner_dev_set)
    print(
        f"[6B-Stage] Zero-leakage split verified: 42 train -> {len(inner_train_slugs)} inner-train / "
        f"{len(inner_dev_slugs)} inner-dev ({inner_dev_slugs}) | overlap=0",
        flush=True,
    )

    v1_meta = json.loads(STEP3_V1_INDEX_META.read_text(encoding="utf-8"))
    v1_entries = list(v1_meta.get("entries") or [])
    kontakt_entries = [e for e in v1_entries if str(e.get("engine", "")).lower() == "kontakt"]
    assert len(kontakt_entries) == 32, f"Expected 32 Kontakt entries in v1 meta, got {len(kontakt_entries)}"
    assert all(str(e.get("engine", "")).lower() != "omnisphere" for e in v1_entries), "Omnisphere forbidden!"

    k8_phrase_map = ensure_electri6ity_phrase_cache(kontakt_entries)
    k8_records = [
        {"patch": pk, "phrase": ph, "flac": str(cp.resolve())}
        for (pk, ph), cp in sorted(k8_phrase_map.items())
    ]

    STAGED_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    real_clips: List[Dict[str, Any]] = []
    clip_id = 0
    for s_i, song in enumerate(train_songs):
        slug = str(song["slug"])
        assert slug not in forbidden_set, f"Forbidden slug reached staging: {slug}"
        sp = "inner_dev" if slug in inner_dev_set else "train"
        stems = song.get("stems") or {}
        for st_name in ("bass", "guitar", "piano", "other"):
            st_info = stems.get(st_name)
            if not st_info:
                continue
            if float(st_info.get("active_s", 0.0)) < 15.0:
                continue
            if not bool(st_info.get("qa_supervised", True)):
                continue
            st_p = Path(str(st_info.get("path", "")))
            if not st_p.is_file():
                continue
            wins = select_pitch_stratified_stem_windows(st_p, win_s=5.0, max_windows=6)
            for w_i, (st_s, arr_w) in enumerate(wins):
                out_f = STAGED_CLIPS_DIR / f"tr_{clip_id:04d}_{st_name}_w{w_i}.flac"
                sf.write(str(out_f), arr_w, RATE, format="FLAC", subtype="PCM_24")
                real_clips.append({
                    "clip_id": clip_id,
                    "flac": str(out_f.resolve()),
                    "split": sp,
                    "song_slug": slug,
                    "stem_name": st_name,
                    "start_s": float(st_s),
                    "win_idx": int(w_i),
                    "song_idx": int(s_i),
                })
                clip_id += 1
        if (s_i + 1) % 10 == 0 or (s_i + 1) == len(train_songs):
            print(f"  [6B-Stage] Sliced {s_i + 1}/{len(train_songs)} train songs -> {len(real_clips)} 5.0s stereo FLAC clips...", flush=True)

    staged_doc = {
        "train_slugs": train_slugs,
        "inner_train_slugs": inner_train_slugs,
        "inner_dev_slugs": inner_dev_slugs,
        "manifest_val_slugs": manifest_val_slugs,
        "val_train_overlap": overlap,
        "electri6ity_phrases": k8_records,
        "real_clips": real_clips,
        "stage_wall_s": round(time.perf_counter() - t0, 2),
    }
    STAGED_MANIFEST_PATH.write_text(json.dumps(staged_doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"[6B-Stage] DONE: {len(real_clips)} real 5s windows + {len(k8_records)} Electri6ity phrases staged in "
        f"{staged_doc['stage_wall_s']}s -> {STAGED_MANIFEST_PATH}",
        flush=True,
    )
    return staged_doc


def build_or_load_feature_cache(
    model: Any,
    device: Any,
    *,
    rebuild_cache: bool = False,
) -> Dict[str, Any]:
    """Process B feature extraction strictly inside unmodified `offline_guard_v126(allow_subprocess=False)`."""
    import soundfile as sf
    import torch
    import step3_timbre_index as s3i

    if (not rebuild_cache) and FEATURE_CACHE_PATH.is_file():
        print(f"[6B-Train] Loading cached feature dataset from {FEATURE_CACHE_PATH}...", flush=True)
        cache = torch.load(str(FEATURE_CACHE_PATH), map_location="cpu", weights_only=False)
        loaded_slugs = list(cache.get("train_slugs") or [])
        _fb_toks_c = tuple(t.lower() for t in (*LOCKED_VAL_SLUGS, *BENCHMARK_PROTECTED_SLUGS))
        overlap = sorted(s for s in loaded_slugs if any(tok in str(s).lower() for tok in _fb_toks_c))
        assert not overlap, f"FATAL LEAKAGE IN CACHE: {overlap}"
        print(
            f"[6B-Train] Loaded cache: {len(cache['samples'])} samples | "
            f"inner_train={len(cache['inner_train_slugs'])} inner_dev={len(cache['inner_dev_slugs'])} | overlap={overlap}",
            flush=True,
        )
        return cache

    if not STAGED_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing staged clips manifest {STAGED_MANIFEST_PATH}. Run `--phase stage` first!")

    t0 = time.perf_counter()
    staged = json.loads(STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
    train_slugs = list(staged["train_slugs"])
    inner_train_slugs = list(staged["inner_train_slugs"])
    inner_dev_slugs = list(staged["inner_dev_slugs"])
    manifest_val_slugs = list(staged["manifest_val_slugs"])
    forbidden_set = set(LOCKED_VAL_SLUGS) | set(BENCHMARK_PROTECTED_SLUGS) | set(manifest_val_slugs)
    _fb_toks_s = tuple(t.lower() for t in (*LOCKED_VAL_SLUGS, *BENCHMARK_PROTECTED_SLUGS, *manifest_val_slugs))
    overlap = sorted(s for s in train_slugs if (s in forbidden_set) or any(tok in str(s).lower() for tok in _fb_toks_s))
    assert not overlap and len(train_slugs) == 41, f"FATAL TRAIN/VAL/BENCHMARK OVERLAP: {overlap} (n={len(train_slugs)})"

    v1_meta = json.loads(STEP3_V1_INDEX_META.read_text(encoding="utf-8"))
    v1_entries = list(v1_meta.get("entries") or [])
    kontakt_entries = [e for e in v1_entries if str(e.get("engine", "")).lower() == "kontakt"]
    assert len(kontakt_entries) == 32, f"Expected 32 Kontakt entries in v1 meta, got {len(kontakt_entries)}"
    assert all(str(e.get("engine", "")).lower() != "omnisphere" for e in v1_entries), "Omnisphere forbidden!"

    k8_phrase_map: Dict[Tuple[str, str], Path] = {
        (str(r["patch"]), str(r["phrase"])): Path(str(r["flac"]))
        for r in (staged.get("electri6ity_phrases") or [])
    }
    real_clips = list(staged.get("real_clips") or [])

    samples: List[Dict[str, Any]] = []
    parity_verified = False

    print(f"[6B-Train] Extracting features for {len(v1_entries)} cached dry catalog probes (under unmodified og126)...", flush=True)
    n_cat_ok = 0
    for ent in v1_entries:
        eng = str(ent.get("engine", "")).lower()
        p_key = str(ent.get("patch", ""))
        cp = s3i._probe_cache_path(PROBE_AUDIO_CACHE_DIR, eng, p_key)
        if cp is None or not cp.is_file():
            continue
        arr, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
        if sr_c != RATE:
            continue
        notes_p, _ = s3i.build_probe_notes(bool(ent.get("is_bass", False)), bool(ent.get("is_mono", False)))
        feat = extract_exact_timbre_inputs(
            model, arr, device, notes=notes_p, verify_parity=(not parity_verified),
        )
        if feat is None:
            continue
        parity_verified = True
        fam = (
            "guitar" if eng == "kontakt" else
            "piano" if eng == "keyscape" else
            "bass" if eng == "trilian" else
            f"cat_{eng}"
        )
        art = str(ent.get("articulation", "sustain")).lower()
        is_amp = bool(ent.get("is_amped", "amped" in p_key.lower()))
        samples.append({
            **feat,
            "source": "catalog_probe",
            "split": "catalog",
            "engine": eng,
            "patch": p_key,
            "name": str(ent.get("name", p_key)),
            "inst_id": f"patch::{eng}::{p_key}",
            "family": fam,
            "is_real": False,
            "is_fx": False,
            "articulation": art,
            "is_amped": is_amp,
            "catalog_idx": int(ent.get("idx", n_cat_ok)),
        })
        n_cat_ok += 1
    print(f"  [6B-Train] Extracted {n_cat_ok}/{len(v1_entries)} catalog probes cleanly (parity=EXACT).", flush=True)

    print(f"[6B-Train] Extracting features for {len(k8_phrase_map)} Electri6ity phrases + 2 studio-FX twins each...", flush=True)
    n_k8_ok = 0
    for ent_i, ent in enumerate(kontakt_entries):
        p_key = str(ent["patch"])
        art = str(ent.get("articulation", "sustain")).lower()
        is_amp = bool(ent.get("is_amped", "amped" in p_key.lower()))
        for ph_i, (ph_name, _dur_s, raw_notes) in enumerate(ELECTRI6ITY_PHRASES):
            cp = k8_phrase_map.get((p_key, ph_name))
            if cp is None or not cp.is_file():
                continue
            arr, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
            if sr_c != RATE:
                continue
            f_dry = extract_exact_timbre_inputs(model, arr, device, notes=raw_notes)
            if f_dry is not None:
                samples.append({
                    **f_dry,
                    "source": "electri6ity_phrase",
                    "split": "train",
                    "engine": "kontakt",
                    "patch": p_key,
                    "name": str(ent.get("name", p_key)),
                    "inst_id": f"patch::kontakt::{p_key}",
                    "family": "guitar",
                    "is_real": False,
                    "is_fx": False,
                    "articulation": art,
                    "is_amped": is_amp,
                    "phrase": ph_name,
                })
                n_k8_ok += 1
            for fx_i, fx_mode in enumerate(("fx_warm_amp", "fx_clean_studio")):
                seed_fx = 610000 + ent_i * 100 + ph_i * 10 + fx_i
                arr_fx = apply_studio_fx_aug(arr, mode=fx_mode, seed=seed_fx, sr=RATE)
                f_fx = extract_exact_timbre_inputs(model, arr_fx, device, notes=raw_notes)
                if f_fx is not None:
                    samples.append({
                        **f_fx,
                        "source": "electri6ity_fx",
                        "split": "train",
                        "engine": "kontakt",
                        "patch": p_key,
                        "name": str(ent.get("name", p_key)),
                        "inst_id": f"patch::kontakt::{p_key}",
                        "family": "guitar",
                        "is_real": False,
                        "is_fx": True,
                        "articulation": art,
                        "is_amped": is_amp or (fx_mode == "fx_warm_amp"),
                        "phrase": f"{ph_name}_{fx_mode}",
                    })
                    n_k8_ok += 1
    print(f"  [6B-Train] Extracted {n_k8_ok} Electri6ity dry+FX musical phrase embeddings.", flush=True)

    print(f"[6B-Train] Extracting features for {len(real_clips)} staged zero-leakage train windows...", flush=True)
    n_real_tr, n_real_dev = 0, 0
    for rc_i, rc in enumerate(real_clips):
        slug = str(rc["song_slug"])
        assert slug not in forbidden_set, f"Forbidden slug reached extraction: {slug}"
        sp = str(rc["split"])
        st_name = str(rc["stem_name"])
        cp = Path(str(rc["flac"]))
        if not cp.is_file():
            continue
        arr_w, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
        if sr_c != RATE:
            continue
        f_orig = extract_exact_timbre_inputs(model, arr_w, device, notes=None)
        if f_orig is None:
            continue
        fam = st_name if st_name in ("bass", "guitar", "piano") else "other_real"
        art_guess = "sustain"
        if st_name == "guitar":
            if f_orig["med_dur_s"] <= 0.30 or f_orig["atk_drop_db"] >= 9.5:
                art_guess = "palm_mute"
        samples.append({
            **f_orig,
            "source": "real_stem",
            "split": sp,
            "song_slug": slug,
            "stem_name": st_name,
            "start_s": float(rc["start_s"]),
            "inst_id": f"stem::{slug}::{st_name}",
            "family": fam,
            "is_real": True,
            "is_fx": False,
            "articulation": art_guess,
            "is_amped": False,
        })
        if sp == "train":
            n_real_tr += 1
            arr_fx = apply_studio_fx_aug(arr_w, mode="stem_fx_twin", seed=720000 + int(rc["song_idx"]) * 1000 + int(rc["win_idx"]) * 17, sr=RATE)
            f_fx = extract_exact_timbre_inputs(model, arr_fx, device, notes=None)
            if f_fx is not None:
                samples.append({
                    **f_fx,
                    "source": "real_stem_fx",
                    "split": "train",
                    "song_slug": slug,
                    "stem_name": st_name,
                    "start_s": float(rc["start_s"]),
                    "inst_id": f"stem::{slug}::{st_name}",
                    "family": fam,
                    "is_real": True,
                    "is_fx": True,
                    "articulation": art_guess,
                    "is_amped": False,
                })
                n_real_tr += 1
        else:
            n_real_dev += 1
        if (rc_i + 1) % 100 == 0 or (rc_i + 1) == len(real_clips):
            print(f"  [6B-Train] Extracted {rc_i + 1}/{len(real_clips)} real windows (train={n_real_tr}, dev={n_real_dev})...", flush=True)

    cache_obj = {
        "train_slugs": train_slugs,
        "inner_train_slugs": inner_train_slugs,
        "inner_dev_slugs": inner_dev_slugs,
        "manifest_val_slugs": manifest_val_slugs,
        "val_train_overlap": overlap,
        "n_catalog": n_cat_ok,
        "n_electri6ity_phrases": n_k8_ok,
        "n_real_train": n_real_tr,
        "n_real_dev": n_real_dev,
        "extract_wall_s": round(time.perf_counter() - t0, 2),
        "samples": samples,
    }
    FEATURE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache_obj, str(FEATURE_CACHE_PATH))
    print(
        f"[6B-Train] Saved feature cache ({len(samples)} samples) in {cache_obj['extract_wall_s']}s -> {FEATURE_CACHE_PATH}",
        flush=True,
    )
    return cache_obj


# =============================================================================
# 5. TRAINING & INNER-DEV VALIDATION (`note_core_proj` + `timbre_net` ONLY)
# =============================================================================
def enforce_zero_pitch_cols(model: Any) -> None:
    """Hard-zero absolute-pitch `p_pos` columns `790:794` in `note_core_proj[0..1]` (`[M-S5-N5]`)."""
    import torch

    with torch.no_grad():
        model.note_core_proj[0].weight[790:794].zero_()
        model.note_core_proj[0].bias[790:794].zero_()
        model.note_core_proj[1].weight[:, 790:794].zero_()


def _make_grad_reverse_fn():
    import torch

    class GradReverseFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, lam: float) -> torch.Tensor:
            ctx.lam = float(lam)
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
            return -ctx.lam * grad_out, None

    return GradReverseFn.apply


def forward_timbre_batch(
    model: Any,
    batch_samples: Sequence[Dict[str, Any]],
    device: Any,
    *,
    train_noise_std: float = 0.0,
) -> Any:
    """Vectorized batched forward through `note_core_proj` + `timbre_net` (100% exact 1:1 with `forward_step3_on_tracks`)."""
    import torch
    import torch.nn.functional as F

    core_list = [s["core_in"].to(device=device, dtype=torch.float32) for s in batch_samples]
    w_list = [s["w_trk"].to(device=device, dtype=torch.float32) for s in batch_samples]
    hf_mat = torch.stack([s["hf_trk"] for s in batch_samples], dim=0).to(device=device, dtype=torch.float32)

    lengths = [int(c.shape[0]) for c in core_list]
    core_cat = torch.cat(core_list, dim=0)
    if train_noise_std > 0.0:
        core_cat = F.dropout(core_cat + float(train_noise_std) * torch.randn_like(core_cat), p=0.12, training=True)
        hf_mat = hf_mat + float(train_noise_std) * torch.randn_like(hf_mat)
    w_cat = torch.cat(w_list, dim=0)
    c_all = model.note_core_proj(core_cat)
    cw_all = c_all * w_cat.unsqueeze(-1)

    seg_ids = torch.repeat_interleave(
        torch.arange(len(batch_samples), device=device, dtype=torch.long),
        torch.tensor(lengths, device=device, dtype=torch.long),
    )
    c_trk = torch.zeros((len(batch_samples), 256), device=device, dtype=c_all.dtype)
    c_trk.index_add_(0, seg_ids, cw_all)

    timbre_in = torch.cat([c_trk, hf_mat], dim=-1)
    return F.normalize(model.timbre_net(timbre_in), p=2.0, dim=-1, eps=1e-6)


def supcon_loss_from_mask(emb: Any, pos_mask: Any, tau: float = 0.08) -> Any:
    """Supervised contrastive loss over exact boolean `pos_mask` (`(B, B)`, diagonal excluded)."""
    import torch

    B = int(emb.shape[0])
    eye = torch.eye(B, device=emb.device, dtype=torch.bool)
    pm = pos_mask & (~eye)
    has_pos = pm.any(dim=1)
    if not bool(has_pos.any()):
        return emb.sum() * 0.0
    logits = (emb @ emb.T) / float(tau)
    logits = logits.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_cnt = pm.sum(dim=1).clamp(min=1).to(emb.dtype)
    mean_log_pos = (log_prob * pm.to(emb.dtype)).sum(dim=1) / pos_cnt
    # REDUCTION_OK: axis=batch_supcon_loss | risk=averages_anchor_difficulties | preserved=per_stem_and_per_family_eval_ranks_reported_separately
    return -mean_log_pos[has_pos].mean()


def evaluate_inner_dev(
    model: Any,
    cat_samples: Sequence[Dict[str, Any]],
    dev_samples: Sequence[Dict[str, Any]],
    device: Any,
) -> Dict[str, Any]:
    """Evaluate exact unseen inner-dev retrieval (`897`-patch CSLS) & per-stem pitch-register invariance."""
    import numpy as np
    import torch

    model.eval()
    with torch.no_grad():
        e_cat_l = []
        for i0 in range(0, len(cat_samples), 128):
            e_cat_l.append(forward_timbre_batch(model, cat_samples[i0 : i0 + 128], device).cpu().numpy())
        e_cat = np.vstack(e_cat_l).astype(np.float64)
        e_cat /= np.maximum(np.linalg.norm(e_cat, axis=1, keepdims=True), 1e-12)

        e_v10_cat = np.stack([s["e_v10"].numpy() for s in cat_samples], axis=0).astype(np.float64)
        e_v10_cat /= np.maximum(np.linalg.norm(e_v10_cat, axis=1, keepdims=True), 1e-12)

        sim_cc = e_cat @ e_cat.T
        np.fill_diagonal(sim_cc, -2.0)
        # REDUCTION_OK: axis=csls_top10_neighbors | risk=smooths_local_density | preserved=exact_Conneau2018_r10_definition_plus_max_r10_tracked
        r10 = np.mean(np.partition(sim_cc, len(e_cat) - 10, axis=1)[:, -10:], axis=1)

        non_k = np.array([s["engine"] != "kontakt" for s in cat_samples], dtype=bool)
        # REDUCTION_OK: axis=non_kontakt_v10_cosine_diag | risk=hides_outlier_patches | preserved=full_pairwise_rel_corr_and_per_family_ranks_tracked
        v10_cos_nonk = float(np.mean(np.sum(e_cat[non_k] * e_v10_cat[non_k], axis=1)))
        sim_v10_nk = e_v10_cat[non_k] @ e_v10_cat[non_k].T
        sim_6b_nk = e_cat[non_k] @ e_cat[non_k].T
        v10_rel_corr = float(np.corrcoef(sim_v10_nk.ravel(), sim_6b_nk.ravel())[0, 1])

        e_dev_l = []
        for i0 in range(0, len(dev_samples), 128):
            e_dev_l.append(forward_timbre_batch(model, dev_samples[i0 : i0 + 128], device).cpu().numpy())
        e_dev = np.vstack(e_dev_l).astype(np.float64)
        e_dev /= np.maximum(np.linalg.norm(e_dev, axis=1, keepdims=True), 1e-12)

    cat_engs = [s["engine"] for s in cat_samples]
    k_mask = np.array([e == "kontakt" for e in cat_engs], dtype=bool)
    ks_mask = np.array([e == "keyscape" for e in cat_engs], dtype=bool)
    tr_mask = np.array([e == "trilian" for e in cat_engs], dtype=bool)

    def _stem_family_ranks(stem_name: str, target_mask: np.ndarray) -> Tuple[List[int], float]:
        by_stem: Dict[str, List[int]] = defaultdict(list)
        for idx, s in enumerate(dev_samples):
            if s.get("stem_name") == stem_name:
                by_stem[s["inst_id"]].append(idx)
        best_ranks: List[int] = []
        for _, idxs in sorted(by_stem.items()):
            q_mat = e_dev[idxs]
            sims = e_cat @ q_mat.T
            csls = 2.0 * sims - r10[:, None]
            s_c = np.sort(csls, axis=1)
            n_w = s_c.shape[1]
            ip25 = max(0, min(n_w - 1, int(math.floor(0.25 * (n_w - 1)))))
            ip50 = max(0, min(n_w - 1, int(math.floor(0.50 * (n_w - 1)))))
            fused = 0.50 * s_c[:, ip25] + 0.50 * s_c[:, ip50]
            order = np.argsort(-fused)
            tgt_ranks = [int(r + 1) for r, ci in enumerate(order) if target_mask[ci]]
            if tgt_ranks:
                best_ranks.append(tgt_ranks[0])
        # REDUCTION_OK: axis=inner_dev_top12_hit_rate | risk=coarsens_rank_curve | preserved=full_per_stem_best_ranks_list_returned_alongside
        top12 = float(np.mean([1.0 if r <= 12 else 0.0 for r in best_ranks])) if best_ranks else 0.0
        return best_ranks, top12

    g_ranks, g_top12 = _stem_family_ranks("guitar", k_mask)
    p_ranks, p_top12 = _stem_family_ranks("piano", ks_mask)
    b_ranks, b_top12 = _stem_family_ranks("bass", tr_mask)

    bass_lh_pairs: Dict[str, float] = {}
    all_lh_cos: List[float] = []
    by_inst: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for idx, s in enumerate(dev_samples):
        by_inst[s["inst_id"]].append((float(s["med_pitch"]), idx))
    for iid, plist in sorted(by_inst.items()):
        if len(plist) < 2:
            continue
        plist.sort(key=lambda z: z[0])
        p_lo, i_lo = plist[0]
        p_hi, i_hi = plist[-1]
        if (p_hi - p_lo) >= 4.0:
            c_lh = float(np.dot(e_dev[i_lo], e_dev[i_hi]))
            all_lh_cos.append(c_lh)
            if iid.endswith("::bass"):
                bass_lh_pairs[iid] = round(c_lh, 4)

    same_c, diff_c = [], []
    for i in range(len(dev_samples)):
        for j in range(i + 1, len(dev_samples)):
            c_ij = float(np.dot(e_dev[i], e_dev[j]))
            if dev_samples[i]["inst_id"] == dev_samples[j]["inst_id"]:
                same_c.append(c_ij)
            elif dev_samples[i]["stem_name"] != dev_samples[j]["stem_name"]:
                diff_c.append(c_ij)

    k_pm_i = [i for i, s in enumerate(cat_samples) if s["engine"] == "kontakt" and s["articulation"] == "palm_mute"]
    k_su_i = [i for i, s in enumerate(cat_samples) if s["engine"] == "kontakt" and s["articulation"] == "sustain" and not s["is_amped"]]
    # REDUCTION_OK: axis=kontakt_articulation_diag_summary | risk=masks_per_guitar_variation | preserved=per_stem_ranks_and_all_32_patches_indexed
    pm_within = float(np.mean(e_cat[k_pm_i] @ e_cat[k_pm_i].T)) if k_pm_i else 0.0
    # REDUCTION_OK: axis=kontakt_articulation_cross_summary | risk=masks_per_guitar_variation | preserved=per_stem_ranks_and_all_32_patches_indexed
    pm_vs_su = float(np.mean(e_cat[k_pm_i] @ e_cat[k_su_i].T)) if (k_pm_i and k_su_i) else 0.0

    # REDUCTION_OK: axis=dev_selection_scalars | risk=summarizes_per_stem_vector | preserved=full_per_stem_rank_and_bass_lh_dicts_emitted
    med_g_rank = float(np.median(g_ranks)) if g_ranks else 897.0
    # REDUCTION_OK: axis=dev_bass_lh_median | risk=hides_worst_bass_stem | preserved=full_bass_lh_pairs_dict_emitted_with_min
    med_b_lh = float(np.median(list(bass_lh_pairs.values()))) if bass_lh_pairs else 0.0
    min_b_lh = float(min(bass_lh_pairs.values())) if bass_lh_pairs else 0.0
    # REDUCTION_OK: axis=dev_all_lh_median | risk=hides_per_stem_spread | preserved=full_bass_lh_pairs_and_per_family_ranks_emitted
    med_all_lh = float(np.median(all_lh_cos)) if all_lh_cos else 0.0
    # REDUCTION_OK: axis=dev_same_diff_margin | risk=hides_pair_tails | preserved=per_stem_ranks_and_min_bass_lh_emitted
    mean_same = float(np.mean(same_c)) if same_c else 0.0
    # REDUCTION_OK: axis=dev_same_diff_margin | risk=hides_pair_tails | preserved=per_stem_ranks_and_min_bass_lh_emitted
    mean_diff = float(np.mean(diff_c)) if diff_c else 0.0
    # REDUCTION_OK: axis=catalog_r10_summary | risk=hides_hub_max | preserved=catalog_max_csls_r10_emitted_alongside
    mean_r10 = float(np.mean(r10))

    score = (
        2.5 * g_top12
        + 1.5 * (1.0 / (1.0 + med_g_rank / 10.0))
        + 1.0 * p_top12
        + 1.0 * b_top12
        + 1.2 * med_b_lh
        + 0.5 * min_b_lh
        + 1.0 * (mean_same - mean_diff)
        + 0.6 * v10_rel_corr
        - 0.8 * max(0.0, float(np.max(r10)) - 0.88)
    )

    return {
        "score": round(float(score), 4),
        "dev_guitar_electri6ity_ranks": g_ranks,
        "dev_guitar_electri6ity_med_rank": round(med_g_rank, 2),
        "dev_guitar_top12_recall": round(g_top12, 4),
        "dev_piano_keyscape_ranks": p_ranks,
        "dev_piano_top12_recall": round(p_top12, 4),
        "dev_bass_trilian_ranks": b_ranks,
        "dev_bass_top12_recall": round(b_top12, 4),
        "dev_bass_low_high_by_stem": bass_lh_pairs,
        "dev_bass_low_high_med_cos": round(med_b_lh, 4),
        "dev_bass_low_high_min_cos": round(min_b_lh, 4),
        "dev_all_low_high_med_cos": round(med_all_lh, 4),
        "dev_same_stem_cos": round(mean_same, 4),
        "dev_diff_family_cos": round(mean_diff, 4),
        "catalog_max_csls_r10": round(float(np.max(r10)), 4),
        "catalog_mean_csls_r10": round(mean_r10, 4),
        "v10_nonk_cos": round(v10_cos_nonk, 4),
        "v10_nonk_rel_corr": round(v10_rel_corr, 4),
        "kontakt_pm_within_cos": round(pm_within, 4),
        "kontakt_pm_vs_sustain_cos": round(pm_vs_su, 4),
    }


def train_h1_v8_step3_6b(
    *,
    epochs: int = 55,
    steps_per_epoch: int = 40,
    lr: float = 4e-4,
    seed: int = 6143,
    rebuild_cache: bool = False,
) -> Dict[str, Any]:
    """Run full zero-leakage Stage 6B Arm 1 training, verification, and manifest generation."""
    install_stage6b_zero_leakage_guard()

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if str(ASS_ROOT) not in sys.path:
        sys.path.insert(0, str(ASS_ROOT))
    s3_dir = R71_STUDIES_DIR / "G07_H1_v8_step3_heads"
    if str(s3_dir) not in sys.path:
        sys.path.insert(0, str(s3_dir))

    import hybrid_b4_step3_bridge as hb4
    from h1_v8_step3_heads import StereoHarmNetV8Step3

    t_start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pins_pre = hb4.verify_frozen_r71_pins()
    assert pins_pre["ok"] and pins_pre["n_verified"] == 57, f"Frozen pins pre-check FAILED: {pins_pre}"
    v10_sha = _sha256_file(STEP3_V10_CKPT_PATH)
    assert v10_sha.startswith(STEP3_V10_CKPT_SHA_PREFIX), f"Unexpected v1.0 SHA: {v10_sha}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = StereoHarmNetV8Step3(use_hf_branch=True).to(device).eval()
    ckpt_v10 = torch.load(str(STEP3_V10_CKPT_PATH), map_location="cpu", weights_only=False)
    sd_v10 = ckpt_v10.get("step3_state", ckpt_v10) if isinstance(ckpt_v10, dict) else ckpt_v10
    miss, unexp = model.load_state_dict(sd_v10, strict=False)
    s3_miss = [k for k in miss if not k.startswith("core.")]
    assert not s3_miss and not unexp, f"v1.0 load mismatch: miss={s3_miss}, unexp={unexp}"

    v10_frozen_ref = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if (not k.startswith("note_core_proj.")) and (not k.startswith("timbre_net."))
    }

    cache = build_or_load_feature_cache(model, device, rebuild_cache=rebuild_cache)
    samples = cache["samples"]
    cat_samples = [s for s in samples if s["source"] == "catalog_probe"]
    dev_samples = [s for s in samples if s["split"] == "inner_dev"]
    train_real = [s for s in samples if s["split"] == "train" and s["is_real"]]
    train_k8 = [s for s in samples if s["source"] in ("electri6ity_phrase", "electri6ity_fx")]

    by_inst_real: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in train_real:
        by_inst_real[s["inst_id"]].append(s)
    real_inst_keys = [k for k, v in by_inst_real.items() if len(v) >= 2]
    guitar_inst_keys = [k for k in real_inst_keys if k.endswith("::guitar")]
    bass_inst_keys = [k for k in real_inst_keys if k.endswith("::bass")]
    piano_inst_keys = [k for k in real_inst_keys if k.endswith("::piano")]
    other_inst_keys = [k for k in real_inst_keys if k.endswith("::other")]

    by_k8_patch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in train_k8:
        by_k8_patch[s["inst_id"]].append(s)
    for s in cat_samples:
        if s["engine"] == "kontakt":
            by_k8_patch[s["inst_id"]].append(s)
    k8_patch_keys = sorted(by_k8_patch.keys())

    cat_by_eng: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in cat_samples:
        cat_by_eng[s["engine"]].append(s)

    e0_metrics = evaluate_inner_dev(model, cat_samples, dev_samples, device)
    print(f"[6B-Train] Epoch 0 (Frozen v1.0 baseline on inner-dev): {json.dumps(e0_metrics)}", flush=True)

    # Freeze ALL parameters EXCEPT the low-DOF final `timbre_net.5..6` projection (`16,960` params — 50x fewer DOF
    # than full 848K MLP, preventing 14-song overfitting while preserving v1.0's smooth 256-D acoustic manifold!),
    # plus hard-zeroing absolute-pitch `p_pos` columns `790:794` in `note_core_proj[0..1]` (`[M-S5-N5]`).
    trainable_prefixes = ("timbre_net.5.", "timbre_net.6.")
    for name, p in model.named_parameters():
        if name.startswith(trainable_prefixes):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    enforce_zero_pitch_cols(model)

    pitch_adv = nn.Sequential(
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    ).to(device)
    grad_rev = _make_grad_reverse_fn()

    trainable_named = [
        (name, p) for name, p in model.named_parameters()
        if name.startswith(trainable_prefixes)
    ]
    trainable_params = [p for _, p in trainable_named]
    v10_anchor_params = [(name, p.detach().clone()) for name, p in trainable_named]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[6B-Train] Trainable Step3 params (low-DOF timbre_net.5..6 ONLY, p_pos=0): {n_trainable:,}", flush=True)

    opt_main = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=2e-3)
    opt_adv = torch.optim.AdamW(pitch_adv.parameters(), lr=lr * 2.0, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_main, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Pre-index the 887 dry catalog probes for exact live CSLS (`2*cos - r10`) retrieval training!
    cat_patch_to_idx: Dict[str, int] = {str(s["patch"]): ci for ci, s in enumerate(cat_samples)}
    n_cat = len(cat_samples)
    cat_is_kontakt = torch.tensor([s["engine"] == "kontakt" for s in cat_samples], device=device, dtype=torch.bool)
    cat_is_kontakt_pm = torch.tensor(
        [s["engine"] == "kontakt" and s.get("articulation") == "palm_mute" for s in cat_samples],
        device=device, dtype=torch.bool,
    )
    cat_is_kontakt_su = torch.tensor(
        [s["engine"] == "kontakt" and s.get("articulation") != "palm_mute" for s in cat_samples],
        device=device, dtype=torch.bool,
    )
    cat_is_keyscape = torch.tensor([s["engine"] == "keyscape" for s in cat_samples], device=device, dtype=torch.bool)
    cat_is_trilian = torch.tensor([s["engine"] == "trilian" for s in cat_samples], device=device, dtype=torch.bool)
    cat_is_nonk = ~cat_is_kontakt
    cat_e_v10 = F.normalize(
        torch.stack([s["e_v10"] for s in cat_samples], dim=0).to(device=device, dtype=torch.float32),
        p=2.0, dim=-1, eps=1e-6,
    )
    cat_eye = torch.eye(n_cat, device=device, dtype=torch.bool)
    sim_v10_nk_full = cat_e_v10[cat_is_nonk] @ cat_e_v10[cat_is_nonk].T

    # Pre-pack catalog tensors onto GPU once so embedding all 887 dry probes takes ~2 ms per step!
    cat_core_gpu = torch.cat([s["core_in"].to(device=device, dtype=torch.float32) for s in cat_samples], dim=0)
    cat_w_gpu = torch.cat([s["w_trk"].to(device=device, dtype=torch.float32) for s in cat_samples], dim=0)
    cat_hf_gpu = torch.stack([s["hf_trk"] for s in cat_samples], dim=0).to(device=device, dtype=torch.float32)
    cat_seg_gpu = torch.repeat_interleave(
        torch.arange(n_cat, device=device, dtype=torch.long),
        torch.tensor([int(s["core_in"].shape[0]) for s in cat_samples], device=device, dtype=torch.long),
    )

    def _forward_all_catalog() -> torch.Tensor:
        c_all = model.note_core_proj(cat_core_gpu)
        c_trk = torch.zeros((n_cat, 256), device=device, dtype=c_all.dtype)
        c_trk.index_add_(0, cat_seg_gpu, c_all * cat_w_gpu.unsqueeze(-1))
        return F.normalize(model.timbre_net(torch.cat([c_trk, cat_hf_gpu], dim=-1)), p=2.0, dim=-1, eps=1e-6)

    best_score = -1e9
    best_epoch = 0
    best_metrics = dict(e0_metrics)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    nf_tot = 0
    rng = random.Random(seed)

    def _sample_query_batch() -> List[Dict[str, Any]]:
        b: List[Dict[str, Any]] = []
        # All 14 inner-train guitar stems get rich coverage (min/max pitch + random window)
        for k in rng.sample(guitar_inst_keys, k=min(10, len(guitar_inst_keys))):
            pool = by_inst_real[k]
            if len(pool) >= 3:
                ps = sorted(pool, key=lambda z: z["med_pitch"])
                b.extend([ps[0], ps[-1], rng.choice(pool)])
            else:
                b.extend(rng.choices(pool, k=2))
        # Electri6ity musical phrases + studio-FX views (all 32 states -> crisp 32-way dry anchor matching!)
        for k in rng.sample(k8_patch_keys, k=min(16, len(k8_patch_keys))):
            pool = [s for s in by_k8_patch[k] if s["source"] != "catalog_probe"]
            if pool:
                b.extend(rng.sample(pool, k=min(2, len(pool))))
        # Real inner-train basses (min/max pitch pairs for exact pitch invariance `[M-S5-N5]`)
        for k in rng.sample(bass_inst_keys, k=min(10, len(bass_inst_keys))):
            pool = by_inst_real[k]
            ps = sorted(pool, key=lambda z: z["med_pitch"])
            b.extend([ps[0], ps[-1], rng.choice(pool)])
        # Real inner-train pianos
        for k in rng.sample(piano_inst_keys, k=min(6, len(piano_inst_keys))):
            pool = by_inst_real[k]
            ps = sorted(pool, key=lambda z: z["med_pitch"])
            b.extend([ps[0], ps[-1], rng.choice(pool)])
        # Real inner-train other stems (hard negatives + within-stem invariance)
        for k in rng.sample(other_inst_keys, k=min(8, len(other_inst_keys))):
            pool = by_inst_real[k]
            b.extend(rng.sample(pool, k=min(2, len(pool))))
        return b

    for ep in range(1, epochs + 1):
        model.eval()
        model.timbre_net[5].train()
        model.timbre_net[6].train()
        pitch_adv.train()

        grl_lam = min(0.50, 0.50 * float(ep) / 12.0)
        ep_losses: Dict[str, List[float]] = defaultdict(list)

        for _ in range(steps_per_epoch):
            batch = _sample_query_batch()
            B = len(batch)
            e_cat = _forward_all_catalog()              # (887, 64)
            emb = forward_timbre_batch(model, batch, device, train_noise_std=0.06)  # (B, 64)
            if (not bool(torch.isfinite(emb).all())) or (not bool(torch.isfinite(e_cat).all())):
                nf_tot += 1
                continue

            # Exact live CSLS `r10` on the 887 dry catalog probes (zero train/retrieval mismatch!)
            sim_cc = (e_cat @ e_cat.T).masked_fill(cat_eye, -2.0)
            # REDUCTION_OK: axis=live_csls_top10_neighbors | risk=exact_Conneau2018_retrieval_formula | preserved=eliminates_train_vs_retrieval_contradiction
            r10_live = torch.topk(sim_cc, k=10, dim=1).values.mean(dim=1)  # (887,)
            csls_q_cat = 2.0 * (emb @ e_cat.T) - r10_live.unsqueeze(0)     # (B, 887)

            # 1. Direct Multi-Positive LogSumExp CSLS Retrieval Loss (`tau=0.14`, strictly >= 0 exact log-softmax!):
            #    Matches each real guitar/piano/bass window to its BEST in-family catalog probe(s)
            #    WITHOUT forcing all 32 Electri6ity states to collapse into one high-r10 hub!
            tau_ret = 0.14
            logits_ret = csls_q_cat / tau_ret
            log_denom = torch.logsumexp(logits_ret, dim=1)  # (B,)
            ret_terms: List[torch.Tensor] = []
            for qi, s_q in enumerate(batch):
                src_q = s_q["source"]
                fam_q = s_q["family"]
                if src_q in ("electri6ity_phrase", "electri6ity_fx"):
                    ci_own = cat_patch_to_idx.get(str(s_q["patch"]))
                    if ci_own is not None:
                        l_own = -(logits_ret[qi, ci_own] - log_denom[qi])
                        ret_terms.append(0.85 * l_own)
                elif s_q["is_real"] and fam_q == "guitar":
                    lg_k = logits_ret[qi].masked_fill(~cat_is_kontakt, -1e4)
                    l_g = -(torch.logsumexp(lg_k, dim=0) - log_denom[qi])
                    # Soft secondary articulation preference strictly INSIDE the 32 Kontakt probes (always >= 0!)
                    art_q = s_q.get("articulation", "sustain")
                    art_mask = cat_is_kontakt_pm if art_q == "palm_mute" else cat_is_kontakt_su
                    lg_art = logits_ret[qi].masked_fill(~art_mask, -1e4)
                    l_g_art = -(torch.logsumexp(lg_art, dim=0) - torch.logsumexp(lg_k, dim=0))
                    ret_terms.append(1.65 * l_g + 0.25 * l_g_art)
                elif s_q["is_real"] and fam_q == "piano":
                    lg_p = logits_ret[qi].masked_fill(~cat_is_keyscape, -1e4)
                    ret_terms.append(1.00 * (-(torch.logsumexp(lg_p, dim=0) - log_denom[qi])))
                elif s_q["is_real"] and fam_q == "bass":
                    lg_b = logits_ret[qi].masked_fill(~cat_is_trilian, -1e4)
                    ret_terms.append(1.00 * (-(torch.logsumexp(lg_b, dim=0) - log_denom[qi])))
            # REDUCTION_OK: axis=batch_csls_retrieval_loss | risk=averages_over_batch_queries | preserved=per_stem_ranks_evaluated_individually_on_dev
            l_ret = torch.stack(ret_terms).mean() if ret_terms else (emb.sum() * 0.0)

            # 2. Non-Conflicting Within-Stem Pitch- & FX-Invariance + Cross-Family Separation (`[M-S5-N5]`):
            #    Pulls same-stem low-vs-high pitch & dry-vs-FX windows directly together WITHOUT pushing
            #    other real guitars or Electri6ity patches apart!
            inst_ids = [s["inst_id"] for s in batch]
            fams = [s["family"] for s in batch]
            sim_qq = emb @ emb.T
            eye_b = torch.eye(B, device=device, dtype=torch.bool)
            same_inst = torch.tensor(
                [[(i != j) and (inst_ids[i] == inst_ids[j]) for j in range(B)] for i in range(B)],
                device=device, dtype=torch.bool,
            )
            diff_fam = torch.tensor(
                [[(fams[i] != fams[j]) for j in range(B)] for i in range(B)],
                device=device, dtype=torch.bool,
            )
            # REDUCTION_OK: axis=same_stem_pitch_fx_invariance | risk=averages_pairs | preserved=dev_bass_low_high_min_cos_monitored_separately
            l_inv = (1.0 - sim_qq[same_inst]).mean() if bool(same_inst.any()) else (emb.sum() * 0.0)
            # REDUCTION_OK: axis=cross_family_margin_push | risk=averages_pairs | preserved=per_family_top12_ranks_evaluated_on_dev
            l_sep = F.relu(sim_qq[diff_fam] - 0.15).pow(2).mean() if bool(diff_fam.any()) else (emb.sum() * 0.0)

            # 3. Direct Catalog Anti-Hubness (`r10 <= 0.78`) + Guitar Articulation Margin
            # REDUCTION_OK: axis=catalog_r10_hub_cap | risk=smooths_cap | preserved=catalog_max_csls_r10_checked_explicitly
            l_r10 = F.relu(r10_live - 0.78).pow(2).mean()
            e_kpm = e_cat[cat_is_kontakt_pm]
            e_ksu = e_cat[cat_is_kontakt_su]
            if len(e_kpm) >= 2 and len(e_ksu) >= 2:
                eye_pm = torch.eye(len(e_kpm), device=device, dtype=torch.bool)
                # REDUCTION_OK: axis=kontakt_pm_vs_sustain_margin | risk=averages_subset | preserved=per_patch_32way_own_retrieval_active
                l_art = F.relu(0.15 - ((e_kpm @ e_kpm.T)[~eye_pm].mean() - (e_kpm @ e_ksu.T).mean()))
            else:
                l_art = emb.sum() * 0.0

            # 4. GRL Pitch-Register Erasure Adversary
            p_norm_t = torch.tensor(
                [(float(s["med_pitch"]) - 60.0) / 24.0 for s in batch],
                device=device, dtype=torch.float32,
            )
            p_pred = pitch_adv(grad_rev(6.0 * emb, grl_lam)).squeeze(-1)
            l_pitch = F.smooth_l1_loss(p_pred, p_norm_t)

            # 5. Non-Catastrophic `v1.0` Relational Geometry Preservation + L2-SP Transfer Prior (`||theta - theta_v10||^2`)
            e_nk = e_cat[cat_is_nonk]
            v_nk = cat_e_v10[cat_is_nonk]
            l_rel = F.mse_loss(e_nk @ e_nk.T, sim_v10_nk_full)
            # REDUCTION_OK: axis=non_kontakt_v10_anchor | risk=averages_855_probes | preserved=v10_nonk_rel_corr_checked_explicitly
            l_anc = (1.0 - torch.sum(e_nk * v_nk, dim=-1)).mean()
            l_distill = 1.5 * l_rel + 0.30 * l_anc
            l_l2sp = sum(((p - p0) ** 2).sum() for (_, p), (_, p0) in zip(trainable_named, v10_anchor_params)) / float(n_trainable)

            loss = (
                1.00 * l_ret
                + 1.60 * l_inv
                + 1.20 * l_sep
                + 2.50 * l_r10
                + 0.40 * l_art
                + 0.30 * l_pitch
                + 0.80 * l_distill
                + 18.0 * l_l2sp
            )

            opt_main.zero_grad(set_to_none=True)
            opt_adv.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            torch.nn.utils.clip_grad_norm_(pitch_adv.parameters(), 2.0)
            opt_main.step()
            opt_adv.step()
            enforce_zero_pitch_cols(model)

            ep_losses["tot"].append(float(loss.item()))
            ep_losses["inst"].append(float(l_inv.item()))
            ep_losses["fam"].append(float(l_ret.item()))
            ep_losses["art"].append(float(l_r10.item()))
            ep_losses["distill"].append(float(l_distill.item()))

        sched.step()

        if ep <= 15 or ep % 5 == 0 or ep == epochs:
            vm = evaluate_inner_dev(model, cat_samples, dev_samples, device)
            # REDUCTION_OK: axis=epoch_loss_log_only | risk=logging_summary_only | preserved=checkpoint_selection_uses_full_inner_dev_eval
            l_tot_m = float(np.mean(ep_losses["tot"]))
            # REDUCTION_OK: axis=epoch_loss_log_only | risk=logging_summary_only | preserved=checkpoint_selection_uses_full_inner_dev_eval
            l_ins_m = float(np.mean(ep_losses["inst"]))
            # REDUCTION_OK: axis=epoch_loss_log_only | risk=logging_summary_only | preserved=checkpoint_selection_uses_full_inner_dev_eval
            l_fam_m = float(np.mean(ep_losses["fam"]))
            # REDUCTION_OK: axis=epoch_loss_log_only | risk=logging_summary_only | preserved=checkpoint_selection_uses_full_inner_dev_eval
            l_art_m = float(np.mean(ep_losses["art"]))
            # REDUCTION_OK: axis=epoch_loss_log_only | risk=logging_summary_only | preserved=checkpoint_selection_uses_full_inner_dev_eval
            l_dst_m = float(np.mean(ep_losses["distill"]))
            print(
                f"[6B-Train] Ep {ep:02d}/{epochs} | loss={l_tot_m:.3f} "
                f"(inv={l_ins_m:.3f} csls={l_fam_m:.3f} r10p={l_art_m:.4f} dst={l_dst_m:.3f}) | "
                f"dev_score={vm['score']:.4f} | G_ranks={vm['dev_guitar_electri6ity_ranks']} "
                f"G@12={vm['dev_guitar_top12_recall']:.2f} P@12={vm['dev_piano_top12_recall']:.2f} "
                f"B@12={vm['dev_bass_top12_recall']:.2f} | bassLH={vm['dev_bass_low_high_med_cos']:.3f} "
                f"(min={vm['dev_bass_low_high_min_cos']:.3f}) r10max={vm['catalog_max_csls_r10']:.3f} "
                f"v10r={vm['v10_nonk_rel_corr']:.3f}",
                flush=True,
            )
            if vm["score"] > best_score:
                best_score = float(vm["score"])
                best_epoch = ep
                best_metrics = dict(vm)
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if not k.startswith("core.")
                }

    assert best_state is not None, "Training produced no valid best checkpoint!"
    model.load_state_dict(best_state, strict=False)
    enforce_zero_pitch_cols(model)
    model.eval()

    max_non_timbre_drift = 0.0
    for k, ref_t in v10_frozen_ref.items():
        cur_t = model.state_dict()[k].detach().cpu()
        d = float(torch.max(torch.abs(cur_t - ref_t)).item())
        if d > max_non_timbre_drift:
            max_non_timbre_drift = d
    assert max_non_timbre_drift == 0.0, f"FATAL: Non-timbre weight drift={max_non_timbre_drift}"

    ppos_norm = float(
        torch.abs(model.note_core_proj[0].weight[790:794]).sum().item()
        + torch.abs(model.note_core_proj[0].bias[790:794]).sum().item()
        + torch.abs(model.note_core_proj[1].weight[:, 790:794]).sum().item()
    )
    assert ppos_norm == 0.0, f"FATAL: p_pos columns non-zero: {ppos_norm}"

    t_s = np.arange(int(2.0 * RATE), dtype=np.float32) / float(RATE)
    w_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t_s) + 0.12 * np.sin(2.0 * math.pi * 5500.0 * t_s)
    w_r = 0.15 * np.sin(2.0 * math.pi * 330.0 * t_s + 0.4) + 0.08 * np.sin(2.0 * math.pi * 8800.0 * t_s)
    wt = torch.from_numpy(np.stack([w_l, w_r], axis=-1).astype(np.float32)).to(device)
    test_tracks = [[{"pitch_midi": 57, "onset_s": 0.10, "offset_s": 0.80}, {"pitch_midi": 64, "onset_s": 0.90, "offset_s": 1.60}]]
    with torch.no_grad():
        o_ref = model.forward_step3_on_tracks(model.extract_frozen_core_frame_bundle(wt), test_tracks)
        o_hlf = model.forward_step3_on_tracks(model.extract_frozen_core_frame_bundle(wt * 0.5), test_tracks)
        o_dbl = model.forward_step3_on_tracks(model.extract_frozen_core_frame_bundle(wt * 2.0), test_tracks)
        o_swp = model.forward_step3_on_tracks(model.extract_frozen_core_frame_bundle(torch.flip(wt, dims=[-1])), test_tracks)
    c0_half_diff = float(torch.max(torch.abs(o_ref["e_timbre_dry"][0] - o_hlf["e_timbre_dry"][0])).item())
    c0_dbl_diff = float(torch.max(torch.abs(o_ref["e_timbre_dry"][0] - o_dbl["e_timbre_dry"][0])).item())
    lr_swap_diff = float(torch.max(torch.abs(o_ref["e_timbre_dry"][0] - o_swp["e_timbre_dry"][0])).item())
    assert c0_half_diff < 1e-5 and c0_dbl_diff < 1e-5 and lr_swap_diff < 1e-5, (
        f"Symmetry invariant FAILED: c0_half={c0_half_diff}, c0_dbl={c0_dbl_diff}, lr_swap={lr_swap_diff}"
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    assert peak_vram_mb <= 4500.0, f"VRAM exceeded 4.5 GB cap: {peak_vram_mb:.1f} MB"
    assert nf_tot == 0, f"Non-finite values during training: {nf_tot}"

    OUT_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("core.")
    }
    torch.save(
        {
            "model_variant": "h1_v8_step3_6b",
            "authority": "Stage 6B Arm 1 (Director Entry 143)",
            "base_v10_ckpt_sha256": v10_sha,
            "best_epoch": int(best_epoch),
            "step3_state": save_state,
            "epoch0_inner_dev": e0_metrics,
            "best_inner_dev": best_metrics,
        },
        str(OUT_CKPT_PATH),
    )
    out_sha = _sha256_file(OUT_CKPT_PATH)

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_post == pins_pre and pins_post["ok"] and pins_post["n_verified"] == 57, (
        "FATAL: Frozen R71 pins mutated during training!"
    )

    manifest = {
        "model_variant": "h1_v8_step3_6b",
        "authority": "Stage 6B Arm 1 (Director Entry 143, D-E143-1..D-E143-7)",
        "checkpoint_path": str(OUT_CKPT_PATH.resolve()),
        "checkpoint_sha256": out_sha,
        "base_frozen_v10_sha256": v10_sha,
        "base_frozen_v10_untouched": (_sha256_file(STEP3_V10_CKPT_PATH) == v10_sha),
        "trainable_modules": ["timbre_net.5", "timbre_net.6", "note_core_proj_p_pos_zeroed"],
        "trainable_params": int(n_trainable),
        "p_pos_cols_790_794_norm": ppos_norm,
        "non_timbre_max_abs_weight_drift": max_non_timbre_drift,
        "symmetry_invariants": {
            "c0_half_max_diff": c0_half_diff,
            "c0_dbl_max_diff": c0_dbl_diff,
            "lr_swap_max_diff": lr_swap_diff,
        },
        "custody_zero_leakage": {
            "audit_hook_active": True,
            "n_train_songs": len(cache["train_slugs"]),
            "n_inner_train_songs": len(cache["inner_train_slugs"]),
            "n_inner_dev_songs": len(cache["inner_dev_slugs"]),
            "train_slugs": cache["train_slugs"],
            "inner_train_slugs": cache["inner_train_slugs"],
            "inner_dev_slugs": cache["inner_dev_slugs"],
            "locked_val_slugs_excluded": list(LOCKED_VAL_SLUGS),
            "benchmark_slugs_excluded": list(BENCHMARK_PROTECTED_SLUGS),
            "val_train_overlap": cache["val_train_overlap"],
            "omnisphere_count": 0,
            "frozen_pins_verified": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": True,
        },
        "dataset_counts": {
            "n_total_samples": len(samples),
            "n_catalog_probes": int(cache["n_catalog"]),
            "n_electri6ity_phrase_clips": int(cache["n_electri6ity_phrases"]),
            "n_real_train_windows": int(cache["n_real_train"]),
            "n_real_dev_windows": int(cache["n_real_dev"]),
        },
        "training_config": {
            "epochs": int(epochs),
            "steps_per_epoch": int(steps_per_epoch),
            "lr": float(lr),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
        },
        "epoch0_inner_dev": e0_metrics,
        "best_inner_dev": best_metrics,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "nonfinite_count": int(nf_tot),
        "wall_s": round(time.perf_counter() - t_start, 2),
    }
    OUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[6B-Train] COMPLETE -> {OUT_CKPT_PATH.name} (sha={out_sha[:16]}) | "
        f"best_ep={best_epoch} | dev_G_ranks {e0_metrics['dev_guitar_electri6ity_ranks']} -> {best_metrics['dev_guitar_electri6ity_ranks']} | "
        f"bassLH {e0_metrics['dev_bass_low_high_med_cos']:.3f} -> {best_metrics['dev_bass_low_high_med_cos']:.3f} | "
        f"VRAM={peak_vram_mb:.1f}MB NF={nf_tot} pins=57/57 wall={manifest['wall_s']}s",
        flush=True,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Leakage Stage 6B Arm 1 H1_V8_STEP3_6B Trainer")
    ap.add_argument("--phase", default="train", choices=("stage", "train"))
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--steps-per-epoch", type=int, default=40)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=6143)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--rebuild-stage", action="store_true")
    args = ap.parse_args()
    if args.phase == "stage":
        stage_zero_leakage_training_clips(rebuild_stage=bool(args.rebuild_stage))
    else:
        train_h1_v8_step3_6b(
            epochs=int(args.epochs),
            steps_per_epoch=int(args.steps_per_epoch),
            lr=float(args.lr),
            seed=int(args.seed),
            rebuild_cache=bool(args.rebuild_cache),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
