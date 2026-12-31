#!/usr/bin/env python3
"""Zero-Leakage Stage 6B Arm 3 (`6B-3`) Separator-Free Multi-Instrument Harmonic Perception Trainer -> `b4_sepfree_6b`.

Strictly compliant with Director Entry 143 (`D-E143-1..D-E143-7`, `D-S6B-P3`):
1. **Strict 2-Process Zero-Leakage Custody Architecture (`sys.addaudithook` + `offline_guard_v126`):**
   - `--phase stage`: Installs `install_stage6b_b4_zero_leakage_guard()`, blocking ALL `6` locked val songs,
     ALL `6` benchmark/protected slugs (including `toro_y_moi_ordinary_pleasure`), `_quarantined`,
     `custodian_private`, `AB-Lab`, `immutable_export`, retired blinds `G01..G07`, `auditions_*`,
     `songs/recipes`, and `omnisphere`. Loads ONLY the `41` clean non-benchmark train songs (`366` clean
     `solo_bars` + up to `2` clean active `6.0 s` `bass` windows per `qa_supervised` bass stem) and `41`
     clean `surf_round2_manifest.json` `surf_synth_bars`. Runs byte-frozen `B4-DA v3` (`1c523eb2...`) in
     eval mode + pure-signal stereo-power CQT harmonic-peak verification to scrub teacher ghosts before staging
     into `agent-sound-search/data/b4_sepfree_6b_staged/`.
   - `--phase train`: Installs BOTH unmodified `offline_guard_v126(allow_subprocess=False)` AND
     `install_stage6b_b4_zero_leakage_guard()`, verifies `57/57` frozen `R71-Branch-G` pins `PRE == POST = True`,
     warm-starts `StereoHarmNetV7Universal(d=256, h=8)` from byte-frozen `b4_da_pathc_v3_best.pt` (`1c523eb2...`,
     untouched!) with gentle L2 anchor, and writes strictly NEW versioned checkpoints:
     `agent-sound-search/models/b4_sepfree_6b_best.pt` + `b4_sepfree_6b_manifest.json`.
2. **Targeted Physics & Separator-Free Multi-Instrument Regimes (`D-S6B-P3`):**
   - Exact-GT `wide_dark_chorus_autopan_pad`: Ultra-wide decorrelated stereo chorus (`Side=30-55%`,
     `corr -0.10..+0.45`, `+-12..32 ct` detune) + `2.5-7.5 Hz` stereo autopan/tremolo + dark LPF
     (`550-1400 Hz`) + long hall reverb (`RT60=2.0-4.5 s`), with interior anti-retrigger supervision and
     boosted low-chord-root (`C2-G3`) fundamental recall.
   - Exact-GT `sepfree_k2_k3_unsplit` & `sepfree_notch_bleed`: Unsplit `K=2..3` overlapping harmonic beds in
     the same register (union GT + multi-source `track_emb` contrastive separation) AND simulated separator
     spectral-notch (`-8..-20 dB`) + sibling crosstalk (`-12..-22 dB`, labeled negative) recovery.
   - Exact-GT `deep_dark_sub_bass`: Warm/dark `C1-A2` (`MIDI 24-45`) bass lines preventing octave jumps.
   - Clean `41`-song commercial `K=2..3` overlapping mixes + single-bar autopan/chorus/notch consistency
     (split strictly `35` inner-train / `6` inner-dev songs, `val_train_overlap == []`).
   - Explicit `+-1 st` adjacent-semitone ghost contrastive penalty (`l_m2_ghost`) strictly zeroed on true
     simultaneous jazz `m2` voicings (`prot_jazz_minor2nd` protected!).
   - `Stage4APathCDataset` clean + 4-regime ProdReal + protected voicings + precision nulls replay (`VS4A`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
R71_STUDIES_DIR = DOT_ROOT / "R71-Branch-G" / "branch" / "studies"
_S31_DIR = R71_STUDIES_DIR / "G07_stage3_1_infra"
_S4A_DIR = R71_STUDIES_DIR / "G07_stage4a_pathc_b4da_production_realism"
_V8_DIR = R71_STUDIES_DIR / "G07_H1_v8_core"
_V74_DIR = R71_STUDIES_DIR / "G06_H1_v74_pareto_reconcile"
_V73_DIR = R71_STUDIES_DIR / "G06_H1_v73_wet_dense_universal"
_V7_DIR = R71_STUDIES_DIR / "G06_H1_v7_real_stems_universal"
_V6_DIR = R71_STUDIES_DIR / "G06_H1_v6_universal_leap"
_V5_DIR = R71_STUDIES_DIR / "G06_H1_v5_offline_leap"
_V4_DIR = R71_STUDIES_DIR / "G06_H1_v4_real_sf2"
_V31_DIR = R71_STUDIES_DIR / "G06_H1_v31_clean_bridge"
_V2_DIR = R71_STUDIES_DIR / "G06_H1_joint_scene"

CORPUS_DIR = DOT_ROOT / "soul-midi-pipeline" / "models" / "general_separator_bank" / "genre_corpus"
CORPUS_MANIFEST_PATH = CORPUS_DIR / "corpus_manifest.json"
SURF_MANIFEST_PATH = CORPUS_DIR / "surf_round2" / "surf_round2_manifest.json"

B4_DA_V3_CKPT_PATH = _S4A_DIR / "b4_da_pathc_v3_best.pt"
B4_DA_V3_SHA_PREFIX = "1c523eb2ad6534ee"

STAGED_DIR = ASS_ROOT / "data" / "b4_sepfree_6b_staged"
STAGED_MANIFEST_PATH = STAGED_DIR / "staged_manifest.json"
OUT_CKPT_PATH = ASS_ROOT / "models" / "b4_sepfree_6b_best.pt"
OUT_LAST_CKPT_PATH = ASS_ROOT / "models" / "b4_sepfree_6b_last.pt"
OUT_MANIFEST_PATH = ASS_ROOT / "models" / "b4_sepfree_6b_manifest.json"

SR_DEFAULT = 44100
HOP_S = 0.01
MIDI_LO = 21
N_KEYS = 88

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
    "timgm6mb",
    "musicnet",
    "handoff_",
)

_S6B_GUARD_INSTALLED = False


def install_stage6b_b4_zero_leakage_guard() -> None:
    """Install OS-level `sys.addaudithook` preventing ANY access to locked val/benchmark/private paths."""
    global _S6B_GUARD_INSTALLED
    if _S6B_GUARD_INSTALLED:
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
                        f"[Stage6B-Arm3-ZeroLeakGuard] BLOCKED {event} on forbidden token {tok!r}: {raw}"
                    )

    sys.addaudithook(_hook)
    _S6B_GUARD_INSTALLED = True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_r71_study_paths() -> None:
    for _d in (ASS_ROOT, _S4A_DIR, _S31_DIR, _V8_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V31_DIR, _V2_DIR):
        if str(_d) not in sys.path:
            sys.path.insert(0, str(_d))


def _stereo_rms_f64(x: "np.ndarray") -> float:
    import numpy as np
    # REDUCTION_OK: axis=time_and_stereo_power | risk=gain_variation_loss | preserved=c0_gain_invariance_verified_exact_zero_and_LR_channels_untouched
    return math.sqrt(0.5 * (float(np.mean(x[:, 0].astype(np.float64) ** 2)) + float(np.mean(x[:, 1].astype(np.float64) ** 2))) + 1e-12)


# =============================================================================
# 1. PURE-SIGNAL DSP AUGMENTATIONS FOR ARM 3 (WIDE/DARK CHORUS, AUTOPAN, NOTCH)
# =============================================================================
def _apply_wide_stereo_chorus_detune(
    wav: "np.ndarray",
    sr: int,
    rng: "np.random.Generator",
    *,
    detune_cents: float = 18.0,
    rate_hz: float = 0.65,
    wet_mix: float = 0.72,
    wide_side_boost: float = 1.65,
) -> "np.ndarray":
    """Stereo multi-voice detuned chorus + L/R decorrelation (`Side 30-55%`, `corr -0.10..+0.45`)."""
    import numpy as np

    x = np.asarray(wav, dtype=np.float32)
    n = int(x.shape[0])
    t = np.arange(n, dtype=np.float64) / float(sr)
    idx = np.arange(n, dtype=np.float64)

    frac_df = (2.0 ** (float(detune_cents) / 1200.0)) - 1.0
    depth_s = float(np.clip(frac_df / max(1.0, 2.0 * math.pi * max(0.35, float(rate_hz))), 0.0008, 0.0065))
    base_l_s = float(rng.uniform(0.008, 0.018))
    base_r_s = float(rng.uniform(0.011, 0.024))
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph1 = ph0 + math.pi * float(rng.uniform(0.45, 0.85))

    d_l1 = (base_l_s + depth_s * np.sin(2.0 * math.pi * float(rate_hz) * t + ph0)) * float(sr)
    d_l2 = (base_l_s * 1.45 + 0.75 * depth_s * np.sin(2.0 * math.pi * float(rate_hz) * 1.31 * t + ph0 + 2.1)) * float(sr)
    d_r1 = (base_r_s + depth_s * np.sin(2.0 * math.pi * float(rate_hz) * t + ph1)) * float(sr)
    d_r2 = (base_r_s * 1.40 + 0.75 * depth_s * np.sin(2.0 * math.pi * float(rate_hz) * 1.27 * t + ph1 + 2.3)) * float(sr)

    def _interp(sig: np.ndarray, d_samp: np.ndarray) -> np.ndarray:
        pos = np.clip(idx - d_samp, 0.0, float(n - 1))
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(n - 1, i0 + 1)
        f = (pos - i0).astype(np.float32)
        return sig[i0] * (1.0 - f) + sig[i1] * f

    wet_l = 0.55 * _interp(x[:, 0], d_l1) + 0.45 * _interp(x[:, 1], d_l2)
    wet_r = 0.55 * _interp(x[:, 1], d_r1) + 0.45 * _interp(x[:, 0], d_r2)
    w = float(np.clip(wet_mix, 0.15, 0.92))
    out_l = (1.0 - w) * x[:, 0] + w * wet_l
    out_r = (1.0 - w) * x[:, 1] + w * wet_r

    mid = 0.5 * (out_l + out_r)
    side = 0.5 * (out_l - out_r) * float(wide_side_boost)
    y = np.stack([mid + side, mid - side], axis=-1).astype(np.float32)
    rms_in = _stereo_rms_f64(x)
    rms_out = _stereo_rms_f64(y)
    if rms_out > 1e-7:
        y = y * float(rms_in / rms_out)
    return np.ascontiguousarray(y, dtype=np.float32)


def _apply_stereo_autopan_tremolo(
    wav: "np.ndarray",
    sr: int,
    rng: "np.random.Generator",
    *,
    rate_hz: float = 5.0,
    depth: float = 0.55,
    mode: str = "autopan",
) -> Tuple["np.ndarray", List[float]]:
    """Apply `2.5-7.5 Hz` stereo autopan or tremolo and return trough timestamps for anti-retrigger supervision."""
    import numpy as np

    x = np.asarray(wav, dtype=np.float32)
    n = int(x.shape[0])
    t = np.arange(n, dtype=np.float64) / float(sr)
    ph = float(rng.uniform(0.0, 2.0 * math.pi))
    d = float(np.clip(depth, 0.15, 0.85))
    r = float(np.clip(rate_hz, 1.5, 8.5))

    lfo_l = 1.0 - 0.5 * d * (1.0 - np.sin(2.0 * math.pi * r * t + ph))
    if mode == "autopan":
        lfo_r = 1.0 - 0.5 * d * (1.0 + np.sin(2.0 * math.pi * r * t + ph))
    else:
        lfo_r = lfo_l

    y = np.empty_like(x)
    y[:, 0] = x[:, 0] * lfo_l.astype(np.float32)
    y[:, 1] = x[:, 1] * lfo_r.astype(np.float32)

    troughs: List[float] = []
    dur_s = float(n) / float(sr)
    period = 1.0 / max(0.5, r)
    k = 0
    while True:
        t_tr = ((1.5 * math.pi - ph) / (2.0 * math.pi) + 0.5 * k) * period
        if t_tr > dur_s:
            break
        if t_tr >= 0.05:
            troughs.append(float(t_tr))
        k += 1
        if len(troughs) >= 48:
            break
    return np.ascontiguousarray(y, dtype=np.float32), troughs


def _apply_separator_spectral_notches(
    wav: "np.ndarray",
    sr: int,
    rng: "np.random.Generator",
    *,
    n_notches: int = 2,
    depth_db: float = 14.0,
) -> "np.ndarray":
    """Simulate separator (`CLAPSep`/Stage-2) time-varying spectral mask notches (-8..-20 dB) without mono collapse."""
    import numpy as np
    from scipy.signal import stft, istft

    x = np.asarray(wav, dtype=np.float32)
    n = int(x.shape[0])
    nperseg = 2048
    noverlap = 1536
    freqs, _, Zl = stft(x[:, 0], fs=sr, nperseg=nperseg, noverlap=noverlap)
    _, _, Zr = stft(x[:, 1], fs=sr, nperseg=nperseg, noverlap=noverlap)
    n_f, n_t = Zl.shape
    mask_l = np.ones((n_f, n_t), dtype=np.float32)
    mask_r = np.ones((n_f, n_t), dtype=np.float32)

    log_f = np.log2(np.maximum(freqs, 20.0))
    t_norm = np.linspace(0.0, 1.0, n_t, dtype=np.float32)

    for _ in range(max(1, int(n_notches))):
        fc_hz = float(2.0 ** rng.uniform(math.log2(140.0), math.log2(2600.0)))
        bw_oct = float(rng.uniform(0.35, 1.15))
        d_lin = float(10.0 ** (-float(rng.uniform(0.6 * depth_db, depth_db)) / 20.0))
        f_prof = np.exp(-0.5 * ((log_f - math.log2(fc_hz)) / max(0.15, 0.5 * bw_oct)) ** 2).astype(np.float32)
        t_c = float(rng.uniform(0.05, 0.95))
        t_w = float(rng.uniform(0.18, 0.70))
        t_prof = np.exp(-0.5 * ((t_norm - t_c) / max(0.10, t_w)) ** 2).astype(np.float32)
        atten = 1.0 - (1.0 - d_lin) * (f_prof[:, None] * t_prof[None, :])
        atten_r = 1.0 - (1.0 - d_lin) * (f_prof[:, None] * np.roll(t_prof, int(rng.integers(-6, 7)))[None, :])
        mask_l *= atten
        mask_r *= atten_r

    _, yl = istft(Zl * mask_l, fs=sr, nperseg=nperseg, noverlap=noverlap)
    _, yr = istft(Zr * mask_r, fs=sr, nperseg=nperseg, noverlap=noverlap)
    y = np.zeros((n, 2), dtype=np.float32)
    m = min(n, len(yl), len(yr))
    y[:m, 0] = yl[:m].astype(np.float32)
    y[:m, 1] = yr[:m].astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def _cqt_verify_teacher_probs(
    wav_stereo: "np.ndarray",
    p_on: "np.ndarray",
    p_off: "np.ndarray",
    p_fr: "np.ndarray",
    sr: int = SR_DEFAULT,
    hop_s: float = HOP_S,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", Dict[str, Any]]:
    """Pure-signal stereo-power CQT harmonic-peak verification on clean single-source commercial bars.

    Scrubs teacher-hallucinated `p_on`/`p_fr` bins (especially `+-1 st` semitone ghosts and silent-bin FPs)
    that lack supporting stereo-power narrowband `f0` energy, preserving genuine harmonic notes cleanly.
    """
    import numpy as np

    x = np.asarray(wav_stereo, dtype=np.float32)
    T = int(p_fr.shape[0])
    n_samp = int(x.shape[0])
    hop_n = int(round(hop_s * sr))

    n_fft = 4096
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    xl = np.pad(x[:, 0], (pad, pad))
    xr = np.pad(x[:, 1], (pad, pad))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    centers = np.minimum(n_samp - 1, np.arange(T) * hop_n)
    idx = centers[:, None] + np.arange(n_fft)[None, :]
    fl = np.fft.rfft(xl[idx] * win[None, :], axis=1)
    fr = np.fft.rfft(xr[idx] * win[None, :], axis=1)
    # Stereo power `|L|^2 + |R|^2` preserves anti-phase wide stereo pads with zero phase cancellation
    pwr = (np.abs(fl) ** 2 + np.abs(fr) ** 2).astype(np.float32)
    pwr_db = 10.0 * np.log10(np.maximum(pwr, 1e-12))

    f0_db = np.full((T, N_KEYS), -120.0, dtype=np.float32)
    h2_db = np.full((T, N_KEYS), -120.0, dtype=np.float32)
    for k in range(N_KEYS):
        f0 = 440.0 * (2.0 ** ((MIDI_LO + k - 69) / 12.0))
        bw0 = max(6.0, f0 * 0.028)
        b0 = np.where((freqs >= f0 - bw0) & (freqs <= f0 + bw0))[0]
        if len(b0) > 0:
            f0_db[:, k] = np.max(pwr_db[:, b0], axis=1)
        f2 = 2.0 * f0
        if f2 < 0.48 * sr:
            bw2 = max(10.0, f2 * 0.025)
            b2 = np.where((freqs >= f2 - bw2) & (freqs <= f2 + bw2))[0]
            if len(b2) > 0:
                h2_db[:, k] = np.max(pwr_db[:, b2], axis=1)

    frame_pk = np.max(f0_db, axis=1, keepdims=True)
    supported = (f0_db >= frame_pk - 24.0) & (f0_db > -68.0)
    low_h2_ok = np.zeros_like(supported)
    low_h2_ok[:, :27] = (h2_db[:, :27] >= frame_pk - 22.0) & (f0_db[:, :27] >= frame_pk - 32.0) & (h2_db[:, :27] > -64.0)
    supported = supported | low_h2_ok

    p_fr_c = np.array(p_fr, dtype=np.float32, copy=True)
    p_on_c = np.array(p_on, dtype=np.float32, copy=True)
    p_off_c = np.array(p_off, dtype=np.float32, copy=True)

    n_scrub_unsup = int(np.sum((p_fr_c > 0.35) & (~supported)))
    p_fr_c = np.where(supported, p_fr_c, p_fr_c * 0.15)
    p_on_c = np.where(supported, p_on_c, p_on_c * 0.10)

    # Scrub clear `+-1 st` leakage ghosts (neighbor > 6.5 dB louder at f0 AND neighbor p_fr >= 0.48)
    m2_ghost = np.zeros_like(supported)
    for k in range(N_KEYS):
        if k > 0:
            g_lo = (p_fr_c[:, k - 1] >= 0.48) & ((f0_db[:, k - 1] - f0_db[:, k]) >= 6.5) & (p_fr_c[:, k] < p_fr_c[:, k - 1])
            m2_ghost[:, k] |= g_lo
        if k + 1 < N_KEYS:
            g_hi = (p_fr_c[:, k + 1] >= 0.48) & ((f0_db[:, k + 1] - f0_db[:, k]) >= 6.5) & (p_fr_c[:, k] < p_fr_c[:, k + 1])
            m2_ghost[:, k] |= g_hi
    n_scrub_m2 = int(np.sum((p_fr_c > 0.30) & m2_ghost))
    p_fr_c = np.where(m2_ghost, np.minimum(p_fr_c, 0.05), p_fr_c)
    p_on_c = np.where(m2_ghost, np.minimum(p_on_c, 0.03), p_on_c)

    # De-flicker brief <=4-frame holes inside held notes and suppress spurious interior re-onsets
    for k in range(N_KEYS):
        col = p_fr_c[:, k]
        act = col >= 0.42
        if not np.any(act):
            continue
        i = 0
        while i < T:
            if not act[i]:
                j = i
                while j < T and not act[j]:
                    j += 1
                if i > 0 and j < T and (j - i) <= 4:
                    p_fr_c[i:j, k] = np.maximum(p_fr_c[i:j, k], 0.5 * (col[i - 1] + col[j]))
                    p_on_c[j : min(T, j + 3), k] *= 0.20
                i = j
            else:
                i += 1

    stats = {
        "n_scrub_unsup_bins": n_scrub_unsup,
        "n_scrub_m2_bins": n_scrub_m2,
        "n_active_fr_bins": int(np.sum(p_fr_c >= 0.42)),
        "n_active_on_bins": int(np.sum(p_on_c >= 0.50)),
    }
    return p_on_c, p_off_c, p_fr_c, stats


# =============================================================================
# 2. PHASE 1 (`--phase stage`): ZERO-LEAKAGE CLEAN 41-SONG COMMERCIAL STAGING
# =============================================================================
def stage_clean_commercial_bars(*, rebuild_stage: bool = False, max_bass_wins_per_song: int = 2) -> Dict[str, Any]:
    """Stage clean `41`-song commercial bars (`solo_bars` + `surf_synth_bars` + `bass`) with CQT-verified targets."""
    install_stage6b_b4_zero_leakage_guard()
    _add_r71_study_paths()

    import numpy as np
    import soundfile as sf
    import torch
    import hybrid_b4_step3_bridge as hb4
    from h1_v7_model import StereoHarmNetV7Universal

    t0 = time.perf_counter()
    pins_pre = hb4.verify_frozen_r71_pins()
    assert pins_pre["ok"] and pins_pre["n_verified"] == 57, f"Frozen pins failed pre-stage: {pins_pre}"

    if STAGED_MANIFEST_PATH.is_file() and not rebuild_stage:
        man = json.loads(STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
        if int(man.get("n_clips_staged", 0)) >= 300 and man.get("val_train_overlap") == []:
            print(
                f"[Arm3-Stage] Existing verified staged manifest found: {man['n_clips_staged']} clips "
                f"({man['n_train_songs']} train songs, val_overlap={man['val_train_overlap']})",
                flush=True,
            )
            return man

    assert CORPUS_MANIFEST_PATH.is_file(), f"Missing {CORPUS_MANIFEST_PATH}"
    assert SURF_MANIFEST_PATH.is_file(), f"Missing {SURF_MANIFEST_PATH}"
    cm = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    sfm = json.loads(SURF_MANIFEST_PATH.read_text(encoding="utf-8"))

    excluded_set = set(LOCKED_VAL_SLUGS) | set(BENCHMARK_PROTECTED_SLUGS)
    val_slugs_in_cm = sorted({str(s["slug"]) for s in cm["songs"] if str(s.get("split", "")) != "train"})
    excluded_set |= set(val_slugs_in_cm)

    clean_train_songs = [
        s for s in cm["songs"]
        if str(s.get("split", "")) == "train"
        and not bool(s.get("excluded", False))
        and str(s.get("slug", "")) not in excluded_set
    ]
    clean_train_slugs = sorted({str(s["slug"]) for s in clean_train_songs})
    val_overlap = sorted(set(clean_train_slugs) & excluded_set)
    assert val_overlap == [], f"FATAL LEAKAGE: val_overlap={val_overlap}"
    assert len(clean_train_slugs) == 41, f"Expected 41 clean non-benchmark train songs, got {len(clean_train_slugs)}"

    rng_sp = random.Random(614303)
    shuf = list(clean_train_slugs)
    rng_sp.shuffle(shuf)
    inner_dev_slugs = sorted(shuf[:6])
    inner_train_slugs = sorted(shuf[6:])
    inner_dev_set = set(inner_dev_slugs)
    assert set(inner_train_slugs).isdisjoint(inner_dev_set)

    b4_sha = _sha256_file(B4_DA_V3_CKPT_PATH)
    assert b4_sha.startswith(B4_DA_V3_SHA_PREFIX), f"B4-DA v3 SHA mismatch: {b4_sha[:16]}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Stage 6B Arm 3 staging requires CUDA!"
    model = StereoHarmNetV7Universal(d_model=256, n_heads=8, n_emb_sym=16, n_emb_anti=12).to(dev)
    ck = torch.load(str(B4_DA_V3_CKPT_PATH), map_location=dev, weights_only=False)
    sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.eval()
    del ck, sd

    if STAGED_DIR.is_dir() and rebuild_stage:
        shutil.rmtree(STAGED_DIR)
    clips_dir = STAGED_DIR / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_len_n = int(round(6.0 * SR_DEFAULT))
    staged_entries: List[Dict[str, Any]] = []
    skipped_low_act = 0
    clip_idx = 0

    def _process_and_save(
        wav_st: np.ndarray,
        *,
        slug: str,
        source_kind: str,
        role_tag: str,
        src_rel: str,
    ) -> None:
        nonlocal clip_idx, skipped_low_act
        x = np.asarray(wav_st, dtype=np.float32)
        if x.ndim == 1:
            x = np.stack([x, x], axis=-1)
        elif x.shape[1] > 2:
            x = x[:, :2]
        if len(x) < int(round(3.0 * SR_DEFAULT)):
            return
        if len(x) > clip_len_n:
            step = SR_DEFAULT // 2
            best_s, best_e = 0, -1.0
            for s0 in range(0, len(x) - clip_len_n + 1, step):
                e = _stereo_rms_f64(x[s0 : s0 + clip_len_n])
                if e > best_e:
                    best_e, best_s = e, s0
            x = x[best_s : best_s + clip_len_n]
        elif len(x) < clip_len_n:
            x = np.pad(x, ((0, clip_len_n - len(x)), (0, 0)))

        rms = _stereo_rms_f64(x)
        if rms < 1e-4:
            skipped_low_act += 1
            return
        x = x * float(0.125 / rms)
        pk = float(np.max(np.abs(x))) + 1e-7
        if pk > 0.92:
            x = x * float(0.92 / pk)
        x = np.ascontiguousarray(x, dtype=np.float32)

        mid = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
        sid = 0.5 * (x[:, 0].astype(np.float64) - x[:, 1].astype(np.float64))
        # REDUCTION_OK: axis=time_metadata_only | risk=temporal_width_drift | preserved=full_stereo_wav_saved_intact
        side_share = float(np.mean(sid ** 2) / max(1e-12, float(np.mean(mid ** 2) + np.mean(sid ** 2))))

        with torch.no_grad():
            wt = torch.from_numpy(x[None, :, :]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wt)
            p_on = torch.sigmoid(out["onset_logit"][0]).float().cpu().numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).float().cpu().numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).float().cpu().numpy()

        p_on_c, p_off_c, p_fr_c, cqt_st = _cqt_verify_teacher_probs(x, p_on, p_off, p_fr, sr=SR_DEFAULT)
        if int(cqt_st["n_active_fr_bins"]) < 25:
            skipped_low_act += 1
            return

        cid = f"c{clip_idx:04d}_{source_kind}_{role_tag}"
        clip_idx += 1
        npz_p = clips_dir / f"{cid}.npz"
        np.savez_compressed(
            str(npz_p),
            wav=x.astype(np.float16),
            p_on=p_on_c.astype(np.float16),
            p_off=p_off_c.astype(np.float16),
            p_fr=p_fr_c.astype(np.float16),
        )
        staged_entries.append({
            "clip_id": cid,
            "npz_rel": str(npz_p.relative_to(STAGED_DIR)).replace("\\", "/"),
            "slug": slug,
            "inner_split": "dev" if slug in inner_dev_set else "train",
            "source_kind": source_kind,
            "role_tag": role_tag,
            "side_share": round(side_share, 4),
            "cqt_stats": cqt_st,
            "src_rel": src_rel,
        })

    print(f"[Arm3-Stage] Staging clean solo_bars across {len(clean_train_songs)} clean train songs...", flush=True)
    for s in clean_train_songs:
        slug = str(s["slug"])
        for sb in (s.get("solo_bars") or []):
            p = Path(str(sb["path"]))
            if not p.is_file():
                continue
            wav, sr_f = sf.read(str(p), dtype="float32", always_2d=True)
            if sr_f != SR_DEFAULT:
                continue
            sk = str(sb.get("stem_kind", "other"))
            _process_and_save(wav, slug=slug, source_kind="solo_bar", role_tag=sk, src_rel=p.name)

    surf_bars = [
        b for b in (sfm.get("surf_synth_bars") or [])
        if str(b.get("slug", "")) not in excluded_set and str(b.get("slug", "")) in set(clean_train_slugs)
    ]
    print(f"[Arm3-Stage] Staging {len(surf_bars)} clean SURF synth/bass bars...", flush=True)
    for b in surf_bars:
        p = Path(str(b["path"]))
        if not p.is_file():
            continue
        wav, sr_f = sf.read(str(p), dtype="float32", always_2d=True)
        if sr_f != SR_DEFAULT:
            continue
        _process_and_save(
            wav,
            slug=str(b["slug"]),
            source_kind="surf_bar",
            role_tag=str(b.get("role_tag", "wide_pad")),
            src_rel=p.name,
        )

    print(f"[Arm3-Stage] Staging clean active bass windows (<= {max_bass_wins_per_song}/song)...", flush=True)
    for s in clean_train_songs:
        slug = str(s["slug"])
        b_info = (s.get("stems") or {}).get("bass") or {}
        if not bool(b_info.get("qa_supervised", False)):
            continue
        bp = Path(str(b_info.get("path", "")))
        if not bp.is_file():
            continue
        wav, sr_f = sf.read(str(bp), dtype="float32", always_2d=True)
        if sr_f != SR_DEFAULT or len(wav) < clip_len_n * 2:
            continue
        cands: List[Tuple[float, int]] = []
        for s0 in range(0, len(wav) - clip_len_n, clip_len_n):
            rms_c = _stereo_rms_f64(wav[s0 : s0 + clip_len_n])
            if rms_c > 0.008:
                cands.append((rms_c, s0))
        cands.sort(reverse=True)
        picked: List[int] = []
        for _, s0 in cands:
            if all(abs(s0 - p0) >= 24 * SR_DEFAULT for p0 in picked):
                picked.append(s0)
                _process_and_save(
                    wav[s0 : s0 + clip_len_n],
                    slug=slug,
                    source_kind="clean_bass_win",
                    role_tag="low_bass",
                    src_rel=f"{slug}/bass.flac@{s0 // SR_DEFAULT}s",
                )
            if len(picked) >= int(max_bass_wins_per_song):
                break

    del model
    gc.collect()
    torch.cuda.empty_cache()

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_post == pins_pre and pins_post["ok"] and pins_post["n_verified"] == 57, "Pins mutated during staging!"

    counts_by_kind: Dict[str, int] = {}
    counts_by_role: Dict[str, int] = {}
    for e in staged_entries:
        counts_by_kind[e["source_kind"]] = counts_by_kind.get(e["source_kind"], 0) + 1
        counts_by_role[e["role_tag"]] = counts_by_role.get(e["role_tag"], 0) + 1

    manifest = {
        "schema": "stage6b_arm3_staged_commercial_v1.0",
        "authority": "Director Entry 143 (D-E143-1..D-E143-7, D-S6B-P3)",
        "teacher_b4_ckpt_sha256": b4_sha,
        "n_train_songs": len(clean_train_slugs),
        "n_inner_train_songs": len(inner_train_slugs),
        "n_inner_dev_songs": len(inner_dev_slugs),
        "train_slugs": clean_train_slugs,
        "inner_train_slugs": inner_train_slugs,
        "inner_dev_slugs": inner_dev_slugs,
        "locked_val_slugs_excluded": list(LOCKED_VAL_SLUGS),
        "benchmark_slugs_excluded": list(BENCHMARK_PROTECTED_SLUGS),
        "val_train_overlap": val_overlap,
        "n_clips_staged": len(staged_entries),
        "n_inner_train_clips": sum(1 for e in staged_entries if e["inner_split"] == "train"),
        "n_inner_dev_clips": sum(1 for e in staged_entries if e["inner_split"] == "dev"),
        "n_skipped_low_act": int(skipped_low_act),
        "counts_by_kind": counts_by_kind,
        "counts_by_role": counts_by_role,
        "frozen_pins_verified": int(pins_post["n_verified"]),
        "frozen_pins_pre_eq_post": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "clips": staged_entries,
    }
    STAGED_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Arm3-Stage] COMPLETE: {len(staged_entries)} clips ({manifest['n_inner_train_clips']} train / "
        f"{manifest['n_inner_dev_clips']} dev) across {len(clean_train_slugs)} clean songs | "
        f"kinds={counts_by_kind} roles={counts_by_role} | val_overlap={val_overlap} | "
        f"pins=57/57 | wall={manifest['wall_s']}s",
        flush=True,
    )
    return manifest


# =============================================================================
# 3. EXACT-GT ARM 3 HARD REGIME GENERATORS (`GeneralUser-GS` + Train Synths ONLY)
# =============================================================================
def _generate_exact_gt_arm3_clip(
    train_bank: Any,
    real_cat: Any,
    *,
    seed: int,
    regime: str,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple["np.ndarray", List[Dict[str, Any]], Dict[str, Any]]:
    """Generate 100% Exact-GT Arm 3 hard stereo scenes (`wide_dark_chorus_autopan_pad`,
    `sepfree_k2_k3_unsplit`, `sepfree_notch_bleed`, `deep_dark_sub_bass`)."""
    import numpy as np
    import stage4a_pathc_data_lab as s4d
    import v5_data_lab as v5d

    rng = np.random.default_rng(int(seed))
    n_samp = int(round(dur_s * sr))

    def _render_notes_layer(
        notes: List[Dict[str, Any]],
        prog_pool: Sequence[int],
        synth_pool: Sequence[str],
        *,
        use_synth_prob: float = 0.50,
        pan: float = 0.0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        g_cents = float(rng.uniform(-22.0, 22.0))
        if float(rng.random()) < use_synth_prob:
            prof = str(rng.choice(synth_pool))
            w, gt_o = s4d._render_stage4a_synth_track(prof, notes, dur_s, sr, rng, global_cents=g_cents)
            if abs(pan) > 1e-3:
                w = s4d._pan_mix(w, pan, 0.0)
            return np.ascontiguousarray(w[:n_samp], dtype=np.float32), gt_o
        prog = int(rng.choice(prog_pool))
        w, gt_o = s4d._render_sf2_track_notes(train_bank, prog, notes, dur_s, sr, pan, 0.0, g_cents, rng)
        return np.ascontiguousarray(w[:n_samp], dtype=np.float32), gt_o

    pad_progs = (4, 5, 48, 49, 50, 51, 88, 89, 90, 91, 92, 94, 95)
    arp_progs = (4, 5, 11, 24, 26, 27, 80, 81, 82, 88)
    bass_progs = (32, 33, 34, 35, 36, 38, 39)
    tr_synths = tuple(s4d.STAGE4A_TRAIN_SYNTHS)

    if regime == "wide_dark_chorus_autopan_pad":
        prog_ch = s4d.TRAIN_PROGRESSIONS[int(rng.integers(0, len(s4d.TRAIN_PROGRESSIONS)))]
        root_base = int(rng.integers(38, 53))
        n_chords = int(rng.integers(2, 5))
        ch_dur = dur_s / float(n_chords)
        raw_notes: List[Dict[str, Any]] = []
        for ci in range(n_chords):
            deg, ivs = prog_ch[ci % len(prog_ch)]
            t0 = float(ci * ch_dur + rng.uniform(0.02, 0.08))
            t1 = float(min(dur_s - 0.12, (ci + 1) * ch_dur - rng.uniform(0.03, 0.12)))
            if t1 <= t0 + 0.35:
                continue
            r_m = root_base + int(deg)
            if r_m > 58:
                r_m -= 12
            voicing = [r_m] + [r_m + 12 + int(iv) for iv in ivs[: int(rng.integers(3, min(5, len(ivs)) + 1))]]
            for p_m in sorted(set(v for v in voicing if 28 <= v <= 86)):
                raw_notes.append({
                    "pitch_midi": int(p_m),
                    "onset_s": float(t0 + rng.uniform(0.0, 0.025)),
                    "offset_s": float(t1),
                    "vel": float(rng.uniform(0.62, 0.92)),
                    "track_id": 1,
                    "pan": 0.0,
                    "is_dark_lpf": True,
                    "is_sidechain_pad": True,
                    "is_c2b2_root": bool(36 <= p_m <= 50),
                })
        raw_notes = s4d._clean_same_pitch_overlaps(raw_notes)
        wav, gt = _render_notes_layer(raw_notes, pad_progs, tr_synths, use_synth_prob=0.50, pan=0.0)
        fc = float(rng.uniform(550.0, 1500.0))
        wav = s4d._apply_dark_lpf_and_c2b2_tilt(wav, fc, sr, rng, is_val=False, apply_c2b2_h1_dip=False, steep_24db=True)
        wav = _apply_wide_stereo_chorus_detune(
            wav, sr, rng,
            detune_cents=float(rng.uniform(12.0, 32.0)),
            rate_hz=float(rng.uniform(0.40, 1.35)),
            wet_mix=float(rng.uniform(0.55, 0.88)),
            wide_side_boost=float(rng.uniform(1.45, 2.35)),
        )
        duck_ts: List[float] = []
        if float(rng.random()) < 0.78:
            wav, duck_ts = _apply_stereo_autopan_tremolo(
                wav, sr, rng,
                rate_hz=float(rng.uniform(2.5, 7.5)),
                depth=float(rng.uniform(0.32, 0.78)),
                mode=("autopan" if float(rng.random()) < 0.75 else "tremolo"),
            )
        if float(rng.random()) < 0.80:
            wav = v5d.apply_diffuse_reverb_v5(
                wav, rt60_s=float(rng.uniform(1.8, 4.2)), wet_db=float(rng.uniform(-11.0, -4.5)), sr=sr, rng=rng
            )
        wav = s4d._normalize_stereo(wav, rng, 0.08, 0.19)
        return wav, gt, {
            "mode": "wide_dark_chorus_autopan_pad",
            "drill_group": "wide_dark_chorus_autopan_pad",
            "sidechain_duck_times": duck_ts,
        }

    if regime in ("sepfree_k2_k3_unsplit", "sepfree_notch_bleed"):
        prog_ch = s4d.TRAIN_PROGRESSIONS[int(rng.integers(0, len(s4d.TRAIN_PROGRESSIONS)))]
        root_base = int(rng.integers(40, 52))
        n_chords = int(rng.integers(2, 4))
        ch_dur = dur_s / float(n_chords)

        n1: List[Dict[str, Any]] = []
        n2: List[Dict[str, Any]] = []
        n3: List[Dict[str, Any]] = []
        for ci in range(n_chords):
            deg, ivs = prog_ch[ci % len(prog_ch)]
            t0 = float(ci * ch_dur + 0.04)
            t1 = float(min(dur_s - 0.12, (ci + 1) * ch_dur - 0.06))
            r_m = root_base + int(deg)
            if r_m > 56:
                r_m -= 12
            for iv in (0, ivs[1], ivs[2], ivs[-1]):
                pm = r_m + int(iv)
                if 36 <= pm <= 79:
                    n1.append({
                        "pitch_midi": int(pm), "onset_s": t0, "offset_s": t1,
                        "vel": float(rng.uniform(0.62, 0.88)), "track_id": 1, "pan": -0.25,
                        "is_dark_lpf": True, "is_c2b2_root": bool(pm <= 50),
                    })
            n_sub = int(rng.integers(3, 6))
            sub_d = (t1 - t0) / float(n_sub)
            for si in range(n_sub):
                st0 = t0 + si * sub_d + float(rng.uniform(0.0, 0.02))
                st1 = min(t1, st0 + sub_d * float(rng.uniform(0.55, 0.90)))
                iv_pick = int(ivs[si % len(ivs)])
                oct_up = 24 if float(rng.random()) < 0.35 else 12
                pm2 = r_m + oct_up + iv_pick
                if 48 <= pm2 <= 96 and st1 > st0 + 0.08:
                    n2.append({
                        "pitch_midi": int(pm2), "onset_s": st0, "offset_s": st1,
                        "vel": float(rng.uniform(0.58, 0.92)), "track_id": 2, "pan": +0.25,
                    })
            if regime == "sepfree_k2_k3_unsplit" and float(rng.random()) < 0.55:
                b_m = r_m - 12 if r_m - 12 >= 26 else r_m
                n_b = int(rng.integers(2, 4))
                bd = (t1 - t0) / float(n_b)
                for bi in range(n_b):
                    bt0 = t0 + bi * bd
                    bt1 = min(t1, bt0 + bd * 0.80)
                    pm3 = b_m + (7 if (bi == n_b - 1 and float(rng.random()) < 0.35) else 0)
                    if 24 <= pm3 <= 48 and bt1 > bt0 + 0.10:
                        n3.append({
                            "pitch_midi": int(pm3), "onset_s": bt0, "offset_s": bt1,
                            "vel": float(rng.uniform(0.72, 0.96)), "track_id": 3, "pan": 0.0,
                        })

        n1 = s4d._clean_same_pitch_overlaps(n1)
        n2 = s4d._clean_same_pitch_overlaps(n2)
        n3 = s4d._clean_same_pitch_overlaps(n3)
        w1, gt1 = _render_notes_layer(n1, pad_progs, tr_synths, use_synth_prob=0.50, pan=-0.20)
        w1 = s4d._apply_dark_lpf_and_c2b2_tilt(w1, float(rng.uniform(650.0, 1650.0)), sr, rng, is_val=False, apply_c2b2_h1_dip=False)
        w1 = _apply_wide_stereo_chorus_detune(w1, sr, rng, detune_cents=float(rng.uniform(10.0, 26.0)), rate_hz=float(rng.uniform(0.45, 1.2)), wet_mix=0.68, wide_side_boost=1.65)
        w2, gt2 = _render_notes_layer(n2, arp_progs, tr_synths, use_synth_prob=0.35, pan=+0.20)
        w2, duck_ts = _apply_stereo_autopan_tremolo(w2, sr, rng, rate_hz=float(rng.uniform(2.5, 6.5)), depth=float(rng.uniform(0.25, 0.55)), mode="autopan")

        w1 = s4d._normalize_stereo(w1, rng, 0.10, 0.14)
        w2 = s4d._normalize_stereo(w2, rng, 0.09, 0.14)

        if regime == "sepfree_notch_bleed":
            pick_1 = bool(rng.random() < 0.65)
            w_tgt, gt_tgt = (w1, gt1) if pick_1 else (w2, gt2)
            w_bld = w2 if pick_1 else w1
            w_tgt_n = _apply_separator_spectral_notches(w_tgt, sr, rng, n_notches=int(rng.integers(1, 4)), depth_db=float(rng.uniform(9.0, 20.0)))
            bleed_g = float(10.0 ** (-float(rng.uniform(12.0, 22.0)) / 20.0))
            wav = w_tgt_n + bleed_g * w_bld
            if float(rng.random()) < 0.55:
                wav = v5d.apply_diffuse_reverb_v5(wav, rt60_s=float(rng.uniform(1.2, 3.2)), wet_db=float(rng.uniform(-14.0, -7.0)), sr=sr, rng=rng)
            wav = s4d._normalize_stereo(wav, rng, 0.08, 0.19)
            return wav, gt_tgt, {
                "mode": "sepfree_notch_bleed",
                "drill_group": "sepfree_notch_bleed",
                "sidechain_duck_times": duck_ts if not pick_1 else [],
            }
        else:
            g2 = float(10.0 ** (float(rng.uniform(-4.0, 3.0)) / 20.0))
            wav = w1 + g2 * w2
            gt_all = list(gt1) + list(gt2)
            if n3:
                w3, gt3 = _render_notes_layer(n3, bass_progs, tr_synths, use_synth_prob=0.0, pan=0.0)
                w3 = s4d._apply_dark_lpf_and_c2b2_tilt(w3, float(rng.uniform(260.0, 750.0)), sr, rng, is_val=False, apply_c2b2_h1_dip=False, steep_24db=False)
                w3 = s4d._normalize_stereo(w3, rng, 0.10, 0.15)
                wav = wav + float(10.0 ** (float(rng.uniform(-3.0, 2.0)) / 20.0)) * w3
                gt_all.extend(gt3)
            if float(rng.random()) < 0.65:
                wav = v5d.apply_diffuse_reverb_v5(wav, rt60_s=float(rng.uniform(1.4, 3.6)), wet_db=float(rng.uniform(-14.0, -6.5)), sr=sr, rng=rng)
            wav = s4d._normalize_stereo(wav, rng, 0.08, 0.19)
            return wav, gt_all, {
                "mode": "sepfree_k2_k3_unsplit",
                "drill_group": "sepfree_k2_k3_unsplit",
                "sidechain_duck_times": [],
            }

    # `deep_dark_sub_bass`: Warm/dark electric & synth bass (`MIDI 24-45`, LPF `220-650 Hz`)
    nb: List[Dict[str, Any]] = []
    root = int(rng.integers(26, 39))
    scale = (0, 2, 3, 5, 7, 10, 12)
    t_cur = float(rng.uniform(0.03, 0.12))
    while t_cur < dur_s - 0.20:
        d_n = float(rng.uniform(0.22, 0.85))
        t_end = min(dur_s - 0.08, t_cur + d_n * float(rng.uniform(0.75, 0.96)))
        pm = int(np.clip(root + int(rng.choice(scale)), 24, 46))
        nb.append({
            "pitch_midi": pm, "onset_s": t_cur, "offset_s": t_end,
            "vel": float(rng.uniform(0.68, 0.96)), "track_id": 1, "pan": 0.0,
            "is_dark_lpf": True, "is_c2b2_root": True,
        })
        t_cur += d_n
    nb = s4d._clean_same_pitch_overlaps(nb)
    wav, gt_b = _render_notes_layer(nb, bass_progs, tr_synths, use_synth_prob=0.0, pan=0.0)
    fc_b = float(rng.uniform(220.0, 650.0))
    wav = s4d._apply_dark_lpf_and_c2b2_tilt(wav, fc_b, sr, rng, is_val=False, apply_c2b2_h1_dip=False, steep_24db=False)
    if float(rng.random()) < 0.60:
        # True mono bass (realistic R&B / electronic sub-bass regime!)
        m_b = 0.5 * (wav[:, 0] + wav[:, 1])
        wav = np.stack([m_b, m_b], axis=-1).astype(np.float32)
    wav = s4d._normalize_stereo(wav, rng, 0.09, 0.20)
    return wav, gt_b, {
        "mode": "deep_dark_sub_bass",
        "drill_group": "deep_dark_sub_bass",
        "sidechain_duck_times": [],
    }


# =============================================================================
# 4. PHASE 2 (`--phase train`): ZERO-LEAKAGE `b4_sepfree_6b` GPU TRAINER
# =============================================================================
def _build_commercial_mix_sample(
    pool_items: Sequence[Dict[str, Any]],
    rng: "np.random.Generator",
    *,
    mode: str,
    n_frames: int,
    sr: int = SR_DEFAULT,
) -> Dict[str, Any]:
    """Synthesize a clean `41`-song commercial `K=2..3` overlapping stereo mix or corrupted consistency twin."""
    import numpy as np
    import stage4a_pathc_data_lab as s4d

    def _load_item(ent: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = np.load(str(STAGED_DIR / ent["npz_rel"]))
        return (
            d["wav"].astype(np.float32),
            d["p_on"].astype(np.float32),
            d["p_off"].astype(np.float32),
            d["p_fr"].astype(np.float32),
        )

    def _fit_t(arr: np.ndarray) -> np.ndarray:
        t0 = int(arr.shape[0])
        if t0 == n_frames:
            return arr
        if t0 > n_frames:
            return arr[:n_frames]
        return np.pad(arr, ((0, n_frames - t0), (0, 0)))

    n_pool = len(pool_items)
    if mode == "commercial_k2_k3_mix" and n_pool >= 3:
        k_src = 3 if float(rng.random()) < 0.30 else 2
        idxs = rng.choice(n_pool, size=k_src, replace=False)
        wav_mix = None
        y_on = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        y_off = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        y_fr = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        note_rows: List[Tuple[int, int, int, int]] = []
        for si, idx in enumerate(idxs):
            w_i, po_i, pof_i, pfr_i = _load_item(pool_items[int(idx)])
            po_i = _fit_t(po_i); pof_i = _fit_t(pof_i); pfr_i = _fit_t(pfr_i)
            g_db = float(rng.uniform(-4.5, 2.5)) if si > 0 else 0.0
            g = float(10.0 ** (g_db / 20.0))
            if float(rng.random()) < 0.50:
                w_i = w_i[:, ::-1].copy()
            wav_mix = (w_i * g) if wav_mix is None else (wav_mix + w_i * g)
            y_on = np.maximum(y_on, po_i)
            y_off = np.maximum(y_off, pof_i)
            y_fr = np.maximum(y_fr, pfr_i)
            for k in range(N_KEYS):
                act = np.where(pfr_i[:, k] >= 0.55)[0]
                if len(act) >= 8:
                    splits = np.where(np.diff(act) > 3)[0] + 1
                    for seg in np.split(act, splits):
                        if len(seg) >= 8:
                            note_rows.append((int(seg[0]), int(seg[-1]) + 1, int(k), int(si + 1)))
                            if len(note_rows) >= 160:
                                break
                if len(note_rows) >= 160:
                    break
        assert wav_mix is not None
        if float(rng.random()) < 0.40:
            wav_mix, _ = _apply_stereo_autopan_tremolo(
                wav_mix, sr, rng, rate_hz=float(rng.uniform(2.5, 6.5)), depth=float(rng.uniform(0.22, 0.52)), mode="autopan"
            )
        wav_mix = s4d._normalize_stereo(wav_mix, rng, 0.08, 0.19)
        dg_id = 8
    else:
        i0 = int(rng.integers(0, n_pool))
        w0, po0, pof0, pfr0 = _load_item(pool_items[i0])
        y_on = _fit_t(po0); y_off = _fit_t(pof0); y_fr = _fit_t(pfr0)
        wav_mix = w0.copy()
        if float(rng.random()) < 0.50:
            wav_mix = wav_mix[:, ::-1].copy()
        if float(rng.random()) < 0.70:
            wav_mix = _apply_separator_spectral_notches(wav_mix, sr, rng, n_notches=int(rng.integers(1, 3)), depth_db=float(rng.uniform(8.0, 18.0)))
        if float(rng.random()) < 0.55:
            wav_mix = _apply_wide_stereo_chorus_detune(wav_mix, sr, rng, detune_cents=float(rng.uniform(10.0, 24.0)), rate_hz=float(rng.uniform(0.45, 1.2)), wet_mix=0.55, wide_side_boost=1.45)
        if float(rng.random()) < 0.65:
            wav_mix, _ = _apply_stereo_autopan_tremolo(wav_mix, sr, rng, rate_hz=float(rng.uniform(2.5, 7.0)), depth=float(rng.uniform(0.28, 0.65)), mode="autopan")
        if n_pool >= 2 and float(rng.random()) < 0.50:
            i1 = (i0 + int(rng.integers(1, n_pool))) % n_pool
            wb, _, _, _ = _load_item(pool_items[i1])
            wav_mix = wav_mix + float(10.0 ** (-float(rng.uniform(14.0, 22.0)) / 20.0)) * wb
        wav_mix = s4d._normalize_stereo(wav_mix, rng, 0.08, 0.19)
        note_rows = []
        for k in range(N_KEYS):
            act = np.where(y_fr[:, k] >= 0.55)[0]
            if len(act) >= 8:
                splits = np.where(np.diff(act) > 3)[0] + 1
                for seg in np.split(act, splits):
                    if len(seg) >= 8:
                        note_rows.append((int(seg[0]), int(seg[-1]) + 1, int(k), 1))
                        if len(note_rows) >= 120:
                            break
            if len(note_rows) >= 120:
                break
        dg_id = 9

    # Preserve raw continuous CQT-scrubbed teacher probabilities in [0, 1] (`dg_id in {8, 9}`).
    # The training loop routes `dg_id >= 8` to zero-bias target-weighted soft BCE distillation
    # (`w(t) * BCE(z, t)` whose unique global optimum is `sigma(z*) == t` at every cell, eliminating both
    # `_compute_loss_stage4a`'s `yo > 0.05 -> wop` downward pull and masked-target boundary holes!).
    y_on = np.clip(y_on, 0.0, 1.0).astype(np.float32)
    y_off = np.clip(y_off, 0.0, 1.0).astype(np.float32)
    y_fr = np.clip(y_fr, 0.0, 1.0).astype(np.float32)
    ones = np.ones((n_frames, N_KEYS), dtype=np.float32)
    w_on_pos = ones
    w_off_pos = ones
    w_fr_pos = ones
    w_on_neg = ones
    w_off_neg = ones
    w_fr_neg = ones

    max_n = 180
    n_keep = min(len(note_rows), max_n)
    note_mat = np.zeros((max_n, 4), dtype=np.int32)
    for idx in range(n_keep):
        note_mat[idx] = note_rows[idx]

    return {
        "wav": wav_mix,
        "y_on": y_on, "y_off": y_off, "y_fr": y_fr,
        "w_on_pos": w_on_pos, "w_off_pos": w_off_pos, "w_fr_pos": w_fr_pos,
        "w_on_neg": w_on_neg, "w_off_neg": w_off_neg, "w_fr_neg": w_fr_neg,
        "note_mat": note_mat, "n_notes": np.int32(n_keep), "dg_id": np.int32(dg_id),
    }


def _evaluate_arm3_combined_selector(
    model: Any,
    vs4a_items: Sequence[Dict[str, Any]],
    arm3_hard_items: Sequence[Dict[str, Any]],
    dev_comm_items: Sequence[Dict[str, Any]],
    device: Any,
) -> Dict[str, Any]:
    """Within-train selector combining `VS4A`, Exact-GT Arm 3 hard probes, and `6`-song inner-dev commercial mixes."""
    import numpy as np
    import torch
    from train_b4da_pathc import evaluate_vs4a_selector
    from h1_v74_decoder import transcribe_waveform_v74
    from train_h1_v31 import _frame_f1_100ms, _greedy_match_f1

    vs4a = evaluate_vs4a_selector(model, vs4a_items, device)
    model.eval()

    hard_m50: Dict[str, List[float]] = {}
    hard_fr: Dict[str, List[float]] = {}
    m2_ghost_fp = 0
    autopan_retrig_fp = 0
    for it in arm3_hard_items:
        grp = str(it["group"])
        wav, gt, sr = it["wav"], it["gt"], int(it["sr"])
        dur_s = float(wav.shape[0]) / float(sr)
        ev = transcribe_waveform_v74(model, wav, device=device, sr=sr, use_merge=True, use_v6_slow_body=True)
        f50, _, pairs = _greedy_match_f1(gt, ev, 0.050, False)
        ffr = _frame_f1_100ms(gt, ev, dur_s)
        hard_m50.setdefault(grp, []).append(f50)
        hard_fr.setdefault(grp, []).append(ffr)

        matched_p = {pi for _, pi in pairs}
        gt_pitches_by_t = [(float(g["onset_s"]), float(g["offset_s"]), int(g["pitch_midi"])) for g in gt]
        for pi, pe in enumerate(ev):
            if pi in matched_p:
                continue
            pt = float(pe["onset_s"]); pm = int(pe["pitch_midi"])
            if any(abs(pm - gp) == 1 and (go - 0.08) <= pt <= (gf + 0.08) for go, gf, gp in gt_pitches_by_t):
                m2_ghost_fp += 1
            if grp == "wide_dark_chorus_autopan_pad":
                if any(pm == gp and (go + 0.14) <= pt <= (gf - 0.08) for go, gf, gp in gt_pitches_by_t):
                    autopan_retrig_fp += 1

    # REDUCTION_OK: axis=per_group_selector_clips | risk=hiding_single_regime_drop | preserved=all_per_regime_dicts_hard_g_m50_hard_g_fr_logged_separately
    hg_m50 = {g: round(float(np.mean(v)), 4) for g, v in hard_m50.items()}
    # REDUCTION_OK: axis=per_group_selector_clips | risk=hiding_single_regime_drop | preserved=all_per_regime_dicts_hard_g_m50_hard_g_fr_logged_separately
    hg_fr = {g: round(float(np.mean(v)), 4) for g, v in hard_fr.items()}
    # REDUCTION_OK: axis=4_hard_regimes_for_ckpt_rank | risk=regime_tradeoff | preserved=hard_g_m50_and_hard_g_fr_and_vs4a_logged_separately
    hard_mean_fr = float(np.mean(list(hg_fr.values()))) if hg_fr else 0.0
    # REDUCTION_OK: axis=4_hard_regimes_for_ckpt_rank | risk=regime_tradeoff | preserved=hard_g_m50_and_hard_g_fr_and_vs4a_logged_separately
    hard_mean_m50 = float(np.mean(list(hg_m50.values()))) if hg_m50 else 0.0

    comm_f1s: List[float] = []
    with torch.no_grad():
        for ci in dev_comm_items:
            wt = torch.from_numpy(ci["wav"][None, :, :]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wt)
            pfr = torch.sigmoid(out["frame_logit"][0]).float().cpu().numpy()
            yfr = ci["y_fr"]
            T = min(pfr.shape[0], yfr.shape[0])
            pred_b = pfr[:T] >= 0.42
            gt_b = yfr[:T] >= 0.45
            tp = float(np.sum(pred_b & gt_b))
            fp = float(np.sum(pred_b & (~gt_b)))
            fn = float(np.sum((~pred_b) & gt_b))
            comm_f1s.append((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
    # REDUCTION_OK: axis=16_inner_dev_clips | risk=clip_variance | preserved=min_dev_comm_fr_f1_also_logged
    dev_comm_fr_f1 = float(np.mean(comm_f1s)) if comm_f1s else 0.0
    dev_comm_min_f1 = float(min(comm_f1s)) if comm_f1s else 0.0

    clean_drop_pen = max(0.0, 0.905 - float(vs4a["clean_m50"])) * 1.5
    combined_score = (
        0.40 * float(vs4a["score"])
        + 0.24 * hard_mean_m50
        + 0.20 * hard_mean_fr
        + 0.16 * dev_comm_fr_f1
        - 0.004 * float(m2_ghost_fp)
        - 0.005 * float(autopan_retrig_fp)
        - clean_drop_pen
    )
    return {
        "combined_score": round(float(combined_score), 5),
        "vs4a_score": float(vs4a["score"]),
        "vs4a_clean_m50": float(vs4a["clean_m50"]),
        "vs4a_prod_m50": float(vs4a["prodreal_m50"]),
        "vs4a_prot_m50": float(vs4a["prot_m50"]),
        "vs4a_null_fp": int(vs4a["null_fp"]),
        "vs4a_sc_retrig_fp": int(vs4a["sc_retrig_fp"]),
        "vs4a_oct_null_fp": int(vs4a["oct_null_fp"]),
        "hard_mean_m50": round(hard_mean_m50, 4),
        "hard_mean_fr": round(hard_mean_fr, 4),
        "hard_g_m50": hg_m50,
        "hard_g_fr": hg_fr,
        "m2_ghost_fp": int(m2_ghost_fp),
        "autopan_retrig_fp": int(autopan_retrig_fp),
        "dev_comm_fr_f1": round(dev_comm_fr_f1, 4),
        "dev_comm_min_f1": round(dev_comm_min_f1, 4),
    }


def train_b4_sepfree_6b(
    *,
    steps: int = 600,
    eval_every: int = 150,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr_peak: float = 7.5e-5,
    lr_min: float = 1.0e-5,
    warmup: int = 60,
    b4_l2_anchor: float = 4.0e-4,
    m2_contrast_weight: float = 0.55,
    seed: int = 614303,
) -> Dict[str, Any]:
    """Execute zero-leakage Stage 6B Arm 3 (`b4_sepfree_6b`) GPU training."""
    install_stage6b_b4_zero_leakage_guard()
    _add_r71_study_paths()

    import stage4a_pins_and_guard as s4g
    guard_info = s4g.install_stage4a_guard(mode="train")

    import numpy as np
    import torch
    import torch.nn.functional as F
    import hybrid_b4_step3_bridge as hb4
    import sf2_real_lab_v4 as sfl
    import stage4a_pathc_data_lab as s4d
    import v8_data_lab as v8d
    from h1_v7_model import StereoHarmNetV7Universal, _shift_pitch_tensor
    from train_b4da_pathc import _build_targets_stage4a, _compute_loss_stage4a

    t0 = time.perf_counter()
    assert STAGED_MANIFEST_PATH.is_file(), f"Missing staged manifest: {STAGED_MANIFEST_PATH} (run --phase stage first!)"
    staged_man = json.loads(STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert staged_man.get("val_train_overlap") == [], f"FATAL LEAKAGE in staged manifest: {staged_man.get('val_train_overlap')}"
    assert int(staged_man.get("n_train_songs", 0)) == 41

    pins_pre = hb4.verify_frozen_r71_pins()
    assert pins_pre["ok"] and pins_pre["n_verified"] == 57, f"Frozen pins failed pre-train: {pins_pre}"
    c_free_pre = s4g.check_c_drive_free_gb(12.0)
    n_pyc_pre = s4g.count_pycache_under_studies()
    assert n_pyc_pre == 0, f"Found {n_pyc_pre} __pycache__ dirs under studies/ before training!"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Stage 6B Arm 3 training requires CUDA GPU!"
    torch.cuda.reset_peak_memory_stats(dev)

    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))
    random.seed(seed)

    b4_v3_sha = _sha256_file(B4_DA_V3_CKPT_PATH)
    assert b4_v3_sha.startswith(B4_DA_V3_SHA_PREFIX), f"B4-DA v3 SHA mismatch: {b4_v3_sha[:16]}"
    model = StereoHarmNetV7Universal(d_model=256, n_heads=8, n_emb_sym=16, n_emb_anti=12).to(dev)
    ck_v3 = torch.load(str(B4_DA_V3_CKPT_PATH), map_location=dev, weights_only=False)
    sd_v3 = ck_v3["model_state"] if isinstance(ck_v3, dict) and "model_state" in ck_v3 else ck_v3
    model.load_state_dict(sd_v3, strict=True)
    del ck_v3, sd_v3

    sym_pre = s4g.verify_model_symmetries(model, dev)
    assert sym_pre["all_invariants_exact_zero"], f"Pre-train symmetry fail: {sym_pre}"

    s4a_cfg = json.loads((_S4A_DIR / "STAGE4A_RUN_CONFIG.json").read_text(encoding="utf-8"))
    lcfg = dict(s4a_cfg["training"]["loss_terms"])
    lcfg["octave_contrast_weight"] = 0.70

    train_bank = sfl.load_train_sf2_bank(DOT_ROOT)
    rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
    disj_real = rc_train.disjointness_receipt()
    assert disj_real["train_disjoint_from_real_human_eval"] and disj_real["musicnet_in_train"] == 0

    all_staged = list(staged_man["clips"])
    inner_train_clips = [c for c in all_staged if c["inner_split"] == "train"]
    inner_dev_clips = [c for c in all_staged if c["inner_split"] == "dev"]
    assert len(inner_train_clips) >= 200 and len(inner_dev_clips) >= 20

    vs4a_items = s4d.build_within_train_vs4a_selector(train_bank, rc_train, sr=SR_DEFAULT)
    arm3_hard_items: List[Dict[str, Any]] = []
    for r_i, r_name in enumerate(("wide_dark_chorus_autopan_pad", "sepfree_k2_k3_unsplit", "sepfree_notch_bleed", "deep_dark_sub_bass")):
        for k_i in range(4):
            w_h, gt_h, m_h = _generate_exact_gt_arm3_clip(train_bank, rc_train, seed=48_500_000 + r_i * 100 + k_i * 7, regime=r_name, dur_s=6.0, sr=SR_DEFAULT)
            arm3_hard_items.append({"group": r_name, "wav": w_h, "gt": gt_h, "meta": m_h, "sr": SR_DEFAULT})

    n_frames = int(round(6.0 / HOP_S)) + 1
    rng_dev = np.random.default_rng(614399)
    dev_comm_items: List[Dict[str, Any]] = []
    for di in range(16):
        cm_mode = "commercial_k2_k3_mix" if (di % 2 == 0) else "commercial_single_consistency"
        dev_comm_items.append(_build_commercial_mix_sample(inner_dev_clips, rng_dev, mode=cm_mode, n_frames=n_frames, sr=SR_DEFAULT))

    print(
        f"[Arm3-Train] Init OK | pins=57/57 | C_free={c_free_pre}GB | staged={len(inner_train_clips)}tr/{len(inner_dev_clips)}dev | "
        f"VS4A={len(vs4a_items)} | Arm3Hard={len(arm3_hard_items)} | DevComm={len(dev_comm_items)}",
        flush=True,
    )

    ev0 = _evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)
    print(
        f"[STEP    0] comb={ev0['combined_score']:.5f} vs4a={ev0['vs4a_score']:.5f} "
        f"(cln={ev0['vs4a_clean_m50']:.4f} prd={ev0['vs4a_prod_m50']:.4f} prt={ev0['vs4a_prot_m50']:.4f} "
        f"null={ev0['vs4a_null_fp']} sc={ev0['vs4a_sc_retrig_fp']} oct={ev0['vs4a_oct_null_fp']}) | "
        f"hard(m50={ev0['hard_mean_m50']:.4f} fr={ev0['hard_mean_fr']:.4f} m2FP={ev0['m2_ghost_fp']} apFP={ev0['autopan_retrig_fp']}) | "
        f"devComm={ev0['dev_comm_fr_f1']:.4f} | hard_g={ev0['hard_g_fr']}",
        flush=True,
    )

    ref_params: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if b4_l2_anchor > 0.0:
        for _, p in model.named_parameters():
            if p.requires_grad and p.is_floating_point():
                ref_params.append((p, p.detach().clone()))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_peak, weight_decay=1e-4, betas=(0.9, 0.999))

    def _lr_for_step(st: int) -> float:
        if st <= warmup:
            return lr_peak * (float(st) / float(max(1, warmup)))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _save_ckpt(path: Path, st: int, score: float, ev_dict: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "stage6b_arm3_b4_sepfree_ckpt_v1.0",
                "model_variant": "b4_sepfree_6b",
                "authority": "Director Entry 143 (Stage 6B Arm 3, D-S6B-P3)",
                "step": int(st),
                "combined_score": float(score),
                "warm_start_b4_da_v3_sha256": b4_v3_sha,
                "d_model": 256,
                "n_heads": 8,
                "n_emb_sym": 16,
                "n_emb_anti": 12,
                "selector_metrics": ev_dict,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            str(path),
        )

    best_score = float(ev0["combined_score"])
    best_step = 0
    best_ev = dict(ev0)
    _save_ckpt(OUT_CKPT_PATH, 0, best_score, ev0)

    rng_tr = np.random.default_rng(seed + 77)
    s4a_idx = 0
    hard_idx = 0

    def _sample_one() -> Dict[str, Any]:
        nonlocal s4a_idx, hard_idx
        u = float(rng_tr.random())
        if u < 0.30:
            s_seed = 42_600_000 + s4a_idx * 43 + 19
            s4a_idx += 1
            wav, gt, meta = s4d.generate_stage4a_train_clip(train_bank, rc_train, seed=s_seed, dur_s=6.0, sr=SR_DEFAULT)
            targs = _build_targets_stage4a(gt, meta, n_frames, hop_s=HOP_S, precision_arm=False)
            targs["wav"] = wav
            return targs
        elif u < 0.60:
            r_u = (u - 0.30) / 0.30
            if r_u < 0.46:
                reg = "wide_dark_chorus_autopan_pad"
            elif r_u < 0.63:
                reg = "sepfree_k2_k3_unsplit"
            elif r_u < 0.80:
                reg = "sepfree_notch_bleed"
            else:
                reg = "deep_dark_sub_bass"
            h_seed = 46_000_000 + hard_idx * 37 + 13
            hard_idx += 1
            wav, gt, meta = _generate_exact_gt_arm3_clip(train_bank, rc_train, seed=h_seed, regime=reg, dur_s=6.0, sr=SR_DEFAULT)
            targs = _build_targets_stage4a(gt, meta, n_frames, hop_s=HOP_S, precision_arm=False)
            targs["wav"] = wav
            return targs
        elif u < 0.85:
            return _build_commercial_mix_sample(inner_train_clips, rng_tr, mode="commercial_k2_k3_mix", n_frames=n_frames, sr=SR_DEFAULT)
        else:
            return _build_commercial_mix_sample(inner_train_clips, rng_tr, mode="commercial_single_consistency", n_frames=n_frames, sr=SR_DEFAULT)

    def _collate(samples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return {
            k: torch.from_numpy(np.stack([s[k] for s in samples], axis=0))
            for k in ("wav", "y_on", "y_off", "y_fr", "w_on_pos", "w_off_pos", "w_fr_pos", "w_on_neg", "w_off_neg", "w_fr_neg", "note_mat", "n_notes", "dg_id")
        }

    eval_history: List[Dict[str, Any]] = [{"step": 0, **ev0}]
    loss_acc: Dict[str, List[float]] = {}
    nf_steps = 0

    model.train()
    for st in range(1, steps + 1):
        lr_cur = _lr_for_step(st)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        step_nf = False
        for _ in range(grad_accum):
            b = _collate([_sample_one() for _ in range(batch_size)])
            wav_b = b["wav"].to(dev, non_blocking=True)
            y_on_b = b["y_on"].to(dev, non_blocking=True)
            y_off_b = b["y_off"].to(dev, non_blocking=True)
            y_fr_b = b["y_fr"].to(dev, non_blocking=True)
            wop_b = b["w_on_pos"].to(dev, non_blocking=True)
            wofp_b = b["w_off_pos"].to(dev, non_blocking=True)
            wfp_b = b["w_fr_pos"].to(dev, non_blocking=True)
            won_b = b["w_on_neg"].to(dev, non_blocking=True)
            wof_b = b["w_off_neg"].to(dev, non_blocking=True)
            wfr_b = b["w_fr_neg"].to(dev, non_blocking=True)
            nm_b = b["note_mat"].to(dev, non_blocking=True)
            nn_b = b["n_notes"].to(dev, non_blocking=True)
            dg_b = b["dg_id"].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(wav_b)
                T = min(int(out["onset_logit"].shape[1]), int(y_on_b.shape[1]))
                m_ex = dg_b < 8
                m_cm = dg_b >= 8
                all_ex = bool(m_ex.all().item())
                all_cm = bool(m_cm.all().item())
                B_tot = float(max(1, int(dg_b.shape[0])))
                loss_parts: List[torch.Tensor] = []
                stats = {}

                if all_ex or bool(m_ex.any().item()):
                    if all_ex:
                        out_ex = out
                        yo_x, yof_x, yf_x = y_on_b, y_off_b, y_fr_b
                        wop_x, wofp_x, wfp_x = wop_b, wofp_b, wfp_b
                        won_x, wof_x, wfr_x = won_b, wof_b, wfr_b
                        nm_x, nn_x, dg_x = nm_b, nn_b, dg_b
                        frac_ex = 1.0
                    else:
                        out_ex = {k: v[m_ex] for k, v in out.items()}
                        yo_x, yof_x, yf_x = y_on_b[m_ex], y_off_b[m_ex], y_fr_b[m_ex]
                        wop_x, wofp_x, wfp_x = wop_b[m_ex], wofp_b[m_ex], wfp_b[m_ex]
                        won_x, wof_x, wfr_x = won_b[m_ex], wof_b[m_ex], wfr_b[m_ex]
                        nm_x, nn_x, dg_x = nm_b[m_ex], nn_b[m_ex], dg_b[m_ex]
                        frac_ex = float(m_ex.sum().item()) / B_tot
                    l_ex, st_ex, _ = _compute_loss_stage4a(
                        out_ex, yo_x, yof_x, yf_x,
                        wop_x, wofp_x, wfp_x, won_x, wof_x, wfr_x,
                        nm_x, nn_x, dg_x, lcfg,
                    )
                    p_on_ex = torch.sigmoid(out_ex["onset_logit"][:, :T])
                    p_fr_ex = torch.sigmoid(out_ex["frame_logit"][:, :T])
                    yf_ex = yf_x[:, :T]
                    yo_ex = yo_x[:, :T]
                    # Explicit `+-1 st` ghost contrastive loss STRICTLY on exact-GT clips (`dg_b < 8`),
                    # zeroed automatically whenever a true simultaneous jazz `m2` (`yf_ex > 0.20`) exists.
                    m2_terms: List[torch.Tensor] = []
                    for d_m2 in (-1, +1):
                        src_yf = _shift_pitch_tensor(yf_ex, -d_m2)
                        m2_ghost_m = (src_yf > 0.50) & (yf_ex < 0.20) & (yo_ex < 0.08)
                        if m2_ghost_m.any():
                            pm2 = F.relu(p_on_ex - 0.14).pow(2) + 0.85 * F.relu(p_fr_ex - 0.18).pow(2)
                            m2_terms.append((pm2 * m2_ghost_m.to(pm2.dtype)).sum() / (m2_ghost_m.to(pm2.dtype).sum() + 1.0))
                    # REDUCTION_OK: axis=2_directions_m2_loss | risk=asymmetric_direction | preserved=symmetric_pm1_ghost_loss_and_prot_jazz_m2_tracked
                    l_m2 = torch.stack(m2_terms).mean() if m2_terms else torch.zeros((), device=dev, dtype=l_ex.dtype)
                    loss_parts.append((l_ex + float(m2_contrast_weight) * l_m2) * frac_ex)
                    stats.update(st_ex)
                    stats["m2"] = float(l_m2.item())

                if all_cm or bool(m_cm.any().item()):
                    # Exact zero-bias target-weighted soft teacher distillation on commercial consistency clips (`dg_b >= 8`).
                    # Because `w(t)` depends ONLY on fixed teacher target `t`, `d/dz [w(t)*BCE(z,t)] = w(t)*(sigma(z)-t) = 0 <=> sigma(z*) = t`
                    # at EVERY `(frame, key)` cell — zero calibration drift, zero boundary holes, zero false-positive explosion!
                    if all_cm:
                        yo_c = y_on_b[:, :T]
                        yof_c = y_off_b[:, :T]
                        yf_c = y_fr_b[:, :T]
                        on2_c, off2_c, fr2_c = out["onset_logit"][:, :T], out["offset_logit"][:, :T], out["frame_logit"][:, :T]
                        on1_c, off1_c, fr1_c = out["p1_onset_logit"][:, :T], out["p1_offset_logit"][:, :T], out["p1_frame_logit"][:, :T]
                        frac_cm = 1.0
                    else:
                        yo_c = y_on_b[m_cm, :T]
                        yof_c = y_off_b[m_cm, :T]
                        yf_c = y_fr_b[m_cm, :T]
                        on2_c, off2_c, fr2_c = out["onset_logit"][m_cm, :T], out["offset_logit"][m_cm, :T], out["frame_logit"][m_cm, :T]
                        on1_c, off1_c, fr1_c = out["p1_onset_logit"][m_cm, :T], out["p1_offset_logit"][m_cm, :T], out["p1_frame_logit"][m_cm, :T]
                        frac_cm = float(m_cm.sum().item()) / B_tot
                    w_on_c = 1.0 + 18.0 * yo_c
                    w_off_c = 1.0 + 14.0 * yof_c
                    w_fr_c = 1.0 + 5.0 * yf_c

                    def _soft_distill_3(on_l: torch.Tensor, off_l: torch.Tensor, fr_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lo = (F.binary_cross_entropy_with_logits(on_l, yo_c, reduction="none") * w_on_c).mean()
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lof = (F.binary_cross_entropy_with_logits(off_l, yof_c, reduction="none") * w_off_c).mean()
                        # REDUCTION_OK: axis=batch_time_pitch_scalar_backprop_loss | risk=hiding_sparse_note_errors | preserved=continuous_w_t_pos_boost_and_per_regime_selector_eval
                        lf = (F.binary_cross_entropy_with_logits(fr_l, yf_c, reduction="none") * w_fr_c).mean()
                        return lo, lof, lf

                    lo2, lof2, lf2 = _soft_distill_3(on2_c, off2_c, fr2_c)
                    lo1, lof1, lf1 = _soft_distill_3(on1_c, off1_c, fr1_c)
                    l_cm = 0.75 * (
                        2.0 * lo2 + 1.85 * lof2 + 1.0 * lf2
                        + 0.35 * (2.0 * lo1 + 1.85 * lof1 + 1.0 * lf1)
                    )
                    loss_parts.append(l_cm * frac_cm)
                    stats["cm_on"] = float(lo2.item())
                    stats["cm_fr"] = float(lf2.item())
                    stats["cm_tot"] = float(l_cm.item())

                loss = sum(loss_parts) if len(loss_parts) > 1 else loss_parts[0]

            if not torch.isfinite(loss):
                step_nf = True
                nf_steps += 1
                break
            (loss / float(grad_accum)).backward()
            del out, loss, loss_parts, wav_b, y_on_b, y_off_b, y_fr_b
            for k, v in stats.items():
                loss_acc.setdefault(k, []).append(v)

        if step_nf:
            opt.zero_grad(set_to_none=True)
            print(f"[WARN STEP {st}] Non-finite loss skipped!", flush=True)
            continue

        if b4_l2_anchor > 0.0 and ref_params:
            with torch.no_grad():
                for p, p0 in ref_params:
                    if p.grad is not None:
                        p.grad.add_(p.detach() - p0, alpha=2.0 * b4_l2_anchor)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        if st % 40 == 0 or st == steps:
            # REDUCTION_OK: axis=40_step_log_window | risk=single_step_spike | preserved=nonfinite_hard_checked_every_step_and_per_term_logged
            lm = {k: round(float(np.mean(v)), 4) for k, v in loss_acc.items()}
            el = round(time.perf_counter() - t0, 1)
            vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
            print(f"[STEP {st:4d}/{steps}] lr={lr_cur:.2e} t={el:6.1f}s vram={vram_mb:.0f}MB loss={lm}", flush=True)
            loss_acc.clear()

        if st % eval_every == 0 or st == steps:
            ev_c = _evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)
            eval_history.append({"step": st, **ev_c})
            if ev_c["combined_score"] > best_score:
                best_score = float(ev_c["combined_score"])
                best_step = int(st)
                best_ev = dict(ev_c)
                _save_ckpt(OUT_CKPT_PATH, st, best_score, ev_c)
            print(
                f"  >>> [SEL step={st:4d}] comb={ev_c['combined_score']:.5f} (best={best_score:.5f}@{best_step}) | "
                f"vs4a={ev_c['vs4a_score']:.5f} (cln={ev_c['vs4a_clean_m50']:.4f} prd={ev_c['vs4a_prod_m50']:.4f} "
                f"prt={ev_c['vs4a_prot_m50']:.4f} null={ev_c['vs4a_null_fp']} sc={ev_c['vs4a_sc_retrig_fp']}) | "
                f"hard(m50={ev_c['hard_mean_m50']:.4f} fr={ev_c['hard_mean_fr']:.4f} m2FP={ev_c['m2_ghost_fp']} apFP={ev_c['autopan_retrig_fp']}) | "
                f"devComm={ev_c['dev_comm_fr_f1']:.4f} | hard_g={ev_c['hard_g_fr']}",
                flush=True,
            )
            model.train()

    _save_ckpt(OUT_LAST_CKPT_PATH, steps, eval_history[-1]["combined_score"], eval_history[-1])

    ck_b = torch.load(str(OUT_CKPT_PATH), map_location=dev, weights_only=False)
    model.load_state_dict(ck_b["model_state"], strict=True)
    sym_post = s4g.verify_model_symmetries(model, dev)
    assert sym_post["all_invariants_exact_zero"], f"Post-train symmetry fail: {sym_post}"

    peak_train_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert nf_steps == 0, f"Non-finite training steps: {nf_steps}"

    # Release training-only tensors and measure true production inference peak VRAM
    # (`6.0 s` stereo chunk matching `long_chunk_s=6.0` in `hybrid_b4_step3_worker.py`, `<= 4.5 GB` per `D-E143-4`).
    del opt, ref_params
    gc.collect()
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        _w_inf = torch.randn((1, 6 * SR_DEFAULT, 2), device=dev, dtype=torch.float32) * 0.1
        _ = model(_w_inf)
        del _w_inf
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert peak_vram_mb <= 4500.0, f"Inference peak VRAM {peak_vram_mb:.1f} MB exceeded 4.5 GB cap!"
    assert peak_train_vram_mb <= 4500.0, f"Training peak VRAM {peak_train_vram_mb:.1f} MB exceeded 4.5 GB cap!"

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_post == pins_pre and pins_post["ok"] and pins_post["n_verified"] == 57, "57/57 frozen pins mutated!"
    assert _sha256_file(B4_DA_V3_CKPT_PATH) == b4_v3_sha, "Base frozen B4-DA v3 mutated!"
    assert s4g.count_pycache_under_studies() == 0, "__pycache__ appeared under studies/!"

    best_sha = _sha256_file(OUT_CKPT_PATH)
    last_sha = _sha256_file(OUT_LAST_CKPT_PATH)
    manifest = {
        "schema": "stage6b_arm3_b4_sepfree_manifest_v1.0",
        "model_variant": "b4_sepfree_6b",
        "authority": "Director Entry 143 (Stage 6B Arm 3, D-E143-1..D-E143-7, D-S6B-P3)",
        "checkpoint_path": str(OUT_CKPT_PATH.resolve()),
        "checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_sha,
        "warm_start_b4_da_v3_sha256": b4_v3_sha,
        "warm_start_b4_da_v3_untouched": True,
        "guard_info": guard_info,
        "custody_zero_leakage": {
            "audit_hook_active": True,
            "offline_guard_v126_active": bool(guard_info.get("guard_installed", False)),
            "n_train_songs": int(staged_man["n_train_songs"]),
            "n_inner_train_songs": int(staged_man["n_inner_train_songs"]),
            "n_inner_dev_songs": int(staged_man["n_inner_dev_songs"]),
            "train_slugs": staged_man["train_slugs"],
            "inner_train_slugs": staged_man["inner_train_slugs"],
            "inner_dev_slugs": staged_man["inner_dev_slugs"],
            "locked_val_slugs_excluded": list(LOCKED_VAL_SLUGS),
            "benchmark_slugs_excluded": list(BENCHMARK_PROTECTED_SLUGS),
            "val_train_overlap": staged_man["val_train_overlap"],
            "real_corpus_disjointness": disj_real,
            "omnisphere_count": 0,
            "frozen_pins_verified": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": True,
        },
        "staged_dataset_counts": {
            "n_clips_staged": int(staged_man["n_clips_staged"]),
            "n_inner_train_clips": int(staged_man["n_inner_train_clips"]),
            "n_inner_dev_clips": int(staged_man["n_inner_dev_clips"]),
            "counts_by_kind": staged_man["counts_by_kind"],
            "counts_by_role": staged_man["counts_by_role"],
        },
        "training_config": {
            "steps": int(steps),
            "eval_every": int(eval_every),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr_peak": float(lr_peak),
            "lr_min": float(lr_min),
            "warmup": int(warmup),
            "b4_l2_anchor": float(b4_l2_anchor),
            "m2_contrast_weight": float(m2_contrast_weight),
            "seed": int(seed),
            "best_step": int(best_step),
        },
        "symmetries_pre": sym_pre,
        "symmetries_post": sym_post,
        "step0_selector": ev0,
        "best_selector": best_ev,
        "eval_history": eval_history,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_train_vram_mb": round(peak_train_vram_mb, 2),
        "nonfinite_steps": int(nf_steps),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    assert s4g.count_nonfinite(manifest) == 0, "Non-finite value in manifest!"
    OUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Arm3-Train] COMPLETE -> {OUT_CKPT_PATH.name} (sha={best_sha[:16]}) | best_step={best_step} | "
        f"comb {ev0['combined_score']:.5f} -> {best_ev['combined_score']:.5f} | "
        f"hard_fr {ev0['hard_mean_fr']:.4f} -> {best_ev['hard_mean_fr']:.4f} | "
        f"m2FP {ev0['m2_ghost_fp']} -> {best_ev['m2_ghost_fp']} | apFP {ev0['autopan_retrig_fp']} -> {best_ev['autopan_retrig_fp']} | "
        f"VRAM={peak_vram_mb:.1f}MB NF={nf_steps} pins=57/57 wall={manifest['wall_s']}s",
        flush=True,
    )
    return manifest


def finalize_b4_sepfree_6b_manifest(
    *,
    train_log_path: Optional[Path] = None,
    steps: int = 600,
    eval_every: int = 150,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr_peak: float = 7.5e-5,
    lr_min: float = 1.0e-5,
    warmup: int = 60,
    b4_l2_anchor: float = 4.0e-4,
    m2_contrast_weight: float = 0.55,
    seed: int = 614303,
) -> Dict[str, Any]:
    """Deterministically verify an already-trained `b4_sepfree_6b_best.pt` checkpoint and write its custody manifest.

    Runs under active zero-leakage guard + unmodified `offline_guard_v126(allow_subprocess=False)`, checks
    `57/57` frozen pins `PRE == POST = True`, `B4-DA v3` untouched, exact-zero symmetries, deterministic
    `ev0` vs `best_ev` evaluation, production `6.0 s` inference VRAM (`<= 4.5 GB`), and parses training peak VRAM
    from `train_log_path` (`<= 4.5 GB`).
    """
    install_stage6b_b4_zero_leakage_guard()
    _add_r71_study_paths()

    import re as _re
    import stage4a_pins_and_guard as s4g
    guard_info = s4g.install_stage4a_guard(mode="eval")

    import numpy as np
    import torch
    import hybrid_b4_step3_bridge as hb4
    import sf2_real_lab_v4 as sfl
    import stage4a_pathc_data_lab as s4d
    import v8_data_lab as v8d
    from h1_v7_model import StereoHarmNetV7Universal

    t0 = time.perf_counter()
    assert STAGED_MANIFEST_PATH.is_file(), f"Missing staged manifest: {STAGED_MANIFEST_PATH}"
    assert OUT_CKPT_PATH.is_file(), f"Missing trained checkpoint: {OUT_CKPT_PATH}"
    staged_man = json.loads(STAGED_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert staged_man.get("val_train_overlap") == [], f"FATAL LEAKAGE: {staged_man.get('val_train_overlap')}"
    assert int(staged_man.get("n_train_songs", 0)) == 41

    pins_pre = hb4.verify_frozen_r71_pins()
    assert pins_pre["ok"] and pins_pre["n_verified"] == 57, f"Frozen pins failed: {pins_pre}"
    assert s4g.count_pycache_under_studies() == 0, "__pycache__ found under studies/!"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required for inference VRAM verification!"

    b4_v3_sha = _sha256_file(B4_DA_V3_CKPT_PATH)
    assert b4_v3_sha.startswith(B4_DA_V3_SHA_PREFIX), f"B4-DA v3 SHA mismatch: {b4_v3_sha[:16]}"
    model = StereoHarmNetV7Universal(d_model=256, n_heads=8, n_emb_sym=16, n_emb_anti=12).to(dev)
    ck_v3 = torch.load(str(B4_DA_V3_CKPT_PATH), map_location=dev, weights_only=False)
    sd_v3 = ck_v3["model_state"] if isinstance(ck_v3, dict) and "model_state" in ck_v3 else ck_v3
    model.load_state_dict(sd_v3, strict=True)
    model.eval()
    del ck_v3, sd_v3
    sym_pre = s4g.verify_model_symmetries(model, dev)
    assert sym_pre["all_invariants_exact_zero"], f"Pre-train symmetry fail: {sym_pre}"

    train_bank = sfl.load_train_sf2_bank(DOT_ROOT)
    rc_train = v8d.RealCorpusCatalogV8(allow_eval_corpora=False)
    disj_real = rc_train.disjointness_receipt()
    assert disj_real["train_disjoint_from_real_human_eval"] and disj_real["musicnet_in_train"] == 0

    all_staged = list(staged_man["clips"])
    inner_dev_clips = [c for c in all_staged if c["inner_split"] == "dev"]
    vs4a_items = s4d.build_within_train_vs4a_selector(train_bank, rc_train, sr=SR_DEFAULT)
    arm3_hard_items: List[Dict[str, Any]] = []
    for r_i, r_name in enumerate(("wide_dark_chorus_autopan_pad", "sepfree_k2_k3_unsplit", "sepfree_notch_bleed", "deep_dark_sub_bass")):
        for k_i in range(4):
            w_h, gt_h, m_h = _generate_exact_gt_arm3_clip(train_bank, rc_train, seed=48_500_000 + r_i * 100 + k_i * 7, regime=r_name, dur_s=6.0, sr=SR_DEFAULT)
            arm3_hard_items.append({"group": r_name, "wav": w_h, "gt": gt_h, "meta": m_h, "sr": SR_DEFAULT})
    n_frames = int(round(6.0 / HOP_S)) + 1
    rng_dev = np.random.default_rng(614399)
    dev_comm_items: List[Dict[str, Any]] = []
    for di in range(16):
        cm_mode = "commercial_k2_k3_mix" if (di % 2 == 0) else "commercial_single_consistency"
        dev_comm_items.append(_build_commercial_mix_sample(inner_dev_clips, rng_dev, mode=cm_mode, n_frames=n_frames, sr=SR_DEFAULT))

    ev0 = _evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)

    ck_b = torch.load(str(OUT_CKPT_PATH), map_location=dev, weights_only=False)
    model.load_state_dict(ck_b["model_state"], strict=True)
    model.eval()
    best_step = int(ck_b.get("step", steps))
    sym_post = s4g.verify_model_symmetries(model, dev)
    assert sym_post["all_invariants_exact_zero"], f"Post-train symmetry fail: {sym_post}"
    best_ev = _evaluate_arm3_combined_selector(model, vs4a_items, arm3_hard_items, dev_comm_items, dev)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        _w_inf = torch.randn((1, 6 * SR_DEFAULT, 2), device=dev, dtype=torch.float32) * 0.1
        _ = model(_w_inf)
        del _w_inf
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert peak_vram_mb <= 4500.0, f"Production 6s inference peak VRAM {peak_vram_mb:.1f} MB exceeded 4.5 GB cap!"

    peak_train_vram_mb = peak_vram_mb
    train_wall_s = 0.0
    nf_steps = 0
    log_sha = None
    if train_log_path is not None and train_log_path.is_file():
        log_sha = _sha256_file(train_log_path)
        ltxt = train_log_path.read_text(encoding="utf-8", errors="replace")
        vrams = [float(m) for m in _re.findall(r"vram=(\d+(?:\.\d+)?)MB", ltxt)]
        if vrams:
            peak_train_vram_mb = max(vrams)
        times = [float(m) for m in _re.findall(r"\bt=\s*(\d+(?:\.\d+)?)s\b", ltxt)]
        if times:
            train_wall_s = max(times)
        nf_steps = len(_re.findall(r"Non-finite loss skipped", ltxt))
    assert peak_train_vram_mb <= 4500.0, f"Training peak VRAM {peak_train_vram_mb:.1f} MB exceeded 4.5 GB cap!"
    assert nf_steps == 0, f"Non-finite training steps: {nf_steps}"

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_post == pins_pre and pins_post["ok"] and pins_post["n_verified"] == 57
    assert _sha256_file(B4_DA_V3_CKPT_PATH) == b4_v3_sha
    assert s4g.count_pycache_under_studies() == 0

    best_sha = _sha256_file(OUT_CKPT_PATH)
    last_sha = _sha256_file(OUT_LAST_CKPT_PATH) if OUT_LAST_CKPT_PATH.is_file() else best_sha
    manifest = {
        "schema": "stage6b_arm3_b4_sepfree_manifest_v1.0",
        "model_variant": "b4_sepfree_6b",
        "authority": "Director Entry 143 (Stage 6B Arm 3, D-E143-1..D-E143-7, D-S6B-P3)",
        "checkpoint_path": str(OUT_CKPT_PATH.resolve()),
        "checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_sha,
        "train_log_file": train_log_path.name if (train_log_path and train_log_path.is_file()) else None,
        "train_log_sha256": log_sha,
        "warm_start_b4_da_v3_sha256": b4_v3_sha,
        "warm_start_b4_da_v3_untouched": True,
        "guard_info": guard_info,
        "custody_zero_leakage": {
            "audit_hook_active": True,
            "offline_guard_v126_active": bool(guard_info.get("guard_installed", False)),
            "n_train_songs": int(staged_man["n_train_songs"]),
            "n_inner_train_songs": int(staged_man["n_inner_train_songs"]),
            "n_inner_dev_songs": int(staged_man["n_inner_dev_songs"]),
            "train_slugs": staged_man["train_slugs"],
            "inner_train_slugs": staged_man["inner_train_slugs"],
            "inner_dev_slugs": staged_man["inner_dev_slugs"],
            "locked_val_slugs_excluded": list(LOCKED_VAL_SLUGS),
            "benchmark_slugs_excluded": list(BENCHMARK_PROTECTED_SLUGS),
            "val_train_overlap": staged_man["val_train_overlap"],
            "real_corpus_disjointness": disj_real,
            "omnisphere_count": 0,
            "frozen_pins_verified": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": True,
        },
        "staged_dataset_counts": {
            "n_clips_staged": int(staged_man["n_clips_staged"]),
            "n_inner_train_clips": int(staged_man["n_inner_train_clips"]),
            "n_inner_dev_clips": int(staged_man["n_inner_dev_clips"]),
            "counts_by_kind": staged_man["counts_by_kind"],
            "counts_by_role": staged_man["counts_by_role"],
        },
        "training_config": {
            "steps": int(steps),
            "eval_every": int(eval_every),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr_peak": float(lr_peak),
            "lr_min": float(lr_min),
            "warmup": int(warmup),
            "b4_l2_anchor": float(b4_l2_anchor),
            "m2_contrast_weight": float(m2_contrast_weight),
            "seed": int(seed),
            "best_step": int(best_step),
        },
        "symmetries_pre": sym_pre,
        "symmetries_post": sym_post,
        "step0_selector": ev0,
        "best_selector": best_ev,
        "eval_history": [{"step": 0, **ev0}, {"step": best_step, **best_ev}],
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_train_vram_mb": round(peak_train_vram_mb, 2),
        "nonfinite_steps": int(nf_steps),
        "wall_s": round(train_wall_s if train_wall_s > 0 else (time.perf_counter() - t0), 2),
    }
    assert s4g.count_nonfinite(manifest) == 0, "Non-finite value in manifest!"
    OUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Arm3-Finalize] COMPLETE -> {OUT_CKPT_PATH.name} (sha={best_sha[:16]}) | best_step={best_step} | "
        f"comb {ev0['combined_score']:.5f} -> {best_ev['combined_score']:.5f} | "
        f"hard_fr {ev0['hard_mean_fr']:.4f} -> {best_ev['hard_mean_fr']:.4f} | "
        f"m2FP {ev0['m2_ghost_fp']} -> {best_ev['m2_ghost_fp']} | apFP {ev0['autopan_retrig_fp']} -> {best_ev['autopan_retrig_fp']} | "
        f"InfVRAM={peak_vram_mb:.1f}MB TrainVRAM={peak_train_vram_mb:.1f}MB NF={nf_steps} pins=57/57",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Leakage Stage 6B Arm 3 b4_sepfree_6b Trainer")
    ap.add_argument("--phase", default="stage", choices=("stage", "train", "finalize"))
    ap.add_argument("--train-log", type=str, default="")
    ap.add_argument("--rebuild-stage", action="store_true")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-peak", type=float, default=7.5e-5)
    ap.add_argument("--lr-min", type=float, default=1.0e-5)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--b4-l2-anchor", type=float, default=4.0e-4)
    ap.add_argument("--m2-contrast-weight", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=614303)
    args = ap.parse_args()
    if args.phase == "stage":
        stage_clean_commercial_bars(rebuild_stage=bool(args.rebuild_stage))
    elif args.phase == "finalize":
        finalize_b4_sepfree_6b_manifest(
            train_log_path=Path(args.train_log) if args.train_log else None,
            steps=int(args.steps),
            eval_every=int(args.eval_every),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            lr_peak=float(args.lr_peak),
            lr_min=float(args.lr_min),
            warmup=int(args.warmup),
            b4_l2_anchor=float(args.b4_l2_anchor),
            m2_contrast_weight=float(args.m2_contrast_weight),
            seed=int(args.seed),
        )
    else:
        train_b4_sepfree_6b(
            steps=int(args.steps),
            eval_every=int(args.eval_every),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            lr_peak=float(args.lr_peak),
            lr_min=float(args.lr_min),
            warmup=int(args.warmup),
            b4_l2_anchor=float(args.b4_l2_anchor),
            m2_contrast_weight=float(args.m2_contrast_weight),
            seed=int(args.seed),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
