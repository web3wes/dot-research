# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "mido>=1.3,<2", "soundfile>=0.13,<1"]
# ///
"""
Endgame System 1: 10 ms Multi-Phase Perceptual Patch Embedding Index & Confidence-Triggered Retrieval
(`patch_embedding_index.py`).

100% general, song-agnostic, zero-keyword acoustic retrieval across all cataloged VST/SFZ patches:
  - Uses the EXACT 9-band frequency edges from `master_catalog.json` & `sound_search.py`:
    `[20, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 24000] Hz` (FRAME=2048, HOP=512, ATTACK=60 ms).
  - Builds a unified, standardized, perceptually weighted, L2-normalized 48-dim multi-phase embedding
    for every probe of every patch in `master_catalog.json` (Surge XT, Keyscape, Trilian, TAL-NoiseMaker,
    Dexed, Kontakt 8) plus melodic multi-sampled SFZ instruments discovered under
    `soul-midi-pipeline/soundfonts/`.
  - Extracts the exact same 48-dim multi-phase embedding from any real target stem segment
    (`extract_audio_regime_vector`) by splitting note attacks (0-60 ms), sustain body (60-350 ms),
    and release/tail using MIDI notes or real audio onsets.
  - Performs vectorized multi-regime nearest-neighbor retrieval against all 32,900+ probe vectors in
    ONE BLAS matrix multiply (`< 5 ms`), aggregates the best pitch-compatible probe per patch across
    all contrasting regimes (`0.55 * mean + 0.45 * min`), and runs a self-discovering uncertainty /
    unknown-edge-case gate to adapt the downstream audition budget (`fast_mode` top-2, `standard_mode`
    top-5, or `unknown_edge_alert` top-10 + neural inverse-synth / multi-layer recommendation).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mido
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent
WORKSPACE_ROOT = REPO.parent
DEFAULT_CATALOG_PATH = REPO / "master_catalog.json"
DEFAULT_SOUNDFONTS_DIR = WORKSPACE_ROOT / "soul-midi-pipeline" / "soundfonts"
DEFAULT_DATA_DIR = REPO / "data"
DEFAULT_INDEX_NPZ = DEFAULT_DATA_DIR / "patch_embeddings_v2.npz"
DEFAULT_INDEX_META = DEFAULT_DATA_DIR / "patch_embeddings_v2_meta.json"

INDEX_VERSION = "v2"
RATE = 44100
FRAME = 2048
HOP = 512
ATTACK_WINDOW_S = 0.060
SUSTAIN_CAP_S = 0.350
PROBE_EQUIV_GATE_S = 0.500
PROBE_EQUIV_TAIL_S = 1.000
BAND_FLOOR = 1e-4

# Exact 9-band frequency edges matching `master_catalog.json` & `sound_search.py`
BAND_EDGES_HZ: tuple[float, ...] = (
    20.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 10240.0, 24000.0
)
N_BANDS = len(BAND_EDGES_HZ) - 1  # 9

# Geometric band centers & normalized log2 frequency axis for 9-band spectral centroid proxy
BAND_CENTERS_HZ = np.sqrt(
    np.array(BAND_EDGES_HZ[:-1], dtype=np.float64) * np.array(BAND_EDGES_HZ[1:], dtype=np.float64)
)
_LOG2_CENTERS = np.log2(BAND_CENTERS_HZ / BAND_CENTERS_HZ[0])
BAND_LOG2_NORM = (_LOG2_CENTERS / _LOG2_CENTERS[-1]).astype(np.float64)

FEATURE_NAMES: tuple[str, ...] = (
    # 0..8: log-normalized 9-band overall active spectrum
    *(f"bands_log_{int(lo)}_{int(hi)}hz" for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])),
    # 9..17: log-normalized 9-band attack (0-60 ms onset)
    *(f"attack_log_{int(lo)}_{int(hi)}hz" for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])),
    # 18..26: log-normalized 9-band sustain (60-350 ms body)
    *(f"sustain_log_{int(lo)}_{int(hi)}hz" for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])),
    # 27..35: log-normalized 9-band tail (release/decay)
    *(f"tail_log_{int(lo)}_{int(hi)}hz" for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])),
    # 36..38: attack / sustain / tail energy shares
    "phase_weight_attack",
    "phase_weight_sustain",
    "phase_weight_tail",
    # 39..43: temporal envelope, modulation, stereo width, register level drop
    "log1p_attack_s_x20",
    "log1p_tail_s_x3",
    "log1p_motion_x50",
    "stereo_side_share",
    "level_drop_db_div12",
    # 44..45: 9-band spectral shape summaries
    "centroid_proxy_9band",
    "flatness_proxy_9band",
    # 46..47: pitch register & voicing
    "pitch_norm",
    "chord_flag",
    # 48..49: v2 scale-invariant octave/fundamental physics descriptors (zero probe-vs-stem domain shift!)
    "fund_presence_ratio",
    "octave_centroid_offset",
)
EMBEDDING_DIM = len(FEATURE_NAMES)  # 50

# Perceptual feature weights applied after z-score standardization and before L2 normalization.
# Balanced squared-norm budget (~50% spectral timbre, ~30% temporal envelope/sustain, ~20% pitch/voicing/octave physics).
PERCEPTUAL_WEIGHTS = np.array(
    [
        # bands (9): primary spectral timbre
        *([1.10] * 9),
        # attack_bands (9): onset transient color
        *([0.65] * 9),
        # sustain_bands (9): steady body color
        *([0.85] * 9),
        # tail_bands (9): release darkening (gentler weight for stem-separation robustness)
        *([0.45] * 9),
        # phase_weights (3): pluck vs sustained vs swelled energy balance
        1.55, 1.65, 1.55,
        # attack_s, tail_s, motion, stereo_side_share, level_drop_db
        1.95, 1.80, 1.20, 1.05, 0.85,
        # centroid_proxy, flatness_proxy
        1.35, 1.05,
        # pitch_norm, chord_flag
        1.30, 1.15,
        # v2 scale-invariant octave physics: fund_presence_ratio, octave_centroid_offset
        1.10, 1.05,
    ],
    dtype=np.float32,
)
assert len(PERCEPTUAL_WEIGHTS) == EMBEDDING_DIM

# Canonical engine registry & alias map
CANONICAL_ENGINES: tuple[str, ...] = (
    "surge",
    "keyscape",
    "trilian",
    "tal",
    "dexed",
    "kontakt",
    "sfz",
)
ENGINE_TO_ID: dict[str, int] = {e: i for i, e in enumerate(CANONICAL_ENGINES)}
ID_TO_ENGINE: dict[int, str] = {i: e for i, e in enumerate(CANONICAL_ENGINES)}

ENGINE_ALIASES: dict[str, str] = {
    "surge": "surge",
    "surge xt": "surge",
    "surgext": "surge",
    "keyscape": "keyscape",
    "trilian": "trilian",
    "tal": "tal",
    "tal-noisemaker": "tal",
    "tal noisemaker": "tal",
    "noisemaker": "tal",
    "dexed": "dexed",
    "dx7": "dexed",
    "kontakt": "kontakt",
    "kontakt 8": "kontakt",
    "electri6ity": "kontakt",
    "vst3": "kontakt",
    "sfz": "sfz",
    "vsco2": "sfz",
    "sfz_melodic": "sfz",
}

# Same non-pitched / rhythmic-FX / SFX / drum exclusion substrings as `audio_patch_matcher.py`
EXCLUDED_PATCH_SUBSTRINGS: tuple[str, ...] = (
    "synth guitarish",
    "overdriven guitar",
    "wah guitar",
    "yoobee talker",
    "big moog",
    "/marimba.fxp",
    "\\marimba.fxp",
    "/fx/",
    "/sfx/",
    "/drums/",
    "/percussion/",
    "/sequences/",
    "/arps/",
    "/arp/",
    "/rhythmic/",
    "/rhythms/",
    "/noise/",
    "/soundscapes/",
    "/textures/",
    "/risers/",
    "/impacts/",
    "/split/",
    "seq ",
    "arp ",
    "step ",
    "delay",
    "echo",
    "pops",
    "glitch",
    "sweep",
    "gated",
    "wobble",
    "dubstep",
    "siren",
    "laser",
    "helicopter",
    "wind sfx",
    "rain",
    "ocean",
    "weird",
    "experiment",
    "/templates/",
    "\\templates\\",
    "init sine",
    "init saw",
    "init fm",
    "init square",
    "init patch",
    "init ",
)
EXCLUDED_TAGS: frozenset[str] = frozenset({"drums", "percussion", "sfx", "arp", "sequence"})

# Cached FFT band projection matrices, Surge XML pitch-integrity checks, and index singletons
_BAND_MAT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_INDEX_SINGLETON_CACHE: dict[tuple[str, str], "PatchEmbeddingIndex"] = {}
_SURGE_FXP_INTEGRITY_CACHE: dict[str, dict[str, Any]] = {}
_SURGE_DATA_ROOTS: tuple[Path, ...] = (
    Path(r"C:\ProgramData\Surge XT"),
    Path.home() / "Documents" / "Surge XT",
)


def inspect_surge_fxp_pitch_integrity(fxp_path: str | Path, *, allow_mono: bool = True) -> dict[str, Any]:
    """
    Pure XML physics inspector for Surge XT `.fxp` presets (ZERO keyword/string matching!).
    Detects preset-level harmonic & polyphony hazards:
      1. `transposed_scene`: active audible scene has `|a_pitch|` or `|b_pitch| > 0.20 st`.
      2. `pitch_mod_warp`: sustained LFO modulates scene/osc pitch by > 0.45 st.
      3. `sub_octave_fm`: strong FM (`> -20 dB`) from a sub-octave modulator (`octave < 0`).
      4. `parallel_interval`: sustained non-octave osc interval (`dist_to_nearest_octave > 0.35 st`).
      5. `monophonic_polymode`: active scene uses mono voice mode (`polymode in {1,2,3,4}`),
         rejected when `allow_mono=False` (polyphonic chord stems!).
    Results are cached in-process (~0.2 ms cold, <0.005 ms cached).
    """
    key = str(fxp_path or "").strip()
    if not key or key.upper() == "__INIT__":
        return {"ok": True, "is_mono": False, "reasons": []}
    cached = _SURGE_FXP_INTEGRITY_CACHE.get(key)
    if cached is not None:
        if (not allow_mono) and bool(cached.get("is_mono")):
            _r = list(cached.get("reasons") or [])
            _mr = str(cached.get("mono_reason") or "monophonic_polymode")
            if _mr not in _r:
                _r.append(_mr)
            return {"ok": False, "is_mono": True, "reasons": _r}
        return cached

    import re as _re_fxp
    import xml.etree.ElementTree as _ET_fxp

    fp = Path(key)
    if not fp.is_file():
        for root in _SURGE_DATA_ROOTS:
            cand = root / key
            if cand.is_file():
                fp = cand
                break
    if not fp.is_file():
        res = {"ok": True, "is_mono": False, "reasons": []}
        _SURGE_FXP_INTEGRITY_CACHE[key] = res
        return res

    reasons: list[str] = []
    is_mono_patch = False
    mono_reason = ""
    try:
        raw = fp.read_bytes()
        m = _re_fxp.search(rb"<patch[^>]*>.*?</patch>", raw, _re_fxp.S)
        if m is not None:
            el = _ET_fxp.fromstring(m.group(0).decode("utf-8", errors="replace"))
            params = el.find("parameters")
            if params is not None:
                vals = {c.tag: c.attrib.get("value", "") for c in params}
                sm = int(float(vals.get("scenemode", vals.get("scene_mode", "0")) or 0))
                act_sc = int(float(vals.get("scene_active", "0") or 0))
                scenes = ("a", "b") if sm in (1, 2, 3) else (("b",) if act_sc == 1 else ("a",))
                mod_targets = {
                    str(mr.attrib.get("param", "")).strip()
                    for mr in (el.findall(".//modrouting") or [])
                    if mr.attrib.get("param")
                }
                any_active_osc_anywhere = False
                for sk in scenes:
                    sc_vol = float(vals.get(f"{sk}_volume", "1.0") or 1.0)
                    if sc_vol < 0.05:
                        continue
                    _pmode = int(float(vals.get(f"{sk}_polymode", "0") or 0))
                    if _pmode in (1, 2, 3, 4):
                        is_mono_patch = True
                        if not mono_reason:
                            mono_reason = f"monophonic_polymode({sk}_polymode={_pmode})"
                    solos = [int(float(vals.get(f"{sk}_solo_o{oi}", "0") or 0)) for oi in (1, 2, 3)]
                    any_solo = any(s != 0 for s in solos)
                    audible_oscs: list[int] = []
                    for oi in (1, 2, 3):
                        mut = int(float(vals.get(f"{sk}_mute_o{oi}", "0") or 0))
                        lvl = float(vals.get(f"{sk}_level_o{oi}", "1.0") or 1.0)
                        is_aud = (solos[oi - 1] != 0) if any_solo else (mut == 0)
                        has_mod = (f"{sk}_level_o{oi}" in mod_targets)
                        if is_aud and (lvl > 0.05 or has_mod):
                            audible_oscs.append(oi)
                    # Check scene-level pitch transposition on EVERY active scene (even noise+keytracked-filter
                    # scenes like `Blur.fxp` with `a_pitch=+6.03 st` where all 3 oscillators are muted!)
                    sp = float(vals.get(f"{sk}_pitch", "0.0") or 0.0)
                    if abs(sp) > 0.20:
                        reasons.append(f"transposed_scene({sk}_pitch={sp:+.2f}st)")
                    # Catch sustained LFO pitch-warp modulation (active LFO with sustain > 0.05 modulating
                    # audible osc/scene pitch by > 0.45 st -> sweeps pitch into neighboring semitones!)
                    for _ptag in [f"{sk}_pitch"] + [f"{sk}_osc{oi}_pitch" for oi in audible_oscs]:
                        _pel = params.find(_ptag)
                        if _pel is not None:
                            for _mr in _pel.findall("modrouting"):
                                if str(_mr.attrib.get("muted", "0")) == "1":
                                    continue
                                _msrc = int(float(_mr.attrib.get("source", "0") or 0))
                                _md = abs(float(_mr.attrib.get("depth", "0.0") or 0.0))
                                if 17 <= _msrc <= 28 and _md > 0.45:
                                    _li = _msrc - 17
                                    _lmag = float(vals.get(f"{sk}_lfo{_li}_magnitude", "1.0") or 0.0)
                                    _lsus = float(vals.get(f"{sk}_lfo{_li}_sustain", "1.0") or 0.0)
                                    if (_md * _lmag) > 0.45 and _lsus > 0.05:
                                        reasons.append(f"pitch_mod_warp({_ptag}=+-{_md * _lmag:.2f}st)")
                                        break
                    # Catch strong sub-octave FM (`fm_switch in {1,2,3}` with `fm_depth > -20 dB` and
                    # modulator `octave < 0`, e.g. VHS Organ / Fifths 1): modulating f0 by 0.5*f0 generates
                    # strong half-integer sidebands at 1.5*f0 (+7st), 2.5*f0 (+4st major 3rd), 3.5*f0 (+10st)!
                    _fm_sw = int(float(vals.get(f"{sk}_fm_switch", "0") or 0))
                    _fm_dep = float(vals.get(f"{sk}_fm_depth", "-60.0") or -60.0)
                    if _fm_sw in (1, 2, 3) and _fm_dep > -20.0 and (1 in audible_oscs):
                        _fm_mods = (2,) if _fm_sw == 1 else (2, 3)
                        for _moi in _fm_mods:
                            _moo = int(round(float(vals.get(f"{sk}_osc{_moi}_octave", "0") or 0)))
                            if _moo < 0:
                                reasons.append(f"sub_octave_fm({sk}_osc{_moi}_oct={_moo},depth={_fm_dep:.1f}dB)")
                                break
                    if audible_oscs:
                        any_active_osc_anywhere = True
                    else:
                        continue
                    env_sus = float(vals.get(f"{sk}_env1_sustain", "1.0") or 1.0)
                    env_dec = float(vals.get(f"{sk}_env1_decay", "0.0") or 0.0)
                    for oi in audible_oscs:
                        op = float(vals.get(f"{sk}_osc{oi}_pitch", "0.0") or 0.0)
                        oo = float(vals.get(f"{sk}_osc{oi}_octave", "0.0") or 0.0)
                        rem = abs(op) % 12.0
                        dist_oct = min(rem, 12.0 - rem)
                        if dist_oct > 0.35:
                            tot_st = 12.0 * oo + op
                            # Surge XT env_decay is log2(seconds): -4.2 == 54 ms brief tine click
                            # (previous -0.30 == 812 ms let sustained +28 st major-3rd Scene B leak!)
                            is_hi_tine_click = (tot_st >= 24.0) and (env_sus <= 0.05) and (env_dec <= -4.2)
                            if not is_hi_tine_click:
                                reasons.append(f"parallel_interval({sk}_osc{oi}={op:+.2f}st)")
                if not any_active_osc_anywhere:
                    reasons.append("noise_only_no_osc")
    except Exception:
        pass

    base_res = {"ok": len(reasons) == 0, "is_mono": is_mono_patch, "mono_reason": mono_reason, "reasons": reasons}
    _SURGE_FXP_INTEGRITY_CACHE[key] = base_res
    if (not allow_mono) and is_mono_patch:
        _r = list(reasons)
        _mr = mono_reason or "monophonic_polymode"
        if _mr not in _r:
            _r.append(_mr)
        return {"ok": False, "is_mono": True, "reasons": _r}
    return base_res


def canonicalize_engine(engine_name: str | None) -> str:
    if not engine_name:
        return "surge"
    low = str(engine_name).strip().lower()
    if low in ENGINE_ALIASES:
        return ENGINE_ALIASES[low]
    for k, v in ENGINE_ALIASES.items():
        if k in low:
            return v
    return low


def _get_band_proj(sr: int, frame: int = FRAME) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (int(sr), int(frame))
    cached = _BAND_MAT_CACHE.get(key)
    if cached is not None:
        return cached
    freqs = np.fft.rfftfreq(frame, d=1.0 / float(sr))
    mat = np.zeros((len(freqs), N_BANDS), dtype=np.float32)
    for bi, (lo, hi) in enumerate(zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])):
        mat[(freqs >= lo) & (freqs < hi), bi] = 1.0
    win = np.hanning(frame).astype(np.float32)
    res = (mat, win, freqs.astype(np.float64))
    _BAND_MAT_CACHE[key] = res
    return res


def _safe_shares(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tot = float(np.sum(arr))
    if tot <= 1e-18:
        return np.full_like(arr, 1.0 / max(1, len(arr)), dtype=np.float64)
    return arr / tot


def _log_norm_9bands(bands9: np.ndarray) -> np.ndarray:
    """Log-normalize 9-band energy shares into [0, 1] with -40 dB perceptual floor (1e-4)."""
    b = _safe_shares(bands9)
    # log10(max(b, 1e-4)) in [-4, 0] -> mapped linearly to [0, 1]
    return (np.log10(np.maximum(b, BAND_FLOOR)) + 4.0) * 0.25


def _spectral_proxies_from_9bands(bands9: np.ndarray) -> tuple[float, float]:
    """Deterministic spectral centroid proxy [0, 1] and flatness proxy [0, 1] from 9-band shares."""
    b = _safe_shares(bands9)
    centroid_proxy = float(np.dot(b, BAND_LOG2_NORM))
    b_clamped = np.maximum(b, BAND_FLOOR)
    geo_mean = float(np.exp(np.mean(np.log(b_clamped))))
    arith_mean = float(np.mean(b_clamped))
    flatness_proxy = float(np.clip(geo_mean / max(arith_mean, 1e-12), 0.0, 1.0))
    return centroid_proxy, flatness_proxy


def _acoustic_stability_descriptors(
    bands9: np.ndarray,
    phase_weights: np.ndarray,
    tail_s: float,
    motion: float,
    pitch: float,
) -> tuple[float, float, float, float]:
    """
    Zero-keyword physics descriptors computed identically for catalog probes and target audio:
      1. `fund_presence_ratio`: energy share in the fundamental band containing `f0(pitch)`
         (catches octave-shifted patches like Retroctave that omit fundamental energy).
      2. `octave_centroid_offset`: `log2(spectral_centroid_hz / f0)` clamped to `[-1.5, 4.0]`.
      3. `sustain_tail_duty`: sustain+tail share scaled by `tail_s` (separates sustained pads/shimmers
         from staccato/fast-decay patches).
      4. `staccato_chop_index`: front-loaded attack burst * internal modulation energy.
    """
    b = _safe_shares(bands9)
    pw = _safe_shares(phase_weights)
    f0 = 440.0 * (2.0 ** ((float(np.clip(pitch, 12.0, 115.0)) - 69.0) / 12.0))
    # Fundamental band energy: exact band containing f0 + soft 0.25 spill if within 20% of edge
    e_fund = 0.0
    for bi in range(N_BANDS):
        lo = BAND_EDGES_HZ[bi]
        hi = BAND_EDGES_HZ[bi + 1]
        if lo <= f0 < hi:
            e_fund += float(b[bi])
            if bi > 0 and f0 < lo * 1.20:
                e_fund += 0.25 * float(b[bi - 1])
            if bi + 1 < N_BANDS and f0 > hi * 0.80:
                e_fund += 0.25 * float(b[bi + 1])
            break
    fund_ratio = float(np.clip(e_fund, 0.0, 1.0))

    log2_cent = float(np.dot(b, np.log2(BAND_CENTERS_HZ)))
    oct_offset = float(np.clip(log2_cent - math.log2(max(f0, 20.0)), -1.5, 4.0))

    pw0 = float(pw[0]) if len(pw) > 0 else 0.10
    pw1 = float(pw[1]) if len(pw) > 1 else 0.75
    pw2 = float(pw[2]) if len(pw) > 2 else 0.15
    tail_scale = float(np.clip(max(0.0, float(tail_s)) / 0.85, 0.25, 1.35))
    sustain_duty = float(np.clip(((pw1 + 1.4 * pw2) / (pw0 + pw1 + 1.4 * pw2 + 1e-6)) * tail_scale, 0.0, 1.5))

    mot_c = max(0.0, min(0.5, float(motion)))
    chop_idx = float(math.log1p(pw0 * (1.0 + 25.0 * mot_c) * 6.0))
    return fund_ratio, oct_offset, sustain_duty, chop_idx


def _assemble_raw_vector(
    bands: Sequence[float] | np.ndarray,
    attack_bands: Sequence[float] | np.ndarray,
    sustain_bands: Sequence[float] | np.ndarray,
    tail_bands: Sequence[float] | np.ndarray,
    phase_weights: Sequence[float] | np.ndarray,
    attack_s: float,
    tail_s: float,
    motion: float,
    stereo_side_share: float,
    level_drop_db: float,
    pitch: float,
    chord: float,
) -> np.ndarray:
    b_overall = _safe_shares(np.asarray(bands, dtype=np.float64))
    b_atk = _safe_shares(np.asarray(attack_bands, dtype=np.float64))
    b_sus = _safe_shares(np.asarray(sustain_bands, dtype=np.float64))
    b_tail = _safe_shares(np.asarray(tail_bands, dtype=np.float64))
    pw = _safe_shares(np.asarray(phase_weights, dtype=np.float64))
    cent_proxy, flat_proxy = _spectral_proxies_from_9bands(b_overall)
    fund_ratio, oct_offset, sustain_duty, chop_idx = _acoustic_stability_descriptors(
        b_overall, pw, tail_s, motion, pitch
    )

    raw = np.empty(EMBEDDING_DIM, dtype=np.float32)
    raw[0:9] = _log_norm_9bands(b_overall)
    raw[9:18] = _log_norm_9bands(b_atk)
    raw[18:27] = _log_norm_9bands(b_sus)
    raw[27:36] = _log_norm_9bands(b_tail)
    raw[36:39] = pw[:3]
    raw[39] = math.log1p(max(0.0, min(2.0, float(attack_s))) * 20.0)
    raw[40] = math.log1p(max(0.0, min(3.0, float(tail_s))) * 3.0)
    raw[41] = math.log1p(max(0.0, min(0.5, float(motion))) * 50.0)
    raw[42] = float(np.clip(float(stereo_side_share), 0.0, 1.0))
    raw[43] = float(np.clip(max(0.0, float(level_drop_db)), 0.0, 36.0) / 12.0)
    raw[44] = float(np.clip(cent_proxy, 0.0, 1.0))
    raw[45] = float(np.clip(flat_proxy, 0.0, 1.0))
    raw[46] = float(np.clip(float(pitch), 0.0, 127.0) / 127.0)
    raw[47] = float(np.clip(float(chord), 0.0, 1.0))
    raw[48] = fund_ratio
    raw[49] = oct_offset
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def standardize_and_normalize(
    raw_vecs: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    feature_weights: np.ndarray = PERCEPTUAL_WEIGHTS,
) -> np.ndarray:
    """Apply catalog z-score standardization, perceptual weighting, and L2 normalization."""
    arr = np.asarray(raw_vecs, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    z = (arr - feature_mean[None, :]) / np.maximum(feature_std[None, :], 1e-4)
    # Soft-clip extreme out-of-distribution scalar z-scores (+/- 5 sigma) to prevent one feature hijacking cosine
    z = np.clip(z, -5.0, 5.0)
    w = z * feature_weights[None, :]
    norms = np.linalg.norm(w, axis=1, keepdims=True)
    out = np.divide(w, np.maximum(norms, 1e-8), dtype=np.float32)
    return out[0] if is_1d else out


def extract_probe_vector(
    probe: dict[str, Any],
    *,
    feature_mean: np.ndarray | None = None,
    feature_std: np.ndarray | None = None,
    feature_weights: np.ndarray = PERCEPTUAL_WEIGHTS,
    normalize: bool = True,
) -> np.ndarray:
    """
    Build the unified 48-dim multi-phase perceptual vector for a single catalog probe dict.
    When `feature_mean` and `feature_std` are supplied, returns the standardized, perceptually
    weighted, L2-normalized embedding; otherwise returns the raw (or weighted L2-normalized) vector.
    """
    bands = probe.get("bands") or ([1.0 / N_BANDS] * N_BANDS)
    atk_b = probe.get("attack_bands") or bands
    sus_b = probe.get("sustain_bands") or bands
    tail_b = probe.get("tail_bands") or sus_b
    pw = list(probe.get("phase_weights") or [0.10, 0.75, 0.15])
    atk_s = float(probe.get("attack_s", 0.02))
    tail_s = float(probe.get("tail_s", 0.50))

    # Physics-driven preroll-latency sanitizer (100% engine-agnostic!):
    # A fast-attack sound (attack_s < 80 ms) cannot physically have < 0.8% energy in 0-60 ms unless
    # sampler trigger latency delayed audio past the 60 ms slice (leaving residual noise/prior-note bleed
    # in `attack_bands`). When detected, restore `attack_bands` from `bands` and normalize `phase_weights`.
    if len(pw) >= 3 and float(pw[0]) < 0.008 and atk_s < 0.080:
        atk_b = bands
        gate_s = max(0.08, float(probe.get("gate_s", 0.50)))
        est_atk_w = float(np.clip(ATTACK_WINDOW_S / max(gate_s, ATTACK_WINDOW_S), 0.06, 0.20)) * max(0.35, 1.0 - atk_s / 0.10)
        rem_sus = max(0.05, float(pw[1]) - est_atk_w)
        pw = [est_atk_w, rem_sus, float(pw[2])]

    raw = _assemble_raw_vector(
        bands=bands,
        attack_bands=atk_b,
        sustain_bands=sus_b,
        tail_bands=tail_b,
        phase_weights=pw,
        attack_s=atk_s,
        tail_s=tail_s,
        motion=float(probe.get("motion", 0.01)),
        stereo_side_share=float(probe.get("stereo_side_share", 0.0)),
        level_drop_db=float(probe.get("level_drop_db", 0.0)),
        pitch=float(probe.get("pitch", 60.0)),
        chord=float(bool(probe.get("chord", False))),
    )
    if feature_mean is not None and feature_std is not None:
        return standardize_and_normalize(raw, feature_mean, feature_std, feature_weights)
    if normalize:
        w = raw * feature_weights
        nrm = float(np.linalg.norm(w))
        return (w / max(nrm, 1e-8)).astype(np.float32)
    return raw


# =============================================================================
# FAST MIDI & REAL-AUDIO MULTI-PHASE FEATURE EXTRACTION
# =============================================================================
@dataclass(frozen=True)
class SimpleNote:
    start: float
    end: float
    pitch: int
    velocity: int = 90


def parse_midi_notes_fast(midi_path: Path | str) -> list[SimpleNote]:
    """Parse all non-drum MIDI note events cleanly into sorted `(start, end, pitch, velocity)`."""
    mid = mido.MidiFile(str(midi_path))
    pending: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    notes: list[SimpleNote] = []
    t_cur = 0.0
    for msg in mid:
        t_cur += float(msg.time)
        if msg.type not in ("note_on", "note_off"):
            continue
        ch = int(getattr(msg, "channel", 0))
        if ch == 9:
            continue
        p = int(msg.note)
        if msg.type == "note_on" and int(msg.velocity) > 0:
            pending[(ch, p)].append((t_cur, int(msg.velocity)))
        else:
            stack = pending.get((ch, p))
            if stack:
                s0, v0 = stack.pop(0)
                if t_cur > s0 + 0.005:
                    notes.append(SimpleNote(s0, t_cur, p, v0))
    for (_, p), stack in pending.items():
        for s0, v0 in stack:
            notes.append(SimpleNote(s0, max(t_cur, s0 + 0.25), p, v0))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _coerce_midi_notes(midi_notes: Any) -> list[SimpleNote]:
    if midi_notes is None:
        return []
    if isinstance(midi_notes, (str, Path)):
        p = Path(midi_notes)
        return parse_midi_notes_fast(p) if p.is_file() else []
    out: list[SimpleNote] = []
    for item in midi_notes:
        if isinstance(item, SimpleNote):
            out.append(item)
        elif hasattr(item, "start") and hasattr(item, "end") and hasattr(item, "pitch"):
            out.append(SimpleNote(
                float(item.start),
                float(item.end),
                int(item.pitch),
                int(getattr(item, "velocity", 90)),
            ))
        elif isinstance(item, dict):
            s0 = float(item.get("start", item.get("start_s", 0.0)))
            s1 = float(item.get("end", item.get("end_s", s0 + 0.25)))
            out.append(SimpleNote(
                s0, max(s1, s0 + 0.01),
                int(item.get("pitch", item.get("note", 60))),
                int(item.get("velocity", item.get("vel", 90))),
            ))
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            s0, s1, p = float(item[0]), float(item[1]), int(item[2])
            v = int(item[3]) if len(item) >= 4 else 90
            out.append(SimpleNote(s0, max(s1, s0 + 0.01), p, v))
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def _group_note_events(notes: list[SimpleNote], onset_tol_s: float = 0.035) -> tuple[list[dict[str, Any]], float]:
    """
    Group near-simultaneous MIDI notes into rhythmic onset events and compute chord_share
    (exact same logic as `sound_search.matching_context`).
    """
    if not notes:
        return [], 0.0
    n_notes = len(notes)
    chord_flags = [False] * n_notes
    for i, a in enumerate(notes):
        dur_a = a.end - a.start
        min_ovl = min(0.04, 0.25 * dur_a)
        for j in range(i + 1, n_notes):
            b = notes[j]
            if b.start >= a.end:
                break
            ovl = min(a.end, b.end) - b.start
            if (b.start - a.start) <= onset_tol_s or ovl >= min_ovl:
                chord_flags[i] = True
                chord_flags[j] = True
    chord_share = float(sum(chord_flags)) / float(n_notes)

    raw_groups: list[list[SimpleNote]] = []
    for n in notes:
        if raw_groups and (n.start - raw_groups[-1][0].start) <= onset_tol_s:
            raw_groups[-1].append(n)
        else:
            raw_groups.append([n])

    events: list[dict[str, Any]] = []
    for grp in raw_groups:
        s0 = min(n.start for n in grp)
        s1 = max(n.end for n in grp)
        pitches = [n.pitch for n in grp]
        events.append({
            "start": s0,
            "end": s1,
            "med_pitch": float(np.median(pitches)),
            "is_chord": len(grp) >= 2,
        })
    return events, chord_share


def _stft_9bands(ac_stereo: np.ndarray, sr: int, frame: int = FRAME, hop: int = HOP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized 9-band power STFT matching `sound_search.spectrum()` identically:
    Hanning window, FRAME=2048, HOP=512, stereo channel power summed, exact BAND_EDGES_HZ.
    Returns `(centers_s, bands9_frames, power_spec_mean)` where `bands9_frames` is `(n_frames, 9)`.
    """
    n_samps = ac_stereo.shape[0]
    if n_samps < frame:
        ac_stereo = np.pad(ac_stereo, ((0, frame - n_samps), (0, 0)))
    mat, win, freqs = _get_band_proj(sr, frame)

    # Zero-copy strided frames: shape (n_frames, ch, frame) -> compute RFFT in float32 for speed
    x32 = np.ascontiguousarray(ac_stereo, dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x32, frame, axis=0)[::hop]  # (F, C, frame)
    centers = (np.arange(frames.shape[0], dtype=np.float64) * hop + frame * 0.5) / float(sr)

    spec = np.fft.rfft(frames * win[None, None, :], axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).sum(axis=1)  # (F, n_bins) float32
    bands9 = (power @ mat).astype(np.float64)  # (F, 9)
    return centers, bands9, power


def _detect_audio_onsets(centers: np.ndarray, bands9: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """Fast log-9-band spectral-flux onset picker when MIDI notes are absent."""
    n_fr = len(centers)
    if n_fr < 4:
        return []
    frame_pow = bands9.sum(axis=1)
    pk = float(np.max(frame_pow))
    if pk <= 1e-12:
        return []
    log_b = np.log1p(1000.0 * bands9 / pk)
    flux = np.sum(np.maximum(0.0, np.diff(log_b, axis=0, prepend=log_b[:1])), axis=1)
    # Local adaptive threshold
    med_f = float(np.median(flux))
    p85_f = float(np.percentile(flux, 85))
    thr = max(med_f + 0.35 * (p85_f - med_f), p85_f * 0.55, 1e-4)
    min_sep_fr = max(2, int(round(0.090 * sr / HOP)))

    onsets: list[int] = []
    last_i = -min_sep_fr
    for i in range(1, n_fr - 1):
        if i - last_i < min_sep_fr:
            continue
        if frame_pow[i] < pk * 1e-3:
            continue
        if flux[i] >= thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            onsets.append(i)
            last_i = i

    if not onsets:
        # Fallback: first audible frame as a single continuous event
        aud = np.flatnonzero(frame_pow >= pk * 1e-3)
        if len(aud):
            onsets = [int(aud[0])]
        else:
            return []

    seg_end = float(centers[-1] + FRAME / (2.0 * sr))
    events: list[dict[str, Any]] = []
    for idx_o, fi in enumerate(onsets):
        t0 = max(0.0, float(centers[fi] - FRAME / (2.0 * sr)))
        t_next = float(centers[onsets[idx_o + 1]]) if (idx_o + 1) < len(onsets) else seg_end
        t_gate = min(t_next, t0 + SUSTAIN_CAP_S)
        events.append({"start": t0, "end": t_gate, "med_pitch": None, "is_chord": False})
    return events


def _estimate_pitch_from_power(power_frames: np.ndarray, active_mask: np.ndarray, sr: int, frame: int = FRAME) -> float:
    """Fallback fundamental MIDI pitch estimator when MIDI notes are absent."""
    _, _, freqs = _get_band_proj(sr, frame)
    p_act = power_frames[active_mask] if np.any(active_mask) else power_frames
    if len(p_act) == 0:
        return 60.0
    mean_p = np.mean(p_act, axis=0).astype(np.float64)
    valid = (freqs >= 32.0) & (freqs <= 4200.0)
    if not np.any(valid):
        return 60.0
    fv = freqs[valid]
    pv = mean_p[valid]
    pk = float(np.max(pv))
    if pk <= 1e-18:
        return 60.0
    # Pick lowest strong peak (>= 25% of global max) to approximate fundamental over harmonics
    strong = np.flatnonzero(pv >= pk * 0.25)
    f0 = float(fv[strong[0]]) if len(strong) else float(fv[int(np.argmax(pv))])
    midi_p = 69.0 + 12.0 * math.log2(max(f0, 20.0) / 440.0)
    return float(np.clip(midi_p, 24.0, 96.0))


def extract_audio_regime_vector(
    audio_stereo: np.ndarray,
    sr: int = RATE,
    midi_notes: Any = None,
    t_start: float = 0.0,
    t_end: float | None = None,
    *,
    feature_mean: np.ndarray | None = None,
    feature_std: np.ndarray | None = None,
    feature_weights: np.ndarray = PERCEPTUAL_WEIGHTS,
    normalize: bool = True,
    return_features: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Extract the EXACT SAME 48-dim multi-phase perceptual vector directly from a real target audio
    stem segment `[t_start, t_end]`, splitting note attacks (0-60 ms), sustain body (60-350 ms),
    and release/tail using real MIDI notes or audio onsets.
    """
    arr = np.asarray(audio_stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    elif arr.shape[1] == 1:
        arr = np.column_stack([arr[:, 0], arr[:, 0]])

    n_total = arr.shape[0]
    i0 = max(0, int(round(float(t_start) * sr)))
    i1 = n_total if t_end is None else min(n_total, int(round(float(t_end) * sr)))
    if i1 <= i0:
        i0, i1 = 0, n_total
    seg = arr[i0:i1]
    seg_t0 = i0 / float(sr)
    seg_dur = len(seg) / float(sr)
    seg_t1 = seg_t0 + seg_dur

    # Remove DC offset identically to `sound_search.describe_audio`
    ac = seg - np.mean(seg, axis=0, keepdims=True)
    centers, bands9, power_spec = _stft_9bands(ac, sr, frame=FRAME, hop=HOP)
    frame_pow = bands9.sum(axis=1)
    peak_pow = float(np.max(frame_pow)) if len(frame_pow) else 0.0

    if peak_pow <= 1e-12 or len(seg) < 64:
        zero_feats = {
            "is_silent": True,
            "start_s": round(seg_t0, 3),
            "end_s": round(seg_t1, 3),
            "bands": [1.0 / N_BANDS] * N_BANDS,
            "attack_bands": [1.0 / N_BANDS] * N_BANDS,
            "sustain_bands": [1.0 / N_BANDS] * N_BANDS,
            "tail_bands": [1.0 / N_BANDS] * N_BANDS,
            "phase_weights": [0.10, 0.75, 0.15],
            "attack_s": 0.02,
            "tail_s": 0.35,
            "motion": 0.0,
            "stereo_side_share": 0.0,
            "level_drop_db": 0.0,
            "med_pitch": 60.0,
            "chord_share": 0.0,
            "centroid_hz": 500.0,
            "fund_presence_ratio": 0.5,
            "sustain_tail_duty": 0.7,
            "n_events": 0,
        }
        raw = _assemble_raw_vector(
            zero_feats["bands"], zero_feats["attack_bands"], zero_feats["sustain_bands"],
            zero_feats["tail_bands"], zero_feats["phase_weights"],
            0.02, 0.35, 0.0, 0.0, 0.0, 60.0, 0.0,
        )
        vec = (
            standardize_and_normalize(raw, feature_mean, feature_std, feature_weights)
            if (feature_mean is not None and feature_std is not None)
            else (raw / max(float(np.linalg.norm(raw)), 1e-8)).astype(np.float32) if normalize else raw
        )
        return (vec, zero_feats) if return_features else vec

    # Active frames threshold (audible frames >= -30 dB re P95 frame power, never diluted by rest silence)
    p95_pow = float(np.percentile(frame_pow, 95))
    audible = frame_pow >= max(p95_pow * 1e-3, peak_pow * 1e-4)
    if not np.any(audible):
        audible = frame_pow >= peak_pow * 1e-4
    if not np.any(audible):
        audible[:] = True

    overall_b = _safe_shares(bands9[audible].sum(axis=0))

    # Parse MIDI notes overlapping [seg_t0, seg_t1] and shift to segment-local time
    all_notes = _coerce_midi_notes(midi_notes)
    local_notes: list[SimpleNote] = []
    if all_notes:
        for n in all_notes:
            if n.end > seg_t0 + 0.01 and n.start < seg_t1 - 0.01:
                ls = max(0.0, n.start - seg_t0)
                le = min(seg_dur, n.end - seg_t0)
                if le > ls + 0.008:
                    local_notes.append(SimpleNote(ls, le, n.pitch, n.velocity))

    if local_notes:
        events, chord_share = _group_note_events(local_notes, onset_tol_s=0.035)
        med_pitch = float(np.median([n.pitch for n in local_notes]))
        has_midi = True
    else:
        events = _detect_audio_onsets(centers, bands9, sr)
        med_pitch = _estimate_pitch_from_power(power_spec, audible, sr, frame=FRAME)
        chord_share = 0.0
        has_midi = False

    # Fast 1 ms power envelope (identical granularity to `sound_search.describe_audio`)
    step = max(1, sr // 1000)
    ac32 = np.ascontiguousarray(ac, dtype=np.float32)
    n_ms = len(ac32) // step
    if n_ms >= 1:
        sq = (ac32[: n_ms * step, 0] * ac32[: n_ms * step, 0] + ac32[: n_ms * step, 1] * ac32[: n_ms * step, 1]) * 0.5
        env_1ms = sq.reshape(n_ms, step).mean(axis=1, dtype=np.float64)
    else:
        env_1ms = np.array([float(np.mean(ac * ac))], dtype=np.float64)
    env_max = float(np.max(env_1ms)) if len(env_1ms) else 1e-12
    ms_per_step = step / float(sr)

    # Accumulate multi-phase spectra, probe-equivalent phase weights, attack_s, tail_s, and intra-note motion
    e_atk = np.zeros(N_BANDS, dtype=np.float64)
    e_sus = np.zeros(N_BANDS, dtype=np.float64)
    e_tail = np.zeros(N_BANDS, dtype=np.float64)
    pw_accum = np.zeros(3, dtype=np.float64)
    attack_times: list[float] = []
    tail_times: list[float] = []
    motion_vals: list[float] = []

    n_ev = len(events)
    if n_ev > 0:
        for idx_e, ev in enumerate(events):
            t0 = float(ev["start"])
            t_gate = float(ev["end"])
            t_next = float(events[idx_e + 1]["start"]) if (idx_e + 1) < n_ev else seg_dur
            # Probe-equivalent gate (<= 0.50 s) ensures held 2-4 s chords measure decay apples-to-apples
            # against 0.50-0.60 s catalog probes (instead of waiting until after natural decay has finished!).
            t_ref_gate = min(t_gate, t0 + PROBE_EQUIV_GATE_S, t_next)
            t_tail_end = min(max(t_ref_gate, t_next - 0.025), t_ref_gate + PROBE_EQUIV_TAIL_S)

            # Frame index lookups via binary search (O(log F) per event!)
            atk_end = min(t0 + ATTACK_WINDOW_S, t_ref_gate)
            sus_end = min(t_ref_gate, t0 + SUSTAIN_CAP_S)

            f_s = int(np.searchsorted(centers, t0))
            f_a = int(np.searchsorted(centers, atk_end))
            f_su = int(np.searchsorted(centers, sus_end))
            f_rg = int(np.searchsorted(centers, t_ref_gate))
            f_te = int(np.searchsorted(centers, t_tail_end))
            f_g = int(np.searchsorted(centers, min(t_gate, t_next)))

            # Attack (0-60 ms onset)
            if f_a <= f_s and f_s < len(centers):
                f_a = min(len(centers), f_s + 1)
            ev_atk = bands9[f_s:f_a].sum(axis=0) if f_a > f_s else np.zeros(N_BANDS)

            # Sustain body (60-350 ms) & probe-equivalent sustain (60 ms .. min(gate, 500 ms))
            ev_sus = bands9[f_a:f_su].sum(axis=0) if f_su > f_a else np.zeros(N_BANDS)
            ev_sus_pw = bands9[f_a:f_rg].sum(axis=0) if f_rg > f_a else ev_sus

            # Tail / release / late decay (probe-equivalent post-gate window, guarded 25 ms before next onset!)
            if f_te > f_rg:
                tail_slice = bands9[f_rg:f_te]
                tail_aud = audible[f_rg:f_te]
                ev_tail = tail_slice[tail_aud].sum(axis=0) if np.any(tail_aud) else np.zeros(N_BANDS)
            elif f_g > f_su:
                tail_slice = bands9[f_su:f_g]
                tail_aud = audible[f_su:f_g]
                ev_tail = tail_slice[tail_aud].sum(axis=0) if np.any(tail_aud) else np.zeros(N_BANDS)
            else:
                ev_tail = np.zeros(N_BANDS)

            # Only weight events that actually carry audible energy in the audio stem
            ev_tot = float(ev_atk.sum() + ev_sus_pw.sum() + ev_tail.sum())
            if ev_tot < peak_pow * 1e-4:
                continue

            # Legato-continuation guard: if audio was ALREADY sustained right before `t0` (>=45% of
            # the 0-60 ms onset energy), this MIDI event is a continuous pad/shimmer continuation,
            # not a percussive staccato strike — classify its energy as sustain rather than attack!
            _is_legato_cont = False
            if idx_e > 0 and len(env_1ms) >= 40:
                _ms_t0 = int(round(t0 / ms_per_step))
                _pre_a = max(0, _ms_t0 - 30)
                _pre_b = max(_pre_a + 1, _ms_t0)
                _post_b = min(len(env_1ms), _ms_t0 + 60)
                if _pre_b > _pre_a and _post_b > _ms_t0:
                    _pre_e = float(np.mean(env_1ms[_pre_a:_pre_b]))
                    _post_e = float(np.mean(env_1ms[_ms_t0:_post_b]))
                    if _post_e > 1e-12 and (_pre_e / _post_e) >= 0.45:
                        _is_legato_cont = True

            e_atk += ev_atk
            e_sus += ev_sus
            e_tail += ev_tail
            if _is_legato_cont:
                pw_accum[1] += float(ev_atk.sum()) + float(ev_sus_pw.sum())
            else:
                pw_accum[0] += float(ev_atk.sum())
                pw_accum[1] += float(ev_sus_pw.sum())
            pw_accum[2] += float(ev_tail.sum())

            # Intra-note spectral flux (`motion`) — excludes inter-note pitch jumps!
            f_in_end = min(f_g, f_s + int(round(1.0 * sr / HOP)))
            if f_in_end - f_s >= 3:
                sub_b = bands9[f_s:f_in_end]
                sub_p = sub_b.sum(axis=1)
                sub_pk = float(np.max(sub_p))
                if sub_pk > peak_pow * 1e-4:
                    sub_aud = sub_b[sub_p >= sub_pk * 1e-3]
                    if len(sub_aud) >= 2:
                        frac = sub_aud / np.maximum(sub_aud.sum(axis=1, keepdims=True), 1e-18)
                        motion_vals.append(float(np.abs(np.diff(frac, axis=0)).mean()))

            # 1 ms Attack rise time (10% -> 90% amplitude = 1% -> 81% power), scanned BACKWARDS from peak
            # so early MIDI timestamps or pre-onset residual bleed never falsely inflate rise time!
            e0_i = max(0, int(round(t0 / ms_per_step)))
            e_gate_i = min(len(env_1ms), max(e0_i + 4, int(round(min(t_gate, t0 + 0.70, t_next) / ms_per_step))))
            ev_env = env_1ms[e0_i:e_gate_i]
            if len(ev_env) >= 4:
                # 5 ms causal smoothing removes low-frequency (<80 Hz) single-cycle squared-wave ripple
                if len(ev_env) >= 5:
                    k5 = np.ones(5, dtype=np.float64) * 0.2
                    ev_sm = np.convolve(ev_env, k5, mode="same")
                else:
                    ev_sm = ev_env
                pk_rel = int(np.argmax(ev_sm))
                ev_pk = float(ev_sm[pk_rel])
                if ev_pk >= env_max * 1e-3:
                    pre_lo = max(0, e0_i - 15)
                    pre_seg = env_1ms[pre_lo : e0_i + pk_rel + 1]
                    baseline = float(np.percentile(pre_seg[: max(1, min(len(pre_seg), 20))], 15)) if len(pre_seg) else 0.0
                    if baseline < ev_pk * 0.50:
                        span = max(ev_pk - baseline, 1e-18)
                        thr10 = baseline + 0.01 * span
                        thr90 = baseline + 0.81 * span
                        # Walk backward from peak to find the actual launch point below 1% power
                        pre_pk = ev_sm[: pk_rel + 1]
                        lows = np.flatnonzero(pre_pk <= thr10)
                        i10 = int(lows[-1]) if len(lows) else 0
                        hi_after = np.flatnonzero(pre_pk[i10:] >= thr90)
                        i90 = i10 + int(hi_after[0]) if len(hi_after) else pk_rel
                        attack_times.append(max(0.0, float((i90 - i10) * ms_per_step)))

            # 1 ms Probe-Equivalent Tail Duration (measured from `t_ref_gate` with 25 ms guard before `t_next`)
            e_rel_0 = min(len(env_1ms), int(round(t_ref_gate / ms_per_step)))
            e_rel_1 = min(len(env_1ms), int(round(t_tail_end / ms_per_step)))
            gap_s = (e_rel_1 - e_rel_0) * ms_per_step
            if gap_s >= 0.05 and len(ev_env) >= 4:
                ev_pk = float(np.max(ev_env))
                if ev_pk >= env_max * 1e-3:
                    rel_env = env_1ms[e_rel_0:e_rel_1]
                    if len(rel_env) >= 5:
                        rel_sm = np.convolve(rel_env, np.ones(5, dtype=np.float64) * 0.2, mode="same")
                    else:
                        rel_sm = rel_env
                    below = np.flatnonzero(rel_sm < ev_pk * 1e-4)
                    if len(below) and int(below[0]) > 0:
                        tail_times.append(float(int(below[0]) * ms_per_step))
                    elif len(below) and int(below[0]) == 0:
                        # Already decayed below -40 dB before t_ref_gate -> short percussive/tight release
                        tail_times.append(0.015)
                    else:
                        # Still audible across the safe tail slice -> extrapolate exponential decay slope
                        start_e = max(float(rel_sm[0]), ev_pk * 1e-5)
                        min_idx = int(np.argmin(rel_sm))
                        end_e = max(float(rel_sm[min_idx]), ev_pk * 1e-5)
                        dt_s = max(0.02, float(min_idx) * ms_per_step)
                        drop_db = max(0.0, 10.0 * math.log10(start_e / end_e))
                        if drop_db >= 2.5:
                            # Remaining dB down to -40 dB re ev_pk from start_e
                            cur_below_pk = max(0.0, 10.0 * math.log10(ev_pk / start_e))
                            rem_db = max(2.0, 40.0 - cur_below_pk)
                            est = float(np.clip(rem_db * dt_s / drop_db, 0.03, 1.50))
                            tail_times.append(est)
                        elif gap_s >= 0.25:
                            # Held flat across >= 250 ms safe window -> genuinely sustained / long tail
                            tail_times.append(0.95)

    # Graceful fallbacks for continuous pads / drones with minimal gaps or rapid legato
    atk_b = _safe_shares(e_atk) if float(e_atk.sum()) > 1e-12 else overall_b
    sus_b = _safe_shares(e_sus) if float(e_sus.sum()) > 1e-12 else overall_b
    tail_b = _safe_shares(e_tail) if float(e_tail.sum()) > 1e-12 else sus_b

    if float(pw_accum.sum()) > 1e-12:
        phase_weights = _safe_shares(pw_accum)
    else:
        phase_weights = np.array([0.08, 0.78, 0.14], dtype=np.float64)

    if attack_times:
        attack_s = float(np.clip(np.median(attack_times), 0.0, 1.0))
    else:
        # Continuous pad/drone fallback: measure overall 10->90% rise of active envelope
        i10 = np.flatnonzero(env_1ms >= env_max * 0.01)
        i90 = np.flatnonzero(env_1ms >= env_max * 0.81)
        if len(i10) and len(i90) and int(i90[0]) >= int(i10[0]):
            attack_s = float(np.clip((int(i90[0]) - int(i10[0])) * ms_per_step, 0.0, 1.0))
        else:
            attack_s = 0.04

    if tail_times:
        tail_s = float(np.clip(np.median(tail_times), 0.0, 1.8))
    else:
        # Legato / continuous sustained stem: estimate from envelope duty cycle (p20/p90)
        aud_env = env_1ms[env_1ms >= env_max * 1e-4]
        if len(aud_env) >= 20:
            duty_db = 10.0 * math.log10(max(float(np.percentile(aud_env, 25)), 1e-12) / max(float(np.percentile(aud_env, 90)), 1e-12))
            # Flat legato sustain (duty_db ~ -4 dB) -> long tail ~ 0.90 s; choppy (-25 dB) -> short tail ~ 0.18 s
            tail_s = float(np.clip(0.95 * math.exp(duty_db / 14.0), 0.08, 1.15))
        else:
            tail_s = 0.65

    if motion_vals:
        motion = float(np.clip(np.median(motion_vals), 0.0, 0.30))
    else:
        aud_b = bands9[audible]
        if len(aud_b) >= 2:
            frac = aud_b / np.maximum(aud_b.sum(axis=1, keepdims=True), 1e-18)
            motion = float(np.clip(np.abs(np.diff(frac, axis=0)).mean(), 0.0, 0.30))
        else:
            motion = 0.005

    # Stereo side share on active samples (identical formula to `sound_search.describe_audio`)
    mid = ac.mean(axis=1)
    side = (ac[:, 0] - ac[:, 1]) * 0.5
    # Restrict to active frames so silent stereo dither/bleed never skews width
    act_samps = np.repeat(audible, HOP)[: len(mid)]
    if len(act_samps) < len(mid):
        act_samps = np.pad(act_samps, (0, len(mid) - len(act_samps)), constant_values=bool(audible[-1]))
    m_act = mid[act_samps]
    s_act = side[act_samps]
    denom = float(np.sum(m_act * m_act + s_act * s_act))
    stereo_side_share = float(np.sum(s_act * s_act) / denom) if denom > 1e-18 else 0.0

    # Target audio is audible at its played register, so ideal level_drop_db = 0.0
    level_drop_db = 0.0
    chord_val = float(chord_share) if has_midi else 0.0

    raw = _assemble_raw_vector(
        bands=overall_b,
        attack_bands=atk_b,
        sustain_bands=sus_b,
        tail_bands=tail_b,
        phase_weights=phase_weights,
        attack_s=attack_s,
        tail_s=tail_s,
        motion=motion,
        stereo_side_share=stereo_side_share,
        level_drop_db=level_drop_db,
        pitch=med_pitch,
        chord=chord_val,
    )
    if feature_mean is not None and feature_std is not None:
        vec = standardize_and_normalize(raw, feature_mean, feature_std, feature_weights)
    elif normalize:
        w = raw * feature_weights
        vec = (w / max(float(np.linalg.norm(w)), 1e-8)).astype(np.float32)
    else:
        vec = raw

    if not return_features:
        return vec

    cent_hz = float(np.dot(overall_b, BAND_CENTERS_HZ))
    _, _, sustain_duty_q, _ = _acoustic_stability_descriptors(overall_b, phase_weights, tail_s, motion, med_pitch)
    feats = {
        "is_silent": False,
        "start_s": round(seg_t0, 3),
        "end_s": round(seg_t1, 3),
        "bands": [round(float(x), 5) for x in overall_b],
        "attack_bands": [round(float(x), 5) for x in atk_b],
        "sustain_bands": [round(float(x), 5) for x in sus_b],
        "tail_bands": [round(float(x), 5) for x in tail_b],
        "phase_weights": [round(float(x), 4) for x in phase_weights],
        "attack_s": round(attack_s, 4),
        "tail_s": round(tail_s, 4),
        "motion": round(motion, 5),
        "stereo_side_share": round(stereo_side_share, 4),
        "level_drop_db": 0.0,
        "med_pitch": round(med_pitch, 1),
        "chord_share": round(chord_val, 3),
        "centroid_hz": round(cent_hz, 1),
        "fund_presence_ratio": round(float(raw[48]), 4),
        "sustain_tail_duty": round(float(sustain_duty_q), 4),
        "n_events": n_ev,
    }
    return vec, feats


def discover_contrasting_regimes(
    audio_stereo: np.ndarray,
    sr: int = RATE,
    seg_s: float = 6.0,
    max_regimes: int = 3,
) -> list[dict[str, Any]]:
    """
    Fast vectorized scan across 100.0% of `audio_stereo` (~3 ms for a 4-minute stem!)
    picking up to `max_regimes` non-overlapping contrasting active windows:
      1. `loudest` (highest active energy)
      2. `timbre_contrast` (largest log spectral-centroid divergence from #1)
      3. `quiet_active` (quietest musical window still >= -20 dB of peak energy)
    """
    arr = np.asarray(audio_stereo, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    n = len(mono)
    total_s = n / float(sr)
    if total_s <= seg_s * 1.5 or max_regimes <= 1:
        return [{"label": "full", "start_s": 0.0, "end_s": round(total_s, 3), "dur_s": round(total_s, 3)}]

    seg_sec = int(max(2, round(seg_s)))
    n_sec = int(n // sr)
    if n_sec < seg_sec:
        return [{"label": "full", "start_s": 0.0, "end_s": round(total_s, 3), "dur_s": round(total_s, 3)}]

    # Reshape into 1-second blocks and compute exact per-second energy & 2-slice FFT centroid in ONE batched RFFT
    blk_1s = mono[: n_sec * sr].reshape(n_sec, sr)
    sec_e = np.mean(blk_1s * blk_1s, axis=1, dtype=np.float64)

    nfft = FRAME
    win = np.hanning(nfft).astype(np.float32)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    mv = (freqs >= 40.0) & (freqs <= 12000.0)
    f_mv = freqs[mv]

    # Sample 3 evenly spaced FFT slices inside every 1-second block -> vectorized batched RFFT
    off1 = max(0, sr // 4 - nfft // 2)
    off2 = max(0, sr // 2 - nfft // 2)
    off3 = max(0, (3 * sr) // 4 - nfft // 2)
    slices = np.stack(
        [blk_1s[:, off1 : off1 + nfft], blk_1s[:, off2 : off2 + nfft], blk_1s[:, off3 : off3 + nfft]],
        axis=1,
    )  # (n_sec, 3, nfft)
    sp = np.fft.rfft(slices * win[None, None, :], axis=-1)
    pw = (sp.real * sp.real + sp.imag * sp.imag).mean(axis=1)[:, mv].astype(np.float64)  # (n_sec, n_mv)
    num_c = pw @ f_mv
    den_c = pw.sum(axis=1)

    # Sliding window sum over `seg_sec` seconds via cumsum (O(n_sec)!)
    cs_e = np.concatenate([[0.0], np.cumsum(sec_e)])
    cs_num = np.concatenate([[0.0], np.cumsum(num_c)])
    cs_den = np.concatenate([[0.0], np.cumsum(den_c)])

    w_e = (cs_e[seg_sec:] - cs_e[:-seg_sec]) / float(seg_sec)
    w_num = cs_num[seg_sec:] - cs_num[:-seg_sec]
    w_den = cs_den[seg_sec:] - cs_den[:-seg_sec]
    w_c = w_num / np.maximum(w_den, 1e-18)

    valid_idx = np.flatnonzero((w_e > 1e-10) & (w_den > 1e-12))
    if len(valid_idx) == 0:
        return [{"label": "full", "start_s": 0.0, "end_s": round(min(total_s, seg_s), 3), "dur_s": round(min(total_s, seg_s), 3)}]

    r1_i = int(valid_idx[int(np.argmax(w_e[valid_idx]))])
    e_max = float(w_e[r1_i])
    c1 = max(float(w_c[r1_i]), 40.0)
    picked: list[tuple[str, int]] = [("loudest", r1_i)]

    min_sep = max(seg_sec, int(round(seg_sec * 1.1)))
    pool1 = valid_idx[(w_e[valid_idx] >= e_max * 0.01) & (np.abs(valid_idx - r1_i) >= min_sep)]
    if max_regimes >= 2 and len(pool1) > 0:
        log_div = np.abs(np.log2(np.maximum(w_c[pool1], 40.0) / c1))
        r2_i = int(pool1[int(np.argmax(log_div))])
        picked.append(("timbre_contrast", r2_i))
        pool2 = pool1[np.abs(pool1 - r2_i) >= min_sep]
        if max_regimes >= 3 and len(pool2) > 0:
            r3_i = int(pool2[int(np.argmin(w_e[pool2]))])
            picked.append(("quiet_active", r3_i))

    picked.sort(key=lambda z: z[1])
    out: list[dict[str, Any]] = []
    for lbl, s_i in picked:
        t0 = float(s_i)
        t1 = min(total_s, t0 + float(seg_sec))
        out.append({"label": lbl, "start_s": round(t0, 3), "end_s": round(t1, 3), "dur_s": round(t1 - t0, 3)})
    return out


# =============================================================================
# INDEX BUILDER (master_catalog.json + Melodic SFZ Instruments)
# =============================================================================
def _patch_is_excluded(patch: dict[str, Any]) -> bool:
    lyr = patch.get("layer") if isinstance(patch.get("layer"), dict) else {}
    ident = " ".join(
        str(v or "")
        for v in (
            patch.get("name"), patch.get("surge_fxp"), patch.get("keyscape_patch"),
            patch.get("trilian_patch"), patch.get("sfz_path"), patch.get("state"),
            patch.get("patch"), lyr.get("patch"), lyr.get("sfz"),
        )
    ).lower()
    if any(bad in ident for bad in EXCLUDED_PATCH_SUBSTRINGS):
        return True
    tags = {str(t).lower() for t in (patch.get("tags") or [])}
    if tags & EXCLUDED_TAGS:
        return True
    return False


def _load_catalog_json(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() and p.suffix == ".json" and p.with_suffix(".json.gz").exists():
        p = p.with_suffix(".json.gz")
    if p.suffix == ".gz" or p.name.endswith(".json.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def _render_sfz_probe_note(inst: Any, pitches: tuple[int, ...], gate_s: float = 0.55, tail_s: float = 0.95) -> np.ndarray:
    """Fast direct multi-region SFZ probe synthesis using `MelodicSfzInstrument` regions."""
    sr = int(inst.sr)
    n_tot = int(round((gate_s + tail_s) * sr))
    n_gate = int(round(gate_s * sr))
    out = np.zeros((n_tot, 2), dtype=np.float64)
    vel_gain = (90.0 / 127.0) ** 1.35

    for p in pitches:
        regs = inst.match_regions(int(p), 90)
        if not regs:
            continue
        reg = regs[0]
        wav = inst._load_wav(reg["sample_path"])
        if len(wav) < 32:
            continue
        semi = (float(p) - float(reg["pitch_keycenter"])) + float(reg.get("tune_ct", 0.0)) / 100.0
        ratio = 2.0 ** (semi / 12.0)
        n_need = min(n_tot, max(32, int(len(wav) / max(ratio, 0.1))))
        idx = np.arange(n_need, dtype=np.float64) * ratio
        idx = np.clip(idx, 0.0, len(wav) - 1.0001)
        i0 = idx.astype(np.int64)
        frac = (idx - i0)[:, None]
        seg = wav[i0] * (1.0 - frac) + wav[i0 + 1] * frac

        # Smooth attack + release envelope matching SFZ opcodes
        atk_n = max(8, int(round(min(float(reg.get("atk_s", 0.02)), 0.15) * sr)))
        rel_n = max(32, int(round(min(float(reg.get("rel_s", 0.35)), tail_s) * sr)))
        env = np.ones(n_need, dtype=np.float64)
        a_len = min(atk_n, n_need)
        env[:a_len] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, a_len)))
        if n_need > n_gate:
            r_end = min(n_need, n_gate + rel_n)
            r_len = r_end - n_gate
            env[n_gate:r_end] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, r_len)))
            env[r_end:] = 0.0
        g = float(reg.get("gain", 1.0)) * vel_gain / math.sqrt(len(pitches))
        out[:n_need] += seg * (env[:, None] * g)
    return out


def _collect_melodic_sfz_patches(soundfonts_dir: Path) -> list[dict[str, Any]]:
    """Discover melodic SFZ libraries (strings, brass, etc.) and extract schema-v2 probes."""
    if not soundfonts_dir.is_dir():
        return []
    import sound_search as ss
    import sfz_melodic_engine as sme

    # Skip drum kit folders; keep all melodic SFZs (e.g., vsco2-ce-brass, vsco2-ce-strings, etc.)
    drum_dir_hints = ("drumkit", "drum_kit", "studio_kits", "percussion", "_kit")
    sfz_files: list[Path] = []
    for p in sorted(soundfonts_dir.rglob("*.sfz")):
        rel_low = str(p.relative_to(soundfonts_dir)).lower().replace("\\", "/")
        if any(h in rel_low for h in drum_dir_hints):
            continue
        sfz_files.append(p)

    patches: list[dict[str, Any]] = []
    for sfz_p in sfz_files:
        try:
            inst = sme.MelodicSfzInstrument(sfz_p, sr=RATE)
        except Exception:
            continue
        if not inst.regions:
            continue
        lo_k = min(int(r["lokey"]) for r in inst.regions)
        hi_k = max(int(r["hikey"]) for r in inst.regions)
        rel_sfz = str(sfz_p.relative_to(WORKSPACE_ROOT)).replace("\\", "/")
        tags = ["sfz"]
        # Pure MIDI geometry (zero filename/folder string matching!): any multi-octave instrument gets chord probes
        is_mono = (hi_k - lo_k) < 12

        cand_pitches = [p for p in (36, 48, 60, 72, 84) if (lo_k - 3) <= p <= (hi_k + 3)]
        if not cand_pitches:
            cand_pitches = [int(round(0.5 * (lo_k + hi_k)))]

        probes: list[dict[str, Any]] = []
        for pitch in cand_pitches:
            seg = _render_sfz_probe_note(inst, (pitch,), gate_s=0.55, tail_s=0.95)
            try:
                desc = ss.describe_audio(seg, RATE, 0.55)
            except ValueError:
                continue
            probes.append({
                "pitch": float(pitch),
                "velocity": 90,
                "chord": False,
                "gate_s": 0.55,
                **desc,
            })
            if not is_mono and pitch in (48, 60, 72) and (pitch + 7) <= (hi_k + 3):
                chord_p = (pitch, pitch + 4, pitch + 7)
                seg_c = _render_sfz_probe_note(inst, chord_p, gate_s=0.55, tail_s=0.95)
                try:
                    desc_c = ss.describe_audio(seg_c, RATE, 0.55)
                except ValueError:
                    continue
                probes.append({
                    "pitch": round(float(np.median(chord_p)), 1),
                    "velocity": 90,
                    "chord": True,
                    "gate_s": 0.55,
                    **desc_c,
                })

        if not probes:
            continue
        ss.attach_level_drops(probes)
        patches.append({
            "id": f"sfz__{sfz_p.parent.name.lower()}__{sfz_p.stem.lower()}",
            "name": f"{sfz_p.parent.name}/{sfz_p.stem}",
            "engine": "SFZ",
            "tags": tags,
            "sfz_path": rel_sfz,
            "monophonic": bool(is_mono),
            "probes": probes,
        })
    return patches


def _build_layer_descriptor(patch: dict[str, Any], canon_eng: str) -> dict[str, Any]:
    """Compact runnable layer descriptor matching `audio_patch_matcher.py` & `render_handoff.py`."""
    if canon_eng == "surge":
        return {
            "engine": "surge",
            "patch": patch.get("surge_fxp", ""),
            "name": patch.get("name", ""),
        }
    if canon_eng == "keyscape":
        return {
            "engine": "keyscape",
            "db": patch.get("keyscape_db", "Keyscape Library.db"),
            "patch": patch.get("keyscape_patch", ""),
            "transpose_st": int(patch.get("transpose_st", 0)),
            "name": patch.get("name", ""),
        }
    if canon_eng == "trilian":
        return {
            "engine": "trilian",
            "db": patch.get("trilian_db", "Trilian Library.db"),
            "patch": patch.get("trilian_patch", ""),
            "transpose_st": int(patch.get("transpose_st", 12)),
            "name": patch.get("name", ""),
        }
    if canon_eng == "tal":
        return {
            "engine": "tal",
            "plugin": patch.get("plugin_name", "TAL-NoiseMaker"),
            "preset": patch.get("preset", ""),
            "patch": patch.get("preset", patch.get("name", "")),
            "name": patch.get("name", ""),
        }
    if canon_eng == "dexed":
        return {
            "engine": "dexed",
            "plugin": patch.get("plugin_name", "Dexed"),
            "syx": patch.get("syx", ""),
            "voice": int(patch.get("voice", 0)),
            "patch": f"{patch.get('syx', '')}#{int(patch.get('voice', 0))}",
            "name": patch.get("name", ""),
        }
    if canon_eng == "kontakt":
        st_str = str(patch.get("state", "") or "").replace("\\", "/")
        if st_str:
            _st_p = Path(st_str) if Path(st_str).is_absolute() else (REPO / st_str)
            if (not _st_p.is_file()) and (REPO / "states" / "kontakt" / _st_p.name).is_file():
                st_str = f"states/kontakt/{_st_p.name}"
        art = str(patch.get("articulation", "sustain") or "sustain")
        p_raw = str(patch.get("patch") or "").replace("\\", "/")
        if p_raw and not p_raw.startswith("states/kontakt/") and st_str.startswith("states/kontakt/"):
            p_suffix = ("#" + p_raw.split("#", 1)[1]) if "#" in p_raw else ""
            p_raw = st_str + p_suffix
        p_key = p_raw or (f"{st_str}#{art}" if art != "sustain" and "#" not in st_str else st_str)
        desc_k: dict[str, Any] = {
            "engine": "kontakt",
            "plugin": patch.get("plugin_name", patch.get("engine", "Kontakt 8")),
            "state": st_str,
            "patch": p_key,
            "transpose_st": int(patch.get("transpose_st", 0)),
            "name": patch.get("name", ""),
            "is_amped": bool(patch.get("is_amped", "amped" in st_str.lower())),
            "articulation": art,
        }
        if patch.get("vel_range") is not None:
            desc_k["vel_range"] = list(patch["vel_range"])
        return desc_k
    if canon_eng == "sfz":
        return {
            "engine": "sfz",
            "sfz": patch.get("sfz_path", ""),
            "patch": patch.get("sfz_path", ""),
            "transpose_st": 0,
            "name": patch.get("name", ""),
        }
    return {"engine": canon_eng, "patch": patch.get("name", ""), "name": patch.get("name", "")}


def build_patch_embedding_index(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    out_npz: Path = DEFAULT_INDEX_NPZ,
    out_meta: Path = DEFAULT_INDEX_META,
    *,
    include_sfz: bool = True,
    soundfonts_dir: Path = DEFAULT_SOUNDFONTS_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Build the vectorized multi-phase perceptual embedding index from `master_catalog.json`
    (plus melodic SFZ libraries when `include_sfz=True`) and persist to `.npz` + `_meta.json`.
    """
    t0 = time.perf_counter()
    cat = _load_catalog_json(catalog_path)
    cat_edges = [float(x) for x in cat.get("frequency_edges_hz", BAND_EDGES_HZ)]
    if len(cat_edges) != len(BAND_EDGES_HZ) or not np.allclose(cat_edges, BAND_EDGES_HZ, rtol=1e-4, atol=1e-3):
        raise ValueError(f"Catalog frequency_edges_hz mismatch: {cat_edges} vs {BAND_EDGES_HZ}")

    patches_all: list[dict[str, Any]] = list(cat.get("patches", []))
    n_catalog_patches = len(patches_all)
    n_sfz_patches = 0
    if include_sfz:
        sfz_patches = _collect_melodic_sfz_patches(soundfonts_dir)
        n_sfz_patches = len(sfz_patches)
        patches_all.extend(sfz_patches)

    raw_rows: list[np.ndarray] = []
    probe_patch_idx: list[int] = []
    probe_pitch: list[float] = []
    probe_chord: list[int] = []
    probe_gate_s: list[float] = []
    probe_attack_s: list[float] = []
    probe_tail_s: list[float] = []
    probe_level_drop_db: list[float] = []
    probe_fund_ratio: list[float] = []
    probe_sustain_duty: list[float] = []

    patch_meta: list[dict[str, Any]] = []
    patch_probe_offsets: list[int] = []
    patch_engine_id: list[int] = []
    patch_monophonic: list[int] = []
    patch_excluded: list[int] = []

    counts_by_engine: dict[str, dict[str, int]] = defaultdict(lambda: {"patches": 0, "probes": 0})

    for p in patches_all:
        probes = [pr for pr in (p.get("probes") or []) if pr.get("bands") and len(pr["bands"]) == N_BANDS]
        if not probes:
            continue
        canon_eng = canonicalize_engine(p.get("engine"))
        if canon_eng not in ENGINE_TO_ID:
            continue
        eng_id = ENGINE_TO_ID[canon_eng]
        p_idx = len(patch_meta)
        patch_probe_offsets.append(len(raw_rows))
        patch_engine_id.append(eng_id)
        is_mono = bool(p.get("monophonic", False))
        is_excl = _patch_is_excluded(p)
        patch_monophonic.append(1 if is_mono else 0)
        patch_excluded.append(1 if is_excl else 0)

        layer_desc = _build_layer_descriptor(p, canon_eng)
        patch_meta.append({
            "patch_idx": p_idx,
            "id": str(p.get("id", f"{canon_eng}_{p_idx}")),
            "name": str(p.get("name", "")),
            "engine": canon_eng,
            "engine_raw": str(p.get("engine", canon_eng)),
            "tags": list(p.get("tags") or []),
            "monophonic": is_mono,
            "excluded": is_excl,
            "n_probes": len(probes),
            "layer": layer_desc,
        })

        counts_by_engine[canon_eng]["patches"] += 1
        counts_by_engine[canon_eng]["probes"] += len(probes)

        for pr in probes:
            _rv = extract_probe_vector(pr, normalize=False)
            raw_rows.append(_rv)
            probe_patch_idx.append(p_idx)
            probe_pitch.append(float(pr.get("pitch", 60.0)))
            probe_chord.append(1 if bool(pr.get("chord", False)) else 0)
            probe_gate_s.append(float(pr.get("gate_s", 0.5)))
            probe_attack_s.append(float(pr.get("attack_s", 0.02)))
            probe_tail_s.append(float(pr.get("tail_s", 0.50)))
            probe_level_drop_db.append(float(pr.get("level_drop_db", 0.0)))
            probe_fund_ratio.append(float(_rv[48]))
            _b_pr = _safe_shares(np.asarray(pr.get("bands") or ([1.0 / N_BANDS] * N_BANDS), dtype=np.float64))
            _pw_pr = _safe_shares(np.asarray(pr.get("phase_weights") or [0.25, 0.55, 0.20], dtype=np.float64))
            _, _, _sd_pr, _ = _acoustic_stability_descriptors(
                _b_pr, _pw_pr, float(pr.get("tail_s", 0.50)), float(pr.get("motion", 0.0)), float(pr.get("pitch", 60.0)),
            )
            probe_sustain_duty.append(float(_sd_pr))

    raw_mat = np.vstack(raw_rows).astype(np.float32)  # (N_probes, 48)
    feat_mean = np.mean(raw_mat, axis=0, dtype=np.float64).astype(np.float32)
    feat_std = np.std(raw_mat, axis=0, dtype=np.float64).astype(np.float32)
    feat_std = np.maximum(feat_std, 1e-3).astype(np.float32)

    embeddings = standardize_and_normalize(raw_mat, feat_mean, feat_std, PERCEPTUAL_WEIGHTS)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_npz,
        embeddings=embeddings,
        probe_patch_idx=np.array(probe_patch_idx, dtype=np.int32),
        probe_pitch=np.array(probe_pitch, dtype=np.float32),
        probe_chord=np.array(probe_chord, dtype=np.uint8),
        probe_gate_s=np.array(probe_gate_s, dtype=np.float32),
        probe_attack_s=np.array(probe_attack_s, dtype=np.float32),
        probe_tail_s=np.array(probe_tail_s, dtype=np.float32),
        probe_level_drop_db=np.array(probe_level_drop_db, dtype=np.float32),
        probe_fund_ratio=np.array(probe_fund_ratio, dtype=np.float32),
        probe_sustain_duty=np.array(probe_sustain_duty, dtype=np.float32),
        patch_probe_offsets=np.array(patch_probe_offsets, dtype=np.int32),
        patch_engine_id=np.array(patch_engine_id, dtype=np.int16),
        patch_monophonic=np.array(patch_monophonic, dtype=np.uint8),
        patch_excluded=np.array(patch_excluded, dtype=np.uint8),
        feature_mean=feat_mean,
        feature_std=feat_std,
        feature_weights=PERCEPTUAL_WEIGHTS,
        band_edges_hz=np.array(BAND_EDGES_HZ, dtype=np.float32),
    )

    build_s = time.perf_counter() - t0
    meta_doc: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "embedding_dim": EMBEDDING_DIM,
        "feature_names": list(FEATURE_NAMES),
        "frequency_edges_hz": list(BAND_EDGES_HZ),
        "band_floor": BAND_FLOOR,
        "canonical_engines": list(CANONICAL_ENGINES),
        "source_catalog": str(Path(catalog_path).resolve()),
        "include_sfz": bool(include_sfz),
        "n_catalog_patches": n_catalog_patches,
        "n_sfz_patches": n_sfz_patches,
        "n_patches": len(patch_meta),
        "n_probes": int(embeddings.shape[0]),
        "counts_by_engine": dict(counts_by_engine),
        "build_time_s": round(build_s, 3),
        "feature_mean": [round(float(x), 6) for x in feat_mean],
        "feature_std": [round(float(x), 6) for x in feat_std],
        "feature_weights": [round(float(x), 4) for x in PERCEPTUAL_WEIGHTS],
        "patches": patch_meta,
    }
    out_meta.write_text(json.dumps(meta_doc, separators=(",", ":")), encoding="utf-8")

    # Invalidate singleton cache so subsequent loads pick up newly built index
    _INDEX_SINGLETON_CACHE.clear()

    if verbose:
        npz_mb = out_npz.stat().st_size / (1024 * 1024)
        meta_mb = out_meta.stat().st_size / (1024 * 1024)
        print(
            f"[PatchIndex] Built {out_npz.name} ({npz_mb:.2f} MB) + {out_meta.name} ({meta_mb:.2f} MB) in {build_s:.2f}s | "
            f"{len(patch_meta)} patches ({n_catalog_patches} catalog + {n_sfz_patches} SFZ), "
            f"{embeddings.shape[0]} probes x {EMBEDDING_DIM} dims",
            flush=True,
        )
        for eng_k, cnt in sorted(counts_by_engine.items()):
            print(f"    engine={eng_k:10s} patches={cnt['patches']:5d} probes={cnt['probes']:6d}", flush=True)
    return meta_doc


# =============================================================================
# 10 ms VECTORIZED MULTI-REGIME NEAREST-NEIGHBOR INDEX
# =============================================================================
class PatchEmbeddingIndex:
    """In-memory BLAS-accelerated multi-phase patch embedding index (~6.3 MB float32 matrix)."""

    def __init__(
        self,
        npz_path: Path = DEFAULT_INDEX_NPZ,
        meta_path: Path = DEFAULT_INDEX_META,
    ) -> None:
        self.npz_path = Path(npz_path)
        self.meta_path = Path(meta_path)
        if not self.npz_path.is_file() or not self.meta_path.is_file():
            raise FileNotFoundError(
                f"Patch embedding index not found at {self.npz_path}. Run `python patch_embedding_index.py --build` first."
            )

        with np.load(self.npz_path) as data:
            self.embeddings: np.ndarray = np.ascontiguousarray(data["embeddings"], dtype=np.float32)
            self.probe_patch_idx: np.ndarray = np.ascontiguousarray(data["probe_patch_idx"], dtype=np.int32)
            self.probe_pitch: np.ndarray = np.ascontiguousarray(data["probe_pitch"], dtype=np.float32)
            self.probe_chord: np.ndarray = np.ascontiguousarray(data["probe_chord"], dtype=np.uint8)
            self.probe_gate_s: np.ndarray = np.ascontiguousarray(data["probe_gate_s"], dtype=np.float32)
            self.probe_attack_s: np.ndarray = np.ascontiguousarray(data["probe_attack_s"], dtype=np.float32)
            self.probe_tail_s: np.ndarray = np.ascontiguousarray(data["probe_tail_s"], dtype=np.float32)
            self.probe_level_drop_db: np.ndarray = np.ascontiguousarray(data["probe_level_drop_db"], dtype=np.float32)
            self.probe_fund_ratio: np.ndarray = (
                np.ascontiguousarray(data["probe_fund_ratio"], dtype=np.float32)
                if "probe_fund_ratio" in data
                else np.full(len(self.probe_pitch), 0.5, dtype=np.float32)
            )
            self.probe_sustain_duty: np.ndarray = (
                np.ascontiguousarray(data["probe_sustain_duty"], dtype=np.float32)
                if "probe_sustain_duty" in data
                else np.full(len(self.probe_pitch), 0.75, dtype=np.float32)
            )
            self.patch_probe_offsets: np.ndarray = np.ascontiguousarray(data["patch_probe_offsets"], dtype=np.int32)
            self.patch_engine_id: np.ndarray = np.ascontiguousarray(data["patch_engine_id"], dtype=np.int16)
            self.patch_monophonic: np.ndarray = np.ascontiguousarray(data["patch_monophonic"], dtype=np.uint8)
            self.patch_excluded: np.ndarray = np.ascontiguousarray(data["patch_excluded"], dtype=np.uint8)
            self.feature_mean: np.ndarray = np.ascontiguousarray(data["feature_mean"], dtype=np.float32)
            self.feature_std: np.ndarray = np.ascontiguousarray(data["feature_std"], dtype=np.float32)
            self.feature_weights: np.ndarray = np.ascontiguousarray(data["feature_weights"], dtype=np.float32)

        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.meta: dict[str, Any] = meta
        self.patches: list[dict[str, Any]] = meta["patches"]
        self.n_patches: int = len(self.patches)
        # Recompute live exclusion mask from current `_patch_is_excluded` rules (~1 ms) so unlocking
        # musical Winds/Flutes/Brass/Strings takes effect immediately without re-probing 4,538 VSTs!
        if len(self.patches) == len(self.patch_excluded):
            _dyn_excl = np.array([1 if _patch_is_excluded(p) else 0 for p in self.patches], dtype=np.uint8)
            self.patch_excluded = np.ascontiguousarray(_dyn_excl, dtype=np.uint8)
            for _pi, _p_obj in enumerate(self.patches):
                _p_obj["excluded"] = bool(_dyn_excl[_pi])
        self.n_probes: int = int(self.embeddings.shape[0])
        self.dim: int = int(self.embeddings.shape[1])

        # Precompute probe slice end offsets for O(1) winning-probe detail lookup on top-K winners only
        self.patch_probe_ends = np.append(self.patch_probe_offsets[1:], self.n_probes).astype(np.int32)

        # Warm BLAS path once on init so first query is consistently < 5 ms
        _ = self.embeddings[:8] @ np.zeros((self.dim, 1), dtype=np.float32)

    def embed_audio_regime(
        self,
        audio_stereo: np.ndarray,
        sr: int = RATE,
        midi_notes: Any = None,
        t_start: float = 0.0,
        t_end: float | None = None,
        *,
        return_features: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        return extract_audio_regime_vector(
            audio_stereo,
            sr=sr,
            midi_notes=midi_notes,
            t_start=t_start,
            t_end=t_end,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            feature_weights=self.feature_weights,
            normalize=True,
            return_features=return_features,
        )

    def query_vectors(
        self,
        regime_vectors: np.ndarray,
        regime_pitches: Sequence[float],
        regime_chord_shares: Sequence[float] | None = None,
        *,
        regime_fund_ratios: Sequence[float] | None = None,
        regime_sustain_duties: Sequence[float] | None = None,
        engines: Sequence[str] | str | None = None,
        top_k_per_engine: int = 5,
        top_k_overall: int = 15,
        include_excluded: bool = False,
        allow_monophonic: bool | None = None,
        pitch_window_st: float = 9.0,
    ) -> dict[str, Any]:
        """
        Core < 5 ms vectorized retrieval kernel:
          1. ONE BLAS matrix-matrix multiply `S = E @ Q.T` over all 32,900+ probes.
          2. Vectorized pitch-compatibility mask per `(patch, regime)` via `np.minimum.reduceat`.
          3. Vectorized best-probe-per-patch reduction via `np.maximum.reduceat`.
          4. Multi-regime aggregation: `score = 0.55 * mean + 0.45 * min` + `cross_regime_spread`.
          5. Per-engine & overall Top-K ranking + self-discovering uncertainty gate.
        """
        t0 = time.perf_counter()

        Q = np.ascontiguousarray(np.atleast_2d(regime_vectors), dtype=np.float32)  # (R, D)
        R = int(Q.shape[0])
        pitches_arr = np.asarray(regime_pitches, dtype=np.float32).reshape(1, R)  # (1, R)
        chord_arr = (
            np.asarray(regime_chord_shares, dtype=np.float32).reshape(R)
            if regime_chord_shares is not None
            else np.zeros(R, dtype=np.float32)
        )

        # 1. ONE BLAS matrix multiply across ALL probes x ALL regimes!
        S_raw = self.embeddings @ Q.T  # (N_probes, R) float32
        t_matmul = time.perf_counter()

        # 2. Vectorized pitch-compatibility window per (patch, regime)
        dp = np.abs(self.probe_pitch[:, None] - pitches_arr)  # (N_probes, R)
        patch_min_dp = np.minimum.reduceat(dp, self.patch_probe_offsets, axis=0)  # (N_patches, R)
        # Broadcast patch minimum pitch delta back to every probe in O(N_probes)
        probe_min_dp = patch_min_dp[self.probe_patch_idx]  # (N_probes, R)
        # Eligible probes: within `pitch_window_st` OR within +4 st of that patch's closest available pitch
        pitch_ok = dp <= np.maximum(float(pitch_window_st), probe_min_dp + 4.0)

        # Pure cosine similarities on pitch-compatible probes (ineligible masked to -2.0)
        # Apply zero-keyword v2 acoustic stability guards inside the vectorized kernel:
        #   a) Octave-shift guard: when target has clear fundamental energy (>=0.28), penalize
        #      probes missing their fundamental (<0.14, e.g. octave-up presets).
        #   b) Sustain-continuity guard: when target is sustained (>=0.80), penalize fast-decay /
        #      staccato probes (<0.65) so smooth pads/shimmers don't pull staccato presets.
        S_adj = S_raw
        if regime_fund_ratios is not None:
            t_fund = np.asarray(regime_fund_ratios, dtype=np.float32).reshape(1, R)
            # Symmetric continuous fundamental-purity matching (1:1 with `sust_pen` below) + extra severe
            # penalty when a pure-fundamental target (`t_fund >= 0.28`) is matched against a buzz-heavy patch (`< 0.14`)!
            fund_deficit = np.clip((0.14 - self.probe_fund_ratio[:, None]) / 0.14, 0.0, 1.0)
            fund_pen = (
                0.24 * np.abs(self.probe_fund_ratio[:, None] - t_fund)
                + np.where(t_fund >= 0.28, 0.22 * fund_deficit, 0.0)
            )
            S_adj = S_adj - fund_pen
        if regime_sustain_duties is not None:
            t_sust = np.asarray(regime_sustain_duties, dtype=np.float32).reshape(1, R)
            # Symmetric continuous physical sustain-envelope distance (zero keywords, zero category rules!)
            sust_pen = 0.22 * np.abs(self.probe_sustain_duty[:, None] - t_sust)
            S_adj = S_adj - sust_pen

        S_elig = np.where(pitch_ok, S_adj, -2.0)

        # 3. Vectorized per-patch max across pitch-compatible probes (C-speed reduceat!)
        patch_reg_sim = np.maximum.reduceat(S_elig, self.patch_probe_offsets, axis=0)  # (N_patches, R)

        # Gentle out-of-range penalty ONLY when a patch has NO probe within 14 st of target pitch
        # (e.g. prevents a high-register violin starting at G3 from matching a C1 sub-bass)
        oor_pen = np.maximum(0.0, patch_min_dp - 14.0) * 0.012
        patch_reg_adj = patch_reg_sim - oor_pen

        # 4. Multi-regime aggregation: `0.55 * mean + 0.45 * min`
        mean_sim = np.mean(patch_reg_adj, axis=1)
        min_sim = np.min(patch_reg_adj, axis=1)
        max_sim = np.max(patch_reg_adj, axis=1)
        agg_score = 0.55 * mean_sim + 0.45 * min_sim
        patch_spread = max_sim - min_sim  # cross-regime spread per patch

        # 5. Vectorized patch eligibility mask (engine filter, exclusion filter, polyphony compatibility)
        valid = np.ones(self.n_patches, dtype=bool)
        if not include_excluded:
            valid &= (self.patch_excluded == 0)
            # Runtime safety guard: always mask utility Templates/Init* patches even on cached v2 indexes
            for _pi_ex, _pm_ex in enumerate(self.patches):
                if valid[_pi_ex]:
                    _id_ex = (
                        str(_pm_ex.get("name") or "") + " " + str((_pm_ex.get("layer") or {}).get("patch") or "")
                    ).lower()
                    if any(
                        _tok in _id_ex
                        for _tok in ("/templates/", "\\templates\\", "init sine", "init saw", "init fm", "init square", "init patch")
                    ):
                        valid[_pi_ex] = False

        req_eng_ids: list[int] | None = None
        if engines is not None:
            eng_list = [engines] if isinstance(engines, str) else list(engines)
            req_eng_ids = [ENGINE_TO_ID[canonicalize_engine(e)] for e in eng_list if canonicalize_engine(e) in ENGINE_TO_ID]
            if req_eng_ids:
                eng_mask = np.isin(self.patch_engine_id, np.array(req_eng_ids, dtype=np.int16))
                valid &= eng_mask

        # Polyphony guard: exclude monophonic patches for genuinely polyphonic chord stems (>= 14% chord share),
        # UNLESS caller overrides `allow_monophonic=True` or only mono-only engine (e.g. trilian) is requested.
        is_poly_target = bool(np.mean(chord_arr) >= 0.14)
        _disallow_mono = bool(allow_monophonic is False or (allow_monophonic is None and is_poly_target))
        if _disallow_mono:
            poly_valid = valid & (self.patch_monophonic == 0)
            if np.any(poly_valid):
                valid = poly_valid

        if not include_excluded:
            surge_eid = ENGINE_TO_ID.get("surge", -1)
            surge_mask = valid & (self.patch_engine_id == surge_eid)
            if np.any(surge_mask):
                s_scores = np.where(surge_mask, agg_score, -9.0)
                k_scan = min(int(np.sum(surge_mask)), max(64, int(top_k_per_engine) * 6, int(top_k_overall) * 4))
                if k_scan > 0:
                    if k_scan < len(s_scores):
                        s_cand_idx = np.argpartition(s_scores, -k_scan)[-k_scan:]
                    else:
                        s_cand_idx = np.where(surge_mask)[0]
                    for pi_s in s_cand_idx:
                        pat_s = str((self.patches[int(pi_s)].get("layer") or {}).get("patch", "") or "")
                        if pat_s.lower().endswith(".fxp") and not inspect_surge_fxp_pitch_integrity(pat_s, allow_mono=(not _disallow_mono))["ok"]:
                            valid[int(pi_s)] = False

        masked_score = np.where(valid, agg_score, -9.0)

        def _pack_candidate(p_idx: int) -> dict[str, Any]:
            pm = self.patches[p_idx]
            a = int(self.patch_probe_offsets[p_idx])
            b = int(self.patch_probe_ends[p_idx])
            # Exact winning probe per regime for telemetry
            sub_s = S_elig[a:b]  # (n_p, R)
            win_local = np.argmax(sub_s, axis=0)
            win_global = a + win_local
            reg_sims = [round(float(patch_reg_adj[p_idx, r]), 4) for r in range(R)]
            raw_sims = [round(float(patch_reg_sim[p_idx, r]), 4) for r in range(R)]
            layer = dict(pm["layer"])
            return {
                **layer,
                "id": pm["id"],
                "name": pm["name"],
                "engine": pm["engine"],
                "engine_raw": pm["engine_raw"],
                "tags": pm["tags"],
                "monophonic": pm["monophonic"],
                "score": round(float(agg_score[p_idx]), 4),
                "mean_sim": round(float(mean_sim[p_idx]), 4),
                "min_sim": round(float(min_sim[p_idx]), 4),
                "cross_regime_spread": round(float(patch_spread[p_idx]), 4),
                "regime_sims": reg_sims,
                "raw_regime_sims": raw_sims,
                "best_probe_pitches": [round(float(self.probe_pitch[gi]), 1) for gi in win_global],
                "best_probe_attack_s": round(float(np.mean(self.probe_attack_s[win_global])), 4),
                "best_probe_tail_s": round(float(np.mean(self.probe_tail_s[win_global])), 4),
            }

        def _topk_indices(scores_1d: np.ndarray, k: int) -> np.ndarray:
            if k <= 0:
                return np.empty(0, dtype=np.int32)
            n_ok = int(np.sum(scores_1d > -8.0))
            k_eff = min(k, n_ok)
            if k_eff <= 0:
                return np.empty(0, dtype=np.int32)
            if k_eff < len(scores_1d):
                part = np.argpartition(scores_1d, -k_eff)[-k_eff:]
                return part[np.argsort(scores_1d[part])[::-1]]
            return np.argsort(scores_1d)[::-1][:k_eff]

        top_overall_idx = _topk_indices(masked_score, top_k_overall)
        candidates_overall = [_pack_candidate(int(i)) for i in top_overall_idx]

        # Ranked candidates per engine (so downstream auditioners can budget per-engine slots cleanly!)
        candidates_by_engine: dict[str, list[dict[str, Any]]] = {}
        active_eng_ids = req_eng_ids if req_eng_ids else list(range(len(CANONICAL_ENGINES)))
        for eid in active_eng_ids:
            e_name = ID_TO_ENGINE[eid]
            e_mask = valid & (self.patch_engine_id == eid)
            # If user asked for all engines on a poly stem, still surface monophonic Trilian under `trilian`
            if not np.any(e_mask) and req_eng_ids is None:
                e_mask = (self.patch_engine_id == eid) & (True if include_excluded else (self.patch_excluded == 0))
            if not np.any(e_mask):
                continue
            e_scores = np.where(e_mask, agg_score, -9.0)
            e_top = _topk_indices(e_scores, top_k_per_engine)
            if len(e_top):
                candidates_by_engine[e_name] = [_pack_candidate(int(i)) for i in e_top]

        # 6. Self-Discovering Uncertainty / Unknown-Edge-Case Gate
        if candidates_overall:
            top1_sim = float(candidates_overall[0]["score"])
            top5_sim = float(candidates_overall[min(4, len(candidates_overall) - 1)]["score"])
            sim_margin = float(top1_sim - top5_sim)
            cross_regime_spread = float(candidates_overall[0]["cross_regime_spread"])
        else:
            top1_sim = 0.0
            top5_sim = 0.0
            sim_margin = 0.0
            cross_regime_spread = 1.0

        # Target stem's own cross-regime dispersion (how much the target stem morphs across sections)
        if R >= 2:
            gram = Q @ Q.T
            off_diag = gram[np.triu_indices(R, k=1)]
            target_regime_dispersion = float(max(0.0, 1.0 - float(np.min(off_diag))))
        else:
            target_regime_dispersion = 0.0

        reasons: list[str] = []
        if top1_sim >= 0.91 and cross_regime_spread <= 0.08:
            conf_tier = "high"
            mode_name = "fast_mode"
            fast_mode = True
            unknown_edge_alert = False
            audition_top_k = 2
            recommend_inverse_synth = False
            recommend_multi_layer = False
            reasons.append(f"top1_sim={top1_sim:.3f}>=0.91 & spread={cross_regime_spread:.3f}<=0.08 -> 5x fast audition")
        elif 0.82 <= top1_sim < 0.91 and cross_regime_spread <= 0.12:
            conf_tier = "medium"
            mode_name = "standard_mode"
            fast_mode = False
            unknown_edge_alert = False
            audition_top_k = 5
            recommend_inverse_synth = False
            recommend_multi_layer = False
            reasons.append(f"top1_sim={top1_sim:.3f} in [0.82, 0.91) & spread={cross_regime_spread:.3f}<=0.12 -> standard top-5 audition")
        else:
            conf_tier = "low"
            mode_name = "unknown_edge_mode"
            fast_mode = False
            unknown_edge_alert = True
            audition_top_k = 10
            recommend_inverse_synth = True
            recommend_multi_layer = bool(cross_regime_spread > 0.12 or target_regime_dispersion > 0.18 or top1_sim < 0.78)
            if top1_sim < 0.82:
                reasons.append(f"top1_sim={top1_sim:.3f}<0.82 (out-of-catalog timbre -> recommend inverse_synth_surge)")
            if cross_regime_spread > 0.12:
                reasons.append(f"cross_regime_spread={cross_regime_spread:.3f}>0.12 (section-morphing/layered timbre -> recommend multi-layer or dynamic FX)")
            if top1_sim >= 0.91 and 0.08 < cross_regime_spread <= 0.12:
                # Edge band: strong top-1 sim >= 0.91 but moderate spread 0.08..0.12 -> safely downgrade to standard_mode!
                conf_tier = "medium"
                mode_name = "standard_mode"
                unknown_edge_alert = False
                audition_top_k = 5
                recommend_inverse_synth = False
                recommend_multi_layer = False
                reasons = [f"top1_sim={top1_sim:.3f}>=0.91 but spread={cross_regime_spread:.3f} in (0.08, 0.12] -> standard top-5 audition"]

        t_end = time.perf_counter()
        matmul_ms = (t_matmul - t0) * 1000.0
        query_ms = (t_end - t0) * 1000.0

        return {
            "query_latency_ms": round(query_ms, 3),
            "matmul_latency_ms": round(matmul_ms, 3),
            "n_probes_searched": self.n_probes,
            "n_patches_searched": int(np.sum(valid)),
            "n_regimes": R,
            "candidates_overall": candidates_overall,
            "candidates_by_engine": candidates_by_engine,
            "uncertainty": {
                "top1_sim": round(top1_sim, 4),
                "top5_sim": round(top5_sim, 4),
                "sim_margin": round(sim_margin, 4),
                "cross_regime_spread": round(cross_regime_spread, 4),
                "target_regime_dispersion": round(target_regime_dispersion, 4),
                "confidence_tier": conf_tier,
                "fast_mode": fast_mode,
                "unknown_edge_alert": unknown_edge_alert,
            },
            "recommended_audition_budget": {
                "mode": mode_name,
                "audition_top_k": audition_top_k,
                "fast_mode": fast_mode,
                "unknown_edge_alert": unknown_edge_alert,
                "recommend_inverse_synth": recommend_inverse_synth,
                "recommend_multi_layer": recommend_multi_layer,
                "reasons": reasons,
            },
        }


def load_patch_embedding_index(
    npz_path: Path = DEFAULT_INDEX_NPZ,
    meta_path: Path = DEFAULT_INDEX_META,
    *,
    auto_build: bool = True,
) -> PatchEmbeddingIndex:
    """Load (and cache in-process) the vectorized patch embedding index."""
    key = (str(Path(npz_path).resolve()), str(Path(meta_path).resolve()))
    cached = _INDEX_SINGLETON_CACHE.get(key)
    if cached is not None:
        return cached
    if auto_build and (not Path(npz_path).is_file() or not Path(meta_path).is_file()):
        build_patch_embedding_index(out_npz=Path(npz_path), out_meta=Path(meta_path))
    idx = PatchEmbeddingIndex(npz_path=Path(npz_path), meta_path=Path(meta_path))
    _INDEX_SINGLETON_CACHE[key] = idx
    return idx


def query_patch_index(
    audio_or_path: np.ndarray | Path | str,
    sr: int | None = None,
    *,
    midi_path: Path | str | None = None,
    midi_notes: Any = None,
    regimes: Sequence[tuple[float, float] | dict[str, Any]] | None = None,
    engines: Sequence[str] | str | None = None,
    top_k_per_engine: int = 5,
    top_k_overall: int = 15,
    include_excluded: bool = False,
    allow_monophonic: bool | None = None,
    seg_s: float = 6.0,
    max_regimes: int = 3,
    index: PatchEmbeddingIndex | None = None,
) -> dict[str, Any]:
    """
    High-level 10 ms multi-regime perceptual patch retrieval API.

    Accepts:
      - `audio_or_path`: stereo/mono audio array OR path to a stem `.wav`
      - `regimes`: optional list of contrasting active windows `[(t0, t1), ...]` or
        `[{"start_s": ..., "end_s"/"dur_s": ..., "label": ...}, ...]`. If omitted, automatically
        discovers up to `max_regimes` non-overlapping contrasting active windows across 100% of the stem.
      - `midi_path` / `midi_notes`: optional MIDI alignment for exact note attack/sustain/tail slicing,
        pitch-register locking, and chord/polyphony matching.
      - `engines`: optional engine filter (`"surge"`, `["surge", "keyscape", "trilian"]`, etc.).
    """
    t_start_all = time.perf_counter()
    idx = index if index is not None else load_patch_embedding_index()

    if isinstance(audio_or_path, (str, Path)):
        audio_arr, file_sr = sf.read(str(audio_or_path), dtype="float64", always_2d=True)
        eff_sr = int(file_sr)
    else:
        audio_arr = np.asarray(audio_or_path, dtype=np.float64)
        eff_sr = int(sr or RATE)

    if audio_arr.ndim == 1:
        audio_arr = np.column_stack([audio_arr, audio_arr])
    elif audio_arr.shape[1] == 1:
        audio_arr = np.column_stack([audio_arr[:, 0], audio_arr[:, 0]])
    elif audio_arr.shape[1] > 2:
        audio_arr = audio_arr[:, :2]

    notes = _coerce_midi_notes(midi_notes if midi_notes is not None else midi_path)
    total_s = len(audio_arr) / float(eff_sr)

    t_feat_0 = time.perf_counter()
    regime_specs: list[dict[str, Any]] = []
    if regimes is None:
        regime_specs = discover_contrasting_regimes(audio_arr, sr=eff_sr, seg_s=seg_s, max_regimes=max_regimes)
    else:
        for ri, reg in enumerate(regimes):
            if isinstance(reg, dict):
                r0 = float(reg.get("start_s", reg.get("t0", 0.0)))
                if "end_s" in reg or "t1" in reg:
                    r1 = float(reg.get("end_s", reg.get("t1", total_s)))
                else:
                    r1 = min(total_s, r0 + float(reg.get("dur_s", seg_s)))
                lbl = str(reg.get("label", f"regime_{ri}"))
            else:
                r0, r1 = float(reg[0]), float(reg[1])
                lbl = f"regime_{ri}"
            regime_specs.append({"label": lbl, "start_s": r0, "end_s": r1, "dur_s": round(max(0.0, r1 - r0), 3)})

    q_vecs: list[np.ndarray] = []
    q_pitches: list[float] = []
    q_chords: list[float] = []
    q_funds: list[float] = []
    q_sustains: list[float] = []
    regime_reports: list[dict[str, Any]] = []

    for rspec in regime_specs:
        vec, feats = idx.embed_audio_regime(
            audio_arr,
            sr=eff_sr,
            midi_notes=notes,
            t_start=float(rspec["start_s"]),
            t_end=float(rspec["end_s"]),
            return_features=True,
        )
        if feats.get("is_silent") and len(regime_specs) > 1:
            continue
        q_vecs.append(vec)
        q_pitches.append(float(feats["med_pitch"]))
        q_chords.append(float(feats["chord_share"]))
        q_funds.append(float(feats.get("fund_presence_ratio", 0.5)))
        q_sustains.append(float(feats.get("sustain_tail_duty", 0.7)))
        regime_reports.append({
            "label": rspec["label"],
            "start_s": feats["start_s"],
            "end_s": feats["end_s"],
            "med_pitch": feats["med_pitch"],
            "chord_share": feats["chord_share"],
            "attack_s": feats["attack_s"],
            "tail_s": feats["tail_s"],
            "motion": feats["motion"],
            "stereo_side_share": feats["stereo_side_share"],
            "centroid_hz": feats["centroid_hz"],
            "fund_presence_ratio": feats.get("fund_presence_ratio", 0.5),
            "sustain_tail_duty": feats.get("sustain_tail_duty", 0.7),
            "phase_weights": feats["phase_weights"],
            "n_events": feats["n_events"],
        })

    if not q_vecs:
        vec, feats = idx.embed_audio_regime(audio_arr, sr=eff_sr, midi_notes=notes, return_features=True)
        q_vecs = [vec]
        q_pitches = [float(feats["med_pitch"])]
        q_chords = [float(feats["chord_share"])]
        q_funds = [float(feats.get("fund_presence_ratio", 0.5))]
        q_sustains = [float(feats.get("sustain_tail_duty", 0.7))]
        regime_reports = [{"label": "full", **{k: feats[k] for k in ("start_s", "end_s", "med_pitch", "chord_share", "attack_s", "tail_s", "motion", "stereo_side_share", "centroid_hz", "phase_weights", "n_events")}}]

    Q = np.vstack(q_vecs).astype(np.float32)
    t_feat_1 = time.perf_counter()

    res = idx.query_vectors(
        Q,
        q_pitches,
        q_chords,
        regime_fund_ratios=q_funds,
        regime_sustain_duties=q_sustains,
        engines=engines,
        top_k_per_engine=top_k_per_engine,
        top_k_overall=top_k_overall,
        include_excluded=include_excluded,
        allow_monophonic=allow_monophonic,
    )
    res["feature_extract_ms"] = round((t_feat_1 - t_feat_0) * 1000.0, 3)
    res["total_ms"] = round((time.perf_counter() - t_start_all) * 1000.0, 3)
    res["regimes"] = regime_reports
    return res


# =============================================================================
# CLI: --build, --query, --benchmark
# =============================================================================
def _run_handoff_benchmark(
    handoff_dir: Path,
    *,
    stem_filter: list[str] | None = None,
    use_wet: bool = False,
    top_k: int = 5,
    n_repeats: int = 20,
) -> dict[str, Any]:
    """Benchmark exact query latency (ms), Top-5 per-engine matches, and confidence flags on a handoff package."""
    idx = load_patch_embedding_index()
    manifest_p = handoff_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"manifest.json not found in {handoff_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    tracks: list[tuple[str, Path, Path]] = []
    for tr in manifest.get("tracks", []):
        if tr.get("category") in ("drum", "vocal"):
            continue
        midi_rel = tr.get("midi")
        dry_list = tr.get("dry_stems") or []
        wet_list = tr.get("wet_stems") or []
        src_list = wet_list if use_wet else (dry_list or wet_list)
        if not midi_rel or not src_list:
            continue
        wav_p = handoff_dir / src_list[0]
        mid_p = handoff_dir / midi_rel
        stem_key = wav_p.stem
        if stem_filter and stem_key not in stem_filter:
            continue
        if wav_p.is_file() and mid_p.is_file():
            tracks.append((stem_key, wav_p, mid_p))

    print("=" * 108)
    print(
        f"BENCHMARK: {handoff_dir.name} ({'stems_wet' if use_wet else 'stems_dry'}) | "
        f"Index: {idx.n_patches} patches, {idx.n_probes} probes x {idx.dim} dims"
    )
    print("=" * 108)

    results: dict[str, Any] = {}
    all_q_ms: list[float] = []
    all_mm_ms: list[float] = []

    for stem_key, wav_p, mid_p in tracks:
        audio_arr, file_sr = sf.read(str(wav_p), dtype="float64", always_2d=True)
        notes = parse_midi_notes_fast(mid_p)
        reg_specs = discover_contrasting_regimes(audio_arr, sr=file_sr, seg_s=6.0, max_regimes=3)

        # Extract query vectors once, then benchmark pure query latency across `n_repeats` iterations
        t_fe0 = time.perf_counter()
        q_vecs, q_pitches, q_chords, reg_reps = [], [], [], []
        for rs in reg_specs:
            v, ft = idx.embed_audio_regime(audio_arr, sr=file_sr, midi_notes=notes, t_start=rs["start_s"], t_end=rs["end_s"], return_features=True)
            if ft.get("is_silent") and len(reg_specs) > 1:
                continue
            q_vecs.append(v)
            q_pitches.append(float(ft["med_pitch"]))
            q_chords.append(float(ft["chord_share"]))
            reg_reps.append({"label": rs["label"], **ft})
        Q = np.vstack(q_vecs).astype(np.float32)
        fe_ms = (time.perf_counter() - t_fe0) * 1000.0

        lat_runs: list[float] = []
        mm_runs: list[float] = []
        res: dict[str, Any] = {}
        for _ in range(max(1, n_repeats)):
            res = idx.query_vectors(Q, q_pitches, q_chords, top_k_per_engine=top_k, top_k_overall=10)
            lat_runs.append(float(res["query_latency_ms"]))
            mm_runs.append(float(res["matmul_latency_ms"]))

        med_q_ms = float(np.median(lat_runs))
        med_mm_ms = float(np.median(mm_runs))
        all_q_ms.append(med_q_ms)
        all_mm_ms.append(med_mm_ms)

        unc = res["uncertainty"]
        bud = res["recommended_audition_budget"]
        reg_str = ", ".join(
            f"{r['label']}@{r['start_s']:.1f}-{r['end_s']:.1f}s(p={r['med_pitch']:.0f},ch={r['chord_share']:.2f},atk={r['attack_s']*1000:.0f}ms,tail={r['tail_s']:.2f}s,side={r['stereo_side_share']:.2f},c={r['centroid_hz']:.0f}Hz)"
            for r in reg_reps
        )
        print(f"\n[{stem_key}]")
        print(f"  Regimes ({len(reg_reps)}): {reg_str}")
        print(
            f"  Latency: query={med_q_ms:.2f} ms (matmul={med_mm_ms:.2f} ms, median of {n_repeats} runs) | "
            f"feat_extract={fe_ms:.1f} ms"
        )
        print(
            f"  Gate   : tier={unc['confidence_tier'].upper():6s} | mode={bud['mode']} | "
            f"top1={unc['top1_sim']:.4f} | top5={unc['top5_sim']:.4f} | margin={unc['sim_margin']:.4f} | "
            f"spread={unc['cross_regime_spread']:.4f} | disp={unc['target_regime_dispersion']:.4f} | "
            f"budget_k={bud['audition_top_k']} | fast={bud['fast_mode']} | edge_alert={bud['unknown_edge_alert']} | "
            f"inv_synth={bud['recommend_inverse_synth']} | multi_layer={bud['recommend_multi_layer']}"
        )
        for eng_k in ("surge", "keyscape", "trilian", "dexed", "tal", "kontakt", "sfz"):
            cands = res["candidates_by_engine"].get(eng_k)
            if not cands:
                continue
            print(f"  Top-{min(top_k, len(cands))} [{eng_k}]:")
            for rank, c in enumerate(cands[:top_k], 1):
                print(
                    f"    #{rank} score={c['score']:.4f} (mean={c['mean_sim']:.4f}, min={c['min_sim']:.4f}, "
                    f"spr={c['cross_regime_spread']:.4f}, p={c['best_probe_pitches']}) | {c['name']}"
                )
        results[stem_key] = {
            "median_query_ms": round(med_q_ms, 3),
            "median_matmul_ms": round(med_mm_ms, 3),
            "feature_extract_ms": round(fe_ms, 2),
            "uncertainty": unc,
            "recommended_audition_budget": bud,
            "top5_by_engine": {
                k: [{"name": c["name"], "patch": c["patch"], "score": c["score"], "spread": c["cross_regime_spread"]} for c in v[:top_k]]
                for k, v in res["candidates_by_engine"].items()
            },
        }

    print("\n" + "=" * 108)
    print(
        f"SUMMARY ({len(tracks)} stems): mean query latency = {np.mean(all_q_ms):.2f} ms "
        f"(max = {np.max(all_q_ms):.2f} ms) | mean BLAS matmul = {np.mean(all_mm_ms):.2f} ms"
    )
    print("=" * 108)
    return results


def sync_kontakt_electri6ity_smo_palm_mute(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    out_npz: Path = DEFAULT_INDEX_NPZ,
    out_meta: Path = DEFAULT_INDEX_META,
    *,
    include_sfz: bool = True,
    batch_size: int = 2,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Synchronize all 8 `Electri6ity DI (SMO)` `[Palm Mute]` (`vel_range=[22, 42]`, `probe_vel=32`)
    articulation entries into `master_catalog.json` (in OS-isolated `<= 2`-load Kontakt 8 subprocesses,
    zero Rust host deadlock, zero Omnisphere) and rebuild `patch_embeddings_v2.npz` + `_meta.json`
    so `PatchResolve` covers all 32 Kontakt Electri6ity states (`8 DI SO + 8 Amped SO + 8 SMO Sustain + 8 SMO Palm Mute`).
    """
    import subprocess
    import tempfile
    import sound_search as ss

    t0 = time.perf_counter()
    cat_p = Path(catalog_path)
    cat = _load_catalog_json(cat_p)
    patches = list(cat.get("patches") or [])
    by_id: dict[str, int] = {str(p.get("id", "")): i for i, p in enumerate(patches)}

    # Ensure existing 8 DI (SMO) sustain entries carry explicit articulation + vel_range metadata
    smo_bases: list[dict[str, Any]] = []
    for p in patches:
        pid = str(p.get("id", ""))
        if canonicalize_engine(p.get("engine")) == "kontakt" and pid.endswith("-di-smo"):
            p["articulation"] = "sustain"
            p["vel_range"] = [68, 122]
            p["is_amped"] = False
            smo_bases.append(p)

    # Probe schedule matching existing Electri6ity SMO catalog entries (`gate_s=0.65`, `vel=32` Palm Mute)
    probe_sched = [
        {"pitches": [45], "pitch": 45.0, "chord": False, "gate_s": 0.65, "dur_s": 2.20, "velocity": 32},
        {"pitches": [52], "pitch": 52.0, "chord": False, "gate_s": 0.65, "dur_s": 2.20, "velocity": 32},
        {"pitches": [60], "pitch": 60.0, "chord": False, "gate_s": 0.65, "dur_s": 2.20, "velocity": 32},
        {"pitches": [60, 64, 67], "pitch": 63.7, "chord": True, "gate_s": 0.65, "dur_s": 2.20, "velocity": 32},
        {"pitches": [67], "pitch": 67.0, "chord": False, "gate_s": 0.65, "dur_s": 2.20, "velocity": 32},
    ]

    venv_py = REPO / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        raise FileNotFoundError(f"Kontakt Pedalboard helper venv missing at {venv_py}")

    bsz = max(1, min(2, int(batch_size)))
    added_or_updated = 0
    with tempfile.TemporaryDirectory(prefix="pei_k8_smo_") as td:
        td_p = Path(td)
        for b0 in range(0, len(smo_bases), bsz):
            batch = smo_bases[b0 : b0 + bsz]
            jobs = []
            for loc_i, base_p in enumerate(batch):
                st_rel = str(base_p.get("state") or "")
                st_p = Path(st_rel)
                if not st_p.is_absolute():
                    st_p = REPO / st_rel
                if not st_p.is_file():
                    continue
                job_probes = []
                for pr_i, pr_s in enumerate(probe_sched):
                    wp = td_p / f"k8_pm_{b0 + loc_i:02d}_p{pr_i}.wav"
                    job_probes.append({**pr_s, "out_wav": str(wp)})
                jobs.append({
                    "base_id": str(base_p["id"]),
                    "state": str(st_p.resolve()),
                    "probes": job_probes,
                })
            if not jobs:
                continue
            spec_p = td_p / f"spec_{b0:02d}.json"
            spec_p.write_text(json.dumps(jobs), encoding="utf-8")
            worker_code = (
                "import json, pathlib, sys\n"
                "import numpy as np\n"
                "import soundfile as sf\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "import vst_host as vh\n"
                "from pedalboard import load_plugin\n"
                "jobs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "plg = load_plugin(str(vh.find_vst3('Kontakt 8.vst3')))\n"
                "for j in jobs:\n"
                "    plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
                "    vh._pump_host_events(2.0)\n"
                "    _ = plg([], duration=0.1, sample_rate=44100, reset=False, buffer_size=512)\n"
                "    vh._pump_host_events(1.5)\n"
                "    for pr in j['probes']:\n"
                "        v = int(pr['velocity']); g = float(pr['gate_s']); d = float(pr['dur_s'])\n"
                "        evs = []\n"
                "        for pt in pr['pitches']:\n"
                "            evs.append((bytes((0x90, int(pt), v)), 0.0))\n"
                "            evs.append((bytes((0x80, int(pt), 0)), g))\n"
                "        y = plg(evs, duration=d, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        if float(np.sqrt(np.mean(y**2)) + 1e-12) < 1e-4:\n"
                "            vh._pump_host_events(3.0)\n"
                "            y = plg(evs, duration=d, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        sf.write(pr['out_wav'], y, 44100, subtype='FLOAT')\n"
            )
            if verbose:
                print(
                    f"[PatchIndex] Probing Kontakt SMO Palm-Mute batch {b0 // bsz + 1}/{(len(smo_bases) + bsz - 1) // bsz}: "
                    f"{[j['base_id'] for j in jobs]}",
                    flush=True,
                )
            subprocess.run(
                [str(venv_py), "-u", "-B", "-c", worker_code, str(spec_p)],
                check=True,
                timeout=240,
            )
            for j in jobs:
                base_p = patches[by_id[j["base_id"]]]
                pm_probes: list[dict[str, Any]] = []
                for pr in j["probes"]:
                    wp = Path(pr["out_wav"])
                    if not wp.is_file():
                        continue
                    arr, sr_r = sf.read(str(wp), dtype="float64", always_2d=True)
                    desc = ss.describe_audio(arr, int(sr_r), float(pr["gate_s"]))
                    desc["pitch"] = float(pr["pitch"])
                    desc["chord"] = bool(pr["chord"])
                    desc["gate_s"] = float(pr["gate_s"])
                    desc["velocity"] = int(pr["velocity"])
                    pm_probes.append(desc)
                if not pm_probes:
                    continue
                ss.attach_level_drops(pm_probes)
                pm_id = f"{base_p['id']}-palm-mute"
                st_rel = str(base_p.get("state") or "")
                pm_entry: dict[str, Any] = {
                    "id": pm_id,
                    "name": f"{base_p.get('name', pm_id)} [Palm Mute]",
                    "engine": str(base_p.get("engine", "Kontakt 8")),
                    "plugin_name": str(base_p.get("plugin_name", "Kontakt 8.vst3")),
                    "state": st_rel,
                    "patch": f"{st_rel}#palm_mute",
                    "articulation": "palm_mute",
                    "vel_range": [22, 42],
                    "probe_vel": 32,
                    "is_amped": False,
                    "monophonic": False,
                    "tags": list(base_p.get("tags") or []),
                    "probes": pm_probes,
                }
                if pm_id in by_id:
                    patches[by_id[pm_id]] = pm_entry
                else:
                    by_id[pm_id] = len(patches)
                    patches.append(pm_entry)
                added_or_updated += 1

    cat["patches"] = patches
    cat_p.write_text(json.dumps(cat, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"[PatchIndex] Synced {added_or_updated} Electri6ity SMO [Palm Mute] entries into {cat_p.name} "
            f"in {time.perf_counter() - t0:.1f}s. Rebuilding patch_embeddings_v2...",
            flush=True,
        )
    return build_patch_embedding_index(
        catalog_path=cat_p,
        out_npz=out_npz,
        out_meta=out_meta,
        include_sfz=include_sfz,
        verbose=verbose,
    )


def sync_kontakt_electri6ity_upper_frets(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    out_npz: Path = DEFAULT_INDEX_NPZ,
    out_meta: Path = DEFAULT_INDEX_META,
    *,
    upper_pitches: tuple[int, ...] = (72, 79, 84),
    include_sfz: bool = True,
    batch_size: int = 2,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Extend all 32 Kontakt 8 `Electri6ity` entries in `master_catalog.json` with playable
    upper-fret probes (`C5=72, G5=79, C6=84`, all strictly inside Electri6ity's real
    `E2..D6 = 40..86` playable range) in OS-isolated `<= 2`-load Kontakt 8 subprocesses,
    grouping entries by `.vststate` so each state loads at most once across Sustain + Palm Mute,
    and rebuild `patch_embeddings_v2.npz` + `_meta.json`.
    """
    import subprocess
    import tempfile
    import sound_search as ss

    t0 = time.perf_counter()
    cat_p = Path(catalog_path)
    cat = _load_catalog_json(cat_p)
    patches = list(cat.get("patches") or [])
    by_id: dict[str, int] = {str(p.get("id", "")): i for i, p in enumerate(patches)}

    # Group missing upper-fret probes by resolved `.vststate` file (loads each state ONCE!)
    state_groups: dict[str, list[dict[str, Any]]] = {}
    for p in patches:
        if canonicalize_engine(p.get("engine")) != "kontakt":
            continue
        pid = str(p.get("id", ""))
        st_rel = str(p.get("state") or p.get("patch") or "").split("#", 1)[0]
        if not st_rel:
            continue
        st_p = Path(st_rel)
        if not st_p.is_absolute():
            st_p = REPO / st_rel
        if not st_p.is_file() and (REPO / "states" / "kontakt" / st_p.name).is_file():
            st_p = REPO / "states" / "kontakt" / st_p.name
        if not st_p.is_file():
            continue
        existing_p = {round(float(pr.get("pitch", -1.0)), 1) for pr in (p.get("probes") or []) if not pr.get("chord")}
        missing = [int(pt) for pt in upper_pitches if round(float(pt), 1) not in existing_p]
        if not missing:
            continue
        art = str(p.get("articulation") or ("palm_mute" if "palm-mute" in pid.lower() else "sustain")).lower()
        vel = int(
            p.get("probe_vel")
            or (p["probes"][0].get("velocity") if p.get("probes") else None)
            or (32 if art == "palm_mute" else 95)
        )
        gate_s = float(p["probes"][0].get("gate_s", 0.65) if p.get("probes") else 0.65)
        state_groups.setdefault(str(st_p.resolve()), []).append({
            "pid": pid,
            "vel": vel,
            "gate_s": gate_s,
            "missing": missing,
        })

    if not state_groups:
        if verbose:
            print("[PatchIndex] All 32 Kontakt Electri6ity entries already have upper-fret probes; rebuilding index.", flush=True)
        return build_patch_embedding_index(
            catalog_path=cat_p, out_npz=out_npz, out_meta=out_meta, include_sfz=include_sfz, verbose=verbose
        )

    venv_py = REPO / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        raise FileNotFoundError(f"Kontakt Pedalboard helper venv missing at {venv_py}")

    bsz = max(1, min(2, int(batch_size)))
    state_items = sorted(state_groups.items(), key=lambda kv: kv[0])
    updated_entries = 0
    with tempfile.TemporaryDirectory(prefix="pei_k8_hi_") as td:
        td_p = Path(td)
        for b0 in range(0, len(state_items), bsz):
            batch = state_items[b0 : b0 + bsz]
            jobs = []
            for loc_i, (st_abs, ent_list) in enumerate(batch):
                job_probes = []
                for ei, ent in enumerate(ent_list):
                    for pt in ent["missing"]:
                        wp = td_p / f"k8hi_{b0 + loc_i:02d}_{ei}_{pt}.wav"
                        job_probes.append({
                            "pid": ent["pid"],
                            "pitches": [int(pt)],
                            "pitch": float(pt),
                            "chord": False,
                            "gate_s": float(ent["gate_s"]),
                            "dur_s": 2.20,
                            "velocity": int(ent["vel"]),
                            "out_wav": str(wp),
                        })
                jobs.append({"state": st_abs, "probes": job_probes})
            spec_p = td_p / f"spec_hi_{b0:02d}.json"
            spec_p.write_text(json.dumps(jobs), encoding="utf-8")
            worker_code = (
                "import json, pathlib, sys\n"
                "import numpy as np\n"
                "import soundfile as sf\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "import vst_host as vh\n"
                "from pedalboard import load_plugin\n"
                "jobs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "plg = load_plugin(str(vh.find_vst3('Kontakt 8.vst3')))\n"
                "for j in jobs:\n"
                "    plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
                "    vh._pump_host_events(2.0)\n"
                "    _ = plg([], duration=0.1, sample_rate=44100, reset=False, buffer_size=512)\n"
                "    vh._pump_host_events(1.5)\n"
                "    for pr in j['probes']:\n"
                "        v = int(pr['velocity']); g = float(pr['gate_s']); d = float(pr['dur_s'])\n"
                "        evs = []\n"
                "        for pt in pr['pitches']:\n"
                "            evs.append((bytes((0x90, int(pt), v)), 0.0))\n"
                "            evs.append((bytes((0x80, int(pt), 0)), g))\n"
                "        y = plg(evs, duration=d, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        if float(np.sqrt(np.mean(y**2)) + 1e-12) < 1e-4:\n"
                "            vh._pump_host_events(3.0)\n"
                "            y = plg(evs, duration=d, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "        sf.write(pr['out_wav'], y, 44100, subtype='FLOAT')\n"
            )
            if verbose:
                print(
                    f"[PatchIndex] Probing Kontakt upper-fret batch {b0 // bsz + 1}/{(len(state_items) + bsz - 1) // bsz}: "
                    f"{[Path(j['state']).stem for j in jobs]}",
                    flush=True,
                )
            subprocess.run(
                [str(venv_py), "-u", "-B", "-c", worker_code, str(spec_p)],
                check=True,
                timeout=300,
            )
            by_pid_new: dict[str, list[dict[str, Any]]] = {}
            for j in jobs:
                for pr in j["probes"]:
                    wp = Path(pr["out_wav"])
                    if not wp.is_file():
                        continue
                    arr, sr_r = sf.read(str(wp), dtype="float64", always_2d=True)
                    desc = ss.describe_audio(arr, int(sr_r), float(pr["gate_s"]))
                    desc["pitch"] = float(pr["pitch"])
                    desc["chord"] = bool(pr["chord"])
                    desc["gate_s"] = float(pr["gate_s"])
                    desc["velocity"] = int(pr["velocity"])
                    by_pid_new.setdefault(pr["pid"], []).append(desc)
            for pid, new_prs in by_pid_new.items():
                if pid not in by_id or not new_prs:
                    continue
                p_obj = patches[by_id[pid]]
                merged = list(p_obj.get("probes") or []) + new_prs
                merged.sort(key=lambda d: (float(d.get("pitch", 0.0)), bool(d.get("chord", False))))
                ss.attach_level_drops(merged)
                p_obj["probes"] = merged
                updated_entries += 1

    cat["patches"] = patches
    tmp_cat = cat_p.with_suffix(".json.tmp")
    tmp_cat.write_text(json.dumps(cat, indent=2), encoding="utf-8")
    tmp_cat.replace(cat_p)
    if verbose:
        print(
            f"[PatchIndex] Added upper-fret probes {list(upper_pitches)} to {updated_entries} Kontakt Electri6ity entries "
            f"in {time.perf_counter() - t0:.1f}s. Rebuilding patch_embeddings_v2...",
            flush=True,
        )
    return build_patch_embedding_index(
        catalog_path=cat_p,
        out_npz=out_npz,
        out_meta=out_meta,
        include_sfz=include_sfz,
        verbose=verbose,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Endgame System 1: 10 ms Multi-Phase Perceptual Patch Embedding Index & Confidence-Triggered Retrieval"
    )
    parser.add_argument("--build", action="store_true", help="Build patch_embeddings_v2.npz + _meta.json")
    parser.add_argument(
        "--sync-kontakt-smo",
        action="store_true",
        help="Probe all 8 Electri6ity DI (SMO) [Palm Mute] entries into master_catalog.json & rebuild index (32 Kontakt states)",
    )
    parser.add_argument(
        "--sync-kontakt-upper-frets",
        action="store_true",
        help="Probe upper-fret C5/G5/C6 (72/79/84) notes across all 32 Kontakt Electri6ity entries & rebuild patch_embeddings_v2",
    )
    parser.add_argument("--no-sfz", action="store_true", help="Skip indexing melodic SFZ soundfonts during --build")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH, help="Path to master_catalog.json")
    parser.add_argument("--out-npz", type=Path, default=DEFAULT_INDEX_NPZ, help="Output .npz path")
    parser.add_argument("--out-meta", type=Path, default=DEFAULT_INDEX_META, help="Output _meta.json path")
    parser.add_argument("--query", type=Path, default=None, help="Query a single WAV file")
    parser.add_argument("--midi", type=Path, default=None, help="Optional MIDI file for --query")
    parser.add_argument("--engines", type=str, default=None, help="Comma-separated engine filter (e.g. surge,keyscape,trilian)")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K candidates per engine")
    parser.add_argument("--benchmark", type=Path, default=None, help="Benchmark retrieval on a handoff directory")
    parser.add_argument("--stems", type=str, default=None, help="Comma-separated stem keys for --benchmark")
    parser.add_argument("--wet", action="store_true", help="Use stems_wet instead of stems_dry for --benchmark")
    parser.add_argument("--repeats", type=int, default=20, help="Latency benchmark repeat count")
    args = parser.parse_args()

    if args.sync_kontakt_smo:
        sync_kontakt_electri6ity_smo_palm_mute(
            catalog_path=args.catalog,
            out_npz=args.out_npz,
            out_meta=args.out_meta,
            include_sfz=not args.no_sfz,
            verbose=True,
        )
    elif args.sync_kontakt_upper_frets:
        sync_kontakt_electri6ity_upper_frets(
            catalog_path=args.catalog,
            out_npz=args.out_npz,
            out_meta=args.out_meta,
            include_sfz=not args.no_sfz,
            verbose=True,
        )
    elif args.build:
        build_patch_embedding_index(
            catalog_path=args.catalog,
            out_npz=args.out_npz,
            out_meta=args.out_meta,
            include_sfz=not args.no_sfz,
            verbose=True,
        )

    if args.query is not None:
        eng_list = [e.strip() for e in args.engines.split(",") if e.strip()] if args.engines else None
        res = query_patch_index(
            args.query,
            midi_path=args.midi,
            engines=eng_list,
            top_k_per_engine=args.top_k,
        )
        print(json.dumps(res, indent=2))

    if args.benchmark is not None:
        s_filter = [s.strip() for s in args.stems.split(",") if s.strip()] if args.stems else None
        _run_handoff_benchmark(
            args.benchmark,
            stem_filter=s_filter,
            use_wet=args.wet,
            top_k=args.top_k,
            n_repeats=args.repeats,
        )


if __name__ == "__main__":
    main()
