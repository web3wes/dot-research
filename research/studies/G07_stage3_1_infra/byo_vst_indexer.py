#!/usr/bin/env python3
"""User-First Active-Range Generic BYO-VST / Sample-Bank / SF2 Auto-Indexer (`Stage 3.1`, `Blueprint §3`).

Key Design Guarantees (`D-E126-3`, `STEP3_B4_BRIDGE_BLUEPRINT.md §3`):
1. **Strict Tier-1 User Local Priority 1:** Retrieval ALWAYS returns the user's highest-fidelity
   installed patch first; an optional Tier-2 shared/community reference atlas is queried strictly
   as a non-blocking OOD advisory and NEVER supersedes Tier 1.
2. **Active-Range Loudness Scan (`F0=17 .. C6=84`):** Probes octave anchors first to auto-locate
   each patch's real `[p_lo, p_hi]` & `p_center` before running velocity/CC/phase/triad probes
   (never hardcoding `C4` onto silent bass or keyswitch ranges!).
3. **Staccato (`0.12 s`) + Sustained (`0.50 s`, Adaptive Tail up to `4.0 s` / `-60 dB`) ADSR:**
   Extracts `attack_10_90_ms`, `decay_slope_db_s`, `release_rt30_ms`, and `is_monophonic`.
4. **Multi-Register Velocity (`vel = 40, 85, 120` at `>= 2` registers + monotonicity) + `CC1` / `CC11`:**
   Distinguishes velocity-sensitive patches from flat-velocity (`vel_range_db < 1.5 dB`) patches and
   CC1/CC11-expressive orchestral/wind/pad libraries.
5. **Repeat-Render Phase-Variance Probe:** Renders `p_center` twice consecutively to detect
   free-running oscillators / chorus / round-robin (`phase_locked = False`).
6. **Tuning & Octave-Transpose Gate (`tuning_err_ct`, `transpose_st`).**
7. **Compact Dual-View Catalog (`byo_patch_index_v3.npz` + `_meta.json`)** with `0` audio bloat.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import offline_guard_v126 as og126

og126.install_guard_v126()

_STUDIES = _THIS_DIR.parent
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
if str(_V4_DIR) not in sys.path:
    sys.path.insert(0, str(_V4_DIR))

import numpy as np
from scipy.signal import stft

import sf2_real_lab_v4 as sfl

SR_PROBE = 44100
RANGE_ANCHORS: Tuple[int, ...] = (17, 24, 28, 36, 48, 60, 72, 84)
BAND_EDGES_HZ: Tuple[float, ...] = (20.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 10240.0, 18000.0)


def _rms_db(x: np.ndarray) -> float:
    return float(10.0 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12))


def _dual_channel_psd(x: np.ndarray, sr: int = SR_PROBE, nperseg: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """Dual-channel power sum `|Z_L|^2 + |Z_R|^2` (never cancels anti-phase stereo, `[A-S31-N1]`)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    nper = min(int(nperseg), a.shape[0])
    freqs, _, ZL = stft(a[:, 0], fs=sr, nperseg=nper, noverlap=nper // 2)
    _, _, ZR = stft(a[:, 1], fs=sr, nperseg=nper, noverlap=nper // 2)
    psd = np.mean((np.abs(ZL) ** 2) + (np.abs(ZR) ** 2), axis=1) + 1e-18
    return freqs, psd


def _spectral_centroid_hz(x: np.ndarray, sr: int = SR_PROBE) -> float:
    a = np.asarray(x, dtype=np.float64)
    if a.shape[0] < 512 or float(np.mean(a * a)) < 1e-11:
        return 0.0
    freqs, psd = _dual_channel_psd(a, sr=sr, nperseg=2048)
    return float(np.sum(freqs * psd) / np.sum(psd))


def _estimate_f0_midi_and_cents(
    x: np.ndarray,
    expected_midi: int,
    sr: int = SR_PROBE,
    attack_ms: float = 20.0,
) -> Tuple[float, int]:
    """Estimate pitch error in cents and detect true `+-12` octave transposition with odd-harmonic guard.

    Fixes `[Mu-S31-B2]` & `[A-S31-B2]`:
    - Uses dual-channel stereo power `|RFFT(L)|^2 + |RFFT(R)|^2` (`[A-S31-N1]`).
    - Aligns analysis window after `attack_ms` so slow-attack patches are measured in steady state.
    - Guards `shift == +12` by checking true absence of `H1(0)` and `H3(0)` (`< 5%` / `< 8%` of `H2(0)`),
      so bright concert-pitch brass/reeds/plucked-keys/guitar never false-trigger `+12`.
    - Guards `shift == -12` by requiring genuine `0.5*f0` & odd `1.5*f0` sub-octave energy.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    if a.shape[0] < 4096 or float(np.mean(a * a)) < 1e-11:
        return 0.0, 0
    dur_s = float(a.shape[0]) / float(sr)
    start_s = min(max(0.06, 0.03 + float(attack_ms) / 1000.0), max(0.06, dur_s - 0.38))
    s0 = min(max(0, a.shape[0] - 4096), int(round(start_s * sr)))
    s1 = min(a.shape[0], s0 + 16384)
    seg = a[s0:s1]
    n_fft = 1
    while n_fft < max(16384, seg.shape[0]):
        n_fft *= 2
    win = np.hanning(seg.shape[0])
    spec = (np.abs(np.fft.rfft(seg[:, 0] * win, n=n_fft)) ** 2) + (np.abs(np.fft.rfft(seg[:, 1] * win, n=n_fft)) ** 2)
    df = float(sr) / float(n_fft)
    max_spec = float(np.max(spec)) + 1e-18

    def _peak_near(f_hz: float, semi_tol: float = 0.6) -> Tuple[float, float]:
        if f_hz <= 8.0 or f_hz >= 0.46 * sr:
            return 0.0, f_hz
        lo_k = max(2, int(round((f_hz * (2.0 ** (-semi_tol / 12.0))) / df)))
        hi_k = min(len(spec) - 3, int(round((f_hz * (2.0 ** (+semi_tol / 12.0))) / df)))
        if hi_k <= lo_k:
            return 0.0, f_hz
        k_pk = lo_k + int(np.argmax(spec[lo_k : hi_k + 1]))
        y0 = math.log(float(spec[k_pk - 1]) + 1e-18)
        y1 = math.log(float(spec[k_pk]) + 1e-18)
        y2 = math.log(float(spec[k_pk + 1]) + 1e-18)
        den = y0 - 2.0 * y1 + y2
        dk = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        f_est = (float(k_pk) + float(np.clip(dk, -0.5, 0.5))) * df
        return float(spec[k_pk]), f_est

    f0_exp = 440.0 * (2.0 ** ((float(expected_midi) - 69.0) / 12.0))
    p1_0, f1_0 = _peak_near(f0_exp)
    p2_0, f2_0 = _peak_near(2.0 * f0_exp)
    p3_0, _ = _peak_near(3.0 * f0_exp)
    p1_dn, f1_dn = _peak_near(0.5 * f0_exp)
    p3_dn, _ = _peak_near(1.5 * f0_exp)

    best_shift = 0
    # True -12 octave-down transposition: strong 0.5*f0 + genuine 1.5*f0 (impossible for shift=0!)
    if expected_midi - 12 >= 12 and p1_dn > 0.08 * max_spec and p1_dn > 0.35 * max(p1_0, 1e-18):
        if (p3_dn > 0.08 * p1_dn) or (p1_dn > 1.5 * max(p1_0, 1e-18)):
            best_shift = -12
    # True +12 octave-up transposition: negligible H1(0) AND negligible odd H3(0) relative to H2(0)
    elif expected_midi + 12 <= 108 and p2_0 > 0.10 * max_spec:
        if p1_0 < 0.05 * p2_0 and p3_0 < 0.08 * p2_0:
            best_shift = +12

    if best_shift == -12:
        f_ref = 0.5 * f0_exp
        f_meas = f1_dn
    elif best_shift == +12:
        f_ref = 2.0 * f0_exp
        f_meas = f2_0
    else:
        f_ref = f0_exp
        f_meas = f1_0 if p1_0 >= 0.15 * max(p2_0, 1e-18) else (0.5 * f2_0)
    cents = 1200.0 * math.log2(max(f_meas, 1.0) / max(f_ref, 1.0))
    return round(float(cents), 2), int(best_shift)


def _extract_adsr_descriptors(x: np.ndarray, gate_s: float, sr: int = SR_PROBE) -> Dict[str, float]:
    """Measure `attack_10_90_ms`, `decay_slope_db_s`, and post-gate `release_rt30_ms` (dual-channel RMS)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    hop = max(1, int(round(0.005 * sr)))
    n_f = a.shape[0] // hop
    if n_f < 10:
        return {"attack_10_90_ms": 0.0, "decay_slope_db_s": 0.0, "release_rt30_ms": 0.0}
    sq = 0.5 * ((a[: n_f * hop, 0] ** 2) + (a[: n_f * hop, 1] ** 2))
    env = np.sqrt(np.mean(sq.reshape(n_f, hop), axis=1) + 1e-14)
    pk = float(np.max(env))
    if pk < 1e-6:
        return {"attack_10_90_ms": 0.0, "decay_slope_db_s": 0.0, "release_rt30_ms": 0.0}
    pk_i = int(np.argmax(env))
    idx10 = int(np.argmax(env >= 0.10 * pk))
    idx90 = int(np.argmax(env >= 0.90 * pk))
    atk_ms = max(0.0, float(idx90 - idx10) * 5.0)

    # Body decay slope between peak and gate_s
    g_i = min(n_f - 1, int(round(gate_s / 0.005)))
    if g_i > pk_i + 4:
        db_body = 20.0 * np.log10(env[pk_i:g_i] + 1e-12)
        dec_slope = float((db_body[-1] - db_body[0]) / max(0.01, (g_i - pk_i) * 0.005))
    else:
        dec_slope = 0.0

    # Release RT30 after gate_s: time for envelope to drop 30 dB below gate-off level
    if n_f > g_i + 4 and env[g_i] > 1e-5:
        ref_db = 20.0 * math.log10(float(env[g_i]) + 1e-12)
        post_db = 20.0 * np.log10(env[g_i:] + 1e-12)
        below = np.where(post_db <= ref_db - 30.0)[0]
        if len(below) > 0:
            rt30_ms = float(below[0]) * 5.0
        else:
            # Extrapolate from observed drop over tail
            drop_db = max(1.0, ref_db - float(post_db[-1]))
            tail_ms = float(len(post_db) - 1) * 5.0
            rt30_ms = min(6000.0, tail_ms * (30.0 / drop_db))
    else:
        rt30_ms = 0.0
    return {
        "attack_10_90_ms": round(atk_ms, 1),
        "decay_slope_db_s": round(dec_slope, 2),
        "release_rt30_ms": round(rt30_ms, 1),
    }


def _extract_acoustic_vector_36_raw(x_sus: np.ndarray, x_stac: np.ndarray, adsr: Dict[str, float], sr: int = SR_PROBE) -> np.ndarray:
    """Raw uncentered `36`-D multi-phase (attack/sustain/tail 9-band + stereo width + ADSR/centroid) features."""
    s = np.asarray(x_sus, dtype=np.float64)
    if s.ndim == 1:
        s = np.stack([s, s], axis=1)
    st = np.asarray(x_stac, dtype=np.float64)
    if st.ndim == 1:
        st = np.stack([st, st], axis=1)
    m = 0.5 * (s[:, 0] + s[:, 1])
    sd = 0.5 * (s[:, 0] - s[:, 1])
    width = math.sqrt(float(np.mean(sd * sd)) / (float(np.mean(m * m)) + 1e-12))

    def _band9(seg: np.ndarray) -> np.ndarray:
        if seg.shape[0] < 256 or float(np.mean(seg * seg)) < 1e-12:
            return np.zeros(9, dtype=np.float64)
        freqs, psd = _dual_channel_psd(seg, sr=sr, nperseg=2048)
        tot = float(np.sum(psd))
        v = np.zeros(9, dtype=np.float64)
        for bi in range(9):
            mask = (freqs >= BAND_EDGES_HZ[bi]) & (freqs < BAND_EDGES_HZ[bi + 1])
            v[bi] = math.log10(float(np.sum(psd[mask])) / max(tot, 1e-18) + 1e-6)
        return v

    s_atk = s[: min(s.shape[0], int(0.08 * sr))]
    s_sus = s[int(0.10 * sr) : min(s.shape[0], int(0.48 * sr))]
    s_tail = s[int(0.52 * sr) : min(s.shape[0], int(1.30 * sr))]
    s_stac_atk = st[: min(st.shape[0], int(0.14 * sr))]

    return np.concatenate([
        _band9(s_atk),
        _band9(s_sus),
        _band9(s_tail),
        [
            _spectral_centroid_hz(s_atk, sr) / 5000.0,
            _spectral_centroid_hz(s_sus, sr) / 5000.0,
            _spectral_centroid_hz(s_stac_atk, sr) / 5000.0,
            width,
            math.log1p(adsr["attack_10_90_ms"]) / 6.0,
            adsr["decay_slope_db_s"] / 40.0,
            math.log1p(adsr["release_rt30_ms"]) / 8.0,
            _rms_db(s_sus) / 60.0,
            (_rms_db(s_tail) - _rms_db(s_sus)) / 40.0,
        ],
    ]).astype(np.float32)


def _standardize_and_unit_norm(raw_mat: np.ndarray, mean_36: np.ndarray, std_36: np.ndarray) -> np.ndarray:
    """Zero-center and scale raw `36`-D descriptors before L2 normalization (fixes `[M-S31-B3]` cone collapse)."""
    z = (np.asarray(raw_mat, dtype=np.float64) - mean_36) / np.maximum(std_36, 1e-3)
    if z.ndim == 1:
        nrm = float(np.linalg.norm(z))
        return (z / max(nrm, 1e-8)).astype(np.float32)
    nrms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    return (z / nrms).astype(np.float32)


class InstrumentBackend:
    """Abstract instrument render adapter supporting generic `.vst3`, `.sf2`, and physical controls."""

    engine_type: str = "abstract"
    supports_cc: bool = False

    def list_presets(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def render_probe(
        self,
        preset_id: str,
        notes: Sequence[Tuple[int, float, float, int]],
        dur_s: float,
        sr: int = SR_PROBE,
        cc_values: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        raise NotImplementedError


class SF2InstrumentBackend(InstrumentBackend):
    """Generic SF2 backend (`.sf2`, e.g., `TimGM6mb.sf2`) preserving native un-normalized velocity & polyphony gain."""

    engine_type = "sf2"
    supports_cc = False
    NATIVE_PREAMP: float = 10.0  # Fixed global +20 dB preamp (identical for all notes/vels/triads — zero per-render RMS norm!)

    def __init__(self, bank: sfl.SF2Bank, label: str = "sf2_local") -> None:
        self.bank = bank
        self.label = label
        self._rng = np.random.default_rng(12601)

    def list_presets(self) -> List[Dict[str, Any]]:
        prog_to_role = {}
        for role, plist in self.bank.role_to_progs.items():
            for p in plist:
                prog_to_role[int(p)] = role
        return [
            {"preset_id": str(int(p)), "name": f"{self.label}_p{int(p):03d}", "role_hint": prog_to_role.get(int(p), "unknown")}
            for p in self.bank.all_clean_progs
        ]

    def render_probe(
        self,
        preset_id: str,
        notes: Sequence[Tuple[int, float, float, int]],
        dur_s: float,
        sr: int = SR_PROBE,
        cc_values: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        """Render native un-normalized SF2 audio via `_render_zones_note` (fixes `[Mu-S31-B1]`/`[M-S31-B1]`/`[A-S31-B1]`)."""
        prog = int(preset_id)
        _, zones, _ = self.bank.presets[prog]
        n_tot = int(round(float(dur_s) * sr))
        buf = np.zeros((n_tot, 2), dtype=np.float32)
        for p, on_s, off_s, vel in notes:
            i0 = int(round(float(on_s) * sr))
            if i0 < 0 or i0 >= n_tot - 64:
                continue
            hold_s = max(0.04, float(off_s) - float(on_s))
            seg, _ = self.bank._render_zones_note(zones, int(p), hold_s, int(vel), sr, detune_cents=0.0, track_pan=0.0)
            if seg.shape[0] == 0:
                continue
            n_copy = min(seg.shape[0], n_tot - i0)
            buf[i0 : i0 + n_copy] += seg[:n_copy]
        return (buf * np.float32(self.NATIVE_PREAMP)).astype(np.float32)


class SyntheticControlBackend(InstrumentBackend):
    """Five deterministic physical control instruments verifying `byo_vst_indexer` safeguards."""

    engine_type = "synthetic_control"
    supports_cc = True

    def __init__(self) -> None:
        self._call_counter = 0

    def list_presets(self) -> List[Dict[str, Any]]:
        return [
            {"preset_id": "Ctrl_FlatVel", "name": "Ctrl_FlatVel", "role_hint": "organ"},
            {"preset_id": "Ctrl_CC1_Orchestral", "name": "Ctrl_CC1_Orchestral", "role_hint": "strings"},
            {"preset_id": "Ctrl_FreeRunPhase", "name": "Ctrl_FreeRunPhase", "role_hint": "synth"},
            {"preset_id": "Ctrl_BassOnly_Transpose", "name": "Ctrl_BassOnly_Transpose", "role_hint": "bass"},
            {"preset_id": "Ctrl_LongRelease_Undamped", "name": "Ctrl_LongRelease_Undamped", "role_hint": "pad"},
        ]

    def render_probe(
        self,
        preset_id: str,
        notes: Sequence[Tuple[int, float, float, int]],
        dur_s: float,
        sr: int = SR_PROBE,
        cc_values: Optional[Dict[int, int]] = None,
    ) -> np.ndarray:
        self._call_counter += 1
        cc = cc_values or {}
        n_tot = int(round(dur_s * sr))
        out = np.zeros((n_tot, 2), dtype=np.float32)
        t_all = np.arange(n_tot, dtype=np.float64) / float(sr)

        for pitch, on_s, off_s, vel in notes:
            # Ctrl_BassOnly_Transpose: silent above E3 (52), sounds -12 st transposed!
            if preset_id == "Ctrl_BassOnly_Transpose":
                if int(pitch) > 52:
                    continue
                sound_midi = int(pitch) - 12
            else:
                sound_midi = int(pitch)

            f0 = 440.0 * (2.0 ** ((float(sound_midi) - 69.0) / 12.0))
            s0 = max(0, min(n_tot - 1, int(round(on_s * sr))))
            s_off = max(s0 + 1, min(n_tot, int(round(off_s * sr))))

            # Velocity vs CC1 amplitude & brightness physics
            if preset_id == "Ctrl_FlatVel":
                amp = 0.28  # Strictly flat velocity (0.0 dB range!)
                bright = 1.0
                rel_tau = 0.06
            elif preset_id == "Ctrl_CC1_Orchestral":
                # Flat velocity (< 0.3 dB), huge CC1 mod-wheel dynamics & brightness!
                cc1 = float(cc.get(1, 80)) / 127.0
                amp = 0.06 + 0.40 * (cc1 ** 1.6)
                bright = 0.25 + 1.50 * cc1
                rel_tau = 0.14
            elif preset_id == "Ctrl_FreeRunPhase":
                amp = 0.12 + 0.30 * (float(vel) / 127.0)
                bright = 0.5 + 0.8 * (float(vel) / 127.0)
                rel_tau = 0.08
            elif preset_id == "Ctrl_LongRelease_Undamped":
                amp = 0.10 + 0.32 * (float(vel) / 127.0)
                bright = 0.4 + 0.6 * (float(vel) / 127.0)
                rel_tau = 0.65  # RT30 = 650 * ln(31.62) ~= 2,245 ms!
            else:
                amp = 0.10 + 0.32 * (float(vel) / 127.0)
                bright = 0.4 + 0.9 * (float(vel) / 127.0)
                rel_tau = 0.07

            # Free-running oscillator phase shift on consecutive renders
            phi0 = (1.73 * self._call_counter) if preset_id == "Ctrl_FreeRunPhase" else 0.0
            tail_s = min(dur_s - off_s, 5.0 * rel_tau)
            s_end = min(n_tot, int(round((off_s + tail_s) * sr)))
            if s_end <= s0:
                continue
            t_loc = t_all[s0:s_end] - on_s
            env = np.ones_like(t_loc)
            # 12 ms attack
            atk_m = t_loc < 0.012
            env[atk_m] = t_loc[atk_m] / 0.012
            # Post-gate exponential release
            rel_m = (s0 + np.arange(s_end - s0)) >= s_off
            if np.any(rel_m):
                t_rel = t_all[s0:s_end][rel_m] - off_s
                env[rel_m] *= np.exp(-np.maximum(0.0, t_rel) / rel_tau)

            sig = np.zeros_like(t_loc)
            for h in range(1, 7):
                if h * f0 >= 0.45 * sr:
                    break
                w_h = (1.0 / (h ** (1.6 - 0.5 * min(bright, 1.8))))
                sig += w_h * np.sin(2.0 * math.pi * h * f0 * t_loc + phi0 * h)
            sig = (amp * sig * env).astype(np.float32)
            out[s0:s_end, 0] += sig
            out[s0:s_end, 1] += sig
        return out


class GenericVST3Discovery:
    """Read-only generic OS `.vst3` discovery helper (hashes plugin names in sanitized receipts)."""

    @staticmethod
    def default_search_dirs() -> List[Path]:
        if os.name == "nt":
            return [
                Path(r"C:\Program Files\Common Files\VST3"),
                Path.home() / "Documents" / "VST3",
            ]
        return [
            Path("/Library/Audio/Plug-Ins/VST3"),
            Path.home() / "Library" / "Audio" / "Plug-Ins" / "VST3",
            Path("/usr/lib/vst3"),
            Path.home() / ".vst3",
        ]

    @classmethod
    def discover_sanitized_summary(cls, dirs: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
        """Count discovered local `.vst3` bundles without emitting proprietary plugin strings."""
        search = list(dirs) if dirs is not None else cls.default_search_dirs()
        found_hashes: List[str] = []
        existing_dirs = 0
        for d in search:
            if not d.exists():
                continue
            existing_dirs += 1
            for p in sorted(d.rglob("*.vst3")):
                # Skip inner `.vst3` binaries nested inside an already-counted `.vst3` bundle directory
                if any(par.suffix.lower() == ".vst3" for par in p.parents):
                    continue
                found_hashes.append(hashlib.sha256(p.name.encode("utf-8")).hexdigest()[:8])
        return {
            "n_search_dirs_present": existing_dirs,
            "n_vst3_bundles_discovered": len(found_hashes),
            "sample_sha8": found_hashes[:8],
            "pedalboard_available": _check_pedalboard(),
        }


def _check_pedalboard() -> bool:
    try:
        import pedalboard  # noqa: F401
        return True
    except Exception:
        return False


class BYOInstrumentIndexer:
    """Active-range adaptive generic BYO-VST / Sample-Bank / SF2 auto-indexer (`Blueprint §3`)."""

    def probe_preset(
        self,
        backend: InstrumentBackend,
        preset_meta: Dict[str, Any],
        *,
        tier: str = "user_local",
        sr: int = SR_PROBE,
    ) -> Optional[Dict[str, Any]]:
        pid = str(preset_meta["preset_id"])

        # Step A: Active-range loudness scan across F0=17 .. C6=84
        active_pitches: List[Tuple[int, float]] = []
        for ap in RANGE_ANCHORS:
            w_a = backend.render_probe(pid, [(ap, 0.02, 0.28, 92)], dur_s=0.40, sr=sr)
            db = _rms_db(w_a)
            if db > -52.0:
                active_pitches.append((int(ap), round(db, 2)))
        if not active_pitches:
            return None

        p_lo = active_pitches[0][0]
        p_hi = active_pitches[-1][0]
        p_center = active_pitches[len(active_pitches) // 2][0]
        reg_pitches = sorted({active_pitches[0][0], p_center})
        if len(reg_pitches) < 2 and len(active_pitches) >= 2:
            reg_pitches = [active_pitches[0][0], active_pitches[-1][0]]

        # Step B: Staccato (0.12 s) + Sustained (0.50 s, adaptive tail up to 3.5 s) + Triad voicing check
        w_stac = backend.render_probe(pid, [(p_center, 0.02, 0.14, 92)], dur_s=0.45, sr=sr)
        w_sus = backend.render_probe(pid, [(p_center, 0.02, 0.52, 92)], dur_s=2.20, sr=sr)
        # Adaptive tail extension if tail at 2.0 s is still > -55 dB
        if _rms_db(w_sus[int(1.85 * sr) : int(2.15 * sr)]) > -55.0:
            w_sus = backend.render_probe(pid, [(p_center, 0.02, 0.52, 92)], dur_s=3.80, sr=sr)
        adsr = _extract_adsr_descriptors(w_sus, gate_s=0.52, sr=sr)

        # Step E (early): Tuning & octave-transpose check (attack-aligned steady-state window!)
        tuning_ct, transpose_st = _estimate_f0_midi_and_cents(
            w_sus, p_center, sr=sr, attack_ms=float(adsr["attack_10_90_ms"])
        )

        # Monophonic vs polyphonic triad check: spectral presence of sounding 3rd (+4) & 5th (+7)
        # (robust even under brickwall-limited / AGC polyphonic synths, `[Mu-S31-B1]`, `[P-S31-N3]`, `[A-S31-B1]`!)
        w_single = backend.render_probe(pid, [(p_center, 0.02, 0.42, 90)], dur_s=0.55, sr=sr)
        w_triad = backend.render_probe(
            pid,
            [(p_center, 0.02, 0.42, 90), (p_center + 4, 0.02, 0.42, 90), (p_center + 7, 0.02, 0.42, 90)],
            dur_s=0.55, sr=sr,
        )
        t_s0 = min(max(0, w_single.shape[0] - 4096), int(round(min(0.20, 0.04 + float(adsr["attack_10_90_ms"]) / 1000.0) * sr)))
        t_s1 = min(w_single.shape[0], t_s0 + 16384)
        win_t = np.hanning(max(16, t_s1 - t_s0))
        nf_t = 16384
        sp_s = (np.abs(np.fft.rfft(w_single[t_s0:t_s1, 0].astype(np.float64) * win_t, n=nf_t)) ** 2) + (
            np.abs(np.fft.rfft(w_single[t_s0:t_s1, 1].astype(np.float64) * win_t, n=nf_t)) ** 2
        )
        sp_t = (np.abs(np.fft.rfft(w_triad[t_s0:t_s1, 0].astype(np.float64) * win_t, n=nf_t)) ** 2) + (
            np.abs(np.fft.rfft(w_triad[t_s0:t_s1, 1].astype(np.float64) * win_t, n=nf_t)) ** 2
        )
        df_t = float(sr) / float(nf_t)

        def _band_pk(sp: np.ndarray, midi_p: int) -> float:
            fc = 440.0 * (2.0 ** ((float(midi_p) - 69.0) / 12.0))
            lo = max(1, int(round((fc * (2.0 ** (-0.45 / 12.0))) / df_t)))
            hi = min(len(sp) - 1, int(round((fc * (2.0 ** (+0.45 / 12.0))) / df_t)))
            return float(np.max(sp[lo : hi + 1])) if hi >= lo else 0.0

        p_sound = int(p_center) + int(transpose_st)
        e0_s = max(_band_pk(sp_s, p_sound), _band_pk(sp_s, p_sound + 12), 1e-18)
        e0_t = max(_band_pk(sp_t, p_sound), _band_pk(sp_t, p_sound + 12), 1e-18)
        # Check relative power of 3rd (+4) & 5th (+7) normalized to root in triad vs single!
        r3_s = max(_band_pk(sp_s, p_sound + 4), _band_pk(sp_s, p_sound + 16)) / e0_s
        r3_t = max(_band_pk(sp_t, p_sound + 4), _band_pk(sp_t, p_sound + 16)) / e0_t
        r5_s = max(_band_pk(sp_s, p_sound + 7), _band_pk(sp_s, p_sound + 19)) / e0_s
        r5_t = max(_band_pk(sp_t, p_sound + 7), _band_pk(sp_t, p_sound + 19)) / e0_t
        has_3rd = (r3_t >= 0.015) and (r3_t >= 2.5 * max(r3_s, 1e-6))
        has_5th = (r5_t >= 0.015) and (r5_t >= 2.5 * max(r5_s, 1e-6))
        is_mono = not bool(has_3rd or has_5th)

        # Step C: Multi-register velocity curve + CC1 / CC11 sensitivity sweeps
        vel_by_reg: Dict[str, Dict[str, Any]] = {}
        vel_ranges: List[float] = []
        vel_mono_ok = True
        for rp in reg_pitches:
            dbs, cents_hz = [], []
            for vv in (40, 85, 120):
                wv = backend.render_probe(pid, [(rp, 0.02, 0.40, vv)], dur_s=0.55, sr=sr)
                dbs.append(round(_rms_db(wv), 2))
                cents_hz.append(round(_spectral_centroid_hz(wv, sr), 1))
            v_rng = round(dbs[2] - dbs[0], 2)
            vel_ranges.append(v_rng)
            if not (dbs[0] <= dbs[1] + 0.5 and dbs[1] <= dbs[2] + 0.5):
                vel_mono_ok = False
            vel_by_reg[str(rp)] = {
                "vel_40_85_120_db": dbs,
                "vel_range_db": v_rng,
                "vel_centroid_shift_hz": round(cents_hz[2] - cents_hz[0], 1),
            }
        vel_range_max = float(max(vel_ranges)) if vel_ranges else 0.0
        vel_identifiable = bool(vel_range_max >= 1.5)

        cc_supported = bool(getattr(backend, "supports_cc", False))
        cc_sens: Dict[str, Dict[str, float]] = {}
        if cc_supported:
            for cc_num, cc_name in ((1, "cc1"), (11, "cc11")):
                c_dbs, c_hz = [], []
                for cv in (30, 80, 120):
                    wc = backend.render_probe(pid, [(p_center, 0.02, 0.40, 90)], dur_s=0.55, sr=sr, cc_values={cc_num: cv})
                    c_dbs.append(round(_rms_db(wc), 2))
                    c_hz.append(round(_spectral_centroid_hz(wc, sr), 1))
                cc_sens[cc_name] = {
                    "range_db": round(c_dbs[2] - c_dbs[0], 2),
                    "centroid_shift_hz": round(c_hz[2] - c_hz[0], 1),
                }
            cc1_responsive: Optional[bool] = bool(abs(cc_sens["cc1"]["range_db"]) >= 2.0 or abs(cc_sens["cc1"]["centroid_shift_hz"]) >= 120.0)
            cc11_responsive: Optional[bool] = bool(abs(cc_sens["cc11"]["range_db"]) >= 2.0)
        else:
            cc_sens = {"cc1": {"range_db": 0.0, "centroid_shift_hz": 0.0}, "cc11": {"range_db": 0.0, "centroid_shift_hz": 0.0}}
            cc1_responsive = None
            cc11_responsive = None

        # Step D: Repeat-render phase-variance probe (dual-channel `max(L, R)` prevents stereo LFO cancellation!)
        w_r1 = backend.render_probe(pid, [(p_center, 0.02, 0.45, 90)], dur_s=0.65, sr=sr)
        w_r2 = backend.render_probe(pid, [(p_center, 0.02, 0.45, 90)], dur_s=0.65, sr=sr)
        n_m = min(len(w_r1), len(w_r2))
        diff_e = float(np.mean((w_r1[:n_m].astype(np.float64) - w_r2[:n_m].astype(np.float64)) ** 2))
        sig_e = float(np.mean(w_r1[:n_m].astype(np.float64) ** 2)) + 1e-12
        repeat_null_db = round(float(10.0 * math.log10(diff_e / sig_e + 1e-12)), 2)
        err_chs = []
        for ch_i in (0, 1):
            _, _, Z1c = stft(w_r1[:n_m, ch_i], fs=sr, nperseg=1024, noverlap=512)
            _, _, Z2c = stft(w_r2[:n_m, ch_i], fs=sr, nperseg=1024, noverlap=512)
            err_chs.append(float(np.linalg.norm(np.abs(Z1c) - np.abs(Z2c)) / (np.linalg.norm(np.abs(Z1c)) + 1e-12)))
        repeat_spec_err = round(float(max(err_chs)), 4)
        phase_locked = bool(repeat_null_db <= -30.0)

        # Raw acoustic vector (View 1 — standardized at catalog level in `build_catalog`!)
        vec36_raw = _extract_acoustic_vector_36_raw(w_sus, w_stac, adsr, sr=sr)
        return {
            "meta": {
                "engine_type": backend.engine_type,
                "preset_id": pid,
                "name": str(preset_meta.get("name", pid)),
                "role_hint": str(preset_meta.get("role_hint", "unknown")),
                "tier": tier,
                "active_pitch_range": [int(p_lo), int(p_hi)],
                "p_center": int(p_center),
                "n_active_anchors": len(active_pitches),
                "is_monophonic": is_mono,
                "transpose_st": int(transpose_st),
                "tuning_err_ct": float(tuning_ct),
                "adsr": adsr,
                "vel_range_db": round(vel_range_max, 2),
                "vel_identifiable": vel_identifiable,
                "vel_monotonic": vel_mono_ok,
                "vel_curve_by_reg": vel_by_reg,
                "cc_probe_supported": cc_supported,
                "cc1_responsive": cc1_responsive,
                "cc11_responsive": cc11_responsive,
                "cc_sensitivity": cc_sens,
                "phase_locked": phase_locked,
                "repeat_null_db": repeat_null_db,
                "repeat_spec_err": repeat_spec_err,
            },
            "vec_raw_36": vec36_raw,
        }

    def build_catalog(
        self,
        backend: InstrumentBackend,
        *,
        tier: str = "user_local",
        max_presets: Optional[int] = None,
    ) -> Dict[str, Any]:
        presets = backend.list_presets()
        if max_presets is not None:
            presets = presets[: int(max_presets)]
        metas: List[Dict[str, Any]] = []
        raw_vecs: List[np.ndarray] = []
        failed = 0
        for pm in presets:
            res = self.probe_preset(backend, pm, tier=tier)
            if res is None:
                failed += 1
                continue
            metas.append(res["meta"])
            raw_vecs.append(res["vec_raw_36"])
        raw_mat = np.stack(raw_vecs, axis=0) if raw_vecs else np.zeros((0, 36), dtype=np.float32)
        if raw_mat.shape[0] >= 3:
            mean_36 = np.mean(raw_mat.astype(np.float64), axis=0).astype(np.float32)
            std_36 = np.maximum(np.std(raw_mat.astype(np.float64), axis=0), 1e-3).astype(np.float32)
        else:
            mean_36 = np.zeros(36, dtype=np.float32)
            std_36 = np.ones(36, dtype=np.float32)
        std_mat = _standardize_and_unit_norm(raw_mat, mean_36, std_36) if raw_mat.shape[0] > 0 else raw_mat
        return {
            "tier": tier,
            "engine_type": backend.engine_type,
            "n_attempted": len(presets),
            "n_cataloged": len(metas),
            "n_failed": failed,
            "raw_vectors": raw_mat,
            "mean_36": mean_36,
            "std_36": std_36,
            "vectors": std_mat,
            "metas": metas,
        }

    @staticmethod
    def save_catalog(catalog: Dict[str, Any], out_npz: Path, out_meta_json: Path) -> None:
        np.savez_compressed(
            str(out_npz),
            vec_acoustic_36=catalog["vectors"],
            vec_raw_36=catalog["raw_vectors"],
            mean_36=catalog["mean_36"],
            std_36=catalog["std_36"],
        )
        meta_obj = {
            "schema": "byo_patch_catalog_v3",
            "tier": catalog["tier"],
            "engine_type": catalog["engine_type"],
            "n_cataloged": catalog["n_cataloged"],
            "standardization": {
                "mean_36": [round(float(x), 6) for x in catalog["mean_36"]],
                "std_36": [round(float(x), 6) for x in catalog["std_36"]],
            },
            "metas": catalog["metas"],
        }
        out_meta_json.write_bytes((json.dumps(meta_obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))

    @staticmethod
    def retrieve_tier1_first(
        query_raw_vec: np.ndarray,
        tier1_catalog: Dict[str, Any],
        tier2_atlas: Optional[Dict[str, Any]] = None,
        *,
        ood_cos_thr: float = 0.85,
        advisory_margin: float = 0.06,
    ) -> Dict[str, Any]:
        """Strict Priority-1 retrieval within user's Tier-1 local library; Tier-2 strictly non-blocking advisory.

        Projects query and Tier-2 raw vectors through Tier-1's `(mean_36, std_36)` standardization before
        L2-normalizing, eliminating narrow-cone anisotropy (`[M-S31-B3]`).
        """
        m36 = tier1_catalog["mean_36"]
        s36 = tier1_catalog["std_36"]
        q = _standardize_and_unit_norm(np.asarray(query_raw_vec, dtype=np.float32), m36, s36)
        M1 = tier1_catalog["vectors"]
        s1 = np.matmul(M1, q)
        ord1 = np.argsort(-s1)
        best1_i = int(ord1[0])
        best1_cos = float(s1[best1_i])

        out: Dict[str, Any] = {
            "selected_tier": "user_local",
            "primary_match": {
                "preset_id": tier1_catalog["metas"][best1_i]["preset_id"],
                "name": tier1_catalog["metas"][best1_i]["name"],
                "cos": round(best1_cos, 4),
            },
            "top5_user_local": [
                {"preset_id": tier1_catalog["metas"][int(j)]["preset_id"], "cos": round(float(s1[int(j)]), 4)}
                for j in ord1[:5]
            ],
            "ood_triggered": bool(best1_cos < ood_cos_thr),
            "tier2_advisory": None,
        }

        if tier2_atlas is not None and len(tier2_atlas["metas"]) > 0 and best1_cos < ood_cos_thr:
            M2 = _standardize_and_unit_norm(tier2_atlas["raw_vectors"], m36, s36)
            s2 = np.matmul(M2, q)
            best2_i = int(np.argmax(s2))
            best2_cos = float(s2[best2_i])
            if best2_cos >= best1_cos + advisory_margin:
                out["tier2_advisory"] = {
                    "advisory_only": True,
                    "never_supersedes_tier1": True,
                    "preset_id": tier2_atlas["metas"][best2_i]["preset_id"],
                    "name": tier2_atlas["metas"][best2_i]["name"],
                    "cos": round(best2_cos, 4),
                    "delta_over_tier1": round(best2_cos - best1_cos, 4),
                }
        return out
